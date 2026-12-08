"""
Les Prophéties Hierarchical Predictor (LHP), patched prototype.

Three hierarchical stacks:
  C (sacred, slow) -> B (statecraft, medium) -> A (cipher, fast).
Context from C and B is pooled and broadcast into A, so the corpora
don't need to line up position by position.

Notes:
- "hidden" states are projections of each stack's logits, not the
  transformer's real internal states.
- prior_bias is a learned bias across the vocabulary. Nothing about it is
  archetypal yet.
- The aux heads only mean something once they're trained on real labels.

Requires: pip install torch simple-hierarchical-transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from simple_hierarchical_transformer import HierarchicalTransformer


@dataclass
class HeuristicWeights:
    cipher_prior_weight: float = 0.45
    statecraft_prior_weight: float = 0.35
    sacred_prior_weight: float = 0.20
    fusion_scale: float = 0.1
    aux_weight: float = 0.1


def _split_output(out):
    """Library return values differ between versions; normalise them."""
    if isinstance(out, (tuple, list)):
        return out[0], (out[1] if len(out) > 1 else None)
    return out, None


class PropheticStack(nn.Module):
    def __init__(self, num_tokens, dim, depth, dim_head, heads, seq_len,
                 hierarchies: Tuple[int, ...], window_sizes, prior_weight: float):
        super().__init__()
        self.transformer = HierarchicalTransformer(
            num_tokens=num_tokens, dim=dim, depth=depth, dim_head=dim_head,
            heads=heads, seq_len=seq_len, hierarchies=hierarchies,
            window_sizes=window_sizes, next_latent_loss_weight=0.25,
        )
        # Initialised at the prior weight; the scale is folded into the bias.
        self.prior_bias = nn.Parameter(torch.full((num_tokens,), 0.0))
        self.prior_weight = prior_weight
        self.logit_to_hidden = nn.Linear(num_tokens, dim)

    def forward(self, ids, return_loss: bool = False):
        loss = None
        if return_loss:
            loss, _ = _split_output(self.transformer(ids, return_loss=True))
        logits, _ = _split_output(self.transformer(ids, return_loss=False))
        logits = logits + self.prior_weight * self.prior_bias
        hidden = self.logit_to_hidden(logits)
        return logits, hidden, loss


class TripleStackPredictor(nn.Module):
    def __init__(self, num_tokens=50257, dim=256, depth=4, dim_head=64,
                 heads=8, seq_len=512, heuristic_weights: Optional[HeuristicWeights] = None):
        super().__init__()
        hw = heuristic_weights or HeuristicWeights()
        self.hw, self.seq_len = hw, seq_len
        common = dict(num_tokens=num_tokens, dim=dim, depth=depth,
                      dim_head=dim_head, heads=heads, seq_len=seq_len)

        self.stack_a = PropheticStack(**common, hierarchies=(1, 2, 4),
                                      window_sizes=(32, 64, None),
                                      prior_weight=hw.cipher_prior_weight)
        self.stack_b = PropheticStack(**common, hierarchies=(1, 4, 8),
                                      window_sizes=(64, 128, None),
                                      prior_weight=hw.statecraft_prior_weight)
        self.stack_c = PropheticStack(**common, hierarchies=(1, 8, 16),
                                      window_sizes=(128, None, None),
                                      prior_weight=hw.sacred_prior_weight)

        self.fuse_c_to_b = nn.Linear(dim, dim)
        self.fuse_b_to_a = nn.Linear(dim, dim)
        self.hidden_to_logit = nn.Linear(dim, num_tokens)   # fix #1
        self.theater_head = nn.Linear(dim, 1)
        self.archetype_head = nn.Linear(dim, 8)

    def forward(self, ids_a, ids_b=None, ids_c=None, theater_labels=None,
                archetype_labels=None, return_loss: bool = False) -> Dict:
        # Shared ids would let pooled context leak future tokens into Stack A.
        if return_loss and (ids_b is None or ids_c is None):
            raise ValueError("Training needs separate ids_b and ids_c corpora.")
        ids_b = ids_a if ids_b is None else ids_b
        ids_c = ids_a if ids_c is None else ids_c

        _, hidden_c, loss_c = self.stack_c(ids_c, return_loss)
        _, hidden_b, loss_b = self.stack_b(ids_b, return_loss)
        logits_a, hidden_a, loss_a = self.stack_a(ids_a, return_loss)

        # Fix #3: pooled context broadcast, not position-wise addition.
        fused_b = hidden_b + self.fuse_c_to_b(hidden_c.mean(1, keepdim=True))
        fused_a = hidden_a + self.fuse_b_to_a(fused_b.mean(1, keepdim=True))
        final_logits = logits_a + self.hw.fusion_scale * self.hidden_to_logit(fused_a)

        pooled = fused_a.mean(1)
        theater_logit = self.theater_head(pooled).squeeze(-1)
        archetype_logits = self.archetype_head(pooled)

        total_loss = aux_loss = None
        if return_loss:
            # Fix #2: train the fused output on next-token prediction.
            fused_ce = F.cross_entropy(
                final_logits[:, :-1].reshape(-1, final_logits.size(-1)),
                ids_a[:, 1:].reshape(-1))
            total_loss = fused_ce + loss_a + loss_b + loss_c
            if theater_labels is not None and archetype_labels is not None:
                aux_loss = self.hw.aux_weight * (
                    F.binary_cross_entropy_with_logits(theater_logit, theater_labels.float())
                    + F.cross_entropy(archetype_logits, archetype_labels.long()))
                total_loss = total_loss + aux_loss

        return {"logits": final_logits, "loss": total_loss,
                "theater_pred": torch.sigmoid(theater_logit),
                "archetype_logits": archetype_logits, "aux_loss": aux_loss}

    @torch.no_grad()
    def generate(self, prompt_ids, ctx_b, ctx_c, max_new_tokens=64,
                 temperature=0.8, top_k: Optional[int] = 50):
        """Batched generation, with fixed statecraft (ctx_b) and sacred (ctx_c) context."""
        self.eval()
        out_ids = prompt_ids.clone()
        ctx_b, ctx_c = ctx_b[:, -self.seq_len:], ctx_c[:, -self.seq_len:]
        for _ in range(max_new_tokens):
            ctx = out_ids[:, -self.seq_len:]
            logits = self.forward(ctx, ctx_b, ctx_c)["logits"][:, -1] / temperature
            if top_k is not None:
                vals, idx = logits.topk(top_k, dim=-1)
                choice = torch.multinomial(F.softmax(vals, -1), 1)
                nxt = idx.gather(-1, choice)
            else:
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
            out_ids = torch.cat([out_ids, nxt], dim=1)
        return out_ids


def train_minimal():
    """Plumbing test only: random tokens and random labels."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    V, N, B = 256, 64, 4
    model = TripleStackPredictor(num_tokens=V, dim=128, depth=2, dim_head=32,
                                 heads=4, seq_len=N).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    ids_a, ids_b, ids_c = (torch.randint(0, V, (B, N), device=device) for _ in range(3))
    t_lab = torch.randint(0, 2, (B,), device=device)
    a_lab = torch.randint(0, 8, (B,), device=device)

    model.train()
    for step in range(20):
        opt.zero_grad()
        out = model(ids_a, ids_b, ids_c, t_lab, a_lab, return_loss=True)
        out["loss"].backward()
        opt.step()
    print(f"final loss {out['loss'].item():.4f}")

    gen = model.generate(torch.randint(0, V, (2, 16), device=device),
                         ids_b[:2], ids_c[:2], max_new_tokens=20)
    print("generated shape:", tuple(gen.shape))  # expect (2, 36)


if __name__ == "__main__":
    train_minimal()
