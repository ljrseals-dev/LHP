"""
Multi-GPU (DDP) training for LHP on the lhp_db.py export.

Each GPU reads its own fixed shard of the samples, with no overlap
between GPUs. Shards are reshuffled every epoch using a shared seed.

Run (1 machine, 4 GPUs):
  python -m lhp.db export lhp_train.pt --seq-len 64
  python -m lhp.db export lhp_val.pt --seq-len 64 --split val
  torchrun --nproc_per_node=4 -m lhp.ddp --train lhp_train.pt --val lhp_val.pt

Output is minimal: rank 0 prints one loss line per epoch and saves weights
locally. No telemetry, no per-sample logging.
"""

import argparse, os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from lhp.model import TripleStackPredictor

KEYS = ("ids_a", "ids_b", "ids_c", "theater_labels", "archetype_labels")


class LHPExport(Dataset):
    """One sample = aligned row from all five tensors."""
    def __init__(self, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        n = {len(d[k]) for k in KEYS}
        if len(n) != 1:
            raise ValueError("Export tensors have mismatched lengths.")
        self.d = d

    def __len__(self):
        return len(self.d["ids_a"])

    def __getitem__(self, i):
        return tuple(self.d[k][i] for k in KEYS)


def setup():
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    rank, local = dist.get_rank(), int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        return rank, torch.device("cuda", local)
    return rank, torch.device("cpu")


def run_epoch(model, loader, device, opt=None):
    model.train(opt is not None)
    loss_sum, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for batch in loader:
            a, b, c, t, k = (x.to(device, non_blocking=True) for x in batch)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss = model(a, b, c, t, k, return_loss=True)["loss"]
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            loss_sum += loss.item() * a.size(0)
            n += a.size(0)
    # Sample-weighted global mean across all GPUs.
    stat = torch.tensor([loss_sum, float(n)], device=device)
    dist.all_reduce(stat)
    return (stat[0] / stat[1].clamp(min=1)).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16, help="per GPU")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="lhp_weights.pt")
    args = p.parse_args()

    rank, device = setup()
    torch.manual_seed(args.seed)  # same init on every GPU

    train = LHPExport(args.train)
    sampler = DistributedSampler(train, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(train, batch_size=args.batch, sampler=sampler,
                        num_workers=2, pin_memory=device.type == "cuda")
    val_loader = None
    if args.val:
        val = LHPExport(args.val)
        val_loader = DataLoader(val, batch_size=args.batch,
                                sampler=DistributedSampler(val, shuffle=False),
                                pin_memory=device.type == "cuda")

    model = TripleStackPredictor(num_tokens=256, dim=128, depth=2, dim_head=32,
                                 heads=4, seq_len=args.seq_len).to(device)
    # Flip to True only if you hit "Expected to have finished reduction".
    model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                find_unused_parameters=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)  # new shuffle each epoch, still no overlap
        tr = run_epoch(model, loader, device, opt)
        va = run_epoch(model, val_loader, device) if val_loader else float("nan")
        if rank == 0:
            print(f"epoch {epoch:02d} | train {tr:.4f} | val {va:.4f}")

    if rank == 0:
        torch.save(model.module.state_dict(), args.out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
