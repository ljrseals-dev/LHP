# Les Prophéties Hierarchical Predictor (LHP)

A research prototype: three hierarchical Transformer stacks trained on
separate corpora, plus a C++ cost-ceiling planner for hyperparameter search.

**What this is not.** LHP does not predict the future and makes no claim of
forecasting accuracy. It is a creative and research tool for studying how
prophetic, political and sacred texts are structured.

## Components

| Path | Language | What it does |
|---|---|---|
| `lhp/model.py` | Python | Three-stack model (cipher A, statecraft B, sacred C) |
| `lhp/db.py` | Python | SQLite corpus + label store, exports training tensors |
| `lhp/ddp.py` | Python | Multi-GPU (DDP) training, one data shard per GPU |
| `planner/` | C++20 | `brute_genius_plan`-compliant planner: hard caps, registry-only objectives, cost-ceiling refusal |

## Model

- **Stack C (sacred, slow):** hierarchies `(1, 8, 16)`, trained on prophetic texts.
- **Stack B (statecraft, medium):** hierarchies `(1, 4, 8)`, trained on political speech.
- **Stack A (cipher, fast):** hierarchies `(1, 2, 4)`, trained on quatrains.

C and B are mean-pooled into context vectors and broadcast into A. They are
not added position by position, because the corpora don't line up.

### Honest limits

- The "hidden" states are projections of each stack's logits, not the
  transformer's internal states.
- `prior_bias` is a learned bias over the vocabulary. Nothing in it is
  archetypal until the training data makes it so.
- The theater and archetype heads are only as meaningful as their human
  labels. Random labels only test the plumbing.
- Tokens are raw bytes (vocabulary 256).
- Nostradamus published *Les Prophéties* in 1555. No "1200–1300" weights exist.

## Data

```bash
python -m lhp.db init
python -m lhp.db ingest A quatrains.txt --title "Les Prophéties" --year 1555 --license public-domain
python -m lhp.db ingest C prophets.txt --title "KJV Prophets" --year 1611 --license public-domain
python -m lhp.db ingest B speeches.txt --title "Speeches" --year 1960 --license <verify>
python -m lhp.db label 1 --theater 0 --archetype 4
python -m lhp.db export lhp_train.pt
python -m lhp.db export lhp_val.pt --split val
```

Labels: theater (0/1) and one of 8 archetypes (rise, hardening, crack,
collapse, judgment, exile, restoration, lesson). Only labeled quatrains are exported.

## Training

```bash
pip install -r requirements.txt
python -m lhp.model                       # single-process plumbing test
torchrun --nproc_per_node=4 -m lhp.ddp --train lhp_train.pt --val lhp_val.pt
```

## Planner (C++)

```bash
cd planner && make test && make demo
```

Rules enforced, matching the `brute_genius_plan` spec:

1. `nodes` must be 1–64. The combination count must be 1–10^9.
2. `objective` must be in a fixed registry. No caller code is ever run.
3. If the estimated cost is over `max_cost_usd`, the planner refuses: it returns no `plan_id`.
4. Planning never launches or spends anything.
5. Every refusal has the same shape: a reason and no `plan_id`.

Cost = combinations × GPU-hours per run × hourly rate. Splitting the work
across nodes changes wall-clock time, not total cost. The rates in
`planner/src/plan.cpp` are placeholders. Set them from your provider's
current pricing before trusting an estimate.

## Privacy

No telemetry. Nothing in the code logs content or identifiers. Saved plans
are local files that are removed after their time-to-live.

## Verification status

| Part | Status |
|---|---|
| `lhp/db.py` init/ingest/label/stats | Run on sample text |
| `lhp/model.py`, `lhp/ddp.py` | Syntax-checked only; needs PyTorch + GPUs |
| `planner/` | Not compiled here; run `make test` (GCC 11+/Clang 14+) |

Treat the first real run as the actual verification.

## License

MIT.
