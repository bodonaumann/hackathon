# hackathon — Swiss Credit-Card Customer & Payment Classification

Behavioral payment classification, spend persona discovery, and temporal drift detection built to generalize from synthetic Swiss card datasets to unseen production data.

## Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
uv run ruff check src tests
```

## Architecture

- **Synthetic stress-test generator (stdlib-only):** `python3 src/hackathon/synth/generate.py --out out/baseline --scenario baseline`
- **Production classifier CLI:** `uv run hackathon-classify --in <dataset_dir_or_zip> --out <output_dir>`
- **Multi-world benchmark:** runs the classifier blind across 5 synthetic shift scenarios (`baseline`, `recession-stress`, `affluent-fx-skew`, `prod-dirty-noise`, `abrupt-drift`) plus the seed dataset.

## Documentation Contract

- `SPEC.md` — WHAT the system does (data contract, 3-axis taxonomy, adaptive weighting, eval bars).
- `AGENTS.md` — coordination & engineering rules.
- `.claude/skills/` — HOW-to skills adapted from `flap`.
