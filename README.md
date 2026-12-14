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

- **Data contract & denoiser:** `src/hackathon/contract/` — loads dir or `.zip`, auto-normalizes CHF vs Rappen, aligns transactions to billing cycles, denoises unknown codes/missing MCCs/whale spikes.
- **Synthetic stress-test generator (stdlib-only):**
  ```bash
  python3 src/hackathon/synth/generate.py --out out/baseline --scenario baseline --truth-out out/baseline_truth.csv
  ```
- **Public real-data adapter:** `src/hackathon/adapters/public_mapper.py` maps real UCI Credit Card Clients (+ optional Sparkov swipes) into the 7-table Swiss schema for generator-free testing.
- **Unified CI (`ci-lib` + GitHub Actions):**
  ```bash
  bash ci/contract.sh ci-light                 # lint + full pytest suite
  bash ci/contract.sh ci-heavy                 # + 5-scenario 250-account round-trip
  bash ~/ci-lib/gate/gate.sh ci-light          # local ci-lib verdict runner (ci/gate-verdict.json)
  ```
- **Production classifier CLI:**
  ```bash
  uv run hackathon-classify --in <dataset_dir_or_zip> --out <output_dir>
  ```
  Writes `classifications.csv`, `segment_profiles.csv`, `diagnostics.json`, `summary.md`, and self-contained interactive `dashboard.html`.
- **Multi-dataset interactive dashboard & Traefik deployment:**
  ```bash
  uv run python scripts/build_site.py
  docker compose -f docker/docker-compose.dashboard.yml up -d
  ```
  Builds `out/public_site/index.html` across Seed Swiss, Real UCI + Sparkov, Real UCI, and 5 synthetic shift worlds + blind benchmark, served at `https://hackathon.naumann.cloud`.
- **Blind multi-world benchmark:**
  ```bash
  uv run python -m hackathon.eval.benchmark
  ```

## Live Dashboard & Screenshots

Live public demo: **https://hackathon.naumann.cloud**

### Overview — Seed Swiss Dataset (KPIs, Cross-Dataset Shift Strip, 3-Axis Profiles, PCA Map & Contract Alluvial)
![Dashboard Overview](docs/screenshots/dashboard-overview.png)

### Cross-Dataset Comparison — Real UCI + Sparkov vs Seed Swiss (`Δpp`, JSD & Zero Hallucinated FX)
![UCI + Sparkov Comparison](docs/screenshots/dashboard-uci-compare.png)

### Matrix, Customer Profile Cards & L2-Balanced Adaptive Feature Weighting
![Analytics, Profiles & Adaptive Weights](docs/screenshots/dashboard-analytics-benchmark.png)

### Blind 5-World Stress-Test Benchmark & Interactive Account Explorer
![5-World Benchmark & Account Explorer](docs/screenshots/dashboard-benchmark-explorer.png)

### Executive Light Mode (Print / PDF Ready) & Mobile Responsive View
![Light Mode](docs/screenshots/dashboard-light-mode.png)
![Mobile View](docs/screenshots/dashboard-mobile.png)

## Documentation Contract

- `SPEC.md` — WHAT the system does (data contract, 3-axis taxonomy, adaptive weighting, eval bars).
- `AGENTS.md` — coordination & engineering rules.
- `.claude/skills/` — HOW-to skills adapted from `flap`.
