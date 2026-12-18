# hackathon — Swiss Credit-Card Customer & Payment Classification

Six-segment transaction-type customer segmentation (`High-Value / High-Engagement`, `Frequent Shoppers`, `Travel-Oriented`, `Everyday Spend`, `Declining Activity`, `Revolver`) backed by orthogonal payment behavior, spend persona discovery, and temporal drift diagnostics built to generalize from synthetic Swiss card datasets to unseen production data.

**[View the four visual reports](docs/reports/README.md)** · [PDF](docs/reports/ML_Reports.pdf) · Synthetic data only

## Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
uv run ruff check src tests
```

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the full solution architecture (system context diagrams, offline batch pipeline, real-time two-speed fraud/SPC streaming, Flowable BPMN 2.0 control plane, PostgreSQL 17 multi-resolution storage, API/SSE contract, and Traefik/Azure deployment topologies).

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

### 1 · Plain-English Overview — Seed Swiss Dataset
![Dashboard Overview](docs/screenshots/dashboard-overview.png)

### Cross-Dataset Comparison — Real UCI + Sparkov vs Seed Swiss
![UCI + Sparkov Comparison](docs/screenshots/dashboard-uci-compare.png)

### 2 · Customer Lookup, Recommended Actions & Plain-English Explanations
![Customer Lookup & Actions](docs/screenshots/dashboard-customers.png)

### 3 · Technical Proof — 2D Cluster Map, Adaptive Weights & 5-World Benchmark
![Technical Proof & Benchmark](docs/screenshots/dashboard-technical.png)

### Light Mode (Print / PDF Report) & Mobile View
![Light Mode](docs/screenshots/dashboard-light-mode.png)
![Mobile View](docs/screenshots/dashboard-mobile.png)

### Additional Scenario & Drill-Down Snapshots
- **Stress Scenarios vs Seed Swiss:**
  ![Recession Stress](docs/screenshots/snapshot-recession-stress.png)
  ![Affluent FX Skew](docs/screenshots/snapshot-affluent-fx.png)
  ![Abrupt Mid-Year Drift](docs/screenshots/snapshot-abrupt-drift.png)
- **Contract vs Real Payment Alluvial & Hidden-Risk Drill-Down:**
  ![Contract vs Real Payment Alluvial](docs/screenshots/snapshot-contract-alluvial.png)
  ![Hidden Risk Drill-Down (Full-Pay Struggling)](docs/screenshots/snapshot-hidden-risk-drilldown.png)
- **Full Blind 5-World Stress-Test Benchmark:**
  ![5-World Stress-Test Benchmark](docs/screenshots/snapshot-technical-benchmark.png)

## Documentation Contract

- [`docs/architecture.md`](docs/architecture.md) — end-to-end solution architecture, diagrams, data/control flows, security, and deployment topologies.
- [`docs/azure-hackathon-setup.md`](docs/azure-hackathon-setup.md) — Azure VNet, Workspace VM, H100 vLLM, and Web VM operator runbook.
- `SPEC.md` — WHAT the system does (data contract, 3-axis taxonomy, adaptive weighting, live/fraud contracts, eval bars).
- `AGENTS.md` — coordination & engineering rules.
- `.claude/skills/` — HOW-to skills adapted from `flap`.

## Offline model comparison

Run `uv run python -m hackathon.eval.comparison` from the project root.
Use `--seed 2026 --accounts 250 --repeats 5 --out out/comparison.json` to reproduce the
default experiment. Run `uv run pytest tests/test_ml_comparison.py` for focused checks.
See SPEC.md [EVAL-2] for interpretation. No database, live endpoint or customer data required.

### Pulse Bank comparison

Run `uv run python -m hackathon.eval.pulse` to write `out/pulse.json`.
Seeds 2026–2028 reproduce the initial comparison. Seeds 2029–2031 are a separate check.
The offline experiment never writes to the live API or changes alerts. See [EVAL-3].
