# Specification (`hackathon`)

Living behavioral specification. Code, tests, and this file move in lockstep (see `.claude/skills/spec-sync/SKILL.md`).

---

## [DATA-1] Canonical 7-Table Schema

Input datasets are directories (or `.zip` archives) containing 7 UTF-8 comma-separated CSVs with header row and empty cell = null:

1. `customers.csv` (8 cols): `customer_id, first_name, family_name, birth_date, language_code, gender_code, branch_code, main_contact_id`
2. `accounts.csv` (21 cols): `institution_code, account_type_code, account_id, customer_id, credit_limit_amt, cash_limit_amt, current_cycle_nbr, preferred_cycle_day, number_active_cards, current_balance_amt, auto_status_code, manual_status_code, direct_debit_flag, open_date, payment_history, highest_payment_date, highest_payment_amt, guarantee_type_code, fixed_payment_code, travel_insurance_flag, segment_code`
3. `cards.csv` (29 cols): `card_id, account_id, customer_id, product, card_organization_code, card_number_hash, pan, card_status, plastic_status_code, plastic_id, plastic_issue_nbr, plastic_style_code, production_status_code, issue_date, valid_from_date, valid_to_date, embosser_name, currency_code, spending_limit_amt, cash_limit_amt, available_amt, transferable_credit_amt, holder_first_name, holder_family_name, holder_birth_date, branch_code, secure3d_enrolled, is_virtual, money_send_flag`
4. `account_statements.csv` (15 cols): `statement_id, account_id, statement_date, period_start_date, period_end_date, payment_due_date, currency_code, opening_balance_amt, total_debits_amt, total_credits_amt, closing_balance_amt, closing_min_payment_amt, credit_limit_amt, fixed_payment_code, statement_type_code`
5. `cleared_transactions.csv` (25 cols): `transaction_id, account_id, txn_type_code, txn_date, txn_currency, txn_amount, posting_currency, posting_amount, card_number_hash, debit_credit_code, mcc, on_statement_flag, txn_time, txn_description, posting_date, markup_pct, markup_amt, exchange_rate, authorization_code, merchant_id, merchant_name, merchant_city, merchant_country, terminal_id, dcc_flag`
6. `merchant_categories.csv` (4 cols): `mcc, category_name, mcc_group, group_name`
7. `txn_type_codes.csv` (5 cols): `institution_code, txn_type_code, description, type_group, debit_credit_code`

## [DATA-2] Monetary Unit Normalization (CHF vs Rappen)

The canonical dataset mixes CHF and Rappen (1/100 CHF):
- **CHF columns:** `accounts.credit_limit_amt`, `accounts.cash_limit_amt`, `accounts.highest_payment_amt`, `cards.*_amt`, `cleared_transactions.txn_amount`, `cleared_transactions.posting_amount`.
- **Rappen columns (divide by 100 → CHF):** `accounts.current_balance_amt`, ALL `account_statements.*_amt`.
- **Auto-verification invariant:** Loader checks median ratio of `account_statements.credit_limit_amt / accounts.credit_limit_amt` (expected `~100.0` if Rappen, `~1.0` if already CHF) and cross-checks `cards.available_amt + current_balance_chf ≈ accounts.credit_limit_amt` on active single-card accounts. Normalization adapts cleanly if production exports statements in CHF instead of Rappen, logging detected scale in the diagnostic report.

## [DATA-3] Denoising & Cycle Alignment

- **Multi-format Swiss ingestion:** UTF-8 BOM (`utf-8-sig`), auto-sniffed delimiter (`,`, `;`, `\t`), Swiss numeric parsing (apostrophe thousands, comma decimals), multi-format & DE/FR/IT month date parsing (fails loud on >2% parse errors), unique `account_id` enforcement, zip nested `sample/`/`__MACOSX/` filtering & 2 GiB uncompressed cap.
- **Dynamic `txn_type_codes.csv` role resolution:** Derives `txn_role` and `txn_semantic` from the dataset's own `txn_type_codes.csv` (`type_group`, `debit_credit_code`, description keywords) with `TXN_ROLE_MAP`/`TXN_SEMANTIC_MAP` fallback — zero hardcoded issuer-only assumptions.
- **Cycle alignment:** Aggregate transactions by `posting_date` (fallback `txn_date`) into deduplicated statement periods (`period_start_date..period_end_date`).
- **True reversal netting & net payments:** Net `spend_reversal` amounts out of cycle/MCC spend (floored at 0) and compute `pay_ratio` from `payment - payment_reversal` (`1080 - 1090`), preventing merchant refunds from inflating payment ratios or gross spend.
- **Currency & sign canonicalization:** Canonicalize `posting_amount` to magnitude + `posting_amount_signed` via `debit_credit_code`; compute FX share as `txn_currency != posting_currency` and split neighbor-country everyday EUR spend from long-haul/travel FX.
- **Unknown codes, missingness & outliers:** Unknown `txn_type_code` or missing `mcc` map cleanly to `UNKNOWN`; Winsorize extreme single-txn amounts using data-derived log-IQR fence while excluding `whale_spike_flag` from GMM persona clustering.

---

## [MODEL-0] Six Canonical Customer Segments (Issue #2)

Alongside the three underlying diagnostic axes (`payment_class`, `spend_persona`, `trajectory_class`), every account receives a primary business `customer_segment` (`CUSTOMER_SEGMENTS`), calibrated confidence `segment_conf`, and comma-separated `secondary_segments` (e.g., when a revolver also exhibits declining activity or travel affinity):

1. `HIGH_VALUE_HIGH_ENGAGEMENT`: High net spend (`spend_rel_log`, `spend_rank_pct`), frequent activity, stable multi-category spend (`spend_stability`, `mcc_entropy`).
2. `FREQUENT_SHOPPERS`: High share of retail (`30`) and e-commerce (`40`) spend (`mcc_retail_ecom_share`) with high purchase frequency.
3. `TRAVEL_ORIENTED`: Airline, hotel, and travel MCC activity (`50`/`51`, `mcc_travel_only_share`) paired with cross-border FX spend (`fx_txn_share`); dataset-level evidence-gated so 0%-FX / 0%-travel portfolios emit zero hallucinated travel accounts.
4. `DINING_EVERYDAY`: Restaurant, grocery, and everyday domestic food spend mix (`10`/`20`, `mcc_dining_grocery_share`).
5. `DECLINING_ACTIVITY`: Meaningful spend or frequency drop versus the customer's own historical baseline (`spend_velocity_ratio`, `freq_velocity_ratio`, `spend_slope_norm`).
6. `REVOLVER`: Customer does partial or no payments (`revolving_cycle_rate`, `missed_or_late_rate`, `interest_cycle_rate`, `late_fee_cycle_rate`, delinquency flags).

## [MODEL-1] Three-Axis Customer Classification Taxonomy

Every account is classified along three orthogonal behavioral axes (plus soft probabilities, confidence, outlier flag, and top-3 feature explanations):

1. **Axis A — Payment Behavior (`payment_class`):**
   - `TRANSACTOR`: consistently pays full balance; zero/negligible debit interest & delinquency.
   - `CONVENIENCE_REVOLVER`: mostly full payer with occasional partial payment cycles.
   - `CHRONIC_REVOLVER`: persistent carried balance, recurring partial/minimum payments, debit interest (`1010`).
   - `CASH_GAMBLING_STRESS`: elevated ATM cash advance (`1140`) and/or gambling (`1040` / MCC `7995`) paired with elevated utilization or credit stress.
   - `DELINQUENT_DISTRESSED`: repeated late/missed payment flags (`payment_history` containing `1`/`N`, `auto_status_code=DQPD`, payment reversals `1090`, fee cascade `1060`).
2. **Axis B — Spend & Usage Persona (`spend_persona`):**
   - `EVERYDAY_DOMESTIC`: regular domestic groceries, dining, transport, TWINT (`1160`).
   - `AFFLUENT_TRAVEL_FX`: elevated spend-to-portfolio rank, high travel/luxury MCC share, multi-currency FX & DCC (`dcc_flag`).
   - `DIGITAL_ECOM`: high e-commerce (`5964`/`5999`), subscriptions (`4814`/`4899`), virtual card usage.
   - `COMMERCIAL_BUSINESS`: business-like ticket/MCC profile (inferred purely behaviorally; `segment_code` used only for post-hoc validation, never leaked into cluster fit).
   - `LOW_ACTIVITY_DORMANT`: sparse or near-zero organic transaction activity.
3. **Axis C — Temporal Trajectory (`trajectory_class`):**
   - `STABLE`: consistent spend velocity and payment discipline across cycles.
   - `GROWING`: sustained positive spend/frequency slope.
   - `SILENT_ATTRITION`: sustained negative spend/frequency slope (H2 decay / rising dormancy).
   - `EMERGING_STRESS`: deteriorating payment ratio, rising utilization slope, or onset of revolving/cash/late signals in recent cycles.

## [MODEL-2] Shift-Invariant Features & Adaptive Weighting

- **No static contract leakage:** `fixed_payment_code`, `product`, `segment_code`, `branch_code`, `language_code`, `gender_code`, `travel_insurance_flag`, `guarantee_type_code` are excluded from behavioral cluster fitting; emitted only in post-hoc segment profile cross-tabs.
- **Scale & horizon invariance:** Disjoint MCC shares, log-relative spend (`spend_rel_log`), `spend_to_limit_ratio`, full DPD severity (`1..9`, `N`, `D`, `C`) with recency decay, total-window Theil-Sen slopes with short-history shrinkage, symmetric frequency velocity, and bounded `[-3.5, 3.5]` robust standardization (no post-clip re-inflation).
- **Collinearity-penalized block-balanced adaptive weighting:** Derived unsupervised per target dataset across all 5 blocks (`payment_discipline`, `credit_stress`, `spend_mix`, `channel_fx`, `trajectory`) using min-support `>= 3` (preserves rare `<1%` delinquency flags), non-Gaussian/peer signal score, collinearity shrinkage (`|r| > 0.85`), and exact L2 block normalization (`Σw² = 1`). Wired into all 3 classification axes.
- **BIC-selected gated persona discovery:** Axis B selects `k ∈ [2..7]` via GMM BIC (`75%` GMM + `25%` gated directional prior), maps discovered clusters independently with cosine threshold `>= 0.15` and feature-presence gates (allows empty canonical personas when absent, e.g., zero `AFFLUENT_TRAVEL_FX` on 0%-FX portfolios), subsampled `silhouette_score` (`<=5,000`), and MAD-based density outlier flagging.

---

## [SYNTH-1] Synthetic Generator & Variation Clusters

- `src/hackathon/synth/generate.py` uses **Python 3 standard library only**.
- CLI flags: `--customers` (default `500`), `--months` (default `12`), `--end` (default `2026-11`), `--seed` (default `2026`), `--out` (folder), `--sample N` (optional N-row sample per table in `<out>/sample/`), `--scenario` (default `baseline`), `--truth-out PATH` (optional isolated CSV path strictly outside `--out`).
- **5 Variation-Cluster Scenarios:**
  1. `baseline` — Swiss portfolio baseline matching [DATA-1]/[DATA-2].
  2. `recession-stress` — 2× revolver & delinquency prevalence, lower discretionary spend.
  3. `affluent-fx-skew` — 1.65× spend scale, heavy FX/travel/luxury, higher commercial share.
  4. `prod-dirty-noise` — shares exact latent accounts/truth with `baseline` for the same seed, plus missing MCCs/times, unknown `txn_type_code` (`9999`), posting lags, elevated reversals, and one-off whale spikes.
  5. `abrupt-drift` — strong mid-year behavioral switches (transactor→revolver, active→attrition).

## [SYNTH-2] External Public Dataset Adapters

- `src/hackathon/adapters/public_mapper.py` maps real **UCI Default of Credit Card Clients** (`UCI_Credit_Card.csv`, 30k real accounts with 6-month limits, bills, payments, and delinquency codes) — optionally paired with **Sparkov** swipe streams (`SPARKOV_TO_MCC`) — into the canonical 7-table Swiss schema for generator-free testing.

## [CI-1] Unified `ci-lib` & GitHub Actions Contract

- `ci/manifest.env` + `ci/contract.sh` implement the `ci-lib` workspace contract (`ci-light`, `ci-heavy`, `ci-nightly`), runnable locally via `bash ~/ci-lib/gate/gate.sh ci-light` (producing `ci/gate-verdict.json`), ready for GitHub Actions (`ci/github-ci.example.yml` → `.github/workflows/ci.yml` once PAT has `Workflows: write`), and ready for local Gitea + `ci-ops` onboarding without rewrite.

---

## [EVAL-1] Multi-World Benchmark Bars

Every model revision is scored blind (ground truth withheld from training/fitting) across all 5 scenarios:
- **Hidden-label accuracy:** Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), and macro-F1 on the 6 Canonical Customer Segments (`>=0.75`), Payment Behavior (`>=0.75`), Spend Persona (`ARI >= 0.80`), and Trajectory (`>=0.80`) axes, plus `SILENT_ATTRITION` and `EMERGING_STRESS` Recall & Precision.
- **Noise invariance:** Agreement (ARI / label-match rate) between clean `baseline` and its noisy twin `prod-dirty-noise` (same seed) across all 6-segment and 3-axis outputs (`>=0.85` 6-segment & spend, `>=0.90` pay).
- **Scale invariance:** Agreement between `baseline` and `1.8×` rescaled CHF twin (`>=0.98` pay, `>=0.95` 6-segment/spend/traj).
- **Bootstrap stability:** Mean ARI across resampled fits on target dataset (including `full_dataset.zip` and real UCI 500).

## [REPORT-1] Interactive Visual Dashboard & Printable Report

- `src/hackathon/report/dashboard.py` renders a zero-dependency single-file interactive HTML/SVG/Canvas dashboard (`dashboard.html` per CLI run, or multi-dataset portfolio site via `scripts/build_site.py`):
  - Multi-dataset switcher + `Compare vs` baseline reference with Jensen-Shannon Divergence (`JSD`), per-account normalized KPI deltas, and All-Worlds 100% category-shift strips.
  - Contract vs Actual Payment Behavior alluvial flow with exact `Hidden Risk` (`FULL` + stressed payment) and `Silent Good-Payer` (`MINP` + `TRANSACTOR`) click-through drill-down.
  - HiDPI 2D PCA cluster map with pixel-space 68% covariance ellipses, collision-free centroid pills, semantic biplot pole labels, and click-to-open Customer View drill-down.
  - 3-mode (`Count` / `Risk Lift O/E` / `CHF Exposure`) Payment × Spend matrix, L2-normalized adaptive weight delta visualizer with `drop_reasons`, blind 5-world dot-range benchmark, Light/Dark toggle, and print-safe PDF stylesheet.
  - **Customer View & Multi-Structure Drill-Down (`#explorerViewToggle`, `#customerDetailView`):** Aggregates the 7-table hierarchy (`customers → accounts → cards` + per-card organic spend from `cleared_transactions`) across the full dataset (`portfolio` customer/structure KPIs: `total_customers`, `owner_customers`, `coholder_only_customers`, `multi_account_customers`, `multi_structure_customers`, `multi_card_accounts`, `shared_accounts`, `total_cards`, `private_tla_count`, `commercial_tla_count`, `haka_count`, `second_card_count`, `zuka_count`, `kost_count`, `kost_explicit_accounts`). Derives Swiss card issuing hierarchy per account: **Private (`PRIVATE`)** maps `L1 TLA → HAKA` (main physical owner card) + `2.KA` (secondary owner cards) + `ZUKA` (partner cards); **Commercial (`COMMERCIAL`)** maps up to 4 levels (`L1 TLA → L2–L4 KOST → HAKA`, all commercial cards classified `HAKA`, using explicit optional `kost_path`/`kost_l2..l4`/`cost_center_code` columns when present or `cards.branch_code` as L2 `KOST` proxy when absent). `Customer Lookup` defaults to **Customer View** alongside toggleable **Account View**, includes `#fStructType` hierarchy filtering and `Multi-Structure` preset, and opens a Customer 360° drill-down panel (`window.openCustomerDrilldown` / `window.openCustomerByAccount`, wired from PCA scatter dots and Live Monitor account links) rendering the nested `TLA → KOST → HAKA / 2.KA / ZUKA` tree, stacked per-structure breakdowns, co-holder cross-customer pivots, and view-aware RFC-4180 CSV export with formula-injection protection.

## [DEPLOY-1] Public Dashboard Deployment (Traefik on `hp04`)

- `docker/docker-compose.dashboard.yml` + `docker/nginx.conf` serve `out/public_site/index.html` from a hardened read-only `nginxinc/nginx-unprivileged:1.27-alpine` container (`:8080`, `cap_drop: ALL`, zero `cap_add`, `/healthz` healthcheck, resource limits, log rotation, `=404` on unknown routes, CSP/nosniff/DENY/Permissions-Policy headers, gzip) on `docker_discovery` with Traefik `Host(\`hackathon.naumann.cloud\`)` and ACME `mytlschallenge`.
- **Production data guard:** Public unauthenticated deployment is strictly for synthetic and public benchmark datasets; real issuer production runs require Traefik auth middleware and pseudonymized `account_id`s (or `--no-dashboard`).

---

## [STORE-1] Live Contracts & PostgreSQL 17 Multi-Resolution Event Store

- **Frozen wire contracts (`src/hackathon/live_contracts.py`):** Immutable (`frozen=True, slots=True`) dataclasses with strict validation, defensive `to_dict()` / `from_dict()` serialization, and round-tripped `GOLDEN_FIXTURES`: `TxnEvent`, `SeriesBucket`, `SeriesResponse`, `PortfolioSnapshotEvent`, `AlertCaseEvent`, `BpmnStateEvent`, `ControlCommand`, `IngestResult`, `FraudSurgeEvent`, and `FraudWaveCommand` (see `[FRAUD-1]`).
- **Allowlisted enums & bucket ladder:**
  - `ALLOWED_SCENARIOS = ("baseline", "recession-stress", "affluent-fx-skew", "prod-dirty-noise", "abrupt-drift", "fraud-wave")`.
  - `ALLOWED_RESOLUTIONS = ("1s", "10s", "1m", "5m", "1h", "1d", "cycle")` with `BUCKET_MS_MAP` (`1s`: `1_000`, `10s`: `10_000`, `1m`: `60_000`, `5m`: `300_000`, `1h`: `3_600_000`, `1d`: `86_400_000`, `cycle`: `0`) and `MAX_SERIES_POINTS = 500`.
  - `select_resolution_for_span(span_ms)` operational mapping: `<= 120_000` (2m) → `1s`, `<= 1_800_000` (30m) → `10s`, `<= 43_200_000` (12h) → `5m`, `<= 1_209_600_000` (14d) → `1h`, `> 1_209_600_000` → `1d`.
  - `ALLOWED_ALERT_TYPES = ("HIDDEN_RISK", "REVOLVER", "EMERGING_STRESS", "SILENT_ATTRITION", "DRIFT_SPIKE", "FRAUD_SIGNATURE", "FRAUD_SURGE")`, `ALLOWED_SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")`, `ALLOWED_BPMN_STATUSES = ("STARTED", "COMPLETED", "GATEWAY_TAKEN", "FAILED")`, `ALLOWED_CONTROL_ACTIONS = ("switch_scenario", "trigger_bpmn", "trigger_fraud_wave")`, `ALLOWED_CHANNELS = ("hackathon_events",)`.
- **Repository protocol & parity (`src/hackathon/store/`):** `EventStore` Protocol implemented identically by `PostgresStore` (`psycopg` v3 + `psycopg_pool.ConnectionPool`, parameterized queries + allowlisted identifiers only) and thread-safe `InMemoryEventStore` (used in DB-less CI).
- **PostgreSQL 17 schema:**
  - `raw_events`: `seq_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY` (strictly monotonic cursor; may contain gaps after conflict skips or rollbacks), `event_id TEXT NOT NULL UNIQUE`, `ts_ms BIGINT`, event metadata, `payload JSONB`; indexed with `BRIN (ts_ms, seq_id)` and B-tree `(account_id, ts_ms)`.
  - Additive rollup tables `rollup_10s`, `rollup_1m`, `rollup_1h`, `rollup_1d` (`PRIMARY KEY (bucket_ms, dim_key)`, secondary index `(dim_key, bucket_ms)`) and `rollup_cycle` (`PRIMARY KEY (cycle_ym, dim_key)`, secondary index `(dim_key, cycle_ym)`), storing sufficient statistics (`txn_count`, `spend_sum`, `spend_sq_sum`, `reversal_sum`, `fx_count`, `stress_count`, `min_amt`, `max_amt`) for `dim_key ∈ {"ALL", "scenario:<scenario>", "mcc:<mcc_group>"}`.
  - State & audit tables: `account_live_state`, `portfolio_snapshots`, `alert_cases`, `bpmn_runs`.
  - Canonical 7-table CSV schema + CHF views: `PostgresStore.init_schema()` also creates `merchant_categories`, `txn_type_codes`, `customers`, `accounts`, `cards`, `account_statements`, `cleared_transactions`, `accounts_chf`, and `account_statements_chf` idempotently; `import_dataset_zip()` bulk-loads `.zip`/CSV dirs idempotently (`COPY` staging + `ON CONFLICT DO NOTHING`), `fetch_canonical_accounts()` seeds `LiveEventGenerator` on `LiveRuntime.start()` with real canonical `account_id`s, limits, contracts, and Swiss branch cities when populated, and `canonical_dataset_summary()` exposes counts + CHF view aggregates.
- **Atomic ingest & transactional `LISTEN/NOTIFY`:** `ingest_batch(events, notify=True)` inserts into `raw_events ... ON CONFLICT (event_id) DO NOTHING RETURNING seq_id, event_id`, updates all 5 rollup tiers strictly for newly inserted rows (preventing duplicate double-counting), and executes `SELECT pg_notify('hackathon_events', '{"count":...,"max_seq":...,"min_seq":...}')` (<8000 B) inside ONE transaction — guaranteed zero ghost notifications or orphan rollups on rollback.
- **MVCC series queries:** `query_series(from_ms, to_ms, resolution, dim_key="ALL", max_points=500)` reads `watermark_seq_id` and series buckets inside a single `REPEATABLE READ READ ONLY` transaction; `1s` aggregates `raw_events`, `5m` additively re-buckets `rollup_1m`, `10s`/`1m`/`1h`/`1d`/`cycle` read pre-aggregated tables; `max_points` clamps to `[1, 500]` keeping the latest buckets in ascending `t` order with `truncated=True` when capped.
- **Retention tiers (`prune_retention(now_ms)`):** Batched deletes drop `raw_events` >24h, `rollup_10s` >7d, `rollup_1m` >30d, `rollup_1h` >2y (730d); `rollup_1d` and `rollup_cycle` are kept forever.

## [STREAM-1] Live Synthetic Producer & Rolling-Window Re-Scoring Worker

### Generator & Backfill

- **Module (`src/hackathon/stream/generator.py`):** Implements `LiveEventGenerator`, `EventSink`, `HttpIngestSink`, `CallableSink`, and `validate_rate` reusing `SCENARIOS`, `PERSONA_PROFILES`, `MERCHANT_CATEGORIES`, `MERCHANTS_BY_MCC`, `SWISS_CITIES`, `FOREIGN_DESTS`, and `generate_dataset` directly from `src/hackathon/synth/generate.py` (preserving `generate.py`'s stdlib-only invariant).
- **Historical Backfill mode (`generate_backfill`, `run_backfill`):** Generates multi-month canonical history (default `months=12`, `accounts=120`) via `generate_dataset`, maps codes/MCCs via `[DATA-3]` (`TXN_ROLE_MAP`, `TXN_SEMANTIC_MAP`, `MCC_TO_GROUP`), bounds all timestamps `<= end_ts_ms`, sorts chronologically, assigns idempotent IDs `bf-<scenario>-<seed>-<txn_id>`, and dispatches in bounded batches (`batch_size=2000`, `broadcast=False`) to populate `1d` and `cycle` rollups on boot.
- **Live Stream mode (`next_batch`, `run_live`, `switch_scenario`):** Deterministic PRNG seeded by `(seed, scenario, start_ts_ms)` emitting unique `live-<seed>-<scenario>-<start_ts_ms>-<seq>` `TxnEvent` ticks with strictly monotonic `ts_ms`, realistic Swiss merchant/FX/stress/dirty-noise profiles, and thread-safe live scenario switching (`switch_scenario(name)` validated against `ALLOWED_SCENARIOS` without resetting monotonic timestamps or account identities).
- **Rate policy (operational parameters):** Default `DEFAULT_RATE_PER_SEC = 2.0`, hard cap `MAX_RATE_PER_SEC = 25.0`; finite rates `> 25.0` clamp to `25.0`; non-positive (`<= 0`), `NaN`, or `±inf` raise `ValueError`; non-numeric/`bool` raise `TypeError`.
- **Dual transport sinks (zero DB coupling):** `HttpIngestSink(base_url, token, timeout_s=10.0, max_retries=3, backoff_s=0.2)` posts `{"events": [...]}` to `POST <base_url>/api/ingest/events?broadcast=true|false` via stdlib `urllib.request` with `X-Ingest-Token`, exponential backoff retries on 5xx/`URLError` (no retry on 4xx), returning `{accepted, deduped, watermark_seq_id}`; `CallableSink(fn)` invokes `fn(events, broadcast=broadcast)` in-process.
- **CLI (`python -m hackathon.stream.generator`):** Supports `--mode backfill|live`, `--base-url`, `--token`, `--scenario`, `--rate`, `--months`, `--accounts`, `--seed`, `--max-batches`, `--batch-size`, and `--end-ts-ms`.

### Two-Speed Scorer & Alerts

- **Fast path (`TwoSpeedScorer.score_batch`, `src/hackathon/stream/scorer.py`, `< 5 ms`):** Thread-safe per-account live counters (`cycle_spend_chf`, `cycle_txn_count`, `stress_txn_count`, `fx_txn_count`, `reversal_chf`, `last_ts_ms`, `acute_stress_flag`, `current_segment`, `payment_class`, `spend_persona`, `trajectory_class`) with zero sklearn/`fit_predict` calls on the ingest hot path. Flags `acute_stress_flag` using scale-invariant dimensionless ratios (`stress_txn_count / cycle_txn_count`, `reversal_chf / max(cycle_spend_chf, reversal_chf)`, `cycle_spend_chf / credit_limit_amt`) against cached portfolio median + `3 × 1.4826 × MAD` dispersion (zero hardcoded CHF cutoffs). Persists live state via `account_state_dicts()` / `sync_account_states(store)`.
- **Slow path (`TwoSpeedScorer.refit_portfolio`):** Debounced (`debounce_s=30.0`, configurable `30-60s`, bypassable via `force=True`) and thread-safe for worker-thread execution. Fetches a consistent rolling window (`store.fetch_events_window` + `store.current_watermark`), materializes a canonical in-memory `DatasetBundle` with double-entry cycle statements (`statement_math_ok_rate == 1.0`), and delegates 100% of feature extraction and classification to `hackathon.features.extract_features` + `hackathon.model.CustomerClassifier.fit_predict` (zero duplicated classifier math). Emits `PortfolioSnapshotEvent` with all 6 `CUSTOMER_SEGMENTS`, all 3 diagnostic axes, `hidden_risk_count`, `emerging_stress_count`, base-2 Jensen-Shannon Divergence `jsd_vs_baseline ∈ [0.0, 1.0]` against cached baseline distribution, and per-account `AccountTransition` records (`HIDDEN_RISK`, `REVOLVER`, `EMERGING_STRESS`, `SILENT_ATTRITION`).
- **Drift threshold derivation & transition-only alerts (`src/hackathon/stream/alerts.py`):** `derive_jsd_threshold(baseline_jsd_samples)` derives the `DRIFT_SPIKE` cutoff as `median + 3 × max(1.4826 × MAD, std_floor)` (clamped to `[0.01, 0.95]`), with documented operational fallback `DEFAULT_JSD_THRESHOLD = 0.05` when fewer than 3 baseline JSD windows exist. `AlertDetector(cooldown_s=300.0)` emits `AlertCaseEvent` strictly on newly entered account risk states (`HIDDEN_RISK`, `REVOLVER`, `EMERGING_STRESS`, `SILENT_ATTRITION`) or portfolio `DRIFT_SPIKE` threshold crossings, enforcing `(account_id, alert_type, cooldown_s)` deduplication so unchanged or flapping accounts never flood alerts or BPMN runs; exiting and re-entering after cooldown emits a fresh case.

## [BPMN-1] Flowable 7.x BPMN 2.0 Control Plane (`portfolioMonitor`)

- **Process definition (`workflows/portfolio_monitor.bpmn20.xml`):** Standard Flowable 7.x BPMN 2.0 XML (`process id="portfolioMonitor" isExecutable="true"`, `xmlns:flowable="http://flowable.org/bpmn"`) orchestrating the **control plane** only (triggered on timer, JSD drift spike, or admin scenario switch — NEVER per raw transaction).
- **Zero-Java built-in HTTP service tasks (`flowable:type="http"`):**
  1. `startMonitor` → `gather_window` (`POST ${apiBaseUrl}/internal/bpmn/gather`)
  2. `validate_and_drift` (`POST ${apiBaseUrl}/internal/bpmn/validate_drift`, `responseVariableName=validateDriftResult`, `saveResponseVariableAsJson=true`, `end` executionListener projecting `driftSpike`)
  3. `reclassify_portfolio` (`POST ${apiBaseUrl}/internal/bpmn/reclassify`, `responseVariableName=reclassifyResult`, `saveResponseVariableAsJson=true`, `end` executionListener projecting `newAlertCount`)
  4. `alert_or_drift_gate` (`exclusiveGateway`, `default="flow_normal"`, Flowable JUEL alert flow `flow_alert`: `${driftSpike == true || newAlertCount > 0}`):
     - Default normal branch (`flow_normal`): `publish_snapshot` (`POST ${apiBaseUrl}/internal/bpmn/publish_snapshot`) → `endNormal`
     - Alert branch (`flow_alert`): `triage_alerts` (`POST ${apiBaseUrl}/internal/bpmn/triage_alerts`) → `review_triaged_alerts` (`userTask`, `candidateGroups="responders,operators,admins"`) → `endAlert`
- **Clearing exception process (`workflows/clearing_exception.bpmn20.xml`):** `clearingExceptionReview` starts automatically when a daily clearing batch reports `unmatched_count > 0`, opening `resolve_clearing_exception` (`userTask`, `candidateGroups="operators,admins"`) → `endClearingResolved`.
  - Every HTTP task sends `Content-Type: application/json` and `X-Internal-Bpmn-Token: ${internalToken}`, passes `{"processInstanceId":"${execution.processInstanceId}","scenario":"${scenario}","trigger":"${trigger}"}`, and uses operational timeout `15000` ms (`DEFAULT_TIMEOUT_S = 15.0`).
- **Flowable REST client (`src/hackathon/workflow/flowable_client.py`):** Async `httpx.AsyncClient` wrapper (`FlowableClient`) exposing `health()`, idempotent `deploy_process()` (`enableDuplicateFiltering=true`, `deploymentName="hackathon-portfolio-monitor"`), `start_process()` (typed Flowable variables array returning `processInstanceId`), and `get_process_trace()` (ordered `historic-activity-instances`), raising sanitized `FlowableError` with zero secret leakage.
- **Pure Python task handlers (`src/hackathon/workflow/handlers.py`):** `BpmnTaskHandlers` + `BpmnRuntimeDelegate` / `BpmnCallbackDelegate` back all 5 `/internal/bpmn/*` endpoints, emit ordered `BpmnStateEvent` records (`STARTED`, `COMPLETED`, `GATEWAY_TAKEN`, `FAILED`) with secret-key stripping, and enforce deterministic banking action triage (`ALERT_ACTION_MAP`, `map_alert_action`, `triage_alert_cases`):
  - `HIDDEN_RISK` / `REVOLVER` → `"Credit Limit & Direct-Debit Review"`
  - `EMERGING_STRESS` → `"Early-Warning Outreach"`
  - `SILENT_ATTRITION` → `"Retention Offer"`
  - `DRIFT_SPIKE` → `"Portfolio Risk Committee Escalation"`
- **Ponytail upgrade path:** Synchronous HTTP service tasks assume ~10–30 s callback completion (`# ponytail:` ceiling); long-running ML jobs upgrade to Flowable `external-worker` tasks (`flowable:type="external-worker"`) without BPMN graph or PostgreSQL schema changes.

## [API-1] Live Starlette API, SSE Hub & Control Plane

- **ASGI application (`src/hackathon/server/app.py`):** Starlette app created via `create_app(runtime, *, config)` and env factory `build_app_from_env()` (`uvicorn hackathon.server.app:build_app_from_env --factory --host 0.0.0.0 --port 8000`).
- **Endpoints & validation:**
  - `GET /api/health` → `200` (`503` if DB health fails) returning `{status, db, flowable: "ok"|"disabled"|"degraded", server_ts_ms, scenario, sse_clients, fraud_surge_state, canonical_accounts}`.
  - `GET /api/dataset/summary` → `200` returning `{loaded, counts, accounts_chf, statements_chf, server_ts_ms}` aggregated live from the 7 canonical tables & CHF views.
  - `GET /api/reference/mccs` → `200` returning ISO 18245 + DB `merchant_categories` lookup (`{mccs, groups}`) so UI ticker, fraud drivers, and authorizations render human category names instead of raw numeric MCC codes.
  - `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `GET|PUT /api/profile` → delegates credential check to Process Inspector BFF (`/api/me`, `viewer`/`responder`/`operator`/`admin` ladder), issues `HttpOnly; SameSite=Lax` HMAC-signed `hackathon_session` cookie, and persists user profile preferences in PostgreSQL `user_profiles`. Control endpoints accept either `OPERATOR`+ session or legacy `X-Admin-Token`.
  - `GET /api/clearing/status`, `POST /api/clearing/run`, `GET /api/sim/status`, `POST /api/sim/speedup` → live generated transactions enter `authorized_transactions` (`PENDING`), advance on simulated clock (`speedup ∈ {1, 60, 3600, 14400, 86400}`), and daily clearing files match & move rows into `cleared_transactions` (`clearing_batches` audit log). `GET /api/clearing/status` requires sign-in (`401` anonymous).
  - `GET /api/tasks`, `POST /api/tasks/{task_id}/{claim|unclaim|complete}`, `GET /api/inspector/overview`, `GET /api/inspector/instances/{engine_id}/{instance_id}` → live Flowable human task list (`401` anonymous; `RESPONDER`+ mutations) and integrated `x3kcl/process-inspector` overview & instance drill-down (`401` anonymous). In the UI, `#tab-tasks`, `#tab-inspector`, `#liveLockBtn`, fraud/hidden-risk/stress KPIs, BPMN trace, active alert cases, fraud surge banner, and the clearing pipeline stay hidden until authenticated.
  - `GET /api/snapshot` → `200` returning `{snapshot, alerts, bpmn_trace, watermark_seq_id, server_ts_ms, scenario}`.
  - `GET /api/series?from=<ms>&to=<ms|now>&bucket=<auto|1s|10s|1m|5m|1h|1d|cycle>&dim=ALL&max_points=300` → strict `400` validation (`from < 0`, `from/to > 4_102_444_800_000` [2100-01-01Z], `from >= to`, invalid `bucket`, `max_points <= 0` or non-int, invalid `dim` prefix/chars); `bucket=auto` uses `select_resolution_for_span(to - from)`; `max_points` clamps to `[1, 500]`; returns `SeriesResponse.to_dict()` with `watermark_seq_id` and `server_ts_ms`.
  - `GET /api/stream?dim=ALL` → SSE stream (`Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`); supports `dim ∈ {"ALL", "scenario:<name>", "mcc:<group>"}` and `Last-Event-ID` header or `?last_event_id=`; returns `503` + `Retry-After: 5` when at `MAX_SSE_CLIENTS`.
  - `POST /api/ingest/events?broadcast=true|false` → auth via `X-Ingest-Token` (`hmac.compare_digest`; `403` when secret unset/wrong, `401` when missing); accepts JSON `{"events": [...]}` or NDJSON (`<= 4 MB` → `413`, `<= 5000` events → `400`); validates all `TxnEvent`s before atomic `store.ingest_batch` + fast-path `TwoSpeedScorer.score_batch`; returns `{accepted, deduped, watermark_seq_id}`.
  - `POST /internal/bpmn/{gather,validate_drift,reclassify,publish_snapshot,triage_alerts}` → auth via `X-Internal-Bpmn-Token` (`hmac.compare_digest`; `<= 256 KB` → `413`); runs `BpmnTaskHandlers`, persists `BpmnStateEvent` / `PortfolioSnapshotEvent` / `AlertCaseEvent`, and broadcasts `bpmn_state`, `model_snapshot`, and `alert` via `store.notify_channel`.
  - `POST /api/control/scenario` & `POST /api/control/bpmn/trigger` → auth via `X-Admin-Token` (`hmac.compare_digest`; fail-closed `403` when `ADMIN_TOKEN` unset, `401` missing, `403` invalid); body strictly capped `<= 1024 B` (`413`); `scenario` allowlisted against `ALLOWED_SCENARIOS` (`400`); triggers Flowable `portfolioMonitor` via `FlowableClient.start_process` with graceful in-process fallback when Flowable is disabled or unreachable.
- **SSE Hub (`src/hackathon/server/sse.py`) & PG `LISTEN/NOTIFY`:**
  - Single dedicated background listener task (`store.listen_channel("hackathon_events")` with exponential reconnect backoff `0.25s..5s`) advances cursor from NOTIFY `min_seq` (isolating `broadcast=false` backfills), hydrates `[min_seq..max_seq]` via `fetch_events_after`, and fans out `tick`, `model_snapshot`, `alert`, and `bpmn_state` frames (hydrating compact pointer notifications from the store when inline `data` is omitted). Never opens a DB connection per SSE client.
  - Operational parameters: `DEFAULT_MAX_SSE_CLIENTS = 100`, bounded per-client `asyncio.Queue(maxsize=256)`, `DEFAULT_REPLAY_CAP = 2000`, keepalive `: keepalive\n\n` every `15.0s`.
  - **Gapless `Last-Event-ID` resume:** registers subscriber queue first → emits `hello` (`server_ts_ms`, `watermark_seq_id`, `scenario`) → if `K > watermark` emits `resync` (`reason="cursor_ahead"`) and resets cursor to `watermark`; if `watermark - K > replay_cap` emits `resync` (`reason="gap_exceeded"`); else replays missed events `> K` matching `dim` → drains live queue skipping `seq_id <= last_sent_seq` (zero duplicates). Full per-client queues mark the subscriber dropped, emit `resync` (`reason="slow_client"`), and close cleanly without blocking the publisher.
- **Runtime lifecycle (`src/hackathon/server/runtime.py`):** `ServerConfig.from_env()` loads `DATABASE_URL`, `FLOWABLE_URL`, `FLOWABLE_USER`, `FLOWABLE_PASSWORD`, `API_INTERNAL_URL`, `INGEST_TOKEN`, `ADMIN_TOKEN`, `INTERNAL_BPMN_TOKEN`, `MAX_SSE_CLIENTS`, `DEMO_GENERATOR_ENABLED`, `DEMO_RATE_PER_SEC`, `DEMO_BACKFILL_MONTHS`, `DEMO_BACKFILL_ACCOUNTS`, `MONITOR_INTERVAL_S`, and `RETENTION_INTERVAL_S`. `LiveRuntime` manages `EventStore`, optional `FlowableClient` (idempotent `deploy_process` with degraded fallback), `LiveEventGenerator` (optional backfill-on-empty-DB + live ticks), `TwoSpeedScorer`, `AlertDetector`, `BpmnTaskHandlers`, `SseHub`, periodic monitor/retention loops, and graceful shutdown.

## [LIVE-UI-1] Real-Time Multi-Resolution Live Operations Dashboard

- **Live-first tab order, URL routing & offline zero-break fallback (`src/hackathon/report/live_ui.py` mounted in `dashboard.py`):** Renders `<button class="tab-btn" id="tab-live" data-tab="live" hidden>` (`Live Monitor`) first in `.tabs` before `Overview`, `Customer Lookup`, and `Technical Proof`, plus `<div class="tab-panel" id="panel-live">`, keeping standalone `dashboard.html` offline-safe (landing on `Overview` with `#tab-live` hidden and zero console errors). All tabs are URL-addressable via hash (`#live`, `#overview`, `#customers`, `#technical`) and query (`?tab=<name>`) with `history.pushState`/`replaceState` and `hashchange`/`popstate` listeners. When `location.protocol !== "file:"`, probes `GET /api/health` (`cache: "no-store"`, `AbortSignal.timeout(1500)`); HTTP 200 unhides `#tab-live` and auto-activates `Live Monitor` (`#live`) unless the user explicitly requested or clicked another tab.
- **Continuous semantic zoom canvas (zero-dependency HiDPI DPR `<canvas>`):** Clamps visible time domain `[tStart, tEnd]` to `[10_000, 365 * 86_400_000]` ms (`10s` to `12m`) with `tEnd <= serverNow()` (`clockOffset = server_ts_ms - Date.now()`). Supports cursor-anchored wheel zoom (`k = Math.exp(deltaY * 0.0015)`), 2-finger `PointerEvent` pinch zoom, horizontal drag pan, bidirectionally synced keyboard-accessible log-scale `<input type="range" min="0" max="1000">`, preset pills (`LIVE 60s`, `15m`, `6h`, `7d`, `12m`), and `Jump to Live (+N)` badge. Renders rolling spend/volume bars (stress/FX emphasis), alert vertical markers, stacked 6-segment share ribbon, and hover tooltip.
- **Zoom-to-live state machine (`OFFLINE | LIVE_ATTACHED | HISTORICAL_DETACHED | RECONNECTING`):** Evaluates `isAtLiveEdge = (span <= 120_000) && (serverNow() - tEnd <= 3_000)`. Entering `LIVE_ATTACHED` executes gapless `watermark_seq_id` handoff: opens/buffers `EventSource("/api/stream?dim=ALL")` first (`hello`, `tick`, `model_snapshot`, `alert`, `bpmn_state`, `resync`), fetches `GET /api/series?from=<ms>&to=<ms>&bucket=auto&dim=ALL&max_points=300`, drops buffered ticks with `seq_id <= watermark_seq_id`, applies `> watermark_seq_id`, and streams subsequent ticks directly into the ring buffer. Detaching (`HISTORICAL_DETACHED`) debounces `120 ms` `GET /api/series` requests with `AbortController`, serves hits from a client LRU cache (`16` entries), and increments `Jump to Live (+N)` as live ticks arrive.
- **Client backpressure bounds (operational constants):** Fixed 1s ring buffer (`600` points), live ticker DOM cap (`30` rows, pauses auto-prepend on hover), history LRU cache (`16` entries), BPMN audit log cap (`30` rows), alert list cap (`20` rows), and `requestAnimationFrame` coalescing (paused when Tab 4 is inactive or `document.hidden`).
- **Live KPIs, inline Flowable BPMN SVG trace & locked presenter controls:** Displays Active Scenario, Rate & Spend, JSD Drift, Hidden Risk, Emerging Stress, and Connection State. Renders compact inline `<svg>` for `workflows/portfolio_monitor.bpmn20.xml` using verbatim node IDs (`startMonitor`, `gather_window`, `validate_and_drift`, `reclassify_portfolio`, `alert_or_drift_gate`, `publish_snapshot`, `triage_alerts`, `endNormal`, `endAlert`), highlighting node states (`STARTED`, `COMPLETED`, `GATEWAY_TAKEN`, `FAILED`) and taken gateway branches (`normal` vs `alert`) alongside a live audit trace. Subtle lock button toggles a presenter bar storing the `X-Admin-Token` strictly in `sessionStorage` (never `localStorage` or URL params) for allowlisted `POST /api/control/scenario` and `POST /api/control/bpmn/trigger` calls.
- **Security, CSP & print invariants:** Zero external CDN/HTTP URLs, zero `eval`/`new Function`, zero `localStorage`, all dynamic SSE/API text escaped via `textContent` / DOM creation (compatible with strict `default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'`). `@media print` hides live interactive toolbars, ticker, and presenter controls while preserving the frozen canvas snapshot when live mode is enabled and hiding `#panel-live` completely in offline print.

## [DEPLOY-2] Live Stack Deployment (PostgreSQL 17 + Flowable 7.1.0 + Live API + Traefik)

- **Network & secret isolation (`docker/docker-compose.dashboard.yml`):** `db`, `flowable`, and `api` attach strictly to the private `hackathon_internal` bridge (`internal: true`, zero published host ports, zero Traefik labels). Only `web` joins both `docker_discovery` (Traefik) and `hackathon_internal`. All credentials and bearer tokens (`POSTGRES_PASSWORD`, `FLOWABLE_PASSWORD`, `INGEST_TOKEN`, `INTERNAL_BPMN_TOKEN`, optional `ADMIN_TOKEN`) are injected from `.env` outside git via required `${VAR:?...}` interpolation (zero hardcoded secrets in YAML).
- **Hardened PostgreSQL 17 (`db` + `docker/postgres-init/01-flowable-schema.sql` + `02-hackathon-schema.sql`):** `postgres:17-alpine` with persistent volume `hackathon_pgdata`, read-only init SQL creating `CREATE SCHEMA IF NOT EXISTS flowable;` (isolating Flowable `ACT_*` tables from `public` tables) and `02-hackathon-schema.sql` defining both the 7 canonical CSV dataset tables (`merchant_categories`, `txn_type_codes`, `customers`, `accounts`, `cards`, `account_statements`, `cleared_transactions` with FKs, raw Rappen `BIGINT` / CHF `NUMERIC` units, and `accounts_chf` / `account_statements_chf` CHF views matching `[DATA-1]`/`[DATA-2]`) and the 11 live time-series/state tables + indexes (mirroring idempotent `PostgresStore.init_schema()`), tuned flags (`shared_buffers=128MB`, `work_mem=8MB`, `max_connections=60`), `pg_isready` healthcheck, `no-new-privileges:true`, JSON log rotation (`10m × 3`), and resource limits (`512m`, `1.0` CPU, `128m` shm, `128` PIDs).
- **Hardened Flowable 7.1.0 REST engine (`flowable`):** Pinned `flowable/flowable-rest:7.1.0` sharing `db` via `currentSchema=flowable` (`depends_on: db: service_healthy`), bounded Hikari pool + JVM heap (`-Xms256m -Xmx512m`), authenticated `/flowable-rest/actuator/health` healthcheck (`start_period: 45s`), `no-new-privileges:true`, JSON log rotation, and resource limits (`768m`, `1.0` CPU, `128` PIDs).
- **Hardened non-root API (`docker/Dockerfile.api` + `api`):** Multi-stage `python:3.12-slim` image installing locked runtime deps (`uv sync --frozen --no-dev --no-install-project`), running `uvicorn hackathon.server.app:build_app_from_env --factory --host 0.0.0.0 --port 8000` as non-root `10001:10001` with `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `/tmp` tmpfs (`32m,noexec,nosuid,nodev`), zero writable local volumes, resource limits (`512m`, `1.0` CPU, `64` PIDs), and stdlib Python `/api/health` healthcheck.
- **SSE-safe Nginx & Traefik proxy (`docker/nginx-main.conf`, `docker/nginx.conf`, `web`):** Preserves existing `web` hardening (`nginxinc/nginx-unprivileged:1.27-alpine`, `read_only: true`, `cap_drop: [ALL]`) and adds Traefik `responseforwarding.flushinterval=100ms`. `nginx-main.conf` resolves real client IPs from Docker ranges (`172.16.0.0/12`, `10.0.0.0/8`) and defines rate/connection zones (`sse_per_ip`, `api_per_ip` `10r/s`, `ctrl_per_ip` `1r/s`). `nginx.conf` enforces strict server-level CSP (`connect-src 'self'`, `form-action 'none'`, zero `add_header` inside `location` blocks so headers inherit), blocks `/internal/` with `404`, proxies `/api/stream` with HTTP/1.1, empty `Connection`, `proxy_buffering off`, `proxy_request_buffering off`, `proxy_cache off`, `gzip off`, `limit_conn sse_per_ip 3`, `3600s` read timeout, limits `/api/control/` to `POST` (`1k` body, `ctrl_per_ip burst=3`), and limits `/api/` to `GET HEAD` (`api_per_ip burst=20`).
- **E2E verification (`tests/test_e2e_live.py` + `ci/contract.sh`):** `ci-light` verifies all hardening/security configs, full in-memory live smoke (backfill → rollups → live ingest → fast scorer → BPMN → SSE `Last-Event-ID` resume → 5-preset `/api/series` zoom → live handoff), full in-memory fraud-wave E2E (endemic baseline backfill → `mu_0` seeding → `POST /api/control/fraud-wave` → 7-signature detection → `NORMAL → ELEVATED → SURGE` EWMA+CUSUM → `fraud_surge`/`FRAUD_SIGNATURE`/`FRAUD_SURGE` SSE → 5-preset `/api/series` `fraud_count`/`fraud_chf`/`ucl_warn`/`ucl_crit` → wave expiry → recovery to `NORMAL`), and the blind fraud eval bar (episode recall `>= 0.85`, hard-negative FPR `<= 0.02`, `1.8×` CHF scale-invariance `>= 0.98`). `ci-heavy` spins up isolated ephemeral PG17 + Flowable 7.1.0 containers (cleaned up in `trap`) and runs the entire `pytest` suite with zero PG17/Flowable skips — including real PG17 + Flowable 7.1.0 `fraudSurge=True` escalation (`validate_and_drift` → `alert_or_drift_gate` → `triage_alerts` → `endAlert` over PG `LISTEN/NOTIFY` SSE) — alongside the 6-scenario synth check (including `fraud-wave` with `statement_math_ok_rate == 1.0`).


---


### [FRAUD-1] Fraud Detection Contracts, PG17 Schema & SPC Surge Spec

#### Frozen Fraud Contracts & PG17 Migration-Safe Schema

- **Extended allowlists (`src/hackathon/live_contracts.py`):**
  - `ALLOWED_SCENARIOS` includes `"fraud-wave"`.
  - `ALLOWED_ALERT_TYPES` includes `"FRAUD_SIGNATURE"` and `"FRAUD_SURGE"`.
  - `ALLOWED_CONTROL_ACTIONS` includes `"trigger_fraud_wave"` and `"stop_fraud_wave"`.
  - `ALLOWED_FRAUD_SIGNATURES = ("CARD_TESTING_LADDER", "VELOCITY_BURST", "IMPOSSIBLE_TRAVEL", "DORMANT_ATO", "PEER_CHANNEL_BREAK", "BIN_MERCHANT_WAVE", "SPLIT_TICKET_STRUCTURING")`.
  - `ALLOWED_SURGE_STATES = ("NORMAL", "ELEVATED", "SURGE")`.
- **Backward-compatible contract extensions:**
  - `TxnEvent` adds `is_fraud_suspect: bool = False`, `fraud_score: float = 0.0` (finite `[0.0, 1.0]`), and `fraud_signatures: tuple[str, ...] = ()` (allowlisted against `ALLOWED_FRAUD_SIGNATURES`, serialized as `list[str]`); legacy dicts without fraud keys deserialize cleanly with zero defaults.
  - `SeriesBucket` adds additive `fraud_count: int = 0` and `fraud_chf: float = 0.0`; legacy dicts default to `0` and `0.0`.
  - `SeriesResponse` adds optional SPC overlay fields `baseline_fraud_rate: float | None = None` (`[0.0, 1.0]`), `ucl_warn: float | None = None` (`>= 0.0`), and `ucl_crit: float | None = None` (`>= 0.0`, `ucl_warn <= ucl_crit` when both set).
- **New frozen fraud dataclasses (`frozen=True, slots=True`, round-tripped in `GOLDEN_FIXTURES`):**
  - `FraudSurgeEvent`: `surge_id`, `ts_ms`, `state` (`NORMAL|ELEVATED|SURGE`), `current_fraud_rate`, `baseline_fraud_rate`, `rate_ratio`, `ewma_rate`, `ucl_warn`, `ucl_crit`, `cusum_stat`, `cusum_threshold`, `window_txns`, `window_fraud_txns` (`<= window_txns`), `window_fraud_chf`, `signature_counts: dict[str, int]` (allowlisted keys, counts `>= 0`), `dominant_signature: str` (`""` or allowlisted).
  - `FraudWaveCommand`: `signature_mix: str = "mixed"` (`"mixed"` or allowlisted signature), `duration_s: int = 90` (operational bounds `[10, 300]`), `intensity: float = 5.0` (operational bounds `[1.5, 10.0]`).
- **Migration-safe PostgreSQL 17 rollup & fraud state schema (`src/hackathon/store/`):**
  - `MutableRollup` and `preaggregate_rollups` accumulate `fraud_count` (`1` if `ev.is_fraud_suspect` else `0`) and `fraud_chf` (`ev.amount_chf` if `ev.is_fraud_suspect` else `0.0`) identically across all 7 resolutions (`1s`, `10s`, `1m`, `5m` re-bucketed from `1m`, `1h`, `1d`, `cycle`); duplicate `event_id` retries never double-count fraud.
  - `PostgresStore.init_schema()` keeps fresh `CREATE TABLE IF NOT EXISTS` DDL up-to-date AND executes idempotent `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` on `raw_events` (`is_fraud_suspect BOOLEAN NOT NULL DEFAULT FALSE`, `fraud_score DOUBLE PRECISION NOT NULL DEFAULT 0.0`, `fraud_signatures JSONB NOT NULL DEFAULT '[]'::jsonb`) and all 5 rollup tables (`rollup_10s`, `rollup_1m`, `rollup_1h`, `rollup_1d`, `rollup_cycle`: `fraud_count BIGINT NOT NULL DEFAULT 0`, `fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0`), upgrading existing live PG17 volumes with zero downtime or data loss.
  - Adds `fraud_surge_events (surge_id TEXT PRIMARY KEY, ts_ms BIGINT NOT NULL, state TEXT NOT NULL, payload JSONB NOT NULL)` indexed on `(ts_ms DESC, surge_id DESC)` plus partial index `idx_raw_fraud_ts` on `raw_events (ts_ms DESC, seq_id DESC) WHERE is_fraud_suspect`.
  - Extends `EventStore` protocol, `PostgresStore`, and `InMemoryEventStore` with verbatim-parity `save_fraud_surge(event)`, `latest_fraud_surge()`, and `recent_fraud_events(limit=50)`.


---


#### Detector, Surge SPC & Alerting

- **7-signature fast-path detector (`src/hackathon/stream/fraud.py`, `< 5 ms`/batch):** Thread-safe `FraudSignatureDetector` with bounded per-account sliding history (`deque(maxlen=32)`), per-account EWMA ticket & inter-arrival gap tracker, rolling portfolio `Q05`/`Q50`/`Q90` spend estimator, and TTL-bounded (`10m`) per-merchant/terminal collision window. Zero hardcoded CHF spend cutoffs (`numeric-config-derivation` compliant: dimensionless ratios, account/portfolio quantiles/MAD, and `900 km/h` commercial flight speed). Accepts optional `TwoSpeedScorer` peer context (`customer_segment`, `spend_persona`, `trajectory_class`) for Bolton & Hand peer-group break-point scoring:
  1. `CARD_TESTING_LADDER`: `>= 3` non-empty-MCC non-transit micro-probes (`<= max(Q05_portfolio, 0.4% credit_limit for CNP)`) within `10m` followed by a `>= 10x` jump over `max(probes)` (`>= 2.5x` account EWMA once established) within `30m`.
  2. `VELOCITY_BURST`: `10m` count exceeding robust peer fence `max(4, peer_median + 4 * 1.4826 * MAD)` (with `1.65x` cold-start Poisson floor across active portfolio, uncensored by count-fence-only velocity flags) or `>= 4` swipes `< eff_rapid_ms` apart (adaptive `clamp(0.10 * portfolio_median_gap, 2s, 45s)` learned from benign gaps).
  3. `IMPOSSIBLE_TRAVEL`: two `card_present=true` swipes in distinct built-in Swiss/international cities `>= 250 km` apart with `haversine_km / delta_t_h > 900.0`.
  4. `DORMANT_ATO`: dormant/attriting peer (`LOW_ACTIVITY_DORMANT` / `SILENT_ATTRITION` / `DECLINING_ACTIVITY`) or inter-arrival gap `>= 1d` and `> 3x` own median burning `>= 25%` `credit_limit_chf` in `< 1h` in an unseen MCC or country.
  5. `PEER_CHANNEL_BREAK`: domestic everyday peer with zero prior high-risk txns (non-neighbor FX, gambling, cash advance, luxury/wire) firing `>= 2` high-risk liquidation txns `>= 3x` pre-break EWMA ticket within `20m` (established `>= 5` txns with context / `>= 6` txns spanning `>= 1d` fallback).
  6. `BIN_MERCHANT_WAVE`: `>= 3` distinct accounts hitting non-subscription (`mcc != 4899`) micro-probes or small rapid bursts (`<= 1%` credit limit) at the same `merchant_id` or `terminal_id` within `10m`.
  7. `SPLIT_TICKET_STRUCTURING`: `>= 3` rapid swipes at the same `merchant_id` within `20m` with tight amount clustering `CV(amounts) < 0.08` whose cumulative sum exceeds the account's own pre-burst `Q90` single-txn baseline (portfolio `Q90` fallback).
  - Combines monitor evidence `e_i ∈ [0, 1]` via **Noisy-OR** `P_fraud = 1 - prod(1 - w_i * e_i)` (`DEFAULT_FRAUD_THRESHOLD = 0.50`), returning enriched `TxnEvent`s (`is_fraud_suspect`, `fraud_score`, `fraud_signatures`) and `FraudBatchResult` (with explainable per-signature `drivers`). Preserves `>= 0.98` agreement under `1.8x` CHF inflation rescaling and `<= 0.02` hard-negative FPR.
  - **Ponytail ceilings:** bounded in-memory sliding state targets `<= ~50k` active cards/worker (upgrade path: Redis/Valkey sliding window or Flink stateful operator); hand-calibrated Noisy-OR weights upgrade to a LightGBM meta-scorer on `(e_1..e_7, peer context)` once real issuer chargeback labels exist.
- **Macro fraud surge SPC monitor (`FraudSurgeMonitor`, `src/hackathon/stream/fraud.py`):** Seeds baseline fraud rate `mu_0` and robust dispersion `sigma_0 = max(1.4826 * MAD, sqrt(eff_mu * (1 - eff_mu) / n_win))` from historical `SeriesBucket`s (with pre-upgrade median-zero fallback preserving `default_baseline_rate = 0.002` in `LiveRuntime.seed_fraud_baseline()`). Tracks rolling `window_s = 300s` rate `r_t`, rate ratio `r_t / max(eff_mu, 1e-4)`, one-sided upper EWMA (`lambda = 0.25`, `sigma_Z = sigma_0 * sqrt(lambda / (2 - lambda))`, `UCL_warn = mu_0 + 2.5 * sigma_Z`, `UCL_crit = mu_0 + 4.0 * sigma_Z`), and Page's one-sided CUSUM (`S_t = max(0, S_{t-1} + cusum_w * (r_spc - mu_0 - 0.5 * sigma_0))`, `h = 4.5 * sigma_0`, where single-event live ticks scale `cusum_w = min(1, dt_ms / 30s)` to avoid 5s overlap inflation), guarded by `min_window_txns = 6`, `min_surge_fraud_txns = 2`, `step_interval_s = 5.0` on single-event streams, and calm-window anti-escalation (`r_spc > mu_0 + 0.5 * sigma_0` required to escalate `ELEVATED -> SURGE`). Hysteresis state machine `NORMAL | ELEVATED | SURGE` escalates through `ELEVATED` before `SURGE` and requires `3` consecutive calm (`r_spc <= UCL_warn`) windows to recover to `NORMAL`, emitting `FraudSurgeEvent` on state transitions or periodic surge updates. `reset_to_normal()` + `FraudSignatureDetector.reset_transient_windows()` cleanly recover live demos on `POST /api/control/fraud-wave/stop`.
- **Transition-only fraud alerting (`AlertDetector.evaluate_fraud`, `src/hackathon/stream/alerts.py`):** Emits account-level `FRAUD_SIGNATURE` alerts cooldown-deduped by `(account_id, f"FRAUD_SIGNATURE:{primary_sig}", cooldown_s)` (never per raw swipe) and portfolio-level `FRAUD_SURGE` alerts strictly on upward state transitions into `ELEVATED` (`HIGH`) or `SURGE` (`CRITICAL`), cooldown-deduped so steady `SURGE` emits a single case until recovery and a subsequent surge.


---


### [FRAUD-GEN-1] Fraud Wave Generator & Attack Signature Injection

- **Stdlib-only offline fraud episode engine (`src/hackathon/synth/generate.py`):** Preserves `[SYNTH-1]` zero third-party imports and zero regression on the 5 existing scenarios (`baseline`, `recession-stress`, `affluent-fx-skew`, `prod-dirty-noise`, `abrupt-drift`). Adds `"fraud-wave"` to `SCENARIOS` plus opt-in `endemic_fraud: bool = False` (`--endemic-fraud`) injecting `~0.2%` endemic fraud and hard-negative look-alikes using an isolated PRNG (`seed ^ 0xF4A0D137`) while maintaining `statement_math_ok_rate == 1.0`.
- **Canonical 7 fraud signatures (`FRAUD_SIGNATURES` / `ALLOWED_FRAUD_SIGNATURES`):**
  1. `CARD_TESTING_LADDER`: `>= 3` micro-probes (`<= 0.4%` credit limit) in `<= 10m` followed by `>= 12×` cash-out jump.
  2. `VELOCITY_BURST`: `>= 5` rapid swipes `< 35s` apart across multiple merchants with identical/near-identical tickets.
  3. `IMPOSSIBLE_TRAVEL`: two physical card-present swipes (`terminal_id` non-empty, non-ecom MCC) in distant cities (`ZURICH` ↔ `NEW YORK` / `TOKYO` / `SINGAPORE`) `< 45m` apart (`> 900 km/h`).
  4. `DORMANT_ATO`: `LOW_ACTIVITY_DORMANT` or `SILENT_ATTRITION` account burning `>= 30%` of `credit_limit_amt` in `< 30m` at an unseen foreign/high-risk MCC (`5094`/`5944`/`7995`).
  5. `PEER_CHANNEL_BREAK`: `EVERYDAY_DOMESTIC` account executing `>= 2` high-risk FX/gambling/cash-advance txns `>= 3×` normal median ticket.
  6. `BIN_MERCHANT_WAVE`: `>= 4` distinct accounts hit with probe/velocity bursts at the same compromised `merchant_id`/`terminal_id` within `<= 10m`.
  7. `SPLIT_TICKET_STRUCTURING`: `>= 4` near-identical split swipes (`CV < 0.05`, off-hours contactless/retail within `<= 15m`) whose cumulative sum exceeds the account's `Q90` single-txn baseline.
- **Hard-negative benign look-alikes (`HARD_NEGATIVE_TYPES`, always `is_fraud_truth = 0/False`):** `BENIGN_TRAVEL_GAP` (genuine `AFFLUENT_TRAVEL_FX`/`COMMERCIAL_BUSINESS` flight after `> 8h` gap, `< 900 km/h`), `BENIGN_PARKING_MICRO` (`>= 3` transit/parking micro-tickets without cash-out jump), `BENIGN_RECURRING_SUB` (exact recurring subscription), and `BENIGN_WHALE_SINGLE` (standalone large domestic purchase).
- **Strict truth isolation:** Offline transaction-level truth (`transaction_id, account_id, is_fraud_truth, fraud_signature_truth, episode_id, hard_negative_type`) is written exclusively to `--fraud-truth-out` (`fraud_truth_out`, rejected if inside `--out`); `cleared_transactions.csv` and wire `TxnEvent.to_dict()` contain zero ground-truth fraud fields.
- **Live fraud wave injector (`src/hackathon/stream/generator.py`):** Emits `card_present: bool`, `merchant_id: str`, and `terminal_id: str` in `TxnEvent.payload` (live and backfill), supports `"fraud-wave"` in `LiveEventGenerator(scenario=...)` and `switch_scenario("fraud-wave")`, exposes thread-safe `inject_fraud_wave(*, signature_mix="mixed", duration_s=90, intensity=5.0, now_ms=None) -> dict` (validated via `FraudWaveCommand`, preserving monotonic `ts_ms`, unique `event_id`s, `MAX_RATE_PER_SEC = 25.0`, and clean post-wave expiry back to `~0.2%` endemic rate), and provides isolated `last_truth_labels()` (bounded 20k ring) strictly for blind offline evaluation.


---


### [FRAUD-BPMN-1] Fraud Alert Triage & Surge Escalation Workflow

- **Fraud-aware Flowable gateway (`workflows/portfolio_monitor.bpmn20.xml`):** Preserves all 9 canonical node IDs (`startMonitor`, `gather_window`, `validate_and_drift`, `reclassify_portfolio`, `alert_or_drift_gate`, `publish_snapshot`, `triage_alerts`, `endNormal`, `endAlert`) for Live Monitor BPMN SVG compatibility. `validate_and_drift` projects `fraudSurge` via an `end` JUEL `executionListener` (`${execution.setVariable('fraudSurge', validateDriftResult.path('fraudSurge').asBoolean(false))}`), and `alert_or_drift_gate` evaluates `${driftSpike == true || newAlertCount > 0 || fraudSurge == true}` on `flow_alert` so any portfolio `FRAUD_SURGE` routes directly to `triage_alerts`.
- **Client variable initialization (`src/hackathon/workflow/flowable_client.py`):** `FlowableClient.start_process(...)` initializes `fraudSurge=False` alongside `driftSpike=False` and `newAlertCount=0` (overridable via `variables=`).
- **Deterministic fraud banking triage (`src/hackathon/workflow/handlers.py`):**
  - `handle_validate_drift()` always returns `"fraudSurge": bool(...)` (accepting `fraudSurge` or `fraud_surge`, defaulting `False`) for Flowable JUEL projection.
  - Extends `ALERT_ACTION_MAP` with `FRAUD_SIGNATURE` (`"Real-Time Hold & Fraud Analyst Queue"` default fallback) and `FRAUD_SURGE` (`"SOC Fraud Wave Escalation & Rule Tightening"`) while keeping all 5 existing `[BPMN-1]` risk alert mappings untouched.
  - `FRAUD_SIGNATURE_ACTION_MAP` and `map_fraud_signature_action(signature)` map all 7 fraud signatures and `FRAUD_SURGE` deterministically:
    - `CARD_TESTING_LADDER`, `IMPOSSIBLE_TRAVEL`, `DORMANT_ATO`, `SPLIT_TICKET_STRUCTURING` → `"Temporary Card Freeze + 3DS Step-Up & SMS Verification"`
    - `VELOCITY_BURST`, `PEER_CHANNEL_BREAK` → `"Real-Time Hold & Fraud Analyst Queue"`
    - `BIN_MERCHANT_WAVE`, `FRAUD_SURGE` → `"SOC Fraud Wave Escalation & Rule Tightening"`
  - `triage_alert_cases()` inspects `FRAUD_SIGNATURE` metadata (`fraud_signature`, `signature`, `dominant_signature`, `fraud_signatures`, `metadata`) and `drivers` to assign the exact signature-specific action (escalating to highest-severity action when multiple signatures match), falling back to `ALERT_ACTION_MAP["FRAUD_SIGNATURE"]` when no signature token is present.


---


### [FRAUD-API-1] Live Fraud Endpoints, Surge SSE & Control Plane

- **Hot-path fraud wiring (`src/hackathon/server/runtime.py`):** `LiveRuntime` owns `FraudSignatureDetector` and `FraudSurgeMonitor` (imported directly from `hackathon.stream.fraud`), calibrating `FraudSurgeMonitor` baseline `mu_0`/`sigma_0` via `seed_fraud_baseline()` from historical `1h`/`1d` rollups on startup and immediately after demo backfill, and pushing slow-refit `account_states` into `FraudSignatureDetector.update_peer_context()`.
  - `ingest_events(events, broadcast=...)` runs sub-5ms `FraudSignatureDetector.score_batch(events, peer_context=...)` to enrich `is_fraud_suspect`, `fraud_score`, and `fraud_signatures` before atomic `store.ingest_batch(enriched, notify=broadcast)` and `TwoSpeedScorer.score_batch(inserted_events)`.
  - For live (`broadcast=True`) committed events, advances `FraudSurgeMonitor.record_batch(...)`, persists and broadcasts `FraudSurgeEvent` (`kind="fraud_surge"`) plus `triage_alert_cases()`-triaged `FRAUD_SIGNATURE`/`FRAUD_SURGE` `AlertCaseEvent`s (`kind="alert"`) via `store.notify_channel(...)`, and schedules a coalesced asynchronous `portfolioMonitor` trigger (`trigger="fraud_surge"`, `variables={"fraudSurge": True}`) strictly on transitions into `SURGE` (falling back cleanly to in-process BPMN alert branch when Flowable is disabled/unreachable).
  - `_bpmn_validate_drift()` returns `"fraudSurge": self.fraud_surge_monitor.state == "SURGE"` and `_run_in_process_bpmn()` routes `fraudSurge=True` to `triage_alerts`.
- **Surge SSE fan-out (`src/hackathon/server/sse.py`):** `SseHub` broadcasts `event: fraud_surge\ndata: <FraudSurgeEvent JSON>\n\n` over the single PG `LISTEN/NOTIFY` connection, hydrating compact pointer notifications (`{"kind": "fraud_surge", "surge_id": ...}`) via `store.latest_fraud_surge()` when inline `data` is omitted.
- **API endpoints (`src/hackathon/server/app.py`):**
  - `GET /api/health` includes `"fraud_surge_state": "NORMAL|ELEVATED|SURGE"`.
  - `GET /api/snapshot` (optional `fraud_limit`, default `50`, cap `200`) includes `"fraud_surge": <FraudSurgeEvent dict | None>` and `"recent_fraud": [<enriched TxnEvent dicts>]`.
  - `GET /api/series` enriches `SeriesResponse` with current SPC control-chart overlays (`baseline_fraud_rate`, `ucl_warn`, `ucl_crit`) alongside per-bucket `fraud_count`/`fraud_chf`.
  - `POST /api/control/fraud-wave` enforces fail-closed `X-Admin-Token` via `hmac.compare_digest` (`403` when `ADMIN_TOKEN` unset/invalid, `401` when missing), `<= 1024 B` body cap (`413`), and `FraudWaveCommand` validation (`signature_mix ∈ {"mixed", *ALLOWED_FRAUD_SIGNATURES}`, `duration_s ∈ [10, 300]`, `intensity ∈ [1.5, 10.0]` → `400`), invoking `runtime.trigger_fraud_wave(...)` (`LiveEventGenerator.inject_fraud_wave(...)`) and returning `200 {"status": "ok", "wave_id", "signature_mix", "duration_s", "intensity", "active_until_ms", "episodes_queued", "events_queued", "server_ts_ms"}`.
  - `POST /api/control/fraud-wave/stop` enforces the same fail-closed `X-Admin-Token` + `<= 1024 B` body cap, invokes `runtime.stop_fraud_wave()` (`LiveEventGenerator.stop_fraud_wave()` purging queued `wave`/`scenario_wave` events & reverting `"fraud-wave"` scenario to `"baseline"`, plus `FraudSurgeMonitor.reset_to_normal()` persisted & broadcast over `fraud_surge` SSE), and returns `200 {"status": "ok", "was_active", "events_cancelled", "scenario", "fraud_surge_state": "NORMAL", "surge_id", "server_ts_ms"}`.


---


### [FRAUD-UI-1] Live Fraud Surge Radar & Control-Chart Dashboard

- **Cross-tab surge banner & tab awareness (`src/hackathon/report/live_ui.py`):** Sticky top alert banner (`#fraudSurgeBanner`, `role="alert"`, `aria-live="assertive"`, `hidden` by default in `NORMAL` and offline modes) hoisted to `main.firstChild` (`hoistFraudSurgeBanner()` at init and `enableLiveTab()`) so `position: sticky` sticks cleanly at the top across Tabs 1–4 without modifying `dashboard.py`. Displays `ELEVATED` (amber) or `SURGE` (pulsing crimson) plain-English headline (`rate_ratio`, `current_fraud_rate` vs `baseline_fraud_rate`, `window_fraud_chf` at risk), allowlisted signature breakdown chips (`FRAUD_SIGNATURE_LABELS` covering all 7 `ALLOWED_FRAUD_SIGNATURES`), and a one-click **"Filter Fraud Feed"** button (`#fraudSurgeFilterBtn`) that jumps to Tab 4 and filters to fraud. `#tab-live` embeds `#liveTabSurgeBadge` (`hidden` when `NORMAL`) and updates `#liveTabDot` so users on `Overview` or `Customer Lookup` see surges immediately.
- **Fraud Rate vs Baseline KPI card:** `#liveKpiFraud` inside `#liveKpiGrid` renders current fraud rate `%`, baseline multiplier (`x`), `NORMAL|ELEVATED|SURGE` state badge (`#liveKpiFraudBadge`), CUSUM status (`CUSUM OK` / `%` / `CUSUM BREACH`), and window CHF at risk (`window_fraud_chf`), hydrating from `/api/snapshot` (`fraud_surge`) and SSE `fraud_surge` events with visible-window fallback from bucket `fraud_count`/`fraud_chf`.
- **Semantic-zoom SPC canvas overlay (all 5 presets `LIVE 60s` → `12m`):** `foldTickIntoRing()` accumulates `fraud_count` (`1` if `is_fraud_suspect` else `0`) and `fraud_chf` (`amount_chf` if `is_fraud_suspect` else `0`) matching `EventStore` rollup semantics; `replaceRingFromPoints()` and `/api/series` (including LRU cache hits) hydrate `fraud_count`, `fraud_chf`, `baseline_fraud_rate`, `ucl_warn`, and `ucl_crit`. Canvas renders amber/crimson shaded surge bands for buckets breaching `ucl_warn`/`ucl_crit`, crimson fraud-volume sub-bars, a fraud-rate sparkline, dashed horizontal **"Usual Fraud Ceiling (UCL)"** reference line, and crimson diamond markers for flagged fraud signatures (`recent_fraud`, `tick`, `FRAUD_SIGNATURE` alerts) with `textContent`-escaped hover tooltips showing signature names, `fraud_score`, and chain drivers.
- **Live ticker filter pills & fraud signature feed:** `#liveTickerFilters` provides `All`, `Stress`, and `Fraud` (`TICKER_FILTERS`) buttons with live count badges backed by a dedicated 30-row `fraudFeedRows` ring (`recent_fraud` + live `is_fraud_suspect` ticks) so high-rate benign ticks do not evict recent fraud rows. Fraud rows highlight signature chips and human-readable drivers strictly via `textContent` / DOM creation (zero XSS).
- **Presenter fraud-wave trigger & offline/print/CSP safety:** Inside `#presenterBar` (`sessionStorage` `X-Admin-Token` only — zero `localStorage` or URL params), `#liveFraudMixSelect` (`mixed` + all 7 `ALLOWED_FRAUD_SIGNATURES`) and `#liveTriggerFraudWaveBtn` POST `{signature_mix, duration_s: 60, intensity: 6.0}` (`FRAUD_WAVE_DEFAULT_DURATION_S = 60`, `FRAUD_WAVE_DEFAULT_INTENSITY = 6.0`) to `/api/control/fraud-wave`, `#liveStopFraudWaveBtn` ("Disable Fraud Wave") POSTs `{}` to `/api/control/fraud-wave/stop` to cancel active waves and reset surge state to `NORMAL`, while `#liveScenarioSelect` includes `"fraud-wave"` via `ALLOWED_SCENARIOS`. Zero external CDN URLs, zero `eval`/`new Function`, zero `localStorage`; standalone offline `dashboard.html` keeps `#tab-live` and `#fraudSurgeBanner` hidden with zero network calls; `@media print` hides `#liveTriggerFraudWaveBtn`, `#liveStopFraudWaveBtn`, `#liveFraudMixSelect`, `.live-ticker-filters`, and `#fraudSurgeFilterBtn` while preserving the frozen canvas snapshot.
