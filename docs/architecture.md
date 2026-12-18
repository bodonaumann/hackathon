# Solution Architecture (`hackathon`)

> **Scope:** End-to-end solution architecture for the Swiss credit-card customer segmentation, behavioral drift diagnostics, real-time fraud detection, Flowable BPMN 2.0 control plane, interactive operations dashboard, and cloud/container deployment stack.
>
> **Companion documents:**
> - [`SPEC.md`](../SPEC.md) — Normative behavioral specification, formulas, wire contracts, and acceptance bars.
> - [`README.md`](../README.md) — Setup, CLI commands, and dashboard screenshots.
> - [`docs/spend-persona-clustering.md`](./spend-persona-clustering.md) — Executive summary, 1-minute management speaker notes, and Rule-of-7 visual clustering flow.
> - [`docs/azure-hackathon-setup.md`](./azure-hackathon-setup.md) — Step-by-step Azure VNet, Workspace VM, H100 vLLM, and Web VM operator runbook.
> - [`AGENTS.md`](../AGENTS.md) — Engineering contract (TDD, derived thresholds, stdlib boundary, ponytail discipline).

---

## 1. Executive Overview & Architectural Drivers

`hackathon` is a dual-mode Swiss credit-card analytics and real-time portfolio monitoring platform designed to generalize cleanly from synthetic and public benchmark datasets to unseen production issuer data without manual recalibration.

### Core Capabilities

1. **Shift-Invariant Customer Classification (Batch & Slow-Path Live):** Assigns every card account to 6 canonical business segments (`HIGH_VALUE_HIGH_ENGAGEMENT`, `FREQUENT_SHOPPERS`, `TRAVEL_ORIENTED`, `DINING_EVERYDAY`, `DECLINING_ACTIVITY`, `REVOLVER`) backed by 3 orthogonal diagnostic axes (`payment_class`, `spend_persona`, `trajectory_class`), soft confidences, outlier flags, and per-account natural-language feature drivers.
2. **Real-Time Transaction Scoring & Fraud Surge Radar:** Ingests live card streams at sub-5 ms fast-path latency, scores 7 behavioral fraud signatures via Noisy-OR evidence fusion, and tracks portfolio-wide macro surges using EWMA + Page's CUSUM statistical process control (`NORMAL` → `ELEVATED` → `SURGE`).
3. **BPMN 2.0 Control Plane (Flowable 7.1.0):** Orchestrates portfolio monitoring, drift checks, reclassification, and deterministic banking action triage on timer, drift spike, fraud surge, or operator trigger — strictly decoupled from the raw transaction hot path.
4. **Zero-Dependency Operations Dashboard:** Serves a single-file interactive HTML/SVG/Canvas application supporting offline static inspection (Tabs 1–3) and live multi-resolution zoom-to-live streaming (`1s` to `12m`, Tab 0 `Live Monitor`) with automatic offline fallback.

### Key Architectural Principles

- **Zero magic cutoffs / shift invariance:** Thresholds, dispersion fences, and feature weights are derived unsupervised from the target portfolio (quantiles, MAD, BIC, collinearity-penalized block L2 weights) rather than hardcoded CHF amounts.
- **No static contract leakage:** Issuer contract labels (`fixed_payment_code`, `product`, `segment_code`, etc.) are excluded from behavioral fitting and used strictly for post-hoc reconciliation (enabling detection of `Hidden Risk` and `Silent Good-Payer` accounts).
- **Single source of ML truth:** Both the CLI batch pipeline and the live streaming `TwoSpeedScorer` slow path execute the exact same `extract_features` + `CustomerClassifier.fit_predict` codepath.
- **Control-plane vs. data-plane separation:** Flowable BPMN never executes per raw transaction; PostgreSQL `LISTEN/NOTIFY` fans out over a single listener connection regardless of SSE client count.
- **Defense-in-depth:** Internal services (`db`, `flowable`, `api`) run on an `internal: true` Docker network with zero host ports, non-root read-only containers, fail-closed `hmac.compare_digest` bearer tokens, and strict CSP with zero external CDN dependencies.

---

## 2. High-Level System Context

```mermaid
flowchart TB
    subgraph Sources["Data Sources & Generators"]
        CSV["7-Table Swiss CSV / ZIP<br/>(Batch Issuer Drop)"]
        SYNTH["Synthetic Generator<br/>(stdlib-only, 6 Scenarios)"]
        PUBLIC["Real Public Adapter<br/>(UCI 30k + Sparkov)"]
        LIVEGEN["Live Event Producer<br/>& Backfill CLI"]
    end

    subgraph Batch["Offline Batch & Benchmark Pipeline"]
        CONTRACT["Contract Loader & Denoiser<br/>(CHF/Rappen, Cycle Alignment)"]
        FEAT["Shift-Invariant Features<br/>(5 Feature Blocks)"]
        MODEL["CustomerClassifier<br/>(Adaptive Weights, BIC GMM,<br/>3 Axes + 6 Segments)"]
        BENCH["Blind Multi-World<br/>Benchmark Harness"]
        STATIC["Static Artifacts<br/>(CSVs, JSON, Summary,<br/>Offline dashboard.html)"]
    end

    subgraph Live["Live Operations Stack (Docker / Azure)"]
        EDGE["Reverse Proxy<br/>(Traefik on hp04 or<br/>Caddy on Azure Web VM)"]
        WEB["Nginx Unprivileged (:8080)<br/>Static UI + SSE/API Proxy<br/>+ Rate Limits + CSP"]
        API["Starlette Live API (:8000)<br/>Fast Fraud + TwoSpeedScorer<br/>+ AlertDetector + SSE Hub"]
        FLOW["Flowable 7.1.0 REST (:8080)<br/>portfolioMonitor BPMN 2.0<br/>(Control Plane Only)"]
        PG[("PostgreSQL 17<br/>public: 7 Canonical CSV + 2 CHF Views<br/>+ 11 TS/State Tables<br/>flowable: 62 ACT_*/FLW_* Tables")]
    end

    UI["Browser Client<br/>4-Tab Dashboard + Live Monitor<br/>(Canvas Zoom, BPMN SVG, Presenter Bar)"]

    CSV --> CONTRACT
    SYNTH --> CONTRACT
    PUBLIC --> CONTRACT
    CONTRACT --> FEAT --> MODEL
    MODEL --> STATIC
    MODEL --> BENCH
    STATIC -. "Mounted RO<br/>(index.html)" .-> WEB

    LIVEGEN -- "POST /api/ingest/events<br/>(X-Ingest-Token)" --> API
    API -- "Atomic Ingest + 5 Rollups<br/>+ pg_notify" --> PG
    PG -- "Single LISTEN Connection" --> API
    API -- "Start Process / Trace<br/>(Basic Auth)" --> FLOW
    FLOW -- "HTTP Service Tasks<br/>POST /internal/bpmn/*<br/>(X-Internal-Bpmn-Token)" --> API
    FLOW -- "JDBC (currentSchema=flowable)" --> PG

    UI -- "HTTPS GET/POST + SSE" --> EDGE --> WEB
    WEB -- "HTTP/1.1 (no buffering)" --> API
```

---

## 3. Codebase & Subsystem Map

| Layer | Path | Primary Responsibility | Key Invariants / Contracts |
| --- | --- | --- | --- |
| **Data Contract** | `src/hackathon/contract/` | Loads 7-table dir/`.zip`, auto-detects CHF vs Rappen scale, aligns cycles, nets reversals, denoises codes/MCCs/whale spikes. | `statement_math_ok_rate == 1.0`, fail-loud on >2% date parse errors, 2 GiB zip cap. |
| **Feature Engine** | `src/hackathon/features/extract.py` | Computes scale- and horizon-invariant behavioral & Theil-Sen trajectory features across 5 blocks. | Zero static contract columns in feature matrix; bounded `[-3.5, 3.5]` robust scaling. |
| **ML Classifier** | `src/hackathon/model/classifier.py` | Collinearity-penalized block-balanced adaptive weights, BIC-selected gated GMM personas, 3-axis + 6-segment rules, top-3 drivers. | Deterministic (`seed`), unsupervised per target dataset, empty-persona gating. |
| **Synthetic Engine** | `src/hackathon/synth/generate.py` | Generates 6 shift/stress/fraud scenarios + isolated ground truth (`--truth-out`, `--fraud-truth-out`). | **Stdlib-only** (zero third-party imports, enforced by `tests/test_synth_stdlib.py`). |
| **Public Adapter** | `src/hackathon/adapters/public_mapper.py` | Maps real UCI Credit Card Clients (+ optional Sparkov swipes) to the canonical 7-table Swiss schema. | Generator-free evaluation on real consumer credit distributions. |
| **Eval Harness** | `src/hackathon/eval/benchmark.py` | Blind 5-world accuracy, noise invariance, `1.8×` scale invariance, bootstrap stability, and fraud eval bars. | Ground truth withheld from fitting; pinned acceptance thresholds in `SPEC.md`. |
| **Live Wire Contracts** | `src/hackathon/live_contracts.py` | Immutable (`frozen=True, slots=True`) event/response/command dataclasses, allowlists, resolution ladder, golden fixtures. | Strict schema validation, backward-compatible deserialization. |
| **Persistence Layer** | `src/hackathon/store/` | `EventStore` Protocol implemented with verbatim parity by `PostgresStore` (`psycopg` v3 pool) and `InMemoryEventStore`. | Atomic ingest + rollups + `pg_notify`; MVCC `REPEATABLE READ` series reads. |
| **Stream & Fraud** | `src/hackathon/stream/` | `LiveEventGenerator` (backfill + live ticks + fraud waves), `FraudSignatureDetector` + `FraudSurgeMonitor`, `TwoSpeedScorer`, `AlertDetector`. | `< 5 ms` fast path; zero sklearn on hot path; transition-only cooldown-deduped alerts. |
| **BPMN Control Plane** | `workflows/portfolio_monitor.bpmn20.xml`, `src/hackathon/workflow/` | Flowable 7.x BPMN 2.0 process (`portfolioMonitor`), async `FlowableClient`, 5 pure-Python `/internal/bpmn/*` handlers, action triage. | Zero custom Java; control-plane only; graceful in-process fallback when Flowable is unavailable. |
| **Live API & SSE** | `src/hackathon/server/` | Starlette ASGI app (`app.py`), `LiveRuntime` lifecycle (`runtime.py`), single-listener `SseHub` (`sse.py`). | Fail-closed HMAC auth, bounded client queues, gapless `Last-Event-ID` resume. |
| **UI & CLI** | `src/hackathon/report/`, `src/hackathon/cli.py`, `scripts/build_site.py` | `hackathon-classify` CLI, single-file 4-tab interactive dashboard (`dashboard.py`) + live monitor module (`live_ui.py`). | Zero external CDNs, strict CSP, offline-safe fallback, print-safe CSS. |
| **Infra & Ops** | `docker/`, `scripts/`, `ci/` | Hardened Docker Compose stacks (Traefik & Caddy standalone), PG17 init SQL, Azure provisioning/operator CLI, 3-tier CI contract. | No secrets in git; `internal: true` backend isolation; ephemeral PG17+Flowable CI gate. |

---

## 4. Offline Batch Classification Pipeline

The batch CLI (`uv run hackathon-classify --in <dir_or_zip> --out <out_dir>`) executes an atomic, deterministic 4-stage pipeline and stages outputs via `os.replace`:

```mermaid
flowchart LR
    IN["7-Table CSV / ZIP<br/>customers, accounts, cards,<br/>statements, transactions,<br/>merchant_categories, txn_type_codes"]
    L["1. Contract Loader<br/>• UTF-8 BOM & delimiter sniff<br/>• CHF vs Rappen auto-scale<br/>• Dynamic txn_type_codes map<br/>• Reversal netting & cycle align<br/>• Log-IQR whale fence"]
    F["2. Feature Extractor<br/>5 Behavioral Blocks:<br/>• payment_discipline<br/>• credit_stress<br/>• spend_mix<br/>• channel_fx<br/>• trajectory (Theil-Sen)"]
    M["3. CustomerClassifier<br/>• Collinearity-penalized L2 weights<br/>• Axis A: Payment Behavior (5)<br/>• Axis B: BIC-Gated GMM Persona (5)<br/>• Axis C: Trajectory / Drift (4)<br/>• 6 Business Segments + Drivers"]
    OUT["4. Atomic Outputs<br/>• classifications.csv<br/>• segment_profiles.csv<br/>• diagnostics.json<br/>• summary.md<br/>• dashboard.html"]

    IN --> L --> F --> M --> OUT
```

### Data Normalization & Denoising Highlights

- **CHF / Rappen Auto-Verification:** The loader inspects the median ratio `account_statements.credit_limit_amt / accounts.credit_limit_amt` (`~100.0` → Rappen, `~1.0` → CHF) and cross-checks `cards.available_amt + current_balance_chf ≈ accounts.credit_limit_amt` on active single-card accounts.
- **Accounting Reconciliation:** Transactions are aligned by `posting_date` (fallback `txn_date`) into deduplicated statement periods; `spend_reversal` nets out of cycle/MCC spend (floored at 0) and `pay_ratio` uses net payments (`1080 - 1090`), preventing merchant refunds from masquerading as cardholder repayments.
- **Noise Resilience:** Unknown `txn_type_code` and missing `mcc` map cleanly to `UNKNOWN`; extreme single-transaction amounts are Winsorized via a data-derived log-IQR fence and flagged (`whale_spike_flag`) so one-off spikes do not distort GMM cluster centroids.

### Classification Taxonomy

| Layer | Canonical Classes | Derivation Method |
| --- | --- | --- |
| **Primary Business Segment (6)** | `HIGH_VALUE_HIGH_ENGAGEMENT`, `FREQUENT_SHOPPERS`, `TRAVEL_ORIENTED`, `DINING_EVERYDAY`, `DECLINING_ACTIVITY`, `REVOLVER` | Synthesized from calibrated 3-axis signals + evidence gates (e.g., 0%-FX portfolios emit zero hallucinated `TRAVEL_ORIENTED` accounts), with `secondary_segments` preserved. |
| **Axis A — Payment Behavior (5)** | `TRANSACTOR`, `CONVENIENCE_REVOLVER`, `CHRONIC_REVOLVER`, `CASH_GAMBLING_STRESS`, `DELINQUENT_DISTRESSED` | Weighted `payment_discipline` + `credit_stress` behavioral ratios and recency-decayed DPD severity (`1..9`, `N`, `D`, `C`). |
| **Axis B — Spend Persona (5)** | `EVERYDAY_DOMESTIC`, `AFFLUENT_TRAVEL_FX`, `DIGITAL_ECOM`, `COMMERCIAL_BUSINESS`, `LOW_ACTIVITY_DORMANT` | BIC-selected GMM (`k ∈ [2..7]`, 75% GMM + 25% gated directional prior) with cosine similarity threshold `>= 0.15` and feature-presence gates. |
| **Axis C — Trajectory / Drift (4)** | `STABLE`, `GROWING`, `SILENT_ATTRITION`, `EMERGING_STRESS` | Total-window Theil-Sen slopes with short-history shrinkage, symmetric frequency velocity, and recent stress onset. |

---

## 5. Real-Time Streaming, Two-Speed Scoring & Fraud Detection

The live engine splits processing into a **sub-5 ms synchronous fast path** (ingest, fraud signatures, live counters, macro SPC) and a **debounced asynchronous slow path** (full portfolio reclassification & drift detection).

### End-to-End Live Data & Control Flow

```mermaid
sequenceDiagram
    autonumber
    participant Prod as LiveEventGenerator / Client
    participant API as Starlette API (LiveRuntime)
    participant Fraud as FraudSignatureDetector & SurgeMonitor
    participant Scorer as TwoSpeedScorer (Fast / Slow)
    participant PG as PostgreSQL 17
    participant Hub as SseHub (Single LISTEN)
    participant Flow as Flowable 7.1.0 BPMN
    participant UI as Browser Live Monitor

    Prod->>API: POST /api/ingest/events (X-Ingest-Token)
    API->>Fraud: score_batch(events, peer_context) [< 5ms]
    Fraud-->>API: Enriched TxnEvents (fraud_score, signatures)
    API->>PG: BEGIN: INSERT raw_events (ON CONFLICT DO NOTHING)<br/>+ UPSERT 5 rollup tiers + pg_notify('hackathon_events') -> COMMIT
    PG-->>API: IngestResult (accepted, deduped, watermark_seq_id)
    API->>Scorer: Fast-path score_batch(inserted) [< 5ms]
    API->>Fraud: record_batch() -> EWMA + CUSUM SPC check
    alt Surge transition or Fraud Alert
        API->>PG: Save fraud_surge_events / alert_cases + pg_notify
        opt Transition into SURGE
            API--)Flow: Start portfolioMonitor (trigger="fraud_surge", fraudSurge=true)
        end
    end
    API-->>Prod: 200 {accepted, deduped, watermark_seq_id}

    PG-->>Hub: NOTIFY hackathon_events {min_seq, max_seq | kind}
    Hub->>PG: Hydrate [min_seq..max_seq] or latest pointer
    Hub-->>UI: SSE frames (tick, fraud_surge, alert, model_snapshot, bpmn_state)

    Note over API,Scorer: Periodic / Triggered Slow Path (30-60s debounce)
    Flow->>API: POST /internal/bpmn/reclassify (X-Internal-Bpmn-Token)
    API->>Scorer: refit_portfolio() -> DatasetBundle -> CustomerClassifier
    Scorer-->>Fraud: update_peer_context(account_states)
    Scorer-->>API: PortfolioSnapshotEvent + AccountTransitions -> AlertDetector
```

### Two-Speed Scoring Separation

| Path | Latency Target | Trigger | Responsibility | ML / Compute Footprint |
| --- | --- | --- | --- | --- |
| **Fast Path** | `< 5 ms` / batch | Every `POST /api/ingest/events` | 7-signature fraud detection (`FraudSignatureDetector`), per-account incremental spend/stress/FX/reversal counters (`TwoSpeedScorer.score_batch`), acute stress MAD fence, EWMA+CUSUM macro surge check (`FraudSurgeMonitor`). | Pure Python / bounded deques (`maxlen=32`/account), zero `sklearn` calls. |
| **Slow Path** | Seconds (worker thread, debounced `30–60 s`) | Periodic monitor timer, Flowable BPMN `reclassify_portfolio`, or operator trigger | Fetches rolling event window from `EventStore`, materializes double-entry in-memory `DatasetBundle` (`statement_math_ok_rate == 1.0`), runs `extract_features` + `CustomerClassifier.fit_predict`, computes base-2 JSD vs. baseline, updates `FraudSignatureDetector` peer context, emits transition-only alerts. | Full `numpy`/`pandas`/`scikit-learn` pipeline; identical to batch CLI. |

### 7-Signature Fraud Engine & Macro Surge SPC

`FraudSignatureDetector` evaluates 7 scale-invariant behavioral detectors (zero hardcoded CHF thresholds) and combines their normalized evidence $e_i \in [0, 1]$ via **Noisy-OR fusion**:

$$P_{\text{fraud}} = 1 - \prod_{i=1}^{7} (1 - w_i \cdot e_i) \quad (\text{suspect if } P_{\text{fraud}} \ge 0.50)$$

1. **`CARD_TESTING_LADDER`** — $\ge 3$ non-transit micro-probes ($\le \max(Q_{05}, 0.4\%$ credit limit for CNP)) within 10 m followed by a $\ge 10\times$ cash-out jump within 30 m.
2. **`VELOCITY_BURST`** — 10 m swipe count above robust peer fence ($\max(4, \text{median} + 4 \cdot 1.4826 \cdot \text{MAD})$ with cold-start Poisson floor) or $\ge 4$ swipes faster than adaptive rapid-gap threshold.
3. **`IMPOSSIBLE_TRAVEL`** — Two card-present swipes in distinct cities $\ge 250\text{ km}$ apart requiring $> 900\text{ km/h}$ transit speed (Haversine).
4. **`DORMANT_ATO`** — Dormant/attriting peer (or gap $\ge 1\text{ d}$ and $> 3\times$ own median) burning $\ge 25\%$ credit limit in $< 1\text{ h}$ at an unseen MCC or country.
5. **`PEER_CHANNEL_BREAK`** — Domestic everyday peer with zero prior high-risk history firing $\ge 2$ high-risk liquidation transactions ($\ge 3\times$ pre-break EWMA ticket) within 20 m.
6. **`BIN_MERCHANT_WAVE`** — $\ge 3$ distinct accounts hitting non-subscription micro-probes/rapid bursts ($\le 1\%$ limit) at the same `merchant_id` or `terminal_id` within 10 m.
7. **`SPLIT_TICKET_STRUCTURING`** — $\ge 3$ rapid swipes at the same `merchant_id` within 20 m with tight ticket clustering ($\text{CV} < 0.08$) whose cumulative sum exceeds the account's `Q90` single-txn baseline.

**Macro Fraud Surge Monitor (`FraudSurgeMonitor`):**
- Seeds baseline rate $\mu_0$ (fallback `0.002` when historical medians are zero) and dispersion $\sigma_0$ from historical `1h`/`1d` rollups on startup and post-backfill.
- Monitors rolling 300 s fraud rate $r_t$ with **one-sided upper EWMA** ($\lambda = 0.25$, $\text{UCL}_{\text{warn}} = \mu_0 + 2.5\sigma_Z$, $\text{UCL}_{\text{crit}} = \mu_0 + 4.0\sigma_Z$) and **Page's one-sided CUSUM** ($h = 4.5\sigma_0$, overlap-weighted on 5 s single-event ticks).
- **Hysteresis State Machine:** Escalates `NORMAL → ELEVATED → SURGE` (guarded by `min_window_txns = 6`, `min_surge_fraud_txns = 2`, and calm-window anti-escalation) and requires 3 consecutive calm windows ($r_{\text{spc}} \le \text{UCL}_{\text{warn}}$) to recover to `NORMAL`.
- **Transition-Only Alerting (`AlertDetector`):** Deduplicates alerts by `(account_id, alert_type, cooldown_s=300)` (or `(account_id, FRAUD_SIGNATURE:<primary_sig>)`), emitting `FRAUD_SURGE` strictly on upward state transitions so steady waves never flood cases or BPMN runs.

---

## 6. BPMN 2.0 Control Plane (Flowable 7.1.0)

`workflows/portfolio_monitor.bpmn20.xml` defines the executable process `portfolioMonitor` using Flowable's built-in HTTP service tasks (`flowable:type="http"`, 15 s request timeout) — requiring **zero custom Java JARs**. All 9 canonical node IDs match the inline SVG visualizer in `live_ui.py` verbatim.

```mermaid
flowchart LR
    S(("startMonitor<br/>Start Portfolio Monitor"))
    G["gather_window<br/>POST /internal/bpmn/gather"]
    V["validate_and_drift<br/>POST /internal/bpmn/validate_drift<br/>projects: driftSpike, fraudSurge"]
    R["reclassify_portfolio<br/>POST /internal/bpmn/reclassify<br/>projects: newAlertCount"]
    GW{"alert_or_drift_gate<br/>Exclusive Gateway"}
    P["publish_snapshot<br/>POST /internal/bpmn/publish_snapshot"]
    T["triage_alerts<br/>POST /internal/bpmn/triage_alerts"]
    EN(("endNormal<br/>Monitor Complete"))
    EA(("endAlert<br/>Alert Triaged"))

    S --> G --> V --> R --> GW
    GW -- "default (flow_normal)" --> P --> EN
    GW -- "flow_alert:<br/>driftSpike || newAlertCount > 0 || fraudSurge" --> T --> EA
```

### Process Lifecycle & Graceful Degradation

- **Deployment:** On startup, `LiveRuntime` calls `FlowableClient.deploy_process()` with `enableDuplicateFiltering=true` (`deploymentName="hackathon-portfolio-monitor"`).
- **Callback Security:** Every Flowable HTTP task authenticates back to the API using `X-Internal-Bpmn-Token: ${internalToken}` over the private `hackathon_internal` network; external Nginx blocks `/internal/` with `404`.
- **Degraded Fallback:** If Flowable is disabled or unreachable (e.g., DB-less CI or transient restart), `LiveRuntime._run_in_process_bpmn()` executes the exact same 5 `BpmnTaskHandlers` and gateway logic in-process, persisting identical `bpmn_runs` traces so live telemetry never halts.

### Deterministic Banking Action Triage (`src/hackathon/workflow/handlers.py`)

| Alert Type / Fraud Signature | Severity / Trigger | Recommended Banking Action |
| --- | --- | --- |
| `HIDDEN_RISK`, `REVOLVER` | Account transition | `Credit Limit & Direct-Debit Review` |
| `EMERGING_STRESS` | Account transition | `Early-Warning Outreach` |
| `SILENT_ATTRITION` | Account transition | `Retention Offer` |
| `DRIFT_SPIKE` | Portfolio JSD > derived threshold | `Portfolio Risk Committee Escalation` |
| `CARD_TESTING_LADDER`, `IMPOSSIBLE_TRAVEL`, `DORMANT_ATO`, `SPLIT_TICKET_STRUCTURING` | `FRAUD_SIGNATURE` | `Temporary Card Freeze + 3DS Step-Up & SMS Verification` |
| `VELOCITY_BURST`, `PEER_CHANNEL_BREAK` (or generic `FRAUD_SIGNATURE`) | `FRAUD_SIGNATURE` | `Real-Time Hold & Fraud Analyst Queue` |
| `BIN_MERCHANT_WAVE`, `FRAUD_SURGE` | `FRAUD_SIGNATURE` / `FRAUD_SURGE` | `SOC Fraud Wave Escalation & Rule Tightening` |

---

## 7. Data & Storage Architecture (PostgreSQL 17)

PostgreSQL 17 (`postgres:17-alpine`) serves both the analytics/streaming engine and Flowable inside one database instance separated by schema:

- **`flowable` schema** (`docker/postgres-init/01-flowable-schema.sql`): Houses Flowable's 62 Liquibase-managed `ACT_*` / `FLW_*` engine tables (`?currentSchema=flowable`).
- **`public` schema** (`docker/postgres-init/02-hackathon-schema.sql` + idempotent startup migrations in `PostgresStore.init_schema()`): Houses both the **7 canonical CSV card-dataset tables** (+ 2 CHF views matching `full_dataset.zip` / `[DATA-1]`–`[DATA-2]`) and the **11 live time-series, additive rollup, and control-plane tables**.

### Canonical 7-Table Card Dataset (`public` Part A — from `full_dataset.zip`)

| Table / View | Primary Key / Foreign Keys | Monetary Units & Notes |
| --- | --- | --- |
| `merchant_categories` | `mcc` (`TEXT` PK), idx `(mcc_group)` | 4 cols; ISO 18245 MCC lookup (`TEXT` preserves leading zeros) |
| `txn_type_codes` | `txn_type_code` (`TEXT` PK) | 5 cols; `debit_credit_code IN ('DEBT','CRED')` |
| `customers` | `customer_id` (`TEXT` PK) | 8 cols; `birth_date DATE` |
| `accounts` | `account_id` (`TEXT` PK), FK `customer_id -> customers` | 21 cols; `current_balance_amt` in **Rappen (`BIGINT`)**, limits/highest payment in **CHF (`NUMERIC`)** |
| `cards` | `card_id` (`TEXT` PK), `UNIQUE(card_number_hash)`, `UNIQUE(pan)`, FKs `account_id -> accounts`, `customer_id -> customers` | 29 cols; all `*_amt` in **CHF (`NUMERIC`)** |
| `account_statements` | `statement_id` (`TEXT` PK), FK `account_id -> accounts`, idx `(account_id, period_end_date DESC)` | 15 cols; all 6 `*_amt` in **Rappen (`BIGINT`)**, `CHECK (period_end_date >= period_start_date)` |
| `cleared_transactions` | `transaction_id` (`TEXT` PK), FKs `account_id -> accounts`, `txn_type_code -> txn_type_codes`, nullable `card_number_hash -> cards`, nullable `mcc -> merchant_categories` | 25 cols; `txn_amount`/`posting_amount`/`markup_amt` in `NUMERIC(14,2)`, `txn_time TIME` |
| `accounts_chf` (view) | — | Adds `current_balance_chf` (`NUMERIC(14,2)`) over `accounts` |
| `account_statements_chf` (view) | — | Adds all 6 `*_chf` (`NUMERIC(14,2)`) columns + `statement_math_ok` over `account_statements` |

`PostgresStore.import_dataset_zip()` bulk-loads `.zip`/CSV directories idempotently (`COPY` staging + `ON CONFLICT DO NOTHING`), `fetch_canonical_accounts()` seeds `LiveEventGenerator` on `LiveRuntime.start()` with real canonical `account_id`s, limits, contracts, and Swiss branch cities when populated, and `canonical_dataset_summary()` exposes row counts and CHF view aggregates to `GET /api/dataset/summary`.

### Live Time-Series & Fraud Control Plane (`public` Part B)

| Table | Primary Key / Indexes | Role | Retention (`prune_retention`) |
| --- | --- | --- | --- |
| `raw_events` | `seq_id` (IDENTITY PK), `UNIQUE(event_id)`, BRIN `(ts_ms, seq_id)`, B-tree `(account_id, ts_ms)`, partial fraud index `(ts_ms DESC, seq_id DESC) WHERE is_fraud_suspect` | Append-only canonical event log & strictly monotonic SSE cursor | **24 hours** (`DAY_MS`) |
| `rollup_10s` | `(bucket_ms, dim_key)`, idx `(dim_key, bucket_ms)` | 10-second additive sufficient stats | **7 days** |
| `rollup_1m` | `(bucket_ms, dim_key)`, idx `(dim_key, bucket_ms)` | 1-minute additive stats (also re-bucketed on read for `5m`) | **30 days** |
| `rollup_1h` | `(bucket_ms, dim_key)`, idx `(dim_key, bucket_ms)` | 1-hour additive stats | **2 years** (730 days) |
| `rollup_1d` | `(bucket_ms, dim_key)`, idx `(dim_key, bucket_ms)` | Daily additive stats | **Forever** |
| `rollup_cycle` | `(cycle_ym, dim_key)`, idx `(dim_key, cycle_ym)` | Monthly billing-cycle additive stats | **Forever** |
| `account_live_state` | `account_id` | Current 6-segment / 3-axis classification & live counters | Latest state (upserted) |
| `portfolio_snapshots` | `snapshot_id`, idx `(ts_ms DESC, seq_id DESC)` | Reclassification snapshots, segment counts, JSD | Persistent history |
| `alert_cases` | `case_id`, idx `(ts_ms DESC, case_id DESC)` | Triaged risk & fraud alert cases with drivers | Persistent history |
| `bpmn_runs` | `id` (IDENTITY PK), idx `(ts_ms DESC, id DESC)` | Ordered Flowable BPMN activity/gateway audit log | Persistent history |
| `fraud_surge_events` | `surge_id`, idx `(ts_ms DESC, surge_id DESC)` | Macro SPC surge state transitions & metrics | Persistent history |

### Multi-Resolution Query & Consistency Guarantees

- **Additive Sufficient Statistics:** Every rollup tier stores `(txn_count, spend_sum, spend_sq_sum, reversal_sum, fx_count, stress_count, min_amt, max_amt, fraud_count, fraud_chf)` across three dimension keys: `ALL`, `scenario:<scenario>`, and `mcc:<mcc_group>`.
- **Zero Double-Counting & Zero Ghost Notifications:** `ingest_batch(events, notify=True)` runs `INSERT ... ON CONFLICT (event_id) DO NOTHING RETURNING seq_id, event_id`, updates all 5 rollup tables strictly for newly inserted rows, and fires `pg_notify('hackathon_events', ...)` (`< 8000 B`) inside a **single ACID transaction**.
- **MVCC Snapshot Queries:** `query_series(...)` reads `watermark_seq_id` and series buckets in one `REPEATABLE READ READ ONLY` transaction (capped at `MAX_SERIES_POINTS = 500`), enabling gapless SSE handoff.
- **Automatic Span-to-Resolution Ladder (`bucket=auto`):**
  - `<= 2 min` → `1s` (aggregated from `raw_events`)
  - `<= 30 min` → `10s` (`rollup_10s`)
  - `<= 12 hours` → `5m` (additively re-bucketed from `rollup_1m`)
  - `<= 14 days` → `1h` (`rollup_1h`)
  - `> 14 days` → `1d` (`rollup_1d`)
- **Repository Parity:** `InMemoryEventStore` implements the full `EventStore` Protocol with identical rollup, retention, and notification semantics for fast DB-less CI (`ci-light`).

---

## 8. API Surface, SSE Hub & Interactive Dashboard

### HTTP & SSE API Surface (`src/hackathon/server/app.py`)

| Route | Method | Auth Header | Edge Rate / Body Limit (Nginx + API) | Purpose |
| --- | --- | --- | --- | --- |
| `/healthz` | `GET`, `HEAD` | None (Nginx) | Local synthetic `200 ok` | Container & LB liveness check. |
| `/api/health` | `GET` | None | `10 r/s` (`burst=20`) | Returns DB, Flowable (`ok`/`disabled`/`degraded`), scenario, `fraud_surge_state`, `sse_clients`, `canonical_accounts`. |
| `/api/dataset/summary` | `GET` | None | `10 r/s` (`burst=20`) | Live counts and CHF view aggregates (`loaded`, `counts`, `accounts_chf`, `statements_chf`) from the 7 canonical tables. |
| `/api/snapshot` | `GET` | None | `10 r/s` (`burst=20`) | Latest `PortfolioSnapshotEvent`, alerts, BPMN trace, `fraud_surge`, `recent_fraud`, `watermark_seq_id`. |
| `/api/series` | `GET` | None | `10 r/s` (`burst=20`) | Multi-resolution bucket series (`1s`..`cycle` or `auto`) + SPC `baseline_fraud_rate`/`ucl_warn`/`ucl_crit`. |
| `/api/stream` | `GET` (SSE) | None | `3` concurrent SSE/IP, `3600 s` read timeout, no buffering/gzip | Gapless live stream (`hello`, `tick`, `model_snapshot`, `alert`, `bpmn_state`, `fraud_surge`, `resync`, `15 s` keepalive). |
| `/api/ingest/events` | `POST` | `X-Ingest-Token` | Internal network only; API caps `<= 4 MB` (`413`), `<= 5000` events (`400`) | JSON or NDJSON event ingestion (`?broadcast=true\|false`). |
| `/api/control/scenario` | `POST` | `X-Admin-Token` | `1 r/s` (`burst=3`), `<= 1 KB` (`413`) | Switch live scenario (`ALLOWED_SCENARIOS`) + trigger monitor. |
| `/api/control/bpmn/trigger` | `POST` | `X-Admin-Token` | `1 r/s` (`burst=3`), `<= 1 KB` (`413`) | Manually trigger Flowable `portfolioMonitor`. |
| `/api/control/fraud-wave` | `POST` | `X-Admin-Token` | `1 r/s` (`burst=3`), `<= 1 KB` (`413`) | Inject controlled fraud wave (`signature_mix`, `duration_s` `[10..300]`, `intensity` `[1.5..10.0]`). |
| `/api/control/fraud-wave/stop` | `POST` | `X-Admin-Token` | `1 r/s` (`burst=3`), `<= 1 KB` (`413`) | Cancel active fraud wave, revert to `baseline`, reset SPC surge state to `NORMAL`. |
| `/internal/bpmn/{action}` | `POST` | `X-Internal-Bpmn-Token` | Blocked (`404`) at Nginx; API caps `<= 256 KB` | Flowable callback endpoints (`gather`, `validate_drift`, `reclassify`, `publish_snapshot`, `triage_alerts`). |

### SSE Hub & Gapless Resume Protocol (`src/hackathon/server/sse.py`)

- **Single Listener Fan-Out:** One background task runs `store.listen_channel("hackathon_events")` with exponential reconnect backoff (`0.25 s..5 s`), hydrating compact pointer notifications and pushing frames to bounded per-client `asyncio.Queue(maxsize=256)` instances (`DEFAULT_MAX_SSE_CLIENTS = 100`, `503 + Retry-After: 5` at capacity).
- **Gapless `Last-Event-ID` Resume:** On connect, the hub registers the subscriber queue *before* reading the watermark, emits `hello`, replays missed events `(K, watermark]` (capped at `DEFAULT_REPLAY_CAP = 2000`, otherwise emitting `resync`), and deduplicates queued live events with `seq_id <= last_sent_seq`. Slow clients whose queues overflow receive `resync (reason="slow_client")` and are disconnected without blocking publishers.

### Zero-Dependency Frontend (`dashboard.py` + `live_ui.py`)

- **4 URL-Routable Tabs:**
  - `#live` (**Live Monitor**): Auto-enabled only when `GET /api/health` returns `200` (hidden with zero network calls when opened as a standalone `file://` `dashboard.html`). Features a continuous semantic-zoom HiDPI `<canvas>` (`10s` to `12m`), SPC control-chart overlays, cross-tab sticky `#fraudSurgeBanner`, inline Flowable BPMN SVG trace, filtered ticker (`All` / `Stress` / `Fraud`), and a locked presenter bar (`X-Admin-Token` stored exclusively in `sessionStorage`).
  - `#overview` (**Plain-English Overview**): Multi-dataset switcher, `Compare vs` baseline JSD & KPI deltas, 4-bullet executive summary, 5 customer-only KPI filter cards (including separate `Contract vs Behavior · Hidden Risk` and `Contract vs Behavior · Upgrade Pool` filters), AI/Rule-Based 6-segment pie & switcher, Risk vs. Opportunity panels, 3-axis behavioral bars, and Contract vs. Real Payment alluvial flow.
  - `#customers` (**Customer Lookup**): Searchable/sortable Account Explorer with axis-aware `PAY · SPEND · DRIFT` drivers, recommended actions, and RFC-4180 CSV export.
  - `#technical` (**Technical Proof**): HiDPI 2D PCA cluster map (68% covariance ellipses + biplot poles), 3-mode Payment × Spend matrix, adaptive L2 weight delta chart, and blind 5-world dot-range benchmark.
- **Zoom-to-Live State Machine:** Transitions cleanly across `OFFLINE | LIVE_ATTACHED | HISTORICAL_DETACHED | RECONNECTING`, opening `EventSource` before fetching `/api/series` so buffered ticks `<= watermark_seq_id` are dropped and `> watermark_seq_id` merge gaplessly into a bounded `600`-point ring buffer (`16`-entry history LRU cache, `120 ms` debounced `AbortController` fetches, `requestAnimationFrame` coalescing).

---

## 9. Deployment Topologies & Cloud Infrastructure

The live stack supports two production deployment topologies sharing the exact same hardened core Compose file (`docker/docker-compose.dashboard.yml`).

```mermaid
flowchart TB
    subgraph TopoA["Topology A: Shared Host (hp04 / Traefik)"]
        TR["Traefik Edge Proxy<br/>TLS ACME (mytlschallenge)<br/>flushinterval=100ms<br/>Host: hackathon.naumann.cloud"]
        subgraph NetA["docker_discovery (external)"]
            WEBA["web (nginx-unprivileged :8080)"]
        end
        subgraph IntA["hackathon_internal (internal: true)"]
            APIA["api (Starlette/uvicorn :8000)"]
            FLWA["flowable (7.1.0 REST :8080)"]
            DBA[("db (postgres:17-alpine :5432)")]
        end
        TR --> WEBA --> APIA
        APIA <--> FLWA
        APIA --> DBA
        FLWA --> DBA
    end

    subgraph TopoB["Topology B: Dedicated Azure Cloud (rg-hackathon, VNet 10.42.0.0/16)"]
        LAP["Team Windows Laptops<br/>(Hermes App + SSH Tunnel)"]
        WS["Central Workspace VM<br/>vm-hackathon-workspace (D4s_v5)<br/>scripts/operator.sh + az CLI<br/>local nginx vLLM pool LB"]
        GPU["Private H100 GPU Pool (No Public IP)<br/>vm-hackathon-h100-1..N (NC40ads_H100_v5)<br/>vLLM (:8000) + HACKATHON_LLM_API_KEY"]
        WEBVM["Web Page VM (vm-hackathon-web)<br/>Ports 80/443 Public, SSH VNet-Only<br/>Caddy 2.9 (auto-HTTPS, flush -1)<br/>-> web -> api -> flowable + db"]

        LAP -- "SSH Tunnel (127.0.0.1:8000)" --> WS
        WS -- "Private VNet :8000" --> GPU
        WS -- "Private VNet SSH<br/>(operator.sh web-deploy)" --> WEBVM
    end
```

### Container Hardening & Resource Budgets (`docker/docker-compose.dashboard.yml` + `standalone.yml`)

| Service | Image | Network(s) | Host Ports | Hardening | Limits (RAM / CPU / PIDs) | Healthcheck |
| --- | --- | --- | --- | --- | --- | --- |
| `db` | `postgres:17-alpine` | `hackathon_internal` | None | `no-new-privileges`, tuned `max_connections=60` | `512m` / `1.0` / `128` (`128m` shm) | `pg_isready` (10 s) |
| `flowable` | `flowable/flowable-rest:7.1.0` | `hackathon_internal` | None | `no-new-privileges`, bounded Hikari (`2..15`), JVM `-Xms256m -Xmx512m` | `768m` / `1.0` / `128` | `/actuator/health` Basic Auth (15 s) |
| `api` | Multi-stage `python:3.12-slim` (`Dockerfile.api`) | `hackathon_internal` | None | Non-root `10001:10001`, `read_only`, `cap_drop: ALL`, `no-new-privileges`, `/tmp` tmpfs `noexec,nosuid,nodev` | `512m` / `1.0` / `64` | Python stdlib `/api/health` (15 s) |
| `web` | `nginxinc/nginx-unprivileged:1.27-alpine` | `docker_discovery`, `hackathon_internal` | None | Unprivileged, `read_only`, `cap_drop: ALL`, `no-new-privileges`, tmpfs `/var/cache/nginx`, `/var/run`, `/tmp` | `128m` / `0.5` / `64` | `wget /healthz` (15 s) |
| `caddy` *(standalone only)* | `caddy:2.9-alpine` | `public_edge`, `hackathon_internal` | `80`, `443` | `no-new-privileges`, `flush_interval -1` for SSE | `128m` / `0.5` / `64` | Caddy TLS + upstream `web` |

---

## 10. Security, Privacy & Operational Guardrails

- **Network Isolation:** `hackathon_internal` is marked `internal: true`; `db`, `flowable`, and `api` cannot be reached directly from the host or internet. On Azure, H100 GPU VMs have **no public IP** and are reachable only through the Workspace VM's private VNet (`10.42.1.0/24`) and SSH tunnels.
- **Secret Hygiene:** Zero hardcoded credentials in Compose YAML or code; all tokens (`POSTGRES_PASSWORD`, `FLOWABLE_PASSWORD`, `INGEST_TOKEN`, `INTERNAL_BPMN_TOKEN`, `ADMIN_TOKEN`) use required `${VAR:?...}` env interpolation from files outside git (`chmod 600`). Azure Service Principals (`sp-hackathon-ops`) are scoped strictly to `rg-hackathon` and copied via `scp` (never embedded in cloud-init metadata).
- **Fail-Closed Authentication:** All privileged endpoints verify bearer headers using `hmac.compare_digest` (`401` missing, `403` invalid or unset secret).
- **Frontend Security & Strict CSP:** Nginx serves `default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'` plus `nosniff`, `DENY`, `no-referrer`, and `Permissions-Policy`. All dynamic SSE/API content is rendered via `textContent`/DOM APIs (zero `eval`, zero external CDNs, zero `localStorage`).
- **Production Data Guard:** Public unauthenticated dashboards (`hackathon.naumann.cloud`) are strictly restricted to synthetic and public benchmark datasets. Real issuer runs must place Traefik/Caddy authentication in front of `web` and pseudonymize `account_id`s (or pass `--no-dashboard`).

---

## 11. Quality Assurance, Evaluation Bars & Upgrade Paths

### Three-Tier CI Verification (`ci/contract.sh`)

| Target | What It Executes | Environment Requirements |
| --- | --- | --- |
| `ci-light` | `ruff check src tests` + full `pytest` suite (unit, contract, ML, fraud detector/generator, in-memory live & fraud-wave E2E, dashboard/CSP/hardening checks, stdlib guard). | Python 3.12 + `uv` only (no DB/Docker required). |
| `ci-heavy` | Spins up ephemeral isolated `postgres:17-alpine` + `flowable/flowable-rest:7.1.0` containers (cleaned up via `trap`), runs full `pytest` with **zero PG17/Flowable skips** (including real Flowable `fraudSurge=True` → `triage_alerts` → `endAlert` over PG `LISTEN/NOTIFY` SSE), plus 6-scenario 250-account round-trip verifying `statement_math_ok_rate == 1.0`. | Docker + Python 3.12 + `uv`. |
| `ci-nightly` | Runs `ci-heavy` + full blind multi-world benchmark (`python -m hackathon.eval.benchmark`). | Docker + Python 3.12 + `uv`. |

### Pinned Blind Evaluation Bars (`SPEC.md`)

- **Segmentation & 3-Axis Accuracy (5 scenarios):** 6-segment macro-F1/ARI/NMI `>= 0.75`, Payment `>= 0.75`, Spend Persona ARI `>= 0.80`, Trajectory `>= 0.80`.
- **Noise & Scale Invariance:** Clean vs. `prod-dirty-noise` agreement `>= 0.85` (6-segment & spend) / `>= 0.90` (payment); `1.8×` CHF rescaling agreement `>= 0.98` (payment & fraud) / `>= 0.95` (6-segment/spend/trajectory).
- **Fraud Detection Bar:** Episode recall `>= 0.85`, hard-negative benign look-alike FPR `<= 0.02`, `1.8×` CHF scale invariance `>= 0.98`.

### Documented Architectural Ceilings & Upgrade Paths (`# ponytail:`)

The codebase intentionally favors minimal operational complexity while preserving clean seam boundaries for production scale-out:

| Component | Current Implementation Ceiling | Zero-Rewrite Upgrade Path |
| --- | --- | --- |
| **Flowable BPMN Service Tasks** | Synchronous `flowable:type="http"` callbacks assume `~10–30 s` completion (`requestTimeout=15000 ms`). | Switch task attributes to `flowable:type="external-worker"` + `flowable:topic="..."` with zero BPMN graph or PostgreSQL schema changes. |
| **Fraud Fast-Path Sliding State** | Bounded in-memory deques (`maxlen=32`/account) targeting `<= ~50k` active cards per API worker. | Externalize sliding windows to Redis/Valkey or a Flink stateful operator behind the same `FraudSignatureDetector` interface. |
| **Fraud Meta-Scoring** | Hand-calibrated Noisy-OR evidence fusion over 7 behavioral monitors (`e_1..e_7`). | Train a LightGBM meta-scorer on `(e_1..e_7, peer_context)` once labeled issuer chargeback history is available. |
| **Time-Series Storage** | Single-node PostgreSQL 17 with BRIN indexes and batched retention pruning. | Partition `raw_events` and rollup tables by `ts_ms` (native PG declarative partitioning or TimescaleDB hypertables) without changing `EventStore` queries. |
