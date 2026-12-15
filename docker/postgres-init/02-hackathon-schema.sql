-- Canonical PostgreSQL 17 schema for hackathon live time-series & fraud control plane.
-- Mounted at /docker-entrypoint-initdb.d:ro for fresh DB boot; mirrors PostgresStore.init_schema()
-- in src/hackathon/store/postgres_store.py (which also runs idempotent IF NOT EXISTS / ADD COLUMN
-- migrations on API startup).
--
-- Note: Flowable 7.1.0 manages its own 62 ACT_* / FLW_* engine tables inside schema `flowable`
-- (created by 01-flowable-schema.sql) via Liquibase on Flowable container startup.

-- 1. Append-only raw event log (7-day retention pruned by LiveRuntime)
CREATE TABLE IF NOT EXISTS raw_events (
    seq_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE,
    ts_ms BIGINT NOT NULL,
    event_type TEXT NOT NULL,
    scenario TEXT NOT NULL,
    account_id TEXT NOT NULL,
    txn_role TEXT NOT NULL,
    mcc_group TEXT NOT NULL,
    amount_chf DOUBLE PRECISION NOT NULL,
    signed_chf DOUBLE PRECISION NOT NULL,
    is_fx BOOLEAN NOT NULL,
    is_stress BOOLEAN NOT NULL,
    payload JSONB NOT NULL,
    is_fraud_suspect BOOLEAN NOT NULL DEFAULT FALSE,
    fraud_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    fraud_signatures JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_raw_ts_brin
    ON raw_events USING BRIN (ts_ms, seq_id);
CREATE INDEX IF NOT EXISTS idx_raw_acct_ts
    ON raw_events (account_id, ts_ms);
CREATE INDEX IF NOT EXISTS idx_raw_fraud_ts
    ON raw_events (ts_ms DESC, seq_id DESC) WHERE is_fraud_suspect;

-- 2. Fixed-resolution transactional additive rollups (10s, 1m, 1h, 1d)
--    (1s queries read raw_events; 5m queries re-bucket rollup_1m on read)
CREATE TABLE IF NOT EXISTS rollup_10s (
    bucket_ms BIGINT NOT NULL,
    dim_key TEXT NOT NULL,
    txn_count BIGINT NOT NULL,
    spend_sum DOUBLE PRECISION NOT NULL,
    spend_sq_sum DOUBLE PRECISION NOT NULL,
    reversal_sum DOUBLE PRECISION NOT NULL,
    fx_count BIGINT NOT NULL,
    stress_count BIGINT NOT NULL,
    min_amt DOUBLE PRECISION NOT NULL,
    max_amt DOUBLE PRECISION NOT NULL,
    fraud_count BIGINT NOT NULL DEFAULT 0,
    fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket_ms, dim_key)
);
CREATE INDEX IF NOT EXISTS idx_rollup_10s_dim
    ON rollup_10s (dim_key, bucket_ms);

CREATE TABLE IF NOT EXISTS rollup_1m (
    bucket_ms BIGINT NOT NULL,
    dim_key TEXT NOT NULL,
    txn_count BIGINT NOT NULL,
    spend_sum DOUBLE PRECISION NOT NULL,
    spend_sq_sum DOUBLE PRECISION NOT NULL,
    reversal_sum DOUBLE PRECISION NOT NULL,
    fx_count BIGINT NOT NULL,
    stress_count BIGINT NOT NULL,
    min_amt DOUBLE PRECISION NOT NULL,
    max_amt DOUBLE PRECISION NOT NULL,
    fraud_count BIGINT NOT NULL DEFAULT 0,
    fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket_ms, dim_key)
);
CREATE INDEX IF NOT EXISTS idx_rollup_1m_dim
    ON rollup_1m (dim_key, bucket_ms);

CREATE TABLE IF NOT EXISTS rollup_1h (
    bucket_ms BIGINT NOT NULL,
    dim_key TEXT NOT NULL,
    txn_count BIGINT NOT NULL,
    spend_sum DOUBLE PRECISION NOT NULL,
    spend_sq_sum DOUBLE PRECISION NOT NULL,
    reversal_sum DOUBLE PRECISION NOT NULL,
    fx_count BIGINT NOT NULL,
    stress_count BIGINT NOT NULL,
    min_amt DOUBLE PRECISION NOT NULL,
    max_amt DOUBLE PRECISION NOT NULL,
    fraud_count BIGINT NOT NULL DEFAULT 0,
    fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket_ms, dim_key)
);
CREATE INDEX IF NOT EXISTS idx_rollup_1h_dim
    ON rollup_1h (dim_key, bucket_ms);

CREATE TABLE IF NOT EXISTS rollup_1d (
    bucket_ms BIGINT NOT NULL,
    dim_key TEXT NOT NULL,
    txn_count BIGINT NOT NULL,
    spend_sum DOUBLE PRECISION NOT NULL,
    spend_sq_sum DOUBLE PRECISION NOT NULL,
    reversal_sum DOUBLE PRECISION NOT NULL,
    fx_count BIGINT NOT NULL,
    stress_count BIGINT NOT NULL,
    min_amt DOUBLE PRECISION NOT NULL,
    max_amt DOUBLE PRECISION NOT NULL,
    fraud_count BIGINT NOT NULL DEFAULT 0,
    fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket_ms, dim_key)
);
CREATE INDEX IF NOT EXISTS idx_rollup_1d_dim
    ON rollup_1d (dim_key, bucket_ms);

-- 3. Monthly billing-cycle rollup (kept forever)
CREATE TABLE IF NOT EXISTS rollup_cycle (
    cycle_ym TEXT NOT NULL,
    dim_key TEXT NOT NULL,
    txn_count BIGINT NOT NULL,
    spend_sum DOUBLE PRECISION NOT NULL,
    spend_sq_sum DOUBLE PRECISION NOT NULL,
    reversal_sum DOUBLE PRECISION NOT NULL,
    fx_count BIGINT NOT NULL,
    stress_count BIGINT NOT NULL,
    min_amt DOUBLE PRECISION NOT NULL,
    max_amt DOUBLE PRECISION NOT NULL,
    fraud_count BIGINT NOT NULL DEFAULT 0,
    fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    PRIMARY KEY (cycle_ym, dim_key)
);
CREATE INDEX IF NOT EXISTS idx_rollup_cycle_dim
    ON rollup_cycle (dim_key, cycle_ym);

-- 4. Incremental per-account behavioral & 3-axis classification state
CREATE TABLE IF NOT EXISTS account_live_state (
    account_id TEXT PRIMARY KEY,
    updated_ts_ms BIGINT NOT NULL,
    scenario TEXT NOT NULL,
    customer_segment TEXT,
    payment_class TEXT,
    spend_persona TEXT,
    trajectory_class TEXT,
    state_json JSONB NOT NULL
);

-- 5. Portfolio reclassification & drift snapshots
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    seq_id BIGINT NOT NULL,
    ts_ms BIGINT NOT NULL,
    scenario TEXT NOT NULL,
    window_txns BIGINT NOT NULL,
    segment_counts JSONB NOT NULL,
    axis_counts JSONB NOT NULL,
    jsd_vs_baseline DOUBLE PRECISION NOT NULL,
    statement_math_ok_rate DOUBLE PRECISION NOT NULL,
    hidden_risk_count BIGINT NOT NULL,
    emerging_stress_count BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts
    ON portfolio_snapshots (ts_ms DESC, seq_id DESC);

-- 6. Triaged risk & fraud alert cases
CREATE TABLE IF NOT EXISTS alert_cases (
    case_id TEXT PRIMARY KEY,
    ts_ms BIGINT NOT NULL,
    account_id TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    drivers JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts
    ON alert_cases (ts_ms DESC, case_id DESC);

-- 7. Flowable BPMN audit trace events
CREATE TABLE IF NOT EXISTS bpmn_runs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id TEXT NOT NULL,
    process_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_name TEXT NOT NULL,
    status TEXT NOT NULL,
    branch TEXT NOT NULL,
    ts_ms BIGINT NOT NULL,
    payload_summary JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bpmn_ts
    ON bpmn_runs (ts_ms DESC, id DESC);

-- 8. Macro fraud surge SPC state transitions (NORMAL | ELEVATED | SURGE)
CREATE TABLE IF NOT EXISTS fraud_surge_events (
    surge_id TEXT PRIMARY KEY,
    ts_ms BIGINT NOT NULL,
    state TEXT NOT NULL,
    payload JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fraud_surge_ts
    ON fraud_surge_events (ts_ms DESC, surge_id DESC);
