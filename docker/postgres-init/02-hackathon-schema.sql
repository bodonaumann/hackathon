-- Canonical PostgreSQL 17 schema for hackathon (`public` schema).
-- Mounted at /docker-entrypoint-initdb.d:ro for fresh DB boot.
--
-- Contains two complementary sections inside `public`:
--   Part A: Canonical 7-table Swiss credit-card dataset schema based on the
--           7 CSVs in full_dataset.zip (`SPEC.md` [DATA-1] / [DATA-2]),
--           preserving raw CSV monetary units (Rappen BIGINT on
--           accounts.current_balance_amt and account_statements.*_amt;
--           CHF NUMERIC elsewhere) plus CHF-normalized views.
--   Part B: Live time-series, additive rollups & fraud control plane (11 tables),
--           mirroring PostgresStore.init_schema() in
--           src/hackathon/store/postgres_store.py (which also runs idempotent
--           IF NOT EXISTS / ADD COLUMN migrations on API startup).
--
-- Note: Flowable 7.1.0 manages its own 62 ACT_* / FLW_* engine tables inside
-- schema `flowable` (created by 01-flowable-schema.sql) via Liquibase on boot.
--
-- CSV import notes (Part A):
--   - Load order for FKs: merchant_categories -> txn_type_codes -> customers ->
--     accounts -> cards -> account_statements -> cleared_transactions.
--   - Empty cells ("") map to SQL NULL; 0/1 flags map directly to BOOLEAN.
--   - 2-digit birth years (DD-MON-YY) need a century guard on import (e.g. '83' -> 1983).
--   - cleared_transactions.txn_time uses dot separators (HH.MM.SS) in CSV; replace '.' with ':'.

-- =============================================================================
-- PART A: Canonical 7-Table Swiss Card Dataset Schema (from full_dataset.zip)
-- =============================================================================

-- A1. Merchant Category Codes lookup (merchant_categories.csv)
CREATE TABLE IF NOT EXISTS merchant_categories (
    mcc TEXT PRIMARY KEY,
    category_name TEXT NOT NULL,
    mcc_group TEXT NOT NULL,
    group_name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_merchant_categories_group
    ON merchant_categories (mcc_group);

-- A2. Transaction Type Codes lookup (txn_type_codes.csv)
-- Note: accounts.institution_code ('ABC1') differs from txn_type_codes.institution_code ('ABC'),
-- so txn_type_code alone is the primary key referenced by cleared_transactions.
CREATE TABLE IF NOT EXISTS txn_type_codes (
    institution_code TEXT NOT NULL,
    txn_type_code TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    type_group TEXT NOT NULL,
    debit_credit_code TEXT NOT NULL CHECK (debit_credit_code IN ('DEBT', 'CRED'))
);

-- A3. Customers (customers.csv)
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    first_name TEXT NOT NULL,
    family_name TEXT NOT NULL,
    birth_date DATE,
    language_code TEXT,
    gender_code TEXT,
    branch_code TEXT,
    main_contact_id TEXT
);
ALTER TABLE customers ADD COLUMN IF NOT EXISTS email TEXT;
ALTER TABLE customers ADD COLUMN IF NOT EXISTS phone TEXT;
ALTER TABLE customers ADD COLUMN IF NOT EXISTS city TEXT;
ALTER TABLE customers ADD COLUMN IF NOT EXISTS country_code TEXT DEFAULT 'CHE';
ALTER TABLE customers ADD COLUMN IF NOT EXISTS is_synthetic BOOLEAN NOT NULL DEFAULT TRUE;
CREATE INDEX IF NOT EXISTS idx_customers_branch
    ON customers (branch_code, customer_id);
CREATE INDEX IF NOT EXISTS idx_customers_name_lower
    ON customers (lower(family_name), lower(first_name));

-- A4. Credit Card Accounts (accounts.csv)
-- Monetary units: credit_limit_amt, cash_limit_amt, highest_payment_amt in CHF;
--                 current_balance_amt in Rappen (1/100 CHF; may be negative on credit balance).
CREATE TABLE IF NOT EXISTS accounts (
    institution_code TEXT NOT NULL,
    account_type_code TEXT NOT NULL,
    account_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers (customer_id),
    credit_limit_amt NUMERIC(14, 2) NOT NULL,
    cash_limit_amt NUMERIC(14, 2) NOT NULL,
    current_cycle_nbr INTEGER NOT NULL,
    preferred_cycle_day SMALLINT NOT NULL CHECK (preferred_cycle_day BETWEEN 1 AND 31),
    number_active_cards SMALLINT NOT NULL CHECK (number_active_cards >= 0),
    current_balance_amt BIGINT NOT NULL,
    auto_status_code TEXT,
    manual_status_code TEXT,
    direct_debit_flag BOOLEAN NOT NULL DEFAULT FALSE,
    open_date DATE,
    payment_history TEXT,
    highest_payment_date DATE,
    highest_payment_amt NUMERIC(14, 2),
    guarantee_type_code TEXT,
    fixed_payment_code TEXT,
    travel_insurance_flag BOOLEAN NOT NULL DEFAULT FALSE,
    segment_code TEXT
);
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS tla_id TEXT;
CREATE INDEX IF NOT EXISTS idx_accounts_customer
    ON accounts (customer_id);
CREATE INDEX IF NOT EXISTS idx_accounts_segment
    ON accounts (segment_code);

-- A5. Payment Cards (cards.csv)
-- Monetary units: spending_limit_amt, cash_limit_amt, available_amt, transferable_credit_amt in CHF.
CREATE TABLE IF NOT EXISTS cards (
    card_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts (account_id),
    customer_id TEXT NOT NULL REFERENCES customers (customer_id),
    product TEXT NOT NULL,
    card_organization_code TEXT NOT NULL,
    card_number_hash TEXT NOT NULL UNIQUE,
    pan TEXT NOT NULL UNIQUE,
    card_status TEXT NOT NULL,
    plastic_status_code TEXT,
    plastic_id TEXT NOT NULL,
    plastic_issue_nbr SMALLINT NOT NULL CHECK (plastic_issue_nbr >= 0),
    plastic_style_code TEXT NOT NULL,
    production_status_code TEXT NOT NULL,
    issue_date DATE,
    valid_from_date DATE,
    valid_to_date DATE,
    embosser_name TEXT,
    currency_code TEXT NOT NULL,
    spending_limit_amt NUMERIC(14, 2) NOT NULL,
    cash_limit_amt NUMERIC(14, 2) NOT NULL,
    available_amt NUMERIC(14, 2) NOT NULL,
    transferable_credit_amt NUMERIC(14, 2) NOT NULL DEFAULT 0,
    holder_first_name TEXT,
    holder_family_name TEXT,
    holder_birth_date DATE,
    branch_code TEXT,
    secure3d_enrolled BOOLEAN NOT NULL DEFAULT FALSE,
    is_virtual BOOLEAN NOT NULL DEFAULT FALSE,
    money_send_flag BOOLEAN NOT NULL DEFAULT FALSE,
    CHECK (valid_to_date IS NULL OR valid_from_date IS NULL OR valid_to_date >= valid_from_date)
);
ALTER TABLE cards ADD COLUMN IF NOT EXISTS kost_path TEXT;
CREATE INDEX IF NOT EXISTS idx_cards_account
    ON cards (account_id);
CREATE INDEX IF NOT EXISTS idx_cards_customer
    ON cards (customer_id);

-- A6. Monthly Billing Statements (account_statements.csv)
-- Monetary units: ALL *_amt columns in Rappen (1/100 CHF; balances may be negative on credit balance).
CREATE TABLE IF NOT EXISTS account_statements (
    statement_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts (account_id),
    statement_date DATE NOT NULL,
    period_start_date DATE NOT NULL,
    period_end_date DATE NOT NULL,
    payment_due_date DATE,
    currency_code TEXT NOT NULL,
    opening_balance_amt BIGINT NOT NULL,
    total_debits_amt BIGINT NOT NULL,
    total_credits_amt BIGINT NOT NULL,
    closing_balance_amt BIGINT NOT NULL,
    closing_min_payment_amt BIGINT NOT NULL,
    credit_limit_amt BIGINT NOT NULL,
    fixed_payment_code TEXT,
    statement_type_code TEXT NOT NULL,
    CHECK (period_end_date >= period_start_date)
);
CREATE INDEX IF NOT EXISTS idx_statements_account_period
    ON account_statements (account_id, period_end_date DESC);

-- A7. Cleared Transactions (cleared_transactions.csv)
-- Monetary units: txn_amount in txn_currency major units; posting_amount and markup_amt in CHF.
CREATE TABLE IF NOT EXISTS cleared_transactions (
    transaction_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts (account_id),
    txn_type_code TEXT NOT NULL REFERENCES txn_type_codes (txn_type_code),
    txn_date DATE NOT NULL,
    txn_currency TEXT NOT NULL,
    txn_amount NUMERIC(14, 2) NOT NULL,
    posting_currency TEXT NOT NULL,
    posting_amount NUMERIC(14, 2) NOT NULL,
    card_number_hash TEXT REFERENCES cards (card_number_hash),
    debit_credit_code TEXT NOT NULL CHECK (debit_credit_code IN ('DEBT', 'CRED')),
    mcc TEXT REFERENCES merchant_categories (mcc),
    on_statement_flag BOOLEAN NOT NULL DEFAULT TRUE,
    txn_time TIME,
    txn_description TEXT,
    posting_date DATE,
    markup_pct NUMERIC(6, 4),
    markup_amt NUMERIC(14, 2),
    exchange_rate NUMERIC(12, 6),
    authorization_code TEXT,
    merchant_id TEXT,
    merchant_name TEXT,
    merchant_city TEXT,
    merchant_country TEXT,
    terminal_id TEXT,
    dcc_flag BOOLEAN NOT NULL DEFAULT FALSE
);
ALTER TABLE cleared_transactions ADD COLUMN IF NOT EXISTS wallet_id TEXT;
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_cleared_transactions_wallet_id_hex16'
          AND conrelid = 'cleared_transactions'::regclass
    ) THEN
        ALTER TABLE cleared_transactions
            ADD CONSTRAINT chk_cleared_transactions_wallet_id_hex16
            CHECK (wallet_id IS NULL OR wallet_id ~ '^[0-9A-F]{16}$');
    END IF;
END $$;
CREATE INDEX IF NOT EXISTS idx_cleared_txns_account_posting
    ON cleared_transactions (account_id, posting_date);
CREATE INDEX IF NOT EXISTS idx_cleared_txns_account_txn_date
    ON cleared_transactions (account_id, txn_date);
CREATE INDEX IF NOT EXISTS idx_cleared_txns_card_hash
    ON cleared_transactions (card_number_hash) WHERE card_number_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_cleared_txns_mcc
    ON cleared_transactions (mcc) WHERE mcc IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_cleared_txns_type
    ON cleared_transactions (txn_type_code);
CREATE INDEX IF NOT EXISTS idx_cleared_txns_wallet_id
    ON cleared_transactions (wallet_id) WHERE wallet_id IS NOT NULL;

-- A8. Clearing Batches (daily clearing file audit log)
CREATE TABLE IF NOT EXISTS clearing_batches (
    batch_id TEXT PRIMARY KEY,
    clearing_date DATE NOT NULL,
    file_name TEXT NOT NULL,
    total_records INTEGER NOT NULL,
    matched_count INTEGER NOT NULL,
    unmatched_count INTEGER NOT NULL,
    total_cleared_chf NUMERIC(14, 2) NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('COMPLETED', 'PARTIAL_EXCEPTIONS')),
    created_ts_ms BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clearing_batches_ts
    ON clearing_batches (created_ts_ms DESC);

-- A9. Authorized Transactions (pending live authorizations matched into cleared_transactions on daily clearing)
CREATE TABLE IF NOT EXISTS authorized_transactions (
    auth_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    card_number_hash TEXT,
    txn_type_code TEXT NOT NULL,
    auth_date DATE NOT NULL,
    auth_time TIME,
    txn_currency TEXT NOT NULL,
    txn_amount NUMERIC(14, 2) NOT NULL,
    posting_currency TEXT NOT NULL,
    posting_amount NUMERIC(14, 2) NOT NULL,
    debit_credit_code TEXT NOT NULL CHECK (debit_credit_code IN ('DEBT', 'CRED')),
    mcc TEXT,
    authorization_code TEXT NOT NULL,
    merchant_id TEXT,
    merchant_name TEXT,
    merchant_city TEXT,
    merchant_country TEXT,
    terminal_id TEXT,
    dcc_flag BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING', 'MATCHED', 'UNMATCHED', 'EXPIRED')),
    clearing_batch_id TEXT REFERENCES clearing_batches (batch_id),
    matched_transaction_id TEXT,
    created_ts_ms BIGINT NOT NULL,
    cleared_ts_ms BIGINT
);
CREATE INDEX IF NOT EXISTS idx_auth_txns_status_date
    ON authorized_transactions (status, auth_date, created_ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_auth_txns_status_ts
    ON authorized_transactions (status, created_ts_ms DESC, auth_id DESC);
CREATE INDEX IF NOT EXISTS idx_auth_txns_acct_code
    ON authorized_transactions (account_id, authorization_code);

-- A10. Dashboard User Profiles (linked by username to Process Inspector / OIDC identity)
CREATE TABLE IF NOT EXISTS user_profiles (
    username TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    email TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'VIEWER',
    theme TEXT NOT NULL DEFAULT 'dark' CHECK (theme IN ('dark', 'light')),
    default_speedup INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    updated_ts_ms BIGINT NOT NULL
);

-- A11. CHF-normalized convenience views over Rappen-denominated tables ([DATA-2])
CREATE OR REPLACE VIEW accounts_chf AS
SELECT
    a.*,
    ROUND(a.current_balance_amt / 100.0, 2)::NUMERIC(14, 2) AS current_balance_chf
FROM accounts AS a;

CREATE OR REPLACE VIEW account_statements_chf AS
SELECT
    s.*,
    ROUND(s.opening_balance_amt / 100.0, 2)::NUMERIC(14, 2) AS opening_balance_chf,
    ROUND(s.total_debits_amt / 100.0, 2)::NUMERIC(14, 2) AS total_debits_chf,
    ROUND(s.total_credits_amt / 100.0, 2)::NUMERIC(14, 2) AS total_credits_chf,
    ROUND(s.closing_balance_amt / 100.0, 2)::NUMERIC(14, 2) AS closing_balance_chf,
    ROUND(s.closing_min_payment_amt / 100.0, 2)::NUMERIC(14, 2) AS closing_min_payment_chf,
    ROUND(s.credit_limit_amt / 100.0, 2)::NUMERIC(14, 2) AS credit_limit_chf,
    (s.opening_balance_amt + s.total_debits_amt - s.total_credits_amt = s.closing_balance_amt)
        AS statement_math_ok
FROM account_statements AS s;

-- =============================================================================
-- PART B: Live Time-Series, Rollups & Fraud Control Plane (PostgresStore)
-- Note: Live streaming tables intentionally omit FKs to `accounts` so synthetic
--       live generators can stream events without pre-loading batch CSV tables.
-- =============================================================================

-- 1. Append-only raw event log (24h retention pruned by LiveRuntime)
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
ALTER TABLE account_live_state ADD COLUMN IF NOT EXISTS customer_id TEXT;
CREATE INDEX IF NOT EXISTS idx_account_live_state_segment
    ON account_live_state (customer_segment, updated_ts_ms DESC, account_id);
CREATE INDEX IF NOT EXISTS idx_account_live_state_customer
    ON account_live_state (customer_id);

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
