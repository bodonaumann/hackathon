"""PostgreSQL 17 multi-resolution EventStore using psycopg v3 + ConnectionPool."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

from hackathon.contract.schema import ISO_MCC_LABELS, MCC_GROUP_LABELS
from hackathon.live_contracts import (
    ALLOWED_CHANNELS,
    BUCKET_MS_MAP,
    AlertCaseEvent,
    BpmnStateEvent,
    FraudSurgeEvent,
    IngestResult,
    PortfolioSnapshotEvent,
    SeriesBucket,
    SeriesResponse,
    TxnEvent,
)
from hackathon.store.protocol import (
    CANONICAL_LOAD_ORDER,
    DEFAULT_WALLET_TOKEN_RATE,
    FIXED_ROLLUP_TABLES,
    RETENTION_MS,
    WalletIdAssigner,
    assemble_customer_detail_dict,
    assemble_customer_list_and_counts,
    build_customer_account_record,
    build_customer_record_from_row,
    convert_canonical_cell,
    cycle_ym_to_ts_ms,
    encode_notify_payload,
    iter_canonical_csv_tables,
    preaggregate_rollups,
    summarize_organic_spend_preferences,
    synthesize_customer_contact,
    ts_to_cycle_ym,
    validate_customer_list_args,
    validate_query_args,
)

# ponytail: plain PG17 tables + BRIN + transactional additive rollups handle ~20k-50k
# batched events/s without extensions. Upgrade path above that ceiling: convert raw_events
# and rollup_* into TimescaleDB hypertables + continuous aggregates behind EventStore.

_SCHEMA_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_PRUNE_BATCH_SIZE = 5_000

# Canonical 7-table Swiss card dataset DDL (mirrors docker/postgres-init/02-hackathon-schema.sql Part A).
_CANONICAL_7_TABLE_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS merchant_categories (
        mcc TEXT PRIMARY KEY,
        category_name TEXT NOT NULL,
        mcc_group TEXT NOT NULL,
        group_name TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_merchant_categories_group ON merchant_categories (mcc_group)",
    """
    CREATE TABLE IF NOT EXISTS txn_type_codes (
        institution_code TEXT NOT NULL,
        txn_type_code TEXT PRIMARY KEY,
        description TEXT NOT NULL,
        type_group TEXT NOT NULL,
        debit_credit_code TEXT NOT NULL CHECK (debit_credit_code IN ('DEBT', 'CRED'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        first_name TEXT NOT NULL,
        family_name TEXT NOT NULL,
        birth_date DATE,
        language_code TEXT,
        gender_code TEXT,
        branch_code TEXT,
        main_contact_id TEXT
    )
    """,
    "ALTER TABLE customers ADD COLUMN IF NOT EXISTS email TEXT",
    "ALTER TABLE customers ADD COLUMN IF NOT EXISTS phone TEXT",
    "ALTER TABLE customers ADD COLUMN IF NOT EXISTS city TEXT",
    "ALTER TABLE customers ADD COLUMN IF NOT EXISTS country_code TEXT DEFAULT 'CHE'",
    "ALTER TABLE customers ADD COLUMN IF NOT EXISTS is_synthetic BOOLEAN NOT NULL DEFAULT TRUE",
    "CREATE INDEX IF NOT EXISTS idx_customers_branch ON customers (branch_code, customer_id)",
    "CREATE INDEX IF NOT EXISTS idx_customers_name_lower ON customers (lower(family_name), lower(first_name))",
    """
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
    )
    """,
    "ALTER TABLE accounts ADD COLUMN IF NOT EXISTS tla_id TEXT",
    "CREATE INDEX IF NOT EXISTS idx_accounts_customer ON accounts (customer_id)",
    "CREATE INDEX IF NOT EXISTS idx_accounts_segment ON accounts (segment_code)",
    """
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
    )
    """,
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS kost_path TEXT",
    "CREATE INDEX IF NOT EXISTS idx_cards_account ON cards (account_id)",
    "CREATE INDEX IF NOT EXISTS idx_cards_customer ON cards (customer_id)",
    """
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
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_statements_account_period ON account_statements (account_id, period_end_date DESC)",
    """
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
    )
    """,
    "ALTER TABLE cleared_transactions ADD COLUMN IF NOT EXISTS wallet_id TEXT",
    """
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
    END $$
    """,
    "CREATE INDEX IF NOT EXISTS idx_cleared_txns_account_posting ON cleared_transactions (account_id, posting_date)",
    "CREATE INDEX IF NOT EXISTS idx_cleared_txns_account_txn_date ON cleared_transactions (account_id, txn_date)",
    "CREATE INDEX IF NOT EXISTS idx_cleared_txns_card_hash ON cleared_transactions (card_number_hash) WHERE card_number_hash IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_cleared_txns_mcc ON cleared_transactions (mcc) WHERE mcc IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_cleared_txns_type ON cleared_transactions (txn_type_code)",
    "CREATE INDEX IF NOT EXISTS idx_cleared_txns_wallet_id ON cleared_transactions (wallet_id) WHERE wallet_id IS NOT NULL",
    """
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
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_clearing_batches_ts ON clearing_batches (created_ts_ms DESC)",
    """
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
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_auth_txns_status_date ON authorized_transactions (status, auth_date, created_ts_ms DESC)",
    "CREATE INDEX IF NOT EXISTS idx_auth_txns_status_ts ON authorized_transactions (status, created_ts_ms DESC, auth_id DESC)",
    "CREATE INDEX IF NOT EXISTS idx_auth_txns_acct_code ON authorized_transactions (account_id, authorization_code)",
    """
    CREATE TABLE IF NOT EXISTS user_profiles (
        username TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        email TEXT NOT NULL DEFAULT '',
        role TEXT NOT NULL DEFAULT 'VIEWER',
        theme TEXT NOT NULL DEFAULT 'light' CHECK (theme IN ('dark', 'light')),
        default_speedup INTEGER NOT NULL DEFAULT 1,
        notes TEXT NOT NULL DEFAULT '',
        updated_ts_ms BIGINT NOT NULL
    )
    """,
    "DROP VIEW IF EXISTS accounts_chf",
    """
    CREATE OR REPLACE VIEW accounts_chf AS
    SELECT
        a.*,
        ROUND(a.current_balance_amt / 100.0, 2)::NUMERIC(14, 2) AS current_balance_chf
    FROM accounts AS a
    """,
    """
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
    FROM account_statements AS s
    """,
)

_INSERT_RAW_SQL = """
INSERT INTO raw_events (
    event_id, ts_ms, event_type, scenario, account_id, txn_role, mcc_group,
    amount_chf, signed_chf, is_fx, is_stress, payload,
    is_fraud_suspect, fraud_score, fraud_signatures
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (event_id) DO NOTHING
RETURNING seq_id, event_id
"""

_UPSERT_CYCLE_SQL = """
INSERT INTO rollup_cycle (
    cycle_ym, dim_key, txn_count, spend_sum, spend_sq_sum, reversal_sum,
    fx_count, stress_count, min_amt, max_amt, fraud_count, fraud_chf
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (cycle_ym, dim_key) DO UPDATE SET
    txn_count = rollup_cycle.txn_count + EXCLUDED.txn_count,
    spend_sum = rollup_cycle.spend_sum + EXCLUDED.spend_sum,
    spend_sq_sum = rollup_cycle.spend_sq_sum + EXCLUDED.spend_sq_sum,
    reversal_sum = rollup_cycle.reversal_sum + EXCLUDED.reversal_sum,
    fx_count = rollup_cycle.fx_count + EXCLUDED.fx_count,
    stress_count = rollup_cycle.stress_count + EXCLUDED.stress_count,
    min_amt = LEAST(rollup_cycle.min_amt, EXCLUDED.min_amt),
    max_amt = GREATEST(rollup_cycle.max_amt, EXCLUDED.max_amt),
    fraud_count = rollup_cycle.fraud_count + EXCLUDED.fraud_count,
    fraud_chf = rollup_cycle.fraud_chf + EXCLUDED.fraud_chf
"""

_PRUNE_TARGETS: tuple[tuple[str, str], ...] = (
    ("raw_events", "ts_ms"),
    ("rollup_10s", "bucket_ms"),
    ("rollup_1m", "bucket_ms"),
    ("rollup_1h", "bucket_ms"),
)


def _fixed_upsert_sql(table_name: str) -> sql.Composed:
    tbl = sql.Identifier(table_name)
    return sql.SQL(
        """
        INSERT INTO {tbl} (
            bucket_ms, dim_key, txn_count, spend_sum, spend_sq_sum, reversal_sum,
            fx_count, stress_count, min_amt, max_amt, fraud_count, fraud_chf
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (bucket_ms, dim_key) DO UPDATE SET
            txn_count = {tbl}.txn_count + EXCLUDED.txn_count,
            spend_sum = {tbl}.spend_sum + EXCLUDED.spend_sum,
            spend_sq_sum = {tbl}.spend_sq_sum + EXCLUDED.spend_sq_sum,
            reversal_sum = {tbl}.reversal_sum + EXCLUDED.reversal_sum,
            fx_count = {tbl}.fx_count + EXCLUDED.fx_count,
            stress_count = {tbl}.stress_count + EXCLUDED.stress_count,
            min_amt = LEAST({tbl}.min_amt, EXCLUDED.min_amt),
            max_amt = GREATEST({tbl}.max_amt, EXCLUDED.max_amt),
            fraud_count = {tbl}.fraud_count + EXCLUDED.fraud_count,
            fraud_chf = {tbl}.fraud_chf + EXCLUDED.fraud_chf
        """
    ).format(tbl=tbl)


class PostgresStore:
    """PostgreSQL 17 implementation of EventStore."""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "public",
        min_size: int = 1,
        max_size: int = 8,
    ) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("dsn must be a non-empty PostgreSQL connection string")
        if not isinstance(schema, str) or not _SCHEMA_NAME_RE.match(schema):
            raise ValueError(f"invalid PostgreSQL schema name: {schema!r}")
        self._dsn = dsn
        self._schema = schema
        conn_kwargs: dict[str, Any] = {}
        if schema != "public":
            conn_kwargs["options"] = f"-c search_path={schema},public"
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            kwargs=conn_kwargs or None,
            open=True,
        )

    def init_schema(self) -> None:
        with self._pool.connection() as conn, conn.transaction():
            if self._schema != "public":
                conn.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self._schema))
                )
                conn.execute(
                    sql.SQL("SET LOCAL search_path TO {}, public").format(
                        sql.Identifier(self._schema)
                    )
                )

            for ddl_stmt in _CANONICAL_7_TABLE_DDL:
                conn.execute(ddl_stmt)

            conn.execute(
                """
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
                    )
                    """
            )
            conn.execute(
                "ALTER TABLE raw_events "
                "ADD COLUMN IF NOT EXISTS is_fraud_suspect BOOLEAN NOT NULL DEFAULT FALSE"
            )
            conn.execute(
                "ALTER TABLE raw_events "
                "ADD COLUMN IF NOT EXISTS fraud_score DOUBLE PRECISION NOT NULL DEFAULT 0.0"
            )
            conn.execute(
                "ALTER TABLE raw_events "
                "ADD COLUMN IF NOT EXISTS fraud_signatures JSONB NOT NULL DEFAULT '[]'::jsonb"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_raw_ts_brin "
                "ON raw_events USING BRIN (ts_ms, seq_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_raw_acct_ts ON raw_events (account_id, ts_ms)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_raw_fraud_ts "
                "ON raw_events (ts_ms DESC, seq_id DESC) WHERE is_fraud_suspect"
            )

            for tbl in FIXED_ROLLUP_TABLES.values():
                tbl_id = sql.Identifier(tbl)
                conn.execute(
                    sql.SQL(
                        """
                            CREATE TABLE IF NOT EXISTS {tbl} (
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
                            )
                            """
                    ).format(tbl=tbl_id)
                )
                conn.execute(
                    sql.SQL(
                        "ALTER TABLE {tbl} "
                        "ADD COLUMN IF NOT EXISTS fraud_count BIGINT NOT NULL DEFAULT 0"
                    ).format(tbl=tbl_id)
                )
                conn.execute(
                    sql.SQL(
                        "ALTER TABLE {tbl} "
                        "ADD COLUMN IF NOT EXISTS fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0"
                    ).format(tbl=tbl_id)
                )
                conn.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS {idx} ON {tbl} (dim_key, bucket_ms)"
                    ).format(
                        idx=sql.Identifier(f"idx_{tbl}_dim"),
                        tbl=tbl_id,
                    )
                )

            conn.execute(
                """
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
                    )
                    """
            )
            conn.execute(
                "ALTER TABLE rollup_cycle "
                "ADD COLUMN IF NOT EXISTS fraud_count BIGINT NOT NULL DEFAULT 0"
            )
            conn.execute(
                "ALTER TABLE rollup_cycle "
                "ADD COLUMN IF NOT EXISTS fraud_chf DOUBLE PRECISION NOT NULL DEFAULT 0.0"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rollup_cycle_dim "
                "ON rollup_cycle (dim_key, cycle_ym)"
            )

            conn.execute(
                """
                    CREATE TABLE IF NOT EXISTS account_live_state (
                        account_id TEXT PRIMARY KEY,
                        updated_ts_ms BIGINT NOT NULL,
                        scenario TEXT NOT NULL,
                        customer_segment TEXT,
                        payment_class TEXT,
                        spend_persona TEXT,
                        trajectory_class TEXT,
                        state_json JSONB NOT NULL
                    )
                    """
            )
            conn.execute(
                "ALTER TABLE account_live_state ADD COLUMN IF NOT EXISTS customer_id TEXT"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_account_live_state_segment "
                "ON account_live_state (customer_segment, updated_ts_ms DESC, account_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_account_live_state_customer "
                "ON account_live_state (customer_id)"
            )

            conn.execute(
                """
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
                    )
                    """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_snapshots_ts "
                "ON portfolio_snapshots (ts_ms DESC, seq_id DESC)"
            )

            conn.execute(
                """
                    CREATE TABLE IF NOT EXISTS alert_cases (
                        case_id TEXT PRIMARY KEY,
                        ts_ms BIGINT NOT NULL,
                        account_id TEXT NOT NULL,
                        alert_type TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        recommended_action TEXT NOT NULL,
                        drivers JSONB NOT NULL
                    )
                    """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alert_cases (ts_ms DESC, case_id DESC)"
            )

            conn.execute(
                """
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
                    )
                    """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bpmn_ts ON bpmn_runs (ts_ms DESC, id DESC)"
            )

            conn.execute(
                """
                    CREATE TABLE IF NOT EXISTS fraud_surge_events (
                        surge_id TEXT PRIMARY KEY,
                        ts_ms BIGINT NOT NULL,
                        state TEXT NOT NULL,
                        payload JSONB NOT NULL
                    )
                    """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fraud_surge_ts "
                "ON fraud_surge_events (ts_ms DESC, surge_id DESC)"
            )
        self.backfill_wallet_ids()

    def _ingest_on_conn(
        self,
        conn: psycopg.Connection[Any],
        events: Sequence[TxnEvent],
        notify: bool = True,
    ) -> IngestResult:
        with conn.cursor() as cur:
            if not events:
                row = cur.execute("SELECT COALESCE(MAX(seq_id), 0) FROM raw_events").fetchone()
                return IngestResult(0, 0, int(row[0]) if row else 0, ())

            # Deduplicate intra-batch before hitting DB; DB ON CONFLICT handles cross-batch dupes.
            unique_events: list[TxnEvent] = []
            event_by_id: dict[str, TxnEvent] = {}
            for ev in events:
                if ev.event_id not in event_by_id:
                    event_by_id[ev.event_id] = ev
                    unique_events.append(ev)

            raw_params = [
                (
                    ev.event_id,
                    ev.ts_ms,
                    ev.event_type,
                    ev.scenario,
                    ev.account_id,
                    ev.txn_role,
                    ev.mcc_group,
                    ev.amount_chf,
                    ev.signed_chf,
                    ev.is_fx,
                    ev.is_stress,
                    Jsonb(ev.payload),
                    ev.is_fraud_suspect,
                    ev.fraud_score,
                    Jsonb(list(ev.fraud_signatures)),
                )
                for ev in unique_events
            ]

            inserted: list[tuple[int, TxnEvent]] = []
            cur.executemany(_INSERT_RAW_SQL, raw_params, returning=True)
            while True:
                row = cur.fetchone()
                if row is not None:
                    inserted.append((int(row[0]), event_by_id[str(row[1])]))
                if not cur.nextset():
                    break

            inserted.sort(key=lambda pair: pair[0])
            accepted = len(inserted)
            deduped = len(events) - accepted

            if inserted:
                fixed_deltas, cycle_deltas = preaggregate_rollups([ev for _, ev in inserted])
                for res, tbl in FIXED_ROLLUP_TABLES.items():
                    delta_map = fixed_deltas[res]
                    if not delta_map:
                        continue
                    upsert_rows = [
                        (
                            bucket_ms,
                            dim_key,
                            acc.n,
                            acc.spend,
                            acc.spend_sq,
                            acc.rev,
                            acc.fx,
                            acc.stress,
                            acc.min_amt,
                            acc.max_amt,
                            acc.fraud_count,
                            acc.fraud_chf,
                        )
                        for (bucket_ms, dim_key), acc in sorted(delta_map.items())
                    ]
                    cur.executemany(_fixed_upsert_sql(tbl), upsert_rows)

                if cycle_deltas:
                    cycle_rows = [
                        (
                            ym,
                            dim_key,
                            acc.n,
                            acc.spend,
                            acc.spend_sq,
                            acc.rev,
                            acc.fx,
                            acc.stress,
                            acc.min_amt,
                            acc.max_amt,
                            acc.fraud_count,
                            acc.fraud_chf,
                        )
                        for (ym, dim_key), acc in sorted(cycle_deltas.items())
                    ]
                    cur.executemany(_UPSERT_CYCLE_SQL, cycle_rows)

                if notify:
                    ch, payload_json = encode_notify_payload(
                        {
                            "min_seq": inserted[0][0],
                            "max_seq": inserted[-1][0],
                            "count": accepted,
                        },
                        "hackathon_events",
                    )
                    cur.execute("SELECT pg_notify(%s, %s)", (ch, payload_json))

            wm_row = cur.execute("SELECT COALESCE(MAX(seq_id), 0) FROM raw_events").fetchone()
            watermark = int(wm_row[0]) if wm_row else 0
            return IngestResult(
                accepted=accepted,
                deduped=deduped,
                watermark_seq_id=watermark,
                inserted=tuple(inserted),
            )

    def ingest_batch(self, events: Sequence[TxnEvent], notify: bool = True) -> IngestResult:
        with self._pool.connection() as conn, conn.transaction():
            res = self._ingest_on_conn(conn, events, notify=notify)
        if res.inserted:
            self.ensure_live_accounts_registered([ev.account_id for _, ev in res.inserted])
        return res

    def query_series(
        self,
        from_ms: int,
        to_ms: int,
        resolution: str,
        dim_key: str = "ALL",
        max_points: int = 500,
    ) -> SeriesResponse:
        limit = validate_query_args(from_ms, to_ms, resolution, max_points)
        fetch_limit = limit + 1

        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            with conn.cursor() as cur:
                wm_row = cur.execute("SELECT COALESCE(MAX(seq_id), 0) FROM raw_events").fetchone()
                watermark = int(wm_row[0]) if wm_row else 0

                rows: list[tuple[Any, ...]]
                if resolution == "1s":
                    rows = self._query_1s(cur, from_ms, to_ms, dim_key, fetch_limit)
                elif resolution == "5m":
                    bms = BUCKET_MS_MAP["5m"]
                    start_b = (from_ms // bms) * bms
                    end_b_excl = ((to_ms // bms) + 1) * bms
                    rows = cur.execute(
                        """
                            SELECT (bucket_ms / 300000) * 300000 AS bucket_t,
                                   SUM(txn_count)::BIGINT,
                                   SUM(spend_sum),
                                   SUM(spend_sq_sum),
                                   SUM(reversal_sum),
                                   SUM(fx_count)::BIGINT,
                                   SUM(stress_count)::BIGINT,
                                   MIN(min_amt),
                                   MAX(max_amt),
                                   SUM(fraud_count)::BIGINT,
                                   SUM(fraud_chf)
                            FROM rollup_1m
                            WHERE dim_key = %s AND bucket_ms >= %s AND bucket_ms < %s
                            GROUP BY bucket_t
                            ORDER BY bucket_t DESC
                            LIMIT %s
                            """,
                        (dim_key, start_b, end_b_excl, fetch_limit),
                    ).fetchall()
                elif resolution in FIXED_ROLLUP_TABLES:
                    tbl = sql.Identifier(FIXED_ROLLUP_TABLES[resolution])
                    bms = BUCKET_MS_MAP[resolution]
                    start_b = (from_ms // bms) * bms
                    end_b = (to_ms // bms) * bms
                    rows = cur.execute(
                        sql.SQL(
                            """
                                SELECT bucket_ms, txn_count, spend_sum, spend_sq_sum,
                                       reversal_sum, fx_count, stress_count, min_amt, max_amt,
                                       fraud_count, fraud_chf
                                FROM {tbl}
                                WHERE dim_key = %s AND bucket_ms >= %s AND bucket_ms <= %s
                                ORDER BY bucket_ms DESC
                                LIMIT %s
                                """
                        ).format(tbl=tbl),
                        (dim_key, start_b, end_b, fetch_limit),
                    ).fetchall()
                else:  # "cycle"
                    from_ym = ts_to_cycle_ym(from_ms)
                    to_ym = ts_to_cycle_ym(to_ms)
                    raw_rows = cur.execute(
                        """
                            SELECT cycle_ym, txn_count, spend_sum, spend_sq_sum,
                                   reversal_sum, fx_count, stress_count, min_amt, max_amt,
                                   fraud_count, fraud_chf
                            FROM rollup_cycle
                            WHERE dim_key = %s AND cycle_ym >= %s AND cycle_ym <= %s
                            ORDER BY cycle_ym DESC
                            LIMIT %s
                            """,
                        (dim_key, from_ym, to_ym, fetch_limit),
                    ).fetchall()
                    rows = [(cycle_ym_to_ts_ms(str(r[0])), *r[1:]) for r in raw_rows]

        truncated = len(rows) > limit
        if truncated:
            rows = rows[:limit]
        rows.reverse()

        points = [
            SeriesBucket(
                t=int(r[0]),
                n=int(r[1]),
                spend=float(r[2]),
                spend_sq=float(r[3]),
                rev=float(r[4]),
                fx=int(r[5]),
                stress=int(r[6]),
                min=float(r[7]),
                max=float(r[8]),
                fraud_count=int(r[9]),
                fraud_chf=float(r[10]),
            )
            for r in rows
        ]
        return SeriesResponse(
            resolution=resolution,
            bucket_ms=BUCKET_MS_MAP[resolution],
            watermark_seq_id=watermark,
            truncated=truncated,
            points=points,
            server_ts_ms=int(time.time() * 1000),
        )

    @staticmethod
    def _query_1s(
        cur: psycopg.Cursor[Any],
        from_ms: int,
        to_ms: int,
        dim_key: str,
        fetch_limit: int,
    ) -> list[tuple[Any, ...]]:
        select_prefix = """
            SELECT (ts_ms / 1000) * 1000 AS bucket_t,
                   COUNT(*)::BIGINT,
                   COALESCE(SUM(CASE WHEN txn_role IN ('organic_spend', 'spend')
                                     THEN amount_chf ELSE 0.0 END), 0.0),
                   COALESCE(SUM(CASE WHEN txn_role IN ('organic_spend', 'spend')
                                     THEN amount_chf * amount_chf ELSE 0.0 END), 0.0),
                   COALESCE(SUM(CASE WHEN txn_role IN ('spend_reversal', 'payment_reversal')
                                     THEN amount_chf ELSE 0.0 END), 0.0),
                   COALESCE(SUM(CASE WHEN is_fx THEN 1 ELSE 0 END), 0)::BIGINT,
                   COALESCE(SUM(CASE WHEN is_stress THEN 1 ELSE 0 END), 0)::BIGINT,
                   MIN(amount_chf),
                   MAX(amount_chf),
                   COALESCE(SUM(CASE WHEN is_fraud_suspect THEN 1 ELSE 0 END), 0)::BIGINT,
                   COALESCE(SUM(CASE WHEN is_fraud_suspect THEN amount_chf ELSE 0.0 END), 0.0)
            FROM raw_events
        """
        group_suffix = " GROUP BY bucket_t ORDER BY bucket_t DESC LIMIT %s"

        if dim_key == "ALL":
            return cur.execute(
                select_prefix + " WHERE ts_ms >= %s AND ts_ms <= %s" + group_suffix,
                (from_ms, to_ms, fetch_limit),
            ).fetchall()
        if dim_key.startswith("scenario:"):
            scen = dim_key[len("scenario:") :]
            return cur.execute(
                select_prefix
                + " WHERE ts_ms >= %s AND ts_ms <= %s AND scenario = %s"
                + group_suffix,
                (from_ms, to_ms, scen, fetch_limit),
            ).fetchall()
        if dim_key.startswith("mcc:"):
            mcc = dim_key[len("mcc:") :]
            return cur.execute(
                select_prefix
                + " WHERE ts_ms >= %s AND ts_ms <= %s AND mcc_group = %s"
                + group_suffix,
                (from_ms, to_ms, mcc, fetch_limit),
            ).fetchall()
        return []

    def fetch_events_after(self, seq_id: int, limit: int = 2000) -> list[tuple[int, TxnEvent]]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, event_id, ts_ms, event_type, scenario, account_id,
                       txn_role, mcc_group, amount_chf, signed_chf, is_fx, is_stress, payload,
                       is_fraud_suspect, fraud_score, fraud_signatures
                FROM raw_events
                WHERE seq_id > %s
                ORDER BY seq_id ASC
                LIMIT %s
                """,
                (seq_id, limit),
            ).fetchall()
        return [(int(r[0]), _row_to_txn_event(r[1:])) for r in rows]

    def fetch_events_window(self, from_ms: int, to_ms: int, limit: int = 50000) -> list[TxnEvent]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT event_id, ts_ms, event_type, scenario, account_id,
                       txn_role, mcc_group, amount_chf, signed_chf, is_fx, is_stress, payload,
                       is_fraud_suspect, fraud_score, fraud_signatures
                FROM raw_events
                WHERE ts_ms >= %s AND ts_ms <= %s
                ORDER BY ts_ms ASC, seq_id ASC
                LIMIT %s
                """,
                (from_ms, to_ms, limit),
            ).fetchall()
        return [_row_to_txn_event(r) for r in rows]

    def current_watermark(self) -> int:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT COALESCE(MAX(seq_id), 0) FROM raw_events").fetchone()
            return int(row[0]) if row else 0

    def save_snapshot(self, snapshot: PortfolioSnapshotEvent) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """
                    INSERT INTO portfolio_snapshots (
                        snapshot_id, seq_id, ts_ms, scenario, window_txns,
                        segment_counts, axis_counts, jsd_vs_baseline,
                        statement_math_ok_rate, hidden_risk_count, emerging_stress_count
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (snapshot_id) DO UPDATE SET
                        seq_id = EXCLUDED.seq_id,
                        ts_ms = EXCLUDED.ts_ms,
                        scenario = EXCLUDED.scenario,
                        window_txns = EXCLUDED.window_txns,
                        segment_counts = EXCLUDED.segment_counts,
                        axis_counts = EXCLUDED.axis_counts,
                        jsd_vs_baseline = EXCLUDED.jsd_vs_baseline,
                        statement_math_ok_rate = EXCLUDED.statement_math_ok_rate,
                        hidden_risk_count = EXCLUDED.hidden_risk_count,
                        emerging_stress_count = EXCLUDED.emerging_stress_count
                    """,
                (
                    snapshot.snapshot_id,
                    snapshot.seq_id,
                    snapshot.ts_ms,
                    snapshot.scenario,
                    snapshot.window_txns,
                    Jsonb(snapshot.segment_counts),
                    Jsonb(snapshot.axis_counts),
                    snapshot.jsd_vs_baseline,
                    snapshot.statement_math_ok_rate,
                    snapshot.hidden_risk_count,
                    snapshot.emerging_stress_count,
                ),
            )

    def latest_snapshot(self) -> PortfolioSnapshotEvent | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT snapshot_id, seq_id, ts_ms, scenario, window_txns,
                       segment_counts, axis_counts, jsd_vs_baseline,
                       statement_math_ok_rate, hidden_risk_count, emerging_stress_count
                FROM portfolio_snapshots
                ORDER BY ts_ms DESC, seq_id DESC
                LIMIT 1
                """
            ).fetchone()
        if row is None:
            return None
        return PortfolioSnapshotEvent(
            snapshot_id=str(row[0]),
            seq_id=int(row[1]),
            ts_ms=int(row[2]),
            scenario=str(row[3]),
            window_txns=int(row[4]),
            segment_counts=dict(row[5]),
            axis_counts={k: dict(v) for k, v in dict(row[6]).items()},
            jsd_vs_baseline=float(row[7]),
            statement_math_ok_rate=float(row[8]),
            hidden_risk_count=int(row[9]),
            emerging_stress_count=int(row[10]),
        )

    def save_alerts(self, alerts: Sequence[AlertCaseEvent]) -> int:
        if not alerts:
            return 0
        params = [
            (
                a.case_id,
                a.ts_ms,
                a.account_id,
                a.alert_type,
                a.severity,
                a.recommended_action,
                Jsonb(a.drivers),
            )
            for a in alerts
        ]
        inserted = 0
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO alert_cases (
                    case_id, ts_ms, account_id, alert_type,
                    severity, recommended_action, drivers
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (case_id) DO NOTHING
                RETURNING case_id
                """,
                params,
                returning=True,
            )
            while True:
                if cur.fetchone() is not None:
                    inserted += 1
                if not cur.nextset():
                    break
        return inserted

    def recent_alerts(self, limit: int = 50) -> list[AlertCaseEvent]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT case_id, ts_ms, account_id, alert_type,
                       severity, recommended_action, drivers
                FROM alert_cases
                ORDER BY ts_ms DESC, case_id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [
            AlertCaseEvent(
                case_id=str(r[0]),
                ts_ms=int(r[1]),
                account_id=str(r[2]),
                alert_type=str(r[3]),
                severity=str(r[4]),
                recommended_action=str(r[5]),
                drivers=list(r[6]),
            )
            for r in rows
        ]

    def save_bpmn_event(self, event: BpmnStateEvent) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """
                    INSERT INTO bpmn_runs (
                        run_id, process_id, task_id, task_name,
                        status, branch, ts_ms, payload_summary
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                (
                    event.run_id,
                    event.process_id,
                    event.task_id,
                    event.task_name,
                    event.status,
                    event.branch,
                    event.ts_ms,
                    Jsonb(event.payload_summary),
                ),
            )

    def recent_bpmn_events(self, limit: int = 50) -> list[BpmnStateEvent]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT run_id, process_id, task_id, task_name,
                       status, branch, ts_ms, payload_summary
                FROM bpmn_runs
                ORDER BY ts_ms DESC, id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [
            BpmnStateEvent(
                run_id=str(r[0]),
                process_id=str(r[1]),
                task_id=str(r[2]),
                task_name=str(r[3]),
                status=str(r[4]),
                branch=str(r[5]),
                ts_ms=int(r[6]),
                payload_summary=dict(r[7]),
            )
            for r in rows
        ]

    def save_fraud_surge(self, event: FraudSurgeEvent) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """
                INSERT INTO fraud_surge_events (surge_id, ts_ms, state, payload)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (surge_id) DO UPDATE SET
                    ts_ms = EXCLUDED.ts_ms,
                    state = EXCLUDED.state,
                    payload = EXCLUDED.payload
                """,
                (event.surge_id, event.ts_ms, event.state, Jsonb(event.to_dict())),
            )

    def latest_fraud_surge(self) -> FraudSurgeEvent | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT payload
                FROM fraud_surge_events
                ORDER BY ts_ms DESC, surge_id DESC
                LIMIT 1
                """
            ).fetchone()
        if row is None:
            return None
        return FraudSurgeEvent.from_dict(dict(row[0]))

    def recent_events(self, limit: int) -> list[tuple[int, TxnEvent]]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, event_id, ts_ms, event_type, scenario, account_id,
                       txn_role, mcc_group, amount_chf, signed_chf, is_fx, is_stress, payload,
                       is_fraud_suspect, fraud_score, fraud_signatures
                FROM raw_events
                ORDER BY ts_ms DESC, seq_id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [(int(r[0]), _row_to_txn_event(r[1:])) for r in rows]

    def recent_fraud_events(self, limit: int = 50) -> list[tuple[int, TxnEvent]]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, event_id, ts_ms, event_type, scenario, account_id,
                       txn_role, mcc_group, amount_chf, signed_chf, is_fx, is_stress, payload,
                       is_fraud_suspect, fraud_score, fraud_signatures
                FROM raw_events
                WHERE is_fraud_suspect = TRUE
                ORDER BY ts_ms DESC, seq_id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [(int(r[0]), _row_to_txn_event(r[1:])) for r in rows]

    def upsert_account_states(self, states: Sequence[dict[str, Any]]) -> None:
        if not states:
            return
        acct_ids: list[str] = []
        for st in states:
            acct_id = st.get("account_id")
            if not isinstance(acct_id, str) or not acct_id.strip():
                raise ValueError("account state must contain non-empty 'account_id'")
            acct_ids.append(acct_id)
        self.ensure_live_accounts_registered(acct_ids)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cid_map = {
                str(r[0]): str(r[1])
                for r in cur.execute(
                    "SELECT account_id, customer_id FROM accounts WHERE account_id = ANY(%s)",
                    (acct_ids,),
                ).fetchall()
            }
            rows = [
                (
                    str(st["account_id"]),
                    cid_map.get(str(st["account_id"])),
                    int(st.get("updated_ts_ms", 0)),
                    str(st.get("scenario", "baseline")),
                    st.get("customer_segment"),
                    st.get("payment_class"),
                    st.get("spend_persona"),
                    st.get("trajectory_class"),
                    Jsonb(dict(st)),
                )
                for st in states
            ]
            rows.sort(key=lambda r: r[0])
            cur.executemany(
                """
                        INSERT INTO account_live_state (
                            account_id, customer_id, updated_ts_ms, scenario, customer_segment,
                            payment_class, spend_persona, trajectory_class, state_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (account_id) DO UPDATE SET
                            customer_id = COALESCE(EXCLUDED.customer_id, account_live_state.customer_id),
                            updated_ts_ms = EXCLUDED.updated_ts_ms,
                            scenario = EXCLUDED.scenario,
                            customer_segment = EXCLUDED.customer_segment,
                            payment_class = EXCLUDED.payment_class,
                            spend_persona = EXCLUDED.spend_persona,
                            trajectory_class = EXCLUDED.trajectory_class,
                            state_json = EXCLUDED.state_json
                        """,
                rows,
            )

    def ensure_live_accounts_registered(self, account_ids: Sequence[str]) -> int:
        clean_ids = sorted({str(a or "").strip() for a in account_ids if str(a or "").strip()})
        if not clean_ids:
            return 0
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            existing = {
                str(r[0])
                for r in cur.execute(
                    "SELECT account_id FROM accounts WHERE account_id = ANY(%s)",
                    (clean_ids,),
                ).fetchall()
            }
            missing = [aid for aid in clean_ids if aid not in existing]
            if not missing:
                return 0
            cust_params = []
            acct_params = []
            for aid in missing:
                cid = f"CUST-{aid}"
                synth = synthesize_customer_contact(customer_id=cid)
                cust_params.append(
                    (
                        cid,
                        synth["first_name"],
                        synth["family_name"],
                        "1985-06-15",
                        synth["language_code"],
                        None,
                        synth["branch_code"],
                        f"CNT-{aid}",
                        synth["email"],
                        synth["phone"],
                        synth["city"],
                        synth["country_code"],
                        True,
                    )
                )
                acct_params.append(
                    (
                        "ABC1",
                        "0001",
                        aid,
                        cid,
                        10_000.0,
                        2_000.0,
                        1,
                        15,
                        1,
                        0,
                        True,
                        "2024-01-15",
                        "BBBBBBBBBBBBZZZZZZZZZZZZ",
                        "FULL",
                        False,
                        "PRIVATE",
                    )
                )
            cur.executemany(
                """
                INSERT INTO customers (
                    customer_id, first_name, family_name, birth_date, language_code,
                    gender_code, branch_code, main_contact_id, email, phone, city,
                    country_code, is_synthetic
                )
                VALUES (%s, %s, %s, %s::date, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (customer_id) DO NOTHING
                """,
                cust_params,
            )
            cur.executemany(
                """
                INSERT INTO accounts (
                    institution_code, account_type_code, account_id, customer_id,
                    credit_limit_amt, cash_limit_amt, current_cycle_nbr, preferred_cycle_day,
                    number_active_cards, current_balance_amt, direct_debit_flag, open_date,
                    payment_history, fixed_payment_code, travel_insurance_flag, segment_code
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::date, %s, %s, %s, %s)
                ON CONFLICT (account_id) DO NOTHING
                """,
                acct_params,
            )
            return len(missing)

    def upsert_customers(
        self,
        customers: Sequence[dict[str, Any]],
        accounts: Sequence[dict[str, Any]] = (),
    ) -> dict[str, int]:
        cust_params = []
        for c in customers:
            cid = str(c.get("customer_id") or "").strip()
            if not cid:
                raise ValueError("customer record must contain non-empty 'customer_id'")
            synth = synthesize_customer_contact(
                customer_id=cid,
                first_name=str(c.get("first_name") or ""),
                family_name=str(c.get("family_name") or ""),
                branch_code=str(c.get("branch_code") or ""),
                language_code=str(c.get("language_code") or ""),
                email=str(c.get("email") or ""),
                phone=str(c.get("phone") or ""),
                city=str(c.get("city") or ""),
                country_code=str(c.get("country_code") or ""),
                is_synthetic=bool(c.get("is_synthetic", True)),
            )
            bdate = convert_canonical_cell("birth_date", str(c.get("birth_date") or "").strip())
            cust_params.append(
                (
                    cid,
                    synth["first_name"],
                    synth["family_name"],
                    bdate,
                    synth["language_code"],
                    str(c.get("gender_code") or "") or None,
                    synth["branch_code"],
                    str(c.get("main_contact_id") or "") or None,
                    synth["email"],
                    synth["phone"],
                    synth["city"],
                    synth["country_code"],
                    synth["is_synthetic"],
                )
            )
        acct_params = []
        implicit_cids: list[str] = []
        explicit_cids = {p[0] for p in cust_params}
        for a in accounts:
            aid = str(a.get("account_id") or "").strip()
            cid = str(a.get("customer_id") or "").strip()
            if not aid or not cid:
                raise ValueError("account record requires non-empty 'account_id' and 'customer_id'")
            if cid not in explicit_cids:
                implicit_cids.append(cid)
            lim = float(a.get("credit_limit_chf", a.get("credit_limit_amt", 10_000.0)) or 0.0)
            if "current_balance_chf" in a:
                bal_rappen = round(float(a.get("current_balance_chf") or 0.0) * 100)
            else:
                bal_rappen = int(float(a.get("current_balance_amt") or 0))
            odate = convert_canonical_cell("open_date", str(a.get("open_date") or "2024-01-15").strip())
            acct_params.append(
                (
                    str(a.get("institution_code") or "ABC1"),
                    str(a.get("account_type_code") or "0001"),
                    aid,
                    cid,
                    lim,
                    float(a.get("cash_limit_chf", round(lim * 0.2, 2))),
                    int(a.get("current_cycle_nbr") or 1),
                    int(a.get("preferred_cycle_day") or 15),
                    int(a.get("number_active_cards") or 1),
                    bal_rappen,
                    str(a.get("auto_status_code") or "") or None,
                    str(a.get("manual_status_code") or "") or None,
                    bool(a.get("direct_debit_flag", True)),
                    odate,
                    str(a.get("payment_history") or "BBBBBBBBBBBBZZZZZZZZZZZZ"),
                    str(a.get("fixed_payment_code") or "FULL"),
                    bool(a.get("travel_insurance_flag", False)),
                    str(a.get("segment_code") or "PRIVATE"),
                )
            )
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if cust_params:
                cur.executemany(
                    """
                    INSERT INTO customers (
                        customer_id, first_name, family_name, birth_date, language_code,
                        gender_code, branch_code, main_contact_id, email, phone, city,
                        country_code, is_synthetic
                    )
                    VALUES (%s, %s, %s, %s::date, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (customer_id) DO UPDATE SET
                        first_name = EXCLUDED.first_name,
                        family_name = EXCLUDED.family_name,
                        birth_date = COALESCE(EXCLUDED.birth_date, customers.birth_date),
                        language_code = EXCLUDED.language_code,
                        gender_code = COALESCE(EXCLUDED.gender_code, customers.gender_code),
                        branch_code = EXCLUDED.branch_code,
                        main_contact_id = COALESCE(EXCLUDED.main_contact_id, customers.main_contact_id),
                        email = EXCLUDED.email,
                        phone = EXCLUDED.phone,
                        city = EXCLUDED.city,
                        country_code = EXCLUDED.country_code,
                        is_synthetic = EXCLUDED.is_synthetic
                    """,
                    cust_params,
                )
            if implicit_cids:
                imp_rows = []
                for icid in sorted(set(implicit_cids)):
                    sy = synthesize_customer_contact(customer_id=icid)
                    imp_rows.append(
                        (
                            icid,
                            sy["first_name"],
                            sy["family_name"],
                            sy["language_code"],
                            sy["branch_code"],
                            sy["email"],
                            sy["phone"],
                            sy["city"],
                            sy["country_code"],
                            True,
                        )
                    )
                cur.executemany(
                    """
                    INSERT INTO customers (
                        customer_id, first_name, family_name, language_code,
                        branch_code, email, phone, city, country_code, is_synthetic
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (customer_id) DO NOTHING
                    """,
                    imp_rows,
                )
            if acct_params:
                cur.executemany(
                    """
                    INSERT INTO accounts (
                        institution_code, account_type_code, account_id, customer_id,
                        credit_limit_amt, cash_limit_amt, current_cycle_nbr, preferred_cycle_day,
                        number_active_cards, current_balance_amt, auto_status_code, manual_status_code,
                        direct_debit_flag, open_date, payment_history, fixed_payment_code,
                        travel_insurance_flag, segment_code
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::date, %s, %s, %s, %s)
                    ON CONFLICT (account_id) DO UPDATE SET
                        customer_id = EXCLUDED.customer_id,
                        credit_limit_amt = EXCLUDED.credit_limit_amt,
                        cash_limit_amt = EXCLUDED.cash_limit_amt,
                        current_balance_amt = EXCLUDED.current_balance_amt,
                        fixed_payment_code = EXCLUDED.fixed_payment_code,
                        segment_code = EXCLUDED.segment_code
                    """,
                    acct_params,
                )
        return {"customers_upserted": len(cust_params), "accounts_upserted": len(acct_params)}

    def _load_pg_customer_maps(
        self, conn: psycopg.Connection[Any], *, customer_id: str | None = None
    ) -> tuple[dict[str, Any], dict[str, list[Any]], dict[str, list[dict[str, Any]]]]:
        if customer_id is not None:
            cust_rows = conn.execute(
                """
                SELECT customer_id, first_name, family_name, COALESCE(birth_date::text, ''),
                       COALESCE(language_code, ''), COALESCE(gender_code, ''),
                       COALESCE(branch_code, ''), COALESCE(main_contact_id, ''),
                       COALESCE(email, ''), COALESCE(phone, ''), COALESCE(city, ''),
                       COALESCE(country_code, 'CHE'), COALESCE(is_synthetic, TRUE)
                FROM customers
                WHERE customer_id = %s
                """,
                (customer_id,),
            ).fetchall()
            acct_rows = conn.execute(
                """
                SELECT a.account_id, a.customer_id, a.account_type_code,
                       a.credit_limit_amt::float8, a.current_balance_chf::float8,
                       COALESCE(a.fixed_payment_code, 'FULL'), COALESCE(a.segment_code, 'PRIVATE'),
                       COALESCE(a.open_date::text, ''), COALESCE(a.auto_status_code, ''),
                       a.number_active_cards, ls.state_json,
                       COALESCE(a.manual_status_code, ''), COALESCE(a.payment_history, ''),
                       COALESCE(a.travel_insurance_flag::text, '')
                FROM accounts_chf AS a
                LEFT JOIN account_live_state AS ls ON ls.account_id = a.account_id
                WHERE a.customer_id = %s
                ORDER BY a.account_id ASC
                """,
                (customer_id,),
            ).fetchall()
            card_rows = conn.execute(
                """
                SELECT c.card_id, c.account_id, c.product, c.card_status, c.plastic_id, c.is_virtual
                FROM cards AS c
                JOIN accounts AS a ON a.account_id = c.account_id
                WHERE a.customer_id = %s
                ORDER BY c.card_id ASC
                """,
                (customer_id,),
            ).fetchall()
            spend_rows = conn.execute(
                """
                SELECT ct.account_id, ct.txn_type_code, COALESCE(ct.mcc, ''), SUM(ct.posting_amount)::float8
                FROM cleared_transactions AS ct
                JOIN accounts AS a ON a.account_id = ct.account_id
                WHERE a.customer_id = %s AND ct.posting_amount > 0
                GROUP BY ct.account_id, ct.txn_type_code, ct.mcc
                """,
                (customer_id,),
            ).fetchall()
        else:
            cust_rows = conn.execute(
                """
                SELECT customer_id, first_name, family_name, COALESCE(birth_date::text, ''),
                       COALESCE(language_code, ''), COALESCE(gender_code, ''),
                       COALESCE(branch_code, ''), COALESCE(main_contact_id, ''),
                       COALESCE(email, ''), COALESCE(phone, ''), COALESCE(city, ''),
                       COALESCE(country_code, 'CHE'), COALESCE(is_synthetic, TRUE)
                FROM customers
                """
            ).fetchall()
            acct_rows = conn.execute(
                """
                SELECT a.account_id, a.customer_id, a.account_type_code,
                       a.credit_limit_amt::float8, a.current_balance_chf::float8,
                       COALESCE(a.fixed_payment_code, 'FULL'), COALESCE(a.segment_code, 'PRIVATE'),
                       COALESCE(a.open_date::text, ''), COALESCE(a.auto_status_code, ''),
                       a.number_active_cards, ls.state_json,
                       COALESCE(a.manual_status_code, ''), COALESCE(a.payment_history, ''),
                       COALESCE(a.travel_insurance_flag::text, '')
                FROM accounts_chf AS a
                LEFT JOIN account_live_state AS ls ON ls.account_id = a.account_id
                ORDER BY a.account_id ASC
                """
            ).fetchall()
            card_rows = conn.execute(
                """
                SELECT card_id, account_id, product, card_status, plastic_id, is_virtual
                FROM cards
                ORDER BY card_id ASC
                """
            ).fetchall()
            spend_rows = conn.execute(
                """
                SELECT account_id, txn_type_code, COALESCE(mcc, ''), SUM(posting_amount)::float8
                FROM cleared_transactions
                WHERE posting_amount > 0
                GROUP BY account_id, txn_type_code, mcc
                """
            ).fetchall()

        mcc_rows = conn.execute(
            "SELECT mcc, COALESCE(NULLIF(group_name, ''), category_name, '') FROM merchant_categories"
        ).fetchall()
        mcc_map = {str(mr[0]).strip(): str(mr[1]).strip() for mr in mcc_rows if str(mr[0]).strip()}
        prefs_by_aid = summarize_organic_spend_preferences(
            [
                {
                    "account_id": str(sr[0]),
                    "txn_type_code": str(sr[1]),
                    "mcc": str(sr[2]),
                    "posting_amount": float(sr[3]),
                }
                for sr in spend_rows
            ],
            mcc_map,
        )

        cards_by_acct: dict[str, list[dict[str, Any]]] = {}
        for cr in card_rows:
            cards_by_acct.setdefault(str(cr[1]), []).append(
                {
                    "card_id": str(cr[0]),
                    "account_id": str(cr[1]),
                    "product": str(cr[2]),
                    "card_status": str(cr[3]),
                    "plastic_id": str(cr[4]),
                    "is_virtual": bool(cr[5]),
                }
            )
        customers_by_id = {}
        for r in cust_rows:
            cid = str(r[0])
            customers_by_id[cid] = build_customer_record_from_row(
                {
                    "customer_id": cid,
                    "first_name": r[1],
                    "family_name": r[2],
                    "birth_date": r[3],
                    "language_code": r[4],
                    "gender_code": r[5],
                    "branch_code": r[6],
                    "main_contact_id": r[7],
                    "email": r[8],
                    "phone": r[9],
                    "city": r[10],
                    "country_code": r[11],
                    "is_synthetic": bool(r[12]),
                }
            )
        accounts_by_cid: dict[str, list[Any]] = {}
        for ar in acct_rows:
            aid, cid = str(ar[0]), str(ar[1])
            if cid not in customers_by_id:
                customers_by_id[cid] = build_customer_record_from_row({"customer_id": cid})
            arec = build_customer_account_record(
                {
                    "account_id": aid,
                    "customer_id": cid,
                    "account_type_code": ar[2],
                    "credit_limit_chf": float(ar[3]),
                    "current_balance_chf": float(ar[4]),
                    "fixed_payment_code": ar[5],
                    "segment_code": ar[6],
                    "open_date": ar[7],
                    "auto_status_code": ar[8],
                    "number_active_cards": int(ar[9]),
                    "manual_status_code": ar[11],
                    "payment_history": ar[12],
                    "travel_insurance_flag": ar[13],
                },
                dict(ar[10]) if isinstance(ar[10], dict) else None,
                cards_by_acct.get(aid, []),
                spend_pref=prefs_by_aid.get(aid),
            )
            accounts_by_cid.setdefault(cid, []).append(arec)
        return customers_by_id, accounts_by_cid, cards_by_acct

    def list_customers(
        self,
        *,
        segment: str | None = None,
        payment_class: str | None = None,
        spend_persona: str | None = None,
        trajectory_class: str | None = None,
        branch_code: str | None = None,
        query: str | None = None,
        sort_by: str = "spend",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        seg, pay, sp, tr, br, q, sb, sd, lim, off = validate_customer_list_args(
            segment=segment,
            payment_class=payment_class,
            spend_persona=spend_persona,
            trajectory_class=trajectory_class,
            branch_code=branch_code,
            query=query,
            sort_by=sort_by,
            sort_dir=sd_in if (sd_in := sort_dir) else "desc",
            limit=limit,
            offset=offset,
        )
        with self._pool.connection() as conn:
            customers_by_id, accounts_by_cid, _ = self._load_pg_customer_maps(conn)
        return assemble_customer_list_and_counts(
            customers_by_id=customers_by_id,
            accounts_by_cid=accounts_by_cid,
            segment=seg,
            payment_class=pay,
            spend_persona=sp,
            trajectory_class=tr,
            branch_code=br,
            query=q,
            sort_by=sb,
            sort_dir=sd,
            limit=lim,
            offset=off,
        )

    def get_customer(
        self,
        customer_id: str,
        *,
        txn_limit: int = 25,
        alert_limit: int = 20,
    ) -> dict[str, Any] | None:
        cid = str(customer_id or "").strip()
        if not cid:
            return None
        t_lim = max(1, min(int(txn_limit), 100))
        a_lim = max(1, min(int(alert_limit), 100))
        with self._pool.connection() as conn:
            customers_by_id, accounts_by_cid, cards_by_acct = self._load_pg_customer_maps(
                conn, customer_id=cid
            )
            crec = customers_by_id.get(cid)
            if crec is None:
                return None
            accts = accounts_by_cid.get(cid, [])
            aid_list = [a.account_id for a in accts]
            cards_out = [c for aid in aid_list for c in cards_by_acct.get(aid, [])]
            txns_out: list[dict[str, Any]] = []
            alerts_out: list[dict[str, Any]] = []
            if aid_list:
                ev_rows = conn.execute(
                    """
                    SELECT event_id, ts_ms, account_id, amount_chf, txn_role, mcc_group,
                           payload, is_fx, is_stress, is_fraud_suspect
                    FROM raw_events
                    WHERE account_id = ANY(%s)
                    ORDER BY ts_ms DESC, seq_id DESC
                    LIMIT %s
                    """,
                    (aid_list, t_lim),
                ).fetchall()
                for er in ev_rows:
                    pl = er[6] if isinstance(er[6], dict) else {}
                    txns_out.append(
                        {
                            "event_id": str(er[0]),
                            "ts_ms": int(er[1]),
                            "account_id": str(er[2]),
                            "amount_chf": float(er[3]),
                            "txn_role": str(er[4]),
                            "mcc_group": str(er[5]),
                            "merchant_name": str(pl.get("merchant_name") or ""),
                            "merchant_city": str(pl.get("merchant_city") or ""),
                            "is_fx": bool(er[7]),
                            "is_stress": bool(er[8]),
                            "is_fraud_suspect": bool(er[9]),
                            "wallet_id": None,
                        }
                    )
                if not txns_out:
                    clr_rows = conn.execute(
                        """
                        SELECT transaction_id, txn_date::text, account_id, posting_amount::float8,
                               txn_type_code, COALESCE(mcc, ''), COALESCE(merchant_name, ''),
                               COALESCE(merchant_city, ''), txn_currency <> posting_currency,
                               wallet_id
                        FROM cleared_transactions
                        WHERE account_id = ANY(%s)
                        ORDER BY txn_date DESC, transaction_id DESC
                        LIMIT %s
                        """,
                        (aid_list, t_lim),
                    ).fetchall()
                    for cr in clr_rows:
                        txns_out.append(
                            {
                                "event_id": str(cr[0]),
                                "ts_ms": 0,
                                "txn_date": str(cr[1]),
                                "account_id": str(cr[2]),
                                "amount_chf": float(cr[3]),
                                "txn_role": str(cr[4]),
                                "mcc_group": str(cr[5]),
                                "merchant_name": str(cr[6]),
                                "merchant_city": str(cr[7]),
                                "is_fx": bool(cr[8]),
                                "is_stress": False,
                                "is_fraud_suspect": False,
                                "wallet_id": str(cr[9]) if cr[9] else None,
                            }
                        )
                al_rows = conn.execute(
                    """
                    SELECT case_id, ts_ms, account_id, alert_type, severity, recommended_action, drivers
                    FROM alert_cases
                    WHERE account_id = ANY(%s)
                    ORDER BY ts_ms DESC, case_id DESC
                    LIMIT %s
                    """,
                    (aid_list, a_lim),
                ).fetchall()
                for ar in al_rows:
                    alerts_out.append(
                        AlertCaseEvent(
                            case_id=str(ar[0]),
                            ts_ms=int(ar[1]),
                            account_id=str(ar[2]),
                            alert_type=str(ar[3]),
                            severity=str(ar[4]),
                            recommended_action=str(ar[5]),
                            drivers=[str(d) for d in ar[6] if str(d).strip()]
                            if isinstance(ar[6], list)
                            else ["risk_state_transition"],
                        ).to_dict()
                    )
        return assemble_customer_detail_dict(
            customer=crec,
            accounts=accts,
            cards=cards_out,
            recent_transactions=txns_out,
            recent_alerts=alerts_out,
            server_ts_ms=int(time.time() * 1000),
        )

    def get_customer_by_account(
        self,
        account_id: str,
        *,
        txn_limit: int = 25,
        alert_limit: int = 20,
    ) -> dict[str, Any] | None:
        aid = str(account_id or "").strip()
        if not aid:
            return None
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT customer_id FROM accounts WHERE account_id = %s",
                (aid,),
            ).fetchone()
        if row is None or not row[0]:
            return None
        detail = self.get_customer(str(row[0]), txn_limit=txn_limit, alert_limit=alert_limit)
        if detail is not None:
            detail["focus_account_id"] = aid
        return detail

    def list_account_states(self, limit: int = 500) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT state_json
                FROM account_live_state
                ORDER BY updated_ts_ms DESC, account_id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [dict(r[0]) for r in rows]

    def prune_retention(self, now_ms: int) -> dict[str, int]:
        deleted: dict[str, int] = {}
        with self._pool.connection() as conn:
            for tbl, col in _PRUNE_TARGETS:
                cutoff = now_ms - RETENTION_MS[tbl]
                total_removed = 0
                del_sql = sql.SQL(
                    """
                    DELETE FROM {tbl}
                    WHERE ctid IN (
                        SELECT ctid FROM {tbl} WHERE {col} < %s LIMIT %s
                    )
                    """
                ).format(tbl=sql.Identifier(tbl), col=sql.Identifier(col))
                while True:
                    with conn.transaction():
                        cur = conn.execute(del_sql, (cutoff, _PRUNE_BATCH_SIZE))
                        batch_removed = cur.rowcount or 0
                    total_removed += batch_removed
                    if batch_removed < _PRUNE_BATCH_SIZE:
                        break
                deleted[tbl] = total_removed
        return deleted

    def health_check(self) -> bool:
        try:
            with self._pool.connection(timeout=2.0) as conn:
                row = conn.execute("SELECT 1").fetchone()
                return bool(row and row[0] == 1)
        except (psycopg.Error, PoolTimeout, OSError, TimeoutError):
            return False

    def import_dataset_zip(self, source: str | Path) -> dict[str, int]:
        """Idempotently bulk-load all 7 canonical CSV tables into PostgreSQL via COPY staging."""
        tables = list(iter_canonical_csv_tables(source))
        counts: dict[str, int] = {}
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            for tbl, cols, rows in tables:
                tbl_id = sql.Identifier(tbl)
                stage_id = sql.Identifier(f"_stage_{tbl}")
                col_ids = sql.SQL(", ").join(sql.Identifier(c) for c in cols)
                cur.execute(
                    sql.SQL(
                        "CREATE TEMP TABLE {stage} (LIKE {tbl} INCLUDING DEFAULTS) ON COMMIT DROP"
                    ).format(stage=stage_id, tbl=tbl_id)
                )
                if rows:
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    for row in rows:
                        writer.writerow(
                            [
                                "\\N"
                                if (val := convert_canonical_cell(c, row[c])) is None
                                else val
                                for c in cols
                            ]
                        )
                    copy_sql = sql.SQL(
                        "COPY {stage} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')"
                    ).format(stage=stage_id, cols=col_ids)
                    with cur.copy(copy_sql) as copy:
                        copy.write(buf.getvalue())
                    cur.execute(
                        sql.SQL(
                            "INSERT INTO {tbl} ({cols}) SELECT {cols} FROM {stage} "
                            "ON CONFLICT DO NOTHING"
                        ).format(tbl=tbl_id, cols=col_ids, stage=stage_id)
                    )
                cnt_row = cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {tbl}").format(tbl=tbl_id)
                ).fetchone()
                counts[tbl] = int(cnt_row[0]) if cnt_row else 0
        self.backfill_wallet_ids()
        return counts

    def backfill_wallet_ids(
        self, *, token_rate: float = DEFAULT_WALLET_TOKEN_RATE, seed: int = 2026
    ) -> int:
        """Idempotently populate wallet_id on ~token_rate of eligible 1030/1040 rows while preserving existing data."""
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            existing_pairs = [
                (r[0], r[1])
                for r in cur.execute(
                    """
                    SELECT DISTINCT card_number_hash, wallet_id
                    FROM cleared_transactions
                    WHERE wallet_id IS NOT NULL
                    ORDER BY card_number_hash NULLS LAST, wallet_id ASC
                    """
                ).fetchall()
            ]
            assigner = WalletIdAssigner(
                existing_pairs=existing_pairs, token_rate=token_rate, seed=seed
            )
            candidates = cur.execute(
                """
                SELECT transaction_id, txn_type_code, card_number_hash
                FROM cleared_transactions
                WHERE wallet_id IS NULL
                  AND txn_type_code IN ('1030', '1040')
                  AND card_number_hash IS NOT NULL
                  AND card_number_hash <> ''
                ORDER BY transaction_id ASC
                """
            ).fetchall()
            updates: list[tuple[str, str]] = []
            for txn_id, txn_type, card_hash in candidates:
                wid = assigner.assign_transaction(
                    transaction_id=str(txn_id),
                    txn_type_code=str(txn_type),
                    card_number_hash=str(card_hash),
                )
                if wid is not None:
                    updates.append((wid, str(txn_id)))
            if updates:
                cur.executemany(
                    """
                    UPDATE cleared_transactions
                    SET wallet_id = %s
                    WHERE transaction_id = %s AND wallet_id IS NULL
                    """,
                    updates,
                )
            return len(updates)

    def list_cleared_transactions(
        self,
        *,
        account_id: str | None = None,
        txn_type_code: str | None = None,
        wallet_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        eff_limit = min(limit, 50_000)
        clauses: list[str] = []
        params: list[Any] = []
        if account_id is not None:
            clauses.append("account_id = %s")
            params.append(str(account_id))
        if txn_type_code is not None:
            clauses.append("txn_type_code = %s")
            params.append(str(txn_type_code))
        if wallet_only:
            clauses.append("wallet_id IS NOT NULL")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit)
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT transaction_id, account_id, txn_type_code, txn_date::text,
                       txn_currency, txn_amount::float8, posting_currency, posting_amount::float8,
                       card_number_hash, debit_credit_code, mcc, posting_date::text,
                       authorization_code, merchant_id, merchant_name, merchant_city,
                       merchant_country, terminal_id, dcc_flag, wallet_id
                FROM cleared_transactions
                {where_sql}
                ORDER BY txn_date DESC, transaction_id DESC
                LIMIT %s
                """,
                tuple(params),
            ).fetchall()
        cols = (
            "transaction_id", "account_id", "txn_type_code", "txn_date",
            "txn_currency", "txn_amount", "posting_currency", "posting_amount",
            "card_number_hash", "debit_credit_code", "mcc", "posting_date",
            "authorization_code", "merchant_id", "merchant_name", "merchant_city",
            "merchant_country", "terminal_id", "dcc_flag", "wallet_id",
        )
        return [dict(zip(cols, r, strict=True)) for r in rows]

    def fetch_canonical_accounts(self, limit: int = 500) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    a.account_id,
                    a.customer_id,
                    a.credit_limit_amt::DOUBLE PRECISION,
                    a.current_balance_chf::DOUBLE PRECISION,
                    COALESCE(a.fixed_payment_code, 'FULL'),
                    COALESCE(a.segment_code, 'PRIVATE'),
                    COALESCE(c.branch_code, '')
                FROM accounts_chf AS a
                LEFT JOIN customers AS c ON c.customer_id = a.customer_id
                ORDER BY a.account_id ASC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "account_id": str(r[0]),
                "customer_id": str(r[1]),
                "credit_limit_chf": float(r[2]),
                "current_balance_chf": float(r[3]),
                "fixed_payment_code": str(r[4]),
                "segment_code": str(r[5]),
                "branch_code": str(r[6]),
            }
            for r in rows
        ]

    def fetch_merchant_categories(self) -> dict[str, dict[str, str]]:
        mccs = dict(ISO_MCC_LABELS)
        groups = dict(MCC_GROUP_LABELS)
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT mcc, category_name, mcc_group, group_name FROM merchant_categories"
            ).fetchall()
        for r in rows:
            code, cat, grp, gname = str(r[0]).strip(), str(r[1]).strip(), str(r[2]).strip(), str(r[3]).strip()
            if code and cat:
                mccs[code] = cat
            if grp and gname:
                groups[grp] = gname
        return {"mccs": mccs, "groups": groups}

    def canonical_dataset_summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        with self._pool.connection() as conn:
            for tbl in CANONICAL_LOAD_ORDER:
                row = conn.execute(
                    sql.SQL("SELECT COUNT(*) FROM {tbl}").format(tbl=sql.Identifier(tbl))
                ).fetchone()
                counts[tbl] = int(row[0]) if row else 0

            acct_row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(credit_limit_amt), 0)::DOUBLE PRECISION,
                    COALESCE(AVG(credit_limit_amt), 0)::DOUBLE PRECISION,
                    COALESCE(SUM(current_balance_chf), 0)::DOUBLE PRECISION
                FROM accounts_chf
                """
            ).fetchone()
            stmt_row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN statement_math_ok THEN 1 ELSE 0 END), 0)
                FROM account_statements_chf
                """
            ).fetchone()

        acct_n = int(acct_row[0]) if acct_row else 0
        tot_lim = float(acct_row[1]) if acct_row else 0.0
        avg_lim = float(acct_row[2]) if acct_row else 0.0
        tot_bal = float(acct_row[3]) if acct_row else 0.0
        stmt_n = int(stmt_row[0]) if stmt_row else 0
        stmt_ok = int(stmt_row[1]) if stmt_row else 0
        return {
            "loaded": acct_n > 0,
            "counts": counts,
            "accounts_chf": {
                "count": acct_n,
                "total_credit_limit_chf": round(tot_lim, 2),
                "avg_credit_limit_chf": round(avg_lim, 2),
                "total_current_balance_chf": round(tot_bal, 2),
            },
            "statements_chf": {
                "count": stmt_n,
                "statement_math_ok_count": stmt_ok,
                "statement_math_ok_rate": round(stmt_ok / stmt_n, 6) if stmt_n else 1.0,
            },
        }

    def save_authorized_transactions(self, txns: Sequence[dict[str, Any]]) -> int:
        if not txns:
            return 0
        params = [
            (
                str(t["auth_id"]),
                str(t["account_id"]),
                str(t["card_number_hash"]) if t.get("card_number_hash") else None,
                str(t["txn_type_code"]),
                str(t["auth_date"]),
                str(t["auth_time"]) if t.get("auth_time") else None,
                str(t.get("txn_currency") or "756"),
                float(t["txn_amount"]),
                str(t.get("posting_currency") or "756"),
                float(t["posting_amount"]),
                str(t.get("debit_credit_code") or "DEBT"),
                str(t["mcc"]) if t.get("mcc") else None,
                str(t["authorization_code"]),
                str(t["merchant_id"]) if t.get("merchant_id") else None,
                str(t["merchant_name"]) if t.get("merchant_name") else None,
                str(t["merchant_city"]) if t.get("merchant_city") else None,
                str(t["merchant_country"]) if t.get("merchant_country") else None,
                str(t["terminal_id"]) if t.get("terminal_id") else None,
                bool(t.get("dcc_flag", False)),
                str(t.get("status") or "PENDING"),
                int(t["created_ts_ms"]),
            )
            for t in txns
        ]
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO authorized_transactions (
                    auth_id, account_id, card_number_hash, txn_type_code, auth_date, auth_time,
                    txn_currency, txn_amount, posting_currency, posting_amount, debit_credit_code,
                    mcc, authorization_code, merchant_id, merchant_name, merchant_city,
                    merchant_country, terminal_id, dcc_flag, status, created_ts_ms
                )
                VALUES (
                    %s, %s, %s, %s, %s::date, %s::time,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s
                )
                ON CONFLICT (auth_id) DO NOTHING
                """,
                params,
            )
            return cur.rowcount if cur.rowcount and cur.rowcount > 0 else len(params)

    def list_authorized_transactions(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            if status is not None:
                rows = conn.execute(
                    """
                    SELECT auth_id, account_id, card_number_hash, txn_type_code,
                           auth_date::text, auth_time::text, txn_currency, txn_amount::float8,
                           posting_currency, posting_amount::float8, debit_credit_code, mcc,
                           authorization_code, merchant_id, merchant_name, merchant_city,
                           merchant_country, terminal_id, dcc_flag, status, clearing_batch_id,
                           matched_transaction_id, created_ts_ms, cleared_ts_ms
                    FROM authorized_transactions
                    WHERE status = %s
                    ORDER BY created_ts_ms DESC, auth_id DESC
                    LIMIT %s
                    """,
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT auth_id, account_id, card_number_hash, txn_type_code,
                           auth_date::text, auth_time::text, txn_currency, txn_amount::float8,
                           posting_currency, posting_amount::float8, debit_credit_code, mcc,
                           authorization_code, merchant_id, merchant_name, merchant_city,
                           merchant_country, terminal_id, dcc_flag, status, clearing_batch_id,
                           matched_transaction_id, created_ts_ms, cleared_ts_ms
                    FROM authorized_transactions
                    ORDER BY created_ts_ms DESC, auth_id DESC
                    LIMIT %s
                    """,
                    (limit,),
                ).fetchall()
        cols = (
            "auth_id", "account_id", "card_number_hash", "txn_type_code",
            "auth_date", "auth_time", "txn_currency", "txn_amount",
            "posting_currency", "posting_amount", "debit_credit_code", "mcc",
            "authorization_code", "merchant_id", "merchant_name", "merchant_city",
            "merchant_country", "terminal_id", "dcc_flag", "status", "clearing_batch_id",
            "matched_transaction_id", "created_ts_ms", "cleared_ts_ms",
        )
        return [dict(zip(cols, r, strict=True)) for r in rows]

    def run_clearing_batch(
        self,
        *,
        batch_id: str,
        clearing_date: str,
        file_name: str,
        clearing_records: Sequence[dict[str, Any]],
        now_ms: int,
    ) -> dict[str, Any]:
        matched_count = 0
        unmatched_count = 0
        total_cleared_chf = 0.0
        unmatched_items: list[dict[str, Any]] = []

        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            # Insert batch header first so authorized_transactions FK can reference batch_id.
            cur.execute(
                """
                INSERT INTO clearing_batches (
                    batch_id, clearing_date, file_name, total_records,
                    matched_count, unmatched_count, total_cleared_chf, status, created_ts_ms
                )
                VALUES (%s, %s::date, %s, %s, 0, 0, 0, 'COMPLETED', %s)
                ON CONFLICT (batch_id) DO NOTHING
                """,
                (batch_id, clearing_date, file_name, len(clearing_records), now_ms),
            )

            # Preload valid FK lookup sets & wallet_id mappings so matched authorizations move cleanly into cleared_transactions.
            valid_accts = {r[0] for r in cur.execute("SELECT account_id FROM accounts").fetchall()}
            valid_types = {r[0] for r in cur.execute("SELECT txn_type_code FROM txn_type_codes").fetchall()}
            valid_mccs = {r[0] for r in cur.execute("SELECT mcc FROM merchant_categories").fetchall()}
            valid_cards = {r[0] for r in cur.execute("SELECT card_number_hash FROM cards").fetchall()}
            existing_wallet_pairs = [
                (r[0], r[1])
                for r in cur.execute(
                    """
                    SELECT DISTINCT card_number_hash, wallet_id
                    FROM cleared_transactions
                    WHERE wallet_id IS NOT NULL
                    ORDER BY card_number_hash NULLS LAST, wallet_id ASC
                    """
                ).fetchall()
            ]
            wallet_assigner = WalletIdAssigner(existing_pairs=existing_wallet_pairs)

            for idx, item in enumerate(clearing_records, start=1):
                acct_id = str(item.get("account_id", ""))
                auth_code = str(item.get("authorization_code", ""))
                clr_amt = float(item.get("posting_amount", 0.0))
                row = cur.execute(
                    """
                    SELECT auth_id, card_number_hash, txn_type_code, auth_date::text,
                           auth_time::text, txn_currency, txn_amount::float8, posting_currency,
                           posting_amount::float8, debit_credit_code, mcc, merchant_id,
                           merchant_name, merchant_city, merchant_country, terminal_id, dcc_flag
                    FROM authorized_transactions
                    WHERE status = 'PENDING' AND account_id = %s AND authorization_code = %s
                    ORDER BY created_ts_ms ASC
                    LIMIT 1
                    """,
                    (acct_id, auth_code),
                ).fetchone()

                if row is not None and abs(float(row[8]) - clr_amt) <= max(0.05, 0.05 * float(row[8])):
                    auth_id = str(row[0])
                    txn_id = str(item.get("transaction_id") or f"CLR-{batch_id}-{idx:06d}")
                    card_hash = row[1] if row[1] in valid_cards else None
                    mcc = row[10] if row[10] in valid_mccs else None
                    txn_type = str(row[2])

                    if acct_id in valid_accts and txn_type in valid_types:
                        wid = wallet_assigner.assign_transaction(
                            transaction_id=txn_id,
                            txn_type_code=txn_type,
                            card_number_hash=card_hash,
                            existing_wallet_id=item.get("wallet_id"),
                        )
                        cur.execute(
                            """
                            INSERT INTO cleared_transactions (
                                transaction_id, account_id, txn_type_code, txn_date, txn_currency,
                                txn_amount, posting_currency, posting_amount, card_number_hash,
                                debit_credit_code, mcc, on_statement_flag, txn_time,
                                txn_description, posting_date, authorization_code, merchant_id,
                                merchant_name, merchant_city, merchant_country, terminal_id, dcc_flag,
                                wallet_id
                            )
                            VALUES (
                                %s, %s, %s, %s::date, %s,
                                %s, %s, %s, %s,
                                %s, %s, TRUE, %s::time,
                                %s, %s::date, %s, %s,
                                %s, %s, %s, %s, %s,
                                %s
                            )
                            ON CONFLICT (transaction_id) DO NOTHING
                            """,
                            (
                                txn_id, acct_id, txn_type, row[3], row[5],
                                row[6], row[7], clr_amt, card_hash,
                                row[9], mcc, row[4],
                                row[12] or "", clearing_date, auth_code, row[11],
                                row[12], row[13], row[14], row[15], bool(row[16]),
                                wid,
                            ),
                        )

                    cur.execute(
                        """
                        UPDATE authorized_transactions
                        SET status = 'MATCHED',
                            clearing_batch_id = %s,
                            matched_transaction_id = %s,
                            cleared_ts_ms = %s
                        WHERE auth_id = %s
                        """,
                        (batch_id, txn_id, now_ms, auth_id),
                    )
                    matched_count += 1
                    total_cleared_chf += clr_amt
                else:
                    if row is not None:
                        cur.execute(
                            """
                            UPDATE authorized_transactions
                            SET status = 'UNMATCHED', clearing_batch_id = %s
                            WHERE auth_id = %s
                            """,
                            (batch_id, str(row[0])),
                        )
                    unmatched_count += 1
                    unmatched_items.append(
                        {
                            "account_id": acct_id,
                            "authorization_code": auth_code,
                            "auth_amount_chf": round(float(row[8]), 2) if row is not None else None,
                            "clearing_amount_chf": round(clr_amt, 2),
                            "variance_chf": round(clr_amt - float(row[8]), 2)
                            if row is not None
                            else round(clr_amt, 2),
                            "merchant_name": str(row[12] or "") if row is not None else "",
                            "auth_date": str(row[3] or clearing_date)
                            if row is not None
                            else clearing_date,
                            "reason": "AMOUNT_VARIANCE" if row is not None else "NO_MATCHING_AUTH",
                        }
                    )

            status = "PARTIAL_EXCEPTIONS" if unmatched_count > 0 else "COMPLETED"
            cur.execute(
                """
                UPDATE clearing_batches
                SET matched_count = %s,
                    unmatched_count = %s,
                    total_cleared_chf = %s,
                    status = %s
                WHERE batch_id = %s
                """,
                (matched_count, unmatched_count, round(total_cleared_chf, 2), status, batch_id),
            )

        return {
            "batch_id": batch_id,
            "clearing_date": clearing_date,
            "file_name": file_name,
            "total_records": len(clearing_records),
            "matched_count": matched_count,
            "unmatched_count": unmatched_count,
            "total_cleared_chf": round(total_cleared_chf, 2),
            "status": status,
            "created_ts_ms": now_ms,
            "unmatched_items": unmatched_items,
        }

    def clearing_summary(self, *, limit: int = 10) -> dict[str, Any]:
        with self._pool.connection() as conn:
            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN status = 'PENDING' THEN posting_amount ELSE 0 END), 0)::float8,
                    COALESCE(SUM(CASE WHEN status = 'MATCHED' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN status = 'UNMATCHED' THEN 1 ELSE 0 END), 0)
                FROM authorized_transactions
                """
            ).fetchone()
            clr_cnt = conn.execute("SELECT COUNT(*) FROM cleared_transactions").fetchone()
            batch_rows = conn.execute(
                """
                SELECT batch_id, clearing_date::text, file_name, total_records,
                       matched_count, unmatched_count, total_cleared_chf::float8,
                       status, created_ts_ms
                FROM clearing_batches
                ORDER BY created_ts_ms DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        b_cols = (
            "batch_id", "clearing_date", "file_name", "total_records",
            "matched_count", "unmatched_count", "total_cleared_chf",
            "status", "created_ts_ms",
        )
        return {
            "pending_count": int(agg[0]) if agg else 0,
            "pending_chf": round(float(agg[1]), 2) if agg else 0.0,
            "matched_count": int(agg[2]) if agg else 0,
            "unmatched_count": int(agg[3]) if agg else 0,
            "cleared_total_count": int(clr_cnt[0]) if clr_cnt else 0,
            "recent_batches": [dict(zip(b_cols, r, strict=True)) for r in batch_rows],
            "recent_pending": self.list_authorized_transactions(status="PENDING", limit=limit),
        }

    def next_clearing_sequence(self, clearing_date: str) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM clearing_batches WHERE clearing_date = %s::date",
                (clearing_date,),
            ).fetchone()
            return (int(row[0]) if row else 0) + 1

    def get_user_profile(self, username: str) -> dict[str, Any] | None:
        uname = username.strip().lower()
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT username, display_name, email, role, theme, default_speedup,
                       notes, updated_ts_ms
                FROM user_profiles
                WHERE username = %s
                """,
                (uname,),
            ).fetchone()
        if row is None:
            return None
        return {
            "username": str(row[0]),
            "display_name": str(row[1]),
            "email": str(row[2]),
            "role": str(row[3]),
            "theme": str(row[4]),
            "default_speedup": int(row[5]),
            "notes": str(row[6]),
            "updated_ts_ms": int(row[7]),
        }

    def upsert_user_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        uname = str(profile["username"]).strip().lower()
        display_name = str(profile.get("display_name") or uname).strip()
        email = str(profile.get("email") or "").strip()
        role = str(profile.get("role") or "VIEWER").strip().upper()
        theme = "dark" if str(profile.get("theme", "light")).lower() == "dark" else "light"
        default_speedup = max(1, int(profile.get("default_speedup", 1)))
        notes = str(profile.get("notes") or "")[:500]
        updated_ts_ms = int(profile.get("updated_ts_ms") or int(time.time() * 1000))
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """
                INSERT INTO user_profiles (
                    username, display_name, email, role, theme, default_speedup,
                    notes, updated_ts_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (username) DO UPDATE SET
                    display_name = EXCLUDED.display_name,
                    email = EXCLUDED.email,
                    role = EXCLUDED.role,
                    theme = EXCLUDED.theme,
                    default_speedup = EXCLUDED.default_speedup,
                    notes = EXCLUDED.notes,
                    updated_ts_ms = EXCLUDED.updated_ts_ms
                """,
                (uname, display_name, email, role, theme, default_speedup, notes, updated_ts_ms),
            )
        return {
            "username": uname,
            "display_name": display_name,
            "email": email,
            "role": role,
            "theme": theme,
            "default_speedup": default_speedup,
            "notes": notes,
            "updated_ts_ms": updated_ts_ms,
        }

    def notify_channel(self, payload: dict[str, Any], channel: str = "hackathon_events") -> None:
        ch, raw = encode_notify_payload(payload, channel)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_notify(%s, %s)", (ch, raw))

    async def listen_channel(
        self, channel: str = "hackathon_events"
    ) -> AsyncIterator[dict[str, Any]]:
        if channel not in ALLOWED_CHANNELS:
            raise ValueError(f"channel {channel!r} not in allowlist {ALLOWED_CHANNELS}")
        async with await psycopg.AsyncConnection.connect(self._dsn, autocommit=True) as aconn:
            await aconn.execute(sql.SQL("LISTEN {}").format(sql.Identifier(channel)))
            async for notify in aconn.notifies():
                yield json.loads(notify.payload)

    def close(self) -> None:
        self._pool.close()


def _row_to_txn_event(row: tuple[Any, ...]) -> TxnEvent:
    raw_sigs = row[14] if len(row) > 14 and row[14] is not None else ()
    return TxnEvent(
        event_id=str(row[0]),
        ts_ms=int(row[1]),
        event_type=str(row[2]),
        scenario=str(row[3]),
        account_id=str(row[4]),
        txn_role=str(row[5]),
        mcc_group=str(row[6]),
        amount_chf=float(row[7]),
        signed_chf=float(row[8]),
        is_fx=bool(row[9]),
        is_stress=bool(row[10]),
        payload=dict(row[11]),
        is_fraud_suspect=bool(row[12]) if len(row) > 12 else False,
        fraud_score=float(row[13]) if len(row) > 13 else 0.0,
        fraud_signatures=tuple(str(s) for s in raw_sigs),
    )


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize or seed PostgreSQL 17 hackathon schema")
    parser.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""), help="PostgreSQL DSN")
    parser.add_argument("--load-zip", required=True, help="Path to 7-table .zip archive or CSV dir")
    args = parser.parse_args(argv)
    if not args.dsn:
        raise SystemExit("DATABASE_URL or --dsn is required")
    store = PostgresStore(args.dsn)
    try:
        store.init_schema()
        counts = store.import_dataset_zip(args.load_zip)
        summary = store.canonical_dataset_summary()
        print(json.dumps({"counts": counts, "summary": summary}, indent=2))
    finally:
        store.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(_cli_main())
