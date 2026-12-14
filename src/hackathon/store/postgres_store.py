"""PostgreSQL 17 multi-resolution EventStore using psycopg v3 + ConnectionPool."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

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
    FIXED_ROLLUP_TABLES,
    RETENTION_MS,
    cycle_ym_to_ts_ms,
    encode_notify_payload,
    preaggregate_rollups,
    ts_to_cycle_ym,
    validate_query_args,
)

# ponytail: plain PG17 tables + BRIN + transactional additive rollups handle ~20k-50k
# batched events/s without extensions. Upgrade path above that ceiling: convert raw_events
# and rollup_* into TimescaleDB hypertables + continuous aggregates behind EventStore.

_SCHEMA_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_PRUNE_BATCH_SIZE = 5_000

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
            return self._ingest_on_conn(conn, events, notify=notify)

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
        rows = []
        for st in states:
            acct_id = st.get("account_id")
            if not isinstance(acct_id, str) or not acct_id.strip():
                raise ValueError("account state must contain non-empty 'account_id'")
            rows.append(
                (
                    acct_id,
                    int(st.get("updated_ts_ms", 0)),
                    str(st.get("scenario", "baseline")),
                    st.get("customer_segment"),
                    st.get("payment_class"),
                    st.get("spend_persona"),
                    st.get("trajectory_class"),
                    Jsonb(dict(st)),
                )
            )
        rows.sort(key=lambda r: r[0])
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                        INSERT INTO account_live_state (
                            account_id, updated_ts_ms, scenario, customer_segment,
                            payment_class, spend_persona, trajectory_class, state_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (account_id) DO UPDATE SET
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
