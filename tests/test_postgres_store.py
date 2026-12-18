"""TDD parity and integration tests for InMemoryEventStore & PostgresStore."""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest

from hackathon.live_contracts import (
    AlertCaseEvent,
    BpmnStateEvent,
    FraudSurgeEvent,
    PortfolioSnapshotEvent,
    TxnEvent,
)
from hackathon.store import EventStore, InMemoryEventStore, PostgresStore

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
DAY_MS = 86_400_000


def _ts_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=UTC).timestamp() * 1000)


def _make_event(
    idx: int,
    ts_ms: int,
    *,
    event_id: str | None = None,
    scenario: str = "baseline",
    account_id: str = "ACC-0001",
    txn_role: str = "organic_spend",
    mcc_group: str = "10",
    amount_chf: float = 50.0,
    is_fx: bool = False,
    is_stress: bool = False,
    is_fraud_suspect: bool = False,
    fraud_score: float = 0.0,
    fraud_signatures: tuple[str, ...] = (),
) -> TxnEvent:
    signed = (
        -amount_chf if txn_role in ("spend_reversal", "payment", "payment_reversal") else amount_chf
    )
    return TxnEvent(
        event_id=event_id or f"evt-{idx:06d}",
        ts_ms=ts_ms,
        event_type="cleared_txn",
        scenario=scenario,
        account_id=account_id,
        txn_role=txn_role,
        mcc_group=mcc_group,
        amount_chf=amount_chf,
        signed_chf=signed,
        is_fx=is_fx,
        is_stress=is_stress,
        payload={"seq_hint": idx, "merchant": f"M-{idx}"},
        is_fraud_suspect=is_fraud_suspect,
        fraud_score=fraud_score,
        fraud_signatures=fraud_signatures,
    )


def _make_pg_store() -> tuple[PostgresStore, str]:
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set; skipping PostgreSQL 17 integration test")
    schema = f"test_hack_{uuid.uuid4().hex[:12]}"
    store = PostgresStore(DATABASE_URL, schema=schema)
    store.init_schema()
    return store, schema


def _drop_pg_schema(schema: str) -> None:
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[EventStore]:
    if request.param == "memory":
        s = InMemoryEventStore()
        s.init_schema()
        yield s
        s.close()
        return

    pg_store, schema = _make_pg_store()
    try:
        yield pg_store
    finally:
        pg_store.close()
        _drop_pg_schema(schema)


@pytest.fixture
def pg_store() -> Iterator[PostgresStore]:
    s, schema = _make_pg_store()
    try:
        yield s
    finally:
        s.close()
        _drop_pg_schema(schema)


# ---------------------------------------------------------------------------
# Parity Suite (InMemoryEventStore + PostgresStore)
# ---------------------------------------------------------------------------


def test_protocol_compliance_health_and_idempotent_init(store: EventStore) -> None:
    assert isinstance(store, EventStore)
    assert store.health_check() is True
    # Second init_schema must be idempotent
    store.init_schema()
    assert store.current_watermark() == 0


def test_ingest_idempotency_and_no_double_rollup(store: EventStore) -> None:
    t0 = _ts_ms(2026, 6, 15, 12, 0, 1)
    ev1 = _make_event(1, t0, event_id="dup-1", amount_chf=100.0, is_fx=True)
    ev2 = _make_event(2, t0 + 1_000, event_id="dup-2", amount_chf=40.0, is_stress=True)

    # Duplicate inside same batch
    res1 = store.ingest_batch([ev1, ev1, ev2], notify=False)
    assert res1.accepted == 2
    assert res1.deduped == 1
    assert res1.watermark_seq_id == 2
    assert len(res1.inserted) == 2
    assert [seq for seq, _ in res1.inserted] == [1, 2]
    assert [e.event_id for _, e in res1.inserted] == ["dup-1", "dup-2"]

    # Duplicate across separate batch + 1 new event
    ev3 = _make_event(3, t0 + 2_000, event_id="unique-3", amount_chf=60.0)
    res2 = store.ingest_batch([ev1, ev2, ev3], notify=False)
    assert res2.accepted == 1
    assert res2.deduped == 2
    # PG IDENTITY sequences are strictly monotonic (may have gaps after ON CONFLICT DO NOTHING)
    assert res2.watermark_seq_id == res2.inserted[-1][0]
    assert res2.watermark_seq_id > res1.watermark_seq_id
    assert [e.event_id for _, e in res2.inserted] == ["unique-3"]

    # Empty batch is a safe no-op returning current watermark
    res_empty = store.ingest_batch([], notify=False)
    assert res_empty.accepted == 0
    assert res_empty.deduped == 0
    assert res_empty.watermark_seq_id == res2.watermark_seq_id
    assert res_empty.inserted == ()

    # Rollup must reflect ONLY the 3 unique events (100 + 40 + 60 = 200), never double-counted
    series = store.query_series(t0 - 10_000, t0 + 60_000, "10s")
    assert series.watermark_seq_id == res2.watermark_seq_id
    assert series.truncated is False
    assert len(series.points) == 1
    b = series.points[0]
    assert b.n == 3
    assert b.spend == pytest.approx(200.0)
    assert b.spend_sq == pytest.approx(100.0**2 + 40.0**2 + 60.0**2)
    assert b.fx == 1
    assert b.stress == 1
    assert b.min == pytest.approx(40.0)
    assert b.max == pytest.approx(100.0)


def test_multi_resolution_additive_rollups_and_dim_keys(store: EventStore) -> None:
    base = _ts_ms(2026, 6, 15, 10, 0, 0)
    events = [
        _make_event(
            1, base + 1_000, scenario="baseline", mcc_group="10", amount_chf=100.0, is_fx=True
        ),
        _make_event(
            2,
            base + 5_000,
            scenario="baseline",
            mcc_group="20",
            amount_chf=25.0,
            txn_role="spend_reversal",
        ),
        _make_event(
            3,
            base + 62_000,
            scenario="recession-stress",
            mcc_group="10",
            amount_chf=200.0,
            is_stress=True,
        ),
        _make_event(
            4,
            base + 185_000,
            scenario="recession-stress",
            mcc_group="50",
            amount_chf=50.0,
            txn_role="payment",
        ),
        _make_event(
            5,
            base + 305_000,
            scenario="baseline",
            mcc_group="10",
            amount_chf=80.0,
            is_fx=True,
            is_stress=True,
        ),
    ]
    store.ingest_batch(events, notify=False)

    expected_n = 5
    expected_spend = 100.0 + 200.0 + 80.0
    expected_spend_sq = 100.0**2 + 200.0**2 + 80.0**2
    expected_rev = 25.0
    expected_fx = 2
    expected_stress = 2
    expected_min = 25.0
    expected_max = 200.0

    # Check every resolution preserves exact portfolio totals
    for res in ("1s", "10s", "1m", "5m", "1h", "1d", "cycle"):
        sr = store.query_series(base, base + 600_000, res)
        assert sr.resolution == res
        assert sr.watermark_seq_id == 5
        assert sum(p.n for p in sr.points) == expected_n
        assert sum(p.spend for p in sr.points) == pytest.approx(expected_spend)
        assert sum(p.spend_sq for p in sr.points) == pytest.approx(expected_spend_sq)
        assert sum(p.rev for p in sr.points) == pytest.approx(expected_rev)
        assert sum(p.fx for p in sr.points) == expected_fx
        assert sum(p.stress for p in sr.points) == expected_stress
        assert min(p.min for p in sr.points) == pytest.approx(expected_min)
        assert max(p.max for p in sr.points) == pytest.approx(expected_max)

    # Verify exact 5m re-bucketing from 1m:
    # Events 1..4 fall in [10:00, 10:05) -> bucket base; Event 5 falls in [10:05, 10:10) -> bucket base + 300_000
    s5m = store.query_series(base, base + 600_000, "5m")
    assert [p.t for p in s5m.points] == [base, base + 300_000]
    assert s5m.points[0].n == 4
    assert s5m.points[0].spend == pytest.approx(300.0)
    assert s5m.points[0].rev == pytest.approx(25.0)
    assert s5m.points[1].n == 1
    assert s5m.points[1].spend == pytest.approx(80.0)

    # Verify cycle bucket timestamp is UTC start of 2026-06
    scycle = store.query_series(base, base + 600_000, "cycle")
    assert len(scycle.points) == 1
    assert scycle.points[0].t == _ts_ms(2026, 6, 1, 0, 0, 0)
    assert scycle.bucket_ms == 0

    # Verify dim_key filtering across 1s (raw), 10s (rollup), 5m (re-bucketed), and cycle
    for res in ("1s", "10s", "5m", "cycle"):
        s_scen = store.query_series(base, base + 600_000, res, dim_key="scenario:recession-stress")
        assert sum(p.n for p in s_scen.points) == 2
        assert sum(p.spend for p in s_scen.points) == pytest.approx(200.0)

        s_mcc = store.query_series(base, base + 600_000, res, dim_key="mcc:10")
        assert sum(p.n for p in s_mcc.points) == 3
        assert sum(p.spend for p in s_mcc.points) == pytest.approx(380.0)

        s_none = store.query_series(base, base + 600_000, res, dim_key="mcc:999")
        assert s_none.points == []


def test_query_series_truncation_clamping_and_validation(store: EventStore) -> None:
    base = _ts_ms(2026, 6, 15, 12, 0, 0)
    events = [_make_event(i, base + i * 10_000, amount_chf=float(i + 1)) for i in range(12)]
    store.ingest_batch(events, notify=False)

    sr = store.query_series(base, base + 120_000, "10s", max_points=5)
    assert sr.truncated is True
    assert len(sr.points) == 5
    # Keeps latest 5 buckets in ascending timestamp order
    assert [p.t for p in sr.points] == [base + i * 10_000 for i in range(7, 12)]

    # Clamp max_points <= 0 to 1
    sr_min = store.query_series(base, base + 120_000, "10s", max_points=0)
    assert sr_min.truncated is True
    assert len(sr_min.points) == 1
    assert sr_min.points[0].t == base + 11 * 10_000

    # Reject invalid resolution and inverted range
    with pytest.raises(ValueError):
        store.query_series(base, base + 10_000, "2m")
    with pytest.raises(ValueError):
        store.query_series(base + 10_000, base, "10s")


def test_fetch_events_after_and_window(store: EventStore) -> None:
    base = _ts_ms(2026, 6, 15, 14, 0, 0)
    events = [_make_event(i, base + i * 1_000, amount_chf=10.0 + i) for i in range(5)]
    store.ingest_batch(events, notify=False)

    page1 = store.fetch_events_after(0, limit=2)
    assert [seq for seq, _ in page1] == [1, 2]
    page2 = store.fetch_events_after(page1[-1][0], limit=10)
    assert [seq for seq, _ in page2] == [3, 4, 5]
    assert page2[-1][1].event_id == "evt-000004"

    win = store.fetch_events_window(base + 1_000, base + 3_000)
    assert [e.event_id for e in win] == ["evt-000001", "evt-000002", "evt-000003"]


def test_snapshots_alerts_bpmn_and_account_states(store: EventStore) -> None:
    assert store.latest_snapshot() is None

    snap1 = PortfolioSnapshotEvent(
        snapshot_id="snap-1",
        seq_id=10,
        ts_ms=_ts_ms(2026, 6, 15, 10, 0, 0),
        scenario="baseline",
        window_txns=100,
        segment_counts={"REVOLVER": 20, "DINING_EVERYDAY": 80},
        axis_counts={"payment_class": {"TRANSACTOR": 80, "CHRONIC_REVOLVER": 20}},
        jsd_vs_baseline=0.01,
        statement_math_ok_rate=1.0,
        hidden_risk_count=3,
        emerging_stress_count=2,
    )
    snap2 = PortfolioSnapshotEvent(
        snapshot_id="snap-2",
        seq_id=25,
        ts_ms=_ts_ms(2026, 6, 15, 10, 5, 0),
        scenario="recession-stress",
        window_txns=150,
        segment_counts={"REVOLVER": 45, "DINING_EVERYDAY": 105},
        axis_counts={"payment_class": {"TRANSACTOR": 105, "CHRONIC_REVOLVER": 45}},
        jsd_vs_baseline=0.14,
        statement_math_ok_rate=1.0,
        hidden_risk_count=9,
        emerging_stress_count=7,
    )
    store.save_snapshot(snap1)
    store.save_snapshot(snap2)
    assert store.latest_snapshot() == snap2

    # Alerts with dedup by case_id
    a1 = AlertCaseEvent(
        case_id="case-1",
        ts_ms=_ts_ms(2026, 6, 15, 10, 1, 0),
        account_id="ACC-1",
        alert_type="HIDDEN_RISK",
        severity="HIGH",
        recommended_action="Manual review",
        drivers=["pay_ratio(-2.5σ)"],
    )
    a2 = AlertCaseEvent(
        case_id="case-2",
        ts_ms=_ts_ms(2026, 6, 15, 10, 2, 0),
        account_id="ACC-2",
        alert_type="EMERGING_STRESS",
        severity="CRITICAL",
        recommended_action="Limit review",
        drivers=["utilization_slope(+3.0σ)"],
    )
    assert store.save_alerts([a1, a2]) == 2
    assert store.save_alerts([a1]) == 0
    recent = store.recent_alerts(limit=5)
    assert [a.case_id for a in recent] == ["case-2", "case-1"]

    # BPMN events
    b1 = BpmnStateEvent(
        run_id="run-1",
        process_id="alert_triage",
        task_id="t1",
        task_name="Score Account",
        status="STARTED",
        branch="",
        ts_ms=_ts_ms(2026, 6, 15, 10, 1, 0),
        payload_summary={"account_id": "ACC-1"},
    )
    b2 = BpmnStateEvent(
        run_id="run-1",
        process_id="alert_triage",
        task_id="gw1",
        task_name="Route Risk",
        status="GATEWAY_TAKEN",
        branch="high_risk",
        ts_ms=_ts_ms(2026, 6, 15, 10, 1, 5),
        payload_summary={"severity": "HIGH"},
    )
    store.save_bpmn_event(b1)
    store.save_bpmn_event(b2)
    bpmn_events = store.recent_bpmn_events(limit=5)
    assert [e.task_id for e in bpmn_events] == ["gw1", "t1"]

    # Account live states upsert
    store.upsert_account_states(
        [
            {
                "account_id": "ACC-1",
                "updated_ts_ms": _ts_ms(2026, 6, 15, 10, 0, 0),
                "scenario": "baseline",
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "TRANSACTOR",
            },
            {
                "account_id": "ACC-2",
                "updated_ts_ms": _ts_ms(2026, 6, 15, 10, 1, 0),
                "scenario": "baseline",
                "customer_segment": "REVOLVER",
                "payment_class": "CHRONIC_REVOLVER",
            },
        ]
    )
    store.upsert_account_states(
        [
            {
                "account_id": "ACC-1",
                "updated_ts_ms": _ts_ms(2026, 6, 15, 10, 5, 0),
                "scenario": "recession-stress",
                "customer_segment": "REVOLVER",
                "payment_class": "CHRONIC_REVOLVER",
            }
        ]
    )
    states = {s["account_id"]: s for s in store.list_account_states(limit=10)}
    assert len(states) == 2
    assert states["ACC-1"]["customer_segment"] == "REVOLVER"
    assert states["ACC-1"]["scenario"] == "recession-stress"


def test_prune_retention_tiers(store: EventStore) -> None:
    now = _ts_ms(2026, 11, 15, 12, 0, 0)
    # 5 events positioned across all retention boundaries:
    # e0: 800d ago (>2y)  -> dropped from raw, 10s, 1m, 1h; KEPT in 1d & cycle
    # e1: 45d ago (>30d)  -> dropped from raw, 10s, 1m; KEPT in 1h, 1d, cycle
    # e2: 10d ago (>7d)   -> dropped from raw, 10s; KEPT in 1m, 1h, 1d, cycle
    # e3: 2d ago (>24h)   -> dropped from raw; KEPT in 10s, 1m, 1h, 1d, cycle
    # e4: 1h ago (<24h)   -> KEPT everywhere
    offsets = [800 * DAY_MS, 45 * DAY_MS, 10 * DAY_MS, 2 * DAY_MS, 3_600_000]
    events = [_make_event(i, now - off, amount_chf=10.0 * (i + 1)) for i, off in enumerate(offsets)]
    store.ingest_batch(events, notify=False)

    deleted = store.prune_retention(now)
    assert deleted["raw_events"] == 4
    assert deleted["rollup_10s"] >= 3  # 3 dim_keys * 3 buckets = 9
    assert deleted["rollup_1m"] >= 2
    assert deleted["rollup_1h"] >= 1

    # Raw events: only e4 remains
    remaining_raw = store.fetch_events_window(0, now + DAY_MS)
    assert [e.event_id for e in remaining_raw] == ["evt-000004"]

    # Rollup tiers check (dim_key="ALL")
    assert len(store.query_series(0, now + DAY_MS, "10s").points) == 2
    assert len(store.query_series(0, now + DAY_MS, "1m").points) == 3
    assert len(store.query_series(0, now + DAY_MS, "1h").points) == 4
    # 1d and cycle are kept forever (all 5 events)
    assert len(store.query_series(0, now + DAY_MS, "1d").points) == 5
    assert sum(p.n for p in store.query_series(0, now + DAY_MS, "cycle").points) == 5


def test_async_listen_channel_receives_ingest_and_custom_notify(store: EventStore) -> None:
    async def _run() -> list[dict[str, object]]:
        received: list[dict[str, object]] = []
        ready = asyncio.Event()

        async def _consumer() -> None:
            gen = store.listen_channel("hackathon_events")
            # Yield once to let subscription establish before signaling ready
            task_next = asyncio.create_task(gen.__anext__())
            await asyncio.sleep(0.05)
            ready.set()
            try:
                first = await asyncio.wait_for(task_next, timeout=3.0)
                received.append(first)
                second = await asyncio.wait_for(gen.__anext__(), timeout=3.0)
                received.append(second)
            finally:
                await gen.aclose()

        consumer_task = asyncio.create_task(_consumer())
        await ready.wait()

        # Run sync writes from a worker thread (real cross-thread pattern!)
        t0 = _ts_ms(2026, 6, 15, 16, 0, 0)
        evs = [_make_event(1, t0), _make_event(2, t0 + 1_000)]

        def _worker() -> None:
            store.ingest_batch(evs, notify=True)
            store.notify_channel({"kind": "model_snapshot", "snapshot_id": "snap-live"})

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5.0)
        await consumer_task
        return received

    msgs = asyncio.run(_run())
    assert len(msgs) == 2
    assert msgs[0] == {"min_seq": 1, "max_seq": 2, "count": 2}
    assert msgs[1] == {"kind": "model_snapshot", "snapshot_id": "snap-live"}

    with pytest.raises(ValueError):
        store.notify_channel({"kind": "bad"}, channel="evil; DROP TABLE raw_events")


# ---------------------------------------------------------------------------
# PostgreSQL 17 Specific Guarantees (transactional NOTIFY, MVCC, SQL safety)
# ---------------------------------------------------------------------------


def test_pg_transactional_notify_rollback_emits_zero_ghost_events(pg_store: PostgresStore) -> None:
    t0 = _ts_ms(2026, 6, 15, 18, 0, 0)
    ghost_ev = _make_event(1, t0, event_id="ghost-1", amount_chf=999.0)
    real_ev = _make_event(2, t0 + 1_000, event_id="real-2", amount_chf=123.0)

    async def _run() -> list[dict[str, object]]:
        received: list[dict[str, object]] = []
        ready = asyncio.Event()

        async def _consumer() -> None:
            gen = pg_store.listen_channel("hackathon_events")
            next_task = asyncio.create_task(gen.__anext__())
            await asyncio.sleep(0.08)
            ready.set()
            try:
                msg = await asyncio.wait_for(next_task, timeout=3.0)
                received.append(msg)
            finally:
                await gen.aclose()

        consumer_task = asyncio.create_task(_consumer())
        await ready.wait()

        # Execute ingest + pg_notify inside a transaction that ROLLS BACK
        def _rollback_then_commit() -> None:
            with pg_store._pool.connection() as conn:
                try:
                    with conn.transaction():
                        pg_store._ingest_on_conn(conn, [ghost_ev], notify=True)
                        raise RuntimeError("simulated crash before commit")
                except RuntimeError:
                    pass

            # Verify rollback left zero raw rows, zero rollups, zero watermark
            assert pg_store.current_watermark() == 0
            assert pg_store.query_series(t0 - 10_000, t0 + 10_000, "10s").points == []

            # Now commit real_ev -> listener MUST receive ONLY real_ev (never ghost_ev)
            pg_store.ingest_batch([real_ev], notify=True)

        th = threading.Thread(target=_rollback_then_commit)
        th.start()
        th.join(timeout=5.0)
        await consumer_task
        return received

    msgs = asyncio.run(_run())
    assert len(msgs) == 1
    assert msgs[0]["count"] == 1
    # Verify committed series contains ONLY real_ev (123.0), never ghost_ev (999.0)
    sr = pg_store.query_series(t0 - 10_000, t0 + 10_000, "10s")
    assert len(sr.points) == 1
    assert sr.points[0].n == 1
    assert sr.points[0].spend == pytest.approx(123.0)


def test_pg_concurrent_mvcc_reader_writer_consistency(pg_store: PostgresStore) -> None:
    base = _ts_ms(2026, 6, 15, 20, 0, 0)
    batches = 30
    per_batch = 10
    total_events = batches * per_batch
    stop = threading.Event()

    def _writer() -> None:
        try:
            for b in range(batches):
                evs = [
                    _make_event(
                        b * per_batch + i,
                        base + (b * per_batch + i) * 1_000,
                        amount_chf=10.0,
                    )
                    for i in range(per_batch)
                ]
                pg_store.ingest_batch(evs, notify=False)
        finally:
            stop.set()

    def _reader() -> int:
        checked = 0
        while not stop.is_set():
            sr = pg_store.query_series(base, base + total_events * 1_000, "10s")
            total_n = sum(p.n for p in sr.points)
            # Under REPEATABLE READ MVCC snapshot, rollup count MUST exactly equal watermark_seq_id
            assert total_n == sr.watermark_seq_id
            checked += 1
        return checked

    with ThreadPoolExecutor(max_workers=3) as pool:
        r_futs = [pool.submit(_reader) for _ in range(2)]
        w_fut = pool.submit(_writer)
        w_fut.result(timeout=15.0)
        reads_checked = sum(f.result(timeout=15.0) for f in r_futs)

    assert reads_checked > 0

    for res in ("1s", "10s", "1m", "5m", "1h", "1d", "cycle"):
        final = pg_store.query_series(base, base + total_events * 1_000, res)
        assert final.watermark_seq_id == total_events
        assert sum(p.n for p in final.points) == total_events
        assert sum(p.spend for p in final.points) == pytest.approx(total_events * 10.0)


def test_pg_parameterized_safety_and_schema_validation() -> None:
    with pytest.raises(ValueError):
        PostgresStore("postgresql://localhost/db", schema="public; DROP TABLE raw_events")


def test_pg_sql_metacharacters_safely_bound(pg_store: PostgresStore) -> None:
    t0 = _ts_ms(2026, 6, 15, 21, 0, 0)
    tricky = _make_event(
        1,
        t0,
        event_id="evt'; DROP TABLE raw_events; --",
        account_id="ACC'; DELETE FROM rollup_10s; --",
        amount_chf=42.0,
    )
    res = pg_store.ingest_batch([tricky], notify=False)
    assert res.accepted == 1
    sr_bad = pg_store.query_series(
        t0 - 10_000, t0 + 10_000, "10s", dim_key="ALL'; DROP TABLE raw_events; --"
    )
    assert sr_bad.points == []
    assert pg_store.current_watermark() == res.watermark_seq_id
    assert len(pg_store.fetch_events_after(0)) == 1


def test_fraud_rollups_dedup_and_surge_state_parity(store: EventStore) -> None:
    assert store.latest_fraud_surge() is None
    assert store.recent_fraud_events(limit=10) == []

    base = _ts_ms(2026, 6, 15, 11, 0, 0)
    ev1 = _make_event(
        1,
        base + 1_000,
        event_id="fraud-1",
        scenario="fraud-wave",
        mcc_group="40",
        amount_chf=120.0,
        is_fraud_suspect=True,
        fraud_score=0.92,
        fraud_signatures=("CARD_TESTING_LADDER", "VELOCITY_BURST"),
    )
    ev2 = _make_event(
        2,
        base + 65_000,
        event_id="clean-2",
        scenario="fraud-wave",
        mcc_group="10",
        amount_chf=45.0,
    )
    ev3 = _make_event(
        3,
        base + 305_000,
        event_id="fraud-3",
        scenario="fraud-wave",
        mcc_group="40",
        amount_chf=280.5,
        is_fx=True,
        is_fraud_suspect=True,
        fraud_score=0.88,
        fraud_signatures=("IMPOSSIBLE_TRAVEL",),
    )

    # First batch + duplicate retry must never double-count fraud
    r1 = store.ingest_batch([ev1, ev1, ev2], notify=False)
    assert r1.accepted == 2
    assert r1.deduped == 1
    r2 = store.ingest_batch([ev1, ev3], notify=False)
    assert r2.accepted == 1
    assert r2.deduped == 1

    # Verify fraud_count & fraud_chf across all 7 resolutions
    for res in ("1s", "10s", "1m", "5m", "1h", "1d", "cycle"):
        sr = store.query_series(base, base + 600_000, res)
        assert sum(p.n for p in sr.points) == 3
        assert sum(p.fraud_count for p in sr.points) == 2
        assert sum(p.fraud_chf for p in sr.points) == pytest.approx(400.5)

        sr_mcc = store.query_series(base, base + 600_000, res, dim_key="mcc:40")
        assert sum(p.fraud_count for p in sr_mcc.points) == 2
        assert sum(p.fraud_chf for p in sr_mcc.points) == pytest.approx(400.5)

        sr_clean = store.query_series(base, base + 600_000, res, dim_key="mcc:10")
        assert sum(p.fraud_count for p in sr_clean.points) == 0
        assert sum(p.fraud_chf for p in sr_clean.points) == pytest.approx(0.0)

    # Verify exact 5m re-bucketing of fraud_count / fraud_chf
    s5m = store.query_series(base, base + 600_000, "5m")
    assert [p.t for p in s5m.points] == [base, base + 300_000]
    assert s5m.points[0].fraud_count == 1
    assert s5m.points[0].fraud_chf == pytest.approx(120.0)
    assert s5m.points[1].fraud_count == 1
    assert s5m.points[1].fraud_chf == pytest.approx(280.5)

    # Verify recent_fraud_events returns only fraud events, newest first, preserving all fraud fields
    recent = store.recent_fraud_events(limit=10)
    assert [ev.event_id for _, ev in recent] == ["fraud-3", "fraud-1"]
    assert recent[0][1].is_fraud_suspect is True
    assert recent[0][1].fraud_score == pytest.approx(0.88)
    assert recent[0][1].fraud_signatures == ("IMPOSSIBLE_TRAVEL",)
    assert recent[1][1].fraud_signatures == ("CARD_TESTING_LADDER", "VELOCITY_BURST")
    assert len(store.recent_fraud_events(limit=1)) == 1
    assert store.recent_fraud_events(limit=0) == []

    # Verify fetch_events_after & fetch_events_window preserve fraud fields verbatim
    fetched = store.fetch_events_window(base, base + 600_000)
    by_id = {e.event_id: e for e in fetched}
    assert by_id["fraud-1"] == ev1
    assert by_id["clean-2"] == ev2
    assert by_id["fraud-3"] == ev3

    # Verify save_fraud_surge / latest_fraud_surge parity + idempotent upsert
    surge1 = FraudSurgeEvent(
        surge_id="surge-1",
        ts_ms=base + 10_000,
        state="ELEVATED",
        current_fraud_rate=0.04,
        baseline_fraud_rate=0.01,
        rate_ratio=4.0,
        ewma_rate=0.032,
        ucl_warn=0.025,
        ucl_crit=0.05,
        cusum_stat=2.1,
        cusum_threshold=4.0,
        window_txns=100,
        window_fraud_txns=4,
        window_fraud_chf=520.0,
        signature_counts={"VELOCITY_BURST": 3, "CARD_TESTING_LADDER": 1},
        dominant_signature="VELOCITY_BURST",
    )
    surge2 = FraudSurgeEvent(
        surge_id="surge-2",
        ts_ms=base + 20_000,
        state="SURGE",
        current_fraud_rate=0.09,
        baseline_fraud_rate=0.01,
        rate_ratio=9.0,
        ewma_rate=0.075,
        ucl_warn=0.025,
        ucl_crit=0.05,
        cusum_stat=5.4,
        cusum_threshold=4.0,
        window_txns=120,
        window_fraud_txns=11,
        window_fraud_chf=1980.0,
        signature_counts={"CARD_TESTING_LADDER": 7, "IMPOSSIBLE_TRAVEL": 4},
        dominant_signature="CARD_TESTING_LADDER",
    )
    store.save_fraud_surge(surge1)
    assert store.latest_fraud_surge() == surge1
    store.save_fraud_surge(surge2)
    assert store.latest_fraud_surge() == surge2


def test_pg_live_schema_migration_preserves_legacy_data() -> None:
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set; skipping PostgreSQL 17 migration test")
    schema = f"test_mig_{uuid.uuid4().hex[:12]}"
    t0 = _ts_ms(2026, 6, 15, 9, 0, 0)
    b10 = (t0 // 10_000) * 10_000
    b1m = (t0 // 60_000) * 60_000
    b1h = (t0 // 3_600_000) * 3_600_000
    b1d = (t0 // 86_400_000) * 86_400_000

    try:
        # Provision legacy PG17 schema WITHOUT fraud columns or fraud_surge_events table
        with psycopg.connect(DATABASE_URL, autocommit=False) as conn:
            conn.execute(f"CREATE SCHEMA {schema}")
            conn.execute(f"SET LOCAL search_path TO {schema}, public")
            conn.execute(
                """
                CREATE TABLE raw_events (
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
                    payload JSONB NOT NULL
                )
                """
            )
            for tbl in ("rollup_10s", "rollup_1m", "rollup_1h", "rollup_1d"):
                conn.execute(
                    f"""
                    CREATE TABLE {tbl} (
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
                        PRIMARY KEY (bucket_ms, dim_key)
                    )
                    """
                )
            conn.execute(
                """
                CREATE TABLE rollup_cycle (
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
                    PRIMARY KEY (cycle_ym, dim_key)
                )
                """
            )
            # Insert pre-migration legacy data
            conn.execute(
                """
                INSERT INTO raw_events (
                    event_id, ts_ms, event_type, scenario, account_id, txn_role,
                    mcc_group, amount_chf, signed_chf, is_fx, is_stress, payload
                )
                VALUES (%s, %s, 'cleared_txn', 'baseline', 'ACC-LEG', 'organic_spend',
                        '10', 75.0, 75.0, FALSE, FALSE, '{}'::jsonb)
                """,
                ("legacy-evt-1", t0),
            )
            for tbl, b_t in (
                ("rollup_10s", b10),
                ("rollup_1m", b1m),
                ("rollup_1h", b1h),
                ("rollup_1d", b1d),
            ):
                conn.execute(
                    f"""
                    INSERT INTO {tbl} (
                        bucket_ms, dim_key, txn_count, spend_sum, spend_sq_sum,
                        reversal_sum, fx_count, stress_count, min_amt, max_amt
                    )
                    VALUES (%s, 'ALL', 1, 75.0, 5625.0, 0.0, 0, 0, 75.0, 75.0)
                    """,
                    (b_t,),
                )
            conn.execute(
                """
                INSERT INTO rollup_cycle (
                    cycle_ym, dim_key, txn_count, spend_sum, spend_sq_sum,
                    reversal_sum, fx_count, stress_count, min_amt, max_amt
                )
                VALUES ('2026-06', 'ALL', 1, 75.0, 5625.0, 0.0, 0, 0, 75.0, 75.0)
                """
            )
            conn.commit()

        # Run live upgrade via init_schema() twice (idempotency + zero data loss)
        store = PostgresStore(DATABASE_URL, schema=schema)
        try:
            store.init_schema()
            store.init_schema()

            # Legacy row preserved with zero fraud defaults
            legacy_events = store.fetch_events_window(t0 - 1_000, t0 + 1_000)
            assert len(legacy_events) == 1
            assert legacy_events[0].event_id == "legacy-evt-1"
            assert legacy_events[0].is_fraud_suspect is False
            assert legacy_events[0].fraud_score == 0.0
            assert legacy_events[0].fraud_signatures == ()

            for res in ("1s", "10s", "1m", "5m", "1h", "1d", "cycle"):
                sr = store.query_series(t0 - 1_000, t0 + 60_000, res)
                assert sum(p.n for p in sr.points) == 1
                assert sum(p.spend for p in sr.points) == pytest.approx(75.0)
                assert sum(p.fraud_count for p in sr.points) == 0
                assert sum(p.fraud_chf for p in sr.points) == pytest.approx(0.0)

            # New fraud event ingests cleanly atop migrated tables
            new_fraud = _make_event(
                2,
                t0 + 2_000,
                event_id="post-mig-fraud",
                scenario="fraud-wave",
                amount_chf=200.0,
                is_fraud_suspect=True,
                fraud_score=0.95,
                fraud_signatures=("DORMANT_ATO",),
            )
            res_ing = store.ingest_batch([new_fraud], notify=False)
            assert res_ing.accepted == 1
            for res in ("1s", "10s", "1m", "5m", "1h", "1d", "cycle"):
                sr = store.query_series(t0 - 1_000, t0 + 60_000, res)
                assert sum(p.n for p in sr.points) == 2
                assert sum(p.fraud_count for p in sr.points) == 1
                assert sum(p.fraud_chf for p in sr.points) == pytest.approx(200.0)

            recent = store.recent_fraud_events(limit=5)
            assert [ev.event_id for _, ev in recent] == ["post-mig-fraud"]
        finally:
            store.close()
    finally:
        _drop_pg_schema(schema)


def test_canonical_7_table_import_and_summary_parity(store: EventStore, tmp_path: Path) -> None:
    """Both InMemoryEventStore and PostgresStore must import 7 CSVs idempotently and expose CHF summary."""
    from hackathon.synth.generate import generate_dataset

    data_dir = tmp_path / "parity_seed"
    generate_dataset(
        customers_n=8,
        months=2,
        end_ym="2026-11",
        seed=99,
        out_dir=data_dir,
        scenario="baseline",
    )

    first = store.import_dataset_zip(data_dir)
    second = store.import_dataset_zip(data_dir)
    assert first == second
    assert first["accounts"] == 8
    assert first["account_statements"] == 16
    assert first["cleared_transactions"] > 0

    accts = store.fetch_canonical_accounts(limit=20)
    assert len(accts) == 8
    assert all(a["credit_limit_chf"] > 0.0 for a in accts)

    summary = store.canonical_dataset_summary()
    assert summary["loaded"] is True
    assert summary["counts"] == first
    assert summary["statements_chf"]["statement_math_ok_rate"] == 1.0
    assert summary["accounts_chf"]["count"] == 8


def test_wallet_id_collision_handling_and_card_hash_bijection() -> None:
    """Collision on 8-byte wallet_id candidates must retry so distinct hashes never share an ID."""
    from hackathon.store.protocol import WALLET_ID_RE, WalletIdAssigner

    # Force hash_a and hash_b to collide on attempt 0 ("CAFEBABE00000001"), then diverge on attempt 1
    def colliding_gen(card_hash: str, attempt: int) -> str:
        if attempt == 0:
            return "CAFEBABE00000001"
        return f"CAFEBABE{attempt:04X}{len(card_hash):04X}"

    assigner = WalletIdAssigner(
        existing_pairs=[("HASH_PREEXISTING", "CAFEBABE00000001")],
        token_rate=1.0,
        candidate_fn=colliding_gen,
    )
    w_pre = assigner.wallet_for_card("HASH_PREEXISTING")
    w_a1 = assigner.wallet_for_card("HASH_ALPHA")
    w_a2 = assigner.wallet_for_card("HASH_ALPHA")
    w_b = assigner.wallet_for_card("HASH_BETA_LONG")

    assert w_pre == "CAFEBABE00000001"
    assert w_a1 == w_a2
    assert len({w_pre, w_a1, w_b}) == 3
    for wid in (w_pre, w_a1, w_b):
        assert WALLET_ID_RE.fullmatch(wid), f"Invalid 16-hex wallet_id: {wid}"


def test_cleared_transactions_wallet_id_backfill_and_new_clearing_parity(
    store: EventStore, tmp_path: Path
) -> None:
    """Issue #24: ~40% of 1030/1040 cleared_transactions get consistent 16-hex wallet_id; others stay NULL."""
    import re

    from hackathon.synth.generate import generate_dataset

    hex16_re = re.compile(r"^[0-9A-F]{16}$")
    data_dir = tmp_path / "wallet_seed"
    generate_dataset(
        customers_n=25,
        months=4,
        end_ym="2026-11",
        seed=2026,
        out_dir=data_dir,
        scenario="recession-stress",  # includes both 1030 retail and 1040 gambling + fees/interest/ATM/TWINT
    )

    store.import_dataset_zip(data_dir)
    # Second backfill call must be strictly idempotent (0 additional mutations)
    assert store.backfill_wallet_ids() == 0

    rows = store.list_cleared_transactions(limit=10_000)
    assert len(rows) >= 200

    eligible = [
        r for r in rows if r["txn_type_code"] in {"1030", "1040"} and r["card_number_hash"]
    ]
    non_eligible = [
        r for r in rows if r["txn_type_code"] not in {"1030", "1040"} or not r["card_number_hash"]
    ]
    assert len(eligible) >= 100
    assert len(non_eligible) > 0

    # All non-1030/1040 (or hashless) rows MUST remain NULL
    assert all(r["wallet_id"] is None for r in non_eligible)

    populated = [r for r in eligible if r["wallet_id"] is not None]
    pop_rate = len(populated) / len(eligible)
    # Configured 40% tokenization share: meaningful sample populated, majority (>50%) remain NULL
    assert 0.28 <= pop_rate < 0.50, f"Expected ~40% populated (<50% majority NULL), got {pop_rate:.3f}"

    # Verify 16-hex format, same ID per card_number_hash, and distinct IDs across distinct hashes
    by_hash: dict[str, str] = {}
    by_wallet: dict[str, str] = {}
    for r in populated:
        wid = r["wallet_id"]
        chash = r["card_number_hash"]
        assert wid is not None and hex16_re.fullmatch(wid), f"Expected 16 uppercase hex chars, got {wid!r}"
        if chash in by_hash:
            assert by_hash[chash] == wid, f"Same card_number_hash {chash} got multiple wallet_ids"
        else:
            by_hash[chash] = wid
        if wid in by_wallet:
            assert by_wallet[wid] == chash, f"Wallet collision: {wid} shared by {by_wallet[wid]} and {chash}"
        else:
            by_wallet[wid] = chash

    # Verify NEW cleared transactions via run_clearing_batch also populate ~40% of 1030/1040
    # and reuse the exact wallet_id of an existing card_number_hash while leaving 1160 (TWINT) NULL.
    known_hash, known_wallet = next(iter(by_hash.items()))
    known_acct = next(r["account_id"] for r in populated if r["card_number_hash"] == known_hash)

    auth_batch: list[dict[str, object]] = []
    clr_batch: list[dict[str, object]] = []
    for i in range(40):
        t_code = "1030" if i < 20 else ("1040" if i < 32 else "1160")
        acode = f"WA{i:04d}"
        tid = f"CLR-WALLET-TEST-{i:04d}"
        auth_batch.append(
            {
                "auth_id": f"AUTH-W-{i:04d}",
                "account_id": known_acct,
                "card_number_hash": known_hash,
                "txn_type_code": t_code,
                "auth_date": "2026-12-01",
                "auth_time": "12:15:00",
                "txn_currency": "756",
                "txn_amount": 42.50,
                "posting_currency": "756",
                "posting_amount": 42.50,
                "debit_credit_code": "DEBT",
                "mcc": "5411" if t_code != "1040" else "7995",
                "authorization_code": acode,
                "merchant_id": "M-WALLET-1",
                "merchant_name": "ALPEN MARKT",
                "merchant_city": "ZURICH",
                "merchant_country": "CHE",
                "terminal_id": "TERM01",
                "dcc_flag": False,
                "status": "PENDING",
                "created_ts_ms": 1_765_000_000_000 + i,
            }
        )
        clr_batch.append(
            {
                "transaction_id": tid,
                "account_id": known_acct,
                "authorization_code": acode,
                "posting_amount": 42.50,
            }
        )

    store.save_authorized_transactions(auth_batch)
    res = store.run_clearing_batch(
        batch_id="BATCH-WALLET-01",
        clearing_date="2026-12-02",
        file_name="clearing_20261202.csv",
        clearing_records=clr_batch,
        now_ms=1_765_086_400_000,
    )
    assert res["matched_count"] == 40

    acct_rows = {
        r["transaction_id"]: r
        for r in store.list_cleared_transactions(account_id=known_acct, limit=5000)
        if r["transaction_id"].startswith("CLR-WALLET-TEST-")
    }
    assert len(acct_rows) == 40
    new_1030_1040 = [r for r in acct_rows.values() if r["txn_type_code"] in {"1030", "1040"}]
    new_1160 = [r for r in acct_rows.values() if r["txn_type_code"] == "1160"]
    assert all(r["wallet_id"] is None for r in new_1160)
    new_pop = [r for r in new_1030_1040 if r["wallet_id"] is not None]
    assert 4 <= len(new_pop) <= 22  # some populated, most NULL
    assert all(r["wallet_id"] == known_wallet for r in new_pop)

    # Verify explicit pre-populated wallet_id via clearing_records is preserved 100% across re-init/backfill
    custom_wid = "BEEF001122334455"
    store.save_authorized_transactions(
        [
            {
                "auth_id": "AUTH-W-CUSTOM",
                "account_id": known_acct,
                "card_number_hash": known_hash,
                "txn_type_code": "1030",
                "auth_date": "2026-12-03",
                "auth_time": "14:00:00",
                "txn_currency": "756",
                "txn_amount": 19.90,
                "posting_currency": "756",
                "posting_amount": 19.90,
                "debit_credit_code": "DEBT",
                "mcc": "5411",
                "authorization_code": "WACUST",
                "merchant_id": "M-WALLET-1",
                "merchant_name": "ALPEN MARKT",
                "merchant_city": "ZURICH",
                "merchant_country": "CHE",
                "terminal_id": "TERM01",
                "dcc_flag": False,
                "status": "PENDING",
                "created_ts_ms": 1_765_100_000_000,
            }
        ]
    )
    store.run_clearing_batch(
        batch_id="BATCH-WALLET-02",
        clearing_date="2026-12-03",
        file_name="clearing_20261203.csv",
        clearing_records=[
            {
                "transaction_id": "CLR-WALLET-CUSTOM-01",
                "account_id": known_acct,
                "authorization_code": "WACUST",
                "posting_amount": 19.90,
                "wallet_id": custom_wid,
            }
        ],
        now_ms=1_765_100_100_000,
    )
    store.init_schema()
    store.backfill_wallet_ids()
    preserved = [
        r
        for r in store.list_cleared_transactions(account_id=known_acct, wallet_only=True, limit=5000)
        if r["transaction_id"] == "CLR-WALLET-CUSTOM-01"
    ]
    assert len(preserved) == 1
    assert preserved[0]["wallet_id"] == custom_wid
    assert preserved[0]["posting_amount"] == pytest.approx(19.90)


def test_customer_db_upsert_list_get_and_account_resolution_parity(store: EventStore) -> None:
    """Issue #19: Identical PostgresStore & InMemoryEventStore behavior for Customer DB queries."""
    up_res = store.upsert_customers(
        customers=[
            {
                "customer_id": "CUST-CH-001",
                "first_name": "Anna",
                "family_name": "Keller",
                "birth_date": "1988-05-14",
                "language_code": "GERM",
                "gender_code": "FEML",
                "branch_code": "CHZH",
                "main_contact_id": "CNT-001",
                "email": "anna.keller@example.ch",
                "phone": "+41 44 000 01 01",
                "city": "Zurich",
                "country_code": "CHE",
                "is_synthetic": True,
            },
            {
                "customer_id": "CUST-CH-002",
                "first_name": "Lukas",
                "family_name": "Meier_100%",
                "birth_date": "1979-11-02",
                "language_code": "GERM",
                "gender_code": "MALE",
                "branch_code": "CHBE",
                "main_contact_id": "CNT-002",
                "email": "lukas.meier@example.ch",
                "phone": "+41 31 000 02 02",
                "city": "Bern",
                "country_code": "CHE",
                "is_synthetic": True,
            },
        ],
        accounts=[
            {
                "account_id": "ACCT-CH-001",
                "customer_id": "CUST-CH-001",
                "credit_limit_chf": 12000.0,
                "current_balance_chf": 1450.0,
                "fixed_payment_code": "FULL",
                "segment_code": "PRIVATE",
            },
            {
                "account_id": "ACCT-CH-002",
                "customer_id": "CUST-CH-002",
                "credit_limit_chf": 6000.0,
                "current_balance_chf": 4100.0,
                "fixed_payment_code": "MINP",
                "segment_code": "PRIVATE",
            },
        ],
    )
    assert up_res["customers_upserted"] == 2
    assert up_res["accounts_upserted"] == 2

    store.upsert_account_states(
        [
            {
                "account_id": "ACCT-CH-001",
                "updated_ts_ms": 1_765_000_001_000,
                "scenario": "baseline",
                "customer_segment": "TRAVEL_ORIENTED",
                "payment_class": "TRANSACTOR",
                "spend_persona": "AFFLUENT_TRAVEL_FX",
                "trajectory_class": "GROWING",
                "cycle_spend_chf": 2450.0,
                "top_drivers": "fx_txn_share(+2.1σ)",
            },
            {
                "account_id": "ACCT-CH-002",
                "updated_ts_ms": 1_765_000_002_000,
                "scenario": "baseline",
                "customer_segment": "REVOLVER",
                "payment_class": "CHRONIC_REVOLVER",
                "spend_persona": "EVERYDAY_DOMESTIC",
                "trajectory_class": "EMERGING_STRESS",
                "cycle_spend_chf": 980.0,
                "top_drivers": "revolving_cycle_rate(+2.5σ)",
            },
            # Unregistered live stream account must auto-register an owning synthetic customer (0 orphans!)
            {
                "account_id": "ACC-LIVE-9999",
                "updated_ts_ms": 1_765_000_003_000,
                "scenario": "baseline",
                "customer_segment": "FREQUENT_SHOPPERS",
                "payment_class": "TRANSACTOR",
                "spend_persona": "DIGITAL_ECOM",
                "trajectory_class": "STABLE",
                "cycle_spend_chf": 640.0,
                "top_drivers": "mcc_retail_ecom_share(+1.8σ)",
            },
        ]
    )

    page_all = store.list_customers(limit=50, offset=0)
    assert page_all["total"] == 3
    assert page_all["segment_counts"]["TRAVEL_ORIENTED"] == 1
    assert page_all["segment_counts"]["REVOLVER"] == 1
    assert page_all["segment_counts"]["FREQUENT_SHOPPERS"] == 1

    trav_only = store.list_customers(segment="TRAVEL_ORIENTED")
    assert trav_only["total"] == 1
    assert trav_only["customers"][0]["customer_id"] == "CUST-CH-001"
    assert trav_only["customers"][0]["full_name"] == "Anna Keller"

    # Wildcard characters '_' and '%' in ILIKE search must be escaped literally
    lit_search = store.list_customers(query="Meier_100%")
    assert lit_search["total"] == 1
    assert lit_search["customers"][0]["customer_id"] == "CUST-CH-002"

    store.save_alerts(
        [
            AlertCaseEvent(
                case_id="CASE-ANNA-001",
                ts_ms=1_765_000_004_000,
                account_id="ACCT-CH-001",
                alert_type="HIDDEN_RISK",
                severity="HIGH",
                recommended_action="Credit Limit & Direct-Debit Review",
                drivers=["fx_txn_share(+2.1σ)"],
            )
        ]
    )

    detail_anna = store.get_customer("CUST-CH-001")
    assert detail_anna is not None
    assert detail_anna["customer"]["email"] == "anna.keller@example.ch"
    assert detail_anna["primary_segment"] == "TRAVEL_ORIENTED"
    assert detail_anna["accounts"][0]["account_id"] == "ACCT-CH-001"
    assert len(detail_anna["recent_alerts"]) == 1
    assert detail_anna["recent_alerts"][0]["case_id"] == "CASE-ANNA-001"

    by_live_acct = store.get_customer_by_account("ACC-LIVE-9999")
    assert by_live_acct is not None
    assert by_live_acct["focus_account_id"] == "ACC-LIVE-9999"
    assert by_live_acct["customer"]["is_synthetic"] is True

    for bad_kwargs in (
        {"segment": "BOGUS"},
        {"limit": 201},
        {"limit": 0},
        {"offset": -1},
        {"sort_by": "DROP TABLE"},
        {"query": "x" * 101},
    ):
        with pytest.raises(ValueError):
            store.list_customers(**bad_kwargs)  # type: ignore[arg-type]



