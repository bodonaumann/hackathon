"""TDD parity and integration tests for InMemoryEventStore & PostgresStore."""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import psycopg
import pytest

from hackathon.live_contracts import (
    AlertCaseEvent,
    BpmnStateEvent,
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
