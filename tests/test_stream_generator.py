from __future__ import annotations

import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from hackathon.live_contracts import ALLOWED_SCENARIOS, TxnEvent
from hackathon.store.memory_store import InMemoryEventStore
from hackathon.stream import (
    MAX_RATE_PER_SEC,
    CallableSink,
    HttpIngestSink,
    LiveEventGenerator,
    validate_rate,
)
from hackathon.stream.generator import main as generator_main

START_TS_MS = 1_780_000_000_000  # 2026-05-28T13:46:40Z


def test_live_generator_determinism() -> None:
    g1 = LiveEventGenerator(seed=42, scenario="baseline", start_ts_ms=START_TS_MS)
    g2 = LiveEventGenerator(seed=42, scenario="baseline", start_ts_ms=START_TS_MS)
    g3 = LiveEventGenerator(seed=99, scenario="baseline", start_ts_ms=START_TS_MS)

    b1 = g1.next_batch(40)
    b2 = g2.next_batch(40)
    b3 = g3.next_batch(40)

    assert len(b1) == 40
    assert [e.event_id for e in b1] == [e.event_id for e in b2]
    assert [e.amount_chf for e in b1] == [e.amount_chf for e in b2]
    assert [e.ts_ms for e in b1] == [e.ts_ms for e in b2]
    assert b1 == b2
    assert [e.event_id for e in b1] != [e.event_id for e in b3]
    assert [e.amount_chf for e in b1] != [e.amount_chf for e in b3]

    # Every event must satisfy frozen TxnEvent round-trip contract
    for ev in b1:
        assert TxnEvent.from_dict(ev.to_dict()) == ev


def test_scenario_switch_increases_stress_and_keeps_monotonic_timestamps() -> None:
    gen = LiveEventGenerator(seed=2026, scenario="baseline", rate_per_sec=4.0, start_ts_ms=START_TS_MS)

    baseline_events = gen.next_batch(400)
    assert len(baseline_events) == 400
    assert all(ev.scenario == "baseline" for ev in baseline_events)

    last_baseline_ts = baseline_events[-1].ts_ms
    baseline_stress_rate = sum(ev.is_stress for ev in baseline_events) / len(baseline_events)

    switched = gen.switch_scenario("recession-stress")
    assert switched == "recession-stress"
    assert gen.scenario == "recession-stress"

    stress_events = gen.next_batch(400)
    assert len(stress_events) == 400
    assert all(ev.scenario == "recession-stress" for ev in stress_events)

    recession_stress_rate = sum(ev.is_stress for ev in stress_events) / len(stress_events)
    assert recession_stress_rate > baseline_stress_rate + 0.05, (
        f"Expected stress rate to rise on recession-stress: "
        f"baseline={baseline_stress_rate:.3f}, recession={recession_stress_rate:.3f}"
    )

    all_events = baseline_events + stress_events
    timestamps = [ev.ts_ms for ev in all_events]
    assert stress_events[0].ts_ms > last_baseline_ts
    assert all(timestamps[i] > timestamps[i - 1] for i in range(1, len(timestamps)))
    assert len({ev.event_id for ev in all_events}) == len(all_events)

    # Invalid scenario rejected without corrupting current scenario
    with pytest.raises(ValueError):
        gen.switch_scenario("not-a-real-scenario")
    assert gen.scenario == "recession-stress"


def test_all_scenarios_profile_differentiation() -> None:
    base_events = LiveEventGenerator(seed=77, scenario="baseline", start_ts_ms=START_TS_MS).next_batch(300)
    aff_events = LiveEventGenerator(seed=77, scenario="affluent-fx-skew", start_ts_ms=START_TS_MS).next_batch(300)
    dirty_events = LiveEventGenerator(seed=77, scenario="prod-dirty-noise", start_ts_ms=START_TS_MS).next_batch(400)
    drift_events = LiveEventGenerator(seed=77, scenario="abrupt-drift", start_ts_ms=START_TS_MS).next_batch(200)

    assert len(base_events) == 300
    assert len(aff_events) == 300
    assert len(dirty_events) == 400
    assert len(drift_events) == 200

    base_fx = sum(e.is_fx for e in base_events) / len(base_events)
    aff_fx = sum(e.is_fx for e in aff_events) / len(aff_events)
    assert aff_fx > base_fx + 0.08

    base_mean = sum(e.amount_chf for e in base_events) / len(base_events)
    aff_mean = sum(e.amount_chf for e in aff_events) / len(aff_events)
    assert aff_mean > base_mean * 1.4

    assert any(e.mcc_group == "UNKNOWN" or e.txn_role == "unknown" for e in dirty_events)
    assert all(e.scenario in ALLOWED_SCENARIOS for e in drift_events)


def test_rate_validation_and_clamping() -> None:
    assert MAX_RATE_PER_SEC == 25.0
    assert validate_rate(2.0) == 2.0
    assert validate_rate(25.0) == 25.0
    assert validate_rate(50.0) == 25.0
    assert validate_rate(1000.0) == 25.0

    gen = LiveEventGenerator(seed=1, rate_per_sec=120.0, start_ts_ms=START_TS_MS)
    assert gen.rate_per_sec == 25.0
    assert gen.set_rate(99.0) == 25.0
    assert gen.rate_per_sec == 25.0
    assert gen.set_rate(5.5) == 5.5
    assert gen.rate_per_sec == 5.5

    for bad in (0, 0.0, -1.0, -0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            validate_rate(bad)
        with pytest.raises(ValueError):
            LiveEventGenerator(seed=1, rate_per_sec=bad, start_ts_ms=START_TS_MS)
        with pytest.raises(ValueError):
            gen.set_rate(bad)

    with pytest.raises(TypeError):
        validate_rate(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        LiveEventGenerator(seed=1, rate_per_sec=True, start_ts_ms=START_TS_MS)  # type: ignore[arg-type]


def test_backfill_batching_multimonth_coverage_and_idempotency() -> None:
    end_ts_ms = 1_795_132_800_000  # 2026-11-20T00:00:00Z
    gen = LiveEventGenerator(seed=2026, scenario="baseline", start_ts_ms=end_ts_ms)
    store = InMemoryEventStore()
    calls: list[tuple[int, bool]] = []

    def ingest_cb(events: list[TxnEvent], *, broadcast: bool = True) -> Any:
        calls.append((len(events), broadcast))
        return store.ingest_batch(events, notify=broadcast)

    sink = CallableSink(ingest_cb)
    summary = gen.run_backfill(sink, months=6, accounts=20, end_ts_ms=end_ts_ms, batch_size=120)

    assert summary["batches"] >= 2
    assert summary["events"] > 200
    assert summary["accepted"] == summary["events"]
    assert summary["deduped"] == 0
    assert summary["watermark_seq_id"] == summary["accepted"]

    assert len(calls) == summary["batches"]
    assert all(size <= 120 for size, _ in calls)
    assert all(broadcast is False for _, broadcast in calls)

    # Query multi-month 1d and cycle rollups directly from store
    from_ms = end_ts_ms - (220 * 86_400_000)
    daily = store.query_series(from_ms, end_ts_ms, "1d", max_points=500)
    cycles = store.query_series(from_ms, end_ts_ms, "cycle", max_points=500)
    assert len(daily.points) >= 60
    assert len(cycles.points) >= 5
    assert all(p.t <= end_ts_ms for p in daily.points)

    # Replay same backfill -> 100% deterministic IDs, all deduped
    replay = gen.run_backfill(sink, months=6, accounts=20, end_ts_ms=end_ts_ms, batch_size=120)
    assert replay["events"] == summary["events"]
    assert replay["accepted"] == 0
    assert replay["deduped"] == summary["events"]


def test_run_live_callable_sink_and_stop_event() -> None:
    gen = LiveEventGenerator(seed=7, scenario="baseline", rate_per_sec=25.0, start_ts_ms=START_TS_MS)
    dispatched: list[tuple[list[TxnEvent], bool]] = []

    def cb(events: list[TxnEvent], *, broadcast: bool = True) -> dict[str, int]:
        dispatched.append((list(events), broadcast))
        return {"accepted": len(events), "deduped": 0, "watermark_seq_id": len(dispatched) * len(events)}

    summary = gen.run_live(CallableSink(cb), batch_size=2, max_batches=3)
    assert summary["batches"] == 3
    assert summary["events"] == 6
    assert summary["accepted"] == 6
    assert len(dispatched) == 3
    assert all(b is True and len(evs) == 2 for evs, b in dispatched)

    # Stop event already set -> zero batches emitted
    stop = threading.Event()
    stop.set()
    stopped = gen.run_live(CallableSink(cb), batch_size=1, max_batches=5, stop_event=stop)
    assert stopped["batches"] == 0
    assert stopped["events"] == 0


class _StubIngestState:
    def __init__(self, fail_statuses: list[int] | None = None) -> None:
        self.fail_statuses = list(fail_statuses or [])
        self.requests: list[dict[str, Any]] = []
        self.watermark = 0


def _start_stub_server(state: _StubIngestState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            state.requests.append(
                {
                    "path": parsed.path,
                    "query": qs,
                    "token": self.headers.get("X-Ingest-Token"),
                    "body": body,
                }
            )
            if state.fail_statuses:
                code = state.fail_statuses.pop(0)
                self.send_response(code)
                self.end_headers()
                self.wfile.write(b'{"error":"transient"}')
                return

            n_events = len(body.get("events", []))
            state.watermark += n_events
            resp = json.dumps(
                {"accepted": n_events, "deduped": 1, "watermark_seq_id": state.watermark}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def test_http_ingest_sink_headers_payload_broadcast_and_retry_503() -> None:
    state = _StubIngestState(fail_statuses=[503])
    server, base_url = _start_stub_server(state)
    try:
        gen = LiveEventGenerator(seed=11, scenario="baseline", start_ts_ms=START_TS_MS)
        events = gen.next_batch(2)
        assert len(events) == 2

        sink = HttpIngestSink(base_url, token="secret-tok", timeout_s=5.0, max_retries=3, backoff_s=0.01)
        res = sink.send(events, broadcast=True)

        assert res == {"accepted": 2, "deduped": 1, "watermark_seq_id": 2}
        assert len(state.requests) == 2  # 1 initial 503 + 1 retry 200
        req = state.requests[-1]
        assert req["path"] == "/api/ingest/events"
        assert req["query"] == {"broadcast": ["true"]}
        assert req["token"] == "secret-tok"
        assert req["body"] == {"events": [e.to_dict() for e in events]}

        # broadcast=False query param
        res2 = sink.send(events[:1], broadcast=False)
        assert res2 == {"accepted": 1, "deduped": 1, "watermark_seq_id": 3}
        assert state.requests[-1]["query"] == {"broadcast": ["false"]}

        # 4xx client error must NOT retry
        state.fail_statuses = [401]
        before = len(state.requests)
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            sink.send(events[:1], broadcast=True)
        assert exc_info.value.code == 401
        assert len(state.requests) == before + 1

        # Exhausted 5xx retries raise HTTPError after max_retries + 1 attempts
        state.fail_statuses = [503, 503]
        sink_retry1 = HttpIngestSink(base_url, token="secret-tok", max_retries=1, backoff_s=0.005)
        before_exhaust = len(state.requests)
        with pytest.raises(urllib.error.HTTPError) as exc_503:
            sink_retry1.send(events[:1], broadcast=True)
        assert exc_503.value.code == 503
        assert len(state.requests) == before_exhaust + 2

        # Empty batch skips HTTP call
        before_empty = len(state.requests)
        assert sink.send([], broadcast=True) == {"accepted": 0, "deduped": 0, "watermark_seq_id": 0}
        assert len(state.requests) == before_empty
    finally:
        server.shutdown()
        server.server_close()


def test_backfill_early_month_end_ts_never_exceeds_end_ts_ms() -> None:
    # 2026-06-03T00:00:00Z (day 3 < preferred_cycle_day 8..18)
    early_end_ms = 1_780_444_800_000
    gen = LiveEventGenerator(seed=19, scenario="baseline", start_ts_ms=early_end_ms)
    batches = list(gen.generate_backfill(months=4, accounts=8, end_ts_ms=early_end_ms, batch_size=200))
    all_events = [ev for batch in batches for ev in batch]
    assert len(all_events) > 50
    assert all(ev.ts_ms <= early_end_ms for ev in all_events)
    assert all(all_events[i].ts_ms >= all_events[i - 1].ts_ms for i in range(1, len(all_events)))



def test_cli_backfill_and_live_modes() -> None:
    state = _StubIngestState()
    server, base_url = _start_stub_server(state)
    try:
        rc_bf = generator_main(
            [
                "--mode",
                "backfill",
                "--base-url",
                base_url,
                "--token",
                "cli-tok",
                "--scenario",
                "baseline",
                "--months",
                "2",
                "--accounts",
                "6",
                "--seed",
                "13",
            ]
        )
        assert rc_bf == 0
        bf_reqs = list(state.requests)
        assert len(bf_reqs) >= 1
        assert all(r["query"] == {"broadcast": ["false"]} for r in bf_reqs)
        assert all(r["token"] == "cli-tok" for r in bf_reqs)

        state.requests.clear()
        rc_live = generator_main(
            [
                "--mode",
                "live",
                "--base-url",
                base_url,
                "--token",
                "cli-tok",
                "--scenario",
                "recession-stress",
                "--rate",
                "25",
                "--accounts",
                "10",
                "--seed",
                "13",
                "--max-batches",
                "2",
            ]
        )
        assert rc_live == 0
        assert len(state.requests) == 2
        assert all(r["query"] == {"broadcast": ["true"]} for r in state.requests)
        assert all(
            ev["scenario"] == "recession-stress"
            for r in state.requests
            for ev in r["body"]["events"]
        )
    finally:
        server.shutdown()
        server.server_close()
