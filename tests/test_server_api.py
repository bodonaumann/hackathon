"""TDD tests for Issue #8: Starlette API, Flowable callbacks, /api/series & PG LISTEN/NOTIFY SSE hub."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from hackathon.live_contracts import (
    ALLOWED_RESOLUTIONS,
    BUCKET_MS_MAP,
    MAX_SERIES_POINTS,
    AlertCaseEvent,
    IngestResult,
    PortfolioSnapshotEvent,
    TxnEvent,
)
from hackathon.server import (
    LiveRuntime,
    ServerConfig,
    SseHub,
    create_app,
)
from hackathon.store import InMemoryEventStore
from hackathon.workflow import FlowableClient

INGEST_SECRET = "test-ingest-secret-0123"
ADMIN_SECRET = "test-admin-secret-4567"
BPMN_SECRET = "test-bpmn-secret-89ab"
BASE_TS_MS = 1_781_524_800_000


def _make_event(
    idx: int,
    *,
    ts_ms: int | None = None,
    scenario: str = "baseline",
    account_id: str | None = None,
    mcc_group: str = "10",
    amount_chf: float = 75.0,
    is_fx: bool = False,
    is_stress: bool = False,
    txn_role: str = "organic_spend",
) -> TxnEvent:
    return TxnEvent(
        event_id=f"evt-{scenario}-{idx:06d}",
        ts_ms=BASE_TS_MS + idx * 1000 if ts_ms is None else ts_ms,
        event_type="cleared_txn",
        scenario=scenario,
        account_id=account_id or f"ACC-{(idx % 12) + 1:06d}",
        txn_role=txn_role,
        mcc_group=mcc_group,
        amount_chf=amount_chf,
        signed_chf=amount_chf if txn_role != "payment" else -amount_chf,
        is_fx=is_fx,
        is_stress=is_stress,
        payload={
            "txn_type_code": "1010" if is_stress else "1030",
            "mcc": "5411" if mcc_group == "10" else "4511",
            "credit_limit_amt": 5000.0,
            "fixed_payment_code": "FULL",
        },
    )


def _make_config(**overrides: Any) -> ServerConfig:
    defaults: dict[str, Any] = {
        "ingest_token": INGEST_SECRET,
        "admin_token": ADMIN_SECRET,
        "internal_bpmn_token": BPMN_SECRET,
        "max_sse_clients": 10,
        "sse_queue_size": 32,
        "sse_replay_cap": 2000,
        "sse_keepalive_s": 5.0,
        "demo_generator_enabled": False,
        "monitor_interval_s": 0.0,
        "retention_interval_s": 0.0,
        "scorer_debounce_s": 0.0,
    }
    defaults.update(overrides)
    return ServerConfig(**defaults)


@asynccontextmanager
async def _open_asgi_sse(
    app: Any,
    path: str,
    *,
    headers: dict[str, str] | None = None,
) -> AsyncIterator[tuple[int, dict[str, str], AsyncIterator[str]]]:
    """Invoke Starlette ASGI app directly so infinite SSE streams yield chunks live."""
    path_only, _, query_str = path.partition("?")
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path_only,
        "raw_path": path_only.encode("ascii"),
        "query_string": query_str.encode("ascii"),
        "headers": raw_headers,
        "server": ("test", 80),
        "client": ("127.0.0.1", 12345),
    }

    started = asyncio.Event()
    disconnected = asyncio.Event()
    status_holder: list[int] = [0]
    headers_holder: dict[str, str] = {}
    chunk_q: asyncio.Queue[str | None] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        mtype = message["type"]
        if mtype == "http.response.start":
            status_holder[0] = int(message["status"])
            for hk, hv in message.get("headers", []):
                headers_holder[hk.decode("latin-1").lower()] = hv.decode("latin-1")
            started.set()
        elif mtype == "http.response.body":
            body = message.get("body", b"")
            if body:
                await chunk_q.put(body.decode("utf-8"))
            if not message.get("more_body", False):
                await chunk_q.put(None)

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(started.wait(), timeout=2.0)

    async def line_iter() -> AsyncIterator[str]:
        buf = ""
        while True:
            chunk = await chunk_q.get()
            if chunk is None:
                if buf:
                    yield buf
                return
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                yield line.rstrip("\r")

    try:
        yield status_holder[0], headers_holder, line_iter()
    finally:
        disconnected.set()
        try:
            await asyncio.wait_for(task, timeout=1.0)
        except (TimeoutError, asyncio.CancelledError):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass


@asynccontextmanager
async def _running_client(
    *,
    config: ServerConfig | None = None,
    store: InMemoryEventStore | None = None,
    flowable: FlowableClient | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, LiveRuntime]]:
    cfg = config if config is not None else _make_config()
    st = store if store is not None else InMemoryEventStore()
    rt = LiveRuntime(config=cfg, store=st, flowable=flowable)
    app = create_app(rt)
    rt._test_app = app  # type: ignore[attr-defined]
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, rt


async def _read_sse_events(
    line_iter: AsyncIterator[str],
    count: int,
    *,
    timeout_s: float = 3.0,
) -> list[dict[str, Any]]:
    """Read ``count`` SSE frames (including comment keepalives if requested via event=':')."""
    frames: list[dict[str, Any]] = []
    cur_id: str | None = None
    cur_event: str | None = None
    cur_data: list[str] = []

    async def _collect() -> None:
        nonlocal cur_id, cur_event, cur_data
        async for line in line_iter:
            if line == "":
                if cur_event is not None or cur_data:
                    raw_data = "\n".join(cur_data)
                    parsed = json.loads(raw_data) if raw_data else {}
                    frames.append({"id": cur_id, "event": cur_event, "data": parsed})
                    cur_id = None
                    cur_event = None
                    cur_data = []
                    if len(frames) >= count:
                        return
                continue
            if line.startswith(":"):
                continue
            if line.startswith("id:"):
                cur_id = line[3:].strip()
            elif line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                cur_data.append(line[5:].strip())

    await asyncio.wait_for(_collect(), timeout=timeout_s)
    return frames


# ---------------------------------------------------------------------------
# 1. Health & Snapshot Endpoints
# ---------------------------------------------------------------------------


def test_health_and_snapshot_endpoints() -> None:
    async def _run() -> None:
        async with _running_client() as (client, rt):
            resp = await client.get("/api/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["db"] == "ok"
            assert body["flowable"] == "disabled"
            assert body["scenario"] == "baseline"
            assert body["sse_clients"] == 0
            assert isinstance(body["server_ts_ms"], int) and body["server_ts_ms"] > 0

            # Seed snapshot + alert + event and verify /api/snapshot
            snap = PortfolioSnapshotEvent(
                snapshot_id="snap-test-1",
                seq_id=2,
                ts_ms=BASE_TS_MS + 5000,
                scenario="baseline",
                window_txns=2,
                segment_counts={"DINING_EVERYDAY": 2},
                axis_counts={"payment_class": {"TRANSACTOR": 2}},
                jsd_vs_baseline=0.01,
                statement_math_ok_rate=1.0,
                hidden_risk_count=0,
                emerging_stress_count=0,
            )
            alert = AlertCaseEvent(
                case_id="case-test-1",
                ts_ms=BASE_TS_MS + 5000,
                account_id="ACC-000001",
                alert_type="HIDDEN_RISK",
                severity="HIGH",
                recommended_action="Credit Limit & Direct-Debit Review",
                drivers=["pay_ratio(-2.1σ)"],
            )
            rt.store.save_snapshot(snap)
            rt.store.save_alerts([alert])

            sresp = await client.get("/api/snapshot")
            assert sresp.status_code == 200
            sbody = sresp.json()
            assert sbody["snapshot"]["snapshot_id"] == "snap-test-1"
            assert len(sbody["alerts"]) == 1
            assert sbody["alerts"][0]["case_id"] == "case-test-1"
            assert isinstance(sbody["bpmn_trace"], list)
            assert sbody["watermark_seq_id"] == 0
            assert sbody["scenario"] == "baseline"
            assert isinstance(sbody["server_ts_ms"], int)

            # DB health failure -> 503
            rt.store.close()
            h_fail = await client.get("/api/health")
            assert h_fail.status_code == 503
            assert h_fail.json()["db"] == "error"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Transactional Commit-Before-Notify & Ingest (JSON + NDJSON)
# ---------------------------------------------------------------------------


class _RollbackStore(InMemoryEventStore):
    """Store double that simulates a DB rollback on ingest_batch."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next = False

    def ingest_batch(self, events: Sequence[TxnEvent], notify: bool = True) -> IngestResult:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("simulated DB transaction rollback")
        return super().ingest_batch(events, notify=notify)


def test_transactional_commit_before_notify_and_ndjson_ingest() -> None:
    async def _run() -> None:
        rb_store = _RollbackStore()
        async with _running_client(store=rb_store) as (client, rt):
            sub = rt.sse_hub.register(dim="ALL")
            assert sub is not None
            try:
                stream_gen = rt.sse_hub.stream(sub)
                # First frame must be hello
                hello_raw = await asyncio.wait_for(stream_gen.__anext__(), timeout=2.0)
                assert "event: hello" in hello_raw

                # 1) Invalid event batch -> 400 and ZERO SSE notifications
                bad_resp = await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [{"event_id": "", "ts_ms": -1}]},
                )
                assert bad_resp.status_code == 400

                # 2) Rolled-back transaction -> 500 and ZERO SSE notifications
                rb_store.fail_next = True
                try:
                    fail_resp = await client.post(
                        "/api/ingest/events",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [_make_event(99).to_dict()]},
                    )
                    assert fail_resp.status_code >= 500
                except RuntimeError:
                    # Starlette propagates unhandled exception in ASGI transport when debug=False
                    pass

                # Ensure nothing leaked onto the subscriber queue
                await asyncio.sleep(0.05)
                assert sub.queue.empty()

                # 3) Committed JSON ingest -> exact seq_id delivered via listener hub
                ev1 = _make_event(1)
                ev2 = _make_event(2)
                ok_resp = await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [ev1.to_dict(), ev2.to_dict()]},
                )
                assert ok_resp.status_code == 200
                ok_body = ok_resp.json()
                assert ok_body == {"accepted": 2, "deduped": 0, "watermark_seq_id": 2}

                frame1 = await asyncio.wait_for(stream_gen.__anext__(), timeout=2.0)
                frame2 = await asyncio.wait_for(stream_gen.__anext__(), timeout=2.0)
                assert "id: 1\nevent: tick\n" in frame1
                assert ev1.event_id in frame1
                assert "id: 2\nevent: tick\n" in frame2
                assert ev2.event_id in frame2

                # 4) NDJSON ingest with broadcast=false commits without SSE notify
                ev3 = _make_event(3)
                ev4 = _make_event(4)
                ndjson_body = "\n".join(
                    [json.dumps(ev3.to_dict()), json.dumps(ev4.to_dict())]
                )
                nd_resp = await client.post(
                    "/api/ingest/events?broadcast=false",
                    headers={
                        "X-Ingest-Token": INGEST_SECRET,
                        "Content-Type": "application/x-ndjson",
                    },
                    content=ndjson_body.encode("utf-8"),
                )
                assert nd_resp.status_code == 200
                assert nd_resp.json() == {"accepted": 2, "deduped": 0, "watermark_seq_id": 4}
                await asyncio.sleep(0.05)
                assert sub.queue.empty()

                await stream_gen.aclose()
            finally:
                rt.sse_hub.unregister(sub)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Last-Event-ID Gapless Resume, Dim Filter, Keepalive & Resync
# ---------------------------------------------------------------------------


def test_last_event_id_resume_gapless_no_duplicates_and_resync_on_gap_exceeded() -> None:
    async def _run() -> None:
        cfg = _make_config(sse_replay_cap=5, sse_keepalive_s=0.15)
        async with _running_client(config=cfg) as (client, rt):
            # Ingest 5 events (seq 1..5) without broadcast
            evs = [
                _make_event(i, mcc_group="50" if i % 2 == 0 else "10")
                for i in range(1, 6)
            ]
            rt.ingest_events(evs, broadcast=False)
            assert rt.store.current_watermark() == 5

            app = rt._test_app  # type: ignore[attr-defined]

            # Reconnect with Last-Event-ID: 2 -> must receive hello + seq 3, 4, 5 + live seq 6
            async with _open_asgi_sse(
                app,
                "/api/stream?dim=ALL",
                headers={"Last-Event-ID": "2"},
            ) as (status, hdrs, lines):
                assert status == 200
                assert hdrs["content-type"].startswith("text/event-stream")
                assert hdrs["cache-control"] == "no-cache, no-transform"
                assert hdrs["x-accel-buffering"] == "no"

                first_four = await _read_sse_events(lines, 4)
                assert first_four[0]["event"] == "hello"
                assert first_four[0]["data"]["watermark_seq_id"] == 5
                replayed_ids = [int(f["id"]) for f in first_four[1:]]
                assert replayed_ids == [3, 4, 5]

                # Now ingest live event 6 (and duplicate event 5) -> only seq 6 arrives, zero dupes
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [evs[4].to_dict(), _make_event(6).to_dict()]},
                )
                live_frames = await _read_sse_events(lines, 1)
                assert live_frames[0]["event"] == "tick"
                assert live_frames[0]["id"] == "6"
                assert live_frames[0]["data"]["seq_id"] == 6

            # Dim filter test: watermark=6, replay_cap=5 -> last_event_id=1 replays 5 events
            # (seq 2..6), filtering dim=mcc:50 to exact seq [2, 4] (since seq 6 has mcc_group='10')
            async with _open_asgi_sse(app, "/api/stream?dim=mcc:50&last_event_id=1") as (
                status,
                _hdrs,
                lines,
            ):
                assert status == 200
                dim_frames = await _read_sse_events(lines, 3)
                assert dim_frames[0]["event"] == "hello"
                assert [int(f["id"]) for f in dim_frames[1:]] == [2, 4]
                assert all(f["data"]["event"]["mcc_group"] == "50" for f in dim_frames[1:])

            # Gap exceeded (> replay_cap=5): ingest 6 more events (watermark=12), resume from 1
            more = [_make_event(i) for i in range(7, 13)]
            rt.ingest_events(more, broadcast=False)
            assert rt.store.current_watermark() == 12

            async with _open_asgi_sse(
                app,
                "/api/stream",
                headers={"Last-Event-ID": "1"},
            ) as (status, _hdrs, lines):
                assert status == 200
                gap_frames = await _read_sse_events(lines, 2)
                assert gap_frames[0]["event"] == "hello"
                assert gap_frames[1]["event"] == "resync"
                assert gap_frames[1]["data"]["reason"] == "gap_exceeded"
                assert gap_frames[1]["data"]["watermark_seq_id"] == 12

    asyncio.run(_run())


def test_sse_keepalive_emitted_when_idle() -> None:
    async def _run() -> None:
        store = InMemoryEventStore()
        hub = SseHub(store, keepalive_s=0.05)
        await hub.start()
        sub = hub.register("ALL")
        assert sub is not None
        try:
            gen = hub.stream(sub)
            hello = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            assert "event: hello" in hello
            ka = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            assert ka == ": keepalive\n\n"
            await gen.aclose()
        finally:
            await hub.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Backpressure & MAX_SSE_CLIENTS Cap
# ---------------------------------------------------------------------------


def test_sse_max_clients_503_and_slow_client_drop_without_blocking() -> None:
    async def _run() -> None:
        cfg = _make_config(max_sse_clients=2, sse_queue_size=3, sse_keepalive_s=5.0)
        async with _running_client(config=cfg) as (client, rt):
            # Register 2 subscribers directly on hub to occupy capacity
            slow_sub = rt.sse_hub.register(dim="ALL")
            fast_sub = rt.sse_hub.register(dim="ALL")
            assert slow_sub is not None and fast_sub is not None
            assert rt.sse_hub.client_count == 2

            # 3rd client via HTTP GET /api/stream MUST get 503 + Retry-After: 5
            over_resp = await client.get("/api/stream")
            assert over_resp.status_code == 503
            assert over_resp.headers.get("retry-after") == "5"

            # Start both streams, drain hello on both
            slow_gen = rt.sse_hub.stream(slow_sub)
            fast_gen = rt.sse_hub.stream(fast_sub)
            assert "event: hello" in await asyncio.wait_for(slow_gen.__anext__(), timeout=1.0)
            assert "event: hello" in await asyncio.wait_for(fast_gen.__anext__(), timeout=1.0)

            # Burst 6 events (> sse_queue_size=3) while ONLY draining fast_gen
            async def _drain_fast(n: int) -> list[str]:
                out: list[str] = []
                for _ in range(n):
                    out.append(await asyncio.wait_for(fast_gen.__anext__(), timeout=2.0))
                return out

            fast_task = asyncio.create_task(_drain_fast(6))
            for i in range(1, 7):
                rt.ingest_events([_make_event(i)], broadcast=True)
                await asyncio.sleep(0.01)

            fast_frames = await fast_task
            assert len(fast_frames) == 6
            assert all("event: tick" in f for f in fast_frames)

            # Slow client must have been marked dropped and receive resync(slow_client) then stop
            slow_chunks: list[str] = []
            async for chunk in slow_gen:
                slow_chunks.append(chunk)
            assert any("event: resync" in c and '"slow_client"' in c for c in slow_chunks)

            await fast_gen.aclose()
            assert rt.sse_hub.client_count == 0

            # Capacity is now freed -> new client succeeds
            re_sub = rt.sse_hub.register(dim="ALL")
            assert re_sub is not None
            rt.sse_hub.unregister(re_sub)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Flowable /internal/bpmn/* Callbacks, Persistence & SSE Broadcast
# ---------------------------------------------------------------------------


def test_internal_bpmn_auth_all_5_handlers_persist_and_broadcast_sse() -> None:
    async def _run() -> None:
        async with _running_client() as (client, rt):
            # Missing token -> 401
            r_401 = await client.post("/internal/bpmn/gather", json={"processInstanceId": "run-1"})
            assert r_401.status_code == 401
            # Bad token -> 403
            r_403 = await client.post(
                "/internal/bpmn/gather",
                headers={"X-Internal-Bpmn-Token": "wrong"},
                json={"processInstanceId": "run-1"},
            )
            assert r_403.status_code == 403

            # Seed realistic multi-account events so reclassify has non-empty portfolio
            seed_evs = [
                _make_event(
                    i,
                    ts_ms=BASE_TS_MS + i * 60_000,
                    account_id=f"ACC-{(i % 8) + 1:06d}",
                    is_stress=(i % 4 == 0),
                    amount_chf=100.0 + (i % 5) * 40.0,
                )
                for i in range(1, 41)
            ]
            rt.ingest_events(seed_evs, broadcast=False)

            # Attach SSE subscriber to observe live bpmn_state, model_snapshot & alert frames
            sub = rt.sse_hub.register(dim="ALL")
            assert sub is not None
            gen = rt.sse_hub.stream(sub)
            assert "event: hello" in await asyncio.wait_for(gen.__anext__(), timeout=1.0)

            headers = {"X-Internal-Bpmn-Token": BPMN_SECRET}
            ctx = {"processInstanceId": "pi-flowable-42", "scenario": "baseline", "trigger": "timer"}

            # 1) gather
            g_resp = await client.post("/internal/bpmn/gather", headers=headers, json=ctx)
            assert g_resp.status_code == 200
            assert "watermarkSeqId" in g_resp.json()

            # 2) validate_drift
            v_resp = await client.post("/internal/bpmn/validate_drift", headers=headers, json=ctx)
            assert v_resp.status_code == 200
            v_body = v_resp.json()
            assert isinstance(v_body["driftSpike"], bool)
            assert isinstance(v_body["jsdValue"], float)
            assert isinstance(v_body["statementMathOkRate"], float)

            # 3) reclassify
            rc_resp = await client.post("/internal/bpmn/reclassify", headers=headers, json=ctx)
            assert rc_resp.status_code == 200
            rc_body = rc_resp.json()
            assert isinstance(rc_body["newAlertCount"], int)
            assert rc_body["snapshotId"] != ""

            # 4) publish_snapshot
            p_resp = await client.post("/internal/bpmn/publish_snapshot", headers=headers, json=ctx)
            assert p_resp.status_code == 200
            assert p_resp.json()["published"] is True

            # 5) triage_alerts (supply an alert case to verify deterministic banking triage + broadcast)
            t_resp = await client.post(
                "/internal/bpmn/triage_alerts",
                headers=headers,
                json={
                    **ctx,
                    "alerts": [
                        {
                            "case_id": "case-bpmn-99",
                            "ts_ms": BASE_TS_MS + 90_000,
                            "account_id": "ACC-000001",
                            "alert_type": "HIDDEN_RISK",
                            "severity": "HIGH",
                            "drivers": ["pay_ratio(-2.5σ)"],
                        }
                    ],
                },
            )
            assert t_resp.status_code == 200
            t_body = t_resp.json()
            assert t_body["triagedCount"] >= 1
            assert "Credit Limit & Direct-Debit Review" in t_body["actions"]

            # Verify BpmnStateEvent records persisted to EventStore
            persisted = rt.store.recent_bpmn_events(limit=50)
            persisted_tasks = {(e.task_id, e.status) for e in persisted if e.run_id == "pi-flowable-42"}
            assert ("gather_window", "COMPLETED") in persisted_tasks
            assert ("validate_and_drift", "COMPLETED") in persisted_tasks
            assert ("reclassify_portfolio", "COMPLETED") in persisted_tasks
            assert ("publish_snapshot", "COMPLETED") in persisted_tasks
            assert ("triage_alerts", "COMPLETED") in persisted_tasks
            assert ("alert_or_drift_gate", "GATEWAY_TAKEN") in persisted_tasks

            # Verify live SSE frames include bpmn_state, model_snapshot, and alert
            observed_events: set[str] = set()
            for _ in range(30):
                try:
                    chunk = await asyncio.wait_for(gen.__anext__(), timeout=0.25)
                except TimeoutError:
                    break
                for line in chunk.splitlines():
                    if line.startswith("event:"):
                        observed_events.add(line.split(":", 1)[1].strip())
            assert {"bpmn_state", "model_snapshot", "alert"}.issubset(observed_events)

            await gen.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Input Validation, Auth Fail-Closed, Body Cap & Control Plane
# ---------------------------------------------------------------------------


def test_input_validation_auth_body_cap_and_control_endpoints() -> None:
    async def _run() -> None:
        # Part A: ADMIN_TOKEN unset -> /api/control/* disabled (403)
        cfg_no_admin = _make_config(admin_token="", ingest_token="")
        async with _running_client(config=cfg_no_admin) as (client, _rt):
            r_ctrl = await client.post(
                "/api/control/scenario",
                headers={"X-Admin-Token": "anything"},
                json={"scenario": "recession-stress"},
            )
            assert r_ctrl.status_code == 403
            r_trig = await client.post("/api/control/bpmn/trigger", json={})
            assert r_trig.status_code == 403
            r_ing = await client.post(
                "/api/ingest/events",
                headers={"X-Ingest-Token": "anything"},
                json={"events": []},
            )
            assert r_ing.status_code == 403

        # Part B: Full auth + validation with mock Flowable client
        flowable_calls: list[dict[str, Any]] = []

        def _flowable_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/service/management/engine"):
                return httpx.Response(200, json={"name": "default"})
            if path.endswith("/service/repository/deployments"):
                flowable_calls.append({"op": "deploy"})
                return httpx.Response(201, json={"id": "dep-1"})
            if path.endswith("/service/runtime/process-instances"):
                flowable_calls.append({"op": "start", "body": json.loads(request.content)})
                return httpx.Response(201, json={"id": "pi-mock-777"})
            return httpx.Response(404)

        mock_flowable = FlowableClient(
            "http://flowable.local:8080/flowable-rest",
            transport=httpx.MockTransport(_flowable_handler),
        )

        async with _running_client(flowable=mock_flowable) as (client, rt):
            # Health reports flowable=ok
            h = await client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["flowable"] == "ok"
            assert any(c["op"] == "deploy" for c in flowable_calls)

            # Ingest auth: missing -> 401, bad -> 403
            assert (await client.post("/api/ingest/events", json={"events": []})).status_code == 401
            assert (
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": "wrong"},
                    json={"events": []},
                )
            ).status_code == 403

            # Control auth: missing -> 401, bad -> 403
            assert (
                await client.post("/api/control/scenario", json={"scenario": "recession-stress"})
            ).status_code == 401
            assert (
                await client.post(
                    "/api/control/scenario",
                    headers={"X-Admin-Token": "wrong"},
                    json={"scenario": "recession-stress"},
                )
            ).status_code == 403

            # Control body > 1024 bytes -> 413
            oversized = json.dumps({"scenario": "baseline", "pad": "x" * 1100}).encode("utf-8")
            assert len(oversized) > 1024
            r_413 = await client.post(
                "/api/control/scenario",
                headers={"X-Admin-Token": ADMIN_SECRET, "Content-Type": "application/json"},
                content=oversized,
            )
            assert r_413.status_code == 413

            # Control invalid scenario -> 400
            r_bad_sc = await client.post(
                "/api/control/scenario",
                headers={"X-Admin-Token": ADMIN_SECRET},
                json={"scenario": "not-a-real-scenario"},
            )
            assert r_bad_sc.status_code == 400

            # Control valid scenario -> 200 & updates generator + runtime
            r_ok_sc = await client.post(
                "/api/control/scenario",
                headers={"X-Admin-Token": ADMIN_SECRET},
                json={"scenario": "recession-stress"},
            )
            assert r_ok_sc.status_code == 200
            assert r_ok_sc.json()["scenario"] == "recession-stress"
            assert rt.scenario == "recession-stress"
            assert rt.generator.scenario == "recession-stress"

            # Control BPMN trigger -> invokes FlowableClient.start_process
            r_trig = await client.post(
                "/api/control/bpmn/trigger",
                headers={"X-Admin-Token": ADMIN_SECRET},
                json={"trigger": "admin_button"},
            )
            assert r_trig.status_code == 200
            t_body = r_trig.json()
            assert t_body["run_id"] == "pi-mock-777"
            assert t_body["mode"] == "flowable"
            assert any(c["op"] == "start" for c in flowable_calls)

            # /api/series input validation -> 400 on every bad input
            bad_queries = [
                "/api/series",  # missing from
                "/api/series?from=-5&to=1000",  # negative from
                "/api/series?from=2000&to=2000",  # from == to
                "/api/series?from=3000&to=2000",  # from > to
                "/api/series?from=1000&to=5000&bucket=99m",  # invalid bucket
                "/api/series?from=1000&to=5000&max_points=0",  # max_points <= 0
                "/api/series?from=1000&to=5000&max_points=abc",  # non-int max_points
                "/api/series?from=1000&to=5000&dim=mcc:10;DROP",  # bad dim chars
                "/api/series?from=1000&to=5000&dim=invalid:foo",  # unknown dim prefix
            ]
            for q in bad_queries:
                resp = await client.get(q)
                assert resp.status_code == 400, f"expected 400 for {q}, got {resp.status_code}"

        await mock_flowable.aclose()

        # Part C: Control BPMN trigger falls back cleanly when Flowable disabled
        async with _running_client(flowable=None) as (client, rt):
            r_local = await client.post(
                "/api/control/bpmn/trigger",
                headers={"X-Admin-Token": ADMIN_SECRET},
                json={"trigger": "manual"},
            )
            assert r_local.status_code == 200
            lbody = r_local.json()
            assert lbody["mode"] == "in_process"
            assert lbody["run_id"].startswith("local-")
            assert len(rt.store.recent_bpmn_events(limit=20)) >= 4

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. /api/series Multi-Resolution, Max Points Cap & Watermark
# ---------------------------------------------------------------------------


def test_series_all_resolutions_auto_and_watermark() -> None:
    async def _run() -> None:
        async with _running_client() as (client, rt):
            # Ingest 600 events spaced 1s apart (10 minutes) + 3 events across 3 months for cycle/1d
            evs: list[TxnEvent] = []
            for i in range(600):
                evs.append(
                    _make_event(
                        i,
                        ts_ms=BASE_TS_MS + i * 1000,
                        scenario="baseline" if i % 2 == 0 else "recession-stress",
                        mcc_group="10" if i % 3 == 0 else "50",
                    )
                )
            # Add events in earlier months (1d / cycle)
            day_ms = 86_400_000
            evs.append(_make_event(1000, ts_ms=BASE_TS_MS - 35 * day_ms))
            evs.append(_make_event(1001, ts_ms=BASE_TS_MS - 70 * day_ms))
            rt.ingest_events(evs, broadcast=False)
            expected_wm = rt.store.current_watermark()
            assert expected_wm == 602

            from_ms = BASE_TS_MS - 80 * day_ms
            to_ms = BASE_TS_MS + 700_000

            # Test every explicit resolution + max_points clamping to <= 500
            for res in ALLOWED_RESOLUTIONS:
                r = await client.get(
                    f"/api/series?from={from_ms}&to={to_ms}&bucket={res}&dim=ALL&max_points=999"
                )
                assert r.status_code == 200, res
                body = r.json()
                assert body["resolution"] == res
                assert body["bucket_ms"] == BUCKET_MS_MAP[res]
                assert body["watermark_seq_id"] == expected_wm
                assert isinstance(body["server_ts_ms"], int) and body["server_ts_ms"] > 0
                assert len(body["points"]) <= MAX_SERIES_POINTS
                assert len(body["points"]) >= 1
                if res == "1s":
                    assert len(body["points"]) == MAX_SERIES_POINTS
                    assert body["truncated"] is True

            # Test bucket=auto selects resolution based on span
            r_auto_1s = await client.get(
                f"/api/series?from={BASE_TS_MS}&to={BASE_TS_MS + 60_000}&bucket=auto"
            )
            assert r_auto_1s.status_code == 200
            assert r_auto_1s.json()["resolution"] == "1s"

            r_auto_10s = await client.get(
                f"/api/series?from={BASE_TS_MS}&to={BASE_TS_MS + 600_000}&bucket=auto"
            )
            assert r_auto_10s.status_code == 200
            assert r_auto_10s.json()["resolution"] == "10s"

            r_auto_1d = await client.get(
                f"/api/series?from={from_ms}&to={to_ms}&bucket=auto"
            )
            assert r_auto_1d.status_code == 200
            assert r_auto_1d.json()["resolution"] == "1d"

            # Test dim slicing
            r_dim = await client.get(
                f"/api/series?from={BASE_TS_MS}&to={to_ms}&bucket=1m&dim=scenario:recession-stress"
            )
            assert r_dim.status_code == 200
            assert sum(p["n"] for p in r_dim.json()["points"]) == 300

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. ServerConfig.from_env Parsing
# ---------------------------------------------------------------------------


def test_server_config_from_env() -> None:
    cfg = ServerConfig.from_env(
        {
            "DATABASE_URL": "postgresql://u:p@localhost:5432/db",
            "FLOWABLE_URL": "http://flowable:8080/flowable-rest",
            "FLOWABLE_USER": "admin",
            "FLOWABLE_PASSWORD": "secret",
            "API_INTERNAL_URL": "http://api:8000",
            "INGEST_TOKEN": "tok-in",
            "ADMIN_TOKEN": "tok-ad",
            "INTERNAL_BPMN_TOKEN": "tok-bp",
            "MAX_SSE_CLIENTS": "42",
            "DEMO_GENERATOR_ENABLED": "true",
            "DEMO_RATE_PER_SEC": "4.5",
            "DEMO_BACKFILL_MONTHS": "6",
            "DEMO_BACKFILL_ACCOUNTS": "50",
            "MONITOR_INTERVAL_S": "45",
            "RETENTION_INTERVAL_S": "1800",
            "INSPECTOR_PUBLIC_URL": "https://pi-hackathon.naumann.cloud",
            "PGADMIN_PUBLIC_URL": "https://pgadmin-hackathon.naumann.cloud",
        }
    )
    assert cfg.database_url == "postgresql://u:p@localhost:5432/db"
    assert cfg.flowable_url == "http://flowable:8080/flowable-rest"
    assert cfg.flowable_user == "admin"
    assert cfg.flowable_password == "secret"
    assert cfg.api_internal_url == "http://api:8000"
    assert cfg.ingest_token == "tok-in"
    assert cfg.admin_token == "tok-ad"
    assert cfg.internal_bpmn_token == "tok-bp"
    assert cfg.max_sse_clients == 42
    assert cfg.demo_generator_enabled is True
    assert cfg.demo_rate_per_sec == 4.5
    assert cfg.demo_backfill_months == 6
    assert cfg.demo_backfill_accounts == 50
    assert cfg.monitor_interval_s == 45.0
    assert cfg.retention_interval_s == 1800.0
    assert cfg.inspector_public_url == "https://pi-hackathon.naumann.cloud"
    assert cfg.pgadmin_public_url == "https://pgadmin-hackathon.naumann.cloud"


# ---------------------------------------------------------------------------
# 9. Concurrent Replay Dedup, Compact Pointer Hydration & Runtime Lifecycle
# ---------------------------------------------------------------------------


def test_sse_concurrent_replay_dedup_and_pointer_hydration() -> None:
    async def _run() -> None:
        async with _running_client() as (_client, rt):
            # Seed events 1..3
            rt.ingest_events([_make_event(i) for i in range(1, 4)], broadcast=False)
            # Register subscriber BEFORE ingesting event 4 so event 4 lands in both store & live queue
            sub = rt.sse_hub.register(dim="ALL")
            assert sub is not None
            rt.ingest_events([_make_event(4)], broadcast=True)
            await asyncio.sleep(0.05)

            gen = rt.sse_hub.stream(sub, last_event_id=1)
            frames: list[str] = []
            # Expect hello + ticks 2, 3, 4 (event 4 must NOT be duplicated!)
            for _ in range(4):
                frames.append(await asyncio.wait_for(gen.__anext__(), timeout=1.0))

            assert "event: hello" in frames[0]
            tick_ids = [
                int(next(ln for ln in f.splitlines() if ln.startswith("id:")).split(":", 1)[1])
                for f in frames[1:]
            ]
            assert tick_ids == [2, 3, 4]

            # Compact pointer notification without inline `data` must hydrate from store
            snap = PortfolioSnapshotEvent(
                snapshot_id="snap-compact-1",
                seq_id=4,
                ts_ms=BASE_TS_MS + 10_000,
                scenario="baseline",
                window_txns=4,
                segment_counts={"DINING_EVERYDAY": 4},
                axis_counts={"payment_class": {"TRANSACTOR": 4}},
                jsd_vs_baseline=0.02,
                statement_math_ok_rate=1.0,
                hidden_risk_count=0,
                emerging_stress_count=0,
            )
            rt.store.save_snapshot(snap)
            rt.store.notify_channel(
                {"kind": "model_snapshot", "snapshot_id": "snap-compact-1"},
                channel="hackathon_events",
            )
            hydrated = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            assert "event: model_snapshot" in hydrated
            assert "snap-compact-1" in hydrated

            await gen.aclose()

    asyncio.run(_run())


def test_ingest_caps_unknown_bpmn_action_and_demo_lifecycle() -> None:
    async def _run() -> None:
        async with _running_client() as (client, _rt):
            # Content-Length > 4MB -> 413
            r_big = await client.post(
                "/api/ingest/events",
                headers={
                    "X-Ingest-Token": INGEST_SECRET,
                    "Content-Length": str(5 * 1024 * 1024),
                },
                content=b"{}",
            )
            assert r_big.status_code == 413

            # Invalid broadcast query param -> 400
            r_bc = await client.post(
                "/api/ingest/events?broadcast=maybe",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": []},
            )
            assert r_bc.status_code == 400

            # Invalid last_event_id -> 400
            r_lei = await client.get("/api/stream?last_event_id=notanint")
            assert r_lei.status_code == 400

            # Unknown BPMN callback action -> 404
            r_unk = await client.post(
                "/internal/bpmn/does_not_exist",
                headers={"X-Internal-Bpmn-Token": BPMN_SECRET},
                json={},
            )
            assert r_unk.status_code == 404

        # Demo generator lifecycle: backfill on empty store + live ticks + clean stop
        demo_cfg = _make_config(
            demo_generator_enabled=True,
            demo_backfill_months=1,
            demo_backfill_accounts=5,
            demo_rate_per_sec=20.0,
        )
        async with _running_client(config=demo_cfg) as (_client, rt):
            for _ in range(40):
                if rt.store.current_watermark() > 0:
                    break
                await asyncio.sleep(0.05)
            assert rt.store.current_watermark() > 0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 10. Review Fix Regressions (Backfill Isolation, Triage Actions, Cursor Ahead,
#     Timestamp Bounds & Secret Repr Redaction)
# ---------------------------------------------------------------------------


def test_broadcast_false_backfill_does_not_leak_or_drop_sse_client() -> None:
    async def _run() -> None:
        cfg = _make_config(sse_queue_size=4, sse_keepalive_s=5.0)
        async with _running_client(config=cfg) as (client, rt):
            sub = rt.sse_hub.register(dim="ALL")
            assert sub is not None
            gen = rt.sse_hub.stream(sub)
            assert "event: hello" in await asyncio.wait_for(gen.__anext__(), timeout=1.0)

            # Ingest 20 (> sse_queue_size=4) backfill events with broadcast=false
            backfill = [_make_event(i) for i in range(1, 21)]
            rt.ingest_events(backfill, broadcast=False)
            assert rt.store.current_watermark() == 20

            # Now ingest 1 live event with broadcast=true -> client must get ONLY seq 21, no drop
            live_ev = _make_event(21)
            resp = await client.post(
                "/api/ingest/events?broadcast=true",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": [live_ev.to_dict()]},
            )
            assert resp.status_code == 200
            assert resp.json()["watermark_seq_id"] == 21

            frame = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            assert "id: 21\nevent: tick\n" in frame
            assert live_ev.event_id in frame
            assert sub.dropped is False
            assert sub.queue.empty()

            await gen.aclose()

    asyncio.run(_run())


def test_reclassify_then_triage_persists_exact_bpmn_banking_actions() -> None:
    import time

    from hackathon.workflow import ALERT_ACTION_MAP

    async def _run() -> None:
        # Force skewed baseline + recent window timestamps so reclassify emits real alerts
        async with _running_client() as (client, rt):
            start_ms = int(time.time() * 1000) - 90 * 60_000
            seed_evs = [
                _make_event(
                    i,
                    ts_ms=start_ms + i * 60_000,
                    account_id=f"ACC-{(i % 10) + 1:06d}",
                    is_stress=(i % 3 == 0),
                    amount_chf=120.0 + (i % 5) * 50.0,
                )
                for i in range(1, 61)
            ]
            rt.ingest_events(seed_evs, broadcast=False)
            # Set skewed baseline so DRIFT_SPIKE (and/or account alerts) trigger on reclassify
            rt.scorer.set_baseline_distribution({"TRAVEL_ORIENTED": 1.0})

            headers = {"X-Internal-Bpmn-Token": BPMN_SECRET}
            ctx = {"processInstanceId": "pi-triage-action-check", "scenario": "baseline", "trigger": "timer"}

            rc = await client.post("/internal/bpmn/reclassify", headers=headers, json=ctx)
            assert rc.status_code == 200
            assert rc.json()["newAlertCount"] >= 1

            # Alerts must NOT be persisted un-triaged before triage_alerts runs
            assert rt.store.recent_alerts(limit=50) == []

            tr = await client.post("/internal/bpmn/triage_alerts", headers=headers, json=ctx)
            assert tr.status_code == 200
            assert tr.json()["triagedCount"] >= 1

            persisted = rt.store.recent_alerts(limit=50)
            assert len(persisted) >= 1
            for alert in persisted:
                assert alert.recommended_action == ALERT_ACTION_MAP[alert.alert_type]

    asyncio.run(_run())


def test_last_event_id_ahead_of_watermark_emits_cursor_ahead_resync_and_streams_live() -> None:
    async def _run() -> None:
        async with _running_client() as (client, rt):
            rt.ingest_events([_make_event(1), _make_event(2)], broadcast=False)
            assert rt.store.current_watermark() == 2

            app = rt._test_app  # type: ignore[attr-defined]
            async with _open_asgi_sse(
                app,
                "/api/stream",
                headers={"Last-Event-ID": "999"},
            ) as (status, _hdrs, lines):
                assert status == 200
                frames = await _read_sse_events(lines, 2)
                assert frames[0]["event"] == "hello"
                assert frames[1]["event"] == "resync"
                assert frames[1]["data"]["reason"] == "cursor_ahead"
                assert frames[1]["data"]["watermark_seq_id"] == 2

                # Live event seq 3 MUST now be delivered (not blackholed by cursor=999!)
                ev3 = _make_event(3)
                r = await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [ev3.to_dict()]},
                )
                assert r.status_code == 200
                live = await _read_sse_events(lines, 1)
                assert live[0]["event"] == "tick"
                assert live[0]["id"] == "3"

    asyncio.run(_run())


def test_series_overflow_timestamp_returns_400_and_config_repr_redacts_secrets() -> None:
    cfg = ServerConfig(
        database_url="postgresql://user:supersecretdb@db:5432/app",
        flowable_password="supersecretflowable",
        ingest_token="supersecretingest",
        admin_token="supersecretadmin",
        internal_bpmn_token="supersecretbpmn",
    )
    rendered = repr(cfg)
    for secret in (
        "supersecretdb",
        "supersecretflowable",
        "supersecretingest",
        "supersecretadmin",
        "supersecretbpmn",
    ):
        assert secret not in rendered

    async def _run() -> None:
        async with _running_client() as (client, _rt):
            huge_ts = 10**18
            for q in (
                f"/api/series?from={BASE_TS_MS}&to={huge_ts}&bucket=cycle",
                f"/api/series?from={huge_ts}&to={huge_ts + 1000}&bucket=cycle",
            ):
                resp = await client.get(q)
                assert resp.status_code == 400, f"expected 400 for {q}, got {resp.status_code}"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 11. Issue #16: Fraud Enrichment, Surge SPC SSE, /api/control/fraud-wave & BPMN
# ---------------------------------------------------------------------------


def _make_card_testing_ladder(account_id: str, base_ts_ms: int, idx_offset: int = 0) -> list[TxnEvent]:
    """Build 3 micro-probes (<=0.5% of 5000 CHF limit) + >10x cash-out jump."""
    events: list[TxnEvent] = []
    for i, amt in enumerate((2.50, 3.00, 2.75)):
        events.append(
            TxnEvent(
                event_id=f"evt-ctl-{account_id}-{idx_offset + i:04d}",
                ts_ms=base_ts_ms + i * 20_000,
                event_type="cleared_txn",
                scenario="baseline",
                account_id=account_id,
                txn_role="organic_spend",
                mcc_group="40",
                amount_chf=amt,
                signed_chf=amt,
                is_fx=False,
                is_stress=False,
                payload={
                    "txn_type_code": "1030",
                    "mcc": "5999",
                    "merchant_city": "ZURICH",
                    "merchant_country": "CHE",
                    "card_present": False,
                    "credit_limit_chf": 5000.0,
                    "fixed_payment_code": "FULL",
                },
            )
        )
    # >100x jump within 5 minutes of micro-probes
    events.append(
        TxnEvent(
            event_id=f"evt-ctl-{account_id}-{idx_offset + 99:04d}",
            ts_ms=base_ts_ms + 90_000,
            event_type="cleared_txn",
            scenario="baseline",
            account_id=account_id,
            txn_role="organic_spend",
            mcc_group="30",
            amount_chf=650.0,
            signed_chf=650.0,
            is_fx=False,
            is_stress=False,
            payload={
                "txn_type_code": "1030",
                "mcc": "5732",
                "merchant_city": "ZURICH",
                "merchant_country": "CHE",
                "card_present": True,
                "terminal_id": "T1000001",
                "credit_limit_chf": 5000.0,
                "fixed_payment_code": "FULL",
            },
        )
    )
    return events


def _make_impossible_travel(account_id: str, base_ts_ms: int, idx_offset: int = 0) -> list[TxnEvent]:
    """Build two card-present swipes ZURICH -> NEW YORK 20 minutes apart (>900 km/h)."""
    return [
        TxnEvent(
            event_id=f"evt-imp-{account_id}-{idx_offset:04d}",
            ts_ms=base_ts_ms,
            event_type="cleared_txn",
            scenario="baseline",
            account_id=account_id,
            txn_role="organic_spend",
            mcc_group="20",
            amount_chf=45.0,
            signed_chf=45.0,
            is_fx=False,
            is_stress=False,
            payload={
                "txn_type_code": "1030",
                "mcc": "5812",
                "merchant_city": "ZURICH",
                "merchant_country": "CHE",
                "card_present": True,
                "terminal_id": "TZRH0001",
                "credit_limit_chf": 6000.0,
                "fixed_payment_code": "FULL",
            },
        ),
        TxnEvent(
            event_id=f"evt-imp-{account_id}-{idx_offset + 1:04d}",
            ts_ms=base_ts_ms + 20 * 60_000,
            event_type="cleared_txn",
            scenario="baseline",
            account_id=account_id,
            txn_role="organic_spend",
            mcc_group="30",
            amount_chf=320.0,
            signed_chf=320.0,
            is_fx=True,
            is_stress=False,
            payload={
                "txn_type_code": "1030",
                "mcc": "5311",
                "merchant_city": "NEW YORK",
                "merchant_country": "USA",
                "card_present": True,
                "terminal_id": "TNYC0001",
                "credit_limit_chf": 6000.0,
                "fixed_payment_code": "FULL",
            },
        ),
    ]


def test_ingest_fraud_enrichment_persists_series_and_emits_alert() -> None:
    async def _run() -> None:
        async with _running_client() as (client, rt):
            app = rt._test_app  # type: ignore[attr-defined]
            ctl_events = _make_card_testing_ladder("ACC-000101", BASE_TS_MS + 10_000)
            imp_events = _make_impossible_travel("ACC-000102", BASE_TS_MS + 10_000)
            batch = [*ctl_events, *imp_events]

            async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, _hdrs, lines):
                assert status == 200
                hello = await _read_sse_events(lines, 1)
                assert hello[0]["event"] == "hello"

                resp = await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in batch]},
                )
                assert resp.status_code == 200
                assert resp.json() == {
                    "accepted": len(batch),
                    "deduped": 0,
                    "watermark_seq_id": len(batch),
                }

                # Collect SSE frames until we observe FRAUD_SIGNATURE alerts for both signatures
                alert_frames: list[dict[str, Any]] = []
                for _ in range(30):
                    try:
                        frames = await _read_sse_events(lines, 1, timeout_s=0.4)
                    except TimeoutError:
                        break
                    if not frames:
                        break
                    frame = frames[0]
                    if frame["event"] == "alert":
                        alert_frames.append(frame["data"])
                    if len(alert_frames) >= 2:
                        break

                fraud_sig_alerts = [a for a in alert_frames if a["alert_type"] == "FRAUD_SIGNATURE"]
                assert len(fraud_sig_alerts) >= 2
                for alert in fraud_sig_alerts:
                    assert (
                        alert["recommended_action"]
                        == "Temporary Card Freeze + 3DS Step-Up & SMS Verification"
                    )

            # Persisted fraud events in store + /api/snapshot recent_fraud
            persisted_fraud = rt.store.recent_fraud_events(limit=20)
            assert len(persisted_fraud) >= 2
            by_id = {ev.event_id: ev for _seq, ev in persisted_fraud}
            ctl_jump = by_id[ctl_events[-1].event_id]
            imp_second = by_id[imp_events[-1].event_id]
            assert ctl_jump.is_fraud_suspect is True
            assert ctl_jump.fraud_score >= 0.5
            assert "CARD_TESTING_LADDER" in ctl_jump.fraud_signatures
            assert imp_second.is_fraud_suspect is True
            assert imp_second.fraud_score >= 0.5
            assert "IMPOSSIBLE_TRAVEL" in imp_second.fraud_signatures

            # /api/series reflects fraud_count & fraud_chf plus control-chart overlays
            s_resp = await client.get(
                f"/api/series?from={BASE_TS_MS}&to={BASE_TS_MS + 3_600_000}&bucket=1h&dim=ALL"
            )
            assert s_resp.status_code == 200
            s_body = s_resp.json()
            assert sum(p["fraud_count"] for p in s_body["points"]) >= 2
            assert sum(p["fraud_chf"] for p in s_body["points"]) >= 970.0
            assert isinstance(s_body["baseline_fraud_rate"], float)
            assert isinstance(s_body["ucl_warn"], float)
            assert isinstance(s_body["ucl_crit"], float)
            assert s_body["ucl_warn"] <= s_body["ucl_crit"]

            # Duplicate re-POST must not double-count fraud_count
            dup_resp = await client.post(
                "/api/ingest/events",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": [e.to_dict() for e in batch]},
            )
            assert dup_resp.status_code == 200
            assert dup_resp.json()["accepted"] == 0
            assert dup_resp.json()["deduped"] == len(batch)
            s_resp2 = await client.get(
                f"/api/series?from={BASE_TS_MS}&to={BASE_TS_MS + 3_600_000}&bucket=1h&dim=ALL"
            )
            assert sum(p["fraud_count"] for p in s_resp2.json()["points"]) == sum(
                p["fraud_count"] for p in s_body["points"]
            )

    asyncio.run(_run())


def test_fraud_surge_sse_snapshot_series_and_baseline_seeding() -> None:
    async def _run() -> None:
        # Pre-seed store with 4 historical 1h buckets (4% endemic fraud rate) before startup
        store = InMemoryEventStore()
        hour_ms = 3_600_000
        hist_start = BASE_TS_MS - 6 * hour_ms
        hist_events: list[TxnEvent] = []
        seq = 0
        for h in range(4):
            for k in range(25):
                seq += 1
                is_f = k == 0  # 1/25 = 4% endemic in historical buckets
                hist_events.append(
                    TxnEvent(
                        event_id=f"hist-{seq:05d}",
                        ts_ms=hist_start + h * hour_ms + k * 60_000,
                        event_type="cleared_txn",
                        scenario="baseline",
                        account_id=f"ACC-H{k + 1:04d}",
                        txn_role="organic_spend",
                        mcc_group="10",
                        amount_chf=80.0,
                        signed_chf=80.0,
                        is_fx=False,
                        is_stress=False,
                        payload={"mcc": "5411", "txn_type_code": "1030"},
                        is_fraud_suspect=is_f,
                        fraud_score=0.9 if is_f else 0.0,
                        fraud_signatures=("VELOCITY_BURST",) if is_f else (),
                    )
                )
        store.ingest_batch(hist_events, notify=False)

        async with _running_client(
            config=_make_config(sse_queue_size=256), store=store
        ) as (client, rt):
            app = rt._test_app  # type: ignore[attr-defined]

            # Baseline must be calibrated from pre-seeded 1h rollups on startup (median = 0.04)
            spc0 = rt.fraud_surge_monitor.spc_params()
            assert abs(float(spc0["baseline_fraud_rate"]) - 0.04) < 1e-6

            h0 = await client.get("/api/health")
            assert h0.status_code == 200
            assert h0.json()["fraud_surge_state"] == "NORMAL"

            async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, _hdrs, lines):
                assert status == 200
                assert (await _read_sse_events(lines, 1))[0]["event"] == "hello"

                # Wave batch 1 -> NORMAL -> ELEVATED
                t1 = BASE_TS_MS + 10_000
                wave1: list[TxnEvent] = []
                for idx in range(4):
                    wave1.extend(
                        _make_impossible_travel(f"ACC-W1-{idx:03d}", t1 + idx * 1000, idx * 10)
                    )
                r1 = await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in wave1]},
                )
                assert r1.status_code == 200

                # Wave batch 2 -> ELEVATED -> SURGE
                t2 = BASE_TS_MS + 30_000
                wave2: list[TxnEvent] = []
                for idx in range(6):
                    wave2.extend(
                        _make_impossible_travel(f"ACC-W2-{idx:03d}", t2 + idx * 1000, idx * 10)
                    )
                r2 = await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in wave2]},
                )
                assert r2.status_code == 200

                surge_frames: list[dict[str, Any]] = []
                surge_alerts: list[dict[str, Any]] = []
                for _ in range(80):
                    try:
                        frames = await _read_sse_events(lines, 1, timeout_s=0.4)
                    except TimeoutError:
                        break
                    if not frames:
                        break
                    frame = frames[0]
                    if frame["event"] == "fraud_surge":
                        surge_frames.append(frame["data"])
                    elif frame["event"] == "alert" and frame["data"]["alert_type"] == "FRAUD_SURGE":
                        surge_alerts.append(frame["data"])
                    if any(s["state"] == "SURGE" for s in surge_frames) and any(
                        a["severity"] == "CRITICAL" for a in surge_alerts
                    ):
                        break

                states_seen = [s["state"] for s in surge_frames]
                assert "ELEVATED" in states_seen
                assert "SURGE" in states_seen
                assert any(
                    a["recommended_action"] == "SOC Fraud Wave Escalation & Rule Tightening"
                    for a in surge_alerts
                )

                # Compact pointer NOTIFY without inline data must hydrate via store.latest_fraud_surge()
                latest_saved = rt.store.latest_fraud_surge()
                assert latest_saved is not None
                rt.store.notify_channel(
                    {"kind": "fraud_surge", "surge_id": latest_saved.surge_id},
                    channel="hackathon_events",
                )
                hydrated_surge: dict[str, Any] | None = None
                for _ in range(40):
                    try:
                        frames = await _read_sse_events(lines, 1, timeout_s=0.5)
                    except TimeoutError:
                        break
                    if not frames:
                        break
                    frame = frames[0]
                    if frame["event"] == "fraud_surge":
                        hydrated_surge = frame["data"]
                        break
                assert hydrated_surge is not None
                assert hydrated_surge["surge_id"] == latest_saved.surge_id
                assert hydrated_surge["state"] == "SURGE"

            # Health reflects SURGE
            h1 = await client.get("/api/health")
            assert h1.status_code == 200
            assert h1.json()["fraud_surge_state"] == "SURGE"

            # Snapshot exposes fraud_surge and recent_fraud
            snap_resp = await client.get("/api/snapshot")
            assert snap_resp.status_code == 200
            sbody = snap_resp.json()
            assert sbody["fraud_surge"] is not None
            assert sbody["fraud_surge"]["state"] == "SURGE"
            assert sbody["fraud_surge"]["dominant_signature"] == "IMPOSSIBLE_TRAVEL"
            assert isinstance(sbody["recent_fraud"], list)
            assert len(sbody["recent_fraud"]) >= 10
            assert all(ev["is_fraud_suspect"] is True for ev in sbody["recent_fraud"])
            assert all(len(ev["fraud_signatures"]) >= 1 for ev in sbody["recent_fraud"])

            # /api/series includes ucl_warn / ucl_crit and bucket fraud_count/fraud_chf
            ser_resp = await client.get(
                f"/api/series?from={hist_start}&to={BASE_TS_MS + 3_600_000}&bucket=1h&dim=ALL"
            )
            assert ser_resp.status_code == 200
            ser = ser_resp.json()
            assert abs(ser["baseline_fraud_rate"] - 0.04) < 1e-6
            assert ser["ucl_warn"] > ser["baseline_fraud_rate"]
            assert ser["ucl_crit"] > ser["ucl_warn"]
            assert sum(p["fraud_count"] for p in ser["points"]) >= 14

    asyncio.run(_run())


def test_control_fraud_wave_auth_validation_and_live_injection() -> None:
    async def _run() -> None:
        # 1) Fail-closed 403 when ADMIN_TOKEN is unset
        cfg_no_admin = _make_config(admin_token="")
        async with _running_client(config=cfg_no_admin) as (client, _rt):
            r_unset = await client.post(
                "/api/control/fraud-wave",
                headers={"X-Admin-Token": "anything"},
                json={"signature_mix": "mixed", "duration_s": 60, "intensity": 5.0},
            )
            assert r_unset.status_code == 403

        # 2) Full auth, body cap, validation & live wave injection
        async with _running_client() as (client, rt):
            # Missing token -> 401
            r_401 = await client.post("/api/control/fraud-wave", json={})
            assert r_401.status_code == 401

            # Invalid token -> 403
            r_403 = await client.post(
                "/api/control/fraud-wave",
                headers={"X-Admin-Token": "wrong-token"},
                json={},
            )
            assert r_403.status_code == 403

            # Oversized body (> 1024 B) -> 413
            oversized = json.dumps({"signature_mix": "mixed", "pad": "x" * 1100}).encode("utf-8")
            assert len(oversized) > 1024
            r_413 = await client.post(
                "/api/control/fraud-wave",
                headers={"X-Admin-Token": ADMIN_SECRET, "Content-Type": "application/json"},
                content=oversized,
            )
            assert r_413.status_code == 413

            # Invalid signature_mix / duration_s / intensity -> 400
            bad_bodies: list[Any] = [
                {"signature_mix": "INVALID_SIG"},
                {"duration_s": 9},
                {"duration_s": 301},
                {"duration_s": True},
                {"intensity": 1.4},
                {"intensity": 10.1},
                {"intensity": False},
                ["not-a-dict"],
            ]
            for payload in bad_bodies:
                r_bad = await client.post(
                    "/api/control/fraud-wave",
                    headers={"X-Admin-Token": ADMIN_SECRET},
                    json=payload,
                )
                assert r_bad.status_code == 400, f"expected 400 for {payload!r}, got {r_bad.status_code}"

            # Valid trigger -> 200 and queues live fraud wave episodes on generator
            r_ok = await client.post(
                "/api/control/fraud-wave",
                headers={"X-Admin-Token": ADMIN_SECRET},
                json={
                    "signature_mix": "IMPOSSIBLE_TRAVEL",
                    "duration_s": 60,
                    "intensity": 6.5,
                },
            )
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["status"] == "ok"
            assert body["signature_mix"] == "IMPOSSIBLE_TRAVEL"
            assert body["duration_s"] == 60
            assert body["intensity"] == 6.5
            assert isinstance(body["active_until_ms"], int) and body["active_until_ms"] > 0

            # Verify generator actually produces queued fraud events
            emitted = rt.generator.next_batch(count=10, now_ms=body["active_until_ms"] - 10_000)
            truth = rt.generator.last_truth_labels()
            assert any(truth.get(ev.event_id, {}).get("is_fraud_truth") for ev in emitted)

            # Empty body uses FraudWaveCommand defaults -> 200
            r_def = await client.post(
                "/api/control/fraud-wave",
                headers={"X-Admin-Token": ADMIN_SECRET},
                content=b"",
            )
            assert r_def.status_code == 200
            dbody = r_def.json()
            assert dbody["status"] == "ok"
            assert dbody["signature_mix"] == "mixed"
            assert dbody["duration_s"] == 90
            assert dbody["intensity"] == 5.0

    asyncio.run(_run())


def test_fraud_surge_triggers_flowable_and_local_fallback_coalesced() -> None:
    async def _run() -> None:
        # Part A: Flowable configured -> NORMAL -> SURGE triggers start_process(trigger="fraud_surge")
        flowable_starts: list[dict[str, Any]] = []

        def _flowable_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/service/management/engine"):
                return httpx.Response(200, json={"name": "default"})
            if path.endswith("/service/repository/deployments"):
                return httpx.Response(201, json={"id": "dep-surge"})
            if path.endswith("/service/runtime/process-instances"):
                flowable_starts.append(json.loads(request.content))
                return httpx.Response(201, json={"id": f"pi-surge-{len(flowable_starts)}"})
            return httpx.Response(404)

        mock_flowable = FlowableClient(
            "http://flowable.local:8080/flowable-rest",
            transport=httpx.MockTransport(_flowable_handler),
        )

        async with _running_client(flowable=mock_flowable) as (client, rt):
            # While NORMAL, /internal/bpmn/validate_drift reports fraudSurge=False
            v0 = await client.post(
                "/internal/bpmn/validate_drift",
                headers={"X-Internal-Bpmn-Token": BPMN_SECRET},
                json={"processInstanceId": "pi-pre", "scenario": "baseline", "trigger": "timer"},
            )
            assert v0.status_code == 200
            assert v0.json()["fraudSurge"] is False

            # Batch 1 -> ELEVATED (must NOT trigger fraud_surge Flowable yet)
            w1 = [
                ev
                for idx in range(4)
                for ev in _make_impossible_travel(f"ACC-FL1-{idx:03d}", BASE_TS_MS + idx * 1000, idx * 10)
            ]
            assert (
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in w1]},
                )
            ).status_code == 200
            await asyncio.sleep(0.05)
            assert rt.fraud_surge_monitor.state == "ELEVATED"
            assert len(flowable_starts) == 0

            # Batch 2 -> SURGE (MUST trigger Flowable start_process with trigger="fraud_surge")
            w2 = [
                ev
                for idx in range(6)
                for ev in _make_impossible_travel(
                    f"ACC-FL2-{idx:03d}", BASE_TS_MS + 30_000 + idx * 1000, idx * 10
                )
            ]
            assert (
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in w2]},
                )
            ).status_code == 200

            # Batch 3 rapid burst while already in SURGE -> must NOT storm Flowable
            w3 = [
                ev
                for idx in range(4)
                for ev in _make_impossible_travel(
                    f"ACC-FL3-{idx:03d}", BASE_TS_MS + 45_000 + idx * 1000, idx * 10
                )
            ]
            assert (
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in w3]},
                )
            ).status_code == 200

            for _ in range(40):
                if flowable_starts:
                    break
                await asyncio.sleep(0.02)

            assert rt.fraud_surge_monitor.state == "SURGE"
            assert len(flowable_starts) == 1
            vars_map = {v["name"]: v["value"] for v in flowable_starts[0]["variables"]}
            assert vars_map["trigger"] == "fraud_surge"
            assert vars_map["fraudSurge"] is True

            # validate_drift callback reports fraudSurge=True during SURGE
            v1 = await client.post(
                "/internal/bpmn/validate_drift",
                headers={"X-Internal-Bpmn-Token": BPMN_SECRET},
                json={"processInstanceId": "pi-surge-1", "scenario": "baseline", "trigger": "fraud_surge"},
            )
            assert v1.status_code == 200
            assert v1.json()["fraudSurge"] is True

        await mock_flowable.aclose()

        # Part B: Flowable disabled -> local in-process fallback routes alert branch on SURGE
        async with _running_client(flowable=None) as (client, rt):
            b1 = [
                ev
                for idx in range(4)
                for ev in _make_impossible_travel(f"ACC-LC1-{idx:03d}", BASE_TS_MS + idx * 1000, idx * 10)
            ]
            b2 = [
                ev
                for idx in range(6)
                for ev in _make_impossible_travel(
                    f"ACC-LC2-{idx:03d}", BASE_TS_MS + 30_000 + idx * 1000, idx * 10
                )
            ]
            await client.post(
                "/api/ingest/events",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": [e.to_dict() for e in b1]},
            )
            await client.post(
                "/api/ingest/events",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": [e.to_dict() for e in b2]},
            )
            for _ in range(50):
                evts = rt.store.recent_bpmn_events(limit=20)
                if any(e.task_id == "triage_alerts" and e.status == "COMPLETED" for e in evts):
                    break
                await asyncio.sleep(0.05)

            evts = rt.store.recent_bpmn_events(limit=30)
            assert any(
                e.task_id == "gather_window"
                and e.status == "STARTED"
                and e.payload_summary.get("trigger") == "fraud_surge"
                for e in evts
            )
            assert any(
                e.task_id == "validate_and_drift"
                and e.status == "COMPLETED"
                and e.payload_summary.get("fraudSurge") is True
                for e in evts
            )
            assert any(
                e.task_id == "alert_or_drift_gate"
                and e.status == "GATEWAY_TAKEN"
                and e.branch == "alert"
                for e in evts
            )
            assert any(e.task_id == "triage_alerts" and e.status == "COMPLETED" for e in evts)

    asyncio.run(_run())


def test_control_fraud_wave_stop_auth_validation_and_immediate_normal_reset() -> None:
    async def _run() -> None:
        # Fail-closed when ADMIN_TOKEN unset
        async with _running_client(config=_make_config(admin_token="")) as (client, _rt):
            r = await client.post("/api/control/fraud-wave/stop", json={})
            assert r.status_code == 403

        async with _running_client(config=_make_config(sse_queue_size=256)) as (client, rt):
            # Missing / invalid auth + oversized body
            r_no_auth = await client.post("/api/control/fraud-wave/stop", json={})
            assert r_no_auth.status_code == 401
            r_bad_auth = await client.post(
                "/api/control/fraud-wave/stop",
                headers={"X-Admin-Token": "wrong-token"},
                json={},
            )
            assert r_bad_auth.status_code == 403
            r_big = await client.post(
                "/api/control/fraud-wave/stop",
                headers={"X-Admin-Token": ADMIN_SECRET, "Content-Type": "application/json"},
                content=b'{"pad":"' + (b"x" * 2048) + b'"}',
            )
            assert r_big.status_code == 413

            # Trigger fraud wave & push monitor into SURGE
            trig = await client.post(
                "/api/control/fraud-wave",
                headers={"X-Admin-Token": ADMIN_SECRET},
                json={"signature_mix": "mixed", "duration_s": 90, "intensity": 8.0},
            )
            assert trig.status_code == 200
            assert trig.json()["events_queued"] > 0

            b1 = [
                ev
                for idx in range(4)
                for ev in _make_impossible_travel(f"ACC-STP1-{idx:03d}", BASE_TS_MS + idx * 1000, idx * 10)
            ]
            b2 = [
                ev
                for idx in range(6)
                for ev in _make_impossible_travel(
                    f"ACC-STP2-{idx:03d}", BASE_TS_MS + 30_000 + idx * 1000, idx * 10
                )
            ]
            assert (
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in b1]},
                )
            ).status_code == 200
            assert (
                await client.post(
                    "/api/ingest/events",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [e.to_dict() for e in b2]},
                )
            ).status_code == 200
            assert rt.fraud_surge_monitor.state == "SURGE"

            # Stop fraud wave -> clears wave queue, resets monitor to NORMAL, emits SSE fraud_surge
            app = rt._test_app  # type: ignore[attr-defined]
            async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, _hdrs, lines):
                assert status == 200
                assert (await _read_sse_events(lines, 1))[0]["event"] == "hello"

                stop_resp = await client.post(
                    "/api/control/fraud-wave/stop",
                    headers={"X-Admin-Token": ADMIN_SECRET},
                    json={},
                )
                assert stop_resp.status_code == 200
                body = stop_resp.json()
                assert body["status"] == "ok"
                assert body["was_active"] is True
                assert body["events_cancelled"] > 0
                assert body["fraud_surge_state"] == "NORMAL"
                assert body["scenario"] == "baseline"
                assert body["fraud_surge"]["state"] == "NORMAL"

                assert rt.fraud_surge_monitor.state == "NORMAL"
                health = (await client.get("/api/health")).json()
                assert health["fraud_surge_state"] == "NORMAL"
                snap = (await client.get("/api/snapshot")).json()
                assert snap["fraud_surge"]["state"] == "NORMAL"

                seen_normal_sse = False
                for _ in range(40):
                    try:
                        evts = await _read_sse_events(lines, 1, timeout_s=0.5)
                    except TimeoutError:
                        break
                    for frame in evts:
                        data = frame["data"]
                        if (
                            frame["event"] == "fraud_surge"
                            and isinstance(data, dict)
                            and data.get("state") == "NORMAL"
                        ):
                            seen_normal_sse = True
                            break
                    if seen_normal_sse:
                        break
                assert seen_normal_sse, "Expected fraud_surge NORMAL SSE event after stop"

    asyncio.run(_run())


def test_canonical_7_table_import_seeds_live_generator_and_dataset_summary(tmp_path: Any) -> None:
    """Loading 7 CSVs into store must seed LiveEventGenerator with real canonical account_ids and power /api/dataset/summary."""
    from hackathon.synth.generate import generate_dataset

    data_dir = tmp_path / "canonical_seed"
    generate_dataset(
        customers_n=10,
        months=2,
        end_ym="2026-11",
        seed=42,
        out_dir=data_dir,
        scenario="baseline",
    )

    store = InMemoryEventStore()
    store.init_schema()
    counts_first = store.import_dataset_zip(data_dir)
    counts_second = store.import_dataset_zip(data_dir)
    assert counts_first == counts_second
    assert counts_first["accounts"] == 10
    assert counts_first["customers"] >= 10
    assert counts_first["account_statements"] == 20
    assert counts_first["cleared_transactions"] > 0
    assert counts_first["merchant_categories"] > 0
    assert counts_first["txn_type_codes"] > 0

    canonical_accts = store.fetch_canonical_accounts(limit=50)
    assert len(canonical_accts) == 10
    canonical_ids = {a["account_id"] for a in canonical_accts}

    async def _run() -> None:
        rt = LiveRuntime(config=_make_config(), store=store)
        app = create_app(rt)
        async with app.router.lifespan_context(app):
            batch = rt.generator.next_batch(count=15, now_ms=BASE_TS_MS)
            assert batch
            assert all(ev.account_id in canonical_ids for ev in batch), (
                f"Expected live events to use canonical account_ids, got {[e.account_id for e in batch[:3]]}"
            )

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                health = (await client.get("/api/health")).json()
                assert health["canonical_accounts"] == 10

                summary_resp = await client.get("/api/dataset/summary")
                assert summary_resp.status_code == 200
                summary = summary_resp.json()
                assert summary["loaded"] is True
                assert summary["counts"]["accounts"] == 10
                assert summary["counts"]["account_statements"] == 20
                assert summary["statements_chf"]["statement_math_ok_rate"] == 1.0
                assert summary["accounts_chf"]["avg_credit_limit_chf"] > 0.0

    asyncio.run(_run())


def test_auth_profiles_speedup_clearing_tasks_and_inspector_flow() -> None:
    """End-to-end check: login via ladder RBAC, user profile CRUD, speedup, auth->clearing match, Flowable tasks & inspector."""
    store = InMemoryEventStore()
    store.init_schema()
    cfg = _make_config(
        dev_users_password="demo-pass-123",
        session_secret="test-session-secret-xyz",
    )

    async def _run() -> None:
        rt = LiveRuntime(config=cfg, store=store)
        app = create_app(rt)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)

            # 0. Anonymous caller can read MCC reference data, but is denied (401) on Tasks, Process Inspector, and Clearing status
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as anon:
                mcc_ref = await anon.get("/api/reference/mccs")
                assert mcc_ref.status_code == 200
                ref_body = mcc_ref.json()
                assert ref_body["mccs"]["5411"] == "Grocery stores, supermarkets"
                assert ref_body["mccs"]["5814"] == "Fast food"
                assert ref_body["mccs"]["4511"] == "Airlines"
                assert ref_body["groups"]["10"] == "Groceries"
                assert (await anon.get("/api/tasks")).status_code == 401
                assert (await anon.get("/api/inspector/overview")).status_code == 401
                assert (await anon.get("/api/clearing/status")).status_code == 401

            # 1. Viewer login: can view/edit own profile, blocked (403) from presenter speedup & tasks
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as viewer:
                bad = await viewer.post(
                    "/api/auth/login", json={"username": "viewer", "password": "wrong"}
                )
                assert bad.status_code == 401

                ok = await viewer.post(
                    "/api/auth/login", json={"username": "viewer", "password": "demo-pass-123"}
                )
                assert ok.status_code == 200
                assert ok.json()["user"]["role"] == "VIEWER"
                assert ok.json()["profile"]["theme"] == "light"
                assert ok.json()["user"]["can_present"] is False

                me = (await viewer.get("/api/auth/me")).json()
                assert me["authenticated"] is True
                assert me["user"]["username"] == "viewer"

                upd = await viewer.put(
                    "/api/profile",
                    json={
                        "display_name": "Viewer One",
                        "email": "viewer@bank.ch",
                        "theme": "light",
                        "default_speedup": 60,
                        "notes": "Read-only observer",
                    },
                )
                assert upd.status_code == 200
                assert upd.json()["profile"]["display_name"] == "Viewer One"
                assert upd.json()["profile"]["theme"] == "light"

                denied_sp = await viewer.post("/api/sim/speedup", json={"speedup": 3600})
                assert denied_sp.status_code == 403

            # 2. Operator (presenter) login: unlocks speedup, authorized -> daily clearing + exception task, task claim/complete, inspector
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as op:
                login = await op.post(
                    "/api/auth/login", json={"username": "operator", "password": "demo-pass-123"}
                )
                assert login.status_code == 200
                assert login.json()["user"]["can_present"] is True

                # Ingest 3 live transactions -> enter authorized_transactions as PENDING
                events = [_make_event(i, amount_chf=50.0 + i * 10.0) for i in range(1, 4)]
                ing = rt.ingest_events(events, broadcast=True)
                assert ing.accepted == 3

                clr_before = (await op.get("/api/clearing/status")).json()
                assert clr_before["pending_count"] == 3
                assert clr_before["matched_count"] == 0

                # Set simulation speedup
                bad_sp = await op.post("/api/sim/speedup", json={"speedup": 999})
                assert bad_sp.status_code == 400
                good_sp = await op.post("/api/sim/speedup", json={"speedup": 14400})
                assert good_sp.status_code == 200
                assert good_sp.json()["speedup"] == 14400

                # Run daily clearing with 1 injected exception -> 2 matched to cleared_transactions, 1 exception spawns Flowable task
                clr_run = await op.post("/api/clearing/run", json={"inject_exception": True})
                assert clr_run.status_code == 200
                batch = clr_run.json()["batch"]
                assert batch["total_records"] == 3
                assert batch["matched_count"] == 2
                assert batch["unmatched_count"] == 1
                assert batch["status"] == "PARTIAL_EXCEPTIONS"

                clr_after = (await op.get("/api/clearing/status")).json()
                assert clr_after["pending_count"] == 0
                assert clr_after["matched_count"] == 2
                assert clr_after["unmatched_count"] == 1
                assert clr_after["cleared_total_count"] == 2

                # Open Flowable clearing exception task appears in /api/tasks with exception record details -> claim -> complete
                tasks_resp = (await op.get("/api/tasks")).json()
                assert tasks_resp["count"] == 1
                first_task = tasks_resp["tasks"][0]
                tid = first_task["id"]
                assert first_task["task_definition_key"] == "resolve_clearing_exception"
                assert "apiBaseUrl" not in first_task["variables"]
                assert first_task["variables"]["exceptionAccountId"]
                assert len(first_task["variables"]["exceptionRecords"]) == 1
                assert batch["file_name"].endswith("_0001.csv")

                # Second clearing run same day increments filename to _0002.csv and reconciles exact cleared delta
                rt.ingest_events([_make_event(99, amount_chf=42.5)], broadcast=True)
                clr_run2 = await op.post("/api/clearing/run", json={"inject_exception": False})
                assert clr_run2.status_code == 200
                batch2 = clr_run2.json()["batch"]
                assert batch2["file_name"].endswith("_0002.csv")
                assert batch2["matched_count"] == 1
                assert (await op.get("/api/clearing/status")).json()["cleared_total_count"] == 3

                claim = await op.post(f"/api/tasks/{tid}/claim", json={})
                assert claim.status_code == 200
                assert claim.json()["assignee"] == "operator"

                comp = await op.post(
                    f"/api/tasks/{tid}/complete",
                    json={"decision": "APPROVED", "comment": "FX tip variance confirmed"},
                )
                assert comp.status_code == 200
                assert (await op.get("/api/tasks")).json()["count"] == 0

                # Process Inspector overview + BPMN-DI diagram endpoint work cleanly
                insp = await op.get("/api/inspector/overview")
                assert insp.status_code == 200
                assert "engines" in insp.json()
                assert "instances" in insp.json()

                diag_pm = await op.get(
                    "/api/inspector/instances/hackathon-flowable/inst-1/diagram?process_key=portfolioMonitor"
                )
                assert diag_pm.status_code == 200
                assert "BPMNDiagram_portfolioMonitor" in diag_pm.json()["xml"]

                diag_clr = await op.get(
                    "/api/inspector/instances/hackathon-flowable/inst-2/diagram?process_key=clearingExceptionReview"
                )
                assert diag_clr.status_code == 200
                assert "BPMNDiagram_clearingExceptionReview" in diag_clr.json()["xml"]

                # Logout clears session cookie
                out = await op.post("/api/auth/logout")
                assert out.status_code == 200
                assert (await op.get("/api/auth/me")).json()["authenticated"] is False

                # Anonymous diagram fetch rejected with 401
                anon_diag = await op.get(
                    "/api/inspector/instances/hackathon-flowable/inst-1/diagram"
                )
                assert anon_diag.status_code == 401

    asyncio.run(_run())


def test_process_inspector_sso_cookie_forwarding_and_logout() -> None:
    import time as _time

    from hackathon.server.auth import AuthUser, shared_cookie_domain

    assert shared_cookie_domain("hackathon.naumann.cloud", "pi-hackathon.naumann.cloud") == "naumann.cloud"
    assert shared_cookie_domain("hackathon.naumann.cloud:443", "pi-hackathon.naumann.cloud") == "naumann.cloud"
    assert shared_cookie_domain("localhost", "pi-hackathon.naumann.cloud") is None
    assert shared_cookie_domain("127.0.0.1", "127.0.0.1") is None
    assert shared_cookie_domain("a.example.com", "b.other.com") is None

    logged_out: list[str] = []

    async def _run() -> None:
        cfg = ServerConfig(
            ingest_token="tok-in",
            admin_token="tok-ad",
            internal_bpmn_token="tok-bp",
            inspector_public_url="https://pi-hackathon.naumann.cloud",
            pgadmin_public_url="https://pgadmin-hackathon.naumann.cloud",
            dev_users_password="demo-password",
            session_secret="test-secret-sso",
        )
        async with _running_client(config=cfg) as (client, rt):
            health_res = await client.get("/api/health")
            assert health_res.status_code == 200
            health_json = health_res.json()
            assert health_json["inspector_public_url"] == "https://pi-hackathon.naumann.cloud"
            assert health_json["pgadmin_public_url"] == "https://pgadmin-hackathon.naumann.cloud"
            async def _fake_auth(username: str, password: str) -> tuple[AuthUser | None, str]:
                if username in {"operator", "presenter"} and password == "demo-password":
                    return (
                        AuthUser(
                            username="operator",
                            role="OPERATOR",
                            groups=("viewers", "responders", "operators"),
                            source="process-inspector",
                            exp_ts=int(_time.time()) + 3600,
                        ),
                        "SPRING-JSESSION-ABC123",
                    )
                return None, ""

            async def _fake_logout(jsid: str) -> None:
                logged_out.append(jsid)

            rt.auth.authenticate_with_session = _fake_auth  # type: ignore[method-assign]
            rt.auth.logout_inspector_session = _fake_logout  # type: ignore[method-assign]

            res = await client.post(
                "/api/auth/login",
                json={"username": "operator", "password": "demo-password"},
                headers={"Host": "hackathon.naumann.cloud", "X-Forwarded-Proto": "https"},
            )
            assert res.status_code == 200
            set_cookies = res.headers.get_list("set-cookie")
            jsid_headers = [h for h in set_cookies if h.startswith("JSESSIONID=")]
            assert len(jsid_headers) == 1
            assert "SPRING-JSESSION-ABC123" in jsid_headers[0]
            assert "Domain=naumann.cloud" in jsid_headers[0]
            assert "HttpOnly" in jsid_headers[0]
            assert "Secure" in jsid_headers[0]

            out = await client.post(
                "/api/auth/logout",
                cookies={"JSESSIONID": "SPRING-JSESSION-ABC123"},
                headers={"Host": "hackathon.naumann.cloud", "X-Forwarded-Proto": "https"},
            )
            assert out.status_code == 200
            assert logged_out == ["SPRING-JSESSION-ABC123"]
            del_headers = [h for h in out.headers.get_list("set-cookie") if h.startswith("JSESSIONID=")]
            assert any("Domain=naumann.cloud" in h and "Max-Age=0" in h for h in del_headers)

    asyncio.run(_run())


def test_pgadmin_sso_forwardauth_rbac_cookie_backfill_and_logout() -> None:
    from http.cookies import SimpleCookie

    from hackathon.server.auth import (
        PGADMIN_SESSION_COOKIE_NAME,
        PGADMIN_SSO_COOKIE_NAME,
        SESSION_COOKIE_NAME,
        derive_pgadmin_webserver_secret,
    )

    async def _run() -> None:
        cfg = ServerConfig(
            ingest_token="tok-in",
            admin_token="tok-ad",
            internal_bpmn_token="tok-bp-sso",
            inspector_public_url="https://pi-hackathon.naumann.cloud",
            pgadmin_public_url="https://pgadmin-hackathon.naumann.cloud",
            dev_users_password="demo-password",
            session_secret="test-secret-pgadmin-sso",
        )
        expected_ws_secret = derive_pgadmin_webserver_secret("tok-bp-sso")
        assert len(expected_ws_secret) == 64

        async with _running_client(config=cfg) as (client, _rt):
            # 1. Anonymous browser navigation -> 302 redirect back to dashboard #live
            anon_html = await client.get(
                "/api/auth/pgadmin-sso",
                headers={
                    "Host": "pgadmin-hackathon.naumann.cloud",
                    "X-Forwarded-Proto": "https",
                    "X-Forwarded-Host": "pgadmin-hackathon.naumann.cloud",
                    "Accept": "text/html,application/xhtml+xml",
                },
            )
            assert anon_html.status_code == 302
            assert anon_html.headers["location"] == "https://hackathon.naumann.cloud/#live"
            assert "x-forwarded-user" not in anon_html.headers
            assert "x-pgadmin-webserver-secret" not in anon_html.headers

            # Anonymous XHR/JSON request -> 401
            anon_json = await client.get(
                "/api/auth/pgadmin-sso",
                headers={
                    "Host": "pgadmin-hackathon.naumann.cloud",
                    "Accept": "application/json",
                },
            )
            assert anon_json.status_code == 401

            # 2. Viewer / Responder login -> 403 Forbidden on pgAdmin SSO
            for low_role_user in ("viewer", "responder"):
                low_login = await client.post(
                    "/api/auth/login",
                    json={"username": low_role_user, "password": "demo-password"},
                    headers={"Host": "hackathon.naumann.cloud", "X-Forwarded-Proto": "https"},
                )
                assert low_login.status_code == 200
                jar = SimpleCookie()
                for raw in low_login.headers.get_list("set-cookie"):
                    jar.load(raw)
                assert PGADMIN_SSO_COOKIE_NAME in jar
                low_sso = await client.get(
                    "/api/auth/pgadmin-sso",
                    headers={
                        "Host": "pgadmin-hackathon.naumann.cloud",
                        "X-Forwarded-Proto": "https",
                        "Cookie": f"{PGADMIN_SSO_COOKIE_NAME}={jar[PGADMIN_SSO_COOKIE_NAME].value}",
                    },
                )
                assert low_sso.status_code == 403
                assert "x-forwarded-user" not in low_sso.headers
                assert "x-pgadmin-webserver-secret" not in low_sso.headers

            # 3. Operator login -> issues hackathon_sso on Domain=naumann.cloud & grants 200 with headers
            op_login = await client.post(
                "/api/auth/login",
                json={"username": "operator", "password": "demo-password"},
                headers={"Host": "hackathon.naumann.cloud", "X-Forwarded-Proto": "https"},
            )
            assert op_login.status_code == 200
            op_set_cookies = op_login.headers.get_list("set-cookie")
            sso_headers = [h for h in op_set_cookies if h.startswith(f"{PGADMIN_SSO_COOKIE_NAME}=")]
            assert len(sso_headers) == 1
            assert "Domain=naumann.cloud" in sso_headers[0]
            assert "HttpOnly" in sso_headers[0]
            assert "Secure" in sso_headers[0]

            op_jar = SimpleCookie()
            for raw in op_set_cookies:
                op_jar.load(raw)
            sso_tok = op_jar[PGADMIN_SSO_COOKIE_NAME].value
            sess_tok = op_jar[SESSION_COOKIE_NAME].value

            op_sso = await client.get(
                "/api/auth/pgadmin-sso",
                headers={
                    "Host": "pgadmin-hackathon.naumann.cloud",
                    "X-Forwarded-Proto": "https",
                    "Cookie": f"{PGADMIN_SSO_COOKIE_NAME}={sso_tok}",
                },
            )
            assert op_sso.status_code == 200
            assert op_sso.headers["x-forwarded-user"] == "operator@naumann.cloud"
            assert op_sso.headers["x-pgadmin-webserver-secret"] == expected_ws_secret

            # 4. Existing dashboard session without hackathon_sso gets backfilled on GET /api/auth/me
            me_res = await client.get(
                "/api/auth/me",
                headers={
                    "Host": "hackathon.naumann.cloud",
                    "X-Forwarded-Proto": "https",
                    "Cookie": f"{SESSION_COOKIE_NAME}={sess_tok}",
                },
            )
            assert me_res.status_code == 200
            me_sso_headers = [
                h for h in me_res.headers.get_list("set-cookie") if h.startswith(f"{PGADMIN_SSO_COOKIE_NAME}=")
            ]
            assert len(me_sso_headers) == 1
            assert "Domain=naumann.cloud" in me_sso_headers[0]

            # 5. Admin login -> maps to admin@naumann.cloud
            adm_login = await client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "demo-password"},
                headers={"Host": "hackathon.naumann.cloud", "X-Forwarded-Proto": "https"},
            )
            assert adm_login.status_code == 200
            adm_jar = SimpleCookie()
            for raw in adm_login.headers.get_list("set-cookie"):
                adm_jar.load(raw)
            adm_sso = await client.get(
                "/api/auth/pgadmin-sso",
                headers={
                    "Host": "pgadmin-hackathon.naumann.cloud",
                    "X-Forwarded-Proto": "https",
                    "Cookie": f"{PGADMIN_SSO_COOKIE_NAME}={adm_jar[PGADMIN_SSO_COOKIE_NAME].value}",
                },
            )
            assert adm_sso.status_code == 200
            assert adm_sso.headers["x-forwarded-user"] == "admin@naumann.cloud"
            assert adm_sso.headers["x-pgadmin-webserver-secret"] == expected_ws_secret

            # 6. Dashboard logout clears both hackathon_sso and pga4_session on Domain=naumann.cloud
            out = await client.post(
                "/api/auth/logout",
                headers={"Host": "hackathon.naumann.cloud", "X-Forwarded-Proto": "https"},
            )
            assert out.status_code == 200
            out_cookies = out.headers.get_list("set-cookie")
            for cname in (PGADMIN_SSO_COOKIE_NAME, PGADMIN_SESSION_COOKIE_NAME):
                matched = [h for h in out_cookies if h.startswith(f"{cname}=")]
                assert any("Domain=naumann.cloud" in h and "Max-Age=0" in h for h in matched), (
                    f"Expected {cname} deletion on Domain=naumann.cloud, got {out_cookies}"
                )

    asyncio.run(_run())


def test_customer_db_endpoints_zero_orphans_snapshot_parity_and_ui_wiring(
    tmp_path: Path,
) -> None:
    """Issue #19: /api/customers*, /api/accounts/{id}/customer, /api/ingest/customers & UI segment-to-customer drill-down."""
    from hackathon.contract.loader import load_dataset
    from hackathon.model.classifier import CustomerClassifier
    from hackathon.report.dashboard import render_dashboard_html
    from hackathon.synth.generate import generate_dataset

    async def _run() -> None:
        cfg = ServerConfig(
            ingest_token="cust-ingest-secret",
            admin_token="cust-admin-secret",
            internal_bpmn_token="cust-bpmn-secret",
            demo_generator_enabled=True,
            demo_rate_per_sec=20.0,
            demo_backfill_months=3,
            demo_backfill_accounts=16,
            scorer_debounce_s=0.0,
            seed=2026,
        )
        rt = LiveRuntime(config=cfg)
        app = create_app(rt)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # Wait briefly for demo backfill + initial refit
                for _ in range(40):
                    snap_res = await client.get("/api/snapshot")
                    assert snap_res.status_code == 200
                    if snap_res.json().get("snapshot") is not None:
                        break
                    await asyncio.sleep(0.05)

                snap_payload = (await client.get("/api/snapshot")).json()
                snap = snap_payload["snapshot"]
                assert snap is not None
                seg_counts = snap["segment_counts"]
                non_empty_segs = [s for s, cnt in seg_counts.items() if int(cnt) > 0]
                assert len(non_empty_segs) >= 2

                # Every non-empty segment in /api/snapshot must resolve to >=1 individual customer in /api/customers
                for seg in non_empty_segs:
                    cres = await client.get("/api/customers", params={"segment": seg, "limit": 50})
                    assert cres.status_code == 200
                    cdata = cres.json()
                    assert cdata["total"] >= 1, f"Non-empty snapshot segment {seg} returned 0 customers"
                    cid0 = cdata["customers"][0]["customer_id"]
                    dres = await client.get(f"/api/customers/{cid0}")
                    assert dres.status_code == 200
                    assert dres.json()["customer"]["customer_id"] == cid0

                # Every account_id in store events / live states must resolve via /api/accounts/{id}/customer (0 orphans)
                states = rt.store.list_account_states(limit=500)
                assert len(states) >= 16
                for st in states:
                    aid = st["account_id"]
                    ares = await client.get(f"/api/accounts/{aid}/customer")
                    assert ares.status_code == 200, f"Orphan account_id {aid} failed to resolve customer"
                    assert ares.json()["focus_account_id"] == aid

                # Fail-closed POST /api/ingest/customers + idempotent upsert
                no_tok = await client.post("/api/ingest/customers", json={"customers": []})
                assert no_tok.status_code == 401
                bad_tok = await client.post(
                    "/api/ingest/customers",
                    headers={"X-Ingest-Token": "wrong"},
                    json={"customers": []},
                )
                assert bad_tok.status_code == 403
                ok_ing = await client.post(
                    "/api/ingest/customers",
                    headers={"X-Ingest-Token": "cust-ingest-secret"},
                    json={
                        "customers": [
                            {
                                "customer_id": "CUST-ING-77",
                                "first_name": "Sophie",
                                "family_name": "Brunner",
                                "branch_code": "CHGE",
                                "language_code": "FREN",
                                "city": "Geneva",
                                "email": "sophie.brunner@example.ch",
                            }
                        ],
                        "accounts": [
                            {
                                "account_id": "ACC-ING-77",
                                "customer_id": "CUST-ING-77",
                                "credit_limit_chf": 15000.0,
                            }
                        ],
                    },
                )
                assert ok_ing.status_code == 200
                assert ok_ing.json()["customers_upserted"] == 1
                got_ing = await client.get("/api/accounts/ACC-ING-77/customer")
                assert got_ing.status_code == 200
                assert got_ing.json()["customer"]["family_name"] == "Brunner"

                # Validation & 404 contracts
                assert (await client.get("/api/customers", params={"limit": 201})).status_code == 400
                assert (await client.get("/api/customers", params={"segment": "NOPE"})).status_code == 400
                assert (await client.get("/api/customers/UNKNOWN-CID-999")).status_code == 404
                assert (await client.get("/api/accounts/UNKNOWN-AID-999/customer")).status_code == 404

    asyncio.run(_run())

    # UI wiring check: Live Segment chips, Customer DB panel & Individual Customer Profile Drawer
    ds_dir = tmp_path / "ui_cust19"
    generate_dataset(customers_n=15, months=3, end_ym="2026-11", seed=19, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=19).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Seed": (bundle, res)})
    for marker in (
        "liveCustomerDbPanel",
        "liveCustomerDrawerModal",
        "openLiveCustomerSegment",
        "openLiveAccountCustomer",
        "Live Customer DB (PostgreSQL)",
    ):
        assert marker in html, f"Missing Issue #19 UI marker {marker}"










def test_live_pulse_window_auth_warmup_and_scores() -> None:
    from hackathon.eval.pulse import stream_for

    async def run():
        async with _running_client() as (client, rt):
            assert (await client.get("/api/pulse")).status_code == 401
            headers = {"X-Admin-Token": ADMIN_SECRET}
            events = stream_for(81).next_batch(4600)
            rt.store.ingest_batch(events[:4500], notify=False)
            warm = (await client.get("/api/pulse", headers=headers)).json()
            assert warm["status"] == "warming" and warm["scored"] == []
            rt.store.ingest_batch(events[4500:], notify=False)
            response = await client.get("/api/pulse", headers=headers)
            assert response.headers["cache-control"] == "no-store"
            data = response.json()
            assert data["status"] == "ready"
            assert len(data["scored"]) == 100
            assert data["scored"][0]["event_id"] == events[-1].event_id
            for row in data["scored"]:
                assert "payload" not in row and "is_fraud_truth" not in row
                ranks = row["percentiles"]
                assert len(ranks) == 3 and all(0 < x <= 100 for x in ranks)
                assert row["consensus"] == sorted(ranks)[1]
                assert row["anomaly"] == (sum(x >= 90 for x in ranks) >= 2)
            assert (await client.get("/api/pulse", headers=headers)).json() == data

    asyncio.run(run())


def test_pulse_store_only_returns_latest_events_in_event_time_order() -> None:
    st = InMemoryEventStore()
    st.ingest_batch([_make_event(1), _make_event(3), _make_event(2)], notify=False)
    assert hasattr(st, "recent_events")
    assert [ev.ts_ms for _, ev in st.recent_events(2)] == [BASE_TS_MS+3000, BASE_TS_MS+2000]
    assert st.recent_events(0) == []


def test_local_pulse_demo_requires_explicit_opt_in() -> None:
    async def run():
        cfg = _make_config(demo_generator_enabled=True, ingest_token="")
        app = create_app(config=cfg)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/api/pulse")).status_code == 401

    asyncio.run(run())
