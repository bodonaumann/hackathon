"""TDD tests for Issue #8: Starlette API, Flowable callbacks, /api/series & PG LISTEN/NOTIFY SSE hub."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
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


