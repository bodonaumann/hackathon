"""Issue #10: Deployment hardening checks & full live E2E smoke tests (memory, PG17, Flowable 7.1)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
import uvicorn

from hackathon.live_contracts import TxnEvent
from hackathon.server import LiveRuntime, ServerConfig, create_app
from hackathon.store import EventStore, InMemoryEventStore, PostgresStore
from hackathon.stream.generator import LiveEventGenerator
from hackathon.workflow import FlowableClient

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_DIR = REPO_ROOT / "docker"

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
FLOWABLE_URL = os.environ.get("FLOWABLE_URL", "").strip()

INGEST_SECRET = "e2e-ingest-token-7788"
ADMIN_SECRET = "e2e-admin-token-3344"
BPMN_SECRET = "e2e-bpmn-token-9900"


# ---------------------------------------------------------------------------
# Helpers: lightweight stdlib Nginx & Compose block extractors (no PyYAML)
# ---------------------------------------------------------------------------


def _extract_nginx_locations(conf_text: str) -> dict[str, str]:
    """Extract top-level `location <expr> { ... }` blocks from nginx server config."""
    locations: dict[str, str] = {}
    pattern = re.compile(r"location\s+([^{]+?)\s*\{")
    pos = 0
    while True:
        match = pattern.search(conf_text, pos)
        if not match:
            break
        key = " ".join(match.group(1).split())
        depth = 1
        idx = match.end()
        while idx < len(conf_text) and depth > 0:
            ch = conf_text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        locations[key] = conf_text[match.end() : idx - 1]
        pos = idx
    return locations


def _extract_yaml_top_section(yaml_text: str, section: str) -> str:
    lines = yaml_text.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if re.match(rf"^{re.escape(section)}:\s*(#.*)?$", line):
            start = i + 1
            break
    if start is None:
        return ""
    out: list[str] = []
    for line in lines[start:]:
        if line and not line[0].isspace() and not line.lstrip().startswith("#"):
            break
        out.append(line)
    return "\n".join(out)


def _extract_compose_services(yaml_text: str) -> dict[str, str]:
    services_block = _extract_yaml_top_section(yaml_text, "services")
    services: dict[str, list[str]] = {}
    current: str | None = None
    for line in services_block.splitlines():
        m = re.match(r"^  ([a-zA-Z0-9_-]+):\s*(#.*)?$", line)
        if m:
            current = m.group(1)
            services[current] = []
        elif current is not None:
            services[current].append(line)
    return {k: "\n".join(v) for k, v in services.items()}


def _extract_service_networks(service_yaml: str) -> list[str]:
    lines = service_yaml.splitlines()
    nets: list[str] = []
    in_nets = False
    for line in lines:
        if re.match(r"^    networks:\s*$", line):
            in_nets = True
            continue
        if in_nets:
            if line.strip() == "" or line.lstrip().startswith("#"):
                continue
            if not line.startswith("      "):
                break
            m = re.match(r"^\s*-\s*([a-zA-Z0-9_-]+)\s*$", line)
            if m:
                nets.append(m.group(1))
            else:
                m2 = re.match(r"^\s*([a-zA-Z0-9_-]+):\s*$", line)
                if m2:
                    nets.append(m2.group(1))
    return nets


# ---------------------------------------------------------------------------
# 1. Static Hardening & Security Config Tests (always run in ci-light)
# ---------------------------------------------------------------------------


def test_nginx_main_conf_real_ip_and_rate_limit_zones() -> None:
    main_conf = (DOCKER_DIR / "nginx-main.conf").read_text(encoding="utf-8")
    assert "set_real_ip_from 172.16.0.0/12;" in main_conf
    assert "set_real_ip_from 10.0.0.0/8;" in main_conf
    assert "real_ip_header X-Forwarded-For;" in main_conf
    assert "real_ip_recursive on;" in main_conf
    assert "limit_conn_zone $binary_remote_addr zone=sse_per_ip:10m;" in main_conf
    assert "limit_req_zone $binary_remote_addr zone=api_per_ip:10m rate=10r/s;" in main_conf
    assert "limit_req_zone $binary_remote_addr zone=ctrl_per_ip:10m rate=1r/s;" in main_conf


def test_nginx_conf_sse_proxy_security_and_header_inheritance() -> None:
    nginx_conf = (DOCKER_DIR / "nginx.conf").read_text(encoding="utf-8")
    locations = _extract_nginx_locations(nginx_conf)

    # Server-level strict CSP with connect-src 'self' & form-action 'none'
    csp_match = re.search(r'add_header\s+Content-Security-Policy\s+"([^"]+)"\s+always;', nginx_conf)
    assert csp_match is not None, "Missing server-level Content-Security-Policy"
    csp = csp_match.group(1)
    for directive in (
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "style-src 'self' 'unsafe-inline'",
        "connect-src 'self'",
        "img-src 'self' data:",
        "object-src 'none'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'none'",
    ):
        assert directive in csp, f"Missing CSP directive: {directive}"

    # No add_header inside any location block so server-level security headers are inherited
    for loc_name, loc_body in locations.items():
        assert "add_header" not in loc_body, (
            f"location {loc_name!r} defines add_header and would drop server security headers"
        )

    # Defense-in-depth block on /internal/
    assert "/internal/" in locations, "Missing location /internal/ block"
    assert "return 404;" in locations["/internal/"]

    # SSE stream location
    assert "= /api/stream" in locations, "Missing location = /api/stream block"
    sse_loc = locations["= /api/stream"]
    assert "limit_except GET" in sse_loc
    assert "limit_conn sse_per_ip 3;" in sse_loc
    assert "proxy_pass http://api:8000/api/stream;" in sse_loc
    assert "proxy_http_version 1.1;" in sse_loc
    assert 'proxy_set_header Connection "";' in sse_loc
    assert "proxy_set_header Host $host;" in sse_loc
    assert "proxy_buffering off;" in sse_loc
    assert "proxy_request_buffering off;" in sse_loc
    assert "proxy_cache off;" in sse_loc
    assert "gzip off;" in sse_loc
    assert "proxy_read_timeout 3600s;" in sse_loc

    # Control plane location
    assert "/api/control/" in locations, "Missing location /api/control/ block"
    ctrl_loc = locations["/api/control/"]
    assert "limit_except POST" in ctrl_loc
    assert "limit_req zone=ctrl_per_ip burst=3 nodelay;" in ctrl_loc
    assert "client_max_body_size 1k;" in ctrl_loc
    assert "proxy_pass http://api:8000;" in ctrl_loc
    assert "proxy_http_version 1.1;" in ctrl_loc
    assert "proxy_read_timeout 15s;" in ctrl_loc

    # General read-only API location
    assert "/api/" in locations, "Missing location /api/ block"
    api_loc = locations["/api/"]
    assert "limit_except GET HEAD" in api_loc
    assert "limit_req zone=api_per_ip burst=20 nodelay;" in api_loc
    assert "proxy_pass http://api:8000;" in api_loc
    assert "proxy_http_version 1.1;" in api_loc
    assert "proxy_read_timeout 15s;" in api_loc


def test_compose_hardening_isolation_and_zero_secrets() -> None:
    compose = (DOCKER_DIR / "docker-compose.dashboard.yml").read_text(encoding="utf-8")
    services = _extract_compose_services(compose)
    assert {"db", "flowable", "api", "web"}.issubset(services.keys()), (
        f"Expected db, flowable, api, web services; got {sorted(services.keys())}"
    )

    # Networks: docker_discovery (external) + hackathon_internal (internal: true)
    networks_block = _extract_yaml_top_section(compose, "networks")
    assert "docker_discovery:" in networks_block
    assert "external: true" in networks_block
    assert "hackathon_internal:" in networks_block
    assert "internal: true" in networks_block

    # Volumes: hackathon_pgdata named volume
    volumes_block = _extract_yaml_top_section(compose, "volumes")
    assert "hackathon_pgdata:" in volumes_block

    # Internal-only services: zero published ports, zero Traefik labels, hackathon_internal ONLY
    for svc_name in ("db", "flowable", "api"):
        svc = services[svc_name]
        assert "ports:" not in svc, f"{svc_name} must not publish host ports"
        assert "traefik." not in svc, f"{svc_name} must not have Traefik labels"
        assert _extract_service_networks(svc) == ["hackathon_internal"], (
            f"{svc_name} must connect ONLY to hackathon_internal"
        )
        assert "no-new-privileges:true" in svc
        assert "json-file" in svc
        assert 'max-size: "10m"' in svc
        assert 'max-file: "3"' in svc

    # db service specifics
    db_svc = services["db"]
    assert "postgres:17-alpine" in db_svc
    assert "./postgres-init:/docker-entrypoint-initdb.d:ro" in db_svc
    assert "hackathon_pgdata:/var/lib/postgresql/data" in db_svc
    assert "mem_limit: 512m" in db_svc
    assert 'cpus: "1.0"' in db_svc
    assert "shm_size: 128m" in db_svc
    assert "pids_limit: 128" in db_svc
    assert "shared_buffers=128MB" in db_svc
    assert "work_mem=8MB" in db_svc
    assert "max_connections=60" in db_svc
    assert "pg_isready -h 127.0.0.1" in db_svc
    assert "${POSTGRES_PASSWORD:?" in db_svc

    # flowable service specifics
    flw_svc = services["flowable"]
    assert "flowable/flowable-rest:7.1.0" in flw_svc
    assert "org.postgresql.Driver" in flw_svc
    assert "currentSchema=flowable" in flw_svc
    assert "FLOWABLE_REST_APP_ADMIN_USER_ID" in flw_svc
    assert "FLOWABLE_REST_APP_ADMIN_PASSWORD" in flw_svc
    assert "${FLOWABLE_PASSWORD:?" in flw_svc
    assert "${POSTGRES_PASSWORD:?" in flw_svc
    assert "-Xms256m -Xmx512m" in flw_svc
    assert "mem_limit: 768m" in flw_svc
    assert 'cpus: "1.0"' in flw_svc
    assert "pids_limit: 128" in flw_svc
    assert "service_healthy" in flw_svc
    assert "start_period: 45s" in flw_svc
    assert "/flowable-rest/" in flw_svc

    # api service specifics
    api_svc = services["api"]
    assert "Dockerfile.api" in api_svc
    assert 'user: "10001:10001"' in api_svc
    assert "read_only: true" in api_svc
    assert "cap_drop:" in api_svc
    assert "ALL" in api_svc
    assert "cap_add" not in api_svc
    assert "mem_limit: 512m" in api_svc
    assert 'cpus: "1.0"' in api_svc
    assert "pids_limit: 64" in api_svc
    assert "/tmp:size=32m,noexec,nosuid,nodev" in api_svc
    assert "volumes:" not in api_svc, "api must have zero writable local filesystem volumes"
    assert "http://flowable:8080/flowable-rest" in api_svc
    assert "http://api:8000" in api_svc
    assert "${INGEST_TOKEN:?" in api_svc
    assert "${INTERNAL_BPMN_TOKEN:?" in api_svc
    assert "urllib.request.urlopen('http://127.0.0.1:8000/api/health'" in api_svc

    # web service specifics (existing hardening preserved + dual network + Traefik flushinterval)
    web_svc = services["web"]
    assert "nginxinc/nginx-unprivileged:1.27-alpine" in web_svc
    assert "read_only: true" in web_svc
    assert "cap_drop:" in web_svc
    assert "cap_add" not in web_svc
    assert "no-new-privileges:true" in web_svc
    assert set(_extract_service_networks(web_svc)) == {"docker_discovery", "hackathon_internal"}
    assert "traefik.http.services.hackathon.loadbalancer.responseforwarding.flushinterval=100ms" in web_svc

    # Zero hardcoded passwords or tokens in YAML
    secret_env_re = re.compile(
        r"^\s*(?:-\s*)?([A-Z0-9_]*(?:PASSWORD|TOKEN|SECRET)[A-Z0-9_]*)\s*[:=]\s*(.+?)\s*$"
    )
    for line in compose.splitlines():
        m = secret_env_re.match(line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip().strip('"').strip("'")
        assert val.startswith("${") and val.endswith("}"), (
            f"Secret env {key} must be injected via ${{...}}, found literal {val!r}"
        )
        # Never embed a non-empty hardcoded default secret like :-changeme or :-test
        default_match = re.search(r":-(.+)\}$", val)
        assert default_match is None, f"Secret env {key} must not have a hardcoded default: {val!r}"


def test_postgres_init_sql_and_dockerfile_api_hardening() -> None:
    init_sql_path = DOCKER_DIR / "postgres-init" / "01-flowable-schema.sql"
    assert init_sql_path.is_file(), f"Missing {init_sql_path}"
    init_sql = init_sql_path.read_text(encoding="utf-8")
    assert "CREATE SCHEMA IF NOT EXISTS flowable;" in init_sql

    dockerfile_path = DOCKER_DIR / "Dockerfile.api"
    assert dockerfile_path.is_file(), f"Missing {dockerfile_path}"
    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    assert "python:3.12-slim" in dockerfile
    assert "10001" in dockerfile
    assert re.search(r"^USER\s+10001:10001\b", dockerfile, re.MULTILINE)
    assert "workflows/portfolio_monitor.bpmn20.xml" in dockerfile or "workflows" in dockerfile
    assert "uvicorn" in dockerfile
    assert "hackathon.server.app:build_app_from_env" in dockerfile
    assert "--factory" in dockerfile
    # Cap BLAS/OpenMP thread pools so pids_limit=64 does not abort OpenBLAS on high-core hosts
    assert "OPENBLAS_NUM_THREADS=1" in dockerfile
    assert "OMP_NUM_THREADS=1" in dockerfile


def test_ci_contract_pg_isready_uses_tcp_loopback() -> None:
    """ci/contract.sh must probe PG17 via TCP (-h 127.0.0.1) so initdb's temp Unix socket
    never causes a premature readiness break and silent failure during server restart."""
    contract = (REPO_ROOT / "ci" / "contract.sh").read_text(encoding="utf-8")
    pg_isready_lines = [line for line in contract.splitlines() if "pg_isready" in line]
    assert pg_isready_lines, "ci/contract.sh must check PostgreSQL readiness with pg_isready"
    for line in pg_isready_lines:
        assert "-h 127.0.0.1" in line, f"pg_isready must target TCP loopback: {line!r}"
    assert "pg_ready" in contract


# ---------------------------------------------------------------------------
# 2. E2E Live Smoke Helpers (InMemoryEventStore + PostgreSQL 17)
# ---------------------------------------------------------------------------


def _make_pg_store() -> tuple[PostgresStore, str]:
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set; skipping PostgreSQL 17 E2E smoke test")
    schema = f"test_e2e_{uuid.uuid4().hex[:12]}"
    store = PostgresStore(DATABASE_URL, schema=schema)
    store.init_schema()
    return store, schema


def _drop_pg_schema(schema: str) -> None:
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@pytest.fixture(params=["memory", "postgres"])
def e2e_store(request: pytest.FixtureRequest) -> Iterator[EventStore]:
    if request.param == "memory":
        store = InMemoryEventStore()
        store.init_schema()
        yield store
        store.close()
        return

    pg_store, schema = _make_pg_store()
    try:
        yield pg_store
    finally:
        pg_store.close()
        _drop_pg_schema(schema)


@asynccontextmanager
async def _open_asgi_sse(
    app: Any,
    path: str,
    *,
    headers: dict[str, str] | None = None,
) -> AsyncIterator[tuple[int, dict[str, str], AsyncIterator[str]]]:
    """Open live ASGI SSE stream so background broadcasts yield chunks immediately."""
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
        "client": ("127.0.0.1", 54321),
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
    await asyncio.wait_for(started.wait(), timeout=3.0)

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
            await asyncio.wait_for(task, timeout=1.5)
        except (TimeoutError, asyncio.CancelledError):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass


async def _read_sse_frame(line_iter: AsyncIterator[str], timeout: float = 5.0) -> dict[str, Any]:
    """Read the next non-comment SSE frame (`event`, `id`, `data`)."""
    event_name = "message"
    event_id: str | None = None
    data_lines: list[str] = []

    async def _next_line() -> str:
        return await asyncio.wait_for(anext(line_iter), timeout=timeout)

    while True:
        line = await _next_line()
        if line == "":
            if data_lines:
                raw_data = "\n".join(data_lines)
                return {
                    "event": event_name,
                    "id": event_id,
                    "data": json.loads(raw_data),
                }
            event_name = "message"
            event_id = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("id:"):
            event_id = line[len("id:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())


async def _collect_until(
    line_iter: AsyncIterator[str],
    predicate: Any,
    *,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for SSE condition; received={frames!r}")
        frame = await _read_sse_frame(line_iter, timeout=remaining)
        frames.append(frame)
        if predicate(frames):
            return frames


# ---------------------------------------------------------------------------
# 2. Full End-to-End Live Smoke (runs on memory in ci-light AND PG17 in ci-heavy)
# ---------------------------------------------------------------------------


def test_e2e_backfill_live_bpmn_sse_zoom_and_handoff(e2e_store: EventStore) -> None:
    """Full pipeline: backfill -> live ingest -> fast scorer -> BPMN -> SSE resume -> 5-preset zoom -> live handoff."""

    async def _run() -> None:
        now_ms = int(time.time() * 1000)
        cfg = ServerConfig(
            ingest_token=INGEST_SECRET,
            admin_token=ADMIN_SECRET,
            internal_bpmn_token=BPMN_SECRET,
            demo_generator_enabled=False,
            monitor_interval_s=0.0,
            retention_interval_s=0.0,
            scorer_debounce_s=0.0,
            scorer_window_ms=86_400_000,
        )
        rt = LiveRuntime(config=cfg, store=e2e_store)
        app = create_app(rt)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Historical multi-month backfill via generator -> POST /api/ingest/events?broadcast=false
                gen = LiveEventGenerator(
                    seed=2026,
                    scenario="baseline",
                    accounts=24,
                    start_ts_ms=now_ms - 6 * 3_600_000,
                )
                backfill_events = [
                    ev
                    for batch in gen.generate_backfill(
                        months=12,
                        accounts=24,
                        end_ts_ms=now_ms - 120_000,
                    )
                    for ev in batch
                ]
                assert len(backfill_events) >= 100

                # Also seed recent historical points spanning 6h and 15m so all 5 zoom presets are populated
                span_seed_events: list[TxnEvent] = []
                for offset_ms in (6 * 3_600_000 - 60_000, 3_600_000, 10 * 60_000, 3 * 60_000):
                    span_seed_events.extend(gen.next_batch(count=3, now_ms=now_ms - offset_ms))

                all_backfill = backfill_events + span_seed_events
                for i in range(0, len(all_backfill), 2000):
                    chunk = [ev.to_dict() for ev in all_backfill[i : i + 2000]]
                    r = await client.post(
                        "/api/ingest/events?broadcast=false",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": chunk},
                    )
                    assert r.status_code == 200, r.text
                    body = r.json()
                    assert body["accepted"] == len(chunk)
                    assert body["deduped"] == 0

                # 2. Open live SSE stream, verify hello, then ingest live generator ticks
                async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, hdrs, lines):
                    assert status == 200
                    assert hdrs.get("x-accel-buffering") == "no"
                    hello = await _read_sse_frame(lines)
                    assert hello["event"] == "hello"

                    live_batch_1 = gen.next_batch(count=4, now_ms=now_ms - 5_000)
                    r_live = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in live_batch_1]},
                    )
                    assert r_live.status_code == 200, r_live.text
                    assert r_live.json()["accepted"] == 4

                    # Fast scorer updated live account state without slow refit
                    states = rt.scorer.account_state_dicts()
                    assert len(states) > 0

                    # Verify live ticks streamed through LISTEN/NOTIFY
                    tick_frames = await _collect_until(
                        lines,
                        lambda fs: sum(1 for f in fs if f["event"] == "tick") >= 4,
                    )
                    received_ticks = [f for f in tick_frames if f["event"] == "tick"]
                    assert len(received_ticks) == 4
                    last_seen_seq = max(int(f["id"]) for f in received_ticks)

                    # 3. Execute BPMN control-plane sequence via /internal/bpmn/* callbacks
                    bpmn_ctx = {
                        "processInstanceId": "e2e-run-001",
                        "scenario": "baseline",
                        "trigger": "manual",
                    }
                    bpmn_headers = {"X-Internal-Bpmn-Token": BPMN_SECRET}
                    r_g = await client.post("/internal/bpmn/gather", headers=bpmn_headers, json=bpmn_ctx)
                    assert r_g.status_code == 200
                    r_v = await client.post("/internal/bpmn/validate_drift", headers=bpmn_headers, json=bpmn_ctx)
                    assert r_v.status_code == 200
                    r_rc = await client.post("/internal/bpmn/reclassify", headers=bpmn_headers, json=bpmn_ctx)
                    assert r_rc.status_code == 200
                    if r_v.json().get("driftSpike") or r_rc.json().get("newAlertCount", 0) > 0:
                        r_end = await client.post(
                            "/internal/bpmn/triage_alerts", headers=bpmn_headers, json=bpmn_ctx
                        )
                    else:
                        r_end = await client.post(
                            "/internal/bpmn/publish_snapshot", headers=bpmn_headers, json=bpmn_ctx
                        )
                    assert r_end.status_code == 200

                    # Verify bpmn_state & model_snapshot arrive on SSE
                    ctrl_frames = await _collect_until(
                        lines,
                        lambda fs: (
                            any(f["event"] == "bpmn_state" for f in fs)
                            and any(f["event"] == "model_snapshot" for f in fs)
                        ),
                    )
                    assert any(f["event"] == "bpmn_state" for f in ctrl_frames)
                    assert any(f["event"] == "model_snapshot" for f in ctrl_frames)

                # 4. Disconnect SSE, ingest 3 ticks while offline, reconnect with Last-Event-ID
                missed_batch = gen.next_batch(count=3, now_ms=now_ms - 2_000)
                r_missed = await client.post(
                    "/api/ingest/events?broadcast=true",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [ev.to_dict() for ev in missed_batch]},
                )
                assert r_missed.status_code == 200
                missed_wm = r_missed.json()["watermark_seq_id"]
                expected_missed_seqs = list(range(last_seen_seq + 1, missed_wm + 1))
                assert len(expected_missed_seqs) == 3

                async with _open_asgi_sse(
                    app,
                    "/api/stream?dim=ALL",
                    headers={"Last-Event-ID": str(last_seen_seq)},
                ) as (status, _hdrs, lines):
                    assert status == 200
                    replayed = await _collect_until(
                        lines,
                        lambda fs: sum(1 for f in fs if f["event"] == "tick") >= 3,
                    )
                    replayed_seqs = [int(f["id"]) for f in replayed if f["event"] == "tick"]
                    assert replayed_seqs == expected_missed_seqs
                    assert len(replayed_seqs) == len(set(replayed_seqs))

                # 5. Zoom-Out across all 5 presets: LIVE 60s (1s), 15m (10s), 6h (5m), 7d (1h), 12m (1d)
                query_now = max(now_ms, missed_batch[-1].ts_ms + 1_000)
                presets = [
                    (60_000, "1s"),
                    (15 * 60_000, "10s"),
                    (6 * 3_600_000, "5m"),
                    (7 * 86_400_000, "1h"),
                    (365 * 86_400_000, "1d"),
                ]
                for span_ms, expected_res in presets:
                    r_ser = await client.get(
                        "/api/series",
                        params={
                            "from": query_now - span_ms,
                            "to": query_now,
                            "bucket": "auto",
                            "dim": "ALL",
                            "max_points": 500,
                        },
                    )
                    assert r_ser.status_code == 200, r_ser.text
                    payload = r_ser.json()
                    assert payload["resolution"] == expected_res, (span_ms, payload["resolution"])
                    assert 1 <= len(payload["points"]) <= 500, (
                        f"Preset {expected_res} returned {len(payload['points'])} points"
                    )
                    assert payload["watermark_seq_id"] >= missed_wm

                # 6. Zoom-In Live Handoff: open SSE first, fetch 1s series, dedup by watermark_seq_id
                async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, _hdrs, lines):
                    assert status == 200
                    hello2 = await _read_sse_frame(lines)
                    assert hello2["event"] == "hello"

                    # Ingest 2 events BEFORE snapshot fetch, then 2 events AFTER snapshot fetch
                    pre_handoff = gen.next_batch(count=2, now_ms=now_ms - 1_000)
                    r_pre = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in pre_handoff]},
                    )
                    assert r_pre.status_code == 200

                    r_win = await client.get(
                        "/api/series",
                        params={
                            "from": now_ms - 60_000,
                            "to": now_ms,
                            "bucket": "auto",
                            "dim": "ALL",
                            "max_points": 300,
                        },
                    )
                    assert r_win.status_code == 200
                    handoff_wm = int(r_win.json()["watermark_seq_id"])

                    post_handoff = gen.next_batch(count=2, now_ms=now_ms)
                    r_post = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in post_handoff]},
                    )
                    assert r_post.status_code == 200
                    final_wm = int(r_post.json()["watermark_seq_id"])

                    buffered = await _collect_until(
                        lines,
                        lambda fs: sum(1 for f in fs if f["event"] == "tick") >= 4,
                    )
                    buffered_seqs = [int(f["id"]) for f in buffered if f["event"] == "tick"]
                    applied_after_handoff = [s for s in buffered_seqs if s > handoff_wm]
                    assert applied_after_handoff == list(range(handoff_wm + 1, final_wm + 1))
                    assert len(applied_after_handoff) == 2

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Real Flowable 7.1.0 + PostgreSQL 17 E2E Test (runs when BOTH env vars set)
# ---------------------------------------------------------------------------


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


@pytest.mark.skipif(
    not (DATABASE_URL and FLOWABLE_URL),
    reason="DATABASE_URL and FLOWABLE_URL must both be set for real Flowable + PG17 E2E test",
)
def test_e2e_real_flowable_and_postgres_control_plane_sse() -> None:
    """Real PG17 + Real Flowable 7.1.0 HTTP tasks -> /internal/bpmn/* -> LISTEN/NOTIFY -> SSE."""
    flowable_user = os.environ.get("FLOWABLE_USER", "rest-admin")
    flowable_pass = os.environ.get("FLOWABLE_PASSWORD") or os.environ.get("FLOWABLE_PASS", "test")
    callback_host = os.environ.get("FLOWABLE_CALLBACK_HOST", "host.docker.internal")

    # Verify Flowable ACT_* tables live in isolated `flowable` schema on PG17
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'flowable' AND table_name LIKE 'act_%'"
        ).fetchone()
        assert row is not None and int(row[0]) > 0, (
            "Expected Flowable ACT_* tables isolated in PostgreSQL schema 'flowable'"
        )

    schema = f"test_e2e_flw_{uuid.uuid4().hex[:12]}"
    pg_store = PostgresStore(DATABASE_URL, schema=schema)
    pg_store.init_schema()
    port = _free_tcp_port()

    cfg = ServerConfig(
        database_url=DATABASE_URL,
        flowable_url=FLOWABLE_URL,
        flowable_user=flowable_user,
        flowable_password=flowable_pass,
        api_internal_url=f"http://{callback_host}:{port}",
        ingest_token=INGEST_SECRET,
        admin_token=ADMIN_SECRET,
        internal_bpmn_token=BPMN_SECRET,
        demo_generator_enabled=False,
        monitor_interval_s=0.0,
        retention_interval_s=0.0,
        scorer_debounce_s=0.0,
        scorer_window_ms=86_400_000,
    )
    rt = LiveRuntime(config=cfg, store=pg_store)
    app = create_app(rt)

    uv_config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    async def _exercise() -> None:
        base_url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            # Wait for uvicorn server startup
            for _ in range(60):
                try:
                    hr = await client.get("/api/health")
                    if hr.status_code == 200:
                        health_body = hr.json()
                        assert health_body["db"] == "ok"
                        assert health_body["flowable"] == "ok"
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("Local uvicorn server did not become healthy in time")

            # Seed events into PG17 via /api/ingest/events
            now_ms = int(time.time() * 1000)
            gen = LiveEventGenerator(seed=2026, scenario="baseline", accounts=16)
            seed_events = [
                ev
                for batch in gen.generate_backfill(months=2, accounts=16, end_ts_ms=now_ms - 5_000)
                for ev in batch
            ]
            seed_events.extend(gen.next_batch(count=6, now_ms=now_ms))
            r_ing = await client.post(
                "/api/ingest/events?broadcast=false",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": [ev.to_dict() for ev in seed_events]},
            )
            assert r_ing.status_code == 200, r_ing.text

            # Connect real SSE client over TCP to observe PG LISTEN/NOTIFY fan-out from Flowable
            collected: list[dict[str, Any]] = []
            sse_ready = asyncio.Event()
            sse_done = asyncio.Event()

            async def _sse_reader() -> None:
                async with client.stream("GET", "/api/stream?dim=ALL", timeout=30.0) as resp:
                    assert resp.status_code == 200
                    ev_name = "message"
                    data_buf: list[str] = []
                    async for raw_line in resp.aiter_lines():
                        if raw_line == "":
                            if data_buf:
                                frame = {
                                    "event": ev_name,
                                    "data": json.loads("\n".join(data_buf)),
                                }
                                collected.append(frame)
                                if ev_name == "hello":
                                    sse_ready.set()
                                has_bpmn = any(f["event"] == "bpmn_state" for f in collected)
                                has_snap = any(f["event"] == "model_snapshot" for f in collected)
                                if has_bpmn and has_snap:
                                    sse_done.set()
                                    return
                                data_buf.clear()
                            ev_name = "message"
                            continue
                        if raw_line.startswith(":"):
                            continue
                        if raw_line.startswith("event:"):
                            ev_name = raw_line[len("event:") :].strip()
                        elif raw_line.startswith("data:"):
                            data_buf.append(raw_line[len("data:") :].strip())

            reader_task = asyncio.create_task(_sse_reader())
            try:
                await asyncio.wait_for(sse_ready.wait(), timeout=10.0)

                # Trigger REAL Flowable 7.1.0 portfolioMonitor via /api/control/bpmn/trigger
                r_trig = await client.post(
                    "/api/control/bpmn/trigger",
                    headers={"X-Admin-Token": ADMIN_SECRET},
                    json={"scenario": "baseline"},
                )
                assert r_trig.status_code == 200, r_trig.text
                trig_body = r_trig.json()
                assert trig_body["mode"] == "flowable", trig_body
                run_id = trig_body["run_id"]
                assert isinstance(run_id, str) and len(run_id) > 0

                # Wait for SSE delivery of bpmn_state + model_snapshot via real PG LISTEN/NOTIFY
                await asyncio.wait_for(sse_done.wait(), timeout=20.0)
            finally:
                reader_task.cancel()
                try:
                    await reader_task
                except asyncio.CancelledError:
                    pass

            # Verify Flowable historic activity trace executed real HTTP callbacks
            async with FlowableClient(
                FLOWABLE_URL, username=flowable_user, password=flowable_pass
            ) as flw:
                trace = await flw.get_process_trace(run_id)
                activity_ids = [item["activity_id"] for item in trace]
                for expected_id in (
                    "startMonitor",
                    "gather_window",
                    "validate_and_drift",
                    "reclassify_portfolio",
                    "alert_or_drift_gate",
                ):
                    assert expected_id in activity_ids, (
                        f"Missing {expected_id} in Flowable trace: {activity_ids}"
                    )
                assert (
                    "publish_snapshot" in activity_ids or "triage_alerts" in activity_ids
                ), f"Neither terminal task executed in trace: {activity_ids}"

            bpmn_frames = [f for f in collected if f["event"] == "bpmn_state"]
            snap_frames = [f for f in collected if f["event"] == "model_snapshot"]
            assert len(bpmn_frames) >= 4
            assert len(snap_frames) >= 1

    try:
        asyncio.run(_exercise())
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        pg_store.close()
        _drop_pg_schema(schema)
