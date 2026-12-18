"""Starlette ASGI application for live streaming, ingest, series, and Flowable callbacks."""

from __future__ import annotations

import hmac
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import anyio
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from hackathon.live_contracts import (
    ALLOWED_RESOLUTIONS,
    ALLOWED_SCENARIOS,
    MAX_SERIES_POINTS,
    ControlCommand,
    FraudWaveCommand,
    SeriesResponse,
    TxnEvent,
    select_resolution_for_span,
)
from hackathon.server.auth import (
    INSPECTOR_SESSION_COOKIE_NAME,
    PGADMIN_SESSION_COOKIE_NAME,
    PGADMIN_SSO_COOKIE_NAME,
    ROLE_GROUPS,
    SESSION_COOKIE_NAME,
    AuthUser,
    derive_pgadmin_webserver_secret,
    role_at_least,
    shared_cookie_domain,
)
from hackathon.server.runtime import ALLOWED_SPEEDUPS, LiveRuntime, ServerConfig
from hackathon.server.sse import SSE_HEADERS, validate_dim_key
from hackathon.server.vlm_gate import MAX_VLM_MESSAGES, MAX_VLM_PROMPT_CHARS
from hackathon.workflow import FlowableError

# Operational payload caps documented in SPEC.md [API-1].
MAX_CONTROL_BODY_BYTES: int = 1024
MAX_INGEST_BODY_BYTES: int = 4 * 1024 * 1024
MAX_INGEST_EVENTS: int = 5000
MAX_BPMN_BODY_BYTES: int = 256 * 1024
MAX_EPOCH_MS: int = 4_102_444_800_000  # 2100-01-01T00:00:00Z operational upper bound
_ENTITY_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def _verify_token(request: Request, header_name: str, expected_secret: str) -> JSONResponse | None:
    """Fail-closed constant-time token verification (403 unset/bad, 401 missing)."""
    if not expected_secret:
        return JSONResponse({"error": "endpoint_disabled"}, status_code=403)
    provided = request.headers.get(header_name)
    if not provided:
        return JSONResponse({"error": "missing_auth_token"}, status_code=401)
    if not hmac.compare_digest(provided.encode("utf-8"), expected_secret.encode("utf-8")):
        return JSONResponse({"error": "invalid_auth_token"}, status_code=403)
    return None


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes | JSONResponse:
    """Read request body up to ``max_bytes`` or return HTTP 413 immediately."""
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            if int(raw_len) > max_bytes:
                return JSONResponse({"error": "payload_too_large"}, status_code=413)
        except ValueError:
            return JSONResponse({"error": "invalid_content_length"}, status_code=400)

    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            return JSONResponse({"error": "payload_too_large"}, status_code=413)
    return bytes(buf)


def _parse_int_param(
    raw: str | None,
    name: str,
    *,
    min_val: int = 0,
    max_val: int | None = None,
) -> int:
    if raw is None or not raw.strip():
        raise ValueError(f"missing required parameter: {name}")
    val = int(raw.strip())
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _parse_bool_param(raw: str | None, default: bool = True) -> bool:
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"true", "1"}:
        return True
    if norm in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean parameter: {raw!r}")


def _parse_ingest_events(body: bytes, content_type: str) -> list[dict[str, Any]]:
    text = body.decode("utf-8").strip()
    if not text:
        raise ValueError("empty ingest payload")

    is_ndjson = "ndjson" in content_type.lower()
    if not is_ndjson:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            is_ndjson = True
        else:
            if isinstance(parsed, dict) and isinstance(parsed.get("events"), list):
                items = parsed["events"]
            else:
                raise TypeError("JSON ingest payload must be an object with an 'events' list")
            if not all(isinstance(item, dict) for item in items):
                raise TypeError("each entry in 'events' must be a JSON object")
            return items

    # NDJSON fallback / explicit application/x-ndjson
    items_nd: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on NDJSON line {line_no}") from exc
        if not isinstance(obj, dict):
            raise TypeError(f"NDJSON line {line_no} must be a JSON object")
        items_nd.append(obj)
    return items_nd


def create_app(
    runtime: LiveRuntime | None = None,
    *,
    config: ServerConfig | None = None,
    local_synthetic_review: bool = False,
) -> Starlette:
    """Create the Starlette ASGI application wired to a LiveRuntime."""
    rt = runtime if runtime is not None else LiveRuntime(config=config)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        await rt.start()
        try:
            yield
        finally:
            await rt.stop()

    def _resolve_user(request: Request) -> AuthUser | None:
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        user = rt.auth.verify_session_cookie(cookie_val)
        if user is not None:
            return user
        if rt.config.admin_token:
            provided = request.headers.get("x-admin-token")
            if provided and hmac.compare_digest(
                provided.encode("utf-8"), rt.config.admin_token.encode("utf-8")
            ):
                return AuthUser(
                    username="admin-token",
                    role="ADMIN",
                    groups=ROLE_GROUPS["ADMIN"],
                    source="admin-token",
                    exp_ts=int(time.time()) + 3600,
                )
        return None

    def _require_role(
        request: Request, min_role: str = "OPERATOR"
    ) -> tuple[AuthUser | None, JSONResponse | None]:
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        if cookie_val:
            user = rt.auth.verify_session_cookie(cookie_val)
            if user is not None:
                if role_at_least(user.role, min_role):
                    return user, None
                return None, JSONResponse(
                    {"error": f"requires role {min_role} or higher (current: {user.role})"},
                    status_code=403,
                )
        token_err = _verify_token(request, "x-admin-token", rt.config.admin_token)
        if token_err is not None:
            return None, token_err
        return (
            AuthUser(
                username="admin-token",
                role="ADMIN",
                groups=ROLE_GROUPS["ADMIN"],
                source="admin-token",
                exp_ts=int(time.time()) + 3600,
            ),
            None,
        )

    async def health_endpoint(_request: Request) -> JSONResponse:
        db_ok = await anyio.to_thread.run_sync(rt.store.health_check)
        flowable_st = await rt.flowable_status()
        canonical_accounts = 0
        if db_ok:
            summary = await anyio.to_thread.run_sync(rt.store.canonical_dataset_summary)
            canonical_accounts = int(summary["counts"]["accounts"])
        status_code = 200 if db_ok else 503
        sim = rt.sim_status()
        return JSONResponse(
            {
                "status": "ok" if db_ok else "degraded",
                "db": "ok" if db_ok else "error",
                "flowable": flowable_st,
                "server_ts_ms": int(time.time() * 1000),
                "scenario": rt.scenario,
                "sse_clients": rt.sse_hub.client_count,
                "fraud_surge_state": rt.fraud_surge_monitor.state,
                "canonical_accounts": canonical_accounts,
                "speedup": sim["speedup"],
                "sim_date": sim["sim_date"],
                "inspector_public_url": rt.config.inspector_public_url,
                "pgadmin_public_url": rt.config.pgadmin_public_url,
            },
            status_code=status_code,
        )

    async def dataset_summary_endpoint(_request: Request) -> JSONResponse:
        summary = await anyio.to_thread.run_sync(rt.store.canonical_dataset_summary)
        return JSONResponse({**summary, "server_ts_ms": int(time.time() * 1000)})

    async def reference_mccs_endpoint(_request: Request) -> JSONResponse:
        ref = await anyio.to_thread.run_sync(rt.store.fetch_merchant_categories)
        return JSONResponse(ref)

    pulse_lock = anyio.Lock()
    pulse_cached = None
    pulse_until = 0.0

    async def pulse_endpoint(request: Request) -> JSONResponse:
        from hackathon.eval.pulse import live_review
        from hackathon.store import InMemoryEventStore

        nonlocal pulse_cached, pulse_until
        local_demo = (
            local_synthetic_review and rt.config.demo_generator_enabled
            and isinstance(rt.store, InMemoryEventStore)
            and not rt.config.ingest_token and not rt.config.database_url
            and request.client is not None and request.client.host in {"127.0.0.1", "::1"}
        )
        if not local_demo and _resolve_user(request) is None:
            return JSONResponse({"error": "sign_in_required"}, status_code=401)
        async with pulse_lock:
            if pulse_cached is None or time.monotonic() >= pulse_until:
                pulse_cached = await anyio.to_thread.run_sync(live_review, rt.store)
                pulse_until = time.monotonic() + (10 if pulse_cached["status"] == "ready" else 0)
            return JSONResponse(pulse_cached, headers={"Cache-Control": "no-store"})

    async def snapshot_endpoint(request: Request) -> JSONResponse:
        try:
            alerts_lim = (
                min(200, _parse_int_param(request.query_params.get("alerts_limit"), "alerts_limit", min_val=1))
                if "alerts_limit" in request.query_params
                else 50
            )
            bpmn_lim = (
                min(200, _parse_int_param(request.query_params.get("bpmn_limit"), "bpmn_limit", min_val=1))
                if "bpmn_limit" in request.query_params
                else 50
            )
            fraud_lim = (
                min(200, _parse_int_param(request.query_params.get("fraud_limit"), "fraud_limit", min_val=1))
                if "fraud_limit" in request.query_params
                else 50
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        def _fetch_all() -> tuple[Any, list[Any], list[Any], int, Any, list[Any]]:
            snap = rt.store.latest_snapshot()
            alerts = rt.store.recent_alerts(limit=alerts_lim)
            bpmn = rt.store.recent_bpmn_events(limit=bpmn_lim)
            wm = rt.store.current_watermark()
            fraud_surge = rt.store.latest_fraud_surge()
            recent_fraud = rt.store.recent_fraud_events(limit=fraud_lim)
            return snap, alerts, bpmn, wm, fraud_surge, recent_fraud

        snap, alerts, bpmn, wm, fraud_surge, recent_fraud = await anyio.to_thread.run_sync(
            _fetch_all
        )
        return JSONResponse(
            {
                "snapshot": snap.to_dict() if snap is not None else None,
                "alerts": [a.to_dict() for a in alerts],
                "bpmn_trace": [b.to_dict() for b in bpmn],
                "watermark_seq_id": wm,
                "server_ts_ms": int(time.time() * 1000),
                "scenario": rt.scenario,
                "fraud_surge": fraud_surge.to_dict() if fraud_surge is not None else None,
                "recent_fraud": [ev.to_dict() for _seq, ev in recent_fraud],
                "active_wave_until_ms": rt.generator.active_wave_until_ms,
            }
        )

    async def series_endpoint(request: Request) -> JSONResponse:
        qp = request.query_params
        now_ms = int(time.time() * 1000)
        try:
            from_ms = _parse_int_param(qp.get("from"), "from", min_val=0, max_val=MAX_EPOCH_MS)
            raw_to = qp.get("to", "now").strip()
            to_ms = (
                now_ms
                if raw_to.lower() == "now"
                else _parse_int_param(raw_to, "to", min_val=0, max_val=MAX_EPOCH_MS)
            )
            if from_ms >= to_ms:
                raise ValueError(f"from ({from_ms}) must be strictly less than to ({to_ms})")

            bucket = qp.get("bucket", "auto").strip()
            if bucket == "auto":
                resolution = select_resolution_for_span(to_ms - from_ms)
            elif bucket in ALLOWED_RESOLUTIONS:
                resolution = bucket
            else:
                raise ValueError(
                    f"bucket must be 'auto' or one of {ALLOWED_RESOLUTIONS}, got {bucket!r}"
                )

            dim = validate_dim_key(qp.get("dim", "ALL").strip())
            max_points_raw = qp.get("max_points", "300")
            max_points = min(
                MAX_SERIES_POINTS,
                _parse_int_param(max_points_raw, "max_points", min_val=1),
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        series = await anyio.to_thread.run_sync(
            rt.store.query_series, from_ms, to_ms, resolution, dim, max_points
        )
        spc = rt.fraud_surge_monitor.spc_params()
        enriched = SeriesResponse(
            resolution=series.resolution,
            bucket_ms=series.bucket_ms,
            watermark_seq_id=series.watermark_seq_id,
            truncated=series.truncated,
            points=series.points,
            server_ts_ms=series.server_ts_ms,
            baseline_fraud_rate=float(spc["baseline_fraud_rate"]),
            ucl_warn=float(spc["ucl_warn"]),
            ucl_crit=float(spc["ucl_crit"]),
        )
        return JSONResponse(enriched.to_dict())

    async def stream_endpoint(request: Request) -> Response:
        qp = request.query_params
        try:
            dim = validate_dim_key(qp.get("dim", "ALL").strip())
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        raw_last_id = request.headers.get("last-event-id")
        if raw_last_id is None or not raw_last_id.strip():
            raw_last_id = qp.get("last_event_id")

        last_event_id: int | None = None
        if raw_last_id is not None and raw_last_id.strip():
            try:
                last_event_id = _parse_int_param(raw_last_id, "last_event_id", min_val=0)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)

        sub = rt.sse_hub.register(dim=dim)
        if sub is None:
            return JSONResponse(
                {"error": "sse_client_limit_reached"},
                status_code=503,
                headers={"Retry-After": "5"},
            )

        return StreamingResponse(
            rt.sse_hub.stream(sub, last_event_id=last_event_id),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    async def ingest_events_endpoint(request: Request) -> JSONResponse:
        auth_err = _verify_token(request, "x-ingest-token", rt.config.ingest_token)
        if auth_err is not None:
            return auth_err

        try:
            broadcast = _parse_bool_param(request.query_params.get("broadcast"), default=True)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        body = await _read_bounded_body(request, MAX_INGEST_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body

        try:
            raw_items = _parse_ingest_events(body, request.headers.get("content-type", ""))
        except (UnicodeDecodeError, ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        if len(raw_items) > MAX_INGEST_EVENTS:
            return JSONResponse(
                {"error": f"batch exceeds max {MAX_INGEST_EVENTS} events"},
                status_code=400,
            )

        events: list[TxnEvent] = []
        try:
            for item in raw_items:
                events.append(TxnEvent.from_dict(item))
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse({"error": f"invalid event payload: {exc}"}, status_code=400)

        result = await anyio.to_thread.run_sync(
            lambda: rt.ingest_events(events, broadcast=broadcast)
        )
        return JSONResponse(
            {
                "accepted": result.accepted,
                "deduped": result.deduped,
                "watermark_seq_id": result.watermark_seq_id,
            }
        )

    _bpmn_dispatch = {
        "gather": rt.bpmn_handlers.handle_gather,
        "validate_drift": rt.bpmn_handlers.handle_validate_drift,
        "reclassify": rt.bpmn_handlers.handle_reclassify,
        "publish_snapshot": rt.bpmn_handlers.handle_publish_snapshot,
        "triage_alerts": rt.bpmn_handlers.handle_triage_alerts,
    }

    async def internal_bpmn_endpoint(request: Request) -> JSONResponse:
        auth_err = _verify_token(request, "x-internal-bpmn-token", rt.config.internal_bpmn_token)
        if auth_err is not None:
            return auth_err

        action = str(request.path_params.get("action", ""))
        handler = _bpmn_dispatch.get(action)
        if handler is None:
            return JSONResponse({"error": f"unknown bpmn action: {action!r}"}, status_code=404)

        body = await _read_bounded_body(request, MAX_BPMN_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body

        payload: dict[str, Any]
        if not body.strip():
            payload = {}
        else:
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
            if not isinstance(parsed, dict):
                return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
            payload = parsed

        result = await anyio.to_thread.run_sync(handler, payload)
        return JSONResponse(result)

    async def control_scenario_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_role(request, "OPERATOR")
        if auth_err is not None:
            return auth_err

        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body

        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)

        try:
            cmd = ControlCommand(
                action="switch_scenario",
                scenario=parsed.get("scenario"),
                params={k: v for k, v in parsed.items() if k != "scenario"},
            )
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        assert cmd.scenario is not None
        new_scenario = rt.switch_scenario(cmd.scenario)
        resp_body: dict[str, Any] = {
            "status": "ok",
            "scenario": new_scenario,
            "server_ts_ms": int(time.time() * 1000),
        }
        if parsed.get("trigger_bpmn") is True:
            resp_body["bpmn"] = await rt.trigger_bpmn(
                trigger="scenario_switch", scenario=new_scenario
            )
        return JSONResponse(resp_body)

    async def control_bpmn_trigger_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_role(request, "OPERATOR")
        if auth_err is not None:
            return auth_err

        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body

        parsed: dict[str, Any]
        if not body.strip():
            parsed = {}
        else:
            try:
                raw_parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
            if not isinstance(raw_parsed, dict):
                return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
            parsed = raw_parsed

        scenario = parsed.get("scenario")
        if scenario is not None and (not isinstance(scenario, str) or scenario not in ALLOWED_SCENARIOS):
            return JSONResponse(
                {"error": f"scenario must be one of {ALLOWED_SCENARIOS}"},
                status_code=400,
            )

        trigger = parsed.get("trigger", "manual")
        if not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 64:
            return JSONResponse({"error": "trigger must be a non-empty string <= 64 chars"}, status_code=400)

        info = await rt.trigger_bpmn(trigger=trigger.strip(), scenario=scenario)
        return JSONResponse(
            {
                "status": "ok",
                **info,
                "server_ts_ms": int(time.time() * 1000),
            }
        )

    async def control_fraud_wave_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_role(request, "OPERATOR")
        if auth_err is not None:
            return auth_err

        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body

        parsed: dict[str, Any]
        if not body.strip():
            parsed = {}
        else:
            try:
                raw_parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
            if not isinstance(raw_parsed, dict):
                return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
            parsed = raw_parsed

        try:
            cmd = FraudWaveCommand.from_dict(parsed)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        info = rt.trigger_fraud_wave(
            signature_mix=cmd.signature_mix,
            duration_s=cmd.duration_s,
            intensity=cmd.intensity,
        )
        return JSONResponse(
            {
                "status": "ok",
                **info,
                "server_ts_ms": int(time.time() * 1000),
            }
        )

    async def control_fraud_wave_stop_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_role(request, "OPERATOR")
        if auth_err is not None:
            return auth_err

        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body

        info = rt.stop_fraud_wave()
        return JSONResponse(
            {
                "status": "ok",
                **info,
                "server_ts_ms": int(time.time() * 1000),
            }
        )

    # -----------------------------------------------------------------------
    # Auth (Process Inspector backed), User Profiles, Clearing, Speedup, Tasks, Inspector
    # -----------------------------------------------------------------------

    def _sso_cookie_domain(request: Request) -> str | None:
        req_host = (
            request.headers.get("x-forwarded-host")
            or request.headers.get("host")
            or request.url.hostname
            or ""
        )
        for pub_url in (rt.config.inspector_public_url, rt.config.pgadmin_public_url):
            if pub_url:
                target_host = urlparse(pub_url).hostname or ""
                dom = shared_cookie_domain(req_host, target_host)
                if dom:
                    return dom
        return None

    def _is_https_request(request: Request) -> bool:
        return (
            request.headers.get("x-forwarded-proto", "").lower() == "https"
            or request.url.scheme == "https"
        )

    async def auth_login_endpoint(request: Request) -> JSONResponse:
        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
        username = str(parsed.get("username", "")).strip()
        password = str(parsed.get("password", ""))
        user, inspector_jsid = await rt.auth.authenticate_with_session(username, password)
        if user is None:
            return JSONResponse({"error": "invalid credentials"}, status_code=401)

        existing = await anyio.to_thread.run_sync(rt.store.get_user_profile, user.username)
        if existing is None:
            profile = await anyio.to_thread.run_sync(
                rt.store.upsert_user_profile,
                {
                    "username": user.username,
                    "display_name": user.username.title(),
                    "email": f"{user.username}@hackathon.local",
                    "role": user.role,
                    "theme": "light",
                    "default_speedup": 1,
                    "notes": "",
                },
            )
        else:
            existing["role"] = user.role
            profile = await anyio.to_thread.run_sync(rt.store.upsert_user_profile, existing)

        cookie_val = rt.auth.issue_session_cookie(user)
        resp = JSONResponse({"status": "ok", "user": user.to_dict(), "profile": profile})
        is_https = _is_https_request(request)
        resp.set_cookie(
            SESSION_COOKIE_NAME,
            cookie_val,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
            max_age=12 * 3600,
        )
        cookie_domain = _sso_cookie_domain(request)
        if cookie_domain:
            resp.set_cookie(
                PGADMIN_SSO_COOKIE_NAME,
                cookie_val,
                domain=cookie_domain,
                httponly=True,
                samesite="lax",
                secure=is_https,
                path="/",
                max_age=12 * 3600,
            )
        if inspector_jsid and cookie_domain:
            resp.set_cookie(
                INSPECTOR_SESSION_COOKIE_NAME,
                inspector_jsid,
                domain=cookie_domain,
                httponly=True,
                samesite="lax",
                secure=is_https,
                path="/",
            )
        return resp

    async def auth_logout_endpoint(request: Request) -> JSONResponse:
        jsid = request.cookies.get(INSPECTOR_SESSION_COOKIE_NAME)
        if jsid:
            await rt.auth.logout_inspector_session(jsid)
        resp = JSONResponse({"status": "ok"})
        resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
        cookie_domain = _sso_cookie_domain(request)
        if cookie_domain:
            resp.delete_cookie(INSPECTOR_SESSION_COOKIE_NAME, path="/", domain=cookie_domain)
            resp.delete_cookie(PGADMIN_SSO_COOKIE_NAME, path="/", domain=cookie_domain)
            resp.delete_cookie(PGADMIN_SESSION_COOKIE_NAME, path="/", domain=cookie_domain)
        return resp

    async def auth_me_endpoint(request: Request) -> JSONResponse:
        user = _resolve_user(request)
        if user is None:
            return JSONResponse({"authenticated": False, "user": None, "profile": None})
        profile = await anyio.to_thread.run_sync(rt.store.get_user_profile, user.username)
        if profile is None:
            profile = {
                "username": user.username,
                "display_name": user.username.title(),
                "email": f"{user.username}@hackathon.local",
                "role": user.role,
                "theme": "light",
                "default_speedup": 1,
                "notes": "",
            }
        resp = JSONResponse({"authenticated": True, "user": user.to_dict(), "profile": profile})
        cookie_domain = _sso_cookie_domain(request)
        raw_sess = request.cookies.get(SESSION_COOKIE_NAME)
        if cookie_domain and raw_sess and PGADMIN_SSO_COOKIE_NAME not in request.cookies:
            resp.set_cookie(
                PGADMIN_SSO_COOKIE_NAME,
                raw_sess,
                domain=cookie_domain,
                httponly=True,
                samesite="lax",
                secure=_is_https_request(request),
                path="/",
                max_age=12 * 3600,
            )
        return resp

    async def pgadmin_sso_endpoint(request: Request) -> Response:
        sso_tok = (
            request.cookies.get(PGADMIN_SSO_COOKIE_NAME)
            or request.cookies.get(SESSION_COOKIE_NAME)
        )
        user = rt.auth.verify_session_cookie(sso_tok)
        cookie_domain = _sso_cookie_domain(request)
        if user is None:
            accept = request.headers.get("accept", "").lower()
            if "text/html" in accept:
                proto = "https" if _is_https_request(request) else "http"
                fwd_host = (
                    request.headers.get("x-forwarded-host")
                    or request.headers.get("host")
                    or ""
                ).split(":", 1)[0].strip().lower()
                if fwd_host.startswith("pgadmin-"):
                    dash_host = fwd_host[len("pgadmin-") :]
                elif cookie_domain:
                    dash_host = f"hackathon.{cookie_domain}"
                else:
                    dash_host = fwd_host
                loc = f"{proto}://{dash_host}/#live" if dash_host else "/#live"
                return Response(
                    status_code=302,
                    headers={"Location": loc, "Cache-Control": "no-store"},
                )
            return JSONResponse(
                {"error": "authentication required"},
                status_code=401,
                headers={"Cache-Control": "no-store"},
            )
        if not role_at_least(user.role, "OPERATOR"):
            return JSONResponse(
                {"error": f"requires role OPERATOR or higher (current: {user.role})"},
                status_code=403,
                headers={"Cache-Control": "no-store"},
            )
        email_domain = cookie_domain or "naumann.cloud"
        pgadmin_user = (
            f"admin@{email_domain}" if user.role.upper() == "ADMIN" else f"operator@{email_domain}"
        )
        secret_seed = rt.config.internal_bpmn_token or rt.config.session_secret
        ws_secret = derive_pgadmin_webserver_secret(secret_seed) if secret_seed else ""
        return JSONResponse(
            {"status": "ok", "pgadmin_user": pgadmin_user, "role": user.role},
            headers={
                "X-Forwarded-User": pgadmin_user,
                "X-Pgadmin-Webserver-Secret": ws_secret,
                "Cache-Control": "no-store",
            },
        )

    async def profile_endpoint(request: Request) -> JSONResponse:
        user = _resolve_user(request)
        if user is None:
            return JSONResponse({"error": "authentication required"}, status_code=401)
        if request.method == "GET":
            prof = await anyio.to_thread.run_sync(rt.store.get_user_profile, user.username)
            if prof is None:
                prof = await anyio.to_thread.run_sync(
                    rt.store.upsert_user_profile,
                    {
                        "username": user.username,
                        "display_name": user.username.title(),
                        "email": f"{user.username}@hackathon.local",
                        "role": user.role,
                    },
                )
            return JSONResponse({"profile": prof, "user": user.to_dict()})

        body = await _read_bounded_body(request, 4096)
        if isinstance(body, JSONResponse):
            return body
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
        speedup_raw = parsed.get("default_speedup", 1)
        try:
            default_speedup = int(speedup_raw)
        except (TypeError, ValueError):
            return JSONResponse({"error": "default_speedup must be an integer"}, status_code=400)
        if default_speedup not in ALLOWED_SPEEDUPS:
            return JSONResponse(
                {"error": f"default_speedup must be one of {ALLOWED_SPEEDUPS}"}, status_code=400
            )
        updated = await anyio.to_thread.run_sync(
            rt.store.upsert_user_profile,
            {
                "username": user.username,
                "display_name": str(parsed.get("display_name") or user.username.title())[:80],
                "email": str(parsed.get("email") or "")[:120],
                "role": user.role,
                "theme": str(parsed.get("theme") or "light"),
                "default_speedup": default_speedup,
                "notes": str(parsed.get("notes") or "")[:500],
            },
        )
        return JSONResponse({"status": "ok", "profile": updated})

    def _require_authenticated(request: Request) -> tuple[AuthUser | None, JSONResponse | None]:
        user = _resolve_user(request)
        if user is None:
            return None, JSONResponse({"error": "authentication required"}, status_code=401)
        return user, None

    async def clearing_status_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        lim = 15
        if "limit" in request.query_params:
            try:
                lim = min(100, _parse_int_param(request.query_params.get("limit"), "limit", min_val=1))
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        summary = await anyio.to_thread.run_sync(lambda: rt.store.clearing_summary(limit=lim))
        return JSONResponse({**summary, "sim": rt.sim_status()})

    async def clearing_run_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_role(request, "OPERATOR")
        if auth_err is not None:
            return auth_err
        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body
        parsed: dict[str, Any] = {}
        if body.strip():
            try:
                raw_p = json.loads(body.decode("utf-8"))
                if isinstance(raw_p, dict):
                    parsed = raw_p
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        batch = await rt.run_daily_clearing(
            clearing_date=parsed.get("clearing_date"),
            inject_exception=bool(parsed.get("inject_exception", False)),
        )
        summary = await anyio.to_thread.run_sync(lambda: rt.store.clearing_summary(limit=10))
        return JSONResponse({"status": "ok", "batch": batch, "summary": summary, "sim": rt.sim_status()})

    async def sim_status_endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(rt.sim_status())

    async def sim_speedup_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_role(request, "OPERATOR")
        if auth_err is not None:
            return auth_err
        body = await _read_bounded_body(request, MAX_CONTROL_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body
        try:
            parsed = json.loads(body.decode("utf-8"))
            speedup = int(parsed.get("speedup"))
            sim = rt.set_speedup(speedup)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"status": "ok", **sim})

    async def tasks_list_endpoint(request: Request) -> JSONResponse:
        user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        assert user is not None
        mine = request.query_params.get("mine") in {"1", "true"}
        unassigned = request.query_params.get("unassigned") in {"1", "true"}
        assignee = user.username if mine else None
        tasks = await rt.list_tasks(assignee=assignee, unassigned=unassigned, size=50)
        return JSONResponse(
            {
                "tasks": tasks,
                "count": len(tasks),
                "server_ts_ms": int(time.time() * 1000),
            }
        )

    async def task_action_endpoint(request: Request) -> JSONResponse:
        user, auth_err = _require_role(request, "RESPONDER")
        if auth_err is not None:
            return auth_err
        assert user is not None
        task_id = str(request.path_params.get("task_id", "")).strip()
        action = str(request.path_params.get("action", "")).strip()
        if not task_id or action not in {"claim", "unclaim", "complete"}:
            return JSONResponse({"error": "invalid task action"}, status_code=400)
        body = await _read_bounded_body(request, 4096)
        if isinstance(body, JSONResponse):
            return body
        parsed: dict[str, Any] = {}
        if body.strip():
            try:
                raw_p = json.loads(body.decode("utf-8"))
                if isinstance(raw_p, dict):
                    parsed = raw_p
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        try:
            if action == "claim":
                res = await rt.claim_task(task_id, user.username)
            elif action == "unclaim":
                res = await rt.unclaim_task(task_id)
            else:
                res = await rt.complete_task(
                    task_id,
                    username=user.username,
                    decision=str(parsed.get("decision") or "APPROVED")[:40],
                    comment=str(parsed.get("comment") or "")[:500],
                )
        except KeyError:
            return JSONResponse({"error": "task not found"}, status_code=404)
        except FlowableError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status_code or 502)
        return JSONResponse({"status": "ok", **res})

    async def inspector_overview_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        overview = await rt.inspector_overview()
        return JSONResponse({**overview, "server_ts_ms": int(time.time() * 1000)})

    async def inspector_instance_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        engine_id = str(request.path_params.get("engine_id", "")).strip()
        instance_id = str(request.path_params.get("instance_id", "")).strip()
        if not engine_id or not instance_id:
            return JSONResponse({"error": "missing engine_id or instance_id"}, status_code=400)
        try:
            data = await rt.inspector_instance_detail(engine_id, instance_id)
        except KeyError:
            return JSONResponse({"error": "instance not found"}, status_code=404)
        except FlowableError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status_code or 502)
        return JSONResponse(data)

    async def inspector_instance_diagram_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        engine_id = str(request.path_params.get("engine_id", "")).strip()
        instance_id = str(request.path_params.get("instance_id", "")).strip()
        if not engine_id or not instance_id:
            return JSONResponse({"error": "missing engine_id or instance_id"}, status_code=400)
        process_key = str(request.query_params.get("process_key", "")).strip()
        try:
            data = await rt.inspector_instance_diagram(
                engine_id, instance_id, process_key=process_key
            )
        except KeyError:
            return JSONResponse({"error": "diagram not found"}, status_code=404)
        return JSONResponse(data)

    async def vlm_overview_endpoint(request: Request) -> JSONResponse:
        _user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        data = await rt.vlm_gate.overview()
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def vlm_prompt_endpoint(request: Request) -> JSONResponse:
        user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        assert user is not None
        body = await _read_bounded_body(request, 64 * 1024)
        if isinstance(body, JSONResponse):
            return body
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)

        mode = str(parsed.get("mode") or "chat").strip().lower()
        if mode not in {"chat", "workspace"}:
            return JSONResponse({"error": "mode must be 'chat' or 'workspace'"}, status_code=400)
        model = str(parsed.get("model") or "").strip()[:120]
        host = str(parsed.get("host") or "").strip()[:64]

        if mode == "workspace":
            if not role_at_least(user.role, "OPERATOR"):
                return JSONResponse(
                    {"error": f"workspace Hermes Agent requires OPERATOR or ADMIN (current: {user.role})"},
                    status_code=403,
                )
            prompt = str(parsed.get("prompt") or "").strip()
            if not prompt:
                raw_msgs = parsed.get("messages")
                if isinstance(raw_msgs, list) and raw_msgs:
                    last = raw_msgs[-1]
                    if isinstance(last, dict):
                        prompt = str(last.get("content") or "").strip()
            if not prompt or len(prompt) > MAX_VLM_PROMPT_CHARS:
                return JSONResponse({"error": "prompt must be 1..16000 chars"}, status_code=400)
            session_id = str(parsed.get("session_id") or "").strip()[:80]
            try:
                res = await rt.vlm_gate.run_workspace_prompt(
                    prompt=prompt, model=model, session_id=session_id
                )
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=502)
            return JSONResponse(res, headers={"Cache-Control": "no-store"})

        # mode == "chat" -> route multi-turn chat through VLM Gate
        messages: list[dict[str, str]] = []
        raw_msgs = parsed.get("messages")
        if isinstance(raw_msgs, list) and raw_msgs:
            for item in raw_msgs[-MAX_VLM_MESSAGES:]:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role") or "user").strip().lower()
                if role not in {"system", "user", "assistant"}:
                    continue
                content = str(item.get("content") or "").strip()
                if content:
                    messages.append({"role": role, "content": content[:MAX_VLM_PROMPT_CHARS]})
        else:
            prompt = str(parsed.get("prompt") or "").strip()
            if prompt:
                messages.append({"role": "user", "content": prompt[:MAX_VLM_PROMPT_CHARS]})

        if not messages:
            return JSONResponse({"error": "messages or prompt required"}, status_code=400)
        try:
            res = await rt.vlm_gate.chat(messages=messages, model=model, host=host)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    async def vlm_workspace_action_endpoint(request: Request) -> JSONResponse:
        user, auth_err = _require_authenticated(request)
        if auth_err is not None:
            return auth_err
        assert user is not None
        if not role_at_least(user.role, "OPERATOR"):
            return JSONResponse(
                {"error": f"requires role OPERATOR or higher (current: {user.role})"},
                status_code=403,
            )
        body = await _read_bounded_body(request, 4096)
        if isinstance(body, JSONResponse):
            return body
        try:
            parsed = json.loads(body.decode("utf-8")) if body.strip() else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": f"invalid JSON body: {exc}"}, status_code=400)
        action = str((parsed or {}).get("action") or "").strip().lower()
        if action not in {"diff", "reset"}:
            return JSONResponse({"error": "action must be 'diff' or 'reset'"}, status_code=400)
        try:
            res = await rt.vlm_gate.workspace_action(action)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    async def customers_list_endpoint(request: Request) -> JSONResponse:
        qp = request.query_params
        try:
            limit = _parse_int_param(qp.get("limit"), "limit", min_val=1, max_val=200) if qp.get("limit") is not None else 50
            offset = _parse_int_param(qp.get("offset"), "offset", min_val=0) if qp.get("offset") is not None else 0
            data = await anyio.to_thread.run_sync(
                lambda: rt.store.list_customers(
                    segment=qp.get("segment"),
                    payment_class=qp.get("payment_class"),
                    spend_persona=qp.get("spend_persona"),
                    trajectory_class=qp.get("trajectory_class"),
                    branch_code=qp.get("branch"),
                    query=qp.get("q"),
                    sort_by=qp.get("sort") or "spend",
                    sort_dir=qp.get("dir") or "desc",
                    limit=limit,
                    offset=offset,
                )
            )
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        data["server_ts_ms"] = int(time.time() * 1000)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def customer_detail_endpoint(request: Request) -> JSONResponse:
        cid = str(request.path_params.get("customer_id") or "").strip()
        if not _ENTITY_ID_RE.fullmatch(cid):
            return JSONResponse({"error": "invalid customer_id"}, status_code=400)
        qp = request.query_params
        try:
            t_lim = _parse_int_param(qp.get("txn_limit"), "txn_limit", min_val=1, max_val=100) if qp.get("txn_limit") is not None else 25
            a_lim = _parse_int_param(qp.get("alert_limit"), "alert_limit", min_val=1, max_val=100) if qp.get("alert_limit") is not None else 20
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        detail = await anyio.to_thread.run_sync(
            lambda: rt.store.get_customer(cid, txn_limit=t_lim, alert_limit=a_lim)
        )
        if detail is None:
            return JSONResponse({"error": "customer_not_found"}, status_code=404)
        return JSONResponse(detail, headers={"Cache-Control": "no-store"})

    async def account_customer_endpoint(request: Request) -> JSONResponse:
        aid = str(request.path_params.get("account_id") or "").strip()
        if not _ENTITY_ID_RE.fullmatch(aid):
            return JSONResponse({"error": "invalid account_id"}, status_code=400)
        qp = request.query_params
        try:
            t_lim = _parse_int_param(qp.get("txn_limit"), "txn_limit", min_val=1, max_val=100) if qp.get("txn_limit") is not None else 25
            a_lim = _parse_int_param(qp.get("alert_limit"), "alert_limit", min_val=1, max_val=100) if qp.get("alert_limit") is not None else 20
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        detail = await anyio.to_thread.run_sync(
            lambda: rt.store.get_customer_by_account(aid, txn_limit=t_lim, alert_limit=a_lim)
        )
        if detail is None:
            return JSONResponse({"error": "account_not_found"}, status_code=404)
        return JSONResponse(detail, headers={"Cache-Control": "no-store"})

    async def ingest_customers_endpoint(request: Request) -> JSONResponse:
        auth_err = _verify_token(request, "x-ingest-token", rt.config.ingest_token)
        if auth_err is not None:
            return auth_err
        body = await _read_bounded_body(request, MAX_INGEST_BODY_BYTES)
        if isinstance(body, JSONResponse):
            return body
        try:
            parsed = json.loads(body.decode("utf-8")) if body.strip() else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": f"invalid JSON payload: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"error": "payload must be a JSON object"}, status_code=400)
        raw_custs = parsed.get("customers", [])
        raw_accts = parsed.get("accounts", [])
        if not isinstance(raw_custs, list) or not isinstance(raw_accts, list):
            return JSONResponse({"error": "'customers' and 'accounts' must be lists"}, status_code=400)
        if not all(isinstance(x, dict) for x in raw_custs) or not all(isinstance(x, dict) for x in raw_accts):
            return JSONResponse({"error": "each customer and account entry must be an object"}, status_code=400)
        if len(raw_custs) + len(raw_accts) > MAX_INGEST_EVENTS:
            return JSONResponse({"error": f"batch exceeds {MAX_INGEST_EVENTS} record cap"}, status_code=400)
        try:
            res = await anyio.to_thread.run_sync(
                lambda: rt.store.upsert_customers(raw_custs, raw_accts)
            )
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(
            {**res, "server_ts_ms": int(time.time() * 1000)},
            headers={"Cache-Control": "no-store"},
        )

    routes = [
        Route("/api/health", health_endpoint, methods=["GET"]),
        Route("/api/dataset/summary", dataset_summary_endpoint, methods=["GET"]),
        Route("/api/reference/mccs", reference_mccs_endpoint, methods=["GET"]),
        Route("/api/pulse", pulse_endpoint, methods=["GET"]),
        Route("/api/snapshot", snapshot_endpoint, methods=["GET"]),
        Route("/api/series", series_endpoint, methods=["GET"]),
        Route("/api/stream", stream_endpoint, methods=["GET"]),
        Route("/api/auth/login", auth_login_endpoint, methods=["POST"]),
        Route("/api/auth/logout", auth_logout_endpoint, methods=["POST"]),
        Route("/api/auth/me", auth_me_endpoint, methods=["GET"]),
        Route("/api/auth/pgadmin-sso", pgadmin_sso_endpoint, methods=["GET"]),
        Route("/api/profile", profile_endpoint, methods=["GET", "PUT"]),
        Route("/api/clearing/status", clearing_status_endpoint, methods=["GET"]),
        Route("/api/clearing/run", clearing_run_endpoint, methods=["POST"]),
        Route("/api/sim/status", sim_status_endpoint, methods=["GET"]),
        Route("/api/sim/speedup", sim_speedup_endpoint, methods=["POST"]),
        Route("/api/tasks", tasks_list_endpoint, methods=["GET"]),
        Route("/api/tasks/{task_id}/{action}", task_action_endpoint, methods=["POST"]),
        Route("/api/inspector/overview", inspector_overview_endpoint, methods=["GET"]),
        Route(
            "/api/inspector/instances/{engine_id}/{instance_id}",
            inspector_instance_endpoint,
            methods=["GET"],
        ),
        Route(
            "/api/inspector/instances/{engine_id}/{instance_id}/diagram",
            inspector_instance_diagram_endpoint,
            methods=["GET"],
        ),
        Route("/api/vlm/overview", vlm_overview_endpoint, methods=["GET"]),
        Route("/api/vlm/prompt", vlm_prompt_endpoint, methods=["POST"]),
        Route("/api/vlm/workspace/action", vlm_workspace_action_endpoint, methods=["POST"]),
        Route("/api/customers", customers_list_endpoint, methods=["GET"]),
        Route("/api/customers/{customer_id}", customer_detail_endpoint, methods=["GET"]),
        Route("/api/accounts/{account_id}/customer", account_customer_endpoint, methods=["GET"]),
        Route("/api/ingest/customers", ingest_customers_endpoint, methods=["POST"]),
        Route("/api/ingest/events", ingest_events_endpoint, methods=["POST"]),
        Route("/api/control/scenario", control_scenario_endpoint, methods=["POST"]),
        Route("/api/control/bpmn/trigger", control_bpmn_trigger_endpoint, methods=["POST"]),
        Route("/api/control/fraud-wave", control_fraud_wave_endpoint, methods=["POST"]),
        Route("/api/control/fraud-wave/stop", control_fraud_wave_stop_endpoint, methods=["POST"]),
        Route("/internal/bpmn/{action}", internal_bpmn_endpoint, methods=["POST"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.runtime = rt
    return app


def build_app_from_env() -> Starlette:
    """Factory entrypoint for `uvicorn hackathon.server.app:build_app_from_env --factory`."""
    return create_app(config=ServerConfig.from_env())
