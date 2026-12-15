"""Starlette ASGI application for live streaming, ingest, series, and Flowable callbacks."""

from __future__ import annotations

import hmac
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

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
from hackathon.server.runtime import LiveRuntime, ServerConfig
from hackathon.server.sse import SSE_HEADERS, validate_dim_key

# Operational payload caps documented in SPEC.md [API-1].
MAX_CONTROL_BODY_BYTES: int = 1024
MAX_INGEST_BODY_BYTES: int = 4 * 1024 * 1024
MAX_INGEST_EVENTS: int = 5000
MAX_BPMN_BODY_BYTES: int = 256 * 1024
MAX_EPOCH_MS: int = 4_102_444_800_000  # 2100-01-01T00:00:00Z operational upper bound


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

    async def health_endpoint(_request: Request) -> JSONResponse:
        db_ok = await anyio.to_thread.run_sync(rt.store.health_check)
        flowable_st = await rt.flowable_status()
        canonical_accounts = 0
        if db_ok:
            summary = await anyio.to_thread.run_sync(rt.store.canonical_dataset_summary)
            canonical_accounts = int(summary["counts"]["accounts"])
        status_code = 200 if db_ok else 503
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
            },
            status_code=status_code,
        )

    async def dataset_summary_endpoint(_request: Request) -> JSONResponse:
        summary = await anyio.to_thread.run_sync(rt.store.canonical_dataset_summary)
        return JSONResponse({**summary, "server_ts_ms": int(time.time() * 1000)})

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
        auth_err = _verify_token(request, "x-admin-token", rt.config.admin_token)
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
        auth_err = _verify_token(request, "x-admin-token", rt.config.admin_token)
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
        auth_err = _verify_token(request, "x-admin-token", rt.config.admin_token)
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
        auth_err = _verify_token(request, "x-admin-token", rt.config.admin_token)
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

    routes = [
        Route("/api/health", health_endpoint, methods=["GET"]),
        Route("/api/dataset/summary", dataset_summary_endpoint, methods=["GET"]),
        Route("/api/snapshot", snapshot_endpoint, methods=["GET"]),
        Route("/api/series", series_endpoint, methods=["GET"]),
        Route("/api/stream", stream_endpoint, methods=["GET"]),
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
