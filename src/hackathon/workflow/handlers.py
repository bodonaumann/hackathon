"""Pure Python BPMN 2.0 callback handlers and deterministic banking alert triage."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from hackathon.live_contracts import ALLOWED_FRAUD_SIGNATURES, AlertCaseEvent, BpmnStateEvent

PROCESS_ID: str = "portfolioMonitor"
GATEWAY_ID: str = "alert_or_drift_gate"
GATEWAY_NAME: str = "Alert or Drift Spike?"

_TASK_NAMES: dict[str, str] = {
    "gather_window": "Gather Rolling Window",
    "validate_and_drift": "Validate & Detect Drift",
    "reclassify_portfolio": "Reclassify Portfolio",
    "publish_snapshot": "Publish Snapshot",
    "triage_alerts": "Triage Alerts",
}

_ACTION_CARD_FREEZE: str = "Temporary Card Freeze + 3DS Step-Up & SMS Verification"
_ACTION_ANALYST_HOLD: str = "Real-Time Hold & Fraud Analyst Queue"
_ACTION_SOC_WAVE: str = "SOC Fraud Wave Escalation & Rule Tightening"

ALERT_ACTION_MAP: dict[str, str] = {
    "HIDDEN_RISK": "Credit Limit & Direct-Debit Review",
    "REVOLVER": "Credit Limit & Direct-Debit Review",
    "EMERGING_STRESS": "Early-Warning Outreach",
    "SILENT_ATTRITION": "Retention Offer",
    "DRIFT_SPIKE": "Portfolio Risk Committee Escalation",
    "FRAUD_SIGNATURE": _ACTION_ANALYST_HOLD,
    "FRAUD_SURGE": _ACTION_SOC_WAVE,
}

FRAUD_SIGNATURE_ACTION_MAP: dict[str, str] = {
    "CARD_TESTING_LADDER": _ACTION_CARD_FREEZE,
    "IMPOSSIBLE_TRAVEL": _ACTION_CARD_FREEZE,
    "DORMANT_ATO": _ACTION_CARD_FREEZE,
    "SPLIT_TICKET_STRUCTURING": _ACTION_CARD_FREEZE,
    "VELOCITY_BURST": _ACTION_ANALYST_HOLD,
    "PEER_CHANNEL_BREAK": _ACTION_ANALYST_HOLD,
    "BIN_MERCHANT_WAVE": _ACTION_SOC_WAVE,
    "FRAUD_SURGE": _ACTION_SOC_WAVE,
}

_FRAUD_ACTION_PRIORITY: dict[str, int] = {
    _ACTION_ANALYST_HOLD: 1,
    _ACTION_CARD_FREEZE: 2,
    _ACTION_SOC_WAVE: 3,
}

_FRAUD_SIGNATURE_RE = re.compile(
    r"(?<![A-Z0-9_])(" + "|".join((*ALLOWED_FRAUD_SIGNATURES, "FRAUD_SURGE")) + r")(?![A-Z0-9_])"
)

_REDACTED_KEYS: frozenset[str] = frozenset({"internalToken", "internal_token", "password", "token"})


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


def _sanitize_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    """Copy scalar/safe summary fields while stripping internal tokens or secrets."""
    return {k: v for k, v in data.items() if k not in _REDACTED_KEYS}


def map_alert_action(alert_type: str) -> str:
    """Return the deterministic banking recommended_action for an allowed alert_type."""
    if not isinstance(alert_type, str) or alert_type not in ALERT_ACTION_MAP:
        raise ValueError(
            f"alert_type must be one of {tuple(ALERT_ACTION_MAP.keys())}, got {alert_type!r}"
        )
    return ALERT_ACTION_MAP[alert_type]


def map_fraud_signature_action(signature: str) -> str:
    """Return the deterministic banking fraud action for a fraud signature or FRAUD_SURGE."""
    if not isinstance(signature, str) or signature not in FRAUD_SIGNATURE_ACTION_MAP:
        raise ValueError(
            f"signature must be one of {tuple(FRAUD_SIGNATURE_ACTION_MAP.keys())}, "
            f"got {signature!r}"
        )
    return FRAUD_SIGNATURE_ACTION_MAP[signature]


def _extract_fraud_signatures(
    drivers: Sequence[str],
    raw: Mapping[str, Any] | None = None,
) -> list[str]:
    """Extract canonical fraud signature tokens from alert metadata and driver strings."""
    found: list[str] = []

    def _collect(val: Any) -> None:
        if isinstance(val, str):
            found.extend(m.group(1) for m in _FRAUD_SIGNATURE_RE.finditer(val.upper()))
        elif isinstance(val, (list, tuple)):
            for item in val:
                _collect(item)

    if raw is not None:
        for key in ("fraud_signature", "signature", "dominant_signature", "fraud_signatures"):
            if key in raw:
                _collect(raw[key])
        meta = raw.get("metadata")
        if isinstance(meta, Mapping):
            for key in ("fraud_signature", "signature", "dominant_signature", "fraud_signatures"):
                if key in meta:
                    _collect(meta[key])

    for drv in drivers:
        _collect(drv)

    return found


def _resolve_triage_action(
    alert_type: str,
    drivers: Sequence[str],
    raw: Mapping[str, Any] | None = None,
) -> str:
    """Resolve deterministic banking action, specializing FRAUD_SIGNATURE by signature."""
    base_action = map_alert_action(alert_type)
    if alert_type != "FRAUD_SIGNATURE":
        return base_action

    sigs = _extract_fraud_signatures(drivers, raw)
    if not sigs:
        return base_action

    return max(
        (map_fraud_signature_action(sig) for sig in sigs),
        key=lambda act: _FRAUD_ACTION_PRIORITY[act],
    )


def triage_alert_cases(
    alerts: Sequence[AlertCaseEvent | Mapping[str, Any]],
    *,
    now_ms: int | None = None,
) -> list[AlertCaseEvent]:
    """Normalize alerts into validated AlertCaseEvent instances with deterministic actions."""
    ts_default = _default_clock_ms() if now_ms is None else now_ms
    triaged: list[AlertCaseEvent] = []
    for raw in alerts:
        if isinstance(raw, AlertCaseEvent):
            action = _resolve_triage_action(raw.alert_type, raw.drivers)
            triaged.append(
                AlertCaseEvent(
                    case_id=raw.case_id,
                    ts_ms=raw.ts_ms,
                    account_id=raw.account_id,
                    alert_type=raw.alert_type,
                    severity=raw.severity,
                    recommended_action=action,
                    drivers=list(raw.drivers),
                )
            )
        elif isinstance(raw, Mapping):
            alert_type = str(raw.get("alert_type", ""))
            drivers = list(raw["drivers"])
            action = _resolve_triage_action(alert_type, drivers, raw)
            triaged.append(
                AlertCaseEvent(
                    case_id=str(raw["case_id"]),
                    ts_ms=int(raw.get("ts_ms", ts_default)),
                    account_id=str(raw["account_id"]),
                    alert_type=alert_type,
                    severity=str(raw["severity"]),
                    recommended_action=action,
                    drivers=drivers,
                )
            )
        else:
            raise TypeError(f"Expected AlertCaseEvent or mapping, got {type(raw).__name__}")
    return triaged


class BpmnRuntimeDelegate(Protocol):
    """Protocol implemented by the live API runtime backing Flowable HTTP callbacks."""

    def gather(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def validate_drift(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def reclassify(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def publish_snapshot(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def triage_alerts(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class BpmnCallbackDelegate:
    """Function-based delegate adapter satisfying BpmnRuntimeDelegate."""

    gather: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    validate_drift: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    reclassify: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    publish_snapshot: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    triage_alerts: Callable[[Mapping[str, Any]], Mapping[str, Any]]


class BpmnTaskHandlers:
    """Stateless Flowable HTTP callback handlers emitting ordered BpmnStateEvent records.

    # ponytail: Handlers run synchronously inside HTTP callback requests (~10-30s ceiling);
    # the exact same delegate methods can back Flowable external-worker polling loops later.
    """

    def __init__(
        self,
        delegate: BpmnRuntimeDelegate,
        *,
        on_event: Callable[[BpmnStateEvent], None] | None = None,
        process_id: str = PROCESS_ID,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._delegate = delegate
        self._on_event = on_event
        self._process_id = process_id
        self._clock_ms = clock_ms or _default_clock_ms

    def _run_id(self, payload: Mapping[str, Any]) -> str:
        raw = payload.get("processInstanceId") or payload.get("run_id") or "local-run"
        run_id = str(raw).strip()
        return run_id or "local-run"

    def _emit(
        self,
        *,
        run_id: str,
        task_id: str,
        task_name: str,
        status: str,
        branch: str,
        payload_summary: Mapping[str, Any],
    ) -> None:
        if self._on_event is None:
            return
        event = BpmnStateEvent(
            run_id=run_id,
            process_id=self._process_id,
            task_id=task_id,
            task_name=task_name,
            status=status,
            branch=branch,
            ts_ms=self._clock_ms(),
            payload_summary=_sanitize_summary(payload_summary),
        )
        self._on_event(event)

    def _run_task(
        self,
        *,
        task_id: str,
        payload: Mapping[str, Any],
        branch: str,
        fn: Callable[[Mapping[str, Any]], dict[str, Any]],
        emit_gateway: bool = False,
    ) -> dict[str, Any]:
        run_id = self._run_id(payload)
        task_name = _TASK_NAMES[task_id]
        context_summary = _sanitize_summary(
            {
                "scenario": payload.get("scenario", ""),
                "trigger": payload.get("trigger", ""),
            }
        )
        if emit_gateway:
            self._emit(
                run_id=run_id,
                task_id=GATEWAY_ID,
                task_name=GATEWAY_NAME,
                status="GATEWAY_TAKEN",
                branch=branch,
                payload_summary=context_summary,
            )

        self._emit(
            run_id=run_id,
            task_id=task_id,
            task_name=task_name,
            status="STARTED",
            branch=branch,
            payload_summary=context_summary,
        )
        try:
            result = fn(payload)
        except Exception as exc:
            self._emit(
                run_id=run_id,
                task_id=task_id,
                task_name=task_name,
                status="FAILED",
                branch=branch,
                payload_summary={
                    **context_summary,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            raise

        self._emit(
            run_id=run_id,
            task_id=task_id,
            task_name=task_name,
            status="COMPLETED",
            branch=branch,
            payload_summary=result,
        )
        return result

    def handle_gather(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._run_task(
            task_id="gather_window",
            payload=payload,
            branch="",
            fn=lambda p: dict(self._delegate.gather(p)),
        )

    def handle_validate_drift(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        def _exec(p: Mapping[str, Any]) -> dict[str, Any]:
            res = dict(self._delegate.validate_drift(p))
            res["driftSpike"] = bool(res.get("driftSpike", res.get("drift_spike", False)))
            res["fraudSurge"] = bool(res.get("fraudSurge", res.get("fraud_surge", False)))
            res["jsdValue"] = float(res.get("jsdValue", res.get("jsd_vs_baseline", 0.0)))
            res["statementMathOkRate"] = float(
                res.get("statementMathOkRate", res.get("statement_math_ok_rate", 1.0))
            )
            return res

        return self._run_task(
            task_id="validate_and_drift",
            payload=payload,
            branch="",
            fn=_exec,
        )

    def handle_reclassify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        def _exec(p: Mapping[str, Any]) -> dict[str, Any]:
            res = dict(self._delegate.reclassify(p))
            res["newAlertCount"] = int(res.get("newAlertCount", res.get("new_alert_count", 0)))
            res["snapshotId"] = str(res.get("snapshotId", res.get("snapshot_id", "")))
            return res

        return self._run_task(
            task_id="reclassify_portfolio",
            payload=payload,
            branch="",
            fn=_exec,
        )

    def handle_publish_snapshot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._run_task(
            task_id="publish_snapshot",
            payload=payload,
            branch="normal",
            emit_gateway=True,
            fn=lambda p: dict(self._delegate.publish_snapshot(p)),
        )

    def handle_triage_alerts(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        def _exec(p: Mapping[str, Any]) -> dict[str, Any]:
            res = dict(self._delegate.triage_alerts(p))
            raw_alerts = res.get("alerts", [])
            triaged = triage_alert_cases(raw_alerts, now_ms=self._clock_ms())
            res["triagedCount"] = len(triaged)
            res["actions"] = [a.recommended_action for a in triaged]
            res["alerts"] = [a.to_dict() for a in triaged]
            return res

        return self._run_task(
            task_id="triage_alerts",
            payload=payload,
            branch="alert",
            emit_gateway=True,
            fn=_exec,
        )
