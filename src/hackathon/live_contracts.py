"""Frozen live event, rollup, snapshot, alert, BPMN, and control contracts."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

ALLOWED_SCENARIOS: tuple[str, ...] = (
    "baseline",
    "recession-stress",
    "affluent-fx-skew",
    "prod-dirty-noise",
    "abrupt-drift",
)

ALLOWED_RESOLUTIONS: tuple[str, ...] = ("1s", "10s", "1m", "5m", "1h", "1d", "cycle")

BUCKET_MS_MAP: dict[str, int] = {
    "1s": 1_000,
    "10s": 10_000,
    "1m": 60_000,
    "5m": 300_000,
    "1h": 3_600_000,
    "1d": 86_400_000,
    "cycle": 0,
}

MAX_SERIES_POINTS: int = 500

ALLOWED_ALERT_TYPES: tuple[str, ...] = (
    "HIDDEN_RISK",
    "REVOLVER",
    "EMERGING_STRESS",
    "SILENT_ATTRITION",
    "DRIFT_SPIKE",
)

ALLOWED_SEVERITIES: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

ALLOWED_BPMN_STATUSES: tuple[str, ...] = ("STARTED", "COMPLETED", "GATEWAY_TAKEN", "FAILED")

ALLOWED_CONTROL_ACTIONS: tuple[str, ...] = ("switch_scenario", "trigger_bpmn")

ALLOWED_CHANNELS: tuple[str, ...] = ("hackathon_events",)

# Operational bucket-selection thresholds (milliseconds) documented in SPEC.md [STORE-1].
_SPAN_1S_MAX_MS = 120_000  # 2 minutes
_SPAN_10S_MAX_MS = 1_800_000  # 30 minutes
_SPAN_5M_MAX_MS = 43_200_000  # 12 hours
_SPAN_1H_MAX_MS = 1_209_600_000  # 14 days


def _require_non_empty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val


def _require_str(val: Any, name: str) -> str:
    if not isinstance(val, str):
        raise TypeError(f"{name} must be a string")
    return val


def _require_int(val: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an integer")
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    return f


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool")
    return val


def _require_dict(val: Any, name: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise TypeError(f"{name} must be a dict")
    return val


def _require_in(val: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(val, str) or val not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
    return val


def _require_key(data: Mapping[str, Any], key: str) -> Any:
    if key not in data:
        raise ValueError(f"missing required field: {key}")
    return data[key]


def select_resolution_for_span(span_ms: int) -> str:
    """Select canonical rollup resolution for a requested time span in milliseconds."""
    span = _require_int(span_ms, "span_ms", min_val=0)
    if span <= _SPAN_1S_MAX_MS:
        return "1s"
    if span <= _SPAN_10S_MAX_MS:
        return "10s"
    if span <= _SPAN_5M_MAX_MS:
        return "5m"
    if span <= _SPAN_1H_MAX_MS:
        return "1h"
    return "1d"


@dataclass(frozen=True, slots=True)
class TxnEvent:
    event_id: str
    ts_ms: int
    event_type: str
    scenario: str
    account_id: str
    txn_role: str
    mcc_group: str
    amount_chf: float
    signed_chf: float
    is_fx: bool
    is_stress: bool
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.event_id, "event_id")
        _require_int(self.ts_ms, "ts_ms", min_val=0)
        _require_non_empty_str(self.event_type, "event_type")
        _require_in(self.scenario, ALLOWED_SCENARIOS, "scenario")
        _require_non_empty_str(self.account_id, "account_id")
        _require_non_empty_str(self.txn_role, "txn_role")
        _require_non_empty_str(self.mcc_group, "mcc_group")
        object.__setattr__(
            self, "amount_chf", _require_finite_float(self.amount_chf, "amount_chf", min_val=0.0)
        )
        object.__setattr__(self, "signed_chf", _require_finite_float(self.signed_chf, "signed_chf"))
        _require_bool(self.is_fx, "is_fx")
        _require_bool(self.is_stress, "is_stress")
        _require_dict(self.payload, "payload")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "ts_ms": self.ts_ms,
            "event_type": self.event_type,
            "scenario": self.scenario,
            "account_id": self.account_id,
            "txn_role": self.txn_role,
            "mcc_group": self.mcc_group,
            "amount_chf": self.amount_chf,
            "signed_chf": self.signed_chf,
            "is_fx": self.is_fx,
            "is_stress": self.is_stress,
            "payload": copy.deepcopy(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TxnEvent:
        payload = _require_dict(_require_key(data, "payload"), "payload")
        return cls(
            event_id=_require_key(data, "event_id"),
            ts_ms=_require_key(data, "ts_ms"),
            event_type=_require_key(data, "event_type"),
            scenario=_require_key(data, "scenario"),
            account_id=_require_key(data, "account_id"),
            txn_role=_require_key(data, "txn_role"),
            mcc_group=_require_key(data, "mcc_group"),
            amount_chf=_require_key(data, "amount_chf"),
            signed_chf=_require_key(data, "signed_chf"),
            is_fx=_require_key(data, "is_fx"),
            is_stress=_require_key(data, "is_stress"),
            payload=copy.deepcopy(payload),
        )


@dataclass(frozen=True, slots=True)
class SeriesBucket:
    t: int
    n: int
    spend: float
    spend_sq: float
    rev: float
    fx: int
    stress: int
    min: float
    max: float

    def __post_init__(self) -> None:
        _require_int(self.t, "t", min_val=0)
        _require_int(self.n, "n", min_val=0)
        object.__setattr__(self, "spend", _require_finite_float(self.spend, "spend"))
        object.__setattr__(
            self, "spend_sq", _require_finite_float(self.spend_sq, "spend_sq", min_val=0.0)
        )
        object.__setattr__(self, "rev", _require_finite_float(self.rev, "rev"))
        _require_int(self.fx, "fx", min_val=0)
        _require_int(self.stress, "stress", min_val=0)
        object.__setattr__(self, "min", _require_finite_float(self.min, "min"))
        object.__setattr__(self, "max", _require_finite_float(self.max, "max"))
        if self.n > 0 and self.min > self.max:
            raise ValueError(f"min ({self.min}) cannot exceed max ({self.max})")

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "n": self.n,
            "spend": self.spend,
            "spend_sq": self.spend_sq,
            "rev": self.rev,
            "fx": self.fx,
            "stress": self.stress,
            "min": self.min,
            "max": self.max,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeriesBucket:
        return cls(
            t=_require_key(data, "t"),
            n=_require_key(data, "n"),
            spend=_require_key(data, "spend"),
            spend_sq=_require_key(data, "spend_sq"),
            rev=_require_key(data, "rev"),
            fx=_require_key(data, "fx"),
            stress=_require_key(data, "stress"),
            min=_require_key(data, "min"),
            max=_require_key(data, "max"),
        )


@dataclass(frozen=True, slots=True)
class SeriesResponse:
    resolution: str
    bucket_ms: int
    watermark_seq_id: int
    truncated: bool
    points: list[SeriesBucket]
    server_ts_ms: int | None = None

    def __post_init__(self) -> None:
        _require_in(self.resolution, ALLOWED_RESOLUTIONS, "resolution")
        expected_bms = BUCKET_MS_MAP[self.resolution]
        _require_int(self.bucket_ms, "bucket_ms", min_val=0)
        if self.bucket_ms != expected_bms:
            raise ValueError(
                f"bucket_ms ({self.bucket_ms}) does not match resolution {self.resolution!r} "
                f"(expected {expected_bms})"
            )
        _require_int(self.watermark_seq_id, "watermark_seq_id", min_val=0)
        _require_bool(self.truncated, "truncated")
        if not isinstance(self.points, list) or not all(
            isinstance(p, SeriesBucket) for p in self.points
        ):
            raise ValueError("points must be a list of SeriesBucket")
        if self.server_ts_ms is not None:
            _require_int(self.server_ts_ms, "server_ts_ms", min_val=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolution": self.resolution,
            "bucket_ms": self.bucket_ms,
            "watermark_seq_id": self.watermark_seq_id,
            "truncated": self.truncated,
            "points": [p.to_dict() for p in self.points],
            "server_ts_ms": self.server_ts_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeriesResponse:
        raw_points = _require_key(data, "points")
        if not isinstance(raw_points, list):
            raise TypeError("points must be a list")
        points = [
            p if isinstance(p, SeriesBucket) else SeriesBucket.from_dict(p) for p in raw_points
        ]
        return cls(
            resolution=_require_key(data, "resolution"),
            bucket_ms=_require_key(data, "bucket_ms"),
            watermark_seq_id=_require_key(data, "watermark_seq_id"),
            truncated=_require_key(data, "truncated"),
            points=points,
            server_ts_ms=data.get("server_ts_ms"),
        )


@dataclass(frozen=True, slots=True)
class PortfolioSnapshotEvent:
    snapshot_id: str
    seq_id: int
    ts_ms: int
    scenario: str
    window_txns: int
    segment_counts: dict[str, int]
    axis_counts: dict[str, dict[str, int]]
    jsd_vs_baseline: float
    statement_math_ok_rate: float
    hidden_risk_count: int
    emerging_stress_count: int

    def __post_init__(self) -> None:
        _require_non_empty_str(self.snapshot_id, "snapshot_id")
        _require_int(self.seq_id, "seq_id", min_val=0)
        _require_int(self.ts_ms, "ts_ms", min_val=0)
        _require_in(self.scenario, ALLOWED_SCENARIOS, "scenario")
        _require_int(self.window_txns, "window_txns", min_val=0)
        seg = _require_dict(self.segment_counts, "segment_counts")
        for k, v in seg.items():
            _require_non_empty_str(k, "segment_counts key")
            _require_int(v, f"segment_counts[{k!r}]", min_val=0)
        axes = _require_dict(self.axis_counts, "axis_counts")
        for ax, counts in axes.items():
            _require_non_empty_str(ax, "axis_counts key")
            cdict = _require_dict(counts, f"axis_counts[{ax!r}]")
            for label, cnt in cdict.items():
                _require_non_empty_str(label, f"axis_counts[{ax!r}] label")
                _require_int(cnt, f"axis_counts[{ax!r}][{label!r}]", min_val=0)
        object.__setattr__(
            self,
            "jsd_vs_baseline",
            _require_finite_float(
                self.jsd_vs_baseline, "jsd_vs_baseline", min_val=0.0, max_val=1.0
            ),
        )
        object.__setattr__(
            self,
            "statement_math_ok_rate",
            _require_finite_float(
                self.statement_math_ok_rate, "statement_math_ok_rate", min_val=0.0, max_val=1.0
            ),
        )
        _require_int(self.hidden_risk_count, "hidden_risk_count", min_val=0)
        _require_int(self.emerging_stress_count, "emerging_stress_count", min_val=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "seq_id": self.seq_id,
            "ts_ms": self.ts_ms,
            "scenario": self.scenario,
            "window_txns": self.window_txns,
            "segment_counts": dict(self.segment_counts),
            "axis_counts": {k: dict(v) for k, v in self.axis_counts.items()},
            "jsd_vs_baseline": self.jsd_vs_baseline,
            "statement_math_ok_rate": self.statement_math_ok_rate,
            "hidden_risk_count": self.hidden_risk_count,
            "emerging_stress_count": self.emerging_stress_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PortfolioSnapshotEvent:
        seg = _require_dict(_require_key(data, "segment_counts"), "segment_counts")
        axes = _require_dict(_require_key(data, "axis_counts"), "axis_counts")
        return cls(
            snapshot_id=_require_key(data, "snapshot_id"),
            seq_id=_require_key(data, "seq_id"),
            ts_ms=_require_key(data, "ts_ms"),
            scenario=_require_key(data, "scenario"),
            window_txns=_require_key(data, "window_txns"),
            segment_counts=dict(seg),
            axis_counts={k: dict(_require_dict(v, f"axis_counts[{k!r}]")) for k, v in axes.items()},
            jsd_vs_baseline=_require_key(data, "jsd_vs_baseline"),
            statement_math_ok_rate=_require_key(data, "statement_math_ok_rate"),
            hidden_risk_count=_require_key(data, "hidden_risk_count"),
            emerging_stress_count=_require_key(data, "emerging_stress_count"),
        )


@dataclass(frozen=True, slots=True)
class AlertCaseEvent:
    case_id: str
    ts_ms: int
    account_id: str
    alert_type: str
    severity: str
    recommended_action: str
    drivers: list[str]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.case_id, "case_id")
        _require_int(self.ts_ms, "ts_ms", min_val=0)
        _require_non_empty_str(self.account_id, "account_id")
        _require_in(self.alert_type, ALLOWED_ALERT_TYPES, "alert_type")
        _require_in(self.severity, ALLOWED_SEVERITIES, "severity")
        _require_non_empty_str(self.recommended_action, "recommended_action")
        if not isinstance(self.drivers, list):
            raise TypeError("drivers must be a list of non-empty strings")
        for idx, drv in enumerate(self.drivers):
            _require_non_empty_str(drv, f"drivers[{idx}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "ts_ms": self.ts_ms,
            "account_id": self.account_id,
            "alert_type": self.alert_type,
            "severity": self.severity,
            "recommended_action": self.recommended_action,
            "drivers": list(self.drivers),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AlertCaseEvent:
        raw_drivers = _require_key(data, "drivers")
        if not isinstance(raw_drivers, list):
            raise TypeError("drivers must be a list of non-empty strings")
        return cls(
            case_id=_require_key(data, "case_id"),
            ts_ms=_require_key(data, "ts_ms"),
            account_id=_require_key(data, "account_id"),
            alert_type=_require_key(data, "alert_type"),
            severity=_require_key(data, "severity"),
            recommended_action=_require_key(data, "recommended_action"),
            drivers=list(raw_drivers),
        )


@dataclass(frozen=True, slots=True)
class BpmnStateEvent:
    run_id: str
    process_id: str
    task_id: str
    task_name: str
    status: str
    branch: str
    ts_ms: int
    payload_summary: dict[str, Any]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.run_id, "run_id")
        _require_non_empty_str(self.process_id, "process_id")
        _require_non_empty_str(self.task_id, "task_id")
        _require_non_empty_str(self.task_name, "task_name")
        _require_in(self.status, ALLOWED_BPMN_STATUSES, "status")
        _require_str(self.branch, "branch")
        _require_int(self.ts_ms, "ts_ms", min_val=0)
        _require_dict(self.payload_summary, "payload_summary")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "process_id": self.process_id,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "status": self.status,
            "branch": self.branch,
            "ts_ms": self.ts_ms,
            "payload_summary": copy.deepcopy(self.payload_summary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BpmnStateEvent:
        summary = _require_dict(_require_key(data, "payload_summary"), "payload_summary")
        return cls(
            run_id=_require_key(data, "run_id"),
            process_id=_require_key(data, "process_id"),
            task_id=_require_key(data, "task_id"),
            task_name=_require_key(data, "task_name"),
            status=_require_key(data, "status"),
            branch=_require_key(data, "branch"),
            ts_ms=_require_key(data, "ts_ms"),
            payload_summary=copy.deepcopy(summary),
        )


@dataclass(frozen=True, slots=True)
class ControlCommand:
    action: str
    scenario: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_in(self.action, ALLOWED_CONTROL_ACTIONS, "action")
        if self.action == "switch_scenario" or self.scenario is not None:
            _require_in(self.scenario, ALLOWED_SCENARIOS, "scenario")
        _require_dict(self.params, "params")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "scenario": self.scenario,
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ControlCommand:
        raw_params = data.get("params", {})
        params = _require_dict(raw_params, "params")
        return cls(
            action=_require_key(data, "action"),
            scenario=data.get("scenario"),
            params=copy.deepcopy(params),
        )


@dataclass(frozen=True, slots=True)
class IngestResult:
    accepted: int
    deduped: int
    watermark_seq_id: int
    inserted: tuple[tuple[int, TxnEvent], ...] = ()

    def __post_init__(self) -> None:
        _require_int(self.accepted, "accepted", min_val=0)
        _require_int(self.deduped, "deduped", min_val=0)
        _require_int(self.watermark_seq_id, "watermark_seq_id", min_val=0)
        if not isinstance(self.inserted, tuple):
            raise TypeError("inserted must be a tuple of (seq_id, TxnEvent)")
        for item in self.inserted:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or item[0] < 1
                or not isinstance(item[1], TxnEvent)
            ):
                raise ValueError("each inserted entry must be (positive_seq_id, TxnEvent)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "deduped": self.deduped,
            "watermark_seq_id": self.watermark_seq_id,
            "inserted": [{"seq_id": seq, "event": ev.to_dict()} for seq, ev in self.inserted],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IngestResult:
        raw_inserted = data.get("inserted", [])
        if not isinstance(raw_inserted, list):
            raise TypeError("inserted must be a list")
        parsed: list[tuple[int, TxnEvent]] = []
        for entry in raw_inserted:
            ed = _require_dict(entry, "inserted entry")
            seq = _require_int(_require_key(ed, "seq_id"), "seq_id", min_val=1)
            ev_raw = _require_key(ed, "event")
            ev = ev_raw if isinstance(ev_raw, TxnEvent) else TxnEvent.from_dict(ev_raw)
            parsed.append((seq, ev))
        return cls(
            accepted=_require_key(data, "accepted"),
            deduped=_require_key(data, "deduped"),
            watermark_seq_id=_require_key(data, "watermark_seq_id"),
            inserted=tuple(parsed),
        )


_GOLDEN_TXN_EVENT: dict[str, Any] = {
    "event_id": "evt-2026-06-15-000001",
    "ts_ms": 1_781_524_800_000,
    "event_type": "cleared_txn",
    "scenario": "baseline",
    "account_id": "ACC-000001",
    "txn_role": "organic_spend",
    "mcc_group": "10",
    "amount_chf": 124.5,
    "signed_chf": 124.5,
    "is_fx": False,
    "is_stress": False,
    "payload": {"merchant_name": "Migros Zurich", "txn_currency": "CHF"},
}

_GOLDEN_SERIES_BUCKET: dict[str, Any] = {
    "t": 1_781_524_800_000,
    "n": 3,
    "spend": 245.5,
    "spend_sq": 22_350.25,
    "rev": 15.0,
    "fx": 1,
    "stress": 1,
    "min": 15.0,
    "max": 124.5,
}

GOLDEN_FIXTURES: dict[str, dict[str, Any]] = {
    "TxnEvent": _GOLDEN_TXN_EVENT,
    "SeriesBucket": _GOLDEN_SERIES_BUCKET,
    "SeriesResponse": {
        "resolution": "10s",
        "bucket_ms": 10_000,
        "watermark_seq_id": 42,
        "truncated": False,
        "points": [_GOLDEN_SERIES_BUCKET],
        "server_ts_ms": 1_781_524_810_000,
    },
    "PortfolioSnapshotEvent": {
        "snapshot_id": "snap-2026-06-15-0001",
        "seq_id": 42,
        "ts_ms": 1_781_524_810_000,
        "scenario": "baseline",
        "window_txns": 500,
        "segment_counts": {"DINING_EVERYDAY": 210, "REVOLVER": 45},
        "axis_counts": {
            "payment_class": {"TRANSACTOR": 210, "CHRONIC_REVOLVER": 45},
            "spend_persona": {"EVERYDAY_DOMESTIC": 255},
        },
        "jsd_vs_baseline": 0.012,
        "statement_math_ok_rate": 1.0,
        "hidden_risk_count": 4,
        "emerging_stress_count": 3,
    },
    "AlertCaseEvent": {
        "case_id": "case-2026-06-15-0001",
        "ts_ms": 1_781_524_810_000,
        "account_id": "ACC-000042",
        "alert_type": "HIDDEN_RISK",
        "severity": "HIGH",
        "recommended_action": "Escalate to credit risk officer",
        "drivers": ["pay_ratio(-2.4σ)", "utilization(+1.9σ)"],
    },
    "BpmnStateEvent": {
        "run_id": "run-2026-06-15-0001",
        "process_id": "card_alert_triage",
        "task_id": "Gateway_Severity",
        "task_name": "Evaluate Alert Severity",
        "status": "GATEWAY_TAKEN",
        "branch": "high_risk_escalate",
        "ts_ms": 1_781_524_812_000,
        "payload_summary": {"case_id": "case-2026-06-15-0001", "severity": "HIGH"},
    },
    "ControlCommand": {
        "action": "switch_scenario",
        "scenario": "recession-stress",
        "params": {},
    },
    "IngestResult": {
        "accepted": 1,
        "deduped": 0,
        "watermark_seq_id": 1,
        "inserted": [{"seq_id": 1, "event": _GOLDEN_TXN_EVENT}],
    },
}
