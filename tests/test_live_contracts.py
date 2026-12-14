"""TDD contract tests for src/hackathon/live_contracts.py."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest

from hackathon.live_contracts import (
    ALLOWED_ALERT_TYPES,
    ALLOWED_BPMN_STATUSES,
    ALLOWED_CHANNELS,
    ALLOWED_CONTROL_ACTIONS,
    ALLOWED_RESOLUTIONS,
    ALLOWED_SCENARIOS,
    ALLOWED_SEVERITIES,
    BUCKET_MS_MAP,
    GOLDEN_FIXTURES,
    MAX_SERIES_POINTS,
    AlertCaseEvent,
    BpmnStateEvent,
    ControlCommand,
    IngestResult,
    PortfolioSnapshotEvent,
    SeriesBucket,
    SeriesResponse,
    TxnEvent,
    select_resolution_for_span,
)

MODEL_CLASSES: dict[str, type[Any]] = {
    "TxnEvent": TxnEvent,
    "SeriesBucket": SeriesBucket,
    "SeriesResponse": SeriesResponse,
    "PortfolioSnapshotEvent": PortfolioSnapshotEvent,
    "AlertCaseEvent": AlertCaseEvent,
    "BpmnStateEvent": BpmnStateEvent,
    "ControlCommand": ControlCommand,
    "IngestResult": IngestResult,
}


def test_canonical_constants() -> None:
    assert ALLOWED_SCENARIOS == (
        "baseline",
        "recession-stress",
        "affluent-fx-skew",
        "prod-dirty-noise",
        "abrupt-drift",
    )
    assert ALLOWED_RESOLUTIONS == ("1s", "10s", "1m", "5m", "1h", "1d", "cycle")
    assert BUCKET_MS_MAP == {
        "1s": 1_000,
        "10s": 10_000,
        "1m": 60_000,
        "5m": 300_000,
        "1h": 3_600_000,
        "1d": 86_400_000,
        "cycle": 0,
    }
    assert MAX_SERIES_POINTS == 500
    assert ALLOWED_ALERT_TYPES == (
        "HIDDEN_RISK",
        "REVOLVER",
        "EMERGING_STRESS",
        "SILENT_ATTRITION",
        "DRIFT_SPIKE",
    )
    assert ALLOWED_SEVERITIES == ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert ALLOWED_BPMN_STATUSES == ("STARTED", "COMPLETED", "GATEWAY_TAKEN", "FAILED")
    assert ALLOWED_CONTROL_ACTIONS == ("switch_scenario", "trigger_bpmn")
    assert ALLOWED_CHANNELS == ("hackathon_events",)


@pytest.mark.parametrize(
    ("span_ms", "expected"),
    [
        (0, "1s"),
        (1, "1s"),
        (120_000, "1s"),
        (120_001, "10s"),
        (1_800_000, "10s"),
        (1_800_001, "5m"),
        (43_200_000, "5m"),
        (43_200_001, "1h"),
        (1_209_600_000, "1h"),
        (1_209_600_001, "1d"),
        (365 * 86_400_000, "1d"),
    ],
)
def test_select_resolution_for_span_boundaries(span_ms: int, expected: str) -> None:
    assert select_resolution_for_span(span_ms) == expected


@pytest.mark.parametrize("bad_span", [-1, -1000, True, False])
def test_select_resolution_for_span_rejects_invalid(bad_span: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        select_resolution_for_span(bad_span)


@pytest.mark.parametrize("model_name", list(MODEL_CLASSES.keys()))
def test_golden_fixtures_roundtrip_and_frozen_slots(model_name: str) -> None:
    assert model_name in GOLDEN_FIXTURES
    fixture = GOLDEN_FIXTURES[model_name]
    cls = MODEL_CLASSES[model_name]

    obj = cls.from_dict(fixture)
    assert isinstance(obj, cls)
    assert obj.to_dict() == fixture

    # Verify frozen=True and slots=True
    assert not hasattr(obj, "__dict__")
    first_field = dataclasses.fields(cls)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, first_field, "mutated")


def test_to_dict_returns_defensive_copies() -> None:
    ev = TxnEvent.from_dict(GOLDEN_FIXTURES["TxnEvent"])
    d = ev.to_dict()
    d["payload"]["injected"] = True
    assert "injected" not in ev.payload

    alert = AlertCaseEvent.from_dict(GOLDEN_FIXTURES["AlertCaseEvent"])
    ad = alert.to_dict()
    ad["drivers"].append("injected")
    assert "injected" not in alert.drivers


def test_txn_event_validation_rejects_bad_inputs() -> None:
    base = dict(GOLDEN_FIXTURES["TxnEvent"])

    for bad_patch in [
        {"event_id": ""},
        {"account_id": ""},
        {"event_type": ""},
        {"txn_role": ""},
        {"mcc_group": ""},
        {"scenario": "unknown-world"},
        {"ts_ms": -1},
        {"ts_ms": True},
        {"amount_chf": -5.0},
        {"amount_chf": math.nan},
        {"amount_chf": math.inf},
        {"signed_chf": math.nan},
        {"is_fx": "yes"},
        {"is_stress": 1},
        {"payload": ["not", "a", "dict"]},
    ]:
        bad = {**base, **bad_patch}
        with pytest.raises((ValueError, TypeError)):
            TxnEvent.from_dict(bad)


def test_series_bucket_and_response_validation() -> None:
    base_bucket = dict(GOLDEN_FIXTURES["SeriesBucket"])
    for bad_patch in [
        {"t": -1},
        {"n": -1},
        {"fx": -1},
        {"stress": -1},
        {"spend_sq": -0.01},
        {"spend": math.nan},
        {"min": 100.0, "max": 50.0, "n": 2},
    ]:
        with pytest.raises(ValueError):
            SeriesBucket.from_dict({**base_bucket, **bad_patch})

    base_resp = dict(GOLDEN_FIXTURES["SeriesResponse"])
    for bad_patch in [
        {"resolution": "2m"},
        {"resolution": "1m", "bucket_ms": 10_000},
        {"watermark_seq_id": -1},
        {"truncated": "false"},
        {"server_ts_ms": -5},
    ]:
        with pytest.raises((ValueError, TypeError)):
            SeriesResponse.from_dict({**base_resp, **bad_patch})


def test_portfolio_snapshot_validation() -> None:
    base = dict(GOLDEN_FIXTURES["PortfolioSnapshotEvent"])
    for bad_patch in [
        {"snapshot_id": ""},
        {"seq_id": -1},
        {"ts_ms": -1},
        {"scenario": "bogus"},
        {"window_txns": -1},
        {"jsd_vs_baseline": -0.01},
        {"jsd_vs_baseline": 1.05},
        {"statement_math_ok_rate": -0.1},
        {"statement_math_ok_rate": 1.1},
        {"hidden_risk_count": -1},
        {"emerging_stress_count": -1},
    ]:
        with pytest.raises(ValueError):
            PortfolioSnapshotEvent.from_dict({**base, **bad_patch})


def test_alert_case_validation() -> None:
    base = dict(GOLDEN_FIXTURES["AlertCaseEvent"])
    for bad_patch in [
        {"case_id": ""},
        {"account_id": ""},
        {"alert_type": "UNKNOWN_ALERT"},
        {"severity": "EXTREME"},
        {"recommended_action": ""},
        {"drivers": [""]},
        {"drivers": "not-a-list"},
    ]:
        with pytest.raises((ValueError, TypeError)):
            AlertCaseEvent.from_dict({**base, **bad_patch})


def test_bpmn_state_validation() -> None:
    base = dict(GOLDEN_FIXTURES["BpmnStateEvent"])
    for bad_patch in [
        {"run_id": ""},
        {"process_id": ""},
        {"task_id": ""},
        {"task_name": ""},
        {"status": "UNKNOWN"},
        {"ts_ms": -1},
        {"payload_summary": "not-a-dict"},
    ]:
        with pytest.raises((ValueError, TypeError)):
            BpmnStateEvent.from_dict({**base, **bad_patch})


def test_control_command_validation() -> None:
    cmd = ControlCommand.from_dict({"action": "switch_scenario", "scenario": "recession-stress"})
    assert cmd.action == "switch_scenario"
    assert cmd.scenario == "recession-stress"

    bpmn_cmd = ControlCommand.from_dict({"action": "trigger_bpmn", "params": {"case_id": "C-1"}})
    assert bpmn_cmd.action == "trigger_bpmn"
    assert bpmn_cmd.scenario is None
    assert bpmn_cmd.params == {"case_id": "C-1"}

    for bad in [
        {"action": "drop_database", "scenario": "baseline"},
        {"action": "switch_scenario", "scenario": None},
        {"action": "switch_scenario", "scenario": "not-a-scenario"},
        {"action": "trigger_bpmn", "scenario": "not-a-scenario"},
    ]:
        with pytest.raises(ValueError):
            ControlCommand.from_dict(bad)


def test_ingest_result_validation() -> None:
    res = IngestResult.from_dict(GOLDEN_FIXTURES["IngestResult"])
    assert res.accepted == 1
    assert res.deduped == 0
    assert res.watermark_seq_id == 1
    assert len(res.inserted) == 1

    with pytest.raises(ValueError):
        IngestResult(accepted=-1, deduped=0, watermark_seq_id=0)
    with pytest.raises(ValueError):
        IngestResult(accepted=0, deduped=-1, watermark_seq_id=0)
    with pytest.raises(ValueError):
        IngestResult(accepted=0, deduped=0, watermark_seq_id=-1)
