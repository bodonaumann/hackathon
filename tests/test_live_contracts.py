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
    ALLOWED_FRAUD_SIGNATURES,
    ALLOWED_RESOLUTIONS,
    ALLOWED_SCENARIOS,
    ALLOWED_SEVERITIES,
    ALLOWED_SURGE_STATES,
    BUCKET_MS_MAP,
    GOLDEN_FIXTURES,
    MAX_SERIES_POINTS,
    AlertCaseEvent,
    BpmnStateEvent,
    ControlCommand,
    FraudSurgeEvent,
    FraudWaveCommand,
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
    "FraudSurgeEvent": FraudSurgeEvent,
    "FraudWaveCommand": FraudWaveCommand,
}


def test_canonical_constants() -> None:
    assert ALLOWED_SCENARIOS == (
        "baseline",
        "recession-stress",
        "affluent-fx-skew",
        "prod-dirty-noise",
        "abrupt-drift",
        "fraud-wave",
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
        "FRAUD_SIGNATURE",
        "FRAUD_SURGE",
    )
    assert ALLOWED_SEVERITIES == ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert ALLOWED_BPMN_STATUSES == ("STARTED", "COMPLETED", "GATEWAY_TAKEN", "FAILED")
    assert ALLOWED_CONTROL_ACTIONS == (
        "switch_scenario",
        "trigger_bpmn",
        "trigger_fraud_wave",
        "stop_fraud_wave",
    )
    assert ALLOWED_CHANNELS == ("hackathon_events",)
    assert ALLOWED_FRAUD_SIGNATURES == (
        "CARD_TESTING_LADDER",
        "VELOCITY_BURST",
        "IMPOSSIBLE_TRAVEL",
        "DORMANT_ATO",
        "PEER_CHANNEL_BREAK",
        "BIN_MERCHANT_WAVE",
        "SPLIT_TICKET_STRUCTURING",
    )
    assert ALLOWED_SURGE_STATES == ("NORMAL", "ELEVATED", "SURGE")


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


def test_legacy_txn_event_and_series_bucket_backward_compat() -> None:
    legacy_txn = {
        "event_id": "evt-legacy-1",
        "ts_ms": 1_781_524_800_000,
        "event_type": "cleared_txn",
        "scenario": "baseline",
        "account_id": "ACC-000001",
        "txn_role": "organic_spend",
        "mcc_group": "10",
        "amount_chf": 42.0,
        "signed_chf": 42.0,
        "is_fx": False,
        "is_stress": False,
        "payload": {"merchant_name": "Coop"},
    }
    ev = TxnEvent.from_dict(legacy_txn)
    assert ev.is_fraud_suspect is False
    assert ev.fraud_score == 0.0
    assert ev.fraud_signatures == ()

    legacy_bucket = {
        "t": 1_781_524_800_000,
        "n": 2,
        "spend": 100.0,
        "spend_sq": 5_000.0,
        "rev": 0.0,
        "fx": 0,
        "stress": 0,
        "min": 50.0,
        "max": 50.0,
    }
    b = SeriesBucket.from_dict(legacy_bucket)
    assert b.fraud_count == 0
    assert b.fraud_chf == 0.0

    legacy_resp = {
        "resolution": "10s",
        "bucket_ms": 10_000,
        "watermark_seq_id": 5,
        "truncated": False,
        "points": [legacy_bucket],
    }
    resp = SeriesResponse.from_dict(legacy_resp)
    assert resp.baseline_fraud_rate is None
    assert resp.ucl_warn is None
    assert resp.ucl_crit is None


def test_txn_event_fraud_fields_roundtrip_and_validation() -> None:
    fraud_dict = {
        **GOLDEN_FIXTURES["TxnEvent"],
        "scenario": "fraud-wave",
        "is_fraud_suspect": True,
        "fraud_score": 0.91,
        "fraud_signatures": ["CARD_TESTING_LADDER", "VELOCITY_BURST"],
    }
    ev = TxnEvent.from_dict(fraud_dict)
    assert ev.is_fraud_suspect is True
    assert ev.fraud_score == pytest.approx(0.91)
    assert ev.fraud_signatures == ("CARD_TESTING_LADDER", "VELOCITY_BURST")
    d = ev.to_dict()
    assert d["is_fraud_suspect"] is True
    assert d["fraud_score"] == pytest.approx(0.91)
    assert d["fraud_signatures"] == ["CARD_TESTING_LADDER", "VELOCITY_BURST"]
    d["fraud_signatures"].append("IMPOSSIBLE_TRAVEL")
    assert ev.fraud_signatures == ("CARD_TESTING_LADDER", "VELOCITY_BURST")

    for bad_patch in [
        {"is_fraud_suspect": "yes"},
        {"fraud_score": -0.01},
        {"fraud_score": 1.01},
        {"fraud_score": math.nan},
        {"fraud_score": math.inf},
        {"fraud_score": True},
        {"fraud_signatures": ["NOT_A_REAL_SIGNATURE"]},
        {"fraud_signatures": "CARD_TESTING_LADDER"},
        {"fraud_signatures": [123]},
    ]:
        with pytest.raises((ValueError, TypeError)):
            TxnEvent.from_dict({**fraud_dict, **bad_patch})


def test_series_bucket_and_response_fraud_validation() -> None:
    b = SeriesBucket.from_dict(
        {**GOLDEN_FIXTURES["SeriesBucket"], "fraud_count": 2, "fraud_chf": 180.5}
    )
    assert b.fraud_count == 2
    assert b.fraud_chf == pytest.approx(180.5)
    assert b.to_dict()["fraud_count"] == 2
    assert b.to_dict()["fraud_chf"] == pytest.approx(180.5)

    for bad_patch in [
        {"fraud_count": -1},
        {"fraud_count": True},
        {"fraud_chf": -0.1},
        {"fraud_chf": math.nan},
    ]:
        with pytest.raises((ValueError, TypeError)):
            SeriesBucket.from_dict({**GOLDEN_FIXTURES["SeriesBucket"], **bad_patch})

    resp = SeriesResponse.from_dict(
        {
            **GOLDEN_FIXTURES["SeriesResponse"],
            "baseline_fraud_rate": 0.008,
            "ucl_warn": 0.025,
            "ucl_crit": 0.04,
        }
    )
    assert resp.baseline_fraud_rate == pytest.approx(0.008)
    assert resp.ucl_warn == pytest.approx(0.025)
    assert resp.ucl_crit == pytest.approx(0.04)
    rd = resp.to_dict()
    assert rd["baseline_fraud_rate"] == pytest.approx(0.008)
    assert rd["ucl_warn"] == pytest.approx(0.025)
    assert rd["ucl_crit"] == pytest.approx(0.04)

    for bad_patch in [
        {"baseline_fraud_rate": -0.01},
        {"baseline_fraud_rate": 1.05},
        {"ucl_warn": -0.01},
        {"ucl_crit": math.nan},
        {"ucl_warn": 0.05, "ucl_crit": 0.02},
    ]:
        with pytest.raises((ValueError, TypeError)):
            SeriesResponse.from_dict({**GOLDEN_FIXTURES["SeriesResponse"], **bad_patch})


def test_fraud_surge_event_golden_roundtrip_and_validation() -> None:
    assert "FraudSurgeEvent" in GOLDEN_FIXTURES
    fixture = GOLDEN_FIXTURES["FraudSurgeEvent"]

    obj = FraudSurgeEvent.from_dict(fixture)
    assert isinstance(obj, FraudSurgeEvent)
    assert obj.to_dict() == fixture
    assert not hasattr(obj, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        obj.state = "NORMAL"  # type: ignore[misc]

    # Defensive copy on signature_counts
    d = obj.to_dict()
    d["signature_counts"]["VELOCITY_BURST"] = 999
    assert obj.signature_counts.get("VELOCITY_BURST") != 999

    # NORMAL state with empty dominant_signature & empty signature_counts allowed
    normal = FraudSurgeEvent.from_dict(
        {
            **fixture,
            "state": "NORMAL",
            "window_fraud_txns": 0,
            "window_fraud_chf": 0.0,
            "signature_counts": {},
            "dominant_signature": "",
        }
    )
    assert normal.state == "NORMAL"
    assert normal.dominant_signature == ""

    for bad_patch in [
        {"surge_id": ""},
        {"ts_ms": -1},
        {"state": "PANIC"},
        {"current_fraud_rate": -0.01},
        {"current_fraud_rate": 1.1},
        {"baseline_fraud_rate": -0.01},
        {"baseline_fraud_rate": 1.1},
        {"rate_ratio": -0.1},
        {"ewma_rate": -0.01},
        {"ewma_rate": 1.2},
        {"ucl_warn": -0.1},
        {"ucl_crit": -0.1},
        {"ucl_warn": 0.1, "ucl_crit": 0.05},
        {"cusum_stat": -0.1},
        {"cusum_threshold": -0.1},
        {"window_txns": -1},
        {"window_fraud_txns": -1},
        {"window_txns": 10, "window_fraud_txns": 11},
        {"window_fraud_chf": -1.0},
        {"signature_counts": {"BOGUS_SIG": 1}},
        {"signature_counts": {"VELOCITY_BURST": -1}},
        {"dominant_signature": "BOGUS_SIG"},
    ]:
        with pytest.raises((ValueError, TypeError)):
            FraudSurgeEvent.from_dict({**fixture, **bad_patch})


def test_fraud_wave_command_golden_roundtrip_and_validation() -> None:
    assert "FraudWaveCommand" in GOLDEN_FIXTURES
    fixture = GOLDEN_FIXTURES["FraudWaveCommand"]

    obj = FraudWaveCommand.from_dict(fixture)
    assert isinstance(obj, FraudWaveCommand)
    assert obj.to_dict() == fixture
    assert not hasattr(obj, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        obj.duration_s = 120  # type: ignore[misc]

    # Defaults when omitted
    default_cmd = FraudWaveCommand.from_dict({})
    assert default_cmd.signature_mix == "mixed"
    assert default_cmd.duration_s == 90
    assert default_cmd.intensity == pytest.approx(5.0)

    # Boundary values valid
    lo = FraudWaveCommand(signature_mix="CARD_TESTING_LADDER", duration_s=10, intensity=1.5)
    hi = FraudWaveCommand(signature_mix="SPLIT_TICKET_STRUCTURING", duration_s=300, intensity=10.0)
    assert lo.duration_s == 10 and lo.intensity == pytest.approx(1.5)
    assert hi.duration_s == 300 and hi.intensity == pytest.approx(10.0)

    # ControlCommand supports trigger_fraud_wave and fraud-wave scenario
    ctrl = ControlCommand.from_dict({"action": "trigger_fraud_wave", "params": fixture})
    assert ctrl.action == "trigger_fraud_wave"
    ctrl_sc = ControlCommand.from_dict({"action": "switch_scenario", "scenario": "fraud-wave"})
    assert ctrl_sc.scenario == "fraud-wave"

    for bad_patch in [
        {"signature_mix": "INVALID_MIX"},
        {"signature_mix": ""},
        {"duration_s": 9},
        {"duration_s": 301},
        {"duration_s": True},
        {"intensity": 1.49},
        {"intensity": 10.01},
        {"intensity": math.nan},
        {"intensity": False},
    ]:
        with pytest.raises((ValueError, TypeError)):
            FraudWaveCommand.from_dict({**fixture, **bad_patch})


def test_customer_db_contracts_roundtrip_and_validation() -> None:
    """Issue #19 [CUST-DB-1]: CustomerRecord, CustomerAccountRecord, CustomerSegmentView & CustomerDetailResponse."""
    from hackathon.live_contracts import (
        CustomerAccountRecord,
        CustomerDetailResponse,
        CustomerRecord,
        CustomerSegmentView,
    )

    for key, cls in (
        ("CustomerRecord", CustomerRecord),
        ("CustomerAccountRecord", CustomerAccountRecord),
        ("CustomerSegmentView", CustomerSegmentView),
        ("CustomerDetailResponse", CustomerDetailResponse),
    ):
        assert key in GOLDEN_FIXTURES
        obj = cls.from_dict(GOLDEN_FIXTURES[key])
        assert obj.to_dict() == GOLDEN_FIXTURES[key]
        first_field = next(iter(GOLDEN_FIXTURES[key]))
        with pytest.raises(AttributeError):
            setattr(obj, first_field, "MUTATED")

    with pytest.raises(ValueError):
        CustomerRecord.from_dict({**GOLDEN_FIXTURES["CustomerRecord"], "customer_id": ""})
    with pytest.raises(ValueError):
        CustomerSegmentView.from_dict(
            {**GOLDEN_FIXTURES["CustomerSegmentView"], "customer_segment": "INVALID_SEG"}
        )

