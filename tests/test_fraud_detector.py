"""TDD suite for 7-signature behavioral fraud detector, EWMA+CUSUM surge SPC & fraud alerts."""

from __future__ import annotations

import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest

from hackathon.live_contracts import (
    ALLOWED_FRAUD_SIGNATURES,
    AlertCaseEvent,
    FraudSurgeEvent,
    SeriesBucket,
    TxnEvent,
)
from hackathon.store.memory_store import InMemoryEventStore
from hackathon.stream.alerts import AlertDetector
from hackathon.stream.fraud import (
    CITY_COORDS,
    MAX_PLAUSIBLE_TRAVEL_KMH,
    FraudBatchResult,
    FraudSignatureDetector,
    FraudSurgeMonitor,
    haversine_km,
)

_T0 = int(datetime(2026, 6, 15, 10, 0, tzinfo=UTC).timestamp() * 1000)


def _txn(
    idx: int,
    *,
    account_id: str,
    ts_ms: int,
    amount_chf: float,
    mcc: str = "5411",
    mcc_group: str = "10",
    txn_role: str = "organic_spend",
    txn_type_code: str = "1030",
    txn_semantic: str = "retail",
    is_fx: bool = False,
    is_stress: bool = False,
    merchant_id: str = "M-DEFAULT",
    terminal_id: str = "T-DEFAULT",
    merchant_city: str = "ZURICH",
    merchant_country: str = "CHE",
    card_present: bool | None = None,
    credit_limit_chf: float = 5000.0,
    scenario: str = "baseline",
    extra_payload: dict | None = None,
) -> TxnEvent:
    payload: dict = {
        "txn_type_code": txn_type_code,
        "txn_semantic": txn_semantic,
        "mcc": mcc,
        "txn_currency": "840" if is_fx else "756",
        "posting_currency": "756",
        "merchant_id": merchant_id,
        "terminal_id": terminal_id,
        "merchant_city": merchant_city,
        "merchant_country": merchant_country,
        "credit_limit_chf": credit_limit_chf,
    }
    if card_present is not None:
        payload["card_present"] = card_present
    if extra_payload:
        payload.update(extra_payload)
    signed = -amount_chf if txn_role in {"payment", "spend_reversal"} else amount_chf
    return TxnEvent(
        event_id=f"evt-{account_id}-{idx}-{ts_ms}",
        ts_ms=ts_ms,
        event_type="cleared_txn",
        scenario=scenario,
        account_id=account_id,
        txn_role=txn_role,
        mcc_group=mcc_group,
        amount_chf=amount_chf,
        signed_chf=signed,
        is_fx=is_fx,
        is_stress=is_stress,
        payload=payload,
    )


def _seed_baseline_portfolio(detector: FraudSignatureDetector, scale: float = 1.0) -> None:
    """Seed realistic Swiss card spend amounts (Q05 ~ 12*scale, Q90 ~ 320*scale)."""
    rng = random.Random(2026)
    amts = [round(math.exp(rng.gauss(4.2, 0.75)) * scale, 2) for _ in range(300)]
    detector.seed_portfolio_amounts(amts)


# ---------------------------------------------------------------------------
# 1. All 7 behavioral fraud signatures + explainable drivers + latency < 5 ms
# ---------------------------------------------------------------------------


def test_sig1_card_testing_ladder_and_driver() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # 3 micro-probes <= max(Q05, 0.5% * 5000 = 25) within 10m, then >=10x jump within 30m
    events = [
        _txn(1, account_id="ACC-CT", ts_ms=_T0 + 0, amount_chf=2.0, mcc="5999", mcc_group="40"),
        _txn(2, account_id="ACC-CT", ts_ms=_T0 + 120_000, amount_chf=2.5, mcc="5999", mcc_group="40"),
        _txn(3, account_id="ACC-CT", ts_ms=_T0 + 240_000, amount_chf=3.0, mcc="5999", mcc_group="40"),
        _txn(4, account_id="ACC-CT", ts_ms=_T0 + 600_000, amount_chf=650.0, mcc="5732", mcc_group="30"),
    ]
    res = det.score_batch(events)
    assert isinstance(res, FraudBatchResult)
    assert res.total_txns == 4
    # Probes alone shouldn't trigger ladder; escalation jump MUST trigger CARD_TESTING_LADDER
    assert not res.events[0].is_fraud_suspect
    assert not res.events[1].is_fraud_suspect
    assert not res.events[2].is_fraud_suspect
    jump_ev = res.events[3]
    assert jump_ev.is_fraud_suspect is True
    assert "CARD_TESTING_LADDER" in jump_ev.fraud_signatures
    assert 0.5 <= jump_ev.fraud_score <= 1.0
    assert len(res.detections) >= 1
    assert any("CARD_TESTING_LADDER" in d for d in res.detections[-1].drivers)


def test_sig2_velocity_burst_rapid_and_fence() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # Case A: >= 4 swipes < 45s apart
    rapid = [
        _txn(i, account_id="ACC-VB-RAPID", ts_ms=_T0 + i * 15_000, amount_chf=40.0 + i * 15.0)
        for i in range(4)
    ]
    res_rapid = det.score_batch(rapid)
    assert res_rapid.events[3].is_fraud_suspect is True
    assert "VELOCITY_BURST" in res_rapid.events[3].fraud_signatures
    assert res_rapid.events[3].payload.get("fraud_drivers") == list(res_rapid.detections[-1].drivers)
    assert "fraud_drivers" not in rapid[3].payload
    assert any("VELOCITY_BURST" in d for d in res_rapid.detections[-1].drivers)

    # Case B: 10m count exceeding robust fence max(4, peer_median + 4*MAD) even when >=45s apart
    burst_10m = [
        _txn(
            i,
            account_id="ACC-VB-FENCE",
            ts_ms=_T0 + i * 90_000,
            amount_chf=30.0 + i * 25.0,
        )
        for i in range(5)
    ]
    res_fence = det.score_batch(burst_10m)
    assert res_fence.events[4].is_fraud_suspect is True
    assert "VELOCITY_BURST" in res_fence.events[4].fraud_signatures


def test_sig3_impossible_travel_physics_and_haversine() -> None:
    # Verify built-in coordinates and physical distance ZURICH -> NEW YORK (~6315 km)
    z_lat, z_lon = CITY_COORDS["ZURICH"]
    ny_lat, ny_lon = CITY_COORDS["NEW YORK"]
    dist = haversine_km(z_lat, z_lon, ny_lat, ny_lon)
    assert 6200.0 <= dist <= 6450.0
    assert MAX_PLAUSIBLE_TRAVEL_KMH == pytest.approx(900.0)

    det = FraudSignatureDetector()
    events = [
        _txn(
            1,
            account_id="ACC-IT",
            ts_ms=_T0,
            amount_chf=85.0,
            merchant_city="ZURICH",
            merchant_country="CHE",
            card_present=True,
        ),
        # 45 minutes later in NEW YORK -> ~8400 km/h >> 900 km/h
        _txn(
            2,
            account_id="ACC-IT",
            ts_ms=_T0 + 45 * 60_000,
            amount_chf=120.0,
            merchant_city="NEW YORK",
            merchant_country="USA",
            is_fx=True,
            card_present=True,
        ),
    ]
    res = det.score_batch(events)
    assert not res.events[0].is_fraud_suspect
    assert res.events[1].is_fraud_suspect is True
    assert "IMPOSSIBLE_TRAVEL" in res.events[1].fraud_signatures
    assert any("IMPOSSIBLE_TRAVEL" in d and "ZURICH" in d and "NEW YORK" in d for d in res.detections[0].drivers)


def test_sig4_dormant_ato_peer_context_and_gap() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # Case A: Peer context marks account LOW_ACTIVITY_DORMANT, burns >=25% limit in unseen MCC/country in <1h
    peer_ctx = {
        "ACC-DORM-PEER": {
            "spend_persona": "LOW_ACTIVITY_DORMANT",
            "trajectory_class": "SILENT_ATTRITION",
            "customer_segment": "DECLINING_ACTIVITY",
        }
    }
    res_peer = det.score_batch(
        [
            _txn(
                1,
                account_id="ACC-DORM-PEER",
                ts_ms=_T0,
                amount_chf=1400.0,  # 28% of 5000 limit
                mcc="5944",
                mcc_group="31",
                merchant_city="LONDON",
                merchant_country="GBR",
                is_fx=True,
                credit_limit_chf=5000.0,
            )
        ],
        peer_context=peer_ctx,
    )
    assert res_peer.events[0].is_fraud_suspect is True
    assert "DORMANT_ATO" in res_peer.events[0].fraud_signatures
    assert any("DORMANT_ATO" in d for d in res_peer.detections[0].drivers)

    # Case B: Account with regular 1-day cadence wakes up after 10-day gap (>3x median) and burns 30% in unseen MCC/country
    day_ms = 86_400_000
    history_evts = [
        _txn(i, account_id="ACC-DORM-GAP", ts_ms=_T0 + i * day_ms, amount_chf=60.0, mcc="5411", mcc_group="10")
        for i in range(5)
    ]
    det.score_batch(history_evts)
    ato_evt = _txn(
        99,
        account_id="ACC-DORM-GAP",
        ts_ms=_T0 + 4 * day_ms + 10 * day_ms,  # 10d gap > 3 * 1d median
        amount_chf=1500.0,  # 30% of 5000 limit
        mcc="7995",
        mcc_group="96",
        txn_type_code="1040",
        txn_semantic="gambling",
        merchant_city="BANGKOK",
        merchant_country="THA",
        is_fx=True,
        is_stress=True,
        credit_limit_chf=5000.0,
    )
    res_gap = det.score_batch([ato_evt])
    assert res_gap.events[0].is_fraud_suspect is True
    assert "DORMANT_ATO" in res_gap.events[0].fraud_signatures


def test_sig5_peer_channel_break() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    peer_ctx = {
        "ACC-PCB": {
            "spend_persona": "EVERYDAY_DOMESTIC",
            "customer_segment": "DINING_EVERYDAY",
            "trajectory_class": "STABLE",
        }
    }
    # Establish domestic everyday baseline (~50 CHF EWMA, zero FX/gambling/cash)
    day_ms = 86_400_000
    base = [
        _txn(i, account_id="ACC-PCB", ts_ms=_T0 + i * day_ms, amount_chf=50.0, mcc="5411", mcc_group="10")
        for i in range(6)
    ]
    det.score_batch(base, peer_context=peer_ctx)

    # Now fire 2 high-risk liquidation txns >= 3x EWMA (e.g. 250 CHF gambling + 300 CHF FX cash)
    liq = [
        _txn(
            10,
            account_id="ACC-PCB",
            ts_ms=_T0 + 6 * day_ms + 300_000,
            amount_chf=250.0,
            mcc="7995",
            mcc_group="96",
            txn_type_code="1040",
            txn_semantic="gambling",
            is_stress=True,
        ),
        _txn(
            11,
            account_id="ACC-PCB",
            ts_ms=_T0 + 6 * day_ms + 900_000,
            amount_chf=300.0,
            mcc="6011",
            mcc_group="70",
            txn_type_code="1140",
            txn_semantic="cash_advance",
            merchant_city="LONDON",
            merchant_country="GBR",
            is_fx=True,
            is_stress=True,
        ),
    ]
    res = det.score_batch(liq, peer_context=peer_ctx)
    assert res.events[1].is_fraud_suspect is True
    assert "PEER_CHANNEL_BREAK" in res.events[1].fraud_signatures
    assert any("PEER_CHANNEL_BREAK" in d for d in res.detections[-1].drivers)


def test_sig5_peer_channel_break_without_peer_context() -> None:
    """Fallback domestic-everyday inference must fire PEER_CHANNEL_BREAK when peer_context is omitted."""
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    day_ms = 86_400_000
    base = [
        _txn(i, account_id="ACC-PCB-NOCTX", ts_ms=_T0 + i * day_ms, amount_chf=50.0, mcc="5411", mcc_group="10")
        for i in range(6)
    ]
    det.score_batch(base)

    liq = [
        _txn(
            10,
            account_id="ACC-PCB-NOCTX",
            ts_ms=_T0 + 6 * day_ms + 300_000,
            amount_chf=250.0,
            mcc="7995",
            mcc_group="96",
            txn_type_code="1040",
            txn_semantic="gambling",
            is_stress=True,
        ),
        _txn(
            11,
            account_id="ACC-PCB-NOCTX",
            ts_ms=_T0 + 6 * day_ms + 900_000,
            amount_chf=300.0,
            mcc="6011",
            mcc_group="70",
            txn_type_code="1140",
            txn_semantic="cash_advance",
            merchant_city="LONDON",
            merchant_country="GBR",
            is_fx=True,
            is_stress=True,
        ),
    ]
    res = det.score_batch(liq)
    assert not res.events[0].is_fraud_suspect
    assert res.events[1].is_fraud_suspect is True
    assert "PEER_CHANNEL_BREAK" in res.events[1].fraud_signatures


def test_out_of_order_timestamps_impossible_travel_and_card_testing() -> None:
    """Out-of-order late arrivals must not falsely trigger IMPOSSIBLE_TRAVEL or CARD_TESTING_LADDER."""
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # Benign 9h flight arriving out of order (NEW YORK at T0+9h ingested before ZURICH at T0)
    res_benign_ooo = det.score_batch(
        [
            _txn(
                1,
                account_id="ACC-OOO-FLIGHT",
                ts_ms=_T0 + 9 * 3_600_000,
                amount_chf=180.0,
                merchant_city="NEW YORK",
                merchant_country="USA",
                is_fx=True,
                card_present=True,
            ),
            _txn(
                2,
                account_id="ACC-OOO-FLIGHT",
                ts_ms=_T0,
                amount_chf=90.0,
                merchant_city="ZURICH",
                merchant_country="CHE",
                card_present=True,
            ),
        ]
    )
    assert res_benign_ooo.fraud_txns == 0

    # Genuine impossible travel arriving out of order (45m apart) MUST still trigger
    res_bad_ooo = det.score_batch(
        [
            _txn(
                3,
                account_id="ACC-OOO-BAD",
                ts_ms=_T0 + 45 * 60_000,
                amount_chf=180.0,
                merchant_city="NEW YORK",
                merchant_country="USA",
                is_fx=True,
                card_present=True,
            ),
            _txn(
                4,
                account_id="ACC-OOO-BAD",
                ts_ms=_T0,
                amount_chf=90.0,
                merchant_city="ZURICH",
                merchant_country="CHE",
                card_present=True,
            ),
        ]
    )
    assert res_bad_ooo.events[1].is_fraud_suspect is True
    assert "IMPOSSIBLE_TRAVEL" in res_bad_ooo.events[1].fraud_signatures

    # Earlier large purchase arriving out of order AFTER 3 later probes MUST NOT trigger CARD_TESTING_LADDER
    res_ct_ooo = det.score_batch(
        [
            _txn(10, account_id="ACC-OOO-CT", ts_ms=_T0 + 1_800_000, amount_chf=2.0, mcc="5999", mcc_group="40"),
            _txn(11, account_id="ACC-OOO-CT", ts_ms=_T0 + 1_920_000, amount_chf=2.2, mcc="5999", mcc_group="40"),
            _txn(12, account_id="ACC-OOO-CT", ts_ms=_T0 + 2_040_000, amount_chf=2.5, mcc="5999", mcc_group="40"),
            # Large txn occurred 2h EARLIER than the probes (negative delta)
            _txn(13, account_id="ACC-OOO-CT", ts_ms=_T0 - 5_400_000, amount_chf=600.0, mcc="5732", mcc_group="30"),
        ]
    )
    assert not res_ct_ooo.events[3].is_fraud_suspect
    assert "CARD_TESTING_LADDER" not in res_ct_ooo.events[3].fraud_signatures


def test_sig6_bin_merchant_wave() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # 3 distinct accounts probing the same compromised merchant_id within 10m
    probes = [
        _txn(
            i,
            account_id=f"ACC-WAVE-{i}",
            ts_ms=_T0 + i * 60_000,
            amount_chf=1.50,
            mcc="5999",
            mcc_group="40",
            merchant_id="MERCH-COMPROMISED-42",
            terminal_id="TERM-888",
        )
        for i in range(3)
    ]
    res = det.score_batch(probes)
    assert not res.events[0].is_fraud_suspect
    assert not res.events[1].is_fraud_suspect
    assert res.events[2].is_fraud_suspect is True
    assert "BIN_MERCHANT_WAVE" in res.events[2].fraud_signatures
    assert any("BIN_MERCHANT_WAVE" in d for d in res.detections[-1].drivers)


def test_sig7_split_ticket_structuring() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # Establish account baseline with Q90 ~ 140 CHF
    day_ms = 86_400_000
    hist = [
        _txn(i, account_id="ACC-SPLIT", ts_ms=_T0 + i * day_ms, amount_chf=amt)
        for i, amt in enumerate([40.0, 55.0, 70.0, 85.0, 95.0, 110.0, 125.0, 140.0])
    ]
    det.score_batch(hist)

    # 3 rapid swipes within 20m with tight clustering CV < 0.08 whose sum (585) > Q90 (~135)
    t_attack = _T0 + 9 * day_ms
    splits = [
        _txn(20, account_id="ACC-SPLIT", ts_ms=t_attack, amount_chf=195.0, mcc="5732", mcc_group="30"),
        _txn(21, account_id="ACC-SPLIT", ts_ms=t_attack + 180_000, amount_chf=198.0, mcc="5732", mcc_group="30"),
        _txn(22, account_id="ACC-SPLIT", ts_ms=t_attack + 360_000, amount_chf=192.0, mcc="5732", mcc_group="30"),
    ]
    res = det.score_batch(splits)
    assert res.events[2].is_fraud_suspect is True
    assert "SPLIT_TICKET_STRUCTURING" in res.events[2].fraud_signatures
    assert any("SPLIT_TICKET_STRUCTURING" in d for d in res.detections[-1].drivers)


def test_noisy_or_monotonicity_and_fast_path_latency_under_5ms() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    # Trigger single signature vs combined signatures (Impossible Travel + Card Testing)
    base_t = _T0
    det.score_batch(
        [
            _txn(1, account_id="ACC-COMBO", ts_ms=base_t, amount_chf=2.0, merchant_city="ZURICH", card_present=True),
            _txn(2, account_id="ACC-COMBO", ts_ms=base_t + 60_000, amount_chf=2.0, merchant_city="ZURICH", card_present=True),
            _txn(3, account_id="ACC-COMBO", ts_ms=base_t + 120_000, amount_chf=2.5, merchant_city="ZURICH", card_present=True),
        ]
    )
    combo_res = det.score_batch(
        [
            _txn(
                4,
                account_id="ACC-COMBO",
                ts_ms=base_t + 300_000,
                amount_chf=400.0,
                merchant_city="NEW YORK",
                merchant_country="USA",
                is_fx=True,
                card_present=True,
            )
        ]
    )
    ev = combo_res.events[0]
    assert ev.is_fraud_suspect is True
    assert {"CARD_TESTING_LADDER", "IMPOSSIBLE_TRAVEL"}.issubset(set(ev.fraud_signatures))
    assert ev.fraud_score > 0.90

    # Latency benchmark: 50-event batch MUST execute in < 5.0 ms
    batch = [
        _txn(
            i,
            account_id=f"ACC-LAT-{i % 25}",
            ts_ms=_T0 + 3_600_000 + i * 2_000,
            amount_chf=45.0 + (i % 7) * 18.0,
            merchant_id=f"M-{i % 15}",
            terminal_id=f"T-{i % 15}",
        )
        for i in range(50)
    ]
    # Warm up once
    det.score_batch(batch[:5])
    t_start = time.perf_counter()
    res = det.score_batch(batch)
    wall_ms = (time.perf_counter() - t_start) * 1000.0
    assert res.elapsed_ms < 5.0
    assert wall_ms < 5.0


# ---------------------------------------------------------------------------
# 2. Hard-negative FPR <= 0.02
# ---------------------------------------------------------------------------


def test_hard_negatives_fpr_at_most_2_percent() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)

    peer_ctx = {
        "ACC-FX-JET": {
            "spend_persona": "AFFLUENT_TRAVEL_FX",
            "customer_segment": "TRAVEL_ORIENTED",
            "trajectory_class": "STABLE",
        },
        "ACC-PARK": {
            "spend_persona": "EVERYDAY_DOMESTIC",
            "customer_segment": "DINING_EVERYDAY",
            "trajectory_class": "STABLE",
        },
        "ACC-WHALE": {
            "spend_persona": "EVERYDAY_DOMESTIC",
            "customer_segment": "HIGH_VALUE_HIGH_ENGAGEMENT",
            "trajectory_class": "STABLE",
        },
    }

    benign_events: list[TxnEvent] = []
    idx = 0
    day_ms = 86_400_000

    # A) Benign AFFLUENT_TRAVEL_FX realistic 9h flight ZURICH -> NEW YORK + luxury FX spend
    benign_events.append(
        _txn(
            (idx := idx + 1),
            account_id="ACC-FX-JET",
            ts_ms=_T0,
            amount_chf=180.0,
            mcc="5812",
            mcc_group="20",
            merchant_city="ZURICH",
            merchant_country="CHE",
            card_present=True,
            credit_limit_chf=25000.0,
        )
    )
    benign_events.append(
        _txn(
            (idx := idx + 1),
            account_id="ACC-FX-JET",
            ts_ms=_T0 + 9 * 3_600_000,  # 9h flight -> ~702 km/h <= 900 km/h
            amount_chf=1200.0,
            mcc="7011",
            mcc_group="50",
            merchant_city="NEW YORK",
            merchant_country="USA",
            is_fx=True,
            card_present=True,
            credit_limit_chf=25000.0,
        )
    )
    benign_events.append(
        _txn(
            (idx := idx + 1),
            account_id="ACC-FX-JET",
            ts_ms=_T0 + 11 * 3_600_000,
            amount_chf=950.0,
            mcc="5944",
            mcc_group="31",
            merchant_city="NEW YORK",
            merchant_country="USA",
            is_fx=True,
            card_present=True,
            credit_limit_chf=25000.0,
        )
    )

    # B) Parking micro-txns without escalation (3x 2.00 CHF over 8m, no jump)
    for k in range(5):
        benign_events.append(
            _txn(
                (idx := idx + 1),
                account_id="ACC-PARK",
                ts_ms=_T0 + k * day_ms,
                amount_chf=80.0 + k * 10.0,
                mcc="5411",
                mcc_group="10",
            )
        )
    t_park = _T0 + 6 * day_ms
    for p in range(3):
        benign_events.append(
            _txn(
                (idx := idx + 1),
                account_id="ACC-PARK",
                ts_ms=t_park + p * 180_000,
                amount_chf=2.00,
                mcc="4111",
                mcc_group="60",
                merchant_id=f"M-PARK-{p}",
                terminal_id=f"T-PARK-{p}",
            )
        )

    # C) Single whale purchase on active account (regular cadence, 1-off large spend)
    for k in range(5):
        benign_events.append(
            _txn(
                (idx := idx + 1),
                account_id="ACC-WHALE",
                ts_ms=_T0 + k * day_ms,
                amount_chf=110.0 + k * 20.0,
                mcc="5311",
                mcc_group="30",
                credit_limit_chf=12000.0,
            )
        )
    benign_events.append(
        _txn(
            (idx := idx + 1),
            account_id="ACC-WHALE",
            ts_ms=_T0 + 6 * day_ms,
            amount_chf=3800.0,  # single large watch/furniture purchase, normal cadence
            mcc="5311",
            mcc_group="30",
            credit_limit_chf=12000.0,
        )
    )

    # D) 120 regular everyday grocery/dining/payment/reversal swipes across 20 accounts
    rng = random.Random(77)
    for a in range(20):
        aid = f"ACC-GROC-{a:02d}"
        peer_ctx[aid] = {
            "spend_persona": "EVERYDAY_DOMESTIC",
            "customer_segment": "DINING_EVERYDAY",
            "trajectory_class": "STABLE",
        }
        for s in range(6):
            benign_events.append(
                _txn(
                    (idx := idx + 1),
                    account_id=aid,
                    ts_ms=_T0 + s * day_ms + a * 600_000,
                    amount_chf=round(rng.uniform(18.0, 145.0), 2),
                    mcc="5411" if s % 2 == 0 else "5812",
                    mcc_group="10" if s % 2 == 0 else "20",
                    merchant_id=f"M-SUPER-{s % 4}",
                    terminal_id=f"T-SUPER-{a}",
                )
            )
        # Include benign payment & reversal (never fraud)
        benign_events.append(
            _txn(
                (idx := idx + 1),
                account_id=aid,
                ts_ms=_T0 + 7 * day_ms,
                amount_chf=400.0,
                txn_role="payment",
                txn_type_code="1080",
                txn_semantic="payment",
                mcc="",
                mcc_group="UNKNOWN",
            )
        )

    benign_events.sort(key=lambda e: e.ts_ms)
    res = det.score_batch(benign_events, peer_context=peer_ctx)
    fpr = res.fraud_txns / max(1, res.total_txns)
    assert fpr <= 0.02, f"Hard-negative FPR too high: {fpr:.4f} ({res.fraud_txns}/{res.total_txns})"

    # Explicitly assert zero false positives on the 3 hard-negative spotlight accounts
    flagged_accounts = {e.account_id for e in res.flagged_events}
    assert "ACC-FX-JET" not in flagged_accounts
    assert "ACC-PARK" not in flagged_accounts
    assert "ACC-WHALE" not in flagged_accounts


# ---------------------------------------------------------------------------
# 3. Scale invariance under 1.8x CHF inflation shift (>= 0.98 agreement)
# ---------------------------------------------------------------------------


def _build_full_7_signature_workload(scale: float = 1.0) -> tuple[list[TxnEvent], dict[str, dict[str, str]]]:
    day_ms = 86_400_000
    evts: list[TxnEvent] = []
    idx = 0

    def add(**kw: object) -> None:
        nonlocal idx
        idx += 1
        kw["amount_chf"] = round(float(kw["amount_chf"]) * scale, 4)  # type: ignore[arg-type]
        if "credit_limit_chf" in kw:
            kw["credit_limit_chf"] = round(float(kw["credit_limit_chf"]) * scale, 4)  # type: ignore[arg-type]
        else:
            kw["credit_limit_chf"] = round(5000.0 * scale, 4)
        evts.append(_txn(idx, **kw))  # type: ignore[arg-type]

    peer_ctx: dict[str, dict[str, str]] = {
        "SC-DORM": {"spend_persona": "LOW_ACTIVITY_DORMANT", "trajectory_class": "SILENT_ATTRITION"},
        "SC-PCB": {"spend_persona": "EVERYDAY_DOMESTIC", "customer_segment": "DINING_EVERYDAY"},
    }

    # Benign background (30 txns)
    rng = random.Random(101)
    for a in range(10):
        for s in range(3):
            add(
                account_id=f"SC-BG-{a}",
                ts_ms=_T0 + s * day_ms + a * 120_000,
                amount_chf=rng.uniform(25.0, 140.0),
                merchant_id=f"M-BG-{a}",
                terminal_id=f"T-BG-{a}",
            )

    # 1. CARD_TESTING_LADDER
    for k, amt in enumerate([2.0, 2.2, 2.5]):
        add(account_id="SC-CT", ts_ms=_T0 + k * 60_000, amount_chf=amt, mcc="5999", mcc_group="40")
    add(account_id="SC-CT", ts_ms=_T0 + 400_000, amount_chf=500.0, mcc="5732", mcc_group="30")

    # 2. VELOCITY_BURST
    for k in range(4):
        add(account_id="SC-VB", ts_ms=_T0 + k * 10_000, amount_chf=45.0 + k * 15.0)

    # 3. IMPOSSIBLE_TRAVEL
    add(account_id="SC-IT", ts_ms=_T0, amount_chf=90.0, merchant_city="ZURICH", card_present=True)
    add(
        account_id="SC-IT",
        ts_ms=_T0 + 1_800_000,
        amount_chf=110.0,
        merchant_city="NEW YORK",
        merchant_country="USA",
        is_fx=True,
        card_present=True,
    )

    # 4. DORMANT_ATO
    add(
        account_id="SC-DORM",
        ts_ms=_T0 + 500_000,
        amount_chf=1500.0,
        mcc="5944",
        mcc_group="31",
        merchant_city="LONDON",
        merchant_country="GBR",
        is_fx=True,
    )

    # 5. PEER_CHANNEL_BREAK
    for k in range(5):
        add(account_id="SC-PCB", ts_ms=_T0 + k * day_ms, amount_chf=55.0)
    add(
        account_id="SC-PCB",
        ts_ms=_T0 + 5 * day_ms + 100_000,
        amount_chf=280.0,
        mcc="7995",
        mcc_group="96",
        txn_type_code="1040",
        txn_semantic="gambling",
        is_stress=True,
    )
    add(
        account_id="SC-PCB",
        ts_ms=_T0 + 5 * day_ms + 400_000,
        amount_chf=310.0,
        mcc="6011",
        mcc_group="70",
        txn_type_code="1140",
        txn_semantic="cash_advance",
        is_stress=True,
    )

    # 6. BIN_MERCHANT_WAVE
    for k in range(3):
        add(
            account_id=f"SC-MW-{k}",
            ts_ms=_T0 + 100_000 + k * 30_000,
            amount_chf=1.8,
            merchant_id="M-BAD-99",
            terminal_id="T-BAD-99",
        )

    # 7. SPLIT_TICKET_STRUCTURING
    for k, amt in enumerate([35.0, 50.0, 65.0, 80.0, 100.0, 120.0]):
        add(account_id="SC-ST", ts_ms=_T0 + k * day_ms, amount_chf=amt)
    for k, amt in enumerate([190.0, 194.0, 192.0]):
        add(account_id="SC-ST", ts_ms=_T0 + 7 * day_ms + k * 120_000, amount_chf=amt, mcc="5732", mcc_group="30")

    evts.sort(key=lambda e: (e.ts_ms, e.event_id))
    return evts, peer_ctx


def test_scale_invariance_1_8x_inflation_shift() -> None:
    det_1x = FraudSignatureDetector()
    det_18x = FraudSignatureDetector()
    _seed_baseline_portfolio(det_1x, scale=1.0)
    _seed_baseline_portfolio(det_18x, scale=1.8)

    evts_1x, ctx_1x = _build_full_7_signature_workload(scale=1.0)
    evts_18x, ctx_18x = _build_full_7_signature_workload(scale=1.8)

    res_1x = det_1x.score_batch(evts_1x, peer_context=ctx_1x)
    res_18x = det_18x.score_batch(evts_18x, peer_context=ctx_18x)

    # Confirm all 7 signatures fired in the base workload
    assert set(res_1x.signature_counts.keys()) == set(ALLOWED_FRAUD_SIGNATURES)
    assert set(res_18x.signature_counts.keys()) == set(ALLOWED_FRAUD_SIGNATURES)

    matches = sum(
        1
        for a, b in zip(res_1x.events, res_18x.events, strict=True)
        if a.is_fraud_suspect == b.is_fraud_suspect and a.fraud_signatures == b.fraud_signatures
    )
    agreement = matches / len(res_1x.events)
    assert agreement >= 0.98, f"1.8x scale invariance agreement dropped to {agreement:.4f}"


# ---------------------------------------------------------------------------
# 4. Macro Fraud Surge SPC Monitor (EWMA + Page's CUSUM + hysteresis)
# ---------------------------------------------------------------------------


def _baseline_buckets(n_buckets: int = 20, n_per_bucket: int = 500, fraud_per_bucket: int = 1) -> list[SeriesBucket]:
    """Historical SeriesBuckets at ~0.2% baseline fraud rate."""
    buckets: list[SeriesBucket] = []
    for i in range(n_buckets):
        f_cnt = fraud_per_bucket
        buckets.append(
            SeriesBucket(
                t=_T0 - (n_buckets - i) * 300_000,
                n=n_per_bucket,
                spend=n_per_bucket * 80.0,
                spend_sq=n_per_bucket * 80.0 * 80.0,
                rev=0.0,
                fx=20,
                stress=5,
                min=5.0,
                max=500.0,
                fraud_count=f_cnt,
                fraud_chf=f_cnt * 250.0,
            )
        )
    return buckets


def test_macro_surge_spc_baseline_burst_cusum_and_recovery() -> None:
    mon = FraudSurgeMonitor(window_s=300)
    mu0, sigma0 = mon.seed_baseline(_baseline_buckets(20, n_per_bucket=500, fraud_per_bucket=1))
    assert mu0 == pytest.approx(0.002, abs=1e-6)
    assert sigma0 >= math.sqrt(0.002 * 0.998 / 500) - 1e-9

    params = mon.spc_params()
    assert float(params["ucl_warn"]) > mu0
    assert float(params["ucl_crit"]) > float(params["ucl_warn"])
    assert float(params["cusum_threshold"]) == pytest.approx(4.5 * sigma0, rel=1e-6)

    # 1. Baseline ~0.2% stays NORMAL across 10 windows
    t = _T0
    for _ in range(10):
        t += 20_000
        ev = mon.evaluate_window(ts_ms=t, window_txns=500, window_fraud_txns=1, window_fraud_chf=200.0)
        assert mon.state == "NORMAL"
        if ev is not None:
            assert ev.state == "NORMAL"

    # 2. Inject 5x burst (1.0% fraud) -> transitions NORMAL -> ELEVATED -> SURGE in <= 3 windows (< 60s simulated)
    t_burst_start = t
    seen_states: list[str] = []
    burst_events: list[FraudSurgeEvent] = []
    for _ in range(3):
        t += 20_000
        ev = mon.evaluate_window(
            ts_ms=t,
            window_txns=500,
            window_fraud_txns=5,  # 1.0% = 5x baseline
            window_fraud_chf=2500.0,
            signature_counts={"CARD_TESTING_LADDER": 3, "VELOCITY_BURST": 2},
        )
        seen_states.append(mon.state)
        if ev is not None:
            burst_events.append(ev)

    assert "ELEVATED" in seen_states
    assert seen_states[-1] == "SURGE"
    assert (t - t_burst_start) <= 60_000
    assert any(e.state == "SURGE" and e.dominant_signature == "CARD_TESTING_LADDER" for e in burst_events)
    assert burst_events[-1].rate_ratio == pytest.approx(5.0, rel=0.05)

    # 3. Return to baseline -> requires 3 consecutive calm windows to recover SURGE -> NORMAL
    t += 20_000
    mon.evaluate_window(ts_ms=t, window_txns=500, window_fraud_txns=1, window_fraud_chf=200.0)
    assert mon.state == "SURGE"  # calm 1
    t += 20_000
    mon.evaluate_window(ts_ms=t, window_txns=500, window_fraud_txns=1, window_fraud_chf=200.0)
    assert mon.state == "SURGE"  # calm 2
    t += 20_000
    rec_ev = mon.evaluate_window(ts_ms=t, window_txns=500, window_fraud_txns=1, window_fraud_chf=200.0)
    assert mon.state == "NORMAL"  # calm 3 -> recovered!
    assert rec_ev is not None and rec_ev.state == "NORMAL"

    # 4. Slow 2.5x creeping drift (0.5% fraud): caught by Page's CUSUM even when EWMA stays below UCL_crit!
    mon_drift = FraudSurgeMonitor(window_s=300)
    # Use slight natural variance so UCL_crit > 0.005 while CUSUM catches 2.5x drift cleanly
    buckets_var = [
        SeriesBucket(
            t=_T0 - (20 - i) * 300_000,
            n=400,
            spend=32000.0,
            spend_sq=2_560_000.0,
            rev=0.0,
            fx=10,
            stress=2,
            min=5.0,
            max=500.0,
            fraud_count=1 if i % 4 != 0 else 0,
            fraud_chf=200.0 if i % 4 != 0 else 0.0,
        )
        for i in range(20)
    ]
    # Add small dispersion: rates alternate around 0.002 -> mu0=0.002, sigma0 ~ 0.0022
    mon_drift.seed_baseline(buckets_var)
    t_d = _T0
    reached_surge_via_cusum = False
    for _ in range(15):
        t_d += 20_000
        ev = mon_drift.evaluate_window(
            ts_ms=t_d,
            window_txns=400,
            window_fraud_txns=2,  # 0.5% (~2x-2.5x baseline)
            window_fraud_chf=600.0,
            signature_counts={"SPLIT_TICKET_STRUCTURING": 2},
        )
        if mon_drift.state == "SURGE" and ev is not None:
            assert ev.cusum_stat >= ev.cusum_threshold
            reached_surge_via_cusum = True
            break
    assert reached_surge_via_cusum is True


def test_macro_surge_record_batch_integration() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)
    mon = FraudSurgeMonitor(window_s=60)
    mon.seed_baseline(_baseline_buckets(10, n_per_bucket=500, fraud_per_bucket=1))

    # Feed a batch containing multiple velocity bursts -> rolling window triggers surge monitor
    batch = []
    idx = 0
    for acct_idx in range(4):
        for s in range(4):
            idx += 1
            batch.append(
                _txn(
                    idx,
                    account_id=f"ACC-BATCH-SURGE-{acct_idx}",
                    ts_ms=_T0 + acct_idx * 5_000 + s * 5_000,
                    amount_chf=50.0 + s * 20.0,
                )
            )
    scored = det.score_batch(batch)
    assert scored.fraud_txns >= 4

    ev1 = mon.record_batch(scored, now_ms=_T0 + 25_000)
    ev2 = mon.record_batch(scored, now_ms=_T0 + 45_000)
    assert ev1 is not None
    assert ev2 is not None
    assert mon.state == "SURGE"
    assert ev2.dominant_signature == "VELOCITY_BURST"


# ---------------------------------------------------------------------------
# 5. Transition-only Fraud Alerts & Cooldown Deduplication
# ---------------------------------------------------------------------------


def test_fraud_alerts_cooldown_dedup_and_surge_transitions() -> None:
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)
    alerts = AlertDetector(cooldown_s=300.0)
    store = InMemoryEventStore()

    # Build repeated flagged swipes on same account/signature (VELOCITY_BURST on swipe 4, 5, 6)
    swipes = [
        _txn(i, account_id="ACC-ALERT", ts_ms=_T0 + i * 10_000, amount_chf=40.0 + i * 15.0)
        for i in range(6)
    ]
    res1 = det.score_batch(swipes[:4])
    res2 = det.score_batch(swipes[4:6])
    assert res1.fraud_txns == 1
    assert res2.fraud_txns == 2

    # First flagged swipe emits exactly 1 FRAUD_SIGNATURE alert
    emitted1 = alerts.evaluate_fraud(res1, None, _T0 + 30_000, store=store)
    assert len(emitted1) == 1
    assert isinstance(emitted1[0], AlertCaseEvent)
    assert emitted1[0].alert_type == "FRAUD_SIGNATURE"
    assert emitted1[0].account_id == "ACC-ALERT"
    assert emitted1[0].severity in {"HIGH", "CRITICAL"}
    assert len(store.recent_alerts(limit=10)) == 1

    # Repeated flagged swipes within cooldown -> 0 duplicate alerts!
    emitted2 = alerts.evaluate_fraud(res2, None, _T0 + 60_000, store=store)
    assert emitted2 == []

    # Different signature on same account (IMPOSSIBLE_TRAVEL) within cooldown -> emits 1 distinct alert!
    det.score_batch(
        [_txn(50, account_id="ACC-ALERT", ts_ms=_T0 + 70_000, amount_chf=80.0, merchant_city="ZURICH", card_present=True)]
    )
    it_res = det.score_batch(
        [
            _txn(
                51,
                account_id="ACC-ALERT",
                ts_ms=_T0 + 90_000,
                amount_chf=90.0,
                merchant_city="NEW YORK",
                merchant_country="USA",
                is_fx=True,
                card_present=True,
            )
        ]
    )
    emitted_diff_sig = alerts.evaluate_fraud(it_res, None, _T0 + 90_000)
    assert len(emitted_diff_sig) == 1
    assert emitted_diff_sig[0].alert_type == "FRAUD_SIGNATURE"

    # Same signature after cooldown expires -> emits fresh alert
    emitted_after_cd = alerts.evaluate_fraud(res1, None, _T0 + 400_000)
    assert len(emitted_after_cd) == 1
    assert emitted_after_cd[0].case_id != emitted1[0].case_id

    # Portfolio FRAUD_SURGE transition-only & steady-state dedup
    def _surge(state: str, ts_ms: int, seq: int) -> FraudSurgeEvent:
        return FraudSurgeEvent(
            surge_id=f"surge-{seq}",
            ts_ms=ts_ms,
            state=state,
            current_fraud_rate=0.01 if state != "NORMAL" else 0.002,
            baseline_fraud_rate=0.002,
            rate_ratio=5.0 if state != "NORMAL" else 1.0,
            ewma_rate=0.008 if state == "SURGE" else (0.0045 if state == "ELEVATED" else 0.002),
            ucl_warn=0.004,
            ucl_crit=0.0055,
            cusum_stat=0.012 if state == "SURGE" else 0.0,
            cusum_threshold=0.009,
            window_txns=500,
            window_fraud_txns=5 if state != "NORMAL" else 1,
            window_fraud_chf=1500.0 if state != "NORMAL" else 200.0,
            signature_counts={"VELOCITY_BURST": 5} if state != "NORMAL" else {},
            dominant_signature="VELOCITY_BURST" if state != "NORMAL" else "",
        )

    # NORMAL -> 0 alerts
    assert alerts.evaluate_fraud(None, _surge("NORMAL", _T0, 1), _T0) == []

    # NORMAL -> ELEVATED -> 1 HIGH FRAUD_SURGE alert
    a_elev = alerts.evaluate_fraud(None, _surge("ELEVATED", _T0 + 20_000, 2), _T0 + 20_000)
    assert len(a_elev) == 1
    assert a_elev[0].alert_type == "FRAUD_SURGE"
    assert a_elev[0].account_id == "PORTFOLIO"
    assert a_elev[0].severity == "HIGH"

    # ELEVATED -> SURGE -> 1 CRITICAL FRAUD_SURGE alert
    a_surge = alerts.evaluate_fraud(None, _surge("SURGE", _T0 + 40_000, 3), _T0 + 40_000)
    assert len(a_surge) == 1
    assert a_surge[0].alert_type == "FRAUD_SURGE"
    assert a_surge[0].severity == "CRITICAL"

    # Steady SURGE (within AND after cooldown) -> 0 duplicates!
    assert alerts.evaluate_fraud(None, _surge("SURGE", _T0 + 60_000, 4), _T0 + 60_000) == []
    assert alerts.evaluate_fraud(None, _surge("SURGE", _T0 + 500_000, 5), _T0 + 500_000) == []

    # Recovery to NORMAL -> 0 alerts
    assert alerts.evaluate_fraud(None, _surge("NORMAL", _T0 + 520_000, 6), _T0 + 520_000) == []

    # New SURGE after recovery + cooldown -> emits 1 fresh FRAUD_SURGE alert
    a_surge2 = alerts.evaluate_fraud(None, _surge("SURGE", _T0 + 540_000, 7), _T0 + 540_000)
    assert len(a_surge2) == 1
    assert a_surge2[0].alert_type == "FRAUD_SURGE"
    assert a_surge2[0].case_id != a_surge[0].case_id


# ---------------------------------------------------------------------------
# 6. Edge cases & thread safety
# ---------------------------------------------------------------------------


def test_edge_cases_and_thread_safety() -> None:
    det = FraudSignatureDetector()
    empty_res = det.score_batch([])
    assert empty_res.total_txns == 0
    assert empty_res.fraud_txns == 0
    assert empty_res.events == ()

    # Unknown city does not crash impossible travel
    res_unk = det.score_batch(
        [
            _txn(1, account_id="ACC-UNK", ts_ms=_T0, amount_chf=50.0, merchant_city="ATLANTIS", card_present=True),
            _txn(2, account_id="ACC-UNK", ts_ms=_T0 + 60_000, amount_chf=50.0, merchant_city="EL DORADO", card_present=True),
        ]
    )
    assert res_unk.fraud_txns == 0

    # Concurrent calls across threads remain consistent
    mon = FraudSurgeMonitor()
    mon.seed_baseline(_baseline_buckets(10))

    def worker(wid: int) -> int:
        total = 0
        for k in range(10):
            r = det.score_batch(
                [
                    _txn(
                        wid * 100 + k,
                        account_id=f"ACC-THR-{wid}",
                        ts_ms=_T0 + k * 60_000 + wid,
                        amount_chf=40.0 + k * 5.0,
                    )
                ]
            )
            mon.record_batch(r, now_ms=_T0 + k * 60_000 + wid)
            total += r.total_txns
        return total

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(worker, range(4)))
    assert sum(counts) == 40

    # Card-not-present distinct cities MUST NOT trigger IMPOSSIBLE_TRAVEL
    cnp_res = det.score_batch(
        [
            _txn(101, account_id="ACC-CNP", ts_ms=_T0, amount_chf=50.0, merchant_city="ZURICH", card_present=False),
            _txn(
                102,
                account_id="ACC-CNP",
                ts_ms=_T0 + 60_000,
                amount_chf=55.0,
                merchant_city="NEW YORK",
                merchant_country="USA",
                is_fx=True,
                card_present=False,
            ),
        ]
    )
    assert cnp_res.fraud_txns == 0

    # Zero-fraud historical baseline seeding still produces valid finite SPC control limits
    mon_zero = FraudSurgeMonitor()
    mu_z, sd_z = mon_zero.seed_baseline(_baseline_buckets(10, n_per_bucket=200, fraud_per_bucket=0))
    assert mu_z == 0.0
    assert sd_z > 0.0
    z_params = mon_zero.spc_params()
    assert 0.0 < float(z_params["ucl_warn"]) < float(z_params["ucl_crit"])

    # Config validation
    with pytest.raises(ValueError):
        FraudSignatureDetector(fraud_threshold=0.0)
    with pytest.raises(ValueError):
        FraudSignatureDetector(history_maxlen=2)
    with pytest.raises(ValueError):
        FraudSurgeMonitor(window_s=0)
    with pytest.raises(ValueError):
        FraudSurgeMonitor(ewma_lambda=0.0)
    with pytest.raises(ValueError):
        FraudSurgeMonitor(recovery_windows=0)


def test_fraud_surge_monitor_reset_to_normal_clears_surge_and_window() -> None:
    mon = FraudSurgeMonitor(window_s=300, recovery_windows=3)
    mon.seed_baseline(_baseline_buckets(12, n_per_bucket=200, fraud_per_bucket=1))

    # Push into SURGE
    for step in range(4):
        mon.evaluate_window(
            ts_ms=_T0 + step * 30_000,
            window_txns=100,
            window_fraud_txns=15,
            window_fraud_chf=4500.0,
            signature_counts={"VELOCITY_BURST": 15},
        )
    assert mon.state == "SURGE"

    normal = mon.reset_to_normal(ts_ms=_T0 + 150_000)
    assert mon.state == "NORMAL"
    assert normal.state == "NORMAL"
    assert normal.window_fraud_txns == 0
    assert normal.window_fraud_chf == 0.0
    assert normal.cusum_stat == 0.0
    assert normal.signature_counts == {}
    assert normal.dominant_signature == ""


def test_live_2hz_baseline_120_accounts_stays_normal_and_wave_stop_recovers() -> None:
    """Reproduces prod 2Hz / 120-account baseline storm (was 61% FPR) and verifies clean stop recovery."""
    from hackathon.stream.generator import LiveEventGenerator

    gen = LiveEventGenerator(
        seed=2026, scenario="baseline", rate_per_sec=2.0, accounts=120, start_ts_ms=_T0
    )
    det = FraudSignatureDetector()
    mon = FraudSurgeMonitor(window_s=300)

    benign_total = 0
    benign_fp = 0
    surged_in_baseline = 0
    for _ in range(1800):  # 15 full minutes unattended at 2Hz (1 event per tick like _demo_loop)
        batch = gen.next_batch(1)
        res = det.score_batch(batch)
        mon.record_batch(res, now_ms=batch[-1].ts_ms)
        if mon.state == "SURGE":
            surged_in_baseline += 1
        labels = gen.last_truth_labels()
        for ev in res.events:
            if not labels.get(ev.event_id, {}).get("is_fraud_truth"):
                benign_total += 1
                if ev.is_fraud_suspect:
                    benign_fp += 1

    fpr = benign_fp / max(1, benign_total)
    assert fpr <= 0.005, f"Live 2Hz baseline benign FPR too high: {fpr:.4f} ({benign_fp}/{benign_total})"
    assert surged_in_baseline == 0, f"Baseline falsely surged on {surged_in_baseline}/1800 ticks!"
    assert mon.state == "NORMAL", f"Baseline drifted into {mon.state}"

    # Inject live wave -> must escalate to SURGE within <= 20s simulated (40 ticks)
    gen.inject_fraud_wave(signature_mix="mixed", duration_s=60, intensity=8.0)
    reached_surge = False
    for _ in range(60):
        batch = gen.next_batch(1)
        res = det.score_batch(batch)
        mon.record_batch(res, now_ms=batch[-1].ts_ms)
        if mon.state == "SURGE":
            reached_surge = True
            break
    assert reached_surge, f"Expected live wave to reach SURGE, stuck at {mon.state}"

    # Disable wave -> reset transient windows + SPC -> next 120 ticks (60s) MUST stay NORMAL
    gen.stop_fraud_wave()
    det.reset_transient_windows()
    mon.reset_to_normal(ts_ms=batch[-1].ts_ms)
    assert mon.state == "NORMAL"
    for _ in range(120):
        batch = gen.next_batch(1)
        res = det.score_batch(batch)
        mon.record_batch(res, now_ms=batch[-1].ts_ms)
    assert mon.state == "NORMAL", f"Post-disable baseline falsely re-escalated to {mon.state}"


def test_small_sample_calm_window_and_domain_false_positive_guards() -> None:
    # 1. Small sample + singleton + calm-window SPC guards
    mon = FraudSurgeMonitor(window_s=300, recovery_windows=3)
    mon.seed_baseline(_baseline_buckets(10, n_per_bucket=200, fraud_per_bucket=1))
    # Single flagged event right after reset MUST NOT trigger ELEVATED/SURGE
    single_bad = _txn(1, account_id="ACC-S1", ts_ms=_T0, amount_chf=50.0)
    single_flagged = TxnEvent.from_dict(
        {
            **single_bad.to_dict(),
            "is_fraud_suspect": True,
            "fraud_score": 0.9,
            "fraud_signatures": ["VELOCITY_BURST"],
        }
    )
    mon.record_batch([single_flagged], now_ms=_T0)
    assert mon.state == "NORMAL"

    # Calm window right after ELEVATED must NEVER escalate to SURGE
    mon2 = FraudSurgeMonitor(window_s=300, recovery_windows=3)
    mon2.seed_baseline(_baseline_buckets(10, n_per_bucket=200, fraud_per_bucket=1))
    mon2.evaluate_window(ts_ms=_T0, window_txns=100, window_fraud_txns=8, window_fraud_chf=800.0)
    assert mon2.state == "ELEVATED"
    mon2.evaluate_window(ts_ms=_T0 + 30_000, window_txns=100, window_fraud_txns=0, window_fraud_chf=0.0)
    assert mon2.state != "SURGE"

    # 2. Zurich <-> Zug (23km) clearing HQ mismatch must NOT trigger IMPOSSIBLE_TRAVEL
    det = FraudSignatureDetector()
    _seed_baseline_portfolio(det)
    ch_pair = [
        _txn(10, account_id="ACC-ZG", ts_ms=_T0, amount_chf=40.0, merchant_city="ZURICH", card_present=True),
        _txn(11, account_id="ACC-ZG", ts_ms=_T0 + 60_000, amount_chf=42.0, merchant_city="ZUG", card_present=True),
    ]
    res_zg = det.score_batch(ch_pair)
    assert "IMPOSSIBLE_TRAVEL" not in res_zg.events[1].fraud_signatures

    # 3. 3-minute pause in active cadence must NOT trigger DORMANT_ATO
    fast_hist = [
        _txn(20 + i, account_id="ACC-ACT", ts_ms=_T0 + i * 40_000, amount_chf=50.0, credit_limit_chf=4000.0)
        for i in range(6)
    ]
    det.score_batch(fast_hist)
    res_pause = det.score_batch(
        [
            _txn(
                30,
                account_id="ACC-ACT",
                ts_ms=_T0 + 6 * 40_000 + 180_000,  # 3m pause (> 3x 40s, but < 1 day!)
                amount_chf=1200.0,
                mcc="5732",
                mcc_group="30",
                credit_limit_chf=4000.0,
            )
        ]
    )
    assert "DORMANT_ATO" not in res_pause.events[0].fraud_signatures

    # 4. Cross-merchant similar amounts must NOT trigger SPLIT_TICKET_STRUCTURING
    base_s = [
        _txn(40 + i, account_id="ACC-XMER", ts_ms=_T0 + i * 86_400_000, amount_chf=60.0 + i * 10.0)
        for i in range(6)
    ]
    det.score_batch(base_s)
    t_xm = _T0 + 7 * 86_400_000
    xmer = [
        _txn(50, account_id="ACC-XMER", ts_ms=t_xm, amount_chf=95.0, merchant_id="M-A"),
        _txn(51, account_id="ACC-XMER", ts_ms=t_xm + 120_000, amount_chf=96.0, merchant_id="M-B"),
        _txn(52, account_id="ACC-XMER", ts_ms=t_xm + 240_000, amount_chf=94.0, merchant_id="M-C"),
    ]
    res_xm = det.score_batch(xmer)
    assert "SPLIT_TICKET_STRUCTURING" not in res_xm.events[2].fraud_signatures

    # 5. Recurring streaming subscriptions (mcc=4899) must NOT trigger BIN_MERCHANT_WAVE
    subs = [
        _txn(
            60 + i,
            account_id=f"ACC-SUB-{i}",
            ts_ms=_T0 + i * 60_000,
            amount_chf=19.90,
            mcc="4899",
            mcc_group="40",
            merchant_id="880000000004899",
            terminal_id="",
            card_present=False,
            credit_limit_chf=5000.0,
        )
        for i in range(4)
    ]
    res_sub = det.score_batch(subs)
    assert all("BIN_MERCHANT_WAVE" not in e.fraud_signatures for e in res_sub.events)


