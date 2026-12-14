"""Tests for two-speed live scorer, JSD drift detection, and transition-only alerts."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from hackathon.contract.loader import load_dataset
from hackathon.live_contracts import AlertCaseEvent, PortfolioSnapshotEvent, TxnEvent
from hackathon.model.classifier import (
    CUSTOMER_SEGMENTS,
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    CustomerClassifier,
)
from hackathon.store.memory_store import InMemoryEventStore
from hackathon.stream.alerts import DEFAULT_JSD_THRESHOLD, AlertDetector, derive_jsd_threshold
from hackathon.stream.scorer import TwoSpeedScorer, compute_jsd
from hackathon.synth.generate import generate_dataset

_BASE_TS_MS = int(datetime(2026, 6, 15, 10, 0, tzinfo=UTC).timestamp() * 1000)


def _make_evt(
    idx: int,
    *,
    account_id: str,
    ts_ms: int,
    scenario: str = "baseline",
    txn_role: str = "organic_spend",
    mcc_group: str = "10",
    amount_chf: float = 50.0,
    signed_chf: float | None = None,
    is_fx: bool = False,
    is_stress: bool = False,
    payload: dict | None = None,
) -> TxnEvent:
    s_chf = amount_chf if signed_chf is None else signed_chf
    return TxnEvent(
        event_id=f"evt-{account_id}-{idx}-{ts_ms}",
        ts_ms=ts_ms,
        event_type="cleared_txn",
        scenario=scenario,
        account_id=account_id,
        txn_role=txn_role,
        mcc_group=mcc_group,
        amount_chf=amount_chf,
        signed_chf=s_chf,
        is_fx=is_fx,
        is_stress=is_stress,
        payload=payload or {},
    )


def _bundle_to_txn_events(dataset_dir: Path, scenario: str, *, max_accounts: int = 80) -> list[TxnEvent]:
    """Convert a generated 7-table dataset into canonical TxnEvent records for slow-path testing."""
    bundle = load_dataset(dataset_dir)
    acct_ids = sorted(bundle.accounts["account_id"].unique().tolist())[:max_accounts]
    acct_set = set(acct_ids)
    acct_meta = bundle.accounts.set_index("account_id").to_dict(orient="index")
    mcc_map = dict(
        zip(
            bundle.merchant_categories["mcc"],
            bundle.merchant_categories["mcc_group"],
            strict=False,
        )
    )
    txns = bundle.transactions[bundle.transactions["account_id"].isin(acct_set)]

    events: list[TxnEvent] = []
    for idx, row in enumerate(txns.itertuples(index=False)):
        aid = str(row.account_id)
        meta = acct_meta[aid]
        dt_val = row.posting_date_dt if row.posting_date_dt is not None else row.txn_date_dt
        if dt_val is None or str(dt_val) == "NaT":
            continue
        ts_ms = int(dt_val.tz_localize(UTC).timestamp() * 1000) + (idx % 999)
        mcc_clean = str(row.mcc_clean)
        mcc_grp = mcc_map.get(mcc_clean, "UNKNOWN")
        role = str(row.txn_role)
        sem = str(row.txn_semantic)
        txn_curr = str(row.txn_currency).strip().upper()
        post_curr = str(row.posting_currency).strip().upper()
        is_fx = bool(txn_curr and post_curr and txn_curr != post_curr)
        is_stress = sem in {
            "debit_interest",
            "late_fee",
            "payment_reversal",
            "cash_advance",
            "gambling",
        }
        events.append(
            TxnEvent(
                event_id=f"{scenario}-{row.transaction_id}-{idx}",
                ts_ms=ts_ms,
                event_type="cleared_txn",
                scenario=scenario,
                account_id=aid,
                txn_role=role,
                mcc_group=mcc_grp,
                amount_chf=float(row.posting_amount),
                signed_chf=float(row.posting_amount_signed),
                is_fx=is_fx,
                is_stress=is_stress,
                payload={
                    "mcc": mcc_clean,
                    "txn_type_code": str(row.txn_type_code),
                    "txn_semantic": sem,
                    "txn_currency": txn_curr,
                    "posting_currency": post_curr,
                    "merchant_country": str(row.merchant_country),
                    "merchant_name": str(row.merchant_name),
                    "dcc_flag": str(row.dcc_flag),
                    "fixed_payment_code": str(meta.get("fixed_payment_code", "FULL")),
                    "credit_limit_amt": float(meta.get("credit_limit_amt", 5000.0)),
                    "payment_history": str(meta.get("payment_history", "")),
                    "auto_status_code": str(meta.get("auto_status_code", "NORM")),
                    "segment_code": str(meta.get("segment_code", "PRIVATE")),
                },
            )
        )
    return events


def _build_synthetic_multi_cycle_events(
    *,
    scenario: str = "baseline",
    n_cycles: int = 6,
) -> list[TxnEvent]:
    """Build deterministic multi-cycle events covering transactors, revolvers, hidden risk & emerging stress."""
    events: list[TxnEvent] = []
    idx = 0
    for c in range(n_cycles):
        cycle_ts = int(datetime(2026, 1 + c, 15, 12, 0, tzinfo=UTC).timestamp() * 1000)

        # 12 healthy domestic transactors (FULL pay)
        for i in range(12):
            aid = f"ACC-TR-{i:02d}"
            for j in range(3):
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + j * 1000,
                        scenario=scenario,
                        txn_role="organic_spend",
                        mcc_group="10",
                        amount_chf=80.0 + i * 5.0,
                        payload={
                            "mcc": "5411",
                            "fixed_payment_code": "FULL",
                            "credit_limit_amt": 5000.0,
                            "payment_history": "0" * n_cycles,
                        },
                    )
                )
            if c > 0:
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + 5000,
                        scenario=scenario,
                        txn_role="payment",
                        mcc_group="UNKNOWN",
                        amount_chf=3.0 * (80.0 + i * 5.0),
                        signed_chf=-3.0 * (80.0 + i * 5.0),
                        payload={
                            "txn_type_code": "1080",
                            "txn_semantic": "payment",
                            "fixed_payment_code": "FULL",
                            "credit_limit_amt": 5000.0,
                            "payment_history": "0" * n_cycles,
                        },
                    )
                )

        # 4 travel/FX transactors
        for i in range(4):
            aid = f"ACC-FX-{i:02d}"
            for j in range(2):
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + j * 1000,
                        scenario=scenario,
                        txn_role="organic_spend",
                        mcc_group="50",
                        amount_chf=600.0,
                        is_fx=True,
                        payload={
                            "mcc": "4511",
                            "txn_currency": "USD",
                            "posting_currency": "CHF",
                            "merchant_country": "USA",
                            "fixed_payment_code": "FULL",
                            "credit_limit_amt": 12000.0,
                            "payment_history": "0" * n_cycles,
                        },
                    )
                )
            if c > 0:
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + 5000,
                        scenario=scenario,
                        txn_role="payment",
                        mcc_group="UNKNOWN",
                        amount_chf=1200.0,
                        signed_chf=-1200.0,
                        payload={
                            "txn_type_code": "1080",
                            "txn_semantic": "payment",
                            "fixed_payment_code": "FULL",
                            "credit_limit_amt": 12000.0,
                            "payment_history": "0" * n_cycles,
                        },
                    )
                )

        # 4 FULL-contract chronic revolvers (HIDDEN_RISK!)
        for i in range(4):
            aid = f"ACC-HR-{i:02d}"
            idx += 1
            events.append(
                _make_evt(
                    idx,
                    account_id=aid,
                    ts_ms=cycle_ts + 1000,
                    scenario=scenario,
                    txn_role="organic_spend",
                    mcc_group="30",
                    amount_chf=500.0,
                    payload={
                        "mcc": "5311",
                        "fixed_payment_code": "FULL",
                        "credit_limit_amt": 4000.0,
                        "payment_history": "0" * n_cycles,
                    },
                )
            )
            idx += 1
            events.append(
                _make_evt(
                    idx,
                    account_id=aid,
                    ts_ms=cycle_ts + 2000,
                    scenario=scenario,
                    txn_role="fee_interest",
                    mcc_group="UNKNOWN",
                    amount_chf=25.0,
                    is_stress=True,
                    payload={
                        "txn_type_code": "1010",
                        "txn_semantic": "debit_interest",
                        "fixed_payment_code": "FULL",
                        "credit_limit_amt": 4000.0,
                        "payment_history": "0" * n_cycles,
                    },
                )
            )
            if c > 0:
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + 5000,
                        scenario=scenario,
                        txn_role="payment",
                        mcc_group="UNKNOWN",
                        amount_chf=100.0,
                        signed_chf=-100.0,
                        payload={
                            "txn_type_code": "1080",
                            "txn_semantic": "payment",
                            "fixed_payment_code": "FULL",
                            "credit_limit_amt": 4000.0,
                            "payment_history": "0" * n_cycles,
                        },
                    )
                )

        # 4 emerging-stress accounts (healthy H1, stressed + partial pay in H2)
        for i in range(4):
            aid = f"ACC-ES-{i:02d}"
            is_h2 = c >= n_cycles // 2
            idx += 1
            events.append(
                _make_evt(
                    idx,
                    account_id=aid,
                    ts_ms=cycle_ts + 1000,
                    scenario=scenario,
                    txn_role="organic_spend",
                    mcc_group="30",
                    amount_chf=900.0 if is_h2 else 300.0,
                    payload={
                        "mcc": "5311",
                        "fixed_payment_code": "MINP",
                        "credit_limit_amt": 3000.0,
                        "payment_history": ("110000" if is_h2 else "000000"),
                    },
                )
            )
            if is_h2:
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + 2000,
                        scenario=scenario,
                        txn_role="fee_interest",
                        mcc_group="UNKNOWN",
                        amount_chf=45.0,
                        is_stress=True,
                        payload={
                            "txn_type_code": "1060",
                            "txn_semantic": "late_fee",
                            "fixed_payment_code": "MINP",
                            "credit_limit_amt": 3000.0,
                            "payment_history": "110000",
                        },
                    )
                )
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + 3000,
                        scenario=scenario,
                        txn_role="organic_spend",
                        mcc_group="70",
                        amount_chf=400.0,
                        is_stress=True,
                        payload={
                            "mcc": "6011",
                            "txn_type_code": "1140",
                            "txn_semantic": "cash_advance",
                            "fixed_payment_code": "MINP",
                            "credit_limit_amt": 3000.0,
                            "payment_history": "110000",
                        },
                    )
                )
            if c > 0:
                pay_amt = 60.0 if is_h2 else 300.0
                idx += 1
                events.append(
                    _make_evt(
                        idx,
                        account_id=aid,
                        ts_ms=cycle_ts + 5000,
                        scenario=scenario,
                        txn_role="payment",
                        mcc_group="UNKNOWN",
                        amount_chf=pay_amt,
                        signed_chf=-pay_amt,
                        payload={
                            "txn_type_code": "1080",
                            "txn_semantic": "payment",
                            "fixed_payment_code": "MINP",
                            "credit_limit_amt": 3000.0,
                            "payment_history": ("110000" if is_h2 else "000000"),
                        },
                    )
                )
    return events


def test_fast_path_updates_counters_flags_acute_stress_under_5ms_without_fit_predict() -> None:
    scorer = TwoSpeedScorer()
    store = InMemoryEventStore()

    batch: list[TxnEvent] = []
    # 10 healthy accounts with normal domestic/FX spend
    for i in range(10):
        aid = f"ACC-OK-{i:02d}"
        for j in range(4):
            batch.append(
                _make_evt(
                    j,
                    account_id=aid,
                    ts_ms=_BASE_TS_MS + i * 100 + j * 10,
                    txn_role="organic_spend",
                    mcc_group="10",
                    amount_chf=40.0 + j * 5.0,
                    is_fx=(j == 0),
                    is_stress=False,
                )
            )

    # 1 stressed account with stress txns + FX + reversal
    batch.extend([
        _make_evt(
            1,
            account_id="ACC-STRESS",
            ts_ms=_BASE_TS_MS + 5000,
            txn_role="organic_spend",
            mcc_group="70",
            amount_chf=300.0,
            is_fx=True,
            is_stress=True,
        ),
        _make_evt(
            2,
            account_id="ACC-STRESS",
            ts_ms=_BASE_TS_MS + 5100,
            txn_role="fee_interest",
            mcc_group="UNKNOWN",
            amount_chf=35.0,
            is_fx=False,
            is_stress=True,
        ),
        _make_evt(
            3,
            account_id="ACC-STRESS",
            ts_ms=_BASE_TS_MS + 5200,
            txn_role="spend_reversal",
            mcc_group="30",
            amount_chf=50.0,
            signed_chf=-50.0,
            is_fx=False,
            is_stress=False,
        ),
    ])

    with patch.object(
        CustomerClassifier, "fit_predict", wraps=scorer._classifier.fit_predict
    ) as spy_fit:
        t0 = time.perf_counter()
        res = scorer.score_batch(batch)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        assert spy_fit.call_count == 0

    assert res.processed_events == len(batch)
    assert len(res.updated_accounts) == 11
    assert res.elapsed_ms < 5.0
    assert wall_ms < 5.0
    assert "ACC-STRESS" in res.acute_stress_accounts
    assert "ACC-OK-00" not in res.acute_stress_accounts

    st_stress = scorer.get_account_state("ACC-STRESS")
    assert st_stress is not None
    assert st_stress.cycle_spend_chf == pytest.approx(300.0)
    assert st_stress.cycle_txn_count == 3
    assert st_stress.stress_txn_count == 2
    assert st_stress.fx_txn_count == 1
    assert st_stress.reversal_chf == pytest.approx(50.0)
    assert st_stress.last_ts_ms == _BASE_TS_MS + 5200
    assert st_stress.acute_stress_flag is True

    st_ok = scorer.get_account_state("ACC-OK-00")
    assert st_ok is not None
    assert st_ok.cycle_spend_chf == pytest.approx(40.0 + 45.0 + 50.0 + 55.0)
    assert st_ok.cycle_txn_count == 4
    assert st_ok.fx_txn_count == 1
    assert st_ok.stress_txn_count == 0
    assert st_ok.acute_stress_flag is False

    synced = scorer.sync_account_states(store)
    assert synced == 11
    persisted = store.list_account_states(limit=50)
    assert len(persisted) == 11
    by_id = {d["account_id"]: d for d in persisted}
    assert by_id["ACC-STRESS"]["acute_stress_flag"] is True
    assert by_id["ACC-STRESS"]["stress_txn_count"] == 2


def test_fast_path_acute_stress_is_scale_invariant() -> None:
    def _run(scale: float) -> tuple[str, ...]:
        sc = TwoSpeedScorer()
        evts: list[TxnEvent] = []
        for i in range(12):
            for j in range(3):
                evts.append(
                    _make_evt(
                        j,
                        account_id=f"ACC-{i:02d}",
                        ts_ms=_BASE_TS_MS + i * 100 + j,
                        amount_chf=(60.0 + i * 2.0) * scale,
                        is_stress=(i == 11 and j < 2),
                    )
                )
        return sc.score_batch(evts).acute_stress_accounts

    assert _run(1.0) == ("ACC-11",)
    assert _run(1.8) == _run(1.0)
    assert _run(0.05) == _run(1.0)


def test_slow_path_delegates_to_customer_classifier_and_emits_valid_snapshot() -> None:
    store = InMemoryEventStore()
    events = _build_synthetic_multi_cycle_events(scenario="baseline", n_cycles=6)
    store.ingest_batch(events, notify=False)

    scorer = TwoSpeedScorer(debounce_s=30.0)
    now_ms = max(ev.ts_ms for ev in events) + 1_000
    window_ms = now_ms - min(ev.ts_ms for ev in events) + 10_000

    with patch.object(
        CustomerClassifier, "fit_predict", wraps=scorer._classifier.fit_predict
    ) as spy_fit:
        result = scorer.refit_portfolio(
            store,
            scenario="baseline",
            now_ms=now_ms,
            window_ms=window_ms,
            force=True,
        )
        assert spy_fit.call_count == 1

        # Debounced within 30s when force=False
        debounced = scorer.refit_portfolio(
            store,
            scenario="baseline",
            now_ms=now_ms + 10_000,
            window_ms=window_ms,
            force=False,
        )
        assert debounced is None
        assert spy_fit.call_count == 1

        # Runs again after debounce window passes
        after_debounce = scorer.refit_portfolio(
            store,
            scenario="baseline",
            now_ms=now_ms + 35_000,
            window_ms=window_ms,
            force=False,
        )
        assert after_debounce is not None
        assert after_debounce.refitted is True
        assert spy_fit.call_count == 2

    assert result is not None
    assert result.refitted is True
    snap = result.snapshot
    assert isinstance(snap, PortfolioSnapshotEvent)
    assert snap.scenario == "baseline"
    assert snap.window_txns == len(events)
    assert snap.seq_id == store.current_watermark()
    assert set(snap.segment_counts.keys()) == set(CUSTOMER_SEGMENTS)
    assert sum(snap.segment_counts.values()) == 24
    assert set(snap.axis_counts.keys()) == {"payment_class", "spend_persona", "trajectory_class"}
    assert set(snap.axis_counts["payment_class"].keys()) == set(PAYMENT_CLASSES)
    assert set(snap.axis_counts["spend_persona"].keys()) == set(SPEND_PERSONAS)
    assert set(snap.axis_counts["trajectory_class"].keys()) == set(TRAJECTORY_CLASSES)
    assert 0.0 <= snap.jsd_vs_baseline <= 1.0
    assert snap.jsd_vs_baseline == pytest.approx(0.0, abs=1e-9)
    assert snap.statement_math_ok_rate == pytest.approx(1.0)
    assert snap.hidden_risk_count >= 1
    assert snap.emerging_stress_count >= 1

    # Persisted to store (latest snapshot is after_debounce) and cached in account states
    assert store.latest_snapshot() == after_debounce.snapshot
    hr_state = scorer.get_account_state("ACC-HR-00")
    assert hr_state is not None
    assert hr_state.current_segment in CUSTOMER_SEGMENTS
    assert hr_state.payment_class in PAYMENT_CLASSES
    assert hr_state.trajectory_class in TRAJECTORY_CLASSES
    assert any(t.transition_type == "HIDDEN_RISK" for t in result.transitions)
    assert any(t.transition_type == "EMERGING_STRESS" for t in result.transitions)


def test_transition_only_alerts_and_cooldown_dedup() -> None:
    detector = AlertDetector(cooldown_s=300.0)
    t0 = _BASE_TS_MS

    cases = [
        (
            "ACC-ES",
            "EMERGING_STRESS",
            {
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "TRANSACTOR",
                "trajectory_class": "EMERGING_STRESS",
                "fixed_payment_code": "FULL",
            },
            {
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "TRANSACTOR",
                "trajectory_class": "STABLE",
                "fixed_payment_code": "FULL",
            },
        ),
        (
            "ACC-REV",
            "REVOLVER",
            {
                "customer_segment": "REVOLVER",
                "payment_class": "CHRONIC_REVOLVER",
                "trajectory_class": "STABLE",
                "fixed_payment_code": "MINP",
            },
            {
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "TRANSACTOR",
                "trajectory_class": "STABLE",
                "fixed_payment_code": "MINP",
            },
        ),
        (
            "ACC-HR",
            "HIDDEN_RISK",
            {
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "CHRONIC_REVOLVER",
                "trajectory_class": "STABLE",
                "fixed_payment_code": "FULL",
            },
            {
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "TRANSACTOR",
                "trajectory_class": "STABLE",
                "fixed_payment_code": "FULL",
            },
        ),
        (
            "ACC-SA",
            "SILENT_ATTRITION",
            {
                "customer_segment": "DECLINING_ACTIVITY",
                "payment_class": "TRANSACTOR",
                "trajectory_class": "SILENT_ATTRITION",
                "fixed_payment_code": "FULL",
            },
            {
                "customer_segment": "DINING_EVERYDAY",
                "payment_class": "TRANSACTOR",
                "trajectory_class": "STABLE",
                "fixed_payment_code": "FULL",
            },
        ),
    ]

    for acct_id, expected_type, alert_kwargs, healthy_kwargs in cases:
        # 1. Enter alert state -> emits exactly 1 AlertCaseEvent
        first = detector.evaluate_account(acct_id, ts_ms=t0, drivers=["test_driver=+2.5z"], **alert_kwargs)
        assert len(first) == 1
        assert isinstance(first[0], AlertCaseEvent)
        assert first[0].alert_type == expected_type
        assert first[0].account_id == acct_id
        assert len(first[0].drivers) >= 1

        # 2. Repeat same state within cooldown -> 0 duplicates
        dup_in_cd = detector.evaluate_account(acct_id, ts_ms=t0 + 60_000, **alert_kwargs)
        assert dup_in_cd == []

        # 3. Repeat same state even after cooldown (no exit/re-entry) -> 0 duplicates
        dup_after_cd = detector.evaluate_account(acct_id, ts_ms=t0 + 400_000, **alert_kwargs)
        assert dup_after_cd == []

        # 4. Exit alert state and re-enter within cooldown -> suppressed
        # Start fresh account for within-cooldown flap check
        flap_id = f"{acct_id}-FLAP"
        f1 = detector.evaluate_account(flap_id, ts_ms=t0, **alert_kwargs)
        assert len(f1) == 1
        assert detector.evaluate_account(flap_id, ts_ms=t0 + 10_000, **healthy_kwargs) == []
        assert detector.evaluate_account(flap_id, ts_ms=t0 + 20_000, **alert_kwargs) == []

        # 5. Exit alert state and re-enter after cooldown -> emits a new alert
        assert detector.evaluate_account(acct_id, ts_ms=t0 + 450_000, **healthy_kwargs) == []
        reentered = detector.evaluate_account(acct_id, ts_ms=t0 + 500_000, **alert_kwargs)
        assert len(reentered) == 1
        assert reentered[0].alert_type == expected_type
        assert reentered[0].case_id != first[0].case_id


def test_derive_jsd_threshold_and_drift_spike_on_recession_stress(tmp_path: Path) -> None:
    # Fallback when < 3 samples
    assert derive_jsd_threshold(None) == pytest.approx(DEFAULT_JSD_THRESHOLD)
    assert derive_jsd_threshold([0.004, 0.006]) == pytest.approx(DEFAULT_JSD_THRESHOLD)

    # Derived from baseline dispersion (scale-appropriate & bounded)
    low_noise = derive_jsd_threshold([0.002, 0.004, 0.003, 0.005, 0.003])
    high_noise = derive_jsd_threshold([0.01, 0.03, 0.02, 0.05, 0.04])
    assert 0.0 < low_noise < high_noise < 1.0

    # Generate genuine baseline vs recession-stress Swiss portfolios
    base_dir = tmp_path / "baseline"
    stress_dir = tmp_path / "recession"
    generate_dataset(
        customers_n=80, months=6, end_ym="2026-06", seed=2026, out_dir=base_dir, scenario="baseline"
    )
    generate_dataset(
        customers_n=80,
        months=6,
        end_ym="2026-06",
        seed=2026,
        out_dir=stress_dir,
        scenario="recession-stress",
    )

    base_events = _bundle_to_txn_events(base_dir, "baseline", max_accounts=80)
    stress_events = _bundle_to_txn_events(stress_dir, "recession-stress", max_accounts=80)

    # Compute baseline-to-baseline JSD dispersion via subsamples to derive threshold
    store_base = InMemoryEventStore()
    store_base.ingest_batch(base_events, notify=False)

    scorer = TwoSpeedScorer(debounce_s=30.0)
    base_to = max(ev.ts_ms for ev in base_events) + 1_000
    base_win = base_to - min(ev.ts_ms for ev in base_events) + 10_000

    base_refit = scorer.refit_portfolio(
        store_base,
        scenario="baseline",
        now_ms=base_to,
        window_ms=base_win,
        force=True,
    )
    assert base_refit is not None
    assert base_refit.snapshot.jsd_vs_baseline == pytest.approx(0.0, abs=1e-9)

    threshold = derive_jsd_threshold([0.001, 0.003, 0.002, 0.004, 0.002])
    detector = AlertDetector(cooldown_s=300.0, jsd_threshold=threshold)

    # Baseline refit must NOT emit DRIFT_SPIKE
    base_alerts = detector.evaluate_refit(base_refit)
    assert not any(a.alert_type == "DRIFT_SPIKE" for a in base_alerts)

    # Shift to recession-stress portfolio
    store_stress = InMemoryEventStore()
    store_stress.ingest_batch(stress_events, notify=False)
    stress_to = max(ev.ts_ms for ev in stress_events) + 1_000
    stress_win = stress_to - min(ev.ts_ms for ev in stress_events) + 10_000

    stress_refit = scorer.refit_portfolio(
        store_stress,
        scenario="recession-stress",
        now_ms=stress_to,
        window_ms=stress_win,
        force=True,
    )
    assert stress_refit is not None
    assert stress_refit.snapshot.jsd_vs_baseline > threshold
    assert 0.0 < stress_refit.snapshot.jsd_vs_baseline <= 1.0

    stress_alerts = detector.evaluate_refit(stress_refit, store=store_stress)
    drift_alerts = [a for a in stress_alerts if a.alert_type == "DRIFT_SPIKE"]
    assert len(drift_alerts) == 1
    assert drift_alerts[0].severity in {"HIGH", "CRITICAL"}
    assert store_stress.recent_alerts(limit=50)

    # Repeated drift spike while still above threshold emits zero duplicates
    dup_drift = detector.evaluate_snapshot(stress_refit.snapshot)
    assert dup_drift is None


def test_compute_jsd_bounds_and_empty_inputs() -> None:
    p = {"REVOLVER": 20, "DINING_EVERYDAY": 80}
    q = {"REVOLVER": 80, "DINING_EVERYDAY": 20}
    disjoint_p = {"REVOLVER": 100, "DINING_EVERYDAY": 0}
    disjoint_q = {"REVOLVER": 0, "DINING_EVERYDAY": 100}

    assert compute_jsd(p, p) == pytest.approx(0.0, abs=1e-9)
    assert compute_jsd(disjoint_p, disjoint_q) == pytest.approx(1.0, abs=1e-9)
    val = compute_jsd(p, q)
    assert 0.0 < val < 1.0
    assert val == pytest.approx(compute_jsd(q, p), abs=1e-9)
    assert compute_jsd({}, {}) == 0.0

    scorer = TwoSpeedScorer()
    empty_fast = scorer.score_batch([])
    assert empty_fast.processed_events == 0
    assert empty_fast.updated_accounts == ()
    assert empty_fast.acute_stress_accounts == ()

    empty_store = InMemoryEventStore()
    empty_refit = scorer.refit_portfolio(empty_store, scenario="baseline", now_ms=_BASE_TS_MS, force=True)
    assert empty_refit is not None
    assert empty_refit.snapshot.window_txns == 0
    assert set(empty_refit.snapshot.segment_counts.keys()) == set(CUSTOMER_SEGMENTS)
    assert sum(empty_refit.snapshot.segment_counts.values()) == 0
    assert empty_refit.snapshot.statement_math_ok_rate == 1.0
    assert empty_refit.transitions == []


def test_fast_and_slow_path_concurrent_thread_safety() -> None:
    store = InMemoryEventStore()
    seed_events = _build_synthetic_multi_cycle_events(scenario="baseline", n_cycles=4)
    store.ingest_batch(seed_events, notify=False)
    scorer = TwoSpeedScorer(debounce_s=0.0)

    def fast_worker(worker_id: int) -> None:
        for k in range(15):
            batch = [
                _make_evt(
                    worker_id * 100 + k,
                    account_id=f"ACC-TR-{k % 12:02d}",
                    ts_ms=_BASE_TS_MS + k * 1000 + worker_id,
                    amount_chf=25.0,
                )
            ]
            scorer.score_batch(batch)

    def slow_worker() -> None:
        now_ms = max(ev.ts_ms for ev in seed_events) + 1_000
        win_ms = now_ms - min(ev.ts_ms for ev in seed_events) + 10_000
        for _ in range(3):
            scorer.refit_portfolio(
                store,
                scenario="baseline",
                now_ms=now_ms,
                window_ms=win_ms,
                force=True,
            )

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(fast_worker, 0),
            pool.submit(fast_worker, 1),
            pool.submit(slow_worker),
        ]
        for fut in futures:
            fut.result()

    total_cnt = sum(
        (scorer.get_account_state(f"ACC-TR-{i:02d}").cycle_txn_count)
        for i in range(12)
        if scorer.get_account_state(f"ACC-TR-{i:02d}") is not None
    )
    assert total_cnt == 30


def test_drift_spike_cooldown_exit_and_reentry() -> None:
    detector = AlertDetector(cooldown_s=300.0, jsd_threshold=0.05)

    def _snap(ts_ms: int, jsd: float, seq: int) -> PortfolioSnapshotEvent:
        return PortfolioSnapshotEvent(
            snapshot_id=f"snap-{seq}",
            seq_id=seq,
            ts_ms=ts_ms,
            scenario="recession-stress" if jsd > 0.05 else "baseline",
            window_txns=100,
            segment_counts={s: 10 for s in CUSTOMER_SEGMENTS},
            axis_counts={},
            jsd_vs_baseline=jsd,
            statement_math_ok_rate=1.0,
            hidden_risk_count=0,
            emerging_stress_count=0,
        )

    t0 = _BASE_TS_MS
    a1 = detector.evaluate_snapshot(_snap(t0, 0.12, 1))
    assert a1 is not None and a1.alert_type == "DRIFT_SPIKE" and a1.severity == "CRITICAL"

    # Still spiking -> no duplicate
    assert detector.evaluate_snapshot(_snap(t0 + 60_000, 0.14, 2)) is None

    # Exit spike, re-enter within cooldown -> suppressed
    assert detector.evaluate_snapshot(_snap(t0 + 100_000, 0.01, 3)) is None
    assert detector.evaluate_snapshot(_snap(t0 + 120_000, 0.08, 4)) is None

    # Exit spike, re-enter after cooldown -> new DRIFT_SPIKE emitted
    assert detector.evaluate_snapshot(_snap(t0 + 350_000, 0.01, 5)) is None
    a2 = detector.evaluate_snapshot(_snap(t0 + 400_000, 0.07, 6))
    assert a2 is not None and a2.alert_type == "DRIFT_SPIKE" and a2.severity == "HIGH"
    assert a2.case_id != a1.case_id

    # Re-deriving threshold from baseline samples updates property cleanly
    new_thr = detector.update_jsd_threshold([0.002, 0.003, 0.004, 0.002])
    assert detector.jsd_threshold == pytest.approx(new_thr)


def test_swipe_only_window_and_config_validation() -> None:
    store = InMemoryEventStore()
    evts = [
        _make_evt(
            i,
            account_id=f"ACC-SW-{i % 8:02d}",
            ts_ms=int(datetime(2026, 1 + (i // 8) % 3, 10, 12, 0, tzinfo=UTC).timestamp() * 1000)
            + i,
            txn_role="organic_spend",
            mcc_group="10" if i % 2 == 0 else "40",
            amount_chf=75.0 + (i % 5) * 10.0,
            is_stress=(i % 8 == 7),
        )
        for i in range(48)
    ]
    store.ingest_batch(evts, notify=False)

    scorer = TwoSpeedScorer(debounce_s=30.0)
    now_ms = max(e.ts_ms for e in evts) + 1_000
    win_ms = now_ms - min(e.ts_ms for e in evts) + 10_000
    res = scorer.refit_portfolio(store, scenario="baseline", now_ms=now_ms, window_ms=win_ms, force=True)
    assert res is not None
    assert res.snapshot.statement_math_ok_rate == pytest.approx(1.0)
    assert sum(res.snapshot.segment_counts.values()) == 8

    # Low-risk prior (MINP + TRANSACTOR -> stressed) triggers HIDDEN_RISK
    det = AlertDetector(cooldown_s=60.0)
    assert (
        det.evaluate_account(
            "ACC-LRP",
            ts_ms=_BASE_TS_MS,
            customer_segment="DINING_EVERYDAY",
            payment_class="TRANSACTOR",
            trajectory_class="STABLE",
            fixed_payment_code="MINP",
            had_low_risk_prior=True,
        )
        == []
    )
    alerts = det.evaluate_account(
        "ACC-LRP",
        ts_ms=_BASE_TS_MS + 10_000,
        customer_segment="DINING_EVERYDAY",
        payment_class="CHRONIC_REVOLVER",
        trajectory_class="STABLE",
        fixed_payment_code="MINP",
        had_low_risk_prior=True,
    )
    assert [a.alert_type for a in alerts] == ["HIDDEN_RISK"]

    with pytest.raises(ValueError):
        TwoSpeedScorer(debounce_s=-1.0)
    with pytest.raises(ValueError):
        TwoSpeedScorer(default_window_ms=0)
    with pytest.raises(ValueError):
        AlertDetector(cooldown_s=-5.0)
    with pytest.raises(ValueError):
        AlertDetector(jsd_threshold=0.0)
    with pytest.raises(ValueError):
        AlertDetector(jsd_threshold=1.5)

