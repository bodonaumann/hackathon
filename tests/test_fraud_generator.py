from __future__ import annotations

import csv
import math
import statistics
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hackathon.contract import load_dataset
from hackathon.live_contracts import ALLOWED_FRAUD_SIGNATURES, TxnEvent
from hackathon.stream.generator import MAX_RATE_PER_SEC, LiveEventGenerator
from hackathon.synth.generate import SCENARIOS, generate_dataset

START_TS_MS = 1_781_524_800_000  # 2026-06-15T12:00:00Z

_CITY_COORDS: dict[str, tuple[float, float]] = {
    "ZURICH": (47.3769, 8.5417),
    "BASEL": (47.5596, 7.5886),
    "BERN": (46.9480, 7.4474),
    "GENEVA": (46.2044, 6.1432),
    "LAUSANNE": (46.5197, 6.6323),
    "ST. GALLEN": (47.4245, 9.3767),
    "ZUG": (47.1662, 8.5155),
    "LUGANO": (46.0037, 8.9511),
    "MUNICH": (48.1351, 11.5820),
    "VIENNA": (48.2082, 16.3738),
    "PARIS": (48.8566, 2.3522),
    "MILAN": (45.4642, 9.1900),
    "BARCELONA": (41.3874, 2.1686),
    "LONDON": (51.5072, -0.1276),
    "NEW YORK": (40.7128, -74.0060),
    "TOKYO": (35.6762, 139.6503),
    "SINGAPORE": (1.3521, 103.8198),
    "BANGKOK": (13.7563, 100.5018),
}

_FORBIDDEN_LEAK_KEYS = frozenset(
    {"is_fraud_truth", "fraud_signature_truth", "episode_id", "hard_negative_type"}
)
_ECOM_MCCS = frozenset({"5999", "5964", "4899"})


def _haversine_km(city_a: str, city_b: str) -> float:
    lat1, lon1 = _CITY_COORDS[city_a.upper()]
    lat2, lon2 = _CITY_COORDS[city_b.upper()]
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _parse_offline_ts_s(date_str: str, time_str: str) -> int:
    from hackathon.stream.generator import _parse_synth_ts_ms

    return _parse_synth_ts_ms(date_str, time_str) // 1000


def _assert_no_truth_keys_recursive(obj: Any) -> None:
    if isinstance(obj, dict):
        overlap = _FORBIDDEN_LEAK_KEYS & set(obj.keys())
        assert not overlap, f"Leaked truth keys on wire: {sorted(overlap)}"
        for v in obj.values():
            _assert_no_truth_keys_recursive(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_truth_keys_recursive(item)


def test_fraud_wave_determinism_live_and_offline(tmp_path: Path) -> None:
    assert "fraud-wave" in SCENARIOS

    # Live determinism: identical (seed, "fraud-wave", start_ts_ms)
    g1 = LiveEventGenerator(
        seed=2026, scenario="fraud-wave", rate_per_sec=10.0, accounts=60, start_ts_ms=START_TS_MS
    )
    g2 = LiveEventGenerator(
        seed=2026, scenario="fraud-wave", rate_per_sec=10.0, accounts=60, start_ts_ms=START_TS_MS
    )
    g3 = LiveEventGenerator(
        seed=9090, scenario="fraud-wave", rate_per_sec=10.0, accounts=60, start_ts_ms=START_TS_MS
    )

    e1 = g1.next_batch(250)
    e2 = g2.next_batch(250)
    e3 = g3.next_batch(250)

    assert [e.event_id for e in e1] == [e.event_id for e in e2]
    assert [e.amount_chf for e in e1] == [e.amount_chf for e in e2]
    assert [e.ts_ms for e in e1] == [e.ts_ms for e in e2]
    assert e1 == e2
    assert g1.last_truth_labels() == g2.last_truth_labels()
    assert [e.amount_chf for e in e1] != [e.amount_chf for e in e3]

    # Offline determinism: byte-identical CSVs & fraud truth CSV
    out1, out2 = tmp_path / "fw1", tmp_path / "fw2"
    ft1, ft2 = tmp_path / "ft1.csv", tmp_path / "ft2.csv"
    generate_dataset(
        customers_n=40,
        months=3,
        end_ym="2026-11",
        seed=777,
        out_dir=out1,
        scenario="fraud-wave",
        fraud_truth_out=ft1,
    )
    generate_dataset(
        customers_n=40,
        months=3,
        end_ym="2026-11",
        seed=777,
        out_dir=out2,
        scenario="fraud-wave",
        fraud_truth_out=ft2,
    )
    assert (out1 / "cleared_transactions.csv").read_bytes() == (
        out2 / "cleared_transactions.csv"
    ).read_bytes()
    assert ft1.read_bytes() == ft2.read_bytes()


def test_offline_fraud_wave_emits_and_verifies_all_seven_signatures(tmp_path: Path) -> None:
    out_dir = tmp_path / "fraud_wave"
    acct_truth = tmp_path / "acct_truth.csv"
    fraud_truth = tmp_path / "fraud_truth.csv"

    generate_dataset(
        customers_n=80,
        months=4,
        end_ym="2026-11",
        seed=2026,
        out_dir=out_dir,
        scenario="fraud-wave",
        truth_out=acct_truth,
        fraud_truth_out=fraud_truth,
    )

    # Statement math and canonical loader remain 100% healthy
    bundle = load_dataset(out_dir)
    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    assert bundle.diagnostics.out_of_cycle_txn_rate < 0.02

    # Load account metadata & truth
    acct_limits: dict[str, float] = {}
    with (out_dir / "accounts.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            acct_limits[row["account_id"]] = float(row["credit_limit_amt"])

    acct_personas: dict[str, tuple[str, str]] = {}
    with acct_truth.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            acct_personas[row["account_id"]] = (row["spend_persona"], row["trajectory_class"])

    txns_by_id: dict[str, dict[str, str]] = {}
    with (out_dir / "cleared_transactions.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        assert not (_FORBIDDEN_LEAK_KEYS & set(reader.fieldnames))
        for row in reader:
            txns_by_id[row["transaction_id"]] = row

    truth_by_id: dict[str, dict[str, str]] = {}
    episodes: dict[str, list[dict[str, str]]] = defaultdict(list)
    ep_sig: dict[str, str] = {}
    with fraud_truth.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tid = row["transaction_id"]
            truth_by_id[tid] = row
            if row["is_fraud_truth"] == "1":
                ep_id = row["episode_id"]
                assert ep_id
                episodes[ep_id].append(txns_by_id[tid])
                ep_sig[ep_id] = row["fraud_signature_truth"]

    assert set(truth_by_id.keys()) == set(txns_by_id.keys())
    emitted_sigs = set(ep_sig.values())
    assert emitted_sigs == set(ALLOWED_FRAUD_SIGNATURES), (
        f"Missing signatures: {set(ALLOWED_FRAUD_SIGNATURES) - emitted_sigs}"
    )

    # Organic per-account baselines (excluding truth fraud)
    org_amts: dict[str, list[float]] = defaultdict(list)
    for tid, row in txns_by_id.items():
        if truth_by_id[tid]["is_fraud_truth"] == "0" and row["txn_type_code"] == "1030":
            org_amts[row["account_id"]].append(float(row["posting_amount"]))

    # Verify quantitative signature invariants per episode
    verified: set[str] = set()
    for ep_id, rows in episodes.items():
        sig = ep_sig[ep_id]
        rows_sorted = sorted(rows, key=lambda r: _parse_offline_ts_s(r["txn_date"], r["txn_time"]))
        ts_list = [_parse_offline_ts_s(r["txn_date"], r["txn_time"]) for r in rows_sorted]
        amts = [float(r["posting_amount"]) for r in rows_sorted]
        acct_id = rows_sorted[0]["account_id"]
        limit = acct_limits[acct_id]

        if sig == "CARD_TESTING_LADDER":
            probes = amts[:-1]
            cashout = amts[-1]
            assert len(probes) >= 3
            assert all(0.0 < p <= limit * 0.004 + 1e-6 for p in probes)
            assert (ts_list[-1] - ts_list[0]) <= 600
            assert cashout >= 12.0 * max(probes)
            verified.add(sig)

        elif sig == "VELOCITY_BURST":
            assert len(rows_sorted) >= 5
            gaps = [ts_list[i] - ts_list[i - 1] for i in range(1, len(ts_list))]
            assert all(0 <= g < 35 for g in gaps)
            assert len({r["merchant_id"] for r in rows_sorted}) >= 2
            verified.add(sig)

        elif sig == "IMPOSSIBLE_TRAVEL":
            assert len(rows_sorted) == 2
            r0, r1 = rows_sorted
            assert r0["terminal_id"] and r1["terminal_id"]
            assert r0["mcc"] not in _ECOM_MCCS and r1["mcc"] not in _ECOM_MCCS
            gap_s = ts_list[1] - ts_list[0]
            assert 0 < gap_s < 45 * 60
            dist_km = _haversine_km(r0["merchant_city"], r1["merchant_city"])
            speed_kmh = dist_km / (gap_s / 3600.0)
            assert speed_kmh > 900.0
            verified.add(sig)

        elif sig == "DORMANT_ATO":
            persona, traj = acct_personas[acct_id]
            assert persona == "LOW_ACTIVITY_DORMANT" or traj == "SILENT_ATTRITION"
            assert (ts_list[-1] - ts_list[0]) < 30 * 60
            assert sum(amts) >= 0.30 * limit
            assert all(r["txn_currency"] != "756" for r in rows_sorted)
            verified.add(sig)

        elif sig == "PEER_CHANNEL_BREAK":
            persona, _traj = acct_personas[acct_id]
            assert persona == "EVERYDAY_DOMESTIC"
            assert len(rows_sorted) >= 2
            med = statistics.median(org_amts[acct_id]) if org_amts[acct_id] else 45.0
            assert all(a >= 3.0 * med for a in amts)
            assert all(
                r["txn_currency"] != "756" or r["mcc"] in {"7995", "6011"} for r in rows_sorted
            )
            verified.add(sig)

        elif sig == "BIN_MERCHANT_WAVE":
            assert len({r["account_id"] for r in rows_sorted}) >= 4
            assert len({r["merchant_id"] for r in rows_sorted}) == 1
            assert len({r["terminal_id"] for r in rows_sorted}) == 1
            assert (ts_list[-1] - ts_list[0]) <= 600
            verified.add(sig)

        elif sig == "SPLIT_TICKET_STRUCTURING":
            assert len(rows_sorted) >= 4
            assert (ts_list[-1] - ts_list[0]) <= 15 * 60
            mean_a = statistics.mean(amts)
            cv = statistics.pstdev(amts) / mean_a
            assert cv < 0.05
            base_vals = sorted(org_amts[acct_id])
            q90 = base_vals[int(0.9 * (len(base_vals) - 1))] if base_vals else 100.0
            assert sum(amts) > q90
            verified.add(sig)

    assert verified == set(ALLOWED_FRAUD_SIGNATURES)


def test_live_fraud_wave_emits_all_seven_signatures_and_payload_fields() -> None:
    gen = LiveEventGenerator(
        seed=1337, scenario="fraud-wave", rate_per_sec=10.0, accounts=80, start_ts_ms=START_TS_MS
    )
    events = gen.next_batch(800)
    labels = gen.last_truth_labels()

    assert len(events) == 800
    assert all(ev.scenario == "fraud-wave" for ev in events)
    assert all(ev.event_id in labels for ev in events)

    # Required payload fields & zero wire truth leakage
    for ev in events:
        d = ev.to_dict()
        _assert_no_truth_keys_recursive(d)
        assert ev.is_fraud_suspect is False
        assert ev.fraud_score == 0.0
        assert ev.fraud_signatures == ()
        assert isinstance(ev.payload["card_present"], bool)
        assert isinstance(ev.payload["merchant_id"], str)
        assert isinstance(ev.payload["terminal_id"], str)
        assert TxnEvent.from_dict(d) == ev

    by_ep: dict[str, list[TxnEvent]] = defaultdict(list)
    ep_sig: dict[str, str] = {}
    for ev in events:
        meta = labels[ev.event_id]
        if meta["is_fraud_truth"]:
            by_ep[meta["episode_id"]].append(ev)
            ep_sig[meta["episode_id"]] = meta["fraud_signature_truth"]

    assert set(ep_sig.values()) == set(ALLOWED_FRAUD_SIGNATURES)

    # Verify all 7 signatures' structural invariants on live events too
    for sig_name, eps in (
        ("CARD_TESTING_LADDER", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "CARD_TESTING_LADDER"]),
        ("VELOCITY_BURST", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "VELOCITY_BURST"]),
        ("IMPOSSIBLE_TRAVEL", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "IMPOSSIBLE_TRAVEL"]),
        ("DORMANT_ATO", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "DORMANT_ATO"]),
        ("PEER_CHANNEL_BREAK", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "PEER_CHANNEL_BREAK"]),
        ("BIN_MERCHANT_WAVE", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "BIN_MERCHANT_WAVE"]),
        ("SPLIT_TICKET_STRUCTURING", [evs for eid, evs in by_ep.items() if ep_sig[eid] == "SPLIT_TICKET_STRUCTURING"]),
    ):
        assert eps, f"No live episode emitted for {sig_name}"
        ep_evs = eps[0]
        if sig_name == "CARD_TESTING_LADDER":
            probes = [e.amount_chf for e in ep_evs[:-1]]
            limit = float(ep_evs[0].payload["credit_limit_chf"])
            assert len(probes) >= 3
            assert all(0.0 < p <= limit * 0.004 + 1e-6 for p in probes)
            assert ep_evs[-1].amount_chf >= 12.0 * max(probes)
            assert (ep_evs[-1].ts_ms - ep_evs[0].ts_ms) <= 10 * 60 * 1000
        elif sig_name == "VELOCITY_BURST":
            assert len(ep_evs) >= 5
            gaps_s = [(ep_evs[i].ts_ms - ep_evs[i - 1].ts_ms) / 1000.0 for i in range(1, len(ep_evs))]
            assert all(0.0 < g < 35.0 for g in gaps_s)
            assert len({e.payload["merchant_id"] for e in ep_evs}) >= 2
        elif sig_name == "IMPOSSIBLE_TRAVEL":
            assert len(ep_evs) == 2
            e0, e1 = ep_evs
            assert e0.payload["card_present"] is True and e1.payload["card_present"] is True
            assert e0.payload["terminal_id"] and e1.payload["terminal_id"]
            gap_s = (e1.ts_ms - e0.ts_ms) / 1000.0
            assert 0 < gap_s < 45 * 60
            assert _haversine_km(e0.payload["merchant_city"], e1.payload["merchant_city"]) / (
                gap_s / 3600.0
            ) > 900.0
        elif sig_name == "DORMANT_ATO":
            limit = float(ep_evs[0].payload["credit_limit_chf"])
            assert sum(e.amount_chf for e in ep_evs) >= 0.30 * limit
            assert (ep_evs[-1].ts_ms - ep_evs[0].ts_ms) < 30 * 60 * 1000
            assert all(e.is_fx for e in ep_evs)
        elif sig_name == "PEER_CHANNEL_BREAK":
            assert len(ep_evs) >= 2
            assert all(e.is_fx or e.is_stress for e in ep_evs)
        elif sig_name == "BIN_MERCHANT_WAVE":
            assert len({e.account_id for e in ep_evs}) >= 4
            assert len({e.payload["merchant_id"] for e in ep_evs}) == 1
            assert len({e.payload["terminal_id"] for e in ep_evs}) == 1
            assert (ep_evs[-1].ts_ms - ep_evs[0].ts_ms) <= 10 * 60 * 1000
        elif sig_name == "SPLIT_TICKET_STRUCTURING":
            assert len(ep_evs) >= 4
            amts = [e.amount_chf for e in ep_evs]
            cv = statistics.pstdev(amts) / statistics.mean(amts)
            assert cv < 0.05
            assert (ep_evs[-1].ts_ms - ep_evs[0].ts_ms) <= 15 * 60 * 1000


def test_endemic_baseline_and_hard_negatives_have_no_fraud_truth_flags(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    endemic_dir = tmp_path / "endemic"
    clean_truth = tmp_path / "clean_truth.csv"
    endemic_truth = tmp_path / "endemic_truth.csv"
    fraud_truth = tmp_path / "endemic_fraud_truth.csv"

    generate_dataset(
        customers_n=100,
        months=6,
        end_ym="2026-11",
        seed=555,
        out_dir=clean_dir,
        scenario="baseline",
        truth_out=clean_truth,
    )
    generate_dataset(
        customers_n=100,
        months=6,
        end_ym="2026-11",
        seed=555,
        out_dir=endemic_dir,
        scenario="baseline",
        truth_out=endemic_truth,
        fraud_truth_out=fraud_truth,
        endemic_fraud=True,
    )

    # Account-level 3-axis truth untouched
    pd.testing.assert_frame_equal(pd.read_csv(clean_truth), pd.read_csv(endemic_truth))

    # Statement math still 1.0
    bundle = load_dataset(endemic_dir)
    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)

    txns_by_id: dict[str, dict[str, str]] = {}
    with (endemic_dir / "cleared_transactions.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            txns_by_id[row["transaction_id"]] = row

    fraud_count = 0
    total_count = 0
    hn_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    hn_types: dict[str, str] = {}
    with fraud_truth.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total_count += 1
            if row["is_fraud_truth"] == "1":
                fraud_count += 1
            hn = row.get("hard_negative_type", "")
            if hn:
                assert row["is_fraud_truth"] == "0"
                assert row["fraud_signature_truth"] == ""
                hn_groups[row["episode_id"]].append(txns_by_id[row["transaction_id"]])
                hn_types[row["episode_id"]] = hn

    endemic_rate = fraud_count / total_count
    assert 0.0005 <= endemic_rate <= 0.008, f"Unexpected endemic fraud rate: {endemic_rate:.4%}"

    seen_hn = set(hn_types.values())
    assert {"BENIGN_TRAVEL_GAP", "BENIGN_PARKING_MICRO", "BENIGN_RECURRING_SUB", "BENIGN_WHALE_SINGLE"} <= seen_hn

    # Verify benign travel gap > 8h and implied speed < 900 km/h
    travel_eps = [rows for eid, rows in hn_groups.items() if hn_types[eid] == "BENIGN_TRAVEL_GAP"]
    assert travel_eps
    for pair in travel_eps:
        assert len(pair) == 2
        r0, r1 = sorted(pair, key=lambda r: _parse_offline_ts_s(r["txn_date"], r["txn_time"]))
        gap_s = _parse_offline_ts_s(r1["txn_date"], r1["txn_time"]) - _parse_offline_ts_s(
            r0["txn_date"], r0["txn_time"]
        )
        assert gap_s > 8 * 3600
        speed_kmh = _haversine_km(r0["merchant_city"], r1["merchant_city"]) / (gap_s / 3600.0)
        assert speed_kmh < 900.0

    # Verify parking micro-txns without escalation jump
    parking_eps = [rows for eid, rows in hn_groups.items() if hn_types[eid] == "BENIGN_PARKING_MICRO"]
    assert parking_eps
    for micro in parking_eps:
        assert len(micro) >= 3
        amts = [float(r["posting_amount"]) for r in micro]
        assert max(amts) < 12.0 * min(amts)

    # Normal live traffic also produces parking micro-txns & benign travel gaps (> 8h) with is_fraud_truth=False
    live_gen = LiveEventGenerator(
        seed=88, scenario="baseline", rate_per_sec=10.0, accounts=40, start_ts_ms=START_TS_MS
    )
    morning = live_gen.next_batch(400)
    evening_ts = morning[-1].ts_ms + 9 * 3600 * 1000
    evening = live_gen.next_batch(200, now_ms=evening_ts)
    live_labels = live_gen.last_truth_labels()
    all_live = morning + evening

    live_hn_types = {
        live_labels[ev.event_id]["hard_negative_type"]
        for ev in all_live
        if live_labels[ev.event_id]["hard_negative_type"]
    }
    assert "BENIGN_PARKING_MICRO" in live_hn_types
    assert "BENIGN_TRAVEL_GAP" in live_hn_types
    for ev in all_live:
        meta = live_labels[ev.event_id]
        if meta["hard_negative_type"]:
            assert meta["is_fraud_truth"] is False
            assert meta["fraud_signature_truth"] == ""


def test_zero_truth_leakage_backfill_and_truth_path_guard(tmp_path: Path) -> None:
    out_dir = tmp_path / "dataset"
    with pytest.raises(ValueError):
        generate_dataset(
            customers_n=10,
            months=2,
            end_ym="2026-11",
            seed=11,
            out_dir=out_dir,
            scenario="fraud-wave",
            fraud_truth_out=out_dir / "leaked_truth.csv",
        )

    gen = LiveEventGenerator(seed=21, scenario="fraud-wave", accounts=16, start_ts_ms=START_TS_MS)
    batches = list(
        gen.generate_backfill(months=2, accounts=16, end_ts_ms=START_TS_MS, batch_size=200)
    )
    events = [ev for b in batches for ev in b]
    assert len(events) > 50
    for ev in events:
        _assert_no_truth_keys_recursive(ev.to_dict())
        assert isinstance(ev.payload["card_present"], bool)
        assert isinstance(ev.payload["merchant_id"], str)
        assert isinstance(ev.payload["terminal_id"], str)


def test_inject_fraud_wave_lifecycle_cap_monotonic_and_expiry() -> None:
    gen = LiveEventGenerator(
        seed=303, scenario="baseline", rate_per_sec=10.0, accounts=60, start_ts_ms=START_TS_MS
    )

    # Pre-wave baseline
    pre_events = gen.next_batch(300)
    pre_labels = gen.last_truth_labels()
    pre_fraud_rate = sum(pre_labels[e.event_id]["is_fraud_truth"] for e in pre_events) / len(
        pre_events
    )
    assert pre_fraud_rate < 0.02

    # Inject mixed wave for 60s at intensity=5.0
    wave_start = pre_events[-1].ts_ms + 100
    meta = gen.inject_fraud_wave(
        signature_mix="mixed", duration_s=60, intensity=5.0, now_ms=wave_start
    )
    assert meta["signature_mix"] == "mixed"
    assert meta["duration_s"] == 60
    assert meta["intensity"] == 5.0
    assert meta["episodes_queued"] >= 7
    assert meta["rate_per_sec"] <= MAX_RATE_PER_SEC

    # Emit 600 events over 60s (10 events/sec)
    wave_events = gen.next_batch(600)
    wave_labels = gen.last_truth_labels()
    wave_fraud_evs = [e for e in wave_events if wave_labels[e.event_id]["is_fraud_truth"]]
    wave_fraud_rate = len(wave_fraud_evs) / len(wave_events)
    assert wave_fraud_rate > max(0.05, pre_fraud_rate * 4.0)

    wave_sigs = {wave_labels[e.event_id]["fraud_signature_truth"] for e in wave_fraud_evs}
    assert wave_sigs == set(ALLOWED_FRAUD_SIGNATURES)

    # Post-wave: after wave duration expires, rate returns cleanly to baseline endemic level
    post_start = meta["end_ts_ms"] + 1000
    post_events: list[TxnEvent] = []
    t = post_start
    for _ in range(400):
        post_events.extend(gen.next_batch(1, now_ms=t))
        t += 100
    post_labels = gen.last_truth_labels()
    post_fraud_rate = sum(post_labels[e.event_id]["is_fraud_truth"] for e in post_events) / len(
        post_events
    )
    assert post_fraud_rate < 0.02
    assert post_fraud_rate < wave_fraud_rate * 0.4

    # Monotonic timestamps & unique IDs across entire lifecycle
    all_events = pre_events + wave_events + post_events
    ts_all = [e.ts_ms for e in all_events]
    assert all(ts_all[i] > ts_all[i - 1] for i in range(1, len(ts_all)))
    assert len({e.event_id for e in all_events}) == len(all_events)

    # Single-signature wave emits only that signature
    single_meta = gen.inject_fraud_wave(
        signature_mix="SPLIT_TICKET_STRUCTURING",
        duration_s=30,
        intensity=4.0,
        now_ms=t + 100,
    )
    assert single_meta["signature_mix"] == "SPLIT_TICKET_STRUCTURING"
    single_evs = gen.next_batch(300)
    single_labels = gen.last_truth_labels()
    single_sigs = {
        single_labels[e.event_id]["fraud_signature_truth"]
        for e in single_evs
        if single_labels[e.event_id]["is_fraud_truth"]
    }
    assert single_sigs == {"SPLIT_TICKET_STRUCTURING"}

    # Invalid wave parameters rejected
    with pytest.raises(ValueError):
        gen.inject_fraud_wave(signature_mix="NOT_A_SIG")
    with pytest.raises(ValueError):
        gen.inject_fraud_wave(duration_s=5)
    with pytest.raises(ValueError):
        gen.inject_fraud_wave(intensity=0.5)


def test_switch_scenario_fraud_wave_and_thread_safety() -> None:
    gen = LiveEventGenerator(
        seed=404, scenario="baseline", rate_per_sec=100.0, accounts=40, start_ts_ms=START_TS_MS
    )
    assert gen.rate_per_sec == MAX_RATE_PER_SEC

    assert gen.switch_scenario("fraud-wave") == "fraud-wave"
    fw_events = gen.next_batch(400)
    assert all(e.scenario == "fraud-wave" for e in fw_events)
    fw_labels = gen.last_truth_labels()
    assert any(fw_labels[e.event_id]["is_fraud_truth"] for e in fw_events)

    assert gen.switch_scenario("baseline") == "baseline"
    base_events = gen.next_batch(200)
    assert all(e.scenario == "baseline" for e in base_events)

    # Concurrent threads injecting waves and pulling batches
    collected: list[TxnEvent] = []
    collect_lock = threading.Lock()
    errors: list[BaseException] = []

    def producer() -> None:
        try:
            for _ in range(25):
                batch = gen.next_batch(4)
                with collect_lock:
                    collected.extend(batch)
        except (ValueError, TypeError, RuntimeError, KeyError, IndexError) as exc:  # pragma: no cover
            errors.append(exc)

    def injector() -> None:
        try:
            for sig in ("mixed", "VELOCITY_BURST", "IMPOSSIBLE_TRAVEL"):
                gen.inject_fraud_wave(signature_mix=sig, duration_s=20, intensity=3.0)
        except (ValueError, TypeError, RuntimeError, KeyError, IndexError) as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=producer),
        threading.Thread(target=producer),
        threading.Thread(target=injector),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert not errors
    assert len(collected) == 200
    assert len({e.event_id for e in collected}) == 200


def test_synth_cli_fraud_wave_and_endemic_flags(tmp_path: Path) -> None:
    from hackathon.synth.generate import main as synth_main

    out_dir = tmp_path / "cli_fw"
    ft_path = tmp_path / "cli_ft.csv"
    rc = synth_main([
        "--customers", "30",
        "--months", "2",
        "--end", "2026-11",
        "--seed", "99",
        "--out", str(out_dir),
        "--scenario", "fraud-wave",
        "--fraud-truth-out", str(ft_path),
    ])
    assert rc == 0
    assert ft_path.exists()
    with ft_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert any(r["is_fraud_truth"] == "1" for r in rows)

    # CLI rejects --fraud-truth-out inside --out
    with pytest.raises(ValueError):
        synth_main([
            "--customers", "10",
            "--months", "1",
            "--out", str(out_dir),
            "--scenario", "baseline",
            "--endemic-fraud",
            "--fraud-truth-out", str(out_dir / "bad_truth.csv"),
        ])


def _benign_impossible_travel_collisions(
    events: list[TxnEvent], labels: dict[str, dict[str, Any]]
) -> list[tuple[str, str, str, float, float]]:
    """Return any benign card-present event exceeding 900 km/h vs the account's prior CP event."""
    last_cp: dict[str, TxnEvent] = {}
    collisions: list[tuple[str, str, str, float, float]] = []
    for ev in events:
        if not ev.payload.get("card_present"):
            continue
        assert ev.payload.get("terminal_id"), f"card_present=True missing terminal_id on {ev.event_id}"
        if not labels[ev.event_id]["is_fraud_truth"]:
            prev = last_cp.get(ev.account_id)
            if prev is not None:
                c0 = prev.payload["merchant_city"]
                c1 = ev.payload["merchant_city"]
                if c0 and c1 and c0 != c1:
                    gap_s = (ev.ts_ms - prev.ts_ms) / 1000.0
                    if gap_s > 0:
                        dist_km = _haversine_km(c0, c1)
                        speed_kmh = dist_km / (gap_s / 3600.0)
                        if speed_kmh > 900.0:
                            collisions.append((ev.account_id, c0, c1, gap_s, speed_kmh))
        last_cp[ev.account_id] = ev
    return collisions


def test_zero_accidental_impossible_travel_collisions_in_benign_live_traffic() -> None:
    # 1. Baseline morning + >8h gap (triggers BENIGN_TRAVEL_GAP) + evening traffic
    gen = LiveEventGenerator(
        seed=88, scenario="baseline", rate_per_sec=10.0, accounts=40, start_ts_ms=START_TS_MS
    )
    morning = gen.next_batch(600)
    evening = gen.next_batch(400, now_ms=morning[-1].ts_ms + 9 * 3600 * 1000)
    all_base = morning + evening
    labels = gen.last_truth_labels()
    travel_evs = [
        e for e in evening if labels[e.event_id]["hard_negative_type"] == "BENIGN_TRAVEL_GAP"
    ]
    assert travel_evs
    assert all(e.payload["card_present"] is True and e.payload["terminal_id"] for e in travel_evs)
    base_collisions = _benign_impossible_travel_collisions(all_base, labels)
    assert not base_collisions, (
        f"Accidental benign IMPOSSIBLE_TRAVEL collisions in baseline: {base_collisions[:5]}"
    )

    # 2. High-FX (affluent-fx-skew), high-1140/1040 (recession-stress), and fraud-wave streams
    for sc in ("affluent-fx-skew", "recession-stress", "fraud-wave"):
        g = LiveEventGenerator(
            seed=77, scenario=sc, rate_per_sec=10.0, accounts=40, start_ts_ms=START_TS_MS
        )
        evs = g.next_batch(600)
        lbls = g.last_truth_labels()
        cols = _benign_impossible_travel_collisions(evs, lbls)
        assert not cols, f"Accidental benign IMPOSSIBLE_TRAVEL collisions in {sc}: {cols[:5]}"


def test_stop_fraud_wave_cancels_queued_wave_and_exits_fraud_wave_scenario() -> None:
    gen = LiveEventGenerator(
        seed=2026, scenario="baseline", rate_per_sec=10.0, accounts=60, start_ts_ms=START_TS_MS
    )
    info = gen.inject_fraud_wave(signature_mix="mixed", duration_s=90, intensity=8.0, now_ms=START_TS_MS)
    assert info["events_queued"] > 0

    stopped = gen.stop_fraud_wave()
    assert stopped["was_active"] is True
    assert stopped["events_cancelled"] == info["events_queued"]
    assert stopped["scenario"] == "baseline"

    # Subsequent batches stay at baseline endemic level (no wave flood)
    post = gen.next_batch(120)
    labels = gen.last_truth_labels()
    wave_fraud = [e for e in post if labels[e.event_id]["is_fraud_truth"]]
    assert len(wave_fraud) < 10

    # Idempotent when no wave is active
    stopped_again = gen.stop_fraud_wave()
    assert stopped_again["was_active"] is False
    assert stopped_again["events_cancelled"] == 0
    assert stopped_again["scenario"] == "baseline"

    # Also stops continuous fraud-wave scenario and reverts scenario to baseline
    gen.switch_scenario("fraud-wave")
    assert gen.scenario == "fraud-wave"
    stopped_sc = gen.stop_fraud_wave()
    assert stopped_sc["was_active"] is True
    assert stopped_sc["events_cancelled"] > 0
    assert stopped_sc["scenario"] == "baseline"
    assert gen.scenario == "baseline"



