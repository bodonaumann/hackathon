from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from hackathon.contract import EXPECTED_TABLES, load_dataset

GEN_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "hackathon" / "synth" / "generate.py"


def _run_gen(
    out_dir: Path,
    *,
    customers: int = 80,
    months: int = 12,
    seed: int = 2026,
    scenario: str = "baseline",
    sample: int | None = None,
    truth_out: Path | None = None,
) -> None:
    cmd = [
        sys.executable,
        str(GEN_SCRIPT),
        "--customers",
        str(customers),
        "--months",
        str(months),
        "--end",
        "2026-11",
        "--seed",
        str(seed),
        "--out",
        str(out_dir),
        "--scenario",
        scenario,
    ]
    if sample is not None:
        cmd += ["--sample", str(sample)]
    if truth_out is not None:
        cmd += ["--truth-out", str(truth_out)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"generate.py failed: {res.stderr}\n{res.stdout}"


def test_baseline_schema_determinism_sample_and_contract_roundtrip(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    truth1 = tmp_path / "truth1.csv"

    _run_gen(out1, customers=60, months=12, seed=42, sample=5, truth_out=truth1)
    _run_gen(out2, customers=60, months=12, seed=42)

    # Exact 7 tables, no ground_truth leaked inside dataset dir
    assert not (out1 / "ground_truth.csv").exists()
    assert truth1.exists()

    for tbl, expected_cols in EXPECTED_TABLES.items():
        p1 = out1 / tbl
        p2 = out2 / tbl
        assert p1.exists(), f"missing {tbl}"
        # Byte-identical determinism for same seed
        assert p1.read_bytes() == p2.read_bytes(), f"non-deterministic output in {tbl}"
        with p1.open(encoding="utf-8") as f:
            header = next(csv.reader(f))
        assert tuple(header) == expected_cols

        sample_p = out1 / "sample" / tbl
        assert sample_p.exists()
        with sample_p.open(encoding="utf-8") as f:
            sample_rows = list(csv.reader(f))
        assert 1 <= len(sample_rows) - 1 <= 5

    # Round-trip through contract loader
    bundle = load_dataset(out1)
    assert bundle.diagnostics.row_counts["accounts.csv"] == 60
    assert bundle.diagnostics.row_counts["customers.csv"] > 60  # additional cardholders exist
    assert bundle.diagnostics.row_counts["account_statements.csv"] == 60 * 12
    assert bundle.diagnostics.statement_scale == 100.0
    assert bundle.diagnostics.balance_scale == 100.0
    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    assert bundle.diagnostics.out_of_cycle_txn_rate < 0.02

    # Verify zero real data patterns
    assert bundle.customers["first_name"].str.endswith("-TESTFN").all()
    assert bundle.customers["family_name"].str.endswith("-TESTDATALN").all()
    assert bundle.cards["pan"].str.startswith(("411111", "555555")).all()

    # Ground truth has all 3 axes for every account
    gt = pd.read_csv(truth1)
    assert len(gt) == 60
    assert set(gt.columns) >= {"account_id", "payment_class", "spend_persona", "trajectory_class"}
    assert set(gt["account_id"]) == set(bundle.accounts["account_id"])

    # account_type_code semantics: COMMERCIAL emits 0001 (HAKA only); PRIVATE emits 0001/0002/0003 (HAKA/2.KA/ZUKA)
    com_atcs = set(
        bundle.accounts.loc[bundle.accounts["segment_code"] == "COMMERCIAL", "account_type_code"]
    )
    priv_atcs = set(
        bundle.accounts.loc[bundle.accounts["segment_code"] == "PRIVATE", "account_type_code"]
    )
    assert com_atcs <= {"0001"}
    assert priv_atcs == {"0001", "0002", "0003"}


def test_five_variation_cluster_scenarios_shift_as_specified(tmp_path: Path) -> None:
    scenarios = [
        "baseline",
        "recession-stress",
        "affluent-fx-skew",
        "prod-dirty-noise",
        "abrupt-drift",
    ]
    bundles = {}
    truths = {}
    for sc in scenarios:
        out_dir = tmp_path / sc
        truth_p = tmp_path / f"{sc}_truth.csv"
        _run_gen(out_dir, customers=100, months=12, seed=2026, scenario=sc, truth_out=truth_p)
        bundles[sc] = load_dataset(out_dir)
        truths[sc] = pd.read_csv(truth_p)
        assert bundles[sc].diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)

    # 1. recession-stress has higher stress/revolver/delinquent share than baseline
    stress_classes = {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}
    base_stress = truths["baseline"]["payment_class"].isin(stress_classes).mean()
    rec_stress = truths["recession-stress"]["payment_class"].isin(stress_classes).mean()
    assert rec_stress > base_stress + 0.10

    # 2. affluent-fx-skew has higher median organic spend and FX share than baseline
    base_org = bundles["baseline"].transactions.query("txn_role == 'organic_spend'")
    aff_org = bundles["affluent-fx-skew"].transactions.query("txn_role == 'organic_spend'")
    assert aff_org["posting_amount"].median() > base_org["posting_amount"].median() * 1.25
    assert (
        bundles["affluent-fx-skew"].diagnostics.fx_share_organic
        > bundles["baseline"].diagnostics.fx_share_organic + 0.05
    )

    # 3. prod-dirty-noise shares EXACT latent truth with baseline for same seed, plus real dirt
    pd.testing.assert_frame_equal(truths["baseline"], truths["prod-dirty-noise"])
    dirty_d = bundles["prod-dirty-noise"].diagnostics
    assert dirty_d.missing_mcc_rate_organic > 0.03
    assert dirty_d.unknown_txn_type_rate > 0.005
    assert dirty_d.whale_spike_count >= 1
    assert dirty_d.reversal_rate > bundles["baseline"].diagnostics.reversal_rate

    # 4. abrupt-drift has elevated SILENT_ATTRITION + EMERGING_STRESS share
    drift_classes = {"SILENT_ATTRITION", "EMERGING_STRESS"}
    base_drift = truths["baseline"]["trajectory_class"].isin(drift_classes).mean()
    abrupt_drift = truths["abrupt-drift"]["trajectory_class"].isin(drift_classes).mean()
    assert abrupt_drift > base_drift + 0.15

    # 5. payment_history uses canonical 24-char B/M/N/Z/1..9 alphabet with multi-cycle 1..9 delinquency
    allowed_ph = set("BMNZ123456789")
    rec_accts = bundles["recession-stress"].accounts.merge(truths["recession-stress"], on="account_id")
    assert (rec_accts["payment_history"].str.len() == 24).all()
    assert all(set(ph) <= allowed_ph for ph in rec_accts["payment_history"])
    dq_ph = "".join(
        rec_accts.loc[rec_accts["payment_class"] == "DELINQUENT_DISTRESSED", "payment_history"]
    )
    assert any(ch in dq_ph for ch in "23456789")
    assert "N" not in dq_ph



def test_profile_pairs_append_switches_and_monthly_mixtures(tmp_path: Path) -> None:
    from hackathon.synth.generate import build_parser, generate_dataset

    assert "--profile-pairs" in build_parser().format_help()
    base, extra = tmp_path / "base", tmp_path / "extra"
    truth = tmp_path / "truth.csv"
    args = {"customers_n": 3, "months": 12, "end_ym": "2026-11", "seed": 2026}
    generate_dataset(**args, out_dir=base)
    generate_dataset(**args, out_dir=extra, profile_pairs=1, truth_out=truth)
    for path in base.glob("*.csv"):
        expanded = extra / path.name
        assert expanded.read_bytes().startswith(path.read_bytes())
        assert b"segments_h1" not in expanded.read_bytes()
    rows = pd.read_csv(truth, dtype=str)
    assert len(rows) == 5
    switch, mixed = rows.iloc[-2], rows.iloc[-1]
    assert (switch.segments_h1, switch.segments_h2) == ("FREQUENT_SHOPPERS", "TRAVEL_ORIENTED")
    assert mixed.segments_h1 == mixed.segments_h2 == "FREQUENT_SHOPPERS|TRAVEL_ORIENTED"
    bundle = load_dataset(extra)
    assert bundle.diagnostics.statement_math_ok_rate == 1
    tx = bundle.transactions
    for row in (switch, mixed):
        stmts = bundle.statements.query("account_id == @row.account_id").sort_values("period_end_date_dt")
        assert len(stmts) == 12
        for i, sid in enumerate(stmts.statement_id):
            mcc = set(tx.loc[(tx.statement_id == sid) & (tx.txn_type_code == "1030"), "mcc"])
            shop = {"5999", "5964", "4899", "4814", "5732", "5651", "5977", "5814"}
            travel = {"4511", "7011", "4722", "7512", "5944", "5094", "5812", "5813", "7922"}
            assert bool(mcc & shop) == (row is mixed or i < 6)
            assert bool(mcc & travel) == (row is mixed or i >= 6)
    with pytest.raises(ValueError, match="12"):
        generate_dataset(**{**args, "months": 11}, out_dir=extra, profile_pairs=1)
    with pytest.raises(ValueError, match="outside"):
        generate_dataset(**args, out_dir=extra, profile_pairs=1, truth_out=extra / "truth.csv")
