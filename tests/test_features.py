from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hackathon.contract import load_dataset
from hackathon.features import FEATURE_BLOCKS, extract_features
from hackathon.synth.generate import generate_dataset


def _scale_dataset_amounts(src_dir: Path, dst_dir: Path, factor: float) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for csv_p in src_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name == "accounts.csv":
            for col in (
                "credit_limit_amt",
                "cash_limit_amt",
                "current_balance_amt",
                "highest_payment_amt",
            ):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        elif csv_p.name == "cards.csv":
            for col in (
                "spending_limit_amt",
                "cash_limit_amt",
                "available_amt",
                "transferable_credit_amt",
            ):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        elif csv_p.name == "account_statements.csv":
            for col in (
                "opening_balance_amt",
                "total_debits_amt",
                "total_credits_amt",
                "closing_balance_amt",
                "closing_min_payment_amt",
                "credit_limit_amt",
            ):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{round(x)}")
        elif csv_p.name == "cleared_transactions.csv":
            for col in ("txn_amount", "posting_amount", "markup_amt"):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        df.to_csv(dst_dir / csv_p.name, index=False)


def test_features_complete_finite_and_zero_static_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "base"
    generate_dataset(customers_n=80, months=12, end_ym="2026-11", seed=101, out_dir=ds_dir)

    b1 = load_dataset(ds_dir)
    f1 = extract_features(b1)

    expected_cols = [c for cols in FEATURE_BLOCKS.values() for c in cols]
    assert list(f1.features.columns) == expected_cols
    assert len(f1.features) == 80
    assert np.isfinite(f1.features.to_numpy(dtype=float)).all()

    # Mutate static contract/demographic columns -> behavioral features MUST be identical
    perm_dir = tmp_path / "permuted_static"
    perm_dir.mkdir()
    for csv_p in ds_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name == "accounts.csv":
            df["fixed_payment_code"] = "MINP"
            df["segment_code"] = "COMMERCIAL"
        elif csv_p.name == "cards.csv":
            df["product"] = "DIAMOND"
        elif csv_p.name == "customers.csv":
            df["branch_code"] = "CHZH"
            df["language_code"] = "ITAL"
        df.to_csv(perm_dir / csv_p.name, index=False)

    b2 = load_dataset(perm_dir)
    f2 = extract_features(b2)
    pd.testing.assert_frame_equal(f1.features, f2.features)


def test_features_are_invariant_to_uniform_chf_inflation_scaling(tmp_path: Path) -> None:
    ds_dir = tmp_path / "base"
    scaled_dir = tmp_path / "scaled"
    generate_dataset(customers_n=80, months=12, end_ym="2026-11", seed=202, out_dir=ds_dir)
    _scale_dataset_amounts(ds_dir, scaled_dir, factor=1.8)

    f_base = extract_features(load_dataset(ds_dir)).features
    f_scaled = extract_features(load_dataset(scaled_dir)).features

    # All ratios, ranks, entropies, shares, and slopes stay practically identical under 1.8x shift
    max_diff = (f_base - f_scaled).abs().max()
    for col in f_base.columns:
        assert max_diff[col] < 0.03, f"Feature {col} shifted by {max_diff[col]:.4f} under 1.8x scale"


def test_trajectory_features_detect_silent_attrition_and_emerging_stress(tmp_path: Path) -> None:
    ds_dir = tmp_path / "drift"
    truth_p = tmp_path / "drift_truth.csv"
    generate_dataset(
        customers_n=120,
        months=12,
        end_ym="2026-11",
        seed=303,
        out_dir=ds_dir,
        scenario="abrupt-drift",
        truth_out=truth_p,
    )
    ff = extract_features(load_dataset(ds_dir))
    gt = pd.read_csv(truth_p).set_index("account_id")
    joined = ff.features.join(gt)

    attr_vel = joined.loc[joined["trajectory_class"] == "SILENT_ATTRITION", "spend_velocity_ratio"]
    stab_vel = joined.loc[joined["trajectory_class"] == "STABLE", "spend_velocity_ratio"]
    assert attr_vel.median() < stab_vel.median() - 0.35

    stress_delta = joined.loc[joined["trajectory_class"] == "EMERGING_STRESS", "pay_ratio_delta"]
    stab_delta = joined.loc[joined["trajectory_class"] == "STABLE", "pay_ratio_delta"]
    assert stress_delta.median() < stab_delta.median() - 0.10
