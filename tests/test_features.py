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
    assert {
        "mcc_retail_ecom_share",
        "mcc_dining_grocery_share",
        "mcc_travel_only_share",
        "spend_stability",
    } <= set(f1.features.columns)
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


def test_reversal_netting_does_not_inflate_spend_mcc_or_pay_ratio_for_revolver(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "base"
    rev_dir = tmp_path / "with_rev"
    truth_p = tmp_path / "truth.csv"
    generate_dataset(
        customers_n=60,
        months=12,
        end_ym="2026-11",
        seed=505,
        out_dir=ds_dir,
        scenario="recession-stress",
        truth_out=truth_p,
    )
    gt = pd.read_csv(truth_p)
    revolver_id = str(gt.loc[gt["payment_class"] == "CHRONIC_REVOLVER", "account_id"].iloc[0])

    # Clone dataset and inject a CHF 2,000 luxury purchase + matching CHF 2,000 1120 reversal
    rev_dir.mkdir(parents=True, exist_ok=True)
    for csv_p in ds_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name == "account_statements.csv":
            mask = df["account_id"] == revolver_id
            # Pick a middle billed cycle with positive opening balance
            cand = df[mask & (pd.to_numeric(df["opening_balance_amt"], errors="coerce") > 0)]
            target_idx = cand.index[len(cand) // 2]
            target_stmt_date = str(df.loc[target_idx, "period_end_date"])
            df.loc[target_idx, "total_debits_amt"] = str(
                int(df.loc[target_idx, "total_debits_amt"]) + 200000
            )
            df.loc[target_idx, "total_credits_amt"] = str(
                int(df.loc[target_idx, "total_credits_amt"]) + 200000
            )
        df.to_csv(rev_dir / csv_p.name, index=False)

    txns_df = pd.read_csv(rev_dir / "cleared_transactions.csv", dtype=str, keep_default_na=False)
    sample_row = txns_df[txns_df["account_id"] == revolver_id].iloc[0].to_dict()
    buy_row = {
        **sample_row,
        "transaction_id": "2026999999990001",
        "txn_type_code": "1030",
        "txn_date": target_stmt_date,
        "posting_date": target_stmt_date,
        "txn_currency": "756",
        "posting_currency": "756",
        "txn_amount": "2000",
        "posting_amount": "2000",
        "debit_credit_code": "DEBT",
        "mcc": "5944",
        "dcc_flag": "0",
    }
    rev_row = {
        **buy_row,
        "transaction_id": "2026999999990002",
        "txn_type_code": "1120",
        "debit_credit_code": "CRED",
    }
    txns_df = pd.concat([txns_df, pd.DataFrame([buy_row, rev_row])], ignore_index=True)
    txns_df.to_csv(rev_dir / "cleared_transactions.csv", index=False)

    f_base = extract_features(load_dataset(ds_dir))
    f_rev = extract_features(load_dataset(rev_dir))

    r_base = f_base.features.loc[revolver_id]
    r_rev = f_rev.features.loc[revolver_id]
    assert abs(r_rev["median_pay_ratio"] - r_base["median_pay_ratio"]) < 1e-6
    assert abs(r_rev["revolving_cycle_rate"] - r_base["revolving_cycle_rate"]) < 1e-6
    assert abs(r_rev["full_pay_rate"] - r_base["full_pay_rate"]) < 1e-6
    assert abs(r_rev["mcc_travel_luxury_share"] - r_base["mcc_travel_luxury_share"]) < 1e-4
    assert (
        abs(
            f_rev.profile_context.loc[revolver_id, "mean_cycle_spend_chf"]
            - f_base.profile_context.loc[revolver_id, "mean_cycle_spend_chf"]
        )
        < 1e-2
    )


def test_full_dpd_payment_history_tokens_set_high_rate_depth_and_delinq_flag(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "dpd"
    generate_dataset(customers_n=30, months=12, end_ym="2026-11", seed=606, out_dir=ds_dir)
    acct_p = ds_dir / "accounts.csv"
    df = pd.read_csv(acct_p, dtype=str, keep_default_na=False)
    target_id = str(df.loc[0, "account_id"])
    df.loc[0, "auto_status_code"] = ""
    df.loc[0, "payment_history"] = "23D2BB000000ZZZZZZZZZZZZ"
    df.to_csv(acct_p, index=False)

    ff = extract_features(load_dataset(ds_dir))
    row = ff.features.loc[target_id]
    assert "dpd_max_depth" in ff.features.columns
    assert row["dpd_max_depth"] >= 4.0
    assert row["missed_or_late_rate"] >= 0.40
    assert row["delinq_status_flag"] == 1.0


def test_single_cycle_and_zero_row_edge_datasets_produce_no_nan_or_keyerror(
    tmp_path: Path,
) -> None:
    from hackathon.model import CustomerClassifier

    # Single-cycle (months=1)
    one_dir = tmp_path / "one_month"
    generate_dataset(customers_n=25, months=1, end_ym="2026-11", seed=707, out_dir=one_dir)
    b1 = load_dataset(one_dir)
    f1 = extract_features(b1)
    assert np.isfinite(f1.features.to_numpy(dtype=float)).all()
    for col in FEATURE_BLOCKS["trajectory"]:
        assert (f1.features[col] == 0.0).all(), f"{col} should be 0.0 on single-cycle dataset"
    r1 = CustomerClassifier(seed=707).fit_predict(b1)
    assert len(r1.predictions) == 25
    assert r1.predictions[["payment_conf", "spend_conf", "trajectory_conf"]].notna().all().all()

    # Zero-row edge dataset
    empty_dir = tmp_path / "zero_rows"
    empty_dir.mkdir()
    for csv_p in one_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name not in {"merchant_categories.csv", "txn_type_codes.csv"}:
            df = df.iloc[:0]
        df.to_csv(empty_dir / csv_p.name, index=False)

    b0 = load_dataset(empty_dir)
    f0 = extract_features(b0)
    expected_cols = [c for cols in FEATURE_BLOCKS.values() for c in cols]
    assert list(f0.features.columns) == expected_cols
    assert len(f0.features) == 0

    r0 = CustomerClassifier(seed=707).fit_predict(b0)
    assert len(r0.predictions) == 0
    assert "axis" in r0.segment_profiles.columns
    assert len(r0.segment_profiles) == 0


def test_border_fx_split_disjoint_mccs_and_rich_signals_present(tmp_path: Path) -> None:
    ds_dir = tmp_path / "rich"
    generate_dataset(customers_n=50, months=12, end_ym="2026-11", seed=808, out_dir=ds_dir)
    ff = extract_features(load_dataset(ds_dir))
    f = ff.features
    required = {
        "spend_rank_pct",
        "spend_rel_log",
        "spend_to_limit_ratio",
        "blocked_card_rate",
        "pay_to_min_pay_ratio",
        "recurring_merchant_share",
        "business_hours_share",
        "fx_txn_share",
        "fx_travel_longhaul_share",
        "fx_neighbor_everyday_share",
        "dpd_max_depth",
    }
    assert required <= set(f.columns)
    assert np.isfinite(f.to_numpy(dtype=float)).all()
    assert ((f["fx_travel_longhaul_share"] + f["fx_neighbor_everyday_share"]) <= f["fx_txn_share"] + 1e-6).all()
    mcc_sum = (
        f["mcc_groceries_dining_share"]
        + f["mcc_travel_luxury_share"]
        + f["mcc_ecom_subs_share"]
    )
    assert (mcc_sum <= 1.0 + 1e-6).all()


def test_payment_history_b_m_n_z_1_to_9_token_semantics_and_fallback(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ph_tokens"
    generate_dataset(customers_n=10, months=6, end_ym="2026-11", seed=909, out_dir=ds_dir)
    acct_p = ds_dir / "accounts.csv"
    stmt_p = ds_dir / "account_statements.csv"
    txn_p = ds_dir / "cleared_transactions.csv"

    accts = pd.read_csv(acct_p, dtype=str, keep_default_na=False)
    aids = list(accts["account_id"][:5])
    for idx in range(5):
        accts.loc[idx, "auto_status_code"] = ""

    # 0: B + Z -> full payer, zero min-pay, zero delinquency
    accts.loc[0, "payment_history"] = "BBBBBBBBBBBZZZZZZZZZZZZZ"
    # 1: M + N + Z -> N is 'no payment required (other reason)', NOT delinquency!
    accts.loc[1, "payment_history"] = "MMMMNMNNMMNZZZZZZZZZZZZZ"
    # 2: Multi-cycle delinquency 1..9 (escalating 1 -> 2 -> 3 billing cycles past due)
    accts.loc[2, "payment_history"] = "321BBBBBBBBZZZZZZZZZZZZZ"
    # 3: Single old 1-cycle delinquency 9 months ago followed by 9 zero-balance Z cycles
    accts.loc[3, "payment_history"] = "ZZZZZZZZZ1ZZZZZZZZZZZZZZ"
    # 4: Statement-less account with deteriorating payment_history (BBBBBB -> MMMM21)
    accts.loc[4, "payment_history"] = "12MMMMBBBBBBZZZZZZZZZZZZ"
    accts.to_csv(acct_p, index=False)

    # Remove payment reversals on accounts 0..4 and drop all statements for account 4
    txns = pd.read_csv(txn_p, dtype=str, keep_default_na=False)
    txns = txns[~((txns["account_id"].isin(aids)) & (txns["txn_type_code"] == "1090"))]
    txns.to_csv(txn_p, index=False)

    stmts = pd.read_csv(stmt_p, dtype=str, keep_default_na=False)
    stmts = stmts[stmts["account_id"] != aids[4]]
    stmts.to_csv(stmt_p, index=False)

    ff = extract_features(load_dataset(ds_dir))
    f = ff.features
    assert "ph_min_pay_rate" in FEATURE_BLOCKS["payment_discipline"]
    assert "ph_min_pay_rate" in f.columns

    # Account 0: pure B/Z
    assert f.loc[aids[0], "ph_min_pay_rate"] == 0.0
    assert f.loc[aids[0], "missed_or_late_rate"] == 0.0
    assert f.loc[aids[0], "dpd_max_depth"] == 0.0
    assert f.loc[aids[0], "delinq_status_flag"] == 0.0

    # Account 1: M + N + Z -> 100% of required-payment cycles are M, ZERO delinquency!
    assert abs(f.loc[aids[1], "ph_min_pay_rate"] - 1.0) < 1e-6
    assert f.loc[aids[1], "missed_or_late_rate"] == 0.0
    assert f.loc[aids[1], "dpd_max_depth"] == 0.0
    assert f.loc[aids[1], "delinq_status_flag"] == 0.0

    # Account 2: 321BBBBBBBB -> max depth 3 cycles, recent_6 >= 2 -> delinq_status_flag == 1
    assert f.loc[aids[2], "dpd_max_depth"] == 3.0
    assert f.loc[aids[2], "delinq_status_flag"] == 1.0
    assert f.loc[aids[2], "missed_or_late_rate"] > 0.25
    assert f.loc[aids[2], "ph_min_pay_rate"] == 0.0

    # Account 3: ZZZZZZZZZ1 -> 9 clean Z cycles since 1-cycle slip -> not in recent 6, decayed rate
    assert f.loc[aids[3], "dpd_max_depth"] == 1.0
    assert f.loc[aids[3], "delinq_status_flag"] == 0.0
    assert 0.0 < f.loc[aids[3], "missed_or_late_rate"] < 0.15

    # Account 4: zero statements -> falls back to 12-cycle payment_history (BBBBBB -> MMMM21)
    assert abs(f.loc[aids[4], "full_pay_rate"] - 0.5) < 1e-6
    assert abs(f.loc[aids[4], "revolving_cycle_rate"] - 0.5) < 1e-6
    assert abs(f.loc[aids[4], "ph_min_pay_rate"] - (4.0 / 12.0)) < 1e-6
    assert f.loc[aids[4], "pay_ratio_delta"] < -0.5
    assert f.loc[aids[4], "late_stress_onset"] > 0.3

