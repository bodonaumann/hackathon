from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, f1_score

from hackathon.contract import load_dataset
from hackathon.features import FEATURE_BLOCKS, extract_features
from hackathon.model import (
    CUSTOMER_SEGMENTS,
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    CustomerClassifier,
    compute_adaptive_weights,
)
from hackathon.synth.generate import generate_dataset


def test_adaptive_weights_drop_constant_attenuate_noise_and_balance_blocks() -> None:
    rng = np.random.default_rng(42)
    n = 300
    # Two correlated signal features + one constant + one pure Gaussian noise column
    latent = rng.normal(size=n)
    df = pd.DataFrame({
        "sig_a": latent + rng.normal(scale=0.25, size=n),
        "sig_b": -latent + rng.normal(scale=0.25, size=n),
        "const_col": np.ones(n),
        "pure_noise": rng.normal(size=n),
        "wide_1": latent * 0.8 + rng.normal(scale=0.3, size=n),
        "wide_2": latent * 0.7 + rng.normal(scale=0.3, size=n),
        "wide_3": -latent * 0.9 + rng.normal(scale=0.3, size=n),
        "wide_4": latent * 0.6 + rng.normal(scale=0.3, size=n),
    })
    blocks = {
        "narrow": ("sig_a", "sig_b", "const_col", "pure_noise"),
        "wide": ("wide_1", "wide_2", "wide_3", "wide_4"),
    }
    aw = compute_adaptive_weights(df, blocks)

    assert "const_col" in aw.dropped_features
    assert aw.drop_reasons["const_col"].startswith("const=")
    assert aw.feature_weights["const_col"] == 0.0
    assert aw.feature_weights["pure_noise"] < 0.5 * aw.feature_weights["sig_a"]

    # Block L2 norms must be equalized (~1.0 each)
    narrow_norm = float(np.linalg.norm([aw.feature_weights[c] for c in blocks["narrow"]]))
    wide_norm = float(np.linalg.norm([aw.feature_weights[c] for c in blocks["wide"]]))
    assert abs(narrow_norm - 1.0) < 1e-6
    assert abs(wide_norm - 1.0) < 1e-6


def test_classifier_outputs_valid_3_axes_and_hits_accuracy_bars_on_baseline(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "base"
    truth_p = tmp_path / "truth.csv"
    generate_dataset(
        customers_n=250,
        months=12,
        end_ym="2026-11",
        seed=2026,
        out_dir=ds_dir,
        scenario="baseline",
        truth_out=truth_p,
    )
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=2026).fit_predict(bundle)
    preds = res.predictions

    assert len(preds) == 250
    assert set(preds["customer_segment"]) <= set(CUSTOMER_SEGMENTS)
    assert ((preds["segment_conf"] >= 0.0) & (preds["segment_conf"] <= 1.0)).all()
    assert "secondary_segments" in preds.columns
    assert set(preds["payment_class"]) <= set(PAYMENT_CLASSES)
    assert set(preds["spend_persona"]) <= set(SPEND_PERSONAS)
    assert set(preds["trajectory_class"]) <= set(TRAJECTORY_CLASSES)
    assert ((preds["payment_conf"] >= 0.0) & (preds["payment_conf"] <= 1.0)).all()
    assert ((preds["spend_conf"] >= 0.0) & (preds["spend_conf"] <= 1.0)).all()
    assert ((preds["trajectory_conf"] >= 0.0) & (preds["trajectory_conf"] <= 1.0)).all()
    assert preds["top_drivers"].str.contains("PAY:").all()
    assert preds["top_drivers"].str.contains("SPEND:").all()
    assert preds["top_drivers"].str.contains("DRIFT:").all()

    gt = pd.read_csv(truth_p).set_index("account_id").reindex(preds.index)
    pay_f1 = f1_score(gt["payment_class"], preds["payment_class"], average="macro")
    spend_ari = adjusted_rand_score(gt["spend_persona"], preds["spend_persona"])
    traj_f1 = f1_score(gt["trajectory_class"], preds["trajectory_class"], average="macro")

    assert pay_f1 >= 0.75, f"payment macro-F1 too low: {pay_f1:.3f}"
    assert spend_ari >= 0.80, f"spend persona ARI too low: {spend_ari:.3f}"
    assert traj_f1 >= 0.80, f"trajectory macro-F1 too low: {traj_f1:.3f}"
    assert {"pc1", "pc2"} <= set(preds.columns)
    assert np.isfinite(preds[["pc1", "pc2"]].to_numpy(dtype=float)).all()
    assert res.cluster_quality.spend_silhouette > 0.15
    assert res.cluster_quality.spend_davies_bouldin > 0.0
    assert np.isfinite(res.cluster_quality.gmm_bic)
    assert np.isfinite(res.cluster_quality.segment_silhouette)


def test_six_issue2_customer_segments_separate_cleanly_on_seed_dataset() -> None:
    seed_zip = Path("/home/flapci/dataset/full_dataset.zip")
    if not seed_zip.exists():
        return
    bundle = load_dataset(seed_zip)
    res = CustomerClassifier(seed=2026).fit_predict(bundle)
    preds = res.predictions
    feat = res.feature_matrix
    ctx = res.profile_context

    counts = preds["customer_segment"].value_counts()
    for seg in CUSTOMER_SEGMENTS:
        assert counts.get(seg, 0) >= 20, f"Segment {seg} under-populated on seed: {counts.to_dict()}"

    joined = preds.join(feat).join(ctx)
    fs = joined[joined["customer_segment"] == "FREQUENT_SHOPPERS"]
    tr = joined[joined["customer_segment"] == "TRAVEL_ORIENTED"]
    hv = joined[joined["customer_segment"] == "HIGH_VALUE_HIGH_ENGAGEMENT"]
    de = joined[joined["customer_segment"] == "DINING_EVERYDAY"]
    dc = joined[joined["customer_segment"] == "DECLINING_ACTIVITY"]
    rv = joined[joined["customer_segment"] == "REVOLVER"]

    assert fs["mcc_retail_ecom_share"].median() >= 0.65
    assert tr["fx_txn_share"].median() >= 0.35
    assert tr["mcc_travel_only_share"].median() >= 0.35
    assert hv["mean_cycle_spend_chf"].median() > de["mean_cycle_spend_chf"].median() * 3.0
    assert de["mcc_dining_grocery_share"].median() >= 0.45
    assert dc["spend_velocity_ratio"].median() < -0.35
    assert rv["full_pay_rate"].median() < 0.85


def test_classifier_is_noise_invariant_between_clean_and_dirty_twin(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    dirty_dir = tmp_path / "dirty"
    generate_dataset(
        customers_n=180, months=12, end_ym="2026-11", seed=77, out_dir=clean_dir, scenario="baseline"
    )
    generate_dataset(
        customers_n=180,
        months=12,
        end_ym="2026-11",
        seed=77,
        out_dir=dirty_dir,
        scenario="prod-dirty-noise",
    )

    p_clean = CustomerClassifier(seed=2026).fit_predict(load_dataset(clean_dir)).predictions
    p_dirty = CustomerClassifier(seed=2026).fit_predict(load_dataset(dirty_dir)).predictions

    pay_agree = float((p_clean["payment_class"] == p_dirty["payment_class"]).mean())
    spend_agree = float((p_clean["spend_persona"] == p_dirty["spend_persona"]).mean())
    traj_agree = float((p_clean["trajectory_class"] == p_dirty["trajectory_class"]).mean())

    assert pay_agree >= 0.90, f"payment noise agreement too low: {pay_agree:.3f}"
    assert spend_agree >= 0.85, f"spend noise agreement too low: {spend_agree:.3f}"
    assert traj_agree >= 0.85, f"trajectory noise agreement too low: {traj_agree:.3f}"


def test_classifier_handles_zero_fx_real_world_dataset_cleanly(tmp_path: Path) -> None:
    # Ensure constant features (like fx_txn_share=0 on UCI) never produce NaNs or crash
    ds_dir = tmp_path / "no_fx"
    generate_dataset(customers_n=80, months=6, end_ym="2026-11", seed=9, out_dir=ds_dir)
    txn_p = ds_dir / "cleared_transactions.csv"
    df = pd.read_csv(txn_p, dtype=str, keep_default_na=False)
    df["txn_currency"] = "756"
    df["dcc_flag"] = "0"
    df.to_csv(txn_p, index=False)

    bundle = load_dataset(ds_dir)
    extract_features(bundle)
    assert "fx_txn_share" in FEATURE_BLOCKS["channel_fx"]
    res = CustomerClassifier(seed=2026).fit_predict(bundle)
    assert "fx_txn_share" in res.adaptive_weights.dropped_features
    assert len(res.predictions) == 80
    assert res.predictions[["payment_conf", "spend_conf", "trajectory_conf"]].notna().all().all()


def test_zero_fx_zero_travel_world_does_not_hallucinate_affluent_travel_fx(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "no_fx_no_travel"
    generate_dataset(customers_n=120, months=6, end_ym="2026-11", seed=17, out_dir=ds_dir)
    txn_p = ds_dir / "cleared_transactions.csv"
    df = pd.read_csv(txn_p, dtype=str, keep_default_na=False)
    df["txn_currency"] = "756"
    df["dcc_flag"] = "0"
    df["merchant_country"] = df["merchant_country"].where(df["merchant_country"] == "", "CHE")
    travel_lux_mccs = {"4511", "7011", "4722", "7512", "5944", "5094"}
    df.loc[df["mcc"].isin(travel_lux_mccs), "mcc"] = "5411"
    df.to_csv(txn_p, index=False)

    res = CustomerClassifier(seed=2026).fit_predict(load_dataset(ds_dir))
    affluent_share = float((res.predictions["spend_persona"] == "AFFLUENT_TRAVEL_FX").mean())
    assert affluent_share < 0.05, f"Hallucinated AFFLUENT_TRAVEL_FX share: {affluent_share:.1%}"


def test_six_month_stable_dataset_does_not_overflag_drift(tmp_path: Path) -> None:
    ds_dir = tmp_path / "six_m_raw"
    stable_dir = tmp_path / "six_m_stable"
    truth_p = tmp_path / "truth.csv"
    generate_dataset(
        customers_n=160,
        months=6,
        end_ym="2026-11",
        seed=23,
        out_dir=ds_dir,
        scenario="baseline",
        truth_out=truth_p,
    )
    gt = pd.read_csv(truth_p)
    stable_ids = set(gt.loc[gt["trajectory_class"] == "STABLE", "account_id"])
    assert len(stable_ids) >= 60

    stable_dir.mkdir()
    for csv_p in ds_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if "account_id" in df.columns:
            df = df[df["account_id"].isin(stable_ids)]
        df.to_csv(stable_dir / csv_p.name, index=False)

    res = CustomerClassifier(seed=2026).fit_predict(load_dataset(stable_dir))
    drift_rate = float((res.predictions["trajectory_class"] != "STABLE").mean())
    assert drift_rate <= 0.30, f"6m stable dataset over-flagged drift: {drift_rate:.1%}"


def test_adaptive_weights_keep_rare_flags_penalize_collinearity_and_bound_z() -> None:
    from hackathon.model.classifier import _robust_standardize

    rng = np.random.default_rng(123)
    n = 500
    base = rng.normal(size=n)
    rare_flag = np.zeros(n)
    rare_flag[:4] = 1.0  # 0.8% (< 1% q99-q01 would drop this!)
    distinct = rng.normal(size=n) + 2.0 * (rng.random(n) > 0.7)
    df = pd.DataFrame({
        "dup_1": base + rng.normal(scale=0.02, size=n),
        "dup_2": base + rng.normal(scale=0.02, size=n),
        "dup_3": base + rng.normal(scale=0.02, size=n),
        "distinct_sig": distinct,
        "rare_flag": rare_flag,
    })
    blocks = {"b": ("dup_1", "dup_2", "dup_3", "distinct_sig", "rare_flag")}
    aw = compute_adaptive_weights(df, blocks)

    assert "rare_flag" not in aw.dropped_features
    assert aw.feature_weights["rare_flag"] > 0.0
    # 3 near-duplicates must not crush distinct signal or blow up combined weight
    assert aw.feature_weights["dup_1"] < 0.70

    z = _robust_standardize(df)
    assert float(z.to_numpy().max()) <= 3.5 + 1e-12
    assert float(z.to_numpy().min()) >= -3.5 - 1e-12


def test_classifier_attaches_profile_context(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ctx"
    generate_dataset(customers_n=40, months=12, end_ym="2026-11", seed=31, out_dir=ds_dir)
    res = CustomerClassifier(seed=31).fit_predict(load_dataset(ds_dir))
    assert res.profile_context is not None
    assert list(res.profile_context.index) == list(res.predictions.index)
    assert {"fixed_payment_code", "segment_code", "product", "mean_cycle_spend_chf"} <= set(
        res.profile_context.columns
    )


def test_n_token_revolvers_classify_as_chronic_revolver_not_delinquent(
    tmp_path: Path,
) -> None:
    # 1. Pure M + N + Z account without cash/gambling or 1..9 delinquency -> CHRONIC_REVOLVER (never DELINQUENT)
    ds_dir = tmp_path / "mn_rev"
    generate_dataset(customers_n=40, months=12, end_ym="2026-11", seed=414, out_dir=ds_dir)
    acct_p = ds_dir / "accounts.csv"
    stmt_p = ds_dir / "account_statements.csv"
    txn_p = ds_dir / "cleared_transactions.csv"

    accts = pd.read_csv(acct_p, dtype=str, keep_default_na=False)
    target_aid = str(accts.loc[0, "account_id"])
    accts.loc[0, "auto_status_code"] = ""
    accts.loc[0, "payment_history"] = "MMMMNMNNMMNZZZZZZZZZZZZZ"
    accts.to_csv(acct_p, index=False)

    # Drop statements + cash/gambling/late-fee/reversal txns for target_aid so classification relies on M+N+Z + organic spend
    stmts = pd.read_csv(stmt_p, dtype=str, keep_default_na=False)
    stmts = stmts[stmts["account_id"] != target_aid]
    stmts.to_csv(stmt_p, index=False)

    txns = pd.read_csv(txn_p, dtype=str, keep_default_na=False)
    txns = txns[
        ~(
            (txns["account_id"] == target_aid)
            & (
                txns["txn_type_code"].isin({"1040", "1060", "1090", "1140"})
                | txns["mcc"].isin({"6011", "7995"})
            )
        )
    ]
    txns.to_csv(txn_p, index=False)

    res_syn = CustomerClassifier(seed=414).fit_predict(load_dataset(ds_dir))
    assert res_syn.predictions.loc[target_aid, "payment_class"] == "CHRONIC_REVOLVER"
    assert res_syn.predictions.loc[target_aid, "customer_segment"] == "REVOLVER"

    # 2. On Seed Swiss (if available), zero N-only non-1..9 non-DQPD accounts are misclassified as DELINQUENT_DISTRESSED
    seed_zip = Path("/home/flapci/dataset/full_dataset.zip")
    if not seed_zip.exists():
        return
    bundle = load_dataset(seed_zip)
    res = CustomerClassifier(seed=2026).fit_predict(bundle)
    joined = (
        bundle.accounts[["account_id", "payment_history", "auto_status_code"]]
        .merge(res.predictions, on="account_id")
        .merge(res.feature_matrix[["cash_advance_share", "gambling_share"]].reset_index(), on="account_id")
    )
    no_dq = joined[
        joined["payment_history"].str.contains("N")
        & ~joined["payment_history"].str.contains(r"[1-9]")
        & (joined["auto_status_code"] != "DQPD")
    ]
    assert len(no_dq) >= 20
    assert (no_dq["payment_class"] == "DELINQUENT_DISTRESSED").sum() == 0
    assert set(no_dq["payment_class"]) <= {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS"}
    assert "CHRONIC_REVOLVER" in set(no_dq["payment_class"])

    # Old cured single 1-cycle slip with zero M partial-pay cycles -> TRANSACTOR, not CONVENIENCE_REVOLVER
    cured = joined[joined["payment_history"] == "ZZBBBZBZB1ZZZZZZZZZZZZZZ"]
    if not cured.empty:
        assert (cured["payment_class"] == "TRANSACTOR").all()



def test_frozen_gmm_matches_sklearn_and_rejects_invalid_inputs() -> None:
    import pytest
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    from hackathon.model.account_gmm import FEATURES, fit_gmm, predict_gmm

    rng = np.random.default_rng(43)
    df = pd.DataFrame(rng.normal(size=(100, len(FEATURES))), columns=FEATURES)
    train, test = df.iloc[:80], df.iloc[80:]
    model = fit_gmm(train, seed=42)
    scaler = StandardScaler().fit(train)
    ref = GaussianMixture(n_components=6, covariance_type="diag", n_init=3, random_state=42)
    ref.fit(scaler.transform(train))
    pred, metrics = predict_gmm(test.assign(segment_code="ignored"), model)
    np.testing.assert_allclose(pred.iloc[:, 1:], ref.predict_proba(scaler.transform(test)))
    assert sum(metrics["counts"]) == len(test)
    assert pred.index.equals(test.index)
    single, diag = predict_gmm(test.iloc[:1], model)
    pd.testing.assert_frame_equal(single, pred.iloc[:1])
    assert diag["silhouette"] is None
    with pytest.raises(ValueError, match="distinct"):
        fit_gmm(train.iloc[:5], seed=42)
    with pytest.raises(ValueError, match="variances"):
        predict_gmm(test, {**model, "variances": np.zeros((6, len(FEATURES)))})


def test_account_gmm_candidate_probabilities() -> None:
    import inspect

    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    from hackathon.model.account_gmm import FEATURES, fit_gmm, predict_gmm

    assert "covariance_type" in inspect.signature(fit_gmm).parameters
    rng = np.random.default_rng(19)
    df = pd.DataFrame(rng.normal(size=(180, len(FEATURES))), columns=FEATURES)
    cols = FEATURES[:-1]
    train, test = df.iloc[:150], df.iloc[150:]
    scaler = StandardScaler().fit(train[cols])
    for cov in ("spherical", "full", "tied", "diag"):
        model = fit_gmm(train, 42, covariance_type=cov, components=4, columns=cols)
        ref = GaussianMixture(n_components=4, covariance_type=cov, n_init=3, random_state=42)
        ref.fit(scaler.transform(train[cols]))
        pred, metrics = predict_gmm(test, model)
        assert pred.shape == (30, 5)
        assert len(metrics["counts"]) == 4
        np.testing.assert_allclose(pred.iloc[:, 1:], ref.predict_proba(scaler.transform(test[cols])))


def test_robust_account_gmm_uses_training_quantiles_and_shared_covariance() -> None:
    import inspect
    import json

    from sklearn.mixture import GaussianMixture

    from hackathon.model.account_gmm import FEATURES, fit_gmm, predict_gmm
    from hackathon.model.classifier import _robust_standardize

    assert "robust" in inspect.signature(fit_gmm).parameters
    frame = pd.DataFrame(np.random.default_rng(2).normal(size=(200, 10)), columns=FEATURES)
    frame.iloc[:, 1] = 0.0
    frame.iloc[0, 0] = 1e6
    model = json.loads(json.dumps(fit_gmm(frame, 23, robust=True, covariance_type="tied")))
    z = _robust_standardize(frame).to_numpy()
    ref = GaussianMixture(n_components=6, covariance_type="tied", n_init=3, random_state=23).fit(z)
    pred, _ = predict_gmm(frame.iloc[:10], model)
    np.testing.assert_allclose(pred.iloc[:, 1:], ref.predict_proba(z[:10]), atol=1e-12)
