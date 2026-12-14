from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, f1_score

from hackathon.contract import load_dataset
from hackathon.features import FEATURE_BLOCKS, extract_features
from hackathon.model import (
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
