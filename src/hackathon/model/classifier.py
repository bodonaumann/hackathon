"""Dataset-adaptive feature weighting, 3-axis soft classification, and per-account explainability."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from hackathon.contract.loader import DatasetBundle
from hackathon.features.extract import FEATURE_BLOCKS, FeatureFrame, extract_features

PAYMENT_CLASSES: tuple[str, ...] = (
    "TRANSACTOR",
    "CONVENIENCE_REVOLVER",
    "CHRONIC_REVOLVER",
    "CASH_GAMBLING_STRESS",
    "DELINQUENT_DISTRESSED",
)

SPEND_PERSONAS: tuple[str, ...] = (
    "EVERYDAY_DOMESTIC",
    "AFFLUENT_TRAVEL_FX",
    "DIGITAL_ECOM",
    "COMMERCIAL_BUSINESS",
    "LOW_ACTIVITY_DORMANT",
)

TRAJECTORY_CLASSES: tuple[str, ...] = (
    "STABLE",
    "GROWING",
    "SILENT_ATTRITION",
    "EMERGING_STRESS",
)

# Directional behavioral signatures over spend_mix + channel_fx (no static/contract fields)
_PERSONA_DIRECTIONS: dict[str, dict[str, float]] = {
    "EVERYDAY_DOMESTIC": {
        "mcc_groceries_dining_share": 1.6,
        "twint_txn_share": 1.0,
        "txn_freq_rank_pct": 0.6,
        "active_cycle_rate": 0.5,
        "fx_txn_share": -0.7,
        "mcc_travel_luxury_share": -0.9,
        "mcc_ecom_subs_share": -0.9,
        "mcc_business_share": -0.6,
    },
    "AFFLUENT_TRAVEL_FX": {
        "spend_rank_pct": 1.2,
        "ticket_rank_pct": 1.2,
        "mcc_travel_luxury_share": 1.6,
        "fx_txn_share": 1.3,
        "dcc_txn_share": 0.7,
        "mcc_groceries_dining_share": -0.8,
        "mcc_ecom_subs_share": -0.6,
    },
    "DIGITAL_ECOM": {
        "mcc_ecom_subs_share": 1.8,
        "virtual_card_flag": 1.0,
        "txn_freq_rank_pct": 0.5,
        "mcc_travel_luxury_share": -0.8,
        "mcc_groceries_dining_share": -0.8,
        "mcc_business_share": -0.6,
    },
    "COMMERCIAL_BUSINESS": {
        "mcc_business_share": 1.7,
        "spend_rank_pct": 1.0,
        "ticket_rank_pct": 1.1,
        "twint_txn_share": -0.8,
        "mcc_groceries_dining_share": -0.7,
        "mcc_ecom_subs_share": -0.7,
        "mcc_travel_luxury_share": -0.2,
    },
    "LOW_ACTIVITY_DORMANT": {
        "spend_rank_pct": -1.5,
        "txn_freq_rank_pct": -1.6,
        "active_cycle_rate": -1.2,
        "mcc_entropy": -1.0,
    },
}


@dataclass(frozen=True)
class AdaptiveWeights:
    feature_weights: dict[str, float]
    block_active_counts: dict[str, int]
    dropped_features: tuple[str, ...]
    drop_reasons: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterQuality:
    spend_silhouette: float
    spend_davies_bouldin: float
    gmm_bic: float
    pca_explained_variance: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spend_silhouette": self.spend_silhouette,
            "spend_davies_bouldin": self.spend_davies_bouldin,
            "gmm_bic": self.gmm_bic,
            "pca_explained_variance": list(self.pca_explained_variance),
        }


@dataclass(frozen=True)
class ClassificationResult:
    predictions: pd.DataFrame
    adaptive_weights: AdaptiveWeights
    segment_profiles: pd.DataFrame
    cluster_quality: ClusterQuality
    feature_matrix: pd.DataFrame


def _robust_standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset robust standardization clipped to [-3.5, 3.5] (immune to extreme outliers)."""
    out = pd.DataFrame(index=df.index, dtype=float)
    for col in df.columns:
        vals = df[col].to_numpy(dtype=float)
        med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
        q25, q75 = np.nanpercentile(vals, [25, 75]) if np.isfinite(vals).any() else (0.0, 0.0)
        iqr = float(q75 - q25)
        scale = iqr / 1.349 if iqr > 1e-8 else float(np.nanstd(vals))
        if scale < 1e-8 or not np.isfinite(scale):
            out[col] = 0.0
        else:
            z = (np.nan_to_num(vals, nan=med) - med) / scale
            z = np.clip(z, -3.5, 3.5)
            z_std = float(np.std(z))
            out[col] = (z - float(np.mean(z))) / z_std if z_std > 1e-8 else 0.0
    return out


def compute_adaptive_weights(
    features: pd.DataFrame, blocks: dict[str, tuple[str, ...]]
) -> AdaptiveWeights:
    """Derive dataset-adaptive, noise-attenuating, block-balanced feature weights unsupervised."""
    all_cols = [c for cols in blocks.values() for c in cols if c in features.columns]
    raw_weights: dict[str, float] = {}
    dropped: list[str] = []
    drop_reasons: dict[str, str] = {}
    active_cols: list[str] = []

    for col in all_cols:
        s = features[col]
        null_rate = float(s.isna().mean())
        vals = s.dropna().to_numpy(dtype=float)
        if len(vals) < 2:
            raw_weights[col] = 0.0
            dropped.append(col)
            drop_reasons[col] = "insufficient_rows"
            continue
        std = float(np.std(vals))
        q01, q99 = np.quantile(vals, [0.01, 0.99])
        if std < 1e-8:
            raw_weights[col] = 0.0
            dropped.append(col)
            v0 = float(vals[0])
            drop_reasons[col] = f"const={v0:g}"
            continue
        if (q99 - q01) < 1e-8:
            raw_weights[col] = 0.0
            dropped.append(col)
            drop_reasons[col] = "zero_p01_p99_spread"
            continue
        active_cols.append(col)
        raw_weights[col] = 1.0 - null_rate

    # Spearman rank correlation matrix across active columns (robust to outliers & monotone shifts)
    if len(active_cols) >= 2:
        corr = features[active_cols].corr(method="spearman").abs().fillna(0.0)
    else:
        corr = pd.DataFrame(0.0, index=active_cols, columns=active_cols)

    block_active_counts: dict[str, int] = {}
    final_weights: dict[str, float] = {c: 0.0 for c in all_cols}

    for b_name, b_cols in blocks.items():
        b_active = [c for c in b_cols if c in active_cols]
        block_active_counts[b_name] = len(b_active)
        if not b_active:
            continue

        b_raw: list[float] = []
        for c in b_active:
            # Measure coherence with peer features inside block (or globally if singleton block)
            peers = [p for p in b_active if p != c]
            if not peers:
                peers = [p for p in active_cols if p != c]
            if peers:
                top_corrs = sorted((float(corr.loc[c, p]) for p in peers), reverse=True)[:2]
                coherence = float(np.mean(top_corrs))
            else:
                coherence = 0.5

            # Guard against single-row outlier columns dominating weight
            vals = features[c].dropna().to_numpy(dtype=float)
            med = float(np.median(vals))
            non_med_frac = float((np.abs(vals - med) > 1e-9).mean())
            outlier_guard = min(1.0, float(np.sqrt(non_med_frac / 0.01)))

            score = raw_weights[c] * (0.04 + coherence**1.5) * outlier_guard
            b_raw.append(score)

        norm = float(np.linalg.norm(b_raw))
        if norm > 1e-12:
            for c, w in zip(b_active, b_raw, strict=True):
                final_weights[c] = float(w / norm)
        else:
            eq = 1.0 / float(np.sqrt(len(b_active)))
            for c in b_active:
                final_weights[c] = eq

    return AdaptiveWeights(
        feature_weights=final_weights,
        block_active_counts=block_active_counts,
        dropped_features=tuple(sorted(dropped)),
        drop_reasons=drop_reasons,
    )


def _classify_payment_axis(feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Axis A: soft accounting-anchored + data-adapted classification over PAYMENT_CLASSES."""
    n = len(feat)
    full_pay = feat["full_pay_rate"].to_numpy(dtype=float)
    revolve = feat["revolving_cycle_rate"].to_numpy(dtype=float)
    late = feat["missed_or_late_rate"].to_numpy(dtype=float)
    interest = feat["interest_cycle_rate"].to_numpy(dtype=float)
    late_fee = feat["late_fee_cycle_rate"].to_numpy(dtype=float)
    delinq_flag = feat["delinq_status_flag"].to_numpy(dtype=float)
    cg_share = (feat["cash_advance_share"] + feat["gambling_share"]).to_numpy(dtype=float)
    cg_cyc = feat["cash_or_gambling_cycle_rate"].to_numpy(dtype=float)

    # Data-adapted cash/gambling reference scale among active cash/gambling users
    pos_cg = cg_share[cg_share > 0.02]
    cg_ref = max(0.08, float(np.quantile(pos_cg, 0.35))) if len(pos_cg) >= 5 else 0.12

    scores = np.zeros((n, len(PAYMENT_CLASSES)), dtype=float)

    # 0: TRANSACTOR
    scores[:, 0] = (
        4.2 * full_pay
        - 6.0 * revolve
        - 8.0 * late
        - 5.0 * late_fee
        - 4.0 * interest
        - 4.5 * np.clip(cg_share / cg_ref, 0.0, 2.0)
        - 3.0 * cg_cyc
    )

    # 1: CONVENIENCE_REVOLVER (occasional partial payer: revolve ~0.10..0.48, low late & cash/gamb)
    conv_center = np.exp(-(((revolve - 0.27) / 0.18) ** 2))
    scores[:, 1] = (
        3.8 * conv_center
        + 1.2 * (revolve > 0.04).astype(float)
        - 2.2 * (revolve < 0.02).astype(float)
        - 3.5 * np.maximum(0.0, revolve - 0.50) * 3.0
        - 7.0 * late
        - 5.0 * late_fee
        - 4.0 * delinq_flag
        - 4.0 * np.clip(cg_share / cg_ref, 0.0, 2.0)
        - 3.0 * cg_cyc
    )

    # 2: CHRONIC_REVOLVER (sustained partial/min paying + interest, low delinquency & cash/gamb)
    scores[:, 2] = (
        5.0 * revolve
        + 2.5 * interest
        - 3.5 * full_pay
        - 5.0 * np.maximum(0.0, late - 0.15)
        - 3.5 * np.maximum(0.0, late_fee - 0.15)
        - 4.5 * delinq_flag
        - 3.5 * np.clip(cg_share / cg_ref, 0.0, 2.0)
        - 2.5 * cg_cyc
    )

    # 3: CASH_GAMBLING_STRESS (elevated cash advance / gambling usage without severe delinquency)
    cg_intensity = np.clip(cg_share / cg_ref, 0.0, 2.0) + 2.2 * cg_cyc
    scores[:, 3] = (
        3.8 * cg_intensity
        - 3.5 * (cg_share < 0.04).astype(float)
        - 2.5 * (cg_cyc < 0.08).astype(float)
        - 5.5 * np.maximum(0.0, late - 0.25)
        - 4.5 * delinq_flag
    )

    # 4: DELINQUENT_DISTRESSED (severe missed/late payment rate, reminder fee cascade, DQPD)
    scores[:, 4] = (
        8.5 * late
        + 4.5 * late_fee
        + 3.5 * delinq_flag
        - 4.0 * ((late < 0.20) & (late_fee < 0.20) & (delinq_flag < 0.5)).astype(float)
    )

    probs = softmax(scores, axis=1)
    idx = np.argmax(probs, axis=1)
    labels = np.array([PAYMENT_CLASSES[i] for i in idx])
    confs = probs[np.arange(n), idx]
    return labels, confs


def _classify_spend_persona_axis(
    feat: pd.DataFrame,
    z_feat: pd.DataFrame,
    aw: AdaptiveWeights,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Axis B: adaptive-weighted GMM + Hungarian-aligned behavioral spend personas."""
    cols = list(FEATURE_BLOCKS["spend_mix"]) + list(FEATURE_BLOCKS["channel_fx"])
    active = [c for c in cols if aw.feature_weights.get(c, 0.0) > 0.0]
    n = len(feat)

    if not active or n < len(SPEND_PERSONAS):
        return (
            np.array(["EVERYDAY_DOMESTIC"] * n),
            np.full(n, 0.5),
            np.zeros(n, dtype=bool),
            0.0,
            0.0,
            0.0,
        )

    w_vec = np.array([aw.feature_weights[c] for c in active], dtype=float)
    x_mat = z_feat[active].to_numpy(dtype=float) * w_vec

    # Build normalized canonical direction vectors in the active weighted space
    sig_mat = np.zeros((len(SPEND_PERSONAS), len(active)), dtype=float)
    for p_i, p_name in enumerate(SPEND_PERSONAS):
        dirs = _PERSONA_DIRECTIONS[p_name]
        for j, col in enumerate(active):
            sig_mat[p_i, j] = dirs.get(col, 0.0) * w_vec[j]
        row_norm = float(np.linalg.norm(sig_mat[p_i]))
        if row_norm > 1e-12:
            sig_mat[p_i] /= row_norm

    # Directional cosine similarity scores (soft prototype evidence)
    x_norms = np.maximum(np.linalg.norm(x_mat, axis=1, keepdims=True), 1e-8)
    x_unit = x_mat / x_norms
    proto_cos = x_unit @ sig_mat.T  # shape (n, 5)
    proto_probs = softmax(proto_cos * 4.5, axis=1)

    # Unsupervised GMM fitted on target dataset to adapt to shifted cluster geometry
    k = min(len(SPEND_PERSONAS), max(2, n // 10))
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        reg_covar=0.05,
        n_init=5,
        random_state=seed,
    )
    gmm.fit(x_mat)
    gmm_raw_probs = gmm.predict_proba(x_mat)  # (n, k)
    gmm_bic = float(gmm.bic(x_mat))
    log_dens = gmm.score_samples(x_mat)
    outlier_cut = float(np.quantile(log_dens, 0.015))
    is_outlier = log_dens < outlier_cut

    # Align discovered GMM centroids to canonical personas via Hungarian algorithm
    means = gmm.means_
    m_norms = np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
    sim_matrix = (means / m_norms) @ sig_mat.T  # (k, 5)
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)

    gmm_aligned = np.zeros((n, len(SPEND_PERSONAS)), dtype=float)
    for r_i, c_i in zip(row_ind, col_ind, strict=True):
        gmm_aligned[:, c_i] += gmm_raw_probs[:, r_i]

    # Blend unsupervised GMM geometry with directional signature prior
    blended = 0.45 * gmm_aligned + 0.55 * proto_probs
    blended = blended / np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)

    idx = np.argmax(blended, axis=1)
    labels = np.array([SPEND_PERSONAS[i] for i in idx])
    confs = blended[np.arange(n), idx]

    n_unique = len(set(idx.tolist()))
    if 2 <= n_unique < n:
        sil = float(silhouette_score(x_mat, idx))
        db = float(davies_bouldin_score(x_mat, idx))
    else:
        sil, db = 0.0, 0.0
    return labels, confs, is_outlier, round(sil, 4), round(db, 4), round(gmm_bic, 2)


def _classify_trajectory_axis(feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Axis C: cycle-aligned temporal drift classification over TRAJECTORY_CLASSES."""
    n = len(feat)
    sp_vel = feat["spend_velocity_ratio"].to_numpy(dtype=float)
    fr_vel = feat["freq_velocity_ratio"].to_numpy(dtype=float)
    sp_slope = feat["spend_slope_norm"].to_numpy(dtype=float)
    pay_delta = feat["pay_ratio_delta"].to_numpy(dtype=float)
    util_slp = feat["util_slope"].to_numpy(dtype=float)
    stress_on = feat["late_stress_onset"].to_numpy(dtype=float)

    # Composite directional drift signals (dimensionless, invariant to CHF scale)
    growth_sig = (
        0.55 * sp_vel + 0.35 * np.clip(fr_vel, -1.5, 1.5) + 2.2 * np.clip(sp_slope, -0.5, 0.5)
    )
    attrit_sig = -growth_sig

    # Rising utilization alone on a healthy full payer is growth, NOT financial stress.
    # Require genuine payment deterioration (>=15% H2 drop) or H2 onset (>=30% net stress cycles).
    pay_decay = np.maximum(0.0, -pay_delta)
    onset = np.maximum(0.0, stress_on)
    util_rise = np.maximum(0.0, util_slp)
    has_stress_shift = ((pay_decay >= 0.15) | (onset >= 0.30)).astype(float)
    stress_sig = (
        4.2 * pay_decay + 3.6 * onset + 1.4 * util_rise * has_stress_shift
    ) * has_stress_shift

    scores = np.zeros((n, len(TRAJECTORY_CLASSES)), dtype=float)
    # 0: STABLE
    scores[:, 0] = 2.45 - 2.6 * np.abs(growth_sig) - 2.6 * stress_sig
    # 1: GROWING
    scores[:, 1] = 4.0 * growth_sig + 0.30 - 2.4 * stress_sig
    # 2: SILENT_ATTRITION
    scores[:, 2] = 4.0 * attrit_sig + 0.30 - 2.4 * stress_sig
    # 3: EMERGING_STRESS
    scores[:, 3] = 3.8 * stress_sig - 0.55

    probs = softmax(scores, axis=1)
    idx = np.argmax(probs, axis=1)
    labels = np.array([TRAJECTORY_CLASSES[i] for i in idx])
    confs = probs[np.arange(n), idx]
    return labels, confs


def _compute_pca_projection(
    z_feat: pd.DataFrame, aw: AdaptiveWeights
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    cols = [c for c in z_feat.columns if aw.feature_weights.get(c, 0.0) > 0.0]
    n = len(z_feat)
    if len(cols) < 2 or n < 3:
        return np.zeros(n), np.zeros(n), (0.0, 0.0)
    w = np.array([aw.feature_weights[c] for c in cols], dtype=float)
    x_mat = z_feat[cols].to_numpy(dtype=float) * w
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(x_mat)
    evr = pca.explained_variance_ratio_
    return (
        np.round(coords[:, 0], 4),
        np.round(coords[:, 1], 4),
        (round(float(evr[0]), 4), round(float(evr[1]), 4)),
    )


def _format_top_drivers(z_feat: pd.DataFrame, aw: AdaptiveWeights) -> list[str]:
    """Return one top active driver per analytical axis (PAY, SPEND, DRIFT) for explainability."""
    axis_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("PAY", FEATURE_BLOCKS["payment_discipline"] + FEATURE_BLOCKS["credit_stress"]),
        ("SPEND", FEATURE_BLOCKS["spend_mix"] + FEATURE_BLOCKS["channel_fx"]),
        ("DRIFT", FEATURE_BLOCKS["trajectory"]),
    )
    active_by_axis: list[tuple[str, list[str], np.ndarray]] = []
    for tag, cols in axis_groups:
        act = [c for c in cols if c in z_feat.columns and aw.feature_weights.get(c, 0.0) > 0.0]
        if act:
            # Rank within each axis by |z| (not global weight) so high-weight FX cannot mask risk
            active_by_axis.append((tag, act, z_feat[act].to_numpy(dtype=float)))

    if not active_by_axis:
        return ["none"] * len(z_feat)

    out: list[str] = []
    for i in range(len(z_feat)):
        parts: list[str] = []
        for tag, act, z_mat in active_by_axis:
            row = z_mat[i]
            best_j = int(np.argmax(np.abs(row)))
            parts.append(f"{tag}:{act[best_j]}={row[best_j]:+.1f}z")
        out.append(" · ".join(parts))
    return out


def _build_segment_profiles(preds: pd.DataFrame, ff: FeatureFrame) -> pd.DataFrame:
    joined = preds.join(ff.profile_context)
    rows: list[dict[str, Any]] = []
    for axis in ("payment_class", "spend_persona", "trajectory_class"):
        for seg, grp in joined.groupby(axis, sort=True):
            rows.append({
                "axis": axis,
                "segment": seg,
                "count": len(grp),
                "share_pct": round(100.0 * len(grp) / max(1, len(joined)), 1),
                "median_cycle_spend_chf": round(float(grp["mean_cycle_spend_chf"].median()), 2),
                "median_limit_chf": round(float(grp["credit_limit_amt"].median()), 2),
                "minp_contract_pct": round(
                    100.0 * float((grp["fixed_payment_code"] == "MINP").mean()), 1
                ),
                "commercial_pct": round(
                    100.0 * float((grp["segment_code"] == "COMMERCIAL").mean()), 1
                ),
            })
    return pd.DataFrame(rows)


class CustomerClassifier:
    """Unsupervised / dataset-adaptive 3-axis Swiss credit-card customer classifier."""

    def __init__(self, *, seed: int = 2026) -> None:
        self.seed = seed

    def fit_predict(self, bundle: DatasetBundle) -> ClassificationResult:
        ff = extract_features(bundle)
        feat = ff.features
        aw = compute_adaptive_weights(feat, ff.blocks)
        z_feat = _robust_standardize(feat)

        pay_labels, pay_confs = _classify_payment_axis(feat)
        spend_labels, spend_confs, is_outlier, sil, db, bic = _classify_spend_persona_axis(
            feat, z_feat, aw, seed=self.seed
        )
        traj_labels, traj_confs = _classify_trajectory_axis(feat)
        pc1, pc2, evr = _compute_pca_projection(z_feat, aw)
        drivers = _format_top_drivers(z_feat, aw)

        preds = pd.DataFrame(
            {
                "payment_class": pay_labels,
                "payment_conf": np.round(pay_confs, 4),
                "spend_persona": spend_labels,
                "spend_conf": np.round(spend_confs, 4),
                "trajectory_class": traj_labels,
                "trajectory_conf": np.round(traj_confs, 4),
                "is_outlier": is_outlier,
                "pc1": pc1,
                "pc2": pc2,
                "top_drivers": drivers,
            },
            index=feat.index,
        )
        profiles = _build_segment_profiles(preds, ff)
        quality = ClusterQuality(
            spend_silhouette=sil,
            spend_davies_bouldin=db,
            gmm_bic=bic,
            pca_explained_variance=evr,
        )
        return ClassificationResult(
            predictions=preds,
            adaptive_weights=aw,
            segment_profiles=profiles,
            cluster_quality=quality,
            feature_matrix=feat,
        )
