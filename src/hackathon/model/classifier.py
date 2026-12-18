"""Dataset-adaptive feature weighting, 3-axis soft classification, and per-account explainability."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from hackathon.contract.loader import DatasetBundle
from hackathon.features.extract import FEATURE_BLOCKS, FeatureFrame, extract_features

CUSTOMER_SEGMENTS: tuple[str, ...] = (
    "HIGH_VALUE_HIGH_ENGAGEMENT",
    "FREQUENT_SHOPPERS",
    "TRAVEL_ORIENTED",
    "DINING_EVERYDAY",
    "DECLINING_ACTIVITY",
    "REVOLVER",
)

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

_PROFILE_COLS: tuple[str, ...] = (
    "axis",
    "segment",
    "count",
    "share_pct",
    "median_cycle_spend_chf",
    "median_limit_chf",
    "minp_contract_pct",
    "commercial_pct",
)

# Directional behavioral signatures over spend_mix + channel_fx (no static/contract fields)
_PERSONA_DIRECTIONS: dict[str, dict[str, float]] = {
    "EVERYDAY_DOMESTIC": {
        "mcc_groceries_dining_share": 1.6,
        "twint_txn_share": 1.0,
        "fx_neighbor_everyday_share": 1.0,
        "txn_freq_rank_pct": 0.5,
        "active_cycle_rate": 0.5,
        "fx_travel_longhaul_share": -0.9,
        "mcc_travel_luxury_share": -0.9,
        "mcc_ecom_subs_share": -0.9,
        "mcc_business_share": -0.8,
    },
    "AFFLUENT_TRAVEL_FX": {
        "spend_rel_log": 0.7,
        "ticket_rank_pct": 0.8,
        "mcc_travel_luxury_share": 2.0,
        "fx_travel_longhaul_share": 1.8,
        "dcc_txn_share": 0.7,
        "fx_neighbor_everyday_share": -0.9,
        "mcc_business_share": -1.1,
        "mcc_groceries_dining_share": -1.0,
        "mcc_ecom_subs_share": -0.6,
    },
    "DIGITAL_ECOM": {
        "mcc_ecom_subs_share": 1.9,
        "virtual_card_flag": 1.0,
        "txn_freq_rank_pct": 0.5,
        "recurring_merchant_share": 0.3,
        "mcc_travel_luxury_share": -0.8,
        "mcc_groceries_dining_share": -0.8,
        "mcc_business_share": -0.6,
    },
    "COMMERCIAL_BUSINESS": {
        "mcc_business_share": 2.6,
        "business_hours_share": 0.4,
        "spend_rel_log": 0.7,
        "ticket_rank_pct": 0.8,
        "twint_txn_share": -0.8,
        "mcc_groceries_dining_share": -0.7,
        "mcc_ecom_subs_share": -0.7,
        "mcc_travel_luxury_share": -0.15,
        "fx_travel_longhaul_share": -0.3,
    },
    "LOW_ACTIVITY_DORMANT": {
        "active_cycle_rate": -1.6,
        "spend_rel_log": -1.5,
        "spend_to_limit_ratio": -1.0,
        "txn_freq_rank_pct": -1.1,
        "mcc_entropy": -0.9,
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
    segment_silhouette: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "spend_silhouette": self.spend_silhouette,
            "spend_davies_bouldin": self.spend_davies_bouldin,
            "gmm_bic": self.gmm_bic,
            "pca_explained_variance": list(self.pca_explained_variance),
            "segment_silhouette": self.segment_silhouette,
        }


@dataclass(frozen=True)
class ClassificationResult:
    predictions: pd.DataFrame
    adaptive_weights: AdaptiveWeights
    segment_profiles: pd.DataFrame
    cluster_quality: ClusterQuality
    feature_matrix: pd.DataFrame
    profile_context: pd.DataFrame | None = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _presence(aw: AdaptiveWeights, col: str) -> float:
    """Soft presence multiplier derived from adaptive weight (0.0 when feature is dropped)."""
    w = aw.feature_weights.get(col, 0.0)
    if w <= 0.0:
        return 0.0
    return float(np.clip(0.75 + 0.65 * w, 0.5, 1.25))


def _robust_standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset robust standardization genuinely bounded in [-3.5, 3.5]."""
    out = pd.DataFrame(index=df.index, dtype=float)
    for col in df.columns:
        vals = df[col].to_numpy(dtype=float)
        finite = np.isfinite(vals)
        if not finite.any():
            out[col] = 0.0
            continue
        fvals = vals[finite]
        med = float(np.median(fvals))
        q25, q75 = np.percentile(fvals, [25, 75])
        iqr = float(q75 - q25)
        scale = iqr / 1.349 if iqr > 1e-8 else float(np.std(fvals))
        if scale < 1e-8 or not np.isfinite(scale):
            out[col] = 0.0
        else:
            z = (np.where(finite, vals, med) - med) / scale
            out[col] = np.clip(z, -3.5, 3.5)
    return out


def compute_adaptive_weights(
    features: pd.DataFrame, blocks: dict[str, tuple[str, ...]]
) -> AdaptiveWeights:
    """Derive dataset-adaptive, collinearity-penalized, block-balanced feature weights."""
    all_cols = [c for cols in blocks.values() for c in cols if c in features.columns]
    raw_weights: dict[str, float] = {}
    dropped: list[str] = []
    drop_reasons: dict[str, str] = {}
    active_cols: list[str] = []

    for col in all_cols:
        s = features[col]
        null_rate = float(s.isna().mean()) if len(s) > 0 else 1.0
        vals = s.dropna().to_numpy(dtype=float)
        if len(vals) < 2:
            raw_weights[col] = 0.0
            dropped.append(col)
            drop_reasons[col] = "insufficient_rows"
            continue
        std = float(np.std(vals))
        if std < 1e-8:
            raw_weights[col] = 0.0
            dropped.append(col)
            drop_reasons[col] = f"const={float(vals[0]):g}"
            continue
        med = float(np.median(vals))
        n_non_med = int((np.abs(vals - med) > 1e-9).sum())
        if n_non_med < 3:
            raw_weights[col] = 0.0
            dropped.append(col)
            drop_reasons[col] = f"sparse_non_median={n_non_med}"
            continue
        active_cols.append(col)
        raw_weights[col] = 1.0 - null_rate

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
            peers = [p for p in b_active if p != c]
            if not peers:
                peers = [p for p in active_cols if p != c]
            if peers:
                top_corrs = sorted((float(corr.loc[c, p]) for p in peers), reverse=True)[:2]
                coherence = float(np.mean(top_corrs))
            else:
                coherence = 0.5

            # Non-Gaussian / multimodal structure bonus (keeps rare skewed risk flags alive,
            # while remaining ~0 for pure independent Gaussian white noise)
            vals = features[c].dropna().to_numpy(dtype=float)
            std = float(np.std(vals))
            if std > 1e-8:
                centered = (vals - float(np.mean(vals))) / std
                skew_abs = abs(float(np.mean(centered**3)))
                ex_kurt = max(0.0, float(np.mean(centered**4)) - 3.0)
                non_gauss = min(0.45, 0.07 * (skew_abs + 0.25 * ex_kurt))
            else:
                non_gauss = 0.0

            # Collinearity penalty: gently shrinks near-duplicate peers (|r| > 0.85)
            # so 3 redundant columns cannot drown distinct signals, while 2 correlated
            # signal features still strongly outperform pure noise
            redundancy = sum(
                (max(0.0, float(corr.loc[c, p]) - 0.85) / 0.15) ** 2
                for p in b_active
                if p != c
            )
            collin_penalty = 1.0 / float(np.sqrt(1.0 + redundancy))

            med = float(np.median(vals))
            n_non_med = int((np.abs(vals - med) > 1e-9).sum())
            outlier_guard = min(1.0, float(np.sqrt(n_non_med / 5.0)))

            signal_score = 0.04 + coherence**1.5 + 0.35 * non_gauss
            score = raw_weights[c] * signal_score * collin_penalty * outlier_guard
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


def _classify_payment_axis(
    feat: pd.DataFrame, aw: AdaptiveWeights
) -> tuple[np.ndarray, np.ndarray]:
    """Axis A: adaptive-weighted, accounting-anchored soft classification over PAYMENT_CLASSES."""
    n = len(feat)
    if n == 0:
        return np.array([], dtype=object), np.array([], dtype=float)

    full_pay = feat["full_pay_rate"].to_numpy(dtype=float)
    revolve = feat["revolving_cycle_rate"].to_numpy(dtype=float)
    min_pay = (
        feat["ph_min_pay_rate"].to_numpy(dtype=float)
        if "ph_min_pay_rate" in feat.columns
        else revolve
    )
    late = feat["missed_or_late_rate"].to_numpy(dtype=float)
    interest = feat["interest_cycle_rate"].to_numpy(dtype=float)
    late_fee = feat["late_fee_cycle_rate"].to_numpy(dtype=float)
    delinq_flag = feat["delinq_status_flag"].to_numpy(dtype=float)
    dpd_depth = feat["dpd_max_depth"].to_numpy(dtype=float)
    pay_minp = feat["pay_to_min_pay_ratio"].to_numpy(dtype=float)
    blocked = feat["blocked_card_rate"].to_numpy(dtype=float)
    cg_share = (feat["cash_advance_share"] + feat["gambling_share"]).to_numpy(dtype=float)
    cg_cyc = feat["cash_or_gambling_cycle_rate"].to_numpy(dtype=float)

    # Adaptive presence scaling (dropped/constant columns contribute 0.0 cleanly)
    w_fp = _presence(aw, "full_pay_rate") or 1.0
    w_rev = _presence(aw, "revolving_cycle_rate") or 1.0
    w_mp = _presence(aw, "ph_min_pay_rate")
    w_late = _presence(aw, "missed_or_late_rate")
    w_int = _presence(aw, "interest_cycle_rate")
    w_fee = _presence(aw, "late_fee_cycle_rate")
    w_del = _presence(aw, "delinq_status_flag")
    w_dpd = _presence(aw, "dpd_max_depth")
    w_minp = _presence(aw, "pay_to_min_pay_ratio")
    w_blk = _presence(aw, "blocked_card_rate")
    w_cg = max(
        _presence(aw, "cash_advance_share"),
        _presence(aw, "gambling_share"),
        _presence(aw, "cash_or_gambling_cycle_rate"),
    )

    pos_cg = cg_share[cg_share > 0.03]
    cg_ref = max(0.12, float(np.quantile(pos_cg, 0.50))) if len(pos_cg) >= 5 else 0.14
    cg_ratio = np.clip(cg_share / cg_ref, 0.0, 2.0) * (1.0 if w_cg > 0 else 0.0)
    cg_cyc_eff = cg_cyc * (1.0 if w_cg > 0 else 0.0)

    # Severe DPD signal (dpd >= 3 or sustained late rate) distinguishes distressed from mild 1-off N
    severe_dpd = np.clip((dpd_depth - 1.5) / 3.0, 0.0, 1.5) * (1.0 if w_dpd > 0 else 0.0)
    minp_shortfall = np.maximum(0.0, 0.85 - pay_minp) * (1.0 if w_minp > 0 else 0.0)
    delinq_eff = delinq_flag * (1.0 if w_del > 0 else 0.0)
    late_eff = late * (w_late if w_late > 0 else 0.0)
    fee_eff = late_fee * (w_fee if w_fee > 0 else 0.0)
    int_eff = interest * (w_int if w_int > 0 else 0.0)
    blk_eff = blocked * (0.4 * w_blk if w_blk > 0 else 0.0)

    scores = np.zeros((n, len(PAYMENT_CLASSES)), dtype=float)

    # Blend statement payment ratios with 24-month payment_history B/M/1..9 discipline when present
    if w_mp > 0.0:
        rev_eff = 0.5 * (revolve + min_pay)
        full_eff = 0.5 * (full_pay + np.clip(1.0 - min_pay - late, 0.0, 1.0))
        conv_rev = min_pay
    else:
        rev_eff = revolve
        full_eff = full_pay
        conv_rev = revolve

    # 0: TRANSACTOR
    scores[:, 0] = (
        4.2 * w_fp * full_eff
        - 6.0 * w_rev * rev_eff
        - 8.0 * late_eff
        - 5.0 * fee_eff
        - 4.0 * int_eff
        - 4.5 * cg_ratio
        - 3.0 * cg_cyc_eff
    )

    # 1: CONVENIENCE_REVOLVER (occasional partial/M payer: revolve ~0.10..0.48, low late & cash/gamb)
    conv_center = np.exp(-(((conv_rev - 0.27) / 0.18) ** 2))
    scores[:, 1] = (
        3.8 * conv_center
        + 1.2 * (conv_rev > 0.04).astype(float)
        - 2.2 * (conv_rev < 0.02).astype(float)
        - 3.5 * np.maximum(0.0, conv_rev - 0.50) * 3.0
        - 7.0 * late_eff
        - 5.0 * fee_eff
        - 3.0 * delinq_eff
        - 4.0 * cg_ratio
        - 3.0 * cg_cyc_eff
    )

    # 2: CHRONIC_REVOLVER (sustained partial/min M paying + interest, low severe delinquency & cash/gamb)
    scores[:, 2] = (
        5.2 * w_rev * rev_eff
        + 2.5 * int_eff
        - 3.5 * w_fp * full_eff
        - 5.5 * np.maximum(0.0, late - 0.18) * (1.0 if w_late > 0 else 0.0)
        - 3.5 * np.maximum(0.0, late_fee - 0.18) * (1.0 if w_fee > 0 else 0.0)
        - 3.0 * delinq_eff * (late >= 0.22).astype(float)
        - 3.5 * cg_ratio
        - 2.5 * cg_cyc_eff
    )

    # 3: CASH_GAMBLING_STRESS (elevated cash advance / gambling usage without severe delinquency)
    if w_cg > 0.0:
        cg_intensity = cg_ratio + 2.0 * cg_cyc_eff
        scores[:, 3] = (
            3.6 * cg_intensity
            - 4.2 * (cg_share < 0.07).astype(float)
            - 3.2 * (cg_cyc < 0.25).astype(float)
            - 5.5 * np.maximum(0.0, late - 0.25) * (1.0 if w_late > 0 else 0.0)
            - 3.5 * delinq_eff * (late >= 0.28).astype(float)
        )
    else:
        scores[:, 3] = -12.0

    # 4: DELINQUENT_DISTRESSED (severe missed/late payment rate, DPD depth, reminder fees, DQPD)
    has_delinq_signal = (w_late > 0.0) or (w_fee > 0.0) or (w_del > 0.0) or (w_dpd > 0.0)
    if has_delinq_signal:
        mild_only = (
            (late < 0.22) & (late_fee < 0.22) & (dpd_depth < 3.0) & (delinq_flag < 0.5)
        ).astype(float)
        scores[:, 4] = (
            8.5 * late_eff
            + 4.5 * fee_eff
            + 2.4 * delinq_eff * (0.4 + 0.6 * (late >= 0.20).astype(float))
            + 1.8 * severe_dpd
            + 1.5 * minp_shortfall
            + blk_eff
            - 4.5 * mild_only
        )
    else:
        scores[:, 4] = -12.0

    probs = softmax(scores, axis=1)
    idx = np.argmax(probs, axis=1)
    labels = np.array([PAYMENT_CLASSES[i] for i in idx])
    confs = probs[np.arange(n), idx]
    return labels, confs


def _select_gmm_by_bic(x_mat: np.ndarray, *, seed: int) -> tuple[GaussianMixture, float]:
    """Fit diagonal GMMs across candidate k and select the minimum-BIC model."""
    n = len(x_mat)
    k_max = min(7, max(3, n // 12), n)
    best_gmm: GaussianMixture | None = None
    best_bic = float("inf")
    for k in range(2, max(2, k_max) + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=0.05,
            n_init=3,
            random_state=seed,
        )
        gmm.fit(x_mat)
        bic = float(gmm.bic(x_mat))
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm
    assert best_gmm is not None
    return best_gmm, best_bic


def _persona_space(z_feat: pd.DataFrame, aw: AdaptiveWeights):
    """Shared feature geometry for the classifier and offline comparisons."""
    # Exclude whale_spike_flag and Issue #2 granular slices from legacy 5-persona GMM geometry
    _excluded_persona_cols = {
        "whale_spike_flag",
        "mcc_retail_ecom_share",
        "mcc_dining_grocery_share",
        "mcc_travel_only_share",
        "spend_stability",
    }
    cols = [
        c
        for c in (list(FEATURE_BLOCKS["spend_mix"]) + list(FEATURE_BLOCKS["channel_fx"]))
        if c not in _excluded_persona_cols
    ]
    active = [c for c in cols if aw.feature_weights.get(c, 0.0) > 0.0]

    w_vec = np.array([aw.feature_weights[c] for c in active], dtype=float)
    x_mat = z_feat[active].to_numpy(dtype=float) * w_vec
    return active, w_vec, x_mat


def _classify_spend_persona_axis(
    feat: pd.DataFrame,
    z_feat: pd.DataFrame,
    aw: AdaptiveWeights,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Axis B: BIC-selected adaptive-weighted GMM with evidence-gated persona mapping."""
    n = len(feat)
    if n == 0:
        return (
            np.array([], dtype=object),
            np.array([], dtype=float),
            np.array([], dtype=bool),
            0.0,
            0.0,
            0.0,
        )

    active, w_vec, x_mat = _persona_space(z_feat, aw)
    if not active or n < 6:
        return (
            np.array(["EVERYDAY_DOMESTIC"] * n),
            np.full(n, 0.5),
            np.zeros(n, dtype=bool),
            0.0,
            0.0,
            0.0,
        )

    # Dataset-level evidence gates prevent hallucinating unsupported personas
    fx_long_s = feat["fx_travel_longhaul_share"].to_numpy(dtype=float)
    trav_s = feat["mcc_travel_luxury_share"].to_numpy(dtype=float)
    groc_s = feat["mcc_groceries_dining_share"].to_numpy(dtype=float)
    biz_s = feat["mcc_business_share"].to_numpy(dtype=float)
    fx_supported = (
        aw.feature_weights.get("fx_txn_share", 0.0) > 0.0
        and float(np.quantile(fx_long_s, 0.90)) >= 0.05
    )
    travel_supported = (
        aw.feature_weights.get("mcc_travel_luxury_share", 0.0) > 0.0
        and float(np.quantile(trav_s, 0.95)) >= 0.25
    )
    affluent_dataset_ok = fx_supported or travel_supported
    commercial_dataset_ok = (
        aw.feature_weights.get("mcc_business_share", 0.0) > 0.0
        and float(np.quantile(biz_s, 0.90)) >= 0.28
    )

    # Structural activity signals for LOW_ACTIVITY_DORMANT (guards active healthy spenders)
    act_cyc = feat["active_cycle_rate"].to_numpy(dtype=float)
    sp_rel = feat["spend_rel_log"].to_numpy(dtype=float)
    sp_lim = feat["spend_to_limit_ratio"].to_numpy(dtype=float)
    struct_dormant_acct = (act_cyc < 0.75) | ((sp_rel < -1.15) & (sp_lim < 0.08)) | (sp_rel < -1.65)
    dormant_dataset_ok = bool(struct_dormant_acct.sum() >= 3)

    # Canonical persona direction vectors in active weighted space
    sig_mat = np.zeros((len(SPEND_PERSONAS), len(active)), dtype=float)
    for p_i, p_name in enumerate(SPEND_PERSONAS):
        dirs = _PERSONA_DIRECTIONS[p_name]
        for j, col in enumerate(active):
            sig_mat[p_i, j] = dirs.get(col, 0.0) * w_vec[j]
        row_norm = float(np.linalg.norm(sig_mat[p_i]))
        if row_norm > 1e-12:
            sig_mat[p_i] /= row_norm

    # Soft gated prototype evidence (25% weight)
    x_norms = np.maximum(np.linalg.norm(x_mat, axis=1, keepdims=True), 1e-8)
    proto_cos = (x_mat / x_norms) @ sig_mat.T  # (n, 5)
    proto_logits = proto_cos * 4.5
    if not affluent_dataset_ok:
        proto_logits[:, 1] = -1e6
    if not commercial_dataset_ok:
        proto_logits[:, 3] = -1e6
    # Suppress LOW_ACTIVITY_DORMANT prototype on clearly active healthy spenders
    proto_logits[:, 4] = np.where(struct_dormant_acct, proto_logits[:, 4], proto_logits[:, 4] - 2.5)
    if not dormant_dataset_ok:
        proto_logits[:, 4] = -1e6
    proto_probs = softmax(proto_logits, axis=1)

    # Unsupervised BIC-selected GMM (75% weight)
    gmm, gmm_bic = _select_gmm_by_bic(x_mat, seed=seed)
    gmm_raw_probs = gmm.predict_proba(x_mat)  # (n, k)
    log_dens = gmm.score_samples(x_mat)

    # Data-adapted MAD outlier detection (replaces fixed 1.5% quantile)
    med_ld = float(np.median(log_dens))
    mad_ld = float(np.median(np.abs(log_dens - med_ld)))
    robust_sd = 1.4826 * mad_ld
    if robust_sd > 1e-8:
        is_outlier = log_dens < (med_ld - 3.5 * robust_sd)
    else:
        sd_ld = float(np.std(log_dens))
        is_outlier = (
            log_dens < (med_ld - 3.5 * sd_ld) if sd_ld > 1e-8 else np.zeros(n, dtype=bool)
        )

    # Independent evidence-gated cluster -> canonical persona mapping
    means = gmm.means_
    m_norms = np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
    sim_matrix = (means / m_norms) @ sig_mat.T  # (k, 5)

    gmm_aligned = np.zeros((n, len(SPEND_PERSONAS)), dtype=float)
    for r_i in range(gmm.n_components):
        resp = gmm_raw_probs[:, r_i]
        resp_sum = float(resp.sum())
        if resp_sum <= 1e-12:
            continue
        w_resp = resp / resp_sum
        c_fx_long = float(np.dot(w_resp, fx_long_s))
        c_trav = float(np.dot(w_resp, trav_s))
        c_groc = float(np.dot(w_resp, groc_s))
        c_biz = float(np.dot(w_resp, biz_s))
        c_act = float(np.dot(w_resp, act_cyc))
        c_srel = float(np.dot(w_resp, sp_rel))
        c_slim = float(np.dot(w_resp, sp_lim))

        cluster_affluent_ok = affluent_dataset_ok and (
            c_trav >= 0.22 or (c_fx_long >= 0.12 and c_trav >= 0.05 and c_groc < 0.65)
        )
        cluster_commercial_ok = (
            commercial_dataset_ok and (c_biz >= 0.30) and (c_biz >= 0.85 * c_trav)
        )
        cluster_dormant_ok = dormant_dataset_ok and (
            c_act < 0.78 or (c_srel < -1.05 and c_slim < 0.08) or c_srel < -1.50
        )

        # Rank candidate personas by cosine similarity, picking best supported with sim >= 0.15
        chosen = 0  # Neutral fallback: EVERYDAY_DOMESTIC
        for p_i in np.argsort(-sim_matrix[r_i]):
            if sim_matrix[r_i, p_i] < 0.15:
                break
            if p_i == 1 and not cluster_affluent_ok:
                continue
            if p_i == 3 and not cluster_commercial_ok:
                continue
            if p_i == 4 and not cluster_dormant_ok:
                continue
            chosen = int(p_i)
            break

        gmm_aligned[:, chosen] += resp

    # Blend unsupervised GMM posterior (0.75) + soft gated prototype (0.25)
    blended = 0.75 * gmm_aligned + 0.25 * proto_probs
    blended = blended / np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)

    idx = np.argmax(blended, axis=1)
    labels = np.array([SPEND_PERSONAS[i] for i in idx])
    confs = blended[np.arange(n), idx]

    n_unique = len(set(idx.tolist()))
    if 2 <= n_unique < n:
        sil = float(
            silhouette_score(x_mat, idx, sample_size=min(n, 5000), random_state=seed)
        )
        db = float(davies_bouldin_score(x_mat, idx))
    else:
        sil, db = 0.0, 0.0
    return labels, confs, is_outlier, round(sil, 4), round(db, 4), round(gmm_bic, 2)


def _classify_trajectory_axis(
    feat: pd.DataFrame, aw: AdaptiveWeights
) -> tuple[np.ndarray, np.ndarray]:
    """Axis C: adaptive-weighted, horizon-invariant drift classification over TRAJECTORY_CLASSES."""
    n = len(feat)
    if n == 0:
        return np.array([], dtype=object), np.array([], dtype=float)

    sp_vel = feat["spend_velocity_ratio"].to_numpy(dtype=float)
    fr_vel = feat["freq_velocity_ratio"].to_numpy(dtype=float)
    sp_slope = feat["spend_slope_norm"].to_numpy(dtype=float)
    pay_delta = feat["pay_ratio_delta"].to_numpy(dtype=float)
    util_slp = feat["util_slope"].to_numpy(dtype=float)
    stress_on = feat["late_stress_onset"].to_numpy(dtype=float)

    w_sp = _presence(aw, "spend_velocity_ratio")
    w_fr = _presence(aw, "freq_velocity_ratio")
    w_sl = _presence(aw, "spend_slope_norm")
    w_pd = _presence(aw, "pay_ratio_delta")
    w_ut = _presence(aw, "util_slope")
    w_so = _presence(aw, "late_stress_onset")

    # Composite directional drift signals (sp_slope is already total window change * shrink)
    growth_sig = (
        0.55 * w_sp * sp_vel
        + 0.35 * w_fr * np.clip(fr_vel, -1.5, 1.5)
        + 0.22 * w_sl * np.clip(sp_slope, -2.5, 2.5)
    )
    attrit_sig = -growth_sig

    # Smooth sigmoid gate replaces hard cliff on payment deterioration / stress onset
    pay_decay = np.maximum(0.0, -pay_delta) * (1.0 if w_pd > 0 else 0.0)
    onset = np.maximum(0.0, stress_on) * (1.0 if w_so > 0 else 0.0)
    util_rise = np.maximum(0.0, util_slp) * (1.0 if w_ut > 0 else 0.0)

    pay_gate = _sigmoid((pay_decay - 0.15) / 0.04)
    onset_gate = _sigmoid((onset - 0.25) / 0.06)
    stress_gate = np.maximum(pay_gate, onset_gate)
    stress_sig = (4.2 * pay_decay + 3.6 * onset + 1.4 * util_rise * stress_gate) * stress_gate

    scores = np.zeros((n, len(TRAJECTORY_CLASSES)), dtype=float)
    # 0: STABLE
    scores[:, 0] = 2.50 - 2.6 * np.abs(growth_sig) - 2.6 * stress_sig
    # 1: GROWING
    scores[:, 1] = 4.0 * growth_sig + 0.25 - 2.4 * stress_sig
    # 2: SILENT_ATTRITION
    scores[:, 2] = 4.0 * attrit_sig + 0.25 - 2.4 * stress_sig
    # 3: EMERGING_STRESS
    scores[:, 3] = 3.8 * stress_sig - 0.60

    probs = softmax(scores, axis=1)
    idx = np.argmax(probs, axis=1)
    labels = np.array([TRAJECTORY_CLASSES[i] for i in idx])
    confs = probs[np.arange(n), idx]
    return labels, confs


def _classify_customer_segments(
    feat: pd.DataFrame,
    z_feat: pd.DataFrame,
    aw: AdaptiveWeights,
    pay_labels: np.ndarray,
    traj_labels: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Primary 6-segment business classification anchored in adaptive transaction/payment/drift signals."""
    n = len(feat)
    if n == 0:
        return np.array([], dtype=object), np.array([], dtype=float), [], 0.0

    revolve = feat["revolving_cycle_rate"].to_numpy(dtype=float)
    late = feat["missed_or_late_rate"].to_numpy(dtype=float)
    interest = feat["interest_cycle_rate"].to_numpy(dtype=float)
    late_fee = feat["late_fee_cycle_rate"].to_numpy(dtype=float)
    delinq = feat["delinq_status_flag"].to_numpy(dtype=float)
    cg_cyc = feat["cash_or_gambling_cycle_rate"].to_numpy(dtype=float)

    sp_vel = feat["spend_velocity_ratio"].to_numpy(dtype=float)
    fr_vel = feat["freq_velocity_ratio"].to_numpy(dtype=float)
    sp_slp = feat["spend_slope_norm"].to_numpy(dtype=float)

    ret_ecom = feat["mcc_retail_ecom_share"].to_numpy(dtype=float)
    din_groc = feat["mcc_dining_grocery_share"].to_numpy(dtype=float)
    groc_din = feat["mcc_groceries_dining_share"].to_numpy(dtype=float)
    trav_only = feat["mcc_travel_only_share"].to_numpy(dtype=float)
    trav_lux = feat["mcc_travel_luxury_share"].to_numpy(dtype=float)
    biz_sh = feat["mcc_business_share"].to_numpy(dtype=float)
    biz_non_trav = np.maximum(0.0, biz_sh - trav_only)
    fx_sh = feat["fx_txn_share"].to_numpy(dtype=float)
    fx_long = feat["fx_travel_longhaul_share"].to_numpy(dtype=float)
    dcc_sh = feat["dcc_txn_share"].to_numpy(dtype=float)

    sp_rel = feat["spend_rel_log"].to_numpy(dtype=float)
    sp_rank = feat["spend_rank_pct"].to_numpy(dtype=float)
    fr_rank = feat["txn_freq_rank_pct"].to_numpy(dtype=float)
    act_cyc = feat["active_cycle_rate"].to_numpy(dtype=float)
    stab = feat["spend_stability"].to_numpy(dtype=float)
    mcc_ent = feat["mcc_entropy"].to_numpy(dtype=float)

    w_rev = _presence(aw, "revolving_cycle_rate")
    w_late = _presence(aw, "missed_or_late_rate")
    w_int = _presence(aw, "interest_cycle_rate")
    w_fee = _presence(aw, "late_fee_cycle_rate")
    w_del = _presence(aw, "delinq_status_flag")
    w_cg = _presence(aw, "cash_or_gambling_cycle_rate")
    w_sp = _presence(aw, "spend_velocity_ratio")
    w_fr = _presence(aw, "freq_velocity_ratio")
    w_sl = _presence(aw, "spend_slope_norm")
    w_ret = _presence(aw, "mcc_retail_ecom_share")
    w_din = _presence(aw, "mcc_dining_grocery_share")
    w_gd = _presence(aw, "mcc_groceries_dining_share")
    w_trav = _presence(aw, "mcc_travel_only_share")
    w_tlux = _presence(aw, "mcc_travel_luxury_share")
    w_biz = _presence(aw, "mcc_business_share")
    w_fx = _presence(aw, "fx_txn_share")
    w_fxl = _presence(aw, "fx_travel_longhaul_share")
    w_dcc = _presence(aw, "dcc_txn_share")
    w_frk = _presence(aw, "txn_freq_rank_pct")
    w_act = _presence(aw, "active_cycle_rate")
    w_stab = _presence(aw, "spend_stability")
    w_ent = _presence(aw, "mcc_entropy")

    # Dataset-level evidence gates prevent hallucinating segments unsupported by dataset schema
    has_traj = (w_sp > 0.0) or (w_fr > 0.0) or (w_sl > 0.0)
    travel_seg_ok = (w_trav > 0.0 and float(np.quantile(trav_only, 0.95)) >= 0.25) or (
        w_fx > 0.0 and float(np.quantile(fx_sh, 0.90)) >= 0.15
    )
    shop_seg_ok = w_ret > 0.0 and float(np.quantile(ret_ecom, 0.90)) >= 0.35

    pay_is_revolver = np.isin(
        pay_labels, ("CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED")
    ).astype(float)
    is_attrit = (traj_labels == "SILENT_ATTRITION").astype(float) if has_traj else np.zeros(n)

    rev_intensity = (
        1.6 * w_rev * revolve
        + 1.2 * w_late * late
        + 0.9 * w_int * interest
        + 0.9 * w_fee * late_fee
        + 0.8 * w_del * delinq
        + 0.8 * w_cg * cg_cyc
    )
    drop_sig = -(
        0.55 * w_sp * sp_vel
        + 0.30 * w_fr * np.clip(fr_vel, -1.5, 1.5)
        + 0.20 * w_sl * np.clip(sp_slp, -2.5, 2.5)
    )
    active_pen = 3.5 * pay_is_revolver + 3.0 * is_attrit

    scores = np.zeros((n, len(CUSTOMER_SEGMENTS)), dtype=float)

    # 0: HIGH_VALUE_HIGH_ENGAGEMENT — high net spend, frequent activity, stable broad relationship
    hv_spend_sig = (
        2.2 * np.clip(sp_rel, -1.5, 2.0)
        + 1.6 * (sp_rank - 0.55)
        + 0.7 * w_act * act_cyc
        + 0.9 * w_stab * stab
        + 0.6 * w_ent * mcc_ent
        + 1.4 * w_biz * biz_non_trav
    )
    specialist_pen = (
        3.2 * np.maximum(0.0, trav_only + fx_sh - 0.60) * (1.0 if travel_seg_ok else 0.0)
        + 3.2 * np.maximum(0.0, trav_lux - 0.38) * (1.0 if travel_seg_ok else 0.0)
        + 3.0 * np.maximum(0.0, ret_ecom - 0.52) * (1.0 if shop_seg_ok else 0.0)
    )
    scores[:, 0] = hv_spend_sig - specialist_pen - 1.25 - active_pen

    # 1: FREQUENT_SHOPPERS — high share of retail and e-commerce spend
    if shop_seg_ok:
        scores[:, 1] = (
            5.2 * w_ret * ret_ecom
            + 0.7 * w_frk * fr_rank
            + 0.4 * w_act * act_cyc
            - 2.6 * w_din * din_groc
            - 2.8 * w_trav * trav_only
            - 1.0 * np.maximum(0.0, sp_rel - 0.65)
            - 1.65
            - active_pen
        )
    else:
        scores[:, 1] = -12.0

    # 2: TRAVEL_ORIENTED — airline, hotel, travel MCC activity & cross-border spend
    if travel_seg_ok:
        travel_sig = (
            3.6 * w_trav * trav_only
            + 1.6 * w_tlux * trav_lux
            + 2.4 * w_fx * fx_sh
            + 1.6 * w_fxl * fx_long
            + 0.8 * w_dcc * dcc_sh
        )
        scores[:, 2] = (
            travel_sig
            - 3.4 * w_ret * ret_ecom
            - 1.8 * w_din * din_groc
            - 2.6 * w_biz * biz_non_trav
            - 0.75
            - active_pen
        )
    else:
        scores[:, 2] = -12.0

    # 3: DINING_EVERYDAY — restaurant, grocery, food delivery & everyday domestic mix
    scores[:, 3] = (
        2.8 * w_din * din_groc
        + 1.2 * w_gd * groc_din
        - 1.6 * w_ret * ret_ecom
        - 2.2 * w_trav * trav_only
        - 1.1 * np.maximum(0.0, sp_rel - 0.35)
        + 0.45
        - active_pen
    )

    # 4: DECLINING_ACTIVITY — meaningful drop versus own historical baseline
    if has_traj:
        scores[:, 4] = (
            3.8 * is_attrit
            + 2.2 * np.maximum(0.0, drop_sig - 0.20)
            - 2.8 * (1.0 - is_attrit) * (drop_sig < 0.30).astype(float)
            - 3.5 * pay_is_revolver
        )
    else:
        scores[:, 4] = -12.0

    # 5: REVOLVER — partial or no payments
    scores[:, 5] = (
        4.6 * pay_is_revolver
        + 1.4 * np.maximum(0.0, rev_intensity - 0.65)
        - 2.6 * (1.0 - pay_is_revolver) * (revolve < 0.45).astype(float)
    )

    probs = softmax(scores, axis=1)
    idx = np.argmax(probs, axis=1)
    labels = np.array([CUSTOMER_SEGMENTS[i] for i in idx])
    confs = probs[np.arange(n), idx]

    secondary: list[str] = []
    for i in range(n):
        prim = labels[i]
        tags: list[str] = []
        if prim != "REVOLVER" and (revolve[i] >= 0.15 or late[i] >= 0.15):
            tags.append("REVOLVER")
        if prim != "DECLINING_ACTIVITY" and has_traj and (is_attrit[i] > 0.5 or sp_vel[i] <= -0.35):
            tags.append("DECLINING_ACTIVITY")
        if prim != "TRAVEL_ORIENTED" and travel_seg_ok and (trav_only[i] >= 0.25 or fx_sh[i] >= 0.25):
            tags.append("TRAVEL_ORIENTED")
        if prim != "FREQUENT_SHOPPERS" and shop_seg_ok and ret_ecom[i] >= 0.45:
            tags.append("FREQUENT_SHOPPERS")
        if (
            prim != "HIGH_VALUE_HIGH_ENGAGEMENT"
            and sp_rank[i] >= 0.75
            and act_cyc[i] >= 0.80
            and sp_vel[i] > -0.25
        ):
            tags.append("HIGH_VALUE_HIGH_ENGAGEMENT")
        if prim != "DINING_EVERYDAY" and din_groc[i] >= 0.45:
            tags.append("DINING_EVERYDAY")
        secondary.append(", ".join(tags[:2]))

    seg_cols = [
        c
        for c in (
            "revolving_cycle_rate",
            "missed_or_late_rate",
            "spend_velocity_ratio",
            "mcc_retail_ecom_share",
            "mcc_dining_grocery_share",
            "mcc_travel_only_share",
            "fx_txn_share",
            "spend_rel_log",
            "txn_freq_rank_pct",
            "spend_stability",
        )
        if c in z_feat.columns and aw.feature_weights.get(c, 0.0) > 0.0
    ]
    n_unique = len(set(idx.tolist()))
    if len(seg_cols) >= 2 and 2 <= n_unique < n:
        w_seg = np.array([aw.feature_weights[c] for c in seg_cols], dtype=float)
        x_seg = z_feat[seg_cols].to_numpy(dtype=float) * w_seg
        seg_sil = float(
            silhouette_score(x_seg, idx, sample_size=min(n, 5000), random_state=seed)
        )
    else:
        seg_sil = 0.0

    return labels, confs, secondary, round(seg_sil, 4)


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
    if preds.empty:
        return pd.DataFrame(columns=list(_PROFILE_COLS))
    joined = preds.join(ff.profile_context)
    rows: list[dict[str, Any]] = []
    for axis in ("customer_segment", "payment_class", "spend_persona", "trajectory_class"):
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
    return pd.DataFrame(rows, columns=list(_PROFILE_COLS))


class CustomerClassifier:
    """Unsupervised / dataset-adaptive 3-axis Swiss credit-card customer classifier."""

    def __init__(self, *, seed: int = 2026) -> None:
        self.seed = seed

    def fit_predict(self, bundle: DatasetBundle) -> ClassificationResult:
        ff = extract_features(bundle)
        feat = ff.features
        aw = compute_adaptive_weights(feat, ff.blocks)
        z_feat = _robust_standardize(feat)

        pay_labels, pay_confs = _classify_payment_axis(feat, aw)
        spend_labels, spend_confs, is_outlier, sil, db, bic = _classify_spend_persona_axis(
            feat, z_feat, aw, seed=self.seed
        )
        traj_labels, traj_confs = _classify_trajectory_axis(feat, aw)
        seg_labels, seg_confs, sec_segs, seg_sil = _classify_customer_segments(
            feat, z_feat, aw, pay_labels, traj_labels, seed=self.seed
        )
        pc1, pc2, evr = _compute_pca_projection(z_feat, aw)
        drivers = _format_top_drivers(z_feat, aw)

        preds = pd.DataFrame(
            {
                "customer_segment": seg_labels,
                "segment_conf": np.round(seg_confs, 4),
                "secondary_segments": sec_segs,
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
            segment_silhouette=seg_sil,
        )
        return ClassificationResult(
            predictions=preds,
            adaptive_weights=aw,
            segment_profiles=profiles,
            cluster_quality=quality,
            feature_matrix=feat,
            profile_context=ff.profile_context,
        )
