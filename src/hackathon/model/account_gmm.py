"""Frozen Gaussian mixture for account-level portfolio snapshots."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import multivariate_normal, norm
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from hackathon.contract import DatasetBundle

from .classifier import CUSTOMER_SEGMENTS

FEATURES = [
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
]
K = len(CUSTOMER_SEGMENTS)


def fit_gmm(
    features: pd.DataFrame,
    seed: int,
    *,
    covariance_type="diag",
    components=K,
    columns=None,
    robust=False,
) -> dict:
    cols = FEATURES if columns is None else list(columns)
    if not cols or len(set(cols)) != len(cols) or not set(cols) <= set(FEATURES):
        raise ValueError("Invalid account GMM features")
    x = features[cols].to_numpy(dtype=float)
    if components < 2 or len(np.unique(x, axis=0)) < components or not np.isfinite(x).all():
        raise ValueError(f"GMM needs at least {components} distinct rows and finite features")
    if robust:
        center = np.median(x, axis=0)
        q25, q75 = np.percentile(x, [25, 75], axis=0)
        scale = np.where(q75 - q25 > 1e-8, (q75 - q25) / 1.349, x.std(axis=0))
        scale[scale < 1e-8] = 1.0
        z = np.clip((x - center) / scale, -3.5, 3.5)
    else:
        scaler = StandardScaler()
        z = scaler.fit_transform(x)
        center, scale = scaler.mean_, scaler.scale_
    gmm = GaussianMixture(
        n_components=components, covariance_type=covariance_type, n_init=3, random_state=seed
    )
    gmm.fit(z)
    if not gmm.converged_:
        raise ValueError("Account GMM did not converge")
    return {
        "features": cols,
        "components": components,
        "covariance_type": covariance_type,
        "robust": robust,
        "seed": seed,
        "training_accounts": len(x),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": gmm.weights_.tolist(),
        "means": gmm.means_.tolist(),
        "variances": gmm.covariances_.tolist(),
        "bic": gmm.bic(z),
    }


def predict_gmm(features: pd.DataFrame, model: dict) -> tuple[pd.DataFrame, dict]:
    cols = model.get("features") if isinstance(model, dict) else None
    if (
        not isinstance(cols, list)
        or not cols
        or not all(c in FEATURES for c in cols)
        or len(set(cols)) != len(cols)
    ):
        raise ValueError("Incompatible account GMM feature schema")
    d = len(cols)
    k = model.get("components", K)
    cov = model.get("covariance_type", "diag")
    if not isinstance(k, int) or k < 2 or cov not in ("diag", "spherical", "tied", "full"):
        raise ValueError("Invalid account GMM configuration")

    def param(key, shape, positive=False):
        a = np.asarray(model.get(key), dtype=float)
        if a.shape != shape or not np.isfinite(a).all() or (positive and (a <= 0).any()):
            raise ValueError(f"Invalid account GMM parameter: {key}")
        return a

    x = features[cols].to_numpy(dtype=float)
    z = (x - param("center", (d,))) / param("scale", (d,), True)
    if model.get("robust", False):
        z = np.clip(z, -3.5, 3.5)
    weights = param("weights", (k,), True)
    if not np.isclose(weights.sum(), 1) or not np.isfinite(z).all():
        raise ValueError("Invalid GMM weights or account features")
    means = param("means", (k, d))
    if cov in ("diag", "spherical"):
        var = param("variances", (k, d) if cov == "diag" else (k,), True)
        logp = norm.logpdf(z[:, None, :], means, np.sqrt(var.reshape(k, -1))).sum(axis=2)
    else:
        matrices = param("variances", (d, d) if cov == "tied" else (k, d, d))
        if not np.allclose(matrices, matrices.swapaxes(-1, -2)):
            raise ValueError("Asymmetric account GMM covariance")
        try:
            logp = np.column_stack(
                [
                    multivariate_normal.logpdf(z, mean, matrices if cov == "tied" else matrices[i])
                    for i, mean in enumerate(means)
                ]
            )
        except np.linalg.LinAlgError as exc:
            raise ValueError("Invalid account GMM covariance") from exc
    probs = softmax(logp + np.log(weights), axis=1)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite account GMM probabilities")
    labels = probs.argmax(axis=1) + 1
    frame = pd.DataFrame(probs, index=features.index, columns=[f"gmm_p{i + 1}" for i in range(k)])
    frame.insert(0, "gmm_cluster", labels)
    occupied = len(np.unique(labels))
    sil = None
    if 1 < occupied < len(z):
        sil = silhouette_score(z, labels, sample_size=min(5000, len(z)), random_state=0)
    return frame, {"silhouette": sil, "counts": np.bincount(labels, minlength=k + 1)[1:].tolist()}


def profile_migration(bundle: DatasetBundle) -> pd.DataFrame:
    """Compare recurring purchase categories across the latest 12 billing cycles."""

    # Anchor on specific categories. Dining and department stores span multiple profiles.
    anchors = {"40": "Shopping", "50": "Travel", "51": "Travel", "10": "Everyday"}
    names = list(dict.fromkeys(anchors.values()))
    idx = pd.Index(bundle.accounts["account_id"], name="account_id")
    result = pd.DataFrame(
        {
            "profiles_h1": "",
            "profiles_h2": "",
            "profile_change": "Insufficient data",
            "migration_p": np.nan,
        },
        index=idx,
    )
    stmts = bundle.statements.sort_values("period_end_date_dt").groupby("account_id").tail(12)
    months = stmts.period_end_date_dt.dt.to_period("M")
    valid = months.groupby(stmts.account_id).agg(["min", "max", "nunique"])
    complete = valid[valid["nunique"] == 12]
    complete = complete.index[complete["min"] + 11 == complete["max"]]
    stmts = stmts[stmts.account_id.isin(complete)].copy()
    if stmts.empty:
        return result
    stmts["cycle"] = stmts.groupby("account_id").cumcount()
    tx = bundle.transactions
    groups = bundle.merchant_categories.set_index("mcc")["mcc_group"].to_dict()
    category = tx.mcc_clean.map(groups).map(anchors)
    sign = tx.txn_role.map({"organic_spend": 1, "spend_reversal": -1})
    counts = sign.groupby([tx.account_id, tx.statement_id, category]).sum().clip(lower=0)
    if counts.empty:
        return result
    per_cycle = counts.unstack().reindex(columns=names).fillna(0)
    aligned = stmts.join(per_cycle, on=["account_id", "statement_id"]).fillna({c: 0 for c in names})
    # Complementary splits have equal distance, so evaluate only those containing cycle 0.
    contrasts = -np.ones((comb(11, 5), 12))
    for row, subset in zip(contrasts, combinations(range(1, 12), 5), strict=True):
        row[[0, *subset]] = 1
    for aid, cycles in aligned.groupby("account_id"):
        x = cycles[names].to_numpy(dtype=float)
        labels = [
            " + ".join(name for name, n in zip(names, (h > 0).sum(axis=0)) if n >= 2)
            for h in (x[:6], x[6:])
        ]
        result.loc[aid, ["profiles_h1", "profiles_h2"]] = labels
        if not all(labels):
            continue
        # Each cycle contributes equally regardless of transaction volume.
        shares = x / x.sum(axis=1, keepdims=True).clip(min=1)
        distances = np.square(contrasts @ shares).sum(axis=1)
        p = np.mean((distances >= distances[0]) | np.isclose(distances, distances[0]))
        changed = labels[0] != labels[1] and p <= 0.05
        result.at[aid, "migration_p"] = p
        result.at[aid, "profile_change"] = "Changed" if changed else "No confirmed change"
    return result
