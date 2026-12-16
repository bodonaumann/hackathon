"""Self-contained interactive HTML/SVG/Canvas dashboard & printable visual report renderer."""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hackathon.contract.loader import DatasetBundle, load_dataset
from hackathon.eval.benchmark import BenchmarkReport, run_multiworld_benchmark
from hackathon.features.extract import FEATURE_BLOCKS, extract_features
from hackathon.model.classifier import (
    CUSTOMER_SEGMENTS,
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    ClassificationResult,
    CustomerClassifier,
)
from hackathon.report.live_ui import (
    render_live_css,
    render_live_js,
    render_live_panel_html,
    render_live_tab_button,
)

SEGMENT_DESCRIPTIONS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "High net spend, frequent activity, and a stable multi-category relationship.",
    "FREQUENT_SHOPPERS": "High share of retail and e-commerce spend with frequent card purchases.",
    "TRAVEL_ORIENTED": "Airline, hotel, and travel merchant activity with cross-border FX spend.",
    "DINING_EVERYDAY": "Restaurant, grocery, and everyday domestic food & daily-life spend mix.",
    "DECLINING_ACTIVITY": "Meaningful spend or frequency drop versus own historical baseline.",
    "REVOLVER": "Customer makes partial or no payments, carries balances, or shows payment stress.",
    "TRANSACTOR": "Always pays the full statement on time with no interest charges.",
    "CONVENIENCE_REVOLVER": "Usually pays in full, with an occasional partial-payment month.",
    "CHRONIC_REVOLVER": "Carries an unpaid balance most months and pays ongoing debit interest.",
    "CASH_GAMBLING_STRESS": "Frequent ATM cash advances or gambling spend combined with credit stress.",
    "DELINQUENT_DISTRESSED": "Repeated late or missed payments, reminder fees, or delinquency flag.",
    "EVERYDAY_DOMESTIC": "Regular Swiss daily life — groceries, dining, transport, and TWINT.",
    "AFFLUENT_TRAVEL_FX": "High spending on airlines, hotels, luxury goods, and foreign currencies.",
    "DIGITAL_ECOM": "Mostly online shopping, digital subscriptions, and virtual cards.",
    "COMMERCIAL_BUSINESS": "Business-hours spending pattern with corporate-style ticket sizes.",
    "LOW_ACTIVITY_DORMANT": "Rarely uses the card — very few transactions across billing cycles.",
    "STABLE": "Consistent monthly spending and steady payment habits.",
    "GROWING": "Spending and card activity are rising steadily in recent months.",
    "SILENT_ATTRITION": "Spending is steadily dropping — early sign of customer churn.",
    "EMERGING_STRESS": "Payment discipline is slipping or new interest/cash stress appeared recently.",
}

SEGMENT_ACTIONS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "VIP retention & premium tier perks",
    "FREQUENT_SHOPPERS": "Retail/e-com cashback & purchase protection",
    "TRAVEL_ORIENTED": "Travel lounge, insurance & zero-FX perks",
    "DINING_EVERYDAY": "Dining & supermarket rewards / TWINT",
    "DECLINING_ACTIVITY": "Proactive win-back offer before churn",
    "REVOLVER": "Repayment support & credit-risk review",
    "TRANSACTOR": "Retain & reward loyalty",
    "CONVENIENCE_REVOLVER": "Monitor balance trend",
    "CHRONIC_REVOLVER": "Offer structured repayment plan",
    "CASH_GAMBLING_STRESS": "Proactive credit-risk review",
    "DELINQUENT_DISTRESSED": "Immediate collections / support outreach",
    "EVERYDAY_DOMESTIC": "Cross-sell cashback / TWINT perks",
    "AFFLUENT_TRAVEL_FX": "Offer travel lounge & FX perks",
    "DIGITAL_ECOM": "Promote virtual card & e-com protection",
    "COMMERCIAL_BUSINESS": "Offer corporate expense card tier",
    "LOW_ACTIVITY_DORMANT": "Run reactivation campaign",
    "STABLE": "Maintain standard engagement",
    "GROWING": "Evaluate proactive limit increase",
    "SILENT_ATTRITION": "Trigger retention offer before churn",
    "EMERGING_STRESS": "Early intervention before delinquency",
}

HUMAN_LABELS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "High-Value / High-Engagement",
    "FREQUENT_SHOPPERS": "Frequent Shoppers",
    "TRAVEL_ORIENTED": "Travel-Oriented",
    "DINING_EVERYDAY": "Dining & Everyday Spend",
    "DECLINING_ACTIVITY": "Declining Activity",
    "REVOLVER": "Revolver",
    "TRANSACTOR": "Full Payer",
    "CONVENIENCE_REVOLVER": "Occasional Partial Payer",
    "CHRONIC_REVOLVER": "Chronic Revolver",
    "CASH_GAMBLING_STRESS": "Cash & Gambling Stress",
    "DELINQUENT_DISTRESSED": "Late / Delinquent",
    "EVERYDAY_DOMESTIC": "Everyday Swiss",
    "AFFLUENT_TRAVEL_FX": "Travel & Affluent",
    "DIGITAL_ECOM": "Online & Digital",
    "COMMERCIAL_BUSINESS": "Business Spend",
    "LOW_ACTIVITY_DORMANT": "Low Activity",
    "STABLE": "Steady",
    "GROWING": "Growing",
    "SILENT_ATTRITION": "Spending Dropping",
    "EMERGING_STRESS": "Early Stress Warning",
}

DATASET_DESCRIPTIONS: dict[str, str] = {
    "Seed Swiss (500)": "Provided Swiss card issuer test dataset (500 accounts, 12 billing cycles).",
    "Real UCI + Sparkov (500)": "500 real human credit-card payment histories paired with realistic Sparkov merchant swipes (0% FX).",
    "Real UCI (500)": "500 real credit-card accounts from the public UCI default benchmark (6 months, 0% FX).",
    "Synth · Baseline": "Simulated balanced Swiss card portfolio matching the seed issuer structure.",
    "Synth · Recession": "Stress test: economic downturn with 2× more revolvers & delinquencies.",
    "Synth · Affluent FX": "Stress test: wealthier portfolio with 1.65× spend and heavy foreign travel.",
    "Synth · Dirty Noise": "Stress test: same customers as Baseline plus missing MCCs, unknown codes, and whale spikes.",
    "Synth · Abrupt Drift": "Stress test: sharp mid-year customer shifts into churn and payment stress.",
}


def _plain_why(row: pd.Series, f_row: pd.Series) -> str:
    """Build a short, jargon-free explanation of why an account received its classifications."""
    reasons: list[str] = []
    pay = str(row["payment_class"])
    sp = str(row["spend_persona"])
    tr = str(row["trajectory_class"])
    seg6 = str(row.get("customer_segment", ""))

    late = float(f_row.get("missed_or_late_rate", 0.0))
    fpr = float(f_row.get("full_pay_rate", 1.0))
    util = float(f_row.get("median_utilization", 0.0))
    cg = float(f_row.get("cash_advance_share", 0.0)) + float(f_row.get("gambling_share", 0.0))
    fx = float(f_row.get("fx_txn_share", 0.0))
    ret_ecom = float(f_row.get("mcc_retail_ecom_share", 0.0))
    trav_only = float(f_row.get("mcc_travel_only_share", 0.0))
    din_groc = float(f_row.get("mcc_dining_grocery_share", 0.0))
    pdel = float(f_row.get("pay_ratio_delta", 0.0))
    svel = float(f_row.get("spend_velocity_ratio", 0.0))

    if pay == "DELINQUENT_DISTRESSED":
        reasons.append(f"Late/missed {late * 100:.0f}% of cycles")
    elif pay == "CASH_GAMBLING_STRESS":
        reasons.append(f"{cg * 100:.0f}% spend in ATM cash/gambling")
    elif pay == "CHRONIC_REVOLVER":
        reasons.append(f"Pays full only {fpr * 100:.0f}% of months ({util * 100:.0f}% limit used)")
    elif pay == "CONVENIENCE_REVOLVER":
        reasons.append(f"Partial payments in {(1.0 - fpr) * 100:.0f}% of months")
    else:
        reasons.append("Pays full balance consistently")

    if tr == "EMERGING_STRESS":
        if pdel < -0.10:
            reasons.append(f"Payment ratio dropped {abs(pdel) * 100:.0f}pp recently")
        else:
            reasons.append("New interest/fee stress in recent months")
    elif tr == "SILENT_ATTRITION":
        drop_pct = max(10.0, min(95.0, (1.0 - float(np.exp(min(0.0, svel)))) * 100.0))
        reasons.append(f"Spend fell ~{drop_pct:.0f}% vs earlier months")
    elif tr == "GROWING":
        reasons.append("Spending rising steadily")

    if seg6 == "TRAVEL_ORIENTED" or (sp == "AFFLUENT_TRAVEL_FX" and fx >= 0.15):
        reasons.append(f"{trav_only * 100:.0f}% travel MCC · {fx * 100:.0f}% FX")
    elif seg6 == "FREQUENT_SHOPPERS":
        reasons.append(f"{ret_ecom * 100:.0f}% retail & e-commerce spend")
    elif seg6 == "HIGH_VALUE_HIGH_ENGAGEMENT":
        reasons.append("High stable multi-category spend")
    elif seg6 == "DINING_EVERYDAY" and din_groc >= 0.30:
        reasons.append(f"{din_groc * 100:.0f}% dining & grocery mix")
    elif sp == "DIGITAL_ECOM":
        reasons.append("Mostly online & subscription spend")
    elif sp == "LOW_ACTIVITY_DORMANT":
        reasons.append("Minimal card usage")

    return " · ".join(reasons[:3])


def _compute_pca_poles(
    feat: pd.DataFrame, preds: pd.DataFrame, active_weights: dict[str, float]
) -> dict[str, dict[str, list[str]]]:
    """Compute top positive/negative correlated features for PC1 and PC2 for biplot pole labels."""
    poles: dict[str, dict[str, list[str]]] = {
        "pc1": {"pos": [], "neg": []},
        "pc2": {"pos": [], "neg": []},
    }
    active = [c for c in feat.columns if active_weights.get(c, 0.0) > 0.0]
    if not active or len(feat) < 5:
        return poles
    for pc in ("pc1", "pc2"):
        pc_s = preds[pc]
        if float(np.std(pc_s.to_numpy(dtype=float))) < 1e-8:
            continue
        corrs = feat[active].corrwith(pc_s, method="spearman").dropna()
        pos = [str(k) for k, v in corrs.sort_values(ascending=False).items() if v > 0.15][:2]
        neg = [str(k) for k, v in corrs.sort_values(ascending=True).items() if v < -0.15][:2]
        poles[pc] = {"pos": pos, "neg": neg}
    return poles


def _select_sample_index(
    preds: pd.DataFrame, spend_s: pd.Series, max_accounts: int
) -> pd.Index:
    """Select up to max_accounts keeping priority watchlist+outliers first, then stratified sample."""
    if max_accounts <= 0 or len(preds) <= max_accounts:
        return preds.index

    priority_mask = (
        preds["trajectory_class"].isin({"EMERGING_STRESS", "SILENT_ATTRITION"})
        | (preds["payment_class"] == "DELINQUENT_DISTRESSED")
        | preds["is_outlier"].astype(bool)
    )
    priority_idx = preds.index[priority_mask]
    if len(priority_idx) >= max_accounts:
        severity = np.where(
            preds.loc[priority_idx, "payment_class"] == "DELINQUENT_DISTRESSED",
            3,
            np.where(
                preds.loc[priority_idx, "trajectory_class"] == "EMERGING_STRESS",
                2,
                np.where(preds.loc[priority_idx, "trajectory_class"] == "SILENT_ATTRITION", 1, 0),
            ),
        )
        order_df = pd.DataFrame(
            {"sev": severity, "spend": spend_s.reindex(priority_idx).to_numpy(dtype=float)},
            index=priority_idx,
        ).sort_values(["sev", "spend"], ascending=[False, False], kind="mergesort")
        selected = set(order_df.index[:max_accounts])
        return preds.index[preds.index.isin(selected)]

    need = max_accounts - len(priority_idx)
    rem_idx = preds.index[~priority_mask]
    strata = (
        preds.loc[rem_idx, "payment_class"].astype(str)
        + "|"
        + preds.loc[rem_idx, "spend_persona"].astype(str)
    )
    grouped = {str(k): grp.index for k, grp in strata.groupby(strata, sort=True)}
    n_rem = len(rem_idx)
    quotas: dict[str, int] = {}
    fracs: list[tuple[float, str]] = []
    for k, idx in grouped.items():
        exact = need * len(idx) / n_rem
        q = min(len(idx), int(exact))
        quotas[k] = q
        fracs.append((exact - q, k))

    leftover = need - sum(quotas.values())
    fracs.sort(key=lambda t: (-t[0], t[1]))
    for _, k in fracs:
        if leftover <= 0:
            break
        if quotas[k] < len(grouped[k]):
            quotas[k] += 1
            leftover -= 1

    rng = np.random.default_rng(2026)
    sampled_rem: list[Any] = []
    for k in sorted(grouped):
        q = quotas[k]
        if q <= 0:
            continue
        arr = grouped[k].to_numpy()
        if q >= len(arr):
            sampled_rem.extend(arr.tolist())
        else:
            chosen = rng.choice(len(arr), size=q, replace=False)
            sampled_rem.extend(arr[np.sort(chosen)].tolist())

    selected = set(priority_idx.tolist()) | set(sampled_rem)
    return preds.index[preds.index.isin(selected)]


def _serialize_dataset(
    name: str,
    bundle: DatasetBundle,
    result: ClassificationResult,
    max_accounts: int = 2500,
) -> dict[str, Any]:
    preds = result.predictions
    ctx_raw = getattr(result, "profile_context", None)
    if ctx_raw is None:
        ctx_raw = extract_features(bundle).profile_context
    ctx = ctx_raw.reindex(preds.index)
    feat = result.feature_matrix.reindex(preds.index)

    pca_poles = _compute_pca_poles(feat, preds, result.adaptive_weights.feature_weights)

    fp_cols = [
        "full_pay_rate",
        "median_utilization",
        "fx_txn_share",
        "twint_txn_share",
        "spend_rank_pct",
        "spend_velocity_ratio",
    ]
    fingerprints: dict[str, dict[str, float]] = {}
    joined_fp = preds[
        ["customer_segment", "payment_class", "spend_persona", "trajectory_class"]
    ].join(feat[fp_cols])
    for axis in ("customer_segment", "payment_class", "spend_persona", "trajectory_class"):
        for seg, grp in joined_fp.groupby(axis):
            fingerprints[str(seg)] = {c: round(float(grp[c].median()), 3) for c in fp_cols}

    spend_s = ctx["mean_cycle_spend_chf"].astype(float)
    limit_s = ctx["credit_limit_amt"].astype(float)
    fp_raw = ctx["fixed_payment_code"].astype(str)
    fp_norm = fp_raw.where(fp_raw.isin({"FULL", "MINP"}), "FULL")
    stress_pay = {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}
    watch_mask = (
        preds["trajectory_class"].isin({"EMERGING_STRESS", "SILENT_ATTRITION"})
        | (preds["payment_class"] == "DELINQUENT_DISTRESSED")
    )
    outlier_mask = preds["is_outlier"].astype(bool)
    hidden_mask = (fp_norm == "FULL") & preds["payment_class"].isin(stress_pay)
    silent_good_mask = (fp_norm == "MINP") & (preds["payment_class"] == "TRANSACTOR")
    full_payer_mask = preds["payment_class"] == "TRANSACTOR"

    portfolio = {
        "total_spend": round(float(spend_s.sum()), 1),
        "risk_spend": round(float(spend_s[watch_mask].sum()), 1),
        "full_payer_count": int(full_payer_mask.sum()),
        "watch_count": int(watch_mask.sum()),
        "outlier_count": int(outlier_mask.sum()),
        "hidden_risk_count": int(hidden_mask.sum()),
        "hidden_risk_limit": round(float(limit_s[hidden_mask].sum()), 0),
        "silent_good_count": int(silent_good_mask.sum()),
        "silent_good_spend": round(float(spend_s[silent_good_mask].sum()), 1),
    }

    alluv_df = pd.DataFrame({
        "fp": fp_norm,
        "pay": preds["payment_class"].astype(str),
        "spend": spend_s,
    })
    alluv_grp = alluv_df.groupby(["fp", "pay"], sort=False)["spend"].agg(["count", "sum"])
    alluvial = {
        "counts": {f"{fp}|{pay}": int(r["count"]) for (fp, pay), r in alluv_grp.iterrows()},
        "spend": {f"{fp}|{pay}": round(float(r["sum"]), 1) for (fp, pay), r in alluv_grp.iterrows()},
    }

    hm_df = pd.DataFrame({
        "pay": preds["payment_class"].astype(str),
        "sp": preds["spend_persona"].astype(str),
        "spend": spend_s,
    })
    hm_grp = hm_df.groupby(["pay", "sp"], sort=False)["spend"].agg(["count", "sum"])
    heatmap = {
        "counts": {f"{pay}|{sp}": int(r["count"]) for (pay, sp), r in hm_grp.iterrows()},
        "spend": {f"{pay}|{sp}": round(float(r["sum"]), 1) for (pay, sp), r in hm_grp.iterrows()},
    }

    sample_idx = _select_sample_index(preds, spend_s, max_accounts)
    accounts_list: list[dict[str, Any]] = []
    for aid, row in preds.loc[sample_idx].iterrows():
        c_row = ctx.loc[aid]
        f_row = feat.loc[aid]
        accounts_list.append({
            "id": str(aid),
            "seg6": str(row["customer_segment"]),
            "seg6_c": round(float(row["segment_conf"]), 3),
            "sec6": str(row["secondary_segments"]),
            "pay": str(row["payment_class"]),
            "pay_c": round(float(row["payment_conf"]), 3),
            "sp": str(row["spend_persona"]),
            "sp_c": round(float(row["spend_conf"]), 3),
            "tr": str(row["trajectory_class"]),
            "tr_c": round(float(row["trajectory_conf"]), 3),
            "out": bool(row["is_outlier"]),
            "pc1": round(float(row["pc1"]), 3),
            "pc2": round(float(row["pc2"]), 3),
            "spend": round(float(c_row["mean_cycle_spend_chf"]), 1),
            "limit": round(float(c_row["credit_limit_amt"]), 0),
            "util": round(float(f_row["median_utilization"]), 3),
            "payr": round(float(f_row["median_pay_ratio"]), 3),
            "fpr": round(float(f_row["full_pay_rate"]), 3),
            "late": round(float(f_row["missed_or_late_rate"]), 3),
            "pdel": round(float(f_row["pay_ratio_delta"]), 3),
            "svel": round(float(f_row["spend_velocity_ratio"]), 3),
            "fp": str(c_row["fixed_payment_code"]),
            "seg": str(c_row["segment_code"]),
            "prod": str(c_row["product"]),
            "why": _plain_why(row, f_row),
            "drv": str(row["top_drivers"]),
        })

    return {
        "name": name,
        "description": DATASET_DESCRIPTIONS.get(
            name, f"Analyzed credit-card dataset ({len(preds)} accounts)."
        ),
        "total_accounts": len(preds),
        "sampled": len(accounts_list) < len(preds),
        "portfolio": portfolio,
        "alluvial": alluvial,
        "heatmap": heatmap,
        "diagnostics": bundle.diagnostics.to_dict(),
        "cluster_quality": result.cluster_quality.to_dict(),
        "adaptive_weights": result.adaptive_weights.to_dict(),
        "pca_poles": pca_poles,
        "profiles": result.segment_profiles.to_dict(orient="records"),
        "fingerprints": fingerprints,
        "accounts": accounts_list,
    }


def render_dashboard_html(
    *,
    datasets: dict[str, tuple[DatasetBundle, ClassificationResult]],
    benchmark: BenchmarkReport | None = None,
    title: str = "Swiss Card Behavioral & Payment Intelligence",
    max_accounts: int = 2500,
) -> str:
    """Render a zero-dependency, self-explanatory single-file HTML dashboard & printable report."""
    if not datasets:
        raise ValueError("datasets must contain at least one dataset entry")

    payload = {
        "title": title,
        "datasetOrder": list(datasets.keys()),
        "datasets": {
            name: _serialize_dataset(name, b, r, max_accounts=max_accounts)
            for name, (b, r) in datasets.items()
        },
        "benchmark": benchmark.to_dict() if benchmark is not None else None,
        "featureBlocks": {k: list(v) for k, v in FEATURE_BLOCKS.items()},
        "descriptions": SEGMENT_DESCRIPTIONS,
        "actions": SEGMENT_ACTIONS,
        "labels": HUMAN_LABELS,
        "axes": {
            "customer_segment": list(CUSTOMER_SEGMENTS),
            "payment_class": list(PAYMENT_CLASSES),
            "spend_persona": list(SPEND_PERSONAS),
            "trajectory_class": list(TRAJECTORY_CLASSES),
        },
    }
    json_blob = (
        json.dumps(payload, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
    )
    safe_title = html_lib.escape(title)

    return (
        _HTML_TEMPLATE.replace("__TITLE__", safe_title)
        .replace("__PAYLOAD_JSON__", json_blob)
        .replace("__LIVE_CSS__", render_live_css())
        .replace("__LIVE_TAB_BTN__", render_live_tab_button())
        .replace("__LIVE_PANEL_HTML__", render_live_panel_html())
        .replace("__LIVE_JS__", render_live_js())
    )


def build_multi_dataset_dashboard(
    *,
    sources: dict[str, Path],
    out_html: Path,
    include_benchmark: bool = True,
    seed: int = 2026,
    max_accounts: int = 2500,
) -> dict[str, Any]:
    """Load multiple datasets, classify blind, optionally run 5-world benchmark, write HTML."""
    clf = CustomerClassifier(seed=seed)
    classified: dict[str, tuple[DatasetBundle, ClassificationResult]] = {}
    for label, path in sources.items():
        b = load_dataset(path)
        classified[label] = (b, clf.fit_predict(b))

    bench = (
        run_multiworld_benchmark(customers=200, months=12, seed=seed)
        if include_benchmark
        else None
    )
    html = render_dashboard_html(
        datasets=classified, benchmark=bench, max_accounts=max_accounts
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return {
        "datasets": list(classified.keys()),
        "out_html": str(out_html),
        "bytes": len(html.encode("utf-8")),
        "has_benchmark": bench is not None,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
:root {
  --bg: #0b1120;
  --surface: #111827;
  --surface2: #1e293b;
  --stat-bg: #0d1526;
  --canvas-bg: #070d19;
  --grid-line: #1e293b;
  --border: #263248;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-ink: #06131f;
  --ok: #34d399;
  --ok-bg: rgba(16,185,129,.14);
  --ok-border: rgba(52,211,153,.45);
  --warn: #fbbf24;
  --danger: #f87171;
  --radius: 14px;
}
[data-theme="light"] {
  --bg: #f1f5f9;
  --surface: #ffffff;
  --surface2: #f8fafc;
  --stat-bg: #f1f5f9;
  --canvas-bg: #ffffff;
  --grid-line: #e2e8f0;
  --border: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0284c7;
  --accent-ink: #ffffff;
  --ok: #059669;
  --ok-bg: rgba(5,150,105,.10);
  --ok-border: rgba(5,150,105,.45);
  --warn: #b45309;
  --danger: #dc2626;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

header {
  position: sticky; top: 0; z-index: 30;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 14px 24px;
  display: flex; flex-wrap: wrap; align-items: center; gap: 14px; justify-content: space-between;
}
.brand { display: flex; align-items: center; gap: 12px; }
.badge-ch {
  background: #dc2626; color: #fff; font-weight: 800; font-size: 13px;
  width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center; flex-shrink: 0;
}
.brand h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
.brand small { color: var(--muted); font-size: 12.5px; display: block; }
.header-right { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }

.subbar {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 10px 24px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
}
.ds-selector { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.ds-selector label { font-size: 12px; font-weight: 600; color: var(--muted); }
.ds-selector select, .btn-outline {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 11px; border-radius: 9px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.btn-outline:hover, .ds-selector select:hover { border-color: var(--accent); }
.tabs { display: flex; gap: 6px; flex-wrap: wrap; }
.tab-btn {
  background: var(--surface2); color: var(--muted); border: 1px solid var(--border);
  padding: 7px 14px; border-radius: 999px; font-size: 12.5px; font-weight: 700; cursor: pointer;
  transition: all .15s;
}
.tab-btn:hover { color: var(--text); border-color: var(--accent); }
.tab-btn.active { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.print-meta { display: none; font-size: 12px; color: var(--muted); padding: 6px 24px; border-bottom: 1px solid var(--border); }

main { max-width: 1360px; margin: 0 auto; padding: 20px 24px 64px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

.hero-card {
  background: linear-gradient(135deg, rgba(56,189,248,.12), rgba(16,185,129,.06));
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: var(--radius); padding: 18px 22px; margin-bottom: 18px;
}
.hero-eyebrow { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--accent); margin-bottom: 4px; }
.hero-text { font-size: 15.5px; margin: 0; line-height: 1.55; }
.hero-sub { font-size: 12.5px; color: var(--muted); margin-top: 6px; }

.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
  gap: 14px; margin-bottom: 20px;
}
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; border-top: 3px solid var(--accent);
}
.kpi.clickable { cursor: pointer; transition: transform .12s, border-color .15s; }
.kpi.clickable:hover { transform: translateY(-2px); border-color: var(--accent); }
.kpi.ok { border-top-color: var(--ok); }
.kpi.warn { border-top-color: var(--warn); }
.kpi.danger { border-top-color: var(--danger); }
.kpi .label { font-size: 12px; font-weight: 600; color: var(--muted); }
.kpi .val { font-size: 26px; font-weight: 800; margin-top: 4px; font-variant-numeric: tabular-nums; display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.kpi .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
.delta-pill { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; font-variant-numeric: tabular-nums; }

.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr)); gap: 16px; margin-bottom: 20px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 16px; margin-bottom: 20px; }
.seg6-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(360px, 100%), 1fr)); gap: 12px; }
.seg6-tile {
  background: var(--surface2); border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 10px; padding: 12px 14px; cursor: pointer; transition: transform .12s, border-color .15s;
}
.seg6-tile:hover { transform: translateY(-1px); border-color: var(--accent); }
.seg6-meta { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 4px; font-variant-numeric: tabular-nums; }
.seg6-title { font-weight: 700; font-size: 13.5px; display: flex; align-items: center; gap: 7px; }
.seg6-desc { font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }
.seg6-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-top: 7px; font-size: 11px; color: var(--muted); }
.sec-tag {
  display: inline-block; margin-top: 3px; font-size: 10px; color: var(--muted);
  background: var(--stat-bg); border: 1px solid var(--border); padding: 1px 6px; border-radius: 999px;
}
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 18px 20px; margin-bottom: 20px;
}
.grid-3 .card, .grid-2 .card { margin-bottom: 0; }
.card-head {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
  margin-bottom: 14px; flex-wrap: wrap;
}
.card h2 { margin: 0; font-size: 16px; font-weight: 700; }
.card .hint { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
.shift-tag {
  font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
  background: var(--surface2); border: 1px solid var(--border); color: var(--accent);
}

.bar-row {
  margin-bottom: 12px; padding: 6px 8px; border-radius: 8px; cursor: pointer;
  transition: background .12s;
}
.bar-row:hover { background: var(--surface2); }
.bar-meta {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 13px; margin-bottom: 3px; font-variant-numeric: tabular-nums;
}
.bar-meta .seg-name { font-weight: 600; display: flex; align-items: center; gap: 7px; }
.bar-desc { font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.bar-track { position: relative; height: 10px; background: var(--surface2); border-radius: 999px; overflow: visible; }
.bar-fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
.bar-ref-tick { position: absolute; top: -3px; width: 2px; height: 16px; background: var(--text); border-radius: 1px; pointer-events: none; }

.strip-row {
  display: grid; grid-template-columns: 205px 1fr 110px; gap: 12px; align-items: center;
  padding: 6px 10px; border-radius: 9px; cursor: pointer; border: 1px solid transparent;
  margin-bottom: 5px; font-size: 12.5px;
}
.strip-row:hover { background: var(--surface2); }
.strip-row.active { border-color: var(--accent); background: var(--surface2); font-weight: 700; }
.strip-row .sname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.strip-bar { display: flex; height: 20px; border-radius: 6px; overflow: hidden; background: var(--stat-bg); }
.strip-seg { height: 100%; transition: width .25s; }
.strip-jsd { text-align: right; font-size: 11.5px; color: var(--muted); white-space: nowrap; }

.alluvial-kpis { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }
.akpi {
  flex: 1; min-width: 240px; background: var(--stat-bg); border: 1px solid var(--border);
  border-radius: 10px; padding: 12px 14px; font-size: 12.5px; cursor: pointer;
}
.akpi:hover { border-color: var(--accent); }
.akpi strong { display: block; font-size: 15.5px; margin-top: 3px; font-variant-numeric: tabular-nums; }
.alluvial-svg { width: 100%; max-width: 680px; height: auto; display: block; margin: 0 auto; }
.alluvial-ribbon { cursor: pointer; transition: opacity .15s; }
.alluvial-ribbon:hover { opacity: 0.95 !important; }

.preset-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.preset-btn {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.preset-btn:hover { border-color: var(--accent); }
.preset-btn.active { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }

.profile-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 14px; }
.pcard {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 11px;
  padding: 15px 16px; border-top: 3px solid var(--accent); cursor: pointer;
  transition: transform .12s, border-color .15s;
}
.pcard:hover { transform: translateY(-2px); border-color: var(--accent); }
.pcard h3 { margin: 0 0 5px; font-size: 14px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.pcard p { margin: 0 0 10px; font-size: 12px; color: var(--muted); min-height: 36px; }
.action-pill {
  display: inline-block; font-size: 11.5px; font-weight: 600; padding: 3px 9px; border-radius: 6px;
  background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); margin-bottom: 10px;
}
.pstats { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; font-size: 11.5px; }
.pstats div { background: var(--stat-bg); padding: 6px 8px; border-radius: 7px; }
.pstats span { display: block; color: var(--muted); font-size: 11px; }
.pstats strong { font-size: 13px; font-variant-numeric: tabular-nums; }

.trust-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 18px; font-size: 12px; }
.trust-chip {
  background: var(--surface); border: 1px solid var(--border); border-radius: 999px;
  padding: 5px 12px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px;
  font-variant-numeric: tabular-nums;
}
.trust-chip strong { color: var(--text); }
.trust-chip.verified { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); font-weight: 600; }

.pca-wrap { position: relative; width: 100%; }
#pcaCanvas {
  width: 100%; height: 420px; background: var(--canvas-bg); border: 1px solid var(--border);
  border-radius: 10px; display: block; cursor: crosshair;
}
.tooltip {
  position: absolute; pointer-events: none; display: none; z-index: 20;
  background: var(--surface); border: 1px solid var(--accent); border-radius: 8px;
  padding: 10px 12px; font-size: 12px; max-width: 330px; box-shadow: 0 10px 25px rgba(0,0,0,.35);
}
.legend { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.leg-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; font-size: 11.5px;
  border-radius: 999px; background: var(--surface2); border: 1px solid var(--border);
  cursor: pointer; user-select: none;
}
.leg-chip.dim { opacity: 0.35; }
.toggle-group { display: inline-flex; gap: 3px; background: var(--surface2); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }
.tbtn {
  background: transparent; border: none; color: var(--muted); padding: 5px 10px;
  border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.tbtn.active { background: var(--accent); color: var(--accent-ink); }

.hm-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { padding: 7px 8px; text-align: left; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; background: var(--surface2); }
th.sortable { cursor: pointer; user-select: none; }
th.sortable:hover { color: var(--accent); }
tr:hover td { background: rgba(56,189,248,.06); }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.hm-cell { text-align: center; font-weight: 700; border-radius: 5px; font-variant-numeric: tabular-nums; cursor: pointer; min-width: 68px; }
.hm-cell:hover { outline: 2px solid var(--accent); outline-offset: -2px; }

.audit-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 11.5px; margin-top: 8px; }
.audit-grid div { background: var(--stat-bg); padding: 7px 9px; border-radius: 7px; border: 1px solid var(--border); }
.audit-grid span { display: block; color: var(--muted); font-size: 11px; }
.audit-grid strong { font-size: 13px; font-variant-numeric: tabular-nums; }

.weights-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 12px; }
.wblock { background: var(--surface2); border-radius: 10px; padding: 12px; border: 1px solid var(--border); }
.wblock-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.wblock h4 { margin: 0; font-size: 11.5px; text-transform: uppercase; letter-spacing: .05em; color: var(--accent); }
.wcos { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
.wrow { display: flex; align-items: center; gap: 7px; font-size: 11px; margin-bottom: 5px; }
.wrow .wname { width: 125px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.wrow .wtrack { position: relative; flex: 1; height: 7px; background: var(--stat-bg); border-radius: 4px; overflow: visible; }
.wrow .wfill { height: 100%; border-radius: 4px; }
.wrow .wref { position: absolute; top: -2px; width: 2px; height: 11px; background: var(--text); }
.wrow .wval { width: auto; min-width: 78px; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 11px; white-space: nowrap; }

.pill { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
.filter-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; align-items: center; }
.filter-bar input, .filter-bar select {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 10px; border-radius: 8px; font-size: 12px;
}
.active-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; align-items: center; min-height: 24px; }
.fchip {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  background: rgba(56,189,248,.16); color: var(--accent); border: 1px solid var(--accent);
  font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.sampled-banner {
  display: none; margin-bottom: 10px; padding: 8px 12px; border-radius: 8px;
  background: rgba(245,158,11,.14); border: 1px solid rgba(245,158,11,.45);
  color: var(--warn); font-size: 12px; font-weight: 600;
}
.pager { display: flex; justify-content: center; align-items: center; gap: 10px; margin-top: 10px; font-size: 12px; color: var(--muted); }
.table-scroll { max-height: 520px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; }
.dropped-box { margin-top: 10px; font-size: 12px; color: var(--muted); }
.dropped-box code { background: var(--stat-bg); padding: 2px 6px; border-radius: 5px; color: var(--warn); border: 1px solid var(--border); }

@media (max-width: 768px) {
  header { position: static; padding: 12px 14px; }
  .subbar { padding: 10px 14px; }
  main { padding: 14px 12px 44px; }
  .strip-row { grid-template-columns: 1fr auto; grid-template-rows: auto auto; gap: 5px 8px; }
  .strip-row .sname { grid-column: 1; grid-row: 1; white-space: normal; }
  .strip-row .strip-jsd { grid-column: 2; grid-row: 1; }
  .strip-row .strip-bar { grid-column: 1 / -1; grid-row: 2; }
  .audit-grid { grid-template-columns: repeat(2, 1fr); }
}

@media print {
  header { position: static; }
  .subbar, .header-right, .toggle-group, .filter-bar, .preset-row, .active-chips, .pager { display: none !important; }
  .print-meta { display: block !important; }
  .tab-panel { display: block !important; }
  .card { break-inside: avoid; box-shadow: none; }
  #explorerCard { break-inside: auto; }
  .table-scroll { max-height: none; overflow: visible; }
  thead { display: table-header-group; }
  tr { break-inside: avoid; }
}
__LIVE_CSS__
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="badge-ch">CH</div>
    <div>
      <h1>__TITLE__</h1>
      <small>6 Customer Segments · Payment Health, Spending Habits &amp; Early Risk Warnings</small>
    </div>
  </div>
  <div class="header-right">
    <button class="btn-outline" id="authUserBtn" type="button" hidden>Sign In</button>
    <button class="btn-outline" id="themeBtn" title="Switch light / dark theme">Light Mode</button>
    <button class="btn-outline" id="printBtn">Print / PDF Report</button>
  </div>
</header>

<div class="subbar">
  <div class="tabs" role="tablist">
    __LIVE_TAB_BTN__
    <button class="tab-btn active" id="tab-overview" data-tab="overview">Overview</button>
    <button class="tab-btn" id="tab-customers" data-tab="customers">Customer Lookup</button>
    <button class="tab-btn" id="tab-technical" data-tab="technical">Technical Proof</button>
  </div>
  <div class="ds-selector">
    <label for="dsSelect">Dataset:</label>
    <select id="dsSelect"></select>
    <span id="compareWrap" style="display:none;align-items:center;gap:6px">
      <label for="refSelect">Compare vs:</label>
      <select id="refSelect"></select>
    </span>
  </div>
</div>
<div class="print-meta" id="printMeta"></div>

<main>
  <!-- ==================== TAB 1: PLAIN-ENGLISH OVERVIEW ==================== -->
  <div class="tab-panel active" id="panel-overview">
    <section class="hero-card" id="heroTakeaway"></section>

    <section class="kpi-grid" id="kpiGrid"></section>

    <section class="card" id="customerSegmentsCard">
      <div class="card-head">
        <div>
          <h2>Customer Segmentation (6 Core Segments)</h2>
          <div class="hint">Primary customer groups derived from transaction types, spend intensity, activity trends, and repayment behavior — click any segment to inspect accounts</div>
        </div>
        <span class="shift-tag" id="seg6ShiftTag" style="display:none"></span>
      </div>
      <div class="seg6-grid" id="seg6Grid"></div>
    </section>

    <section class="grid-3" id="axesGrid"></section>

    <section class="card" id="shiftStripSection" style="display:none">
      <div class="card-head">
        <div>
          <h2>How Customer Groups Change Across Datasets</h2>
          <div class="hint">Click any row to switch datasets and see how customer segments, payment risk, spending habits, and trends shift</div>
        </div>
        <div class="toggle-group" id="stripAxisToggle">
          <button class="tbtn active" data-axis="customer_segment">Customer Segment</button>
          <button class="tbtn" data-axis="payment_class">How They Pay</button>
          <button class="tbtn" data-axis="spend_persona">How They Spend</button>
          <button class="tbtn" data-axis="trajectory_class">Trend</button>
        </div>
      </div>
      <div id="shiftStripBox"></div>
      <div class="legend" id="stripLegend"></div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Contract vs Real Payment Behavior</h2>
          <div class="hint">A customer's contract (Full Pay vs Minimum Pay) often differs from how they actually pay — click any flow to see those accounts</div>
        </div>
        <div class="toggle-group" id="alluvialModeToggle">
          <button class="tbtn active" data-mode="count">By Customers</button>
          <button class="tbtn" data-mode="spend">By Monthly Spend</button>
        </div>
      </div>
      <div class="alluvial-kpis" id="alluvialKpis"></div>
      <div id="alluvialBox"></div>
    </section>
  </div>

  <!-- ==================== TAB 2: CUSTOMER LOOKUP & ACTIONS ==================== -->
  <div class="tab-panel" id="panel-customers">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Customer Groups &amp; Recommended Actions</h2>
          <div class="hint">Click any group card to filter the customer list below</div>
        </div>
        <div class="toggle-group" id="profileAxisToggle">
          <button class="tbtn active" data-axis="customer_segment">Customer Segment</button>
          <button class="tbtn" data-axis="payment_class">How They Pay</button>
          <button class="tbtn" data-axis="spend_persona">How They Spend</button>
          <button class="tbtn" data-axis="trajectory_class">Trend</button>
        </div>
      </div>
      <div class="profile-grid" id="profileCards"></div>
    </section>

    <section class="card" id="explorerCard">
      <div class="card-head">
        <div>
          <h2>Customer Watchlist &amp; Lookup</h2>
          <div class="hint" id="explorerCount"></div>
        </div>
        <button class="btn-outline" id="exportCsvBtn">Download CSV</button>
      </div>
      <div class="preset-row" id="presetRow">
        <button class="preset-btn active" data-preset="all">All Customers</button>
        <button class="preset-btn" data-preset="watch">Needs Attention</button>
        <button class="preset-btn" data-preset="hidden">Full-Pay Struggling</button>
        <button class="preset-btn" data-preset="upgrade">Min-Pay Paying Full</button>
        <button class="preset-btn" data-preset="outlier">Unusual Activity</button>
      </div>
      <div class="filter-bar">
        <input id="searchInput" type="search" placeholder="Search account ID or reason..." />
        <select id="fSeg6"><option value="">All Customer Segments</option></select>
        <select id="fPay"><option value="">All Payment Types</option></select>
        <select id="fSp"><option value="">All Spending Habits</option></select>
        <select id="fTr"><option value="">All Trends</option></select>
        <select id="fFp"><option value="">All Contracts</option><option value="FULL">Full-Pay Contract</option><option value="MINP">Min-Pay Contract</option></select>
        <input type="checkbox" id="fOut" style="display:none" />
        <input type="checkbox" id="fWatch" style="display:none" />
        <input type="checkbox" id="fHidden" style="display:none" />
      </div>
      <div class="active-chips" id="activeChips"></div>
      <div class="sampled-banner" id="sampledBanner"></div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Account</th>
              <th>Customer Segment</th>
              <th>How They Pay</th>
              <th>How They Spend</th>
              <th>Trend</th>
              <th class="num sortable" data-sort="spend">Spend/mo &#8597;</th>
              <th class="num sortable" data-sort="limit">Limit &#8597;</th>
              <th class="num sortable" data-sort="util">Used / Paid / Late &#8597;</th>
              <th>Why Classified This Way</th>
            </tr>
          </thead>
          <tbody id="explorerBody"></tbody>
        </table>
      </div>
      <div class="pager" id="explorerPager">
        <button class="btn-outline" id="prevPageBtn" type="button">&larr; Prev</button>
        <span id="pageInfo">Page 1 of 1</span>
        <button class="btn-outline" id="nextPageBtn" type="button">Next &rarr;</button>
      </div>
    </section>
  </div>

  <!-- ==================== TAB 3: TECHNICAL PROOF & MODEL DETAILS ==================== -->
  <div class="tab-panel" id="panel-technical">
    <div class="trust-strip" id="trustStrip"></div>

    <section class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2>2D Behavioral Cluster Map (PCA + 68% Ellipses)</h2>
            <div class="hint" id="pcaHint">Each dot is one account · Closer dots behave more alike · Click a dot to inspect it</div>
          </div>
          <div class="toggle-group" id="pcaColorToggle">
            <button class="tbtn active" data-axis="seg6">6 Segments</button>
            <button class="tbtn" data-axis="sp">Spend</button>
            <button class="tbtn" data-axis="pay">Payment</button>
            <button class="tbtn" data-axis="tr">Trend</button>
            <button class="tbtn" data-axis="out">Outliers</button>
          </div>
        </div>
        <div class="pca-wrap">
          <canvas id="pcaCanvas"></canvas>
          <div class="tooltip" id="pcaTip"></div>
        </div>
        <div class="legend" id="pcaLegend"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Payment &times; Spend Overlap Matrix</h2>
            <div class="hint">Click any cell to view those exact customers</div>
          </div>
          <div class="toggle-group" id="hmModeToggle">
            <button class="tbtn active" data-mode="count">Count</button>
            <button class="tbtn" data-mode="lift">Risk Lift</button>
            <button class="tbtn" data-mode="spend">CHF/mo</button>
          </div>
        </div>
        <div class="hm-wrap" id="heatmapBox"></div>
        <div style="margin-top:14px">
          <h2 style="font-size:14px;margin-bottom:6px">Automatic Data Health &amp; Unit Audit</h2>
          <div class="audit-grid" id="auditBox"></div>
          <div class="dropped-box" id="droppedBox"></div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Self-Adapting Feature Weights (Per-Dataset L2 Balance)</h2>
          <div class="hint">Weights automatically adapt to each dataset: constant/missing columns drop to zero and remaining signals rebalance (L2 unit norm per block)</div>
        </div>
      </div>
      <div class="weights-grid" id="weightsGrid"></div>
      <div class="hm-wrap" id="weightMatrixBox" style="margin-top:14px"></div>
    </section>

    <section class="card" id="benchmarkSection" style="display:none">
      <div class="card-head">
        <div>
          <h2>Blind 5-World Stress-Test &amp; Robustness Guarantees</h2>
          <div class="hint">Tested blind across 5 unseen synthetic shift regimes (recession, FX inflation, dirty noise, abrupt drift)</div>
        </div>
      </div>
      <div id="invarianceGauges" style="margin-bottom:14px"></div>
      <div id="benchmarkDotPlot" style="margin-bottom:14px"></div>
      <div class="hm-wrap"><table id="benchmarkTable"></table></div>
    </section>
  </div>
__LIVE_PANEL_HTML__
</main>

<script>
const DATA = __PAYLOAD_JSON__;

const DARK_COLORS = {
  HIGH_VALUE_HIGH_ENGAGEMENT: "#34d399",
  FREQUENT_SHOPPERS: "#2dd4bf",
  TRAVEL_ORIENTED: "#c4b5fd",
  DINING_EVERYDAY: "#38bdf8",
  DECLINING_ACTIVITY: "#fbbf24",
  REVOLVER: "#f87171",
  TRANSACTOR: "#34d399",
  CONVENIENCE_REVOLVER: "#38bdf8",
  CHRONIC_REVOLVER: "#fbbf24",
  CASH_GAMBLING_STRESS: "#fb923c",
  DELINQUENT_DISTRESSED: "#f87171",
  EVERYDAY_DOMESTIC: "#38bdf8",
  AFFLUENT_TRAVEL_FX: "#c4b5fd",
  DIGITAL_ECOM: "#2dd4bf",
  COMMERCIAL_BUSINESS: "#fbbf24",
  LOW_ACTIVITY_DORMANT: "#94a3b8",
  STABLE: "#34d399",
  GROWING: "#38bdf8",
  SILENT_ATTRITION: "#fbbf24",
  EMERGING_STRESS: "#f87171",
  OUTLIER: "#fb7185",
  INLIER: "#475569"
};
const LIGHT_COLORS = {
  HIGH_VALUE_HIGH_ENGAGEMENT: "#059669",
  FREQUENT_SHOPPERS: "#0d9488",
  TRAVEL_ORIENTED: "#7c3aed",
  DINING_EVERYDAY: "#0284c7",
  DECLINING_ACTIVITY: "#d97706",
  REVOLVER: "#dc2626",
  TRANSACTOR: "#059669",
  CONVENIENCE_REVOLVER: "#0284c7",
  CHRONIC_REVOLVER: "#d97706",
  CASH_GAMBLING_STRESS: "#ea580c",
  DELINQUENT_DISTRESSED: "#dc2626",
  EVERYDAY_DOMESTIC: "#0284c7",
  AFFLUENT_TRAVEL_FX: "#7c3aed",
  DIGITAL_ECOM: "#0d9488",
  COMMERCIAL_BUSINESS: "#b45309",
  LOW_ACTIVITY_DORMANT: "#475569",
  STABLE: "#059669",
  GROWING: "#0284c7",
  SILENT_ATTRITION: "#d97706",
  EMERGING_STRESS: "#dc2626",
  OUTLIER: "#e11d48",
  INLIER: "#94a3b8"
};

let activeTab = "overview";
let currentDs = DATA.datasetOrder[0];
let refDs = DATA.datasetOrder.length > 1 ? DATA.datasetOrder[0] : "";
let stripAxis = "customer_segment";
let pcaAxis = "seg6";
let pcaHighlight = null;
let selectedAccountId = null;
let alluvialMode = "count";
let hmMode = "count";
let profileAxis = "customer_segment";
let sortCol = "risk";
let sortDir = -1;
const PAGE_SIZE = 100;
let currentPage = 1;
let plottedPoints = [];
let lastFiltered = [];

const isLight = () => document.documentElement.getAttribute("data-theme") === "light";
const colOf = k => (isLight() ? LIGHT_COLORS[k] : DARK_COLORS[k]) || "#94a3b8";
const lbl = k => (DATA.labels && DATA.labels[k]) || k;
const fmtPct = x => (x * 100).toFixed(1) + "%";
const fmtChf = x => "CHF " + Number(x).toLocaleString("en-CH", {maximumFractionDigits: 0});
const esc = s => String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const isWatch = a => a.tr === "EMERGING_STRESS" || a.tr === "SILENT_ATTRITION" || a.pay === "DELINQUENT_DISTRESSED";
const STRESS_PAY = new Set(["CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"]);
const isHiddenRisk = a => a.fp === "FULL" && STRESS_PAY.has(a.pay);
const niceFeat = f => String(f).replace(/_/g, " ").replace(/\bmcc\b/g, "MCC").replace(/\bfx\b/g, "FX").replace(/\bdcc\b/g, "DCC").replace(/\btxn\b/g, "").replace(/\s+/g, " ").trim();

function shiftWord(jsd) {
  if (jsd < 0.03) return "Very similar";
  if (jsd < 0.14) return "Small shift";
  if (jsd < 0.28) return "Moderate shift";
  return "Major shift";
}

function badge(code, conf) {
  const c = colOf(code);
  const pct = conf !== undefined ? ` · ${(conf*100).toFixed(0)}%` : "";
  return `<span class="pill" title="${esc(code)} (${esc(DATA.descriptions[code] || "")})" style="background:${c}22;color:${c};border:1px solid ${c}55">${esc(lbl(code))}${pct}</span>`;
}

function dsTotalAccounts(ds) { return ds.total_accounts || ds.accounts.length; }

function shareMap(ds, axis) {
  const m = {};
  const n = Math.max(1, dsTotalAccounts(ds));
  (DATA.axes[axis] || []).forEach(k => { m[k] = 0; });
  ds.profiles.filter(p => p.axis === axis).forEach(p => { m[p.segment] = p.count / n; });
  return m;
}

function calcJSD(pMap, qMap, keys) {
  let jsd = 0;
  for (const k of keys) {
    const p = pMap[k] || 0, q = qMap[k] || 0, m = 0.5 * (p + q);
    if (p > 0) jsd += 0.5 * p * Math.log2(p / m);
    if (q > 0) jsd += 0.5 * q * Math.log2(q / m);
  }
  return Math.max(0, Math.min(1, jsd));
}

const VALID_TABS = ["live", "tasks", "inspector", "overview", "customers", "technical"];

function readTabFromUrl() {
  try {
    const hash = (location.hash || "").replace(/^#\/?/, "").trim().toLowerCase();
    if (VALID_TABS.includes(hash)) return hash;
    const qp = new URLSearchParams(location.search).get("tab");
    const qNorm = qp ? qp.trim().toLowerCase() : "";
    if (VALID_TABS.includes(qNorm)) return qNorm;
  } catch (_) {}
  return null;
}

function syncTabUrl(name, replace = false) {
  try {
    const targetHash = "#" + name;
    const params = new URLSearchParams(location.search);
    const hadTabParam = params.has("tab");
    if (hadTabParam) params.delete("tab");
    const qs = params.toString();
    const nextUrl = location.pathname + (qs ? "?" + qs : "") + targetHash;
    if (location.hash !== targetHash || hadTabParam) {
      if (replace && history.replaceState) history.replaceState(null, "", nextUrl);
      else if (history.pushState) history.pushState(null, "", nextUrl);
      else location.hash = targetHash;
    }
  } catch (_) {}
}

function setTab(name, { updateUrl = true, replaceUrl = false, fromUser = false } = {}) {
  let target = VALID_TABS.includes(name) ? name : "overview";
  const targetBtn = document.getElementById("tab-" + target);
  if (["live", "tasks", "inspector"].includes(target) && (!targetBtn || targetBtn.hidden)) {
    target = "overview";
  }
  if (fromUser) window.__userPickedTab = true;
  activeTab = target;
  document.querySelectorAll(".tab-btn").forEach(b => {
    const on = b.dataset.tab === target;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + target));
  const dsSelWrap = document.querySelector(".ds-selector");
  if (dsSelWrap) {
    dsSelWrap.style.display = ["live", "tasks", "inspector"].includes(target) ? "none" : "";
  }
  if (updateUrl) syncTabUrl(target, replaceUrl);
  if (target === "technical") requestAnimationFrame(renderPCA);
  if (typeof window.__onLiveTabToggle === "function") window.__onLiveTabToggle(target === "live", target);
}
window.setTab = setTab;

function switchDataset(name) {
  currentDs = name;
  document.getElementById("dsSelect").value = name;
  pcaHighlight = null;
  selectedAccountId = null;
  document.getElementById("searchInput").value = "";
  currentPage = 1;
  renderAll();
}

function applyFilter(patch, {jumpToCustomers = true} = {}) {
  if ("seg6" in patch) document.getElementById("fSeg6").value = patch.seg6 || "";
  if ("pay" in patch) document.getElementById("fPay").value = patch.pay || "";
  if ("sp" in patch) document.getElementById("fSp").value = patch.sp || "";
  if ("tr" in patch) document.getElementById("fTr").value = patch.tr || "";
  if ("fp" in patch) document.getElementById("fFp").value = patch.fp || "";
  if ("out" in patch) document.getElementById("fOut").checked = !!patch.out;
  if ("watch" in patch) document.getElementById("fWatch").checked = !!patch.watch;
  if ("hidden" in patch) document.getElementById("fHidden").checked = !!patch.hidden;
  if ("q" in patch) document.getElementById("searchInput").value = patch.q || "";
  currentPage = 1;
  syncPresetButtons();
  renderExplorer();
  if (jumpToCustomers) {
    setTab("customers");
    document.getElementById("explorerCard").scrollIntoView({behavior: "smooth", block: "start"});
  }
}
window.applyFilter = applyFilter;

function clearFilters() {
  selectedAccountId = null;
  applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, q:""}, {jumpToCustomers:false});
  if (activeTab === "technical") renderPCA();
}

function syncPresetButtons() {
  const f6 = document.getElementById("fSeg6").value;
  const fp = document.getElementById("fPay").value;
  const fs = document.getElementById("fSp").value;
  const ft = document.getElementById("fTr").value;
  const fc = document.getElementById("fFp").value;
  const fo = document.getElementById("fOut").checked;
  const fw = document.getElementById("fWatch").checked;
  const fh = document.getElementById("fHidden").checked;
  let active = "";
  if (!f6 && !fp && !fs && !ft && !fc && !fo && !fw && !fh) active = "all";
  else if (fw && !f6 && !fp && !fs && !ft && !fc && !fo && !fh) active = "watch";
  else if (fh && !f6 && !fp && !fs && !ft && !fc && !fo && !fw) active = "hidden";
  else if (fc === "MINP" && fp === "TRANSACTOR" && !f6 && !fs && !ft && !fo && !fw && !fh) active = "upgrade";
  else if (fo && !f6 && !fp && !fs && !ft && !fc && !fw && !fh) active = "outlier";
  document.querySelectorAll("#presetRow .preset-btn").forEach(b => b.classList.toggle("active", b.dataset.preset === active));
}

function initControls() {
  window.__userPickedTab = false;
  window.__requestedInitialTab = readTabFromUrl();
  document.querySelectorAll(".tab-btn").forEach(b => {
    b.onclick = () => setTab(b.dataset.tab, { updateUrl: true, fromUser: true });
  });
  const onUrlNav = () => {
    const liveBtn = document.getElementById("tab-live");
    const fallback = (liveBtn && !liveBtn.hidden) ? "live" : "overview";
    setTab(readTabFromUrl() || fallback, { updateUrl: false });
  };
  window.addEventListener("hashchange", onUrlNav);
  window.addEventListener("popstate", onUrlNav);
  if (window.__requestedInitialTab && window.__requestedInitialTab !== "live") {
    setTab(window.__requestedInitialTab, { updateUrl: true, replaceUrl: true });
  }

  const dsSel = document.getElementById("dsSelect");
  dsSel.innerHTML = DATA.datasetOrder.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  dsSel.value = currentDs;
  dsSel.onchange = () => switchDataset(dsSel.value);

  if (DATA.datasetOrder.length > 1) {
    document.getElementById("compareWrap").style.display = "inline-flex";
    const rs = document.getElementById("refSelect");
    rs.innerHTML = `<option value="">None</option>` + DATA.datasetOrder.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
    rs.value = refDs;
    rs.onchange = () => { refDs = rs.value; renderAll(); };
  }

  document.getElementById("themeBtn").onclick = () => {
    const next = isLight() ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    document.getElementById("themeBtn").textContent = next === "light" ? "Dark Mode" : "Light Mode";
    renderAll();
  };
  document.getElementById("printBtn").onclick = () => window.print();

  let prePrintTheme = null;
  window.addEventListener("beforeprint", () => {
    prePrintTheme = document.documentElement.getAttribute("data-theme");
    document.documentElement.setAttribute("data-theme", "light");
    renderAll();
  });
  window.addEventListener("afterprint", () => {
    if (prePrintTheme) document.documentElement.setAttribute("data-theme", prePrintTheme);
    renderAll();
  });

  document.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if ((e.key === "Enter" || e.key === " ") && e.target.getAttribute("role") === "button") {
      e.preventDefault(); e.target.click(); return;
    }
    const n = parseInt(e.key, 10);
    if (n >= 1 && n <= DATA.datasetOrder.length) switchDataset(DATA.datasetOrder[n - 1]);
  });

  document.querySelectorAll("#presetRow .preset-btn").forEach(btn => {
    btn.onclick = () => {
      const p = btn.dataset.preset;
      if (p === "all") applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, q:""}, {jumpToCustomers:false});
      else if (p === "watch") applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:true, hidden:false}, {jumpToCustomers:false});
      else if (p === "hidden") applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:true}, {jumpToCustomers:false});
      else if (p === "upgrade") applyFilter({seg6:"", pay:"TRANSACTOR", sp:"", tr:"", fp:"MINP", out:false, watch:false, hidden:false}, {jumpToCustomers:false});
      else if (p === "outlier") applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:true, watch:false, hidden:false}, {jumpToCustomers:false});
    };
  });

  const fillSel = (id, vals) => {
    const s = document.getElementById(id);
    vals.forEach(v => { const o = document.createElement("option"); o.value = v; o.textContent = lbl(v); s.appendChild(o); });
    s.onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  };
  fillSel("fSeg6", DATA.axes.customer_segment);
  fillSel("fPay", DATA.axes.payment_class);
  fillSel("fSp", DATA.axes.spend_persona);
  fillSel("fTr", DATA.axes.trajectory_class);
  document.getElementById("fFp").onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  document.getElementById("searchInput").oninput = () => { currentPage = 1; renderExplorer(); };

  document.querySelectorAll("th.sortable").forEach(th => {
    th.onclick = () => {
      const col = th.dataset.sort;
      if (sortCol === col) sortDir *= -1; else { sortCol = col; sortDir = -1; }
      currentPage = 1;
      renderExplorer();
    };
  });

  document.getElementById("exportCsvBtn").onclick = exportFilteredCsv;
  document.getElementById("prevPageBtn").onclick = () => { if (currentPage > 1) { currentPage--; renderExplorer(); } };
  document.getElementById("nextPageBtn").onclick = () => {
    const totalPages = Math.max(1, Math.ceil(lastFiltered.length / PAGE_SIZE));
    if (currentPage < totalPages) { currentPage++; renderExplorer(); }
  };

  const bindToggle = (id, cb) => {
    document.querySelectorAll(`#${id} .tbtn`).forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll(`#${id} .tbtn`).forEach(x => x.classList.remove("active"));
        btn.classList.add("active");
        cb(btn);
      };
    });
  };
  bindToggle("stripAxisToggle", b => { stripAxis = b.dataset.axis; renderShiftStrip(); });
  bindToggle("pcaColorToggle", b => { pcaAxis = b.dataset.axis; pcaHighlight = null; renderPCA(); });
  bindToggle("alluvialModeToggle", b => { alluvialMode = b.dataset.mode; renderAlluvial(DATA.datasets[currentDs]); });
  bindToggle("hmModeToggle", b => { hmMode = b.dataset.mode; renderHeatmap(DATA.datasets[currentDs]); });
  bindToggle("profileAxisToggle", b => { profileAxis = b.dataset.axis; renderProfiles(); });

  let rTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(rTimer);
    rTimer = setTimeout(() => { if (activeTab === "technical") renderPCA(); }, 120);
  });

  renderBenchmark();
}

function renderHeroAndKPIs(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const n = Math.max(1, dsTotalAccounts(ds));
  const p = ds.portfolio;
  const meanSpend = p.total_spend / n;
  const fullPct = ((p.full_payer_count / n) * 100).toFixed(0);
  const watchPct = ((p.watch_count / n) * 100).toFixed(0);
  const riskSpendPct = (p.risk_spend / Math.max(1, p.total_spend)) * 100;

  const segProfs = ds.profiles.filter(pr => pr.axis === "customer_segment").slice().sort((a, b) => b.count - a.count);
  const topSeg = segProfs[0] ? `${lbl(segProfs[0].segment)} (${segProfs[0].share_pct}%)` : "—";
  const revProf = segProfs.find(pr => pr.segment === "REVOLVER");
  const decProf = segProfs.find(pr => pr.segment === "DECLINING_ACTIVITY");
  const segSummary = ` Largest segment: <strong>${esc(topSeg)}</strong>` +
    (revProf ? `, with <strong>${revProf.count} Revolvers (${revProf.share_pct}%)</strong>` : "") +
    (decProf ? ` and <strong>${decProf.count} Declining Activity (${decProf.share_pct}%)</strong>.` : ".");

  // Auto-generated plain-English takeaway sentence
  let compareSentence = "";
  if (ref) {
    const curSeg = shareMap(ds, "customer_segment");
    const refSeg = shareMap(ref, "customer_segment");
    let bigSeg = "", bigDelta = 0;
    DATA.axes.customer_segment.forEach(k => {
      const d = ((curSeg[k] || 0) - (refSeg[k] || 0)) * 100;
      if (Math.abs(d) > Math.abs(bigDelta)) { bigDelta = d; bigSeg = k; }
    });
    const jsd = calcJSD(curSeg, refSeg, DATA.axes.customer_segment);
    compareSentence = ` Compared to <strong>${esc(refDs)}</strong>, customer segments show a <strong>${shiftWord(jsd).toLowerCase()}</strong>` +
      (Math.abs(bigDelta) >= 2 ? ` (biggest change: <strong>${esc(lbl(bigSeg))} ${bigDelta>0?"+":""}${bigDelta.toFixed(0)}pp</strong>).` : ".");
  }

  document.getElementById("heroTakeaway").innerHTML = `
    <div class="hero-eyebrow">${esc(ds.name)} · Plain-English Summary</div>
    <p class="hero-text">
      Across <strong>${n.toLocaleString()} accounts</strong> (${fmtChf(p.total_spend)}/mo total spend),
      <strong>${fullPct}% pay in full</strong>, while <strong>${p.watch_count} accounts (${watchPct}%)</strong> need attention
      for dropping spend or payment stress (<strong>${fmtChf(p.risk_spend)}/mo</strong> at risk).${segSummary}
      <strong>${p.hidden_risk_count} accounts</strong> on a Full-Pay contract are already showing payment stress, and
      <strong>${p.silent_good_count}</strong> on a Min-Pay contract consistently pay in full.${compareSentence}
    </p>
    <div class="hero-sub">${esc(ds.description || "")}</div>`;

  let spendDelta = "", fullDelta = "", watchDelta = "";
  if (ref) {
    const rn = Math.max(1, dsTotalAccounts(ref));
    const rp = ref.portfolio;
    const dMean = ((meanSpend - (rp.total_spend / rn)) / Math.max(1, rp.total_spend / rn)) * 100;
    spendDelta = `<span class="delta-pill" style="background:var(--surface2);color:var(--accent)">${dMean>=0?"+":""}${dMean.toFixed(0)}%</span>`;
    const dFull = ((p.full_payer_count / n) - (rp.full_payer_count / rn)) * 100;
    fullDelta = `<span class="delta-pill" style="background:${dFull<-2?'#ef444422':'#10b98122'};color:${dFull<-2?'var(--danger)':'var(--ok)'}">${dFull>=0?"+":""}${dFull.toFixed(0)}pp</span>`;
    const dWatch = ((p.watch_count / n) - (rp.watch_count / rn)) * 100;
    watchDelta = `<span class="delta-pill" style="background:${dWatch>2?'#ef444422':'#10b98122'};color:${dWatch>2?'var(--danger)':'var(--ok)'}">${dWatch>=0?"+":""}${dWatch.toFixed(0)}pp</span>`;
  }

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi">
      <div class="label">Average Monthly Spend</div>
      <div class="val">${fmtChf(meanSpend)} ${spendDelta}</div>
      <div class="sub">Total ${fmtChf(p.total_spend)}/mo across ${n.toLocaleString()} customers</div>
    </div>
    <div class="kpi ok clickable" id="kpiHealthy" role="button" tabindex="0">
      <div class="label">Paying in Full (Healthy)</div>
      <div class="val">${fullPct}% ${fullDelta}</div>
      <div class="sub">${p.full_payer_count.toLocaleString()} customers · Click to view</div>
    </div>
    <div class="kpi danger clickable" id="kpiWatch" role="button" tabindex="0">
      <div class="label">Needs Attention (Risk &amp; Churn)</div>
      <div class="val">${p.watch_count.toLocaleString()} (${watchPct}%) ${watchDelta}</div>
      <div class="sub">${fmtChf(p.risk_spend)}/mo (${riskSpendPct.toFixed(1)}% of spend) · Click to view</div>
    </div>
    <div class="kpi warn clickable" id="kpiMismatch" role="button" tabindex="0">
      <div class="label">Contract vs Behavior Mismatch</div>
      <div class="val">${p.hidden_risk_count} risk · ${p.silent_good_count} upgrade</div>
      <div class="sub">${fmtChf(p.hidden_risk_limit)} limit on stressed Full-Pay · Click to view</div>
    </div>`;

  document.getElementById("kpiHealthy").onclick = () => applyFilter({seg6:"", pay:"TRANSACTOR", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false});
  document.getElementById("kpiWatch").onclick = () => applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:true, hidden:false});
  document.getElementById("kpiMismatch").onclick = () => applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:true});

  // Technical tab trust strip
  const d = ds.diagnostics, q = ds.cluster_quality;
  const minScaleInv = DATA.benchmark
    ? Math.min(DATA.benchmark.scale_invariance_pay, DATA.benchmark.scale_invariance_spend, DATA.benchmark.scale_invariance_traj, DATA.benchmark.scale_invariance_segment ?? 1)
    : 1;
  const invChip = DATA.benchmark
    ? `<span class="trust-chip verified">&#10003; Verified: ${fmtPct(minScaleInv)} Inflation-Invariant · 0% Contract Leakage</span>`
    : "";
  document.getElementById("trustStrip").innerHTML = `
    <span class="trust-chip">Detected Currency Units: <strong>${d.statement_scale === 100 ? "100× Rappen → CHF" : "1× CHF"}</strong></span>
    <span class="trust-chip">Statement Math Exact: <strong>${(d.statement_math_ok_rate*100).toFixed(1)}%</strong></span>
    <span class="trust-chip">6-Seg Silhouette: <strong>${(q.segment_silhouette ?? 0).toFixed(3)}</strong></span>
    <span class="trust-chip">Spend Silhouette: <strong>${q.spend_silhouette.toFixed(3)}</strong></span>
    <span class="trust-chip">2D Map Variance: <strong>${fmtPct(q.pca_explained_variance[0] + q.pca_explained_variance[1])}</strong></span>
    <span class="trust-chip">Unusual Accounts: <strong>${p.outlier_count}</strong></span>
    ${invChip}`;
}

function renderCustomerSegments(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const order = DATA.axes.customer_segment || [];
  const curM = {};
  ds.profiles.filter(p => p.axis === "customer_segment").forEach(p => { curM[p.segment] = p; });
  const refM = {};
  if (ref) ref.profiles.filter(p => p.axis === "customer_segment").forEach(p => { refM[p.segment] = p; });

  const shiftEl = document.getElementById("seg6ShiftTag");
  if (ref) {
    const jsd = calcJSD(shareMap(ds, "customer_segment"), shareMap(ref, "customer_segment"), order);
    shiftEl.style.display = "inline-block";
    shiftEl.title = `Jensen-Shannon Divergence = ${jsd.toFixed(3)} vs ${refDs}`;
    shiftEl.textContent = shiftWord(jsd);
  } else {
    shiftEl.style.display = "none";
  }

  document.getElementById("seg6Grid").innerHTML = order.map(seg => {
    const p = curM[seg] || { count: 0, share_pct: 0, median_cycle_spend_chf: 0 };
    const rp = ref ? (refM[seg] || { share_pct: 0 }) : null;
    const c = colOf(seg);
    let deltaBadge = "", refTick = "";
    if (rp) {
      const dpp = p.share_pct - rp.share_pct;
      const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
      deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp>=0?"+":""}${dpp.toFixed(0)}pp)</span>`;
      refTick = `<div class="bar-ref-tick" style="left:${Math.min(99, rp.share_pct).toFixed(1)}%" title="${esc(refDs)}: ${rp.share_pct}%"></div>`;
    }
    const act = (DATA.actions && DATA.actions[seg]) || "";
    const spendTxt = p.count > 0 ? `Typical: ${fmtChf(p.median_cycle_spend_chf)}/mo` : "No accounts in dataset";
    return `<div class="seg6-tile" data-seg6="${seg}" style="border-left-color:${c}" role="button" tabindex="0">
      <div class="seg6-meta">
        <span class="seg6-title"><span class="dot" style="background:${c}"></span>${esc(lbl(seg))}</span>
        <span><strong>${p.count}</strong> (${p.share_pct}%)${deltaBadge}</span>
      </div>
      <div class="seg6-desc">${esc(DATA.descriptions[seg] || "")}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${p.share_pct}%;background:${c}"></div>${refTick}</div>
      <div class="seg6-foot"><span>${spendTxt}</span><span style="color:var(--ok);font-weight:600">${esc(act)}</span></div>
    </div>`;
  }).join("");

  document.querySelectorAll("#seg6Grid .seg6-tile").forEach(tile => {
    tile.onclick = () => applyFilter({seg6: tile.dataset.seg6, pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false});
  });
}

function renderAxes(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const specs = [
    { key: "payment_class", fkey: "pay", title: "How They Pay", sub: "Actual repayment discipline from statements & history", order: DATA.axes.payment_class },
    { key: "spend_persona", fkey: "sp", title: "How They Spend", sub: "Discovered naturally from merchant categories & channels", order: DATA.axes.spend_persona },
    { key: "trajectory_class", fkey: "tr", title: "Where They're Heading", sub: "Recent months compared against earlier months", order: DATA.axes.trajectory_class }
  ];
  const mapProf = dObj => {
    const out = {};
    dObj.profiles.forEach(p => { out[p.axis] = out[p.axis] || {}; out[p.axis][p.segment] = p; });
    return out;
  };
  const curM = mapProf(ds);
  const refM = ref ? mapProf(ref) : null;

  document.getElementById("axesGrid").innerHTML = specs.map(sp => {
    let shiftHtml = "";
    if (ref) {
      const jsd = calcJSD(shareMap(ds, sp.key), shareMap(ref, sp.key), sp.order);
      shiftHtml = `<span class="shift-tag" title="Jensen-Shannon Divergence = ${jsd.toFixed(3)} vs ${esc(refDs)}">${shiftWord(jsd)}</span>`;
    }
    const rows = sp.order.map(seg => {
      const p = (curM[sp.key] && curM[sp.key][seg]) || { count: 0, share_pct: 0 };
      const rp = refM ? ((refM[sp.key] && refM[sp.key][seg]) || { share_pct: 0 }) : null;
      const c = colOf(seg);
      let deltaBadge = "";
      let refTick = "";
      if (rp) {
        const dpp = p.share_pct - rp.share_pct;
        const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
        deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp>=0?"+":""}${dpp.toFixed(0)}pp)</span>`;
        refTick = `<div class="bar-ref-tick" style="left:${Math.min(99, rp.share_pct).toFixed(1)}%" title="${esc(refDs)}: ${rp.share_pct}%"></div>`;
      }
      return `<div class="bar-row" data-fkey="${sp.fkey}" data-seg="${seg}" role="button" tabindex="0">
        <div class="bar-meta">
          <span class="seg-name"><span class="dot" style="background:${c}"></span>${esc(lbl(seg))}</span>
          <span><strong>${p.count}</strong> (${p.share_pct}%)${deltaBadge}</span>
        </div>
        <div class="bar-desc">${esc(DATA.descriptions[seg] || "")}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${p.share_pct}%;background:${c}"></div>${refTick}</div>
      </div>`;
    }).join("");
    return `<div class="card"><div class="card-head"><div><h2>${sp.title}</h2><div class="hint">${sp.sub}</div></div>${shiftHtml}</div>${rows}</div>`;
  }).join("");

  document.querySelectorAll("#axesGrid .bar-row").forEach(r => {
    r.onclick = () => applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, [r.dataset.fkey]: r.dataset.seg});
  });
}

function renderShiftStrip() {
  if (DATA.datasetOrder.length <= 1) return;
  document.getElementById("shiftStripSection").style.display = "block";
  const keys = DATA.axes[stripAxis];
  const refName = refDs || DATA.datasetOrder[0];
  const refShares = shareMap(DATA.datasets[refName], stripAxis);

  document.getElementById("shiftStripBox").innerHTML = DATA.datasetOrder.map(name => {
    const ds = DATA.datasets[name];
    const sm = shareMap(ds, stripAxis);
    const jsd = calcJSD(sm, refShares, keys);
    const segs = keys.map(k => {
      const pct = (sm[k] || 0) * 100;
      if (pct <= 0.1) return "";
      return `<div class="strip-seg" style="width:${pct.toFixed(2)}%;background:${colOf(k)}" title="${esc(lbl(k))}: ${pct.toFixed(1)}%"></div>`;
    }).join("");
    const refTag = name === refName ? " (baseline)" : "";
    return `<div class="strip-row ${name === currentDs ? 'active' : ''}" data-ds="${esc(name)}" role="button" tabindex="0">
      <span class="sname" title="${esc(ds.description || name)}">${esc(name)}${refTag}</span>
      <div class="strip-bar">${segs}</div>
      <span class="strip-jsd" title="JSD = ${jsd.toFixed(3)}">${name === refName ? "Baseline" : shiftWord(jsd)}</span>
    </div>`;
  }).join("");

  document.querySelectorAll("#shiftStripBox .strip-row").forEach(row => {
    row.onclick = () => switchDataset(row.dataset.ds);
  });

  document.getElementById("stripLegend").innerHTML = keys.map(k =>
    `<span class="leg-chip" style="cursor:default"><span class="dot" style="background:${colOf(k)}"></span>${esc(lbl(k))}</span>`
  ).join("");
}

function renderAlluvial(ds) {
  const contracts = ["FULL", "MINP"];
  const pays = DATA.axes.payment_class;
  const pInfo = ds.portfolio;
  const flows = alluvialMode === "spend" ? ds.alluvial.spend : ds.alluvial.counts;
  const flowCounts = ds.alluvial.counts;
  const totalW = Object.values(flows).reduce((s, v) => s + v, 0);

  document.getElementById("alluvialKpis").innerHTML = `
    <div class="akpi" id="akHidden" style="border-left:4px solid var(--danger)" role="button" tabindex="0">
      <span style="color:var(--danger);font-weight:700">Hidden Risk · On Full-Pay Contract, But Struggling</span>
      <strong>${pInfo.hidden_risk_count} ${pInfo.hidden_risk_count===1?"customer":"customers"} · ${fmtChf(pInfo.hidden_risk_limit)} credit limit</strong>
      <span style="color:var(--muted);font-size:11.5px">Click to see these accounts in Customer Lookup</span>
    </div>
    <div class="akpi" id="akSilent" style="border-left:4px solid var(--ok)" role="button" tabindex="0">
      <span style="color:var(--ok);font-weight:700">Upgrade Opportunity · On Min-Pay Contract, Always Pays Full</span>
      <strong>${pInfo.silent_good_count} ${pInfo.silent_good_count===1?"customer":"customers"} · ${fmtChf(pInfo.silent_good_spend)}/mo spend</strong>
      <span style="color:var(--muted);font-size:11.5px">Click to see these accounts in Customer Lookup</span>
    </div>`;
  document.getElementById("akHidden").onclick = () => applyFilter({seg6:"", fp:"", pay:"", sp:"", tr:"", out:false, watch:false, hidden:true});
  document.getElementById("akSilent").onclick = () => applyFilter({seg6:"", fp:"MINP", pay:"TRANSACTOR", sp:"", tr:"", out:false, watch:false, hidden:false});

  const W = 640, H = 290, leftX = 128, rightX = 365, barW = 14, padY = 16, gap = 10;
  const leftTot = {}, rightTot = {}, leftCnt = {}, rightCnt = {};
  contracts.forEach(c => { leftTot[c] = 0; leftCnt[c] = 0; });
  pays.forEach(p => { rightTot[p] = 0; rightCnt[p] = 0; });
  Object.entries(flows).forEach(([k, v]) => {
    const [c, p] = k.split("|");
    if (leftTot[c] !== undefined) { leftTot[c] += v; leftCnt[c] += (flowCounts[k] || 0); }
    if (rightTot[p] !== undefined) { rightTot[p] += v; rightCnt[p] += (flowCounts[k] || 0); }
  });

  const usableH = H - 2 * padY;
  const layNodes = (keys, totMap) => {
    const active = keys.filter(k => totMap[k] > 0);
    const minH = 12;
    const rawH = active.map(k => Math.max(minH, (totMap[k] / Math.max(1, totalW)) * (usableH - gap * Math.max(0, active.length - 1))));
    const sumH = rawH.reduce((s, v) => s + v, 0) + gap * Math.max(0, active.length - 1);
    const compress = sumH > usableH ? usableH / sumH : 1;
    let y = padY;
    const pos = {};
    active.forEach((k, i) => {
      const h = rawH[i] * compress;
      pos[k] = { y, h, cur: y };
      y += h + gap * compress;
    });
    return { pos };
  };
  const L = layNodes(contracts, leftTot);
  const R = layNodes(pays, rightTot);

  let svg = `<svg class="alluvial-svg" viewBox="0 0 ${W} ${H}">`;
  contracts.forEach(c => {
    pays.forEach(p => {
      const v = flows[c + "|" + p] || 0;
      if (!v || !L.pos[c] || !R.pos[p]) return;
      const lh = Math.max(2, (v / Math.max(1, leftTot[c])) * L.pos[c].h);
      const rh = Math.max(2, (v / Math.max(1, rightTot[p])) * R.pos[p].h);
      const y1 = L.pos[c].cur, y2 = R.pos[p].cur;
      L.pos[c].cur += lh; R.pos[p].cur += rh;
      const x1 = leftX + barW, x2 = rightX, mx = (x1 + x2) / 2;
      let fill = "#64748b", op = 0.22;
      if (c === "FULL" && STRESS_PAY.has(p)) { fill = colOf(p); op = 0.80; }
      else if (c === "MINP" && p === "TRANSACTOR") { fill = colOf("TRANSACTOR"); op = 0.72; }
      const d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2} L${x2},${y2+rh} C${mx},${y2+rh} ${mx},${y1+lh} ${x1},${y1+lh} Z`;
      const valTxt = alluvialMode === "spend" ? fmtChf(v) + "/mo" : `${flowCounts[c+"|"+p] || 0} accts`;
      svg += `<path class="alluvial-ribbon" data-fp="${esc(c)}" data-pay="${esc(p)}" d="${d}" fill="${fill}" opacity="${op}">
        <title>${esc(c)} contract → ${esc(lbl(p))}: ${esc(valTxt)} (click to view)</title></path>`;
    });
  });

  const textCol = "var(--text)";
  contracts.forEach(c => {
    const n = L.pos[c]; if (!n) return;
    const cLbl = c === "FULL" ? "Full-Pay" : "Min-Pay";
    svg += `<rect x="${leftX}" y="${n.y}" width="${barW}" height="${n.h}" rx="3" fill="${c==='FULL'?'#38bdf8':'#f59e0b'}"/>`;
    svg += `<text x="${leftX-8}" y="${n.y+n.h/2}" text-anchor="end" dominant-baseline="middle" fill="${textCol}" font-size="12" font-weight="700">${cLbl} (${leftCnt[c]})</text>`;
  });

  const rLabels = pays.filter(p => R.pos[p]).map(p => ({ p, y: R.pos[p].y + R.pos[p].h/2, oy: R.pos[p].y + R.pos[p].h/2 }));
  for (let i = 1; i < rLabels.length; i++) {
    if (rLabels[i].y - rLabels[i-1].y < 22) rLabels[i].y = rLabels[i-1].y + 22;
  }
  const over = rLabels.length ? (rLabels[rLabels.length-1].y - (H - 12)) : 0;
  if (over > 0) rLabels.forEach(r => { r.y = Math.max(12, r.y - over); });

  rLabels.forEach(({p, y, oy}) => {
    const n = R.pos[p];
    svg += `<rect x="${rightX}" y="${n.y}" width="${barW}" height="${n.h}" rx="3" fill="${colOf(p)}"/>`;
    if (Math.abs(y - oy) > 2) {
      svg += `<line x1="${rightX+barW+2}" y1="${oy}" x2="${rightX+barW+9}" y2="${y}" stroke="${colOf(p)}" stroke-width="1" opacity="0.7"/>`;
    }
    svg += `<text x="${rightX+barW+11}" y="${y}" text-anchor="start" dominant-baseline="middle" fill="${textCol}" font-size="12" font-weight="600">${esc(lbl(p))} (${rightCnt[p]})</text>`;
  });
  svg += "</svg>";
  document.getElementById("alluvialBox").innerHTML = svg;
  document.querySelectorAll(".alluvial-ribbon").forEach(el => {
    el.onclick = () => applyFilter({seg6:"", fp: el.dataset.fp, pay: el.dataset.pay, sp:"", tr:"", out:false, watch:false, hidden:false});
  });
}

function renderProfiles() {
  const ds = DATA.datasets[currentDs];
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const order = DATA.axes[profileAxis] || [];
  const profs = ds.profiles
    .filter(p => p.axis === profileAxis)
    .slice()
    .sort((a, b) => order.indexOf(a.segment) - order.indexOf(b.segment));
  const refMap = {};
  if (ref) ref.profiles.filter(p => p.axis === profileAxis).forEach(p => { refMap[p.segment] = p; });

  const fkey = profileAxis === "customer_segment" ? "seg6" : (profileAxis === "payment_class" ? "pay" : (profileAxis === "spend_persona" ? "sp" : "tr"));
  document.getElementById("profileCards").innerHTML = profs.map(p => {
    const c = colOf(p.segment);
    const fp = ds.fingerprints[p.segment] || {};
    let spDelta = "";
    if (refMap[p.segment] && refMap[p.segment].median_cycle_spend_chf > 0) {
      const pct = ((p.median_cycle_spend_chf - refMap[p.segment].median_cycle_spend_chf) / refMap[p.segment].median_cycle_spend_chf) * 100;
      spDelta = ` <span style="color:var(--accent);font-size:10.5px">(${pct>=0?"+":""}${pct.toFixed(0)}%)</span>`;
    }
    const act = (DATA.actions && DATA.actions[p.segment]) || "";
    return `<div class="pcard" data-fkey="${fkey}" data-seg="${p.segment}" style="border-top-color:${c}" role="button" tabindex="0">
      <h3><span>${esc(lbl(p.segment))}</span><span style="color:${c}">${p.count} (${p.share_pct}%)</span></h3>
      <p>${esc(DATA.descriptions[p.segment] || "")}</p>
      ${act ? `<div class="action-pill">Suggested action: ${esc(act)}</div>` : ""}
      <div class="pstats">
        <div><span>Typical Spend/mo</span><strong>${fmtChf(p.median_cycle_spend_chf)}${spDelta}</strong></div>
        <div><span>Typical Limit</span><strong>${fmtChf(p.median_limit_chf)}</strong></div>
        <div><span>Full-Pay Rate</span><strong>${((fp.full_pay_rate||0)*100).toFixed(0)}%</strong></div>
        <div><span>Limit Used</span><strong>${((fp.median_utilization||0)*100).toFixed(0)}%</strong></div>
      </div>
    </div>`;
  }).join("");
  document.querySelectorAll("#profileCards .pcard").forEach(card => {
    card.onclick = () => applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, [card.dataset.fkey]: card.dataset.seg}, {jumpToCustomers:false});
  });
}

function renderExplorer() {
  const ds = DATA.datasets[currentDs];
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const f6 = document.getElementById("fSeg6").value;
  const fp = document.getElementById("fPay").value;
  const fs = document.getElementById("fSp").value;
  const ft = document.getElementById("fTr").value;
  const fcon = document.getElementById("fFp").value;
  const fo = document.getElementById("fOut").checked;
  const fw = document.getElementById("fWatch").checked;
  const fh = document.getElementById("fHidden").checked;

  const filtered = ds.accounts.filter(a =>
    (!f6 || a.seg6 === f6) &&
    (!fp || a.pay === fp) &&
    (!fs || a.sp === fs) &&
    (!ft || a.tr === ft) &&
    (!fcon || a.fp === fcon) &&
    (!fo || a.out) &&
    (!fw || isWatch(a)) &&
    (!fh || isHiddenRisk(a)) &&
    (!q || a.id.toLowerCase().includes(q) || lbl(a.seg6).toLowerCase().includes(q) || (a.why || "").toLowerCase().includes(q) || a.drv.toLowerCase().includes(q))
  );
  lastFiltered = filtered;

  const riskScore = x => (x.pay === "DELINQUENT_DISTRESSED" ? 3 : x.tr === "EMERGING_STRESS" ? 2 : x.tr === "SILENT_ATTRITION" ? 1 : 0);
  filtered.sort((a, b) => {
    if (sortCol === "spend") return sortDir * (a.spend - b.spend);
    if (sortCol === "limit") return sortDir * (a.limit - b.limit);
    if (sortCol === "util") return sortDir * ((a.util || 0) - (b.util || 0));
    return (riskScore(b) - riskScore(a)) || (b.spend - a.spend);
  });

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  if (currentPage > totalPages) currentPage = totalPages;
  const startIdx = (currentPage - 1) * PAGE_SIZE;
  const shown = filtered.slice(startIdx, startIdx + PAGE_SIZE);
  const filtSpend = filtered.reduce((s, a) => s + a.spend, 0);
  const filtLimit = filtered.reduce((s, a) => s + a.limit, 0);
  const rangeTxt = filtered.length ? `${startIdx + 1}–${startIdx + shown.length}` : "0";
  document.getElementById("explorerCount").textContent =
    `Showing ${rangeTxt} of ${filtered.length.toLocaleString()} matching customers · Monthly spend: ${fmtChf(filtSpend)} · Credit limits: ${fmtChf(filtLimit)}`;

  const sBanner = document.getElementById("sampledBanner");
  if (ds.sampled) {
    sBanner.style.display = "block";
    sBanner.textContent = `Showing stratified sample of ${ds.accounts.length.toLocaleString()} of ${dsTotalAccounts(ds).toLocaleString()} customers (all priority watchlist & unusual accounts included; portfolio KPIs reflect all ${dsTotalAccounts(ds).toLocaleString()}).`;
  } else {
    sBanner.style.display = "none";
  }

  const chips = [];
  if (f6) chips.push(["Segment: " + lbl(f6), {seg6:""}]);
  if (fp) chips.push(["Pay: " + lbl(fp), {pay:""}]);
  if (fs) chips.push(["Spend: " + lbl(fs), {sp:""}]);
  if (ft) chips.push(["Trend: " + lbl(ft), {tr:""}]);
  if (fcon) chips.push(["Contract: " + (fcon === "FULL" ? "Full-Pay" : "Min-Pay"), {fp:""}]);
  if (fo) chips.push(["Unusual activity", {out:false}]);
  if (fw) chips.push(["Needs attention", {watch:false}]);
  if (fh) chips.push(["Full-Pay struggling", {hidden:false}]);
  if (q) chips.push([`Search: "${q}"`, {q:""}]);

  const chipBox = document.getElementById("activeChips");
  chipBox.innerHTML = chips.map(([txt], i) => `<span class="fchip" data-idx="${i}">${esc(txt)} &times;</span>`).join("") +
    (chips.length ? `<button class="btn-outline" id="clearFiltersBtn" style="padding:3px 9px;font-size:11px">Reset filters</button>` : "");
  chipBox.querySelectorAll(".fchip").forEach(el => {
    el.onclick = () => applyFilter(chips[Number(el.dataset.idx)][1], {jumpToCustomers:false});
  });
  const cb = document.getElementById("clearFiltersBtn");
  if (cb) cb.onclick = clearFilters;

  document.getElementById("explorerBody").innerHTML = shown.map(a => {
    const secHtml = a.sec6
      ? `<div><span class="sec-tag" title="Secondary affinity">+ ${esc(a.sec6.split(", ").map(lbl).join(" · "))}</span></div>`
      : "";
    return `<tr>
    <td class="mono">${esc(a.id)} ${a.out ? '<span class="pill" style="background:#f43f5e22;color:var(--danger)">Unusual</span>' : ''}</td>
    <td>${badge(a.seg6, a.seg6_c)}${secHtml}</td>
    <td>${badge(a.pay, a.pay_c)}</td>
    <td>${badge(a.sp, a.sp_c)}</td>
    <td>${badge(a.tr, a.tr_c)}</td>
    <td class="num">${fmtChf(a.spend)}</td>
    <td class="num">${fmtChf(a.limit)}</td>
    <td class="num mono" title="Limit Used / Bill Paid / Late Cycles">${((a.util||0)*100).toFixed(0)}% · ${((a.payr||0)*100).toFixed(0)}% · ${((a.late||0)*100).toFixed(0)}%</td>
    <td style="white-space:normal;line-height:1.35" title="Technical z-scores: ${esc(a.drv)}">${esc(a.why || a.drv)}</td>
  </tr>`;
  }).join("");

  document.getElementById("pageInfo").textContent = `Page ${currentPage} of ${totalPages}`;
  document.getElementById("prevPageBtn").disabled = currentPage <= 1;
  document.getElementById("nextPageBtn").disabled = currentPage >= totalPages;
}

function exportFilteredCsv() {
  const cols = ["account_id","customer_segment","segment_conf","secondary_segments","payment_class","payment_conf","spend_persona","spend_conf","trajectory_class","trajectory_conf","is_outlier","mean_cycle_spend_chf","credit_limit_chf","median_utilization","median_pay_ratio","full_pay_rate","missed_or_late_rate","pay_ratio_delta","spend_velocity_ratio","fixed_payment_code","segment_code","product","plain_reason","top_drivers"];
  const escCsv = v => {
    let s = String(v ?? "");
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [cols.join(",")];
  lastFiltered.forEach(a => {
    lines.push([a.id,a.seg6,a.seg6_c,a.sec6||"",a.pay,a.pay_c,a.sp,a.sp_c,a.tr,a.tr_c,a.out,a.spend,a.limit,a.util,a.payr,a.fpr,a.late,a.pdel,a.svel,a.fp,a.seg,a.prod,a.why||"",a.drv].map(escCsv).join(","));
  });
  const blob = new Blob([lines.join("\n")], {type: "text/csv;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${currentDs.replace(/[^a-z0-9_-]+/gi, "_")}_accounts.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* ==================== TECHNICAL TAB RENDERERS ==================== */
function renderPCA() {
  const ds = DATA.datasets[currentDs];
  const canvas = document.getElementById("pcaCanvas");
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(300, Math.round(rect.width || 720));
  const H = 420;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const padL = 44, padR = 24, padT = 26, padB = 34;
  const xs = ds.accounts.map(a => a.pc1).slice().sort((a,b)=>a-b);
  const ys = ds.accounts.map(a => a.pc2).slice().sort((a,b)=>a-b);
  const q = (arr, p) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor(p * (arr.length - 1))))];
  const loX = q(xs, 0.01), hiX = q(xs, 0.99);
  const loY = q(ys, 0.01), hiY = q(ys, 0.99);
  const spanX = Math.max(0.5, hiX - loX), spanY = Math.max(0.5, hiY - loY);
  const minX = loX - 0.14 * spanX, maxX = hiX + 0.14 * spanX;
  const minY = loY - 0.14 * spanY, maxY = hiY + 0.14 * spanY;
  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

  const styles = getComputedStyle(document.documentElement);
  ctx.fillStyle = styles.getPropertyValue("--canvas-bg").trim();
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = styles.getPropertyValue("--grid-line").trim();
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (minY < 0 && maxY > 0) { ctx.moveTo(padL, sy(0)); ctx.lineTo(W - padR, sy(0)); }
  if (minX < 0 && maxX > 0) { ctx.moveTo(sx(0), padT); ctx.lineTo(sx(0), H - padB); }
  ctx.stroke();

  const labelFor = a => pcaAxis === "out" ? (a.out ? "OUTLIER" : "INLIER") : a[pcaAxis];
  const groups = {};
  ds.accounts.forEach(a => { const k = labelFor(a); (groups[k] = groups[k] || []).push(a); });

  Object.entries(groups).forEach(([k, pts]) => {
    if (pts.length < 6 || k === "INLIER" || k === "OUTLIER") return;
    if (pcaHighlight && pcaHighlight !== k) return;
    const pxs = pts.map(p => sx(p.pc1)), pys = pts.map(p => sy(p.pc2));
    const mx = pxs.reduce((s,v)=>s+v,0)/pts.length, my = pys.reduce((s,v)=>s+v,0)/pts.length;
    let a=0, b=0, d=0;
    for (let i=0; i<pts.length; i++) { const dx=pxs[i]-mx, dy=pys[i]-my; a+=dx*dx; b+=dx*dy; d+=dy*dy; }
    a /= pts.length; b /= pts.length; d /= pts.length;
    const disc = Math.sqrt(Math.max(0, (a-d)*(a-d) + 4*b*b));
    const l1 = Math.max(1, 0.5*(a+d+disc)), l2 = Math.max(1, 0.5*(a+d-disc));
    const angle = 0.5 * Math.atan2(2*b, a-d);
    ctx.save(); ctx.translate(mx, my); ctx.rotate(angle);
    ctx.beginPath(); ctx.ellipse(0, 0, Math.min(Math.sqrt(2.279*l1), W*0.42), Math.min(Math.sqrt(2.279*l2), H*0.42), 0, 0, Math.PI*2);
    const col = colOf(k);
    ctx.fillStyle = col + "16"; ctx.fill();
    ctx.strokeStyle = col + "88"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2; ctx.stroke();
    ctx.restore();
  });

  const sorted = ds.accounts.slice().sort((x, y) => (x.out !== y.out ? (x.out ? 1 : -1) : groups[labelFor(y)].length - groups[labelFor(x)].length));
  plottedPoints = [];
  const strokeInk = isLight() ? "#ffffff" : "#070d19";
  const ringInk = isLight() ? "#0f172a" : "#ffffff";

  sorted.forEach(a => {
    const k = labelFor(a);
    const px = sx(Math.max(minX, Math.min(maxX, a.pc1)));
    const py = sy(Math.max(minY, Math.min(maxY, a.pc2)));
    const active = !pcaHighlight || pcaHighlight === k;
    ctx.globalAlpha = active ? (a.out ? 0.98 : 0.68) : 0.10;
    ctx.fillStyle = colOf(k);
    ctx.beginPath(); ctx.arc(px, py, a.out ? 4.6 : 2.9, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = a.out ? ringInk : strokeInk; ctx.lineWidth = a.out ? 1.4 : 0.6; ctx.stroke();
    plottedPoints.push({ px, py, a });
  });
  ctx.globalAlpha = 1;

  ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  const pills = [];
  Object.entries(groups).forEach(([k, pts]) => {
    if (pts.length < 5 || k === "INLIER" || k === "OUTLIER") return;
    if (pcaHighlight && pcaHighlight !== k) return;
    const cx = sx(q(pts.map(p=>p.pc1).sort((u,v)=>u-v), 0.5));
    const cy = sy(q(pts.map(p=>p.pc2).sort((u,v)=>u-v), 0.5));
    const tag = `${lbl(k).split(" ")[0]} ${Math.round(100*pts.length/ds.accounts.length)}%`;
    const tw = ctx.measureText(tag).width + 12;
    pills.push({ k, cx: Math.max(padL + tw/2, Math.min(W - padR - tw/2, cx)), cy, oy: cy, tag, tw });
  });
  pills.sort((u, v) => u.cy - v.cy);
  for (let i = 1; i < pills.length; i++) {
    for (let j = 0; j < i; j++) {
      if (Math.abs(pills[i].cx - pills[j].cx) < (pills[i].tw + pills[j].tw) * 0.52 && (pills[i].cy - pills[j].cy) < 22) {
        pills[i].cy = pills[j].cy + 22;
      }
    }
    pills[i].cy = Math.min(H - padB - 12, pills[i].cy);
  }
  pills.forEach(p => {
    if (Math.abs(p.cy - p.oy) > 4) {
      ctx.strokeStyle = colOf(p.k) + "99"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(p.cx, p.oy); ctx.lineTo(p.cx, p.cy); ctx.stroke();
    }
    ctx.fillStyle = isLight() ? "rgba(255,255,255,0.92)" : "rgba(11,17,32,0.90)";
    ctx.strokeStyle = colOf(p.k); ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.roundRect(p.cx - p.tw/2, p.cy - 9, p.tw, 18, 9); ctx.fill(); ctx.stroke();
    ctx.fillStyle = colOf(p.k); ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(p.tag, p.cx, p.cy);
  });

  const poles = ds.pca_poles || {pc1:{pos:[],neg:[]}, pc2:{pos:[],neg:[]}};
  const ev = ds.cluster_quality.pca_explained_variance;
  const maxP = W < 700 ? 1 : 2;
  const poleTxt = arr => (arr || []).slice(0, maxP).map(niceFeat).join(", ");
  ctx.fillStyle = styles.getPropertyValue("--muted").trim();
  ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
  ctx.fillText(`↑ PC2 (${fmtPct(ev[1])}): ${poleTxt(poles.pc2.pos) || "PC2+"}`, padL, 15);
  ctx.fillText(`← ${poleTxt(poles.pc1.neg) || "PC1-"}`, padL, H - 10);
  ctx.textAlign = "right";
  ctx.fillText(`${poleTxt(poles.pc1.pos) || "PC1+"} → (PC1 ${fmtPct(ev[0])})`, W - padR, H - 10);

  const legend = document.getElementById("pcaLegend");
  const order = pcaAxis === "out" ? ["OUTLIER", "INLIER"] :
    (pcaAxis === "seg6" ? DATA.axes.customer_segment : pcaAxis === "sp" ? DATA.axes.spend_persona : pcaAxis === "pay" ? DATA.axes.payment_class : DATA.axes.trajectory_class);
  legend.innerHTML = order.filter(k => groups[k]).map(k =>
    `<span class="leg-chip ${pcaHighlight && pcaHighlight !== k ? 'dim' : ''}" data-lbl="${k}" role="button" tabindex="0">
      <span class="dot" style="background:${colOf(k)}"></span>${esc(lbl(k))} (${groups[k].length})
    </span>`
  ).join("");
  legend.querySelectorAll(".leg-chip").forEach(ch => {
    ch.onclick = () => { pcaHighlight = pcaHighlight === ch.dataset.lbl ? null : ch.dataset.lbl; renderPCA(); };
  });
}

(function bindPcaEvents() {
  const canvas = document.getElementById("pcaCanvas");
  const tip = document.getElementById("pcaTip");
  const findNearest = e => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 121;
    for (const pt of plottedPoints) {
      const d = (pt.px - mx) ** 2 + (pt.py - my) ** 2;
      if (d < bestD) { bestD = d; best = pt; }
    }
    return { best, rect };
  };
  let hoverRaf = 0, lastEvt = null;
  canvas.addEventListener("mousemove", e => {
    lastEvt = e;
    if (hoverRaf) return;
    hoverRaf = requestAnimationFrame(() => {
      hoverRaf = 0;
      if (!lastEvt) return;
      const { best, rect } = findNearest(lastEvt);
      if (!best) { tip.style.display = "none"; return; }
      const a = best.a;
      tip.innerHTML = `
        <div class="mono" style="color:var(--accent);font-weight:700;margin-bottom:4px">${esc(a.id)}</div>
        <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:6px">${badge(a.seg6, a.seg6_c)} ${badge(a.pay, a.pay_c)} ${badge(a.tr, a.tr_c)}</div>
        <div style="margin-bottom:4px">${esc(a.why || "")}</div>
        <div style="color:var(--muted)">Spend: <strong>${fmtChf(a.spend)}/mo</strong> · Limit: <strong>${fmtChf(a.limit)}</strong></div>`;
      tip.style.display = "block";
      tip.style.left = Math.min(rect.width - 335, Math.max(8, lastEvt.clientX - rect.left + 14)) + "px";
      tip.style.top = Math.max(8, lastEvt.clientY - rect.top - 20) + "px";
    });
  });
  canvas.addEventListener("mouseleave", () => { lastEvt = null; tip.style.display = "none"; });
  canvas.addEventListener("click", e => {
    const { best } = findNearest(e);
    if (!best) return;
    selectedAccountId = best.a.id;
    applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, q: best.a.id});
  });
})();

function renderHeatmap(ds) {
  const rows = DATA.axes.payment_class, cols = DATA.axes.spend_persona;
  const cnt = {}, spend = {}, rowTot = {}, colTot = {};
  rows.forEach(r => { rowTot[r] = 0; cols.forEach(c => {
    const k = r + "|" + c;
    const cv = ds.heatmap.counts[k] || 0, sv = ds.heatmap.spend[k] || 0;
    cnt[k] = cv; spend[k] = sv; rowTot[r] += cv;
  }); });
  cols.forEach(c => { colTot[c] = rows.reduce((s, r) => s + cnt[r + "|" + c], 0); });
  const N = Math.max(1, dsTotalAccounts(ds));
  const maxCnt = Math.max(1, ...Object.values(cnt));
  const maxSp = Math.max(1, ...Object.values(spend));

  let html = `<table><thead><tr><th>Payment \\ Spend</th>${cols.map(c => `<th style="font-size:10.5px">${esc(lbl(c).split(" ")[0])}</th>`).join("")}</tr></thead><tbody>`;
  rows.forEach(r => {
    html += `<tr><td style="font-weight:600;white-space:nowrap"><span class="dot" style="background:${colOf(r)};margin-right:6px"></span>${esc(lbl(r))}</td>`;
    cols.forEach(c => {
      const o = cnt[r+"|"+c], sp = spend[r+"|"+c];
      let text = String(o), bg = "transparent", fg = "var(--muted)", tip = `${lbl(r)} × ${lbl(c)}: ${o} accts, ${fmtChf(sp)}/mo`;
      if (hmMode === "count") {
        const alpha = o === 0 ? 0.03 : 0.14 + 0.72 * (o / maxCnt);
        bg = `rgba(56,189,248,${alpha.toFixed(2)})`;
        fg = o === 0 ? "var(--muted)" : (alpha > 0.45 ? "#06131f" : "var(--text)");
      } else if (hmMode === "spend") {
        text = sp === 0 ? "0" : (sp >= 1000 ? Math.round(sp/1000) + "k" : Math.round(sp));
        const alpha = sp === 0 ? 0.03 : 0.14 + 0.72 * (sp / maxSp);
        bg = `rgba(167,139,250,${alpha.toFixed(2)})`;
        fg = sp === 0 ? "var(--muted)" : (alpha > 0.45 ? "#0b0719" : "var(--text)");
      } else {
        const exp = (rowTot[r] * colTot[c]) / N;
        const lift = (o + 0.5) / (exp + 0.5);
        text = o < 3 ? `(${lift.toFixed(1)}×)` : `${lift.toFixed(1)}×`;
        bg = o < 3 ? "rgba(148,163,184,0.08)" : (lift >= 1.4 ? `rgba(245,158,11,${Math.min(0.82, 0.25 + (lift-1.2)*0.25).toFixed(2)})` : "rgba(56,189,248,0.14)");
        fg = o < 3 ? "var(--muted)" : (lift >= 1.8 ? "#111827" : "var(--text)");
      }
      html += `<td class="hm-cell" data-pay="${r}" data-sp="${c}" style="background:${bg};color:${fg}" title="${esc(tip)}">${text}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  document.getElementById("heatmapBox").innerHTML = html;
  document.querySelectorAll("#heatmapBox .hm-cell").forEach(cell => {
    cell.onclick = () => applyFilter({seg6:"", pay: cell.dataset.pay, sp: cell.dataset.sp, tr:"", fp:"", out:false, watch:false, hidden:false});
  });
}

function renderAudit(ds) {
  const d = ds.diagnostics;
  const items = [
    ["Statement Units", d.statement_scale === 100 ? "100× Rappen → CHF" : "1× CHF"],
    ["Balance Units", d.balance_scale === 100 ? "100× Rappen → CHF" : "1× CHF"],
    ["Statement Math", fmtPct(d.statement_math_ok_rate)],
    ["Missing MCC", fmtPct(d.missing_mcc_rate_organic)],
    ["Unknown Txn Code", fmtPct(d.unknown_txn_type_rate)],
    ["Reversal Rate", fmtPct(d.reversal_rate)]
  ];
  document.getElementById("auditBox").innerHTML = items.map(([k,v]) => `<div><span>${k}</span><strong>${v}</strong></div>`).join("");
  const dropped = ds.adaptive_weights.dropped_features;
  const reasons = ds.adaptive_weights.drop_reasons || {};
  document.getElementById("droppedBox").innerHTML = dropped.length
    ? `Auto-dropped constant features (${dropped.length}): ${dropped.map(x => `<code>${esc(x)} (${esc(reasons[x] || "zero-var")})</code>`).join(" ")}`
    : `All behavioral features active (zero constant columns on this dataset).`;
}

function renderWeights(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const w = ds.adaptive_weights.feature_weights;
  const rw = ref ? ref.adaptive_weights.feature_weights : null;
  const blocks = DATA.featureBlocks;

  document.getElementById("weightsGrid").innerHTML = Object.entries(blocks).map(([bname, cols]) => {
    const maxB = Math.max(0.01, ...cols.map(c => Math.max(w[c]||0, rw ? (rw[c]||0) : 0)));
    let cosTxt = `${cols.filter(c => (w[c]||0) > 0).length}/${cols.length} active`;
    if (rw) {
      let dot = 0, na = 0, nb = 0;
      cols.forEach(c => { const a=w[c]||0, b=rw[c]||0; dot+=a*b; na+=a*a; nb+=b*b; });
      const cos = (na > 0 && nb > 0) ? dot / (Math.sqrt(na)*Math.sqrt(nb)) : 0;
      cosTxt += ` · cos ${cos.toFixed(2)}`;
    }
    const rows = cols.map(c => {
      const val = w[c] || 0, rval = rw ? (rw[c] || 0) : null;
      const pct = (val / maxB) * 100;
      const refTick = rval !== null ? `<div class="wref" style="left:${((rval/maxB)*100).toFixed(1)}%"></div>` : "";
      const valStr = val === 0 ? "DROP" : val.toFixed(2);
      return `<div class="wrow">
        <span class="wname" title="${esc(c)}">${esc(niceFeat(c))}</span>
        <span class="wtrack"><span class="wfill" style="width:${pct.toFixed(1)}%;background:${val===0?'#475569':'var(--accent)'}"></span>${refTick}</span>
        <span class="wval" style="${val===0?'color:var(--warn)':''}">${valStr}</span>
      </div>`;
    }).join("");
    return `<div class="wblock"><div class="wblock-head"><h4>${bname.replace("_"," ")}</h4><span class="wcos">${cosTxt}</span></div>${rows}</div>`;
  }).join("");

  const box = document.getElementById("weightMatrixBox");
  if (DATA.datasetOrder.length <= 1) { box.innerHTML = ""; return; }
  const bNames = Object.keys(blocks);
  const refObj = DATA.datasets[refDs || DATA.datasetOrder[0]];
  let mHtml = `<div class="hint" style="margin-bottom:6px">Cross-Dataset Weight Adaptation (active features &amp; similarity vs <strong>${esc(refObj.name)}</strong>)</div><table><thead><tr><th>Dataset</th>${bNames.map(b=>`<th>${b.replace("_"," ")}</th>`).join("")}</tr></thead><tbody>`;
  DATA.datasetOrder.forEach(name => {
    const dObj = DATA.datasets[name];
    const dw = dObj.adaptive_weights.feature_weights, bw = refObj.adaptive_weights.feature_weights;
    mHtml += `<tr><td style="font-weight:${name===currentDs?700:500}">${esc(name)}</td>`;
    bNames.forEach(b => {
      const cols = blocks[b];
      const act = cols.filter(c => (dw[c]||0) > 0).length;
      let dot=0, na=0, nb=0;
      cols.forEach(c => { const x=dw[c]||0, y=bw[c]||0; dot+=x*y; na+=x*x; nb+=y*y; });
      const cos = (na > 0 && nb > 0) ? dot / (Math.sqrt(na)*Math.sqrt(nb)) : 0;
      const bg = (act / cols.length) < 0.5 ? "rgba(245,158,11,0.22)" : "rgba(16,185,129,0.14)";
      mHtml += `<td class="num" style="background:${bg}">${act}/${cols.length} · ${cos.toFixed(2)}</td>`;
    });
    mHtml += "</tr>";
  });
  mHtml += "</tbody></table>";
  box.innerHTML = mHtml;
}

function renderBenchmark() {
  const b = DATA.benchmark;
  if (!b) return;
  document.getElementById("benchmarkSection").style.display = "block";
  const gauges = [
    ["1.8× Inflation Scale Invariance", Math.min(b.scale_invariance_pay, b.scale_invariance_spend, b.scale_invariance_traj, b.scale_invariance_segment ?? 1)],
    ["Zero Contract Leakage", b.static_leakage_agreement],
    ["Dirty-Noise Invariance (6-Seg)", b.noise_invariance_segment ?? b.noise_invariance_spend],
    ["Dirty-Noise Invariance (Pay)", b.noise_invariance_pay],
    ["Dirty-Noise Invariance (Spend)", b.noise_invariance_spend],
    ["Dirty-Noise Invariance (Trend)", b.noise_invariance_traj]
  ];
  document.getElementById("invarianceGauges").innerHTML = `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px">` +
    gauges.map(([name, val]) => `<div style="background:var(--stat-bg);border:1px solid var(--border);border-radius:8px;padding:9px 12px">
      <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:5px"><span>${name}</span><strong style="color:var(--ok)">${fmtPct(val)}</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${(val*100).toFixed(1)}%;background:var(--ok)"></div></div>
    </div>`).join("") + `</div>`;

  const W = 780, rowH = 34, topPad = 24, leftPad = 145, rightPad = 24;
  const H = topPad + b.worlds.length * rowH + 22;
  const sx = v => leftPad + ((Math.max(0.45, Math.min(1.0, v)) - 0.45) / 0.55) * (W - leftPad - rightPad);
  const metrics = [
    ["segment_macro_f1", "6-Seg F1", "#10b981", -5],
    ["payment_macro_f1", "Pay F1", "#38bdf8", -2],
    ["payment_ari", "Pay ARI", "#0ea5e9", 4],
    ["spend_ari", "Spend ARI", "#a78bfa", -4],
    ["trajectory_macro_f1", "Trend F1", "#34d399", 5],
    ["attrition_recall", "Churn Rec", "#fbbf24", -1],
    ["emerging_stress_recall", "Stress Rec", "#fb7185", 2]
  ];
  let svg = `<svg style="width:100%;max-width:880px;height:auto;display:block" viewBox="0 0 ${W} ${H}">`;
  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(t => {
    const x = sx(t);
    svg += `<line x1="${x}" y1="${topPad-6}" x2="${x}" y2="${H-18}" stroke="var(--grid-line)" stroke-dasharray="${t===0.8?'4,3':''}"/>`;
    svg += `<text x="${x}" y="${H-4}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${(t*100).toFixed(0)}%</text>`;
  });
  b.worlds.forEach((w, i) => {
    const y = topPad + i * rowH + rowH/2;
    const vals = metrics.map(m => w[m[0]]);
    svg += `<text x="${leftPad-10}" y="${y}" text-anchor="end" dominant-baseline="middle" fill="var(--text)" font-size="11.5" font-weight="600">${esc(w.scenario)}</text>`;
    svg += `<line x1="${sx(Math.min(...vals))}" y1="${y}" x2="${sx(Math.max(...vals))}" y2="${y}" stroke="var(--muted)" stroke-width="2" opacity="0.45"/>`;
    metrics.forEach(([key, name, col, dy]) => {
      svg += `<circle cx="${sx(w[key])}" cy="${y + dy}" r="4.5" fill="${col}" stroke="var(--surface)" stroke-width="1.2"><title>${esc(w.scenario)} · ${esc(name)}: ${w[key].toFixed(3)}</title></circle>`;
    });
  });
  svg += "</svg>";
  const leg = metrics.map(([, name, col]) => `<span class="leg-chip" style="cursor:default"><span class="dot" style="background:${col}"></span>${name}</span>`).join("");
  document.getElementById("benchmarkDotPlot").innerHTML = svg + `<div class="legend" style="margin-top:4px">${leg}</div>`;

  let html = `<thead><tr>
    <th>Stress Scenario</th><th class="num">Accounts</th><th class="num">6-Seg F1</th><th class="num">Pay F1</th><th class="num">Pay ARI</th>
    <th class="num">Spend ARI</th><th class="num">Trend F1</th>
    <th class="num">Churn Rec/Prec</th><th class="num">Stress Rec/Prec</th>
  </tr></thead><tbody>`;
  b.worlds.forEach(w => {
    const ap = w.attrition_precision !== undefined ? fmtPct(w.attrition_precision) : "—";
    const sp = w.emerging_stress_precision !== undefined ? fmtPct(w.emerging_stress_precision) : "—";
    html += `<tr>
      <td style="font-weight:700">${esc(w.scenario)}</td>
      <td class="num">${w.n_accounts}</td>
      <td class="num" style="font-weight:700;color:var(--ok)">${(w.segment_macro_f1 ?? 0).toFixed(3)}</td>
      <td class="num">${w.payment_macro_f1.toFixed(3)}</td>
      <td class="num">${w.payment_ari.toFixed(3)}</td>
      <td class="num">${w.spend_ari.toFixed(3)}</td>
      <td class="num">${w.trajectory_macro_f1.toFixed(3)}</td>
      <td class="num">${fmtPct(w.attrition_recall)} / ${ap}</td>
      <td class="num">${fmtPct(w.emerging_stress_recall)} / ${sp}</td>
    </tr>`;
  });
  html += "</tbody>";
  document.getElementById("benchmarkTable").innerHTML = html;
}

function renderAll() {
  const ds = DATA.datasets[currentDs];
  const refTxt = (refDs && refDs !== currentDs) ? ` · Compared vs: ${refDs}` : "";
  document.getElementById("printMeta").textContent = `Dataset: ${currentDs}${refTxt} · Generated: ${new Date().toISOString().slice(0,16)}Z`;
  renderHeroAndKPIs(ds);
  renderCustomerSegments(ds);
  renderAxes(ds);
  renderShiftStrip();
  renderAlluvial(ds);
  renderProfiles();
  renderExplorer();
  renderHeatmap(ds);
  renderAudit(ds);
  renderWeights(ds);
  if (activeTab === "technical") renderPCA();
}

initControls();
renderAll();
__LIVE_JS__
</script>
</body>
</html>
"""
