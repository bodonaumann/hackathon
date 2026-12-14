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
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    ClassificationResult,
    CustomerClassifier,
)

SEGMENT_DESCRIPTIONS: dict[str, str] = {
    "TRANSACTOR": "Pays full balance consistently; zero/negligible debit interest & delinquency.",
    "CONVENIENCE_REVOLVER": "Mostly full payer with occasional partial-payment cycles.",
    "CHRONIC_REVOLVER": "Persistent balance carry with recurring partial payments & debit interest.",
    "CASH_GAMBLING_STRESS": "Elevated ATM cash advances and/or gambling spend with credit stress.",
    "DELINQUENT_DISTRESSED": "Repeated missed/late cycles, reminder fees, or DQPD auto-status.",
    "EVERYDAY_DOMESTIC": "Regular Swiss domestic groceries, dining, transport, and TWINT usage.",
    "AFFLUENT_TRAVEL_FX": "Top-tier spend & ticket rank, airlines/hotels/luxury, multi-currency FX & DCC.",
    "DIGITAL_ECOM": "E-commerce & subscription heavy, often paired with virtual cards.",
    "COMMERCIAL_BUSINESS": "Business-like ticket/MCC mix (inferred purely behaviorally, no static leak).",
    "LOW_ACTIVITY_DORMANT": "Sparse or near-zero organic transaction activity across cycles.",
    "STABLE": "Steady spend velocity and consistent payment discipline across cycles.",
    "GROWING": "Sustained positive spend and transaction frequency slope in H2.",
    "SILENT_ATTRITION": "Sustained spend & frequency decay in H2 (churn / wallet-share loss risk).",
    "EMERGING_STRESS": "H2 payment-ratio deterioration or onset of revolving/cash/fee stress.",
}

HUMAN_LABELS: dict[str, str] = {
    "TRANSACTOR": "Transactor",
    "CONVENIENCE_REVOLVER": "Convenience Revolver",
    "CHRONIC_REVOLVER": "Chronic Revolver",
    "CASH_GAMBLING_STRESS": "Cash / Gambling Stress",
    "DELINQUENT_DISTRESSED": "Delinquent / Distressed",
    "EVERYDAY_DOMESTIC": "Everyday Domestic",
    "AFFLUENT_TRAVEL_FX": "Affluent Travel & FX",
    "DIGITAL_ECOM": "Digital & E-Com",
    "COMMERCIAL_BUSINESS": "Commercial Business",
    "LOW_ACTIVITY_DORMANT": "Low Activity / Dormant",
    "STABLE": "Stable",
    "GROWING": "Growing",
    "SILENT_ATTRITION": "Silent Attrition",
    "EMERGING_STRESS": "Emerging Stress",
}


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
    joined_fp = preds[["payment_class", "spend_persona", "trajectory_class"]].join(feat[fp_cols])
    for axis in ("payment_class", "spend_persona", "trajectory_class"):
        for seg, grp in joined_fp.groupby(axis):
            fingerprints[str(seg)] = {c: round(float(grp[c].median()), 3) for c in fp_cols}

    # Exact full-portfolio aggregates computed over ALL accounts so sampling never distorts KPIs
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

    portfolio = {
        "total_spend": round(float(spend_s.sum()), 1),
        "risk_spend": round(float(spend_s[watch_mask].sum()), 1),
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
            "drv": str(row["top_drivers"]),
        })

    return {
        "name": name,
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
    """Render a zero-dependency, interactive single-file HTML dashboard & printable report."""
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
        "labels": HUMAN_LABELS,
        "axes": {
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

    return _HTML_TEMPLATE.replace("__TITLE__", safe_title).replace("__PAYLOAD_JSON__", json_blob)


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
  --text: #e2e8f0;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-ink: #06131f;
  --ok: #34d399;
  --ok-bg: rgba(16,185,129,.14);
  --ok-border: rgba(52,211,153,.45);
  --warn: #fbbf24;
  --danger: #f87171;
  --purple: #c4b5fd;
  --radius: 12px;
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
  --purple: #6d28d9;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

header {
  position: sticky; top: 0; z-index: 30;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 12px 22px;
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px; justify-content: space-between;
}
.brand { display: flex; align-items: center; gap: 12px; }
.badge-ch {
  background: #dc2626; color: #fff; font-weight: 800; font-size: 13px;
  width: 32px; height: 32px; border-radius: 8px; display: grid; place-items: center; flex-shrink: 0;
}
.brand h1 { margin: 0; font-size: 16.5px; font-weight: 700; letter-spacing: -0.01em; }
.brand small { color: var(--muted); font-size: 12px; display: block; }
.header-right { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.ds-bar {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 8px 22px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between;
}
.ds-pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.ds-pill {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
  transition: all .15s;
}
.ds-pill:hover { border-color: var(--accent); }
.ds-pill.active { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.compare-wrap { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
.compare-wrap select, .btn-outline {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 5px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.btn-outline:hover { border-color: var(--accent); color: var(--accent); }
.print-meta { display: none; font-size: 12px; color: var(--muted); padding: 6px 22px; border-bottom: 1px solid var(--border); }

main { max-width: 1460px; margin: 0 auto; padding: 18px 22px 60px; }

.kpi-risk-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 12px; margin-bottom: 10px;
}
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 13px 16px; border-left: 3px solid var(--accent); position: relative;
}
.kpi.clickable { cursor: pointer; transition: border-color .15s, transform .12s; }
.kpi.clickable:hover { border-color: var(--accent); transform: translateY(-1px); }
.kpi.risk-danger { border-left-color: var(--danger); }
.kpi.risk-warn { border-left-color: var(--warn); }
.kpi.risk-ok { border-left-color: var(--ok); }
.kpi .label { font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); font-weight: 600; }
.kpi .val { font-size: 23px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.kpi .sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
.delta-pill {
  font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
  font-variant-numeric: tabular-nums;
}

.trust-strip {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  margin-bottom: 18px; font-size: 12px;
}
.trust-chip {
  background: var(--surface); border: 1px solid var(--border); border-radius: 999px;
  padding: 4px 11px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px;
  font-variant-numeric: tabular-nums;
}
.trust-chip strong { color: var(--text); }
.trust-chip.verified {
  background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); cursor: pointer; font-weight: 600;
}

.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr)); gap: 16px; margin-bottom: 18px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 16px; margin-bottom: 18px; }
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; margin-bottom: 18px;
}
.grid-3 .card, .grid-2 .card { margin-bottom: 0; }
.card-head {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
  margin-bottom: 12px; flex-wrap: wrap;
}
.card h2 { margin: 0; font-size: 15px; font-weight: 700; }
.card .hint { font-size: 12px; color: var(--muted); margin-top: 2px; }
.jsd-badge {
  font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  background: var(--surface2); border: 1px solid var(--border); color: var(--accent);
  font-variant-numeric: tabular-nums;
}

.bar-row {
  margin-bottom: 9px; padding: 4px 6px; border-radius: 7px; cursor: pointer;
  transition: background .12s;
}
.bar-row:hover { background: var(--surface2); }
.bar-meta {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 12px; margin-bottom: 4px; font-variant-numeric: tabular-nums;
}
.bar-meta .seg-name { font-weight: 600; display: flex; align-items: center; gap: 6px; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.bar-track {
  position: relative; height: 10px; background: var(--surface2); border-radius: 999px; overflow: visible;
}
.bar-fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
.bar-ref-tick {
  position: absolute; top: -3px; width: 2px; height: 16px; background: var(--text);
  border-radius: 1px; pointer-events: none;
}

.strip-row {
  display: grid; grid-template-columns: 185px 1fr 56px; gap: 10px; align-items: center;
  padding: 5px 8px; border-radius: 8px; cursor: pointer; border: 1px solid transparent;
  margin-bottom: 4px; font-size: 12px;
}
.strip-row:hover { background: var(--surface2); }
.strip-row.active { border-color: var(--accent); background: var(--surface2); font-weight: 700; }
.strip-row .sname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.strip-bar { display: flex; height: 18px; border-radius: 6px; overflow: hidden; background: var(--stat-bg); }
.strip-seg { height: 100%; transition: width .25s; }
.strip-jsd { text-align: right; font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }

.pca-wrap { position: relative; width: 100%; }
#pcaCanvas {
  width: 100%; height: 420px; background: var(--canvas-bg); border: 1px solid var(--border);
  border-radius: 10px; display: block; cursor: crosshair;
}
.tooltip {
  position: absolute; pointer-events: none; display: none; z-index: 20;
  background: var(--surface); border: 1px solid var(--accent); border-radius: 8px;
  padding: 10px 12px; font-size: 12px; max-width: 320px; box-shadow: 0 10px 25px rgba(0,0,0,.35);
}
.legend { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.leg-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 9px; font-size: 11.5px;
  border-radius: 999px; background: var(--surface2); border: 1px solid var(--border);
  cursor: pointer; user-select: none;
}
.leg-chip.dim { opacity: 0.35; }
.toggle-group { display: inline-flex; gap: 3px; background: var(--surface2); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }
.tbtn {
  background: transparent; border: none; color: var(--muted); padding: 4px 9px;
  border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.tbtn.active { background: var(--accent); color: var(--accent-ink); }

.alluvial-kpis { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
.akpi {
  flex: 1; min-width: 210px; background: var(--stat-bg); border: 1px solid var(--border);
  border-radius: 9px; padding: 9px 12px; font-size: 12px; cursor: pointer;
}
.akpi:hover { border-color: var(--accent); }
.akpi strong { display: block; font-size: 15px; margin-top: 2px; font-variant-numeric: tabular-nums; }
.alluvial-svg { width: 100%; height: auto; display: block; }
.alluvial-ribbon { cursor: pointer; transition: opacity .15s; }
.alluvial-ribbon:hover { opacity: 0.95 !important; }

.hm-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { padding: 7px 9px; text-align: left; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; background: var(--surface2); }
th.sortable { cursor: pointer; user-select: none; }
th.sortable:hover { color: var(--accent); }
tr:hover td { background: rgba(56,189,248,.06); }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.hm-cell {
  text-align: center; font-weight: 700; border-radius: 5px;
  font-variant-numeric: tabular-nums; cursor: pointer; min-width: 68px;
}
.hm-cell:hover { outline: 2px solid var(--accent); outline-offset: -2px; }

.audit-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 11.5px; margin-top: 10px;
}
.audit-grid div { background: var(--stat-bg); padding: 7px 9px; border-radius: 7px; border: 1px solid var(--border); }
.audit-grid span { display: block; color: var(--muted); font-size: 11px; }
.audit-grid strong { font-size: 13px; font-variant-numeric: tabular-nums; }

.profile-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(265px, 1fr)); gap: 12px; }
.pcard {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 10px;
  padding: 13px 14px; border-top: 3px solid var(--accent); cursor: pointer;
  transition: transform .12s, border-color .15s;
}
.pcard:hover { transform: translateY(-2px); border-color: var(--accent); }
.pcard h3 { margin: 0 0 4px; font-size: 13px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.pcard p { margin: 0 0 10px; font-size: 11.5px; color: var(--muted); min-height: 32px; }
.pstats { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 11.5px; }
.pstats div { background: var(--stat-bg); padding: 5px 7px; border-radius: 6px; }
.pstats span { display: block; color: var(--muted); font-size: 11px; }
.pstats strong { font-size: 12.5px; font-variant-numeric: tabular-nums; }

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

.pill {
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700;
  white-space: nowrap;
}
.filter-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; align-items: center; }
.filter-bar input, .filter-bar select {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 10px; border-radius: 8px; font-size: 12px;
}
.active-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; align-items: center; min-height: 24px; }
.fchip {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px;
  background: rgba(56,189,248,.16); color: var(--accent); border: 1px solid var(--accent);
  font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.table-scroll { max-height: 460px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; }
.dropped-box { margin-top: 10px; font-size: 12px; color: var(--muted); }
.dropped-box code { background: var(--stat-bg); padding: 2px 6px; border-radius: 5px; color: var(--warn); border: 1px solid var(--border); }
.sampled-banner {
  margin-bottom: 10px; padding: 8px 12px; border-radius: 8px; font-size: 12px;
  background: rgba(251,191,36,.12); border: 1px solid var(--warn); color: var(--text);
}
.pager-bar {
  margin-top: 10px; display: flex; justify-content: center; align-items: center; gap: 12px;
}
.pager-bar button:disabled { opacity: 0.4; cursor: not-allowed; }

@media (max-width: 768px) {
  header { position: static; padding: 12px 14px; }
  .ds-bar { padding: 8px 14px; }
  main { padding: 12px 12px 40px; }
  .strip-row {
    grid-template-columns: 1fr auto;
    grid-template-rows: auto auto;
    gap: 5px 8px;
  }
  .strip-row .sname { grid-column: 1; grid-row: 1; white-space: normal; }
  .strip-row .strip-jsd { grid-column: 2; grid-row: 1; white-space: nowrap; }
  .strip-row .strip-bar { grid-column: 1 / -1; grid-row: 2; }
  .audit-grid { grid-template-columns: repeat(2, 1fr); }
}

@media print {
  header { position: static; }
  .ds-bar, .header-right, .toggle-group, .filter-bar, .active-chips, .pager-bar { display: none !important; }
  .print-meta { display: block !important; }
  .card { break-inside: avoid; box-shadow: none; }
  #explorerCard { break-inside: auto; }
  .table-scroll { max-height: none; overflow: visible; }
  thead { display: table-header-group; }
  tr { break-inside: avoid; }
}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="badge-ch">CH</div>
    <div>
      <h1>__TITLE__</h1>
      <small>3-Axis Adaptive Behavioral Classification · Zero Static Leakage · Scale &amp; Noise Invariant</small>
    </div>
  </div>
  <div class="header-right">
    <button class="btn-outline" id="themeBtn" title="Toggle light / dark theme">Light Mode</button>
    <button class="btn-outline" id="printBtn">Print / Save PDF</button>
  </div>
</header>

<div class="ds-bar">
  <div class="ds-pills" id="datasetControls"></div>
  <div class="compare-wrap" id="compareWrap" style="display:none">
    <label for="refSelect">Compare vs:</label>
    <select id="refSelect"></select>
  </div>
</div>
<div class="print-meta" id="printMeta"></div>

<main>
  <section class="kpi-risk-grid" id="kpiGrid"></section>
  <div class="trust-strip" id="trustStrip"></div>

  <section class="card" id="shiftStripSection" style="display:none">
    <div class="card-head">
      <div>
        <h2>Cross-Dataset Category Shift Comparison (All Loaded Datasets)</h2>
        <div class="hint">Click any row to switch active dataset · JSD = Jensen-Shannon Divergence vs Reference (0 = identical, 1 = disjoint)</div>
      </div>
      <div class="toggle-group" id="stripAxisToggle">
        <button class="tbtn active" data-axis="payment_class">Payment Behavior</button>
        <button class="tbtn" data-axis="spend_persona">Spend Persona</button>
        <button class="tbtn" data-axis="trajectory_class">Trajectory</button>
      </div>
    </div>
    <div id="shiftStripBox"></div>
    <div class="legend" id="stripLegend"></div>
  </section>

  <section class="grid-3" id="axesGrid"></section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>2D Behavioral Cluster Map (PCA + 68% Covariance Ellipses)</h2>
          <div class="hint" id="pcaHint">Hover to inspect · Click dot to isolate account · Click legend to filter cluster</div>
        </div>
        <div class="toggle-group" id="pcaColorToggle">
          <button class="tbtn active" data-axis="sp">Spend Persona</button>
          <button class="tbtn" data-axis="pay">Payment</button>
          <button class="tbtn" data-axis="tr">Trajectory</button>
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
          <h2>Contract vs Actual Payment Behavior (Alluvial Mismatch)</h2>
          <div class="hint">Spot hidden credit risk (FULL contract revolving/delinquent) &amp; silent good-payers (MINP paying full)</div>
        </div>
        <div class="toggle-group" id="alluvialModeToggle">
          <button class="tbtn active" data-mode="count">Accounts</button>
          <button class="tbtn" data-mode="spend">CHF Spend</button>
        </div>
      </div>
      <div class="alluvial-kpis" id="alluvialKpis"></div>
      <div id="alluvialBox"></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Payment Behavior &times; Spend Persona Matrix</h2>
          <div class="hint">Click any cell to filter Account Explorer · Lift &gt; 1.5&times; = strong structural enrichment</div>
        </div>
        <div class="toggle-group" id="hmModeToggle">
          <button class="tbtn active" data-mode="count">Count</button>
          <button class="tbtn" data-mode="lift">Risk Lift (O/E)</button>
          <button class="tbtn" data-mode="spend">CHF/mo Exposure</button>
        </div>
      </div>
      <div class="hm-wrap" id="heatmapBox"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2>Data Contract, Unit Normalization &amp; Denoising Audit</h2>
          <div class="hint">Self-diagnosing ingestion checks protecting production runs from scale drift &amp; dirty feeds</div>
        </div>
      </div>
      <div class="audit-grid" id="auditBox"></div>
      <div class="dropped-box" id="droppedBox"></div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <div>
        <h2>Discovered Customer Profiles &amp; Behavioral Fingerprints</h2>
        <div class="hint">Click any profile card to filter the Account Explorer · Contract &amp; Segment shown post-hoc only</div>
      </div>
      <div class="toggle-group" id="profileAxisToggle">
        <button class="tbtn active" data-axis="payment_class">Payment Behavior</button>
        <button class="tbtn" data-axis="spend_persona">Spend Persona</button>
        <button class="tbtn" data-axis="trajectory_class">Trajectory (Drift)</button>
      </div>
    </div>
    <div class="profile-grid" id="profileCards"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <div>
        <h2>Dataset-Adaptive Feature Weighting (L2 Block-Normalized &amp; Reference Delta)</h2>
        <div class="hint">Per-block L2 unit norm (&Sigma;w&sup2; = 1 per active block) via Spearman coherence; when a dataset drops missing/constant features, remaining block features absorb compensating weight; vertical tick = reference weight</div>
      </div>
    </div>
    <div class="weights-grid" id="weightsGrid"></div>
    <div class="hm-wrap" id="weightMatrixBox" style="margin-top:14px"></div>
  </section>

  <section class="card" id="benchmarkSection" style="display:none">
    <div class="card-head">
      <div>
        <h2>Blind 5-World Domain-Shift Stress-Test &amp; Invariance Guarantees</h2>
        <div class="hint">Classifier evaluated blind across 5 synthetic variation clusters (recession, FX inflation, dirty noise, abrupt drift)</div>
      </div>
    </div>
    <div id="invarianceGauges" style="margin-bottom:14px"></div>
    <div id="benchmarkDotPlot" style="margin-bottom:14px"></div>
    <div style="overflow-x:auto"><table id="benchmarkTable"></table></div>
  </section>

  <section class="card" id="explorerCard">
    <div class="card-head">
      <div>
        <h2>Interactive Account Explorer &amp; Priority Watchlist</h2>
        <div class="hint" id="explorerCount"></div>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="btn-outline" id="exportCsvBtn">Export Filtered CSV</button>
      </div>
    </div>
    <div class="sampled-banner" id="sampledBanner" style="display:none"></div>
    <div class="filter-bar">
      <input id="searchInput" type="search" placeholder="Search account_id or driver..." />
      <select id="fPay"><option value="">All Payment Classes</option></select>
      <select id="fSp"><option value="">All Spend Personas</option></select>
      <select id="fTr"><option value="">All Trajectories</option></select>
      <select id="fFp"><option value="">All Contracts</option><option value="FULL">FULL</option><option value="MINP">MINP</option></select>
      <label style="font-size:12px;display:flex;align-items:center;gap:5px;cursor:pointer">
        <input type="checkbox" id="fOut" /> Outliers only
      </label>
      <label style="font-size:12px;display:flex;align-items:center;gap:5px;cursor:pointer">
        <input type="checkbox" id="fWatch" /> Watchlist only
      </label>
      <label style="font-size:12px;display:flex;align-items:center;gap:5px;cursor:pointer">
        <input type="checkbox" id="fHidden" /> Hidden Risk (FULL+Stress)
      </label>
    </div>
    <div class="active-chips" id="activeChips"></div>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Account ID</th>
            <th>Payment Behavior</th>
            <th>Spend Persona</th>
            <th>Trajectory</th>
            <th class="num sortable" data-sort="spend">Spend/mo &#8597;</th>
            <th class="num sortable" data-sort="limit">Limit &#8597;</th>
            <th class="num sortable" data-sort="util">Util / PayR / Late &#8597;</th>
            <th>Contract</th>
            <th>Axis Drivers (PAY · SPEND · DRIFT)</th>
          </tr>
        </thead>
        <tbody id="explorerBody"></tbody>
      </table>
    </div>
    <div class="pager-bar" id="pagerBar" style="display:none">
      <button class="btn-outline" id="prevPageBtn">&larr; Prev</button>
      <span id="pageInfo" class="mono" style="color:var(--muted)"></span>
      <button class="btn-outline" id="nextPageBtn">Next &rarr;</button>
    </div>
  </section>
</main>

<script>
const DATA = __PAYLOAD_JSON__;

const DARK_COLORS = {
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

let currentDs = DATA.datasetOrder[0];
let refDs = DATA.datasetOrder.length > 1 ? DATA.datasetOrder[0] : "";
let stripAxis = "payment_class";
let pcaAxis = "sp";
let pcaHighlight = null;
let selectedAccountId = null;
let alluvialMode = "count";
let hmMode = "count";
let profileAxis = "payment_class";
let sortCol = "risk";
let sortDir = -1;
const PAGE_SIZE = 100;
let explorerPage = 0;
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

function badge(code, conf) {
  const c = colOf(code);
  const pct = conf !== undefined ? ` ${(conf*100).toFixed(0)}%` : "";
  return `<span class="pill" title="${esc(code)}" style="background:${c}22;color:${c};border:1px solid ${c}55">${esc(lbl(code))}${pct}</span>`;
}

function shareMap(ds, axis) {
  const m = {};
  const n = Math.max(1, ds.total_accounts || ds.accounts.length);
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

function switchDataset(name) {
  currentDs = name;
  pcaHighlight = null;
  selectedAccountId = null;
  document.getElementById("searchInput").value = "";
  explorerPage = 0;
  renderAll();
}

function applyFilter(patch, {scroll = true} = {}) {
  if ("pay" in patch) document.getElementById("fPay").value = patch.pay || "";
  if ("sp" in patch) document.getElementById("fSp").value = patch.sp || "";
  if ("tr" in patch) document.getElementById("fTr").value = patch.tr || "";
  if ("fp" in patch) document.getElementById("fFp").value = patch.fp || "";
  if ("out" in patch) document.getElementById("fOut").checked = !!patch.out;
  if ("watch" in patch) document.getElementById("fWatch").checked = !!patch.watch;
  if ("hidden" in patch) document.getElementById("fHidden").checked = !!patch.hidden;
  if ("q" in patch) document.getElementById("searchInput").value = patch.q || "";
  explorerPage = 0;
  renderExplorer();
  if (scroll) document.getElementById("explorerCard").scrollIntoView({behavior: "smooth", block: "start"});
}

function clearFilters() {
  selectedAccountId = null;
  applyFilter({pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, q:""}, {scroll:false});
  renderPCA();
}

function initControls() {
  const box = document.getElementById("datasetControls");
  box.innerHTML = "";
  DATA.datasetOrder.forEach((name, idx) => {
    const b = document.createElement("button");
    b.className = "ds-pill" + (name === currentDs ? " active" : "");
    b.textContent = name;
    b.title = `Press ${idx + 1} to switch`;
    b.onclick = () => switchDataset(name);
    box.appendChild(b);
  });

  if (DATA.datasetOrder.length > 1) {
    document.getElementById("compareWrap").style.display = "flex";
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
      e.preventDefault();
      e.target.click();
      return;
    }
    const n = parseInt(e.key, 10);
    if (n >= 1 && n <= DATA.datasetOrder.length) {
      switchDataset(DATA.datasetOrder[n - 1]);
    }
  });

  const fillSel = (id, vals) => {
    const s = document.getElementById(id);
    vals.forEach(v => { const o = document.createElement("option"); o.value = v; o.textContent = lbl(v); s.appendChild(o); });
    s.onchange = () => { explorerPage = 0; renderExplorer(); };
  };
  fillSel("fPay", DATA.axes.payment_class);
  fillSel("fSp", DATA.axes.spend_persona);
  fillSel("fTr", DATA.axes.trajectory_class);
  document.getElementById("fFp").onchange = () => { explorerPage = 0; renderExplorer(); };
  document.getElementById("searchInput").oninput = () => { explorerPage = 0; renderExplorer(); };
  document.getElementById("fOut").onchange = () => { explorerPage = 0; renderExplorer(); };
  document.getElementById("fWatch").onchange = () => { explorerPage = 0; renderExplorer(); };
  document.getElementById("fHidden").onchange = () => { explorerPage = 0; renderExplorer(); };

  document.querySelectorAll("th.sortable").forEach(th => {
    th.onclick = () => {
      const col = th.dataset.sort;
      if (sortCol === col) sortDir *= -1; else { sortCol = col; sortDir = -1; }
      explorerPage = 0;
      renderExplorer();
    };
  });

  document.getElementById("exportCsvBtn").onclick = exportFilteredCsv;
  document.getElementById("prevPageBtn").onclick = () => { if (explorerPage > 0) { explorerPage--; renderExplorer(); } };
  document.getElementById("nextPageBtn").onclick = () => {
    const totalPages = Math.max(1, Math.ceil(lastFiltered.length / PAGE_SIZE));
    if (explorerPage < totalPages - 1) { explorerPage++; renderExplorer(); }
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
  window.addEventListener("resize", () => { clearTimeout(rTimer); rTimer = setTimeout(renderPCA, 120); });

  renderBenchmark();
}

function renderKPIs(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const statsOf = dObj => {
    const totalN = dObj.total_accounts || dObj.accounts.length;
    if (dObj.portfolio) {
      return {
        totalN,
        totalSpend: dObj.portfolio.total_spend,
        riskSpend: dObj.portfolio.risk_spend,
        watchCount: dObj.portfolio.watch_count,
        outliers: dObj.portfolio.outlier_count,
      };
    }
    const watchA = dObj.accounts.filter(isWatch);
    return {
      totalN,
      totalSpend: dObj.accounts.reduce((s, a) => s + a.spend, 0),
      riskSpend: watchA.reduce((s, a) => s + a.spend, 0),
      watchCount: watchA.length,
      outliers: dObj.accounts.filter(a => a.out).length,
    };
  };
  const st = statsOf(ds);
  const n = Math.max(1, st.totalN);
  const totalSpend = st.totalSpend;
  const meanSpend = totalSpend / n;
  const riskSpend = st.riskSpend;
  const riskSpendPct = (riskSpend / Math.max(1, totalSpend)) * 100;
  const watchCount = st.watchCount;
  const watchPct = (watchCount / n) * 100;
  const outliers = st.outliers;

  let spendDelta = "", riskDelta = "", watchDelta = "";
  if (ref) {
    const rst = statsOf(ref);
    const rn = Math.max(1, rst.totalN);
    const rTot = rst.totalSpend;
    const rMean = rTot / rn;
    const rRiskPct = (rst.riskSpend / Math.max(1, rTot)) * 100;
    const rWPct = (rst.watchCount / rn) * 100;
    // Compare per-account mean spend and % spend at risk (invariant to unequal dataset N!)
    const dMeanPct = ((meanSpend - rMean) / Math.max(1, rMean)) * 100;
    spendDelta = `<span class="delta-pill" title="Per-account mean spend vs ${esc(refDs)}" style="background:var(--surface2);color:var(--accent)">${dMeanPct>=0?"+":""}${dMeanPct.toFixed(0)}%/acct</span>`;
    const drpp = riskSpendPct - rRiskPct;
    riskDelta = `<span class="delta-pill" title="Share of spend at risk vs ${esc(refDs)}" style="background:${drpp>2?'#ef444422':'#10b98122'};color:${drpp>2?'var(--danger)':'var(--ok)'}">${drpp>=0?"+":""}${drpp.toFixed(1)}pp</span>`;
    const dw = watchPct - rWPct;
    watchDelta = `<span class="delta-pill" title="Watchlist share vs ${esc(refDs)}" style="background:${dw>2?'#ef444422':'#10b98122'};color:${dw>2?'var(--danger)':'var(--ok)'}">${dw>=0?"+":""}${dw.toFixed(1)}pp</span>`;
  }

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi risk-ok">
      <div class="label">Mean Spend / Acct / Mo</div>
      <div class="val">${fmtChf(meanSpend)} ${spendDelta}</div>
      <div class="sub">Total ${fmtChf(totalSpend)}/mo · ${st.totalN.toLocaleString()} accts · ${ds.diagnostics.row_counts["cleared_transactions.csv"].toLocaleString()} txns</div>
    </div>
    <div class="kpi risk-danger clickable" id="kpiRiskSpend" role="button" tabindex="0">
      <div class="label">Spend At Risk (Drift + Delinq)</div>
      <div class="val">${fmtChf(riskSpend)} (${riskSpendPct.toFixed(1)}%) ${riskDelta}</div>
      <div class="sub">${fmtChf(riskSpend/n)}/acct · Click to inspect</div>
    </div>
    <div class="kpi risk-warn clickable" id="kpiWatch" role="button" tabindex="0">
      <div class="label">Priority Watchlist Accounts</div>
      <div class="val">${watchCount.toLocaleString()} (${watchPct.toFixed(1)}%) ${watchDelta}</div>
      <div class="sub">Emerging Stress, Attrition, or Delinquent · Click to inspect</div>
    </div>
    <div class="kpi clickable" id="kpiOutliers" role="button" tabindex="0">
      <div class="label">GMM Density Outliers</div>
      <div class="val">${outliers.toLocaleString()}</div>
      <div class="sub">${ds.diagnostics.whale_spike_count} whale spikes clipped · Click to inspect</div>
    </div>`;

  document.getElementById("kpiRiskSpend").onclick = () => applyFilter({pay:"", sp:"", tr:"", fp:"", out:false, watch:true, hidden:false});
  document.getElementById("kpiWatch").onclick = () => applyFilter({pay:"", sp:"", tr:"", fp:"", out:false, watch:true, hidden:false});
  document.getElementById("kpiOutliers").onclick = () => applyFilter({pay:"", sp:"", tr:"", fp:"", out:true, watch:false, hidden:false});

  const d = ds.diagnostics, q = ds.cluster_quality;
  const minScaleInv = DATA.benchmark
    ? Math.min(DATA.benchmark.scale_invariance_pay, DATA.benchmark.scale_invariance_spend, DATA.benchmark.scale_invariance_traj)
    : 1;
  const invChip = DATA.benchmark
    ? `<span class="trust-chip verified" id="jumpBench" role="button" tabindex="0">&#10003; Verified: ${fmtPct(minScaleInv)} Scale Invariant · 0% Static Leakage</span>`
    : "";
  document.getElementById("trustStrip").innerHTML = `
    <span class="trust-chip">Scale: <strong>${d.statement_scale === 100 ? "100× Rappen → CHF" : "1× CHF"}</strong></span>
    <span class="trust-chip">Stmt Math: <strong>${(d.statement_math_ok_rate*100).toFixed(1)}%</strong></span>
    <span class="trust-chip">Spend Silhouette: <strong>${q.spend_silhouette.toFixed(3)}</strong></span>
    <span class="trust-chip">Davies-Bouldin: <strong>${q.spend_davies_bouldin.toFixed(2)}</strong></span>
    <span class="trust-chip">PCA 2D Var: <strong>${fmtPct(q.pca_explained_variance[0] + q.pca_explained_variance[1])}</strong></span>
    ${invChip}`;
  const jb = document.getElementById("jumpBench");
  if (jb) jb.onclick = () => document.getElementById("benchmarkSection").scrollIntoView({behavior:"smooth"});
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
    const refTag = name === refName ? " (ref)" : "";
    return `<div class="strip-row ${name === currentDs ? 'active' : ''}" data-ds="${esc(name)}" role="button" tabindex="0">
      <span class="sname" title="${esc(name)}">${esc(name)}${refTag}</span>
      <div class="strip-bar">${segs}</div>
      <span class="strip-jsd">${name === refName ? "REF" : "JSD " + jsd.toFixed(2)}</span>
    </div>`;
  }).join("");

  document.querySelectorAll("#shiftStripBox .strip-row").forEach(row => {
    row.onclick = () => switchDataset(row.dataset.ds);
  });

  document.getElementById("stripLegend").innerHTML = keys.map(k =>
    `<span class="leg-chip" style="cursor:default"><span class="dot" style="background:${colOf(k)}"></span>${esc(lbl(k))}</span>`
  ).join("");
}

function renderAxes(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const specs = [
    { key: "payment_class", fkey: "pay", title: "Axis A · Payment Behavior", order: DATA.axes.payment_class },
    { key: "spend_persona", fkey: "sp", title: "Axis B · Spend & Usage Persona", order: DATA.axes.spend_persona },
    { key: "trajectory_class", fkey: "tr", title: "Axis C · Temporal Trajectory", order: DATA.axes.trajectory_class }
  ];
  const mapProf = dObj => {
    const out = {};
    dObj.profiles.forEach(p => { out[p.axis] = out[p.axis] || {}; out[p.axis][p.segment] = p; });
    return out;
  };
  const curM = mapProf(ds);
  const refM = ref ? mapProf(ref) : null;

  document.getElementById("axesGrid").innerHTML = specs.map(sp => {
    let jsdHtml = "";
    if (ref) {
      const jsd = calcJSD(shareMap(ds, sp.key), shareMap(ref, sp.key), sp.order);
      jsdHtml = `<span class="jsd-badge" title="Jensen-Shannon Divergence vs ${esc(refDs)}">JSD ${jsd.toFixed(3)}</span>`;
    }
    const rows = sp.order.map(seg => {
      const p = (curM[sp.key] && curM[sp.key][seg]) || { count: 0, share_pct: 0, median_cycle_spend_chf: 0 };
      const rp = refM ? ((refM[sp.key] && refM[sp.key][seg]) || { share_pct: 0 }) : null;
      const c = colOf(seg);
      let deltaBadge = "";
      let refTick = "";
      if (rp) {
        const dpp = p.share_pct - rp.share_pct;
        const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
        deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp>=0?"+":""}${dpp.toFixed(1)}pp)</span>`;
        refTick = `<div class="bar-ref-tick" style="left:${Math.min(99, rp.share_pct).toFixed(1)}%" title="Ref (${esc(refDs)}): ${rp.share_pct}%"></div>`;
      }
      return `<div class="bar-row" data-fkey="${sp.fkey}" data-seg="${seg}" role="button" tabindex="0" title="Click to filter Explorer to ${esc(lbl(seg))}">
        <div class="bar-meta">
          <span class="seg-name"><span class="dot" style="background:${c}"></span>${esc(lbl(seg))}</span>
          <span><strong>${p.count}</strong> (${p.share_pct}%)${deltaBadge}</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${p.share_pct}%;background:${c}"></div>${refTick}</div>
      </div>`;
    }).join("");
    return `<div class="card"><div class="card-head"><h2>${sp.title}</h2>${jsdHtml}</div>${rows}</div>`;
  }).join("");

  document.querySelectorAll("#axesGrid .bar-row").forEach(r => {
    r.onclick = () => applyFilter({pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, [r.dataset.fkey]: r.dataset.seg});
  });
}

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

  // Grid & origin crosshairs
  ctx.strokeStyle = styles.getPropertyValue("--grid-line").trim();
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (minY < 0 && maxY > 0) { ctx.moveTo(padL, sy(0)); ctx.lineTo(W - padR, sy(0)); }
  if (minX < 0 && maxX > 0) { ctx.moveTo(sx(0), padT); ctx.lineTo(sx(0), H - padB); }
  ctx.stroke();

  const labelFor = a => pcaAxis === "out" ? (a.out ? "OUTLIER" : "INLIER") : a[pcaAxis];
  const groups = {};
  ds.accounts.forEach(a => { const k = labelFor(a); (groups[k] = groups[k] || []).push(a); });

  // Layer 1: 68% Gaussian Covariance Ellipses computed in pixel space (exact aspect ratio)
  Object.entries(groups).forEach(([k, pts]) => {
    if (pts.length < 6 || k === "INLIER" || k === "OUTLIER") return;
    if (pcaHighlight && pcaHighlight !== k) return;
    const pxs = pts.map(p => sx(p.pc1)), pys = pts.map(p => sy(p.pc2));
    const mx = pxs.reduce((s,v)=>s+v,0)/pts.length;
    const my = pys.reduce((s,v)=>s+v,0)/pts.length;
    let a=0, b=0, d=0;
    for (let i=0; i<pts.length; i++) { const dx=pxs[i]-mx, dy=pys[i]-my; a+=dx*dx; b+=dx*dy; d+=dy*dy; }
    a /= pts.length; b /= pts.length; d /= pts.length;
    const disc = Math.sqrt(Math.max(0, (a-d)*(a-d) + 4*b*b));
    const l1 = Math.max(1, 0.5*(a+d+disc)), l2 = Math.max(1, 0.5*(a+d-disc));
    const angle = 0.5 * Math.atan2(2*b, a-d);
    const rx = Math.min(Math.sqrt(2.279 * l1), W*0.42);
    const ry = Math.min(Math.sqrt(2.279 * l2), H*0.42);
    ctx.save();
    ctx.translate(mx, my);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI*2);
    const col = colOf(k);
    ctx.fillStyle = col + "16";
    ctx.fill();
    ctx.strokeStyle = col + "88";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
  });

  // Layer 2: Z-ordered points (majority first, minority & outliers on top)
  const sorted = ds.accounts.slice().sort((x, y) => {
    if (x.out !== y.out) return x.out ? 1 : -1;
    return (groups[labelFor(y)].length) - (groups[labelFor(x)].length);
  });
  plottedPoints = [];
  const strokeInk = isLight() ? "#ffffff" : "#070d19";
  const ringInk = isLight() ? "#0f172a" : "#ffffff";

  sorted.forEach(a => {
    const k = labelFor(a);
    const clampedX = Math.max(minX, Math.min(maxX, a.pc1));
    const clampedY = Math.max(minY, Math.min(maxY, a.pc2));
    const offFrame = clampedX !== a.pc1 || clampedY !== a.pc2;
    const px = sx(clampedX), py = sy(clampedY);
    const active = !pcaHighlight || pcaHighlight === k;
    ctx.globalAlpha = active ? (a.out ? 0.98 : 0.68) : 0.10;
    ctx.fillStyle = colOf(k);
    ctx.beginPath();
    if (offFrame) {
      ctx.moveTo(px, py - 4.5); ctx.lineTo(px + 4.5, py); ctx.lineTo(px, py + 4.5); ctx.lineTo(px - 4.5, py); ctx.closePath();
    } else {
      ctx.arc(px, py, a.out ? 4.6 : 2.9, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.strokeStyle = a.out ? ringInk : strokeInk;
    ctx.lineWidth = a.out ? 1.4 : 0.6;
    ctx.stroke();
    if (selectedAccountId === a.id) {
      ctx.globalAlpha = 1; ctx.strokeStyle = ringInk; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(px, py, 7.5, 0, Math.PI*2); ctx.stroke();
    }
    plottedPoints.push({ px, py, a });
  });
  ctx.globalAlpha = 1;

  // Layer 3: Median centroid pills with greedy vertical collision avoidance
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
      const horizOverlap = Math.abs(pills[i].cx - pills[j].cx) < (pills[i].tw + pills[j].tw) * 0.52;
      if (horizOverlap && (pills[i].cy - pills[j].cy) < 22) {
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
    ctx.beginPath(); ctx.roundRect(p.cx - p.tw/2, p.cy - 9, p.tw, 18, 9);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = colOf(p.k);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(p.tag, p.cx, p.cy);
  });

  // Biplot semantic pole labels positioned cleanly at true spatial edges
  const poles = ds.pca_poles || {pc1:{pos:[],neg:[]}, pc2:{pos:[],neg:[]}};
  const ev = ds.cluster_quality.pca_explained_variance;
  const maxP = W < 520 ? 1 : 2;
  const poleTxt = arr => (arr || []).slice(0, maxP).map(niceFeat).join(", ");
  ctx.fillStyle = styles.getPropertyValue("--muted").trim();
  ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  ctx.fillText(`↑ PC2 (${fmtPct(ev[1])}): ${poleTxt(poles.pc2.pos) || "PC2+"}`, padL, 15);
  ctx.textAlign = "left";
  ctx.fillText(`← ${poleTxt(poles.pc1.neg) || "PC1-"}`, padL, H - 10);
  ctx.textAlign = "right";
  ctx.fillText(`${poleTxt(poles.pc1.pos) || "PC1+"} → (PC1 ${fmtPct(ev[0])})`, W - padR, H - 10);
  if (W >= 500) {
    ctx.save();
    ctx.translate(14, H - padB);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "left";
    ctx.fillText(`← ${poleTxt(poles.pc2.neg) || "PC2-"}`, 0, 0);
    ctx.restore();
  }

  const legend = document.getElementById("pcaLegend");
  const order = pcaAxis === "out" ? ["OUTLIER", "INLIER"] :
    (pcaAxis === "sp" ? DATA.axes.spend_persona : pcaAxis === "pay" ? DATA.axes.payment_class : DATA.axes.trajectory_class);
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
  let rafPending = false;
  let lastMoveEvent = null;
  canvas.addEventListener("mousemove", e => {
    lastMoveEvent = e;
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      if (!lastMoveEvent) return;
      const ev = lastMoveEvent;
      const { best, rect } = findNearest(ev);
      if (!best) { tip.style.display = "none"; return; }
      const a = best.a;
      tip.innerHTML = `
        <div class="mono" style="color:var(--accent);font-weight:700;margin-bottom:4px">${esc(a.id)} ${a.out ? "· OUTLIER" : ""}</div>
        <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:6px">${badge(a.pay, a.pay_c)} ${badge(a.sp, a.sp_c)} ${badge(a.tr, a.tr_c)}</div>
        <div style="color:var(--muted);margin-bottom:4px">Spend: <strong>${fmtChf(a.spend)}/mo</strong> · Limit: <strong>${fmtChf(a.limit)}</strong> · ${esc(a.fp)}/${esc(a.seg)}</div>
        <div class="mono" style="color:var(--muted)">Drivers: ${esc(a.drv)}</div>`;
      tip.style.display = "block";
      tip.style.left = Math.min(rect.width - 325, Math.max(8, ev.clientX - rect.left + 14)) + "px";
      tip.style.top = Math.max(8, ev.clientY - rect.top - 20) + "px";
    });
  });
  canvas.addEventListener("mouseleave", () => { lastMoveEvent = null; tip.style.display = "none"; });
  canvas.addEventListener("click", e => {
    const { best } = findNearest(e);
    if (!best) return;
    selectedAccountId = best.a.id;
    renderPCA();
    applyFilter({pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, q: best.a.id});
  });
})();

function renderAlluvial(ds) {
  const contracts = ["FULL", "MINP"];
  const pays = DATA.axes.payment_class;

  const flows = {}, flowCounts = {};
  let totalW = 0;
  let hiddenRiskN = 0, hiddenRiskLim = 0, silentGoodN = 0, silentGoodSpend = 0;

  if (ds.alluvial && ds.portfolio) {
    Object.entries(ds.alluvial.counts).forEach(([key, cnt]) => {
      const sp = (ds.alluvial.spend && ds.alluvial.spend[key]) || 0;
      const w = alluvialMode === "spend" ? Math.max(1, sp) : cnt;
      flows[key] = w;
      flowCounts[key] = cnt;
      totalW += w;
    });
    hiddenRiskN = ds.portfolio.hidden_risk_count;
    hiddenRiskLim = ds.portfolio.hidden_risk_limit;
    silentGoodN = ds.portfolio.silent_good_count;
    silentGoodSpend = ds.portfolio.silent_good_spend;
  } else {
    const weight = a => alluvialMode === "spend" ? Math.max(1, a.spend) : 1;
    ds.accounts.forEach(a => {
      const c = contracts.includes(a.fp) ? a.fp : "FULL";
      const key = c + "|" + a.pay;
      const w = weight(a);
      flows[key] = (flows[key] || 0) + w;
      flowCounts[key] = (flowCounts[key] || 0) + 1;
      totalW += w;
      if (isHiddenRisk(a)) { hiddenRiskN++; hiddenRiskLim += a.limit; }
      if (c === "MINP" && a.pay === "TRANSACTOR") { silentGoodN++; silentGoodSpend += a.spend; }
    });
  }

  document.getElementById("alluvialKpis").innerHTML = `
    <div class="akpi" id="akHidden" style="border-left:3px solid var(--danger)" role="button" tabindex="0">
      <span style="color:var(--danger);font-weight:700">Hidden Risk · FULL Contract Under Stress</span>
      <strong>${hiddenRiskN} accounts · ${fmtChf(hiddenRiskLim)} limit · Click to inspect</strong>
    </div>
    <div class="akpi" id="akSilent" style="border-left:3px solid var(--ok)" role="button" tabindex="0">
      <span style="color:var(--ok);font-weight:700">Silent Good-Payers · MINP Paying Full</span>
      <strong>${silentGoodN} accounts · ${fmtChf(silentGoodSpend)}/mo · Click to inspect</strong>
    </div>`;
  document.getElementById("akHidden").onclick = () => applyFilter({fp:"", pay:"", sp:"", tr:"", out:false, watch:false, hidden:true});
  document.getElementById("akSilent").onclick = () => applyFilter({fp:"MINP", pay:"TRANSACTOR", sp:"", tr:"", out:false, watch:false, hidden:false});

  const W = 620, H = 300, leftX = 110, rightX = 355, barW = 14, padY = 16, gap = 10;
  const leftTot = {}, rightTot = {}, leftCnt = {}, rightCnt = {};
  contracts.forEach(c => { leftTot[c] = 0; leftCnt[c] = 0; });
  pays.forEach(p => { rightTot[p] = 0; rightCnt[p] = 0; });
  Object.entries(flows).forEach(([k, v]) => {
    const [c,p] = k.split("|");
    leftTot[c]+=v; rightTot[p]+=v;
    leftCnt[c]+=flowCounts[k]; rightCnt[p]+=flowCounts[k];
  });

  const usableH = H - 2*padY;
  const layNodes = (keys, totMap) => {
    const active = keys.filter(k => totMap[k] > 0);
    const minH = 12;
    const rawH = active.map(k => Math.max(minH, (totMap[k] / Math.max(1, totalW)) * (usableH - gap * Math.max(0, active.length - 1))));
    const sumH = rawH.reduce((s,v)=>s+v, 0) + gap * Math.max(0, active.length - 1);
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
      if (c === "FULL" && STRESS_PAY.has(p)) { fill = colOf(p); op = 0.78; }
      else if (c === "MINP" && p === "TRANSACTOR") { fill = colOf("TRANSACTOR"); op = 0.72; }
      const d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2} L${x2},${y2+rh} C${mx},${y2+rh} ${mx},${y1+lh} ${x1},${y1+lh} Z`;
      const valTxt = alluvialMode === "spend" ? fmtChf(v) + "/mo" : `${flowCounts[c+"|"+p]} accts`;
      svg += `<path class="alluvial-ribbon" data-fp="${esc(c)}" data-pay="${esc(p)}" d="${d}" fill="${fill}" opacity="${op}">
        <title>${esc(c)} contract → ${esc(lbl(p))}: ${esc(valTxt)} (click to filter)</title></path>`;
    });
  });

  const textCol = "var(--text)";
  contracts.forEach(c => {
    const n = L.pos[c]; if (!n) return;
    svg += `<rect x="${leftX}" y="${n.y}" width="${barW}" height="${n.h}" rx="3" fill="${c==='FULL'?'#38bdf8':'#f59e0b'}"/>`;
    svg += `<text x="${leftX-8}" y="${n.y+n.h/2}" text-anchor="end" dominant-baseline="middle" fill="${textCol}" font-size="11.5" font-weight="700">${esc(c)} (${leftCnt[c]})</text>`;
  });

  // De-crowd right-side labels (min 22px spacing + thin leader ticks if nudged)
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
    svg += `<text x="${rightX+barW+11}" y="${y}" text-anchor="start" dominant-baseline="middle" fill="${textCol}" font-size="11.5" font-weight="600">${esc(lbl(p))} (${rightCnt[p]})</text>`;
  });
  svg += "</svg>";
  document.getElementById("alluvialBox").innerHTML = svg;
  document.querySelectorAll(".alluvial-ribbon").forEach(el => {
    el.onclick = () => applyFilter({fp: el.dataset.fp, pay: el.dataset.pay, sp:"", tr:"", out:false, watch:false, hidden:false});
  });
}

function renderHeatmap(ds) {
  const rows = DATA.axes.payment_class, cols = DATA.axes.spend_persona;
  const cnt = {}, spend = {}, rowTot = {}, colTot = {};
  rows.forEach(r => { rowTot[r] = 0; cols.forEach(c => { cnt[r+"|"+c]=0; spend[r+"|"+c]=0; }); });
  cols.forEach(c => colTot[c] = 0);
  if (ds.heatmap) {
    Object.entries(ds.heatmap.counts).forEach(([key, o]) => {
      const [r, c] = key.split("|");
      if (!(key in cnt)) return;
      cnt[key] = o;
      spend[key] = (ds.heatmap.spend && ds.heatmap.spend[key]) || 0;
      rowTot[r] += o;
      colTot[c] += o;
    });
  } else {
    ds.accounts.forEach(a => {
      cnt[a.pay+"|"+a.sp]++; spend[a.pay+"|"+a.sp]+=a.spend;
      rowTot[a.pay]++; colTot[a.sp]++;
    });
  }
  const N = Math.max(1, ds.total_accounts || ds.accounts.length);
  const maxCnt = Math.max(1, ...Object.values(cnt));
  const maxSp = Math.max(1, ...Object.values(spend));

  let html = `<table><thead><tr><th>Payment \\ Persona</th>${cols.map(c => `<th style="font-size:10.5px">${esc(lbl(c).split(" ")[0])}</th>`).join("")}</tr></thead><tbody>`;
  rows.forEach(r => {
    html += `<tr><td style="font-weight:600;white-space:nowrap"><span class="dot" style="background:${colOf(r)};margin-right:6px"></span>${esc(lbl(r))}</td>`;
    cols.forEach(c => {
      const o = cnt[r+"|"+c], sp = spend[r+"|"+c];
      let text = String(o), bg = "transparent", fg = "var(--muted)", tip = `${lbl(r)} × ${lbl(c)}: ${o} accts, ${fmtChf(sp)}/mo`;
      if (hmMode === "count") {
        const ratio = o / maxCnt;
        const alpha = o === 0 ? 0.03 : 0.14 + 0.72 * ratio;
        bg = `rgba(56,189,248,${alpha.toFixed(2)})`;
        fg = o === 0 ? "var(--muted)" : (alpha > 0.45 ? "#06131f" : "var(--text)");
      } else if (hmMode === "spend") {
        text = sp === 0 ? "0" : (sp >= 1000 ? Math.round(sp/1000) + "k" : Math.round(sp));
        const ratio = sp / maxSp;
        const alpha = sp === 0 ? 0.03 : 0.14 + 0.72 * ratio;
        bg = `rgba(167,139,250,${alpha.toFixed(2)})`;
        fg = sp === 0 ? "var(--muted)" : (alpha > 0.45 ? "#0b0719" : "var(--text)");
      } else {
        const exp = (rowTot[r] * colTot[c]) / N;
        const lift = (o + 0.5) / (exp + 0.5);
        text = o < 3 ? `(${lift.toFixed(1)}×)` : `${lift.toFixed(1)}×`;
        if (o < 3) { bg = "rgba(148,163,184,0.08)"; fg = "var(--muted)"; }
        else if (lift >= 1.4) {
          const a = Math.min(0.82, 0.25 + (lift - 1.2) * 0.25);
          bg = `rgba(245,158,11,${a.toFixed(2)})`; fg = a > 0.5 ? "#111827" : "var(--text)";
        } else if (lift <= 0.75) {
          bg = "rgba(100,116,139,0.22)"; fg = "var(--muted)";
        } else {
          bg = "rgba(56,189,248,0.14)"; fg = "var(--text)";
        }
        tip += ` · Lift ${lift.toFixed(2)}× (expected ${exp.toFixed(1)})`;
      }
      html += `<td class="hm-cell" data-pay="${r}" data-sp="${c}" style="background:${bg};color:${fg}" title="${esc(tip)}">${text}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  document.getElementById("heatmapBox").innerHTML = html;
  document.querySelectorAll("#heatmapBox .hm-cell").forEach(cell => {
    cell.onclick = () => applyFilter({pay: cell.dataset.pay, sp: cell.dataset.sp, tr:"", fp:"", out:false, watch:false, hidden:false});
  });
}

function renderAudit(ds) {
  const d = ds.diagnostics;
  const items = [
    ["Statement Scale", d.statement_scale === 100 ? "100× Rappen → CHF" : "1× CHF"],
    ["Balance Scale", d.balance_scale === 100 ? "100× Rappen → CHF" : "1× CHF"],
    ["Stmt Math Exact", fmtPct(d.statement_math_ok_rate)],
    ["Missing MCC", fmtPct(d.missing_mcc_rate_organic)],
    ["Unknown Txn Code", fmtPct(d.unknown_txn_type_rate)],
    ["Reversal Rate", fmtPct(d.reversal_rate)],
    ["Out-of-Cycle Txns", fmtPct(d.out_of_cycle_txn_rate)],
    ["FX Share (Organic)", fmtPct(d.fx_share_organic)],
    ["Whale Fence", fmtChf(d.whale_fence_chf)]
  ];
  document.getElementById("auditBox").innerHTML = items.map(([k,v]) => `<div><span>${k}</span><strong>${v}</strong></div>`).join("");
  const dropped = ds.adaptive_weights.dropped_features;
  const reasons = ds.adaptive_weights.drop_reasons || {};
  document.getElementById("droppedBox").innerHTML = dropped.length
    ? `Auto-dropped degenerate/constant features (${dropped.length}): ${dropped.map(x => `<code>${esc(x)} (${esc(reasons[x] || "zero-var")})</code>`).join(" ")}`
    : `All 33 behavioral features active (zero constant columns on this dataset).`;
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

  const fkey = profileAxis === "payment_class" ? "pay" : (profileAxis === "spend_persona" ? "sp" : "tr");
  document.getElementById("profileCards").innerHTML = profs.map(p => {
    const c = colOf(p.segment);
    const fp = ds.fingerprints[p.segment] || {};
    let spDelta = "";
    if (refMap[p.segment] && refMap[p.segment].median_cycle_spend_chf > 0) {
      const pct = ((p.median_cycle_spend_chf - refMap[p.segment].median_cycle_spend_chf) / refMap[p.segment].median_cycle_spend_chf) * 100;
      spDelta = ` <span style="color:var(--accent);font-size:10.5px">(${pct>=0?"+":""}${pct.toFixed(0)}%)</span>`;
    }
    return `<div class="pcard" data-fkey="${fkey}" data-seg="${p.segment}" style="border-top-color:${c}" role="button" tabindex="0">
      <h3><span>${esc(lbl(p.segment))}</span><span style="color:${c}">${p.count} (${p.share_pct}%)</span></h3>
      <p>${esc(DATA.descriptions[p.segment] || "")}</p>
      <div class="pstats">
        <div><span>Median Spend/mo</span><strong>${fmtChf(p.median_cycle_spend_chf)}${spDelta}</strong></div>
        <div><span>Median Limit</span><strong>${fmtChf(p.median_limit_chf)}</strong></div>
        <div><span>MINP Contract</span><strong>${p.minp_contract_pct}%</strong></div>
        <div><span>Commercial Seg</span><strong>${p.commercial_pct}%</strong></div>
        <div><span>Full-Pay / Util</span><strong>${((fp.full_pay_rate||0)*100).toFixed(0)}% / ${((fp.median_utilization||0)*100).toFixed(0)}%</strong></div>
        <div><span>FX / Velocity</span><strong>${((fp.fx_txn_share||0)*100).toFixed(0)}% / ${(fp.spend_velocity_ratio||0).toFixed(2)}</strong></div>
      </div>
    </div>`;
  }).join("");
  document.querySelectorAll("#profileCards .pcard").forEach(card => {
    card.onclick = () => applyFilter({pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, [card.dataset.fkey]: card.dataset.seg});
  });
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
      const val = w[c] || 0;
      const rval = rw ? (rw[c] || 0) : null;
      const pct = (val / maxB) * 100;
      const refTick = rval !== null ? `<div class="wref" style="left:${((rval/maxB)*100).toFixed(1)}%" title="Ref weight: ${rval.toFixed(2)}"></div>` : "";
      let valStr = val === 0 ? "DROP" : val.toFixed(2);
      if (rval !== null && val > 0) {
        const dv = val - rval;
        if (Math.abs(dv) >= 0.02) valStr = `${val.toFixed(2)} (${dv>0?"+":""}${dv.toFixed(2)})`;
      }
      return `<div class="wrow">
        <span class="wname" title="${c}">${c}</span>
        <span class="wtrack"><span class="wfill" style="width:${pct.toFixed(1)}%;background:${val===0?'#475569':'var(--accent)'}"></span>${refTick}</span>
        <span class="wval" style="${val===0?'color:var(--warn)':''}">${valStr}</span>
      </div>`;
    }).join("");
    return `<div class="wblock"><div class="wblock-head"><h4>${bname.replace("_"," ")}</h4><span class="wcos">${cosTxt}</span></div>${rows}</div>`;
  }).join("");

  // Mini cross-dataset weight adaptation matrix if multiple datasets loaded
  const box = document.getElementById("weightMatrixBox");
  if (DATA.datasetOrder.length <= 1) { box.innerHTML = ""; return; }
  const bNames = Object.keys(blocks);
  const refObj = DATA.datasets[refDs || DATA.datasetOrder[0]];
  let mHtml = `<div class="hint" style="margin-bottom:6px">Cross-Dataset Weight Adaptation (active features &amp; block cosine vs <strong>${esc(refObj.name)}</strong>)</div><table><thead><tr><th>Dataset</th>${bNames.map(b=>`<th>${b.replace("_"," ")}</th>`).join("")}</tr></thead><tbody>`;
  DATA.datasetOrder.forEach(name => {
    const dObj = DATA.datasets[name];
    const dw = dObj.adaptive_weights.feature_weights;
    const bw = refObj.adaptive_weights.feature_weights;
    mHtml += `<tr><td style="font-weight:${name===currentDs?700:500}">${esc(name)}</td>`;
    bNames.forEach(b => {
      const cols = blocks[b];
      const act = cols.filter(c => (dw[c]||0) > 0).length;
      let dot=0, na=0, nb=0;
      cols.forEach(c => { const x=dw[c]||0, y=bw[c]||0; dot+=x*y; na+=x*x; nb+=y*y; });
      const cos = (na > 0 && nb > 0) ? dot / (Math.sqrt(na)*Math.sqrt(nb)) : 0;
      const ratio = act / cols.length;
      const bg = ratio < 0.5 ? "rgba(245,158,11,0.22)" : "rgba(16,185,129,0.14)";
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
    ["1.8× CHF Scale Invariance (min of Pay/Spend/Traj)", Math.min(b.scale_invariance_pay, b.scale_invariance_spend, b.scale_invariance_traj)],
    ["Zero Static Contract Leakage Agreement", b.static_leakage_agreement],
    ["Clean vs Dirty Noise Invariance (Pay)", b.noise_invariance_pay],
    ["Clean vs Dirty Noise Invariance (Spend)", b.noise_invariance_spend],
    ["Clean vs Dirty Noise Invariance (Trajectory)", b.noise_invariance_traj]
  ];
  document.getElementById("invarianceGauges").innerHTML = `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px">` +
    gauges.map(([name, val]) => `<div style="background:var(--stat-bg);border:1px solid var(--border);border-radius:8px;padding:9px 12px">
      <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:5px"><span>${name}</span><strong style="color:var(--ok)">${fmtPct(val)}</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${(val*100).toFixed(1)}%;background:var(--ok)"></div></div>
    </div>`).join("") + `</div>`;

  // SVG 5-world dot-range bullet chart [0.45 .. 1.00] including Payment ARI + jitter for overlaps
  const W = 780, rowH = 34, topPad = 24, leftPad = 145, rightPad = 24;
  const H = topPad + b.worlds.length * rowH + 22;
  const sx = v => leftPad + ((Math.max(0.45, Math.min(1.0, v)) - 0.45) / 0.55) * (W - leftPad - rightPad);
  const metrics = [
    ["payment_macro_f1", "Pay F1", "#38bdf8", -4],
    ["payment_ari", "Pay ARI", "#0ea5e9", 4],
    ["spend_ari", "Spend ARI", "#a78bfa", -4],
    ["trajectory_macro_f1", "Traj F1", "#34d399", 4],
    ["attrition_recall", "Attr Rec", "#fbbf24", -2],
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
    const xMin = sx(Math.min(...vals)), xMax = sx(Math.max(...vals));
    svg += `<text x="${leftPad-10}" y="${y}" text-anchor="end" dominant-baseline="middle" fill="var(--text)" font-size="11.5" font-weight="600">${esc(w.scenario)}</text>`;
    svg += `<line x1="${xMin}" y1="${y}" x2="${xMax}" y2="${y}" stroke="var(--muted)" stroke-width="2" opacity="0.45"/>`;
    metrics.forEach(([key, name, col, dy]) => {
      svg += `<circle cx="${sx(w[key])}" cy="${y + dy}" r="4.5" fill="${col}" stroke="var(--surface)" stroke-width="1.2"><title>${esc(w.scenario)} · ${esc(name)}: ${w[key].toFixed(3)}</title></circle>`;
    });
  });
  svg += "</svg>";
  const leg = metrics.map(([, name, col]) => `<span class="leg-chip" style="cursor:default"><span class="dot" style="background:${col}"></span>${name}</span>`).join("");
  document.getElementById("benchmarkDotPlot").innerHTML = svg + `<div class="legend" style="margin-top:4px">${leg}</div>`;

  let html = `<thead><tr>
    <th>Shift Scenario</th><th class="num">N</th><th class="num">Pay F1</th><th class="num">Pay ARI</th>
    <th class="num">Spend ARI</th><th class="num">Spend NMI</th><th class="num">Traj F1</th>
    <th class="num">Attr Rec/Prec</th><th class="num">Stress Rec/Prec</th>
  </tr></thead><tbody>`;
  b.worlds.forEach(w => {
    const ap = w.attrition_precision !== undefined ? fmtPct(w.attrition_precision) : "—";
    const sp = w.emerging_stress_precision !== undefined ? fmtPct(w.emerging_stress_precision) : "—";
    html += `<tr>
      <td style="font-weight:700">${esc(w.scenario)}</td>
      <td class="num">${w.n_accounts}</td>
      <td class="num">${w.payment_macro_f1.toFixed(3)}</td>
      <td class="num">${w.payment_ari.toFixed(3)}</td>
      <td class="num">${w.spend_ari.toFixed(3)}</td>
      <td class="num">${w.spend_nmi.toFixed(3)}</td>
      <td class="num">${w.trajectory_macro_f1.toFixed(3)}</td>
      <td class="num">${fmtPct(w.attrition_recall)} / ${ap}</td>
      <td class="num">${fmtPct(w.emerging_stress_recall)} / ${sp}</td>
    </tr>`;
  });
  html += "</tbody>";
  document.getElementById("benchmarkTable").innerHTML = html;
}

function renderExplorer() {
  const ds = DATA.datasets[currentDs];
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const fp = document.getElementById("fPay").value;
  const fs = document.getElementById("fSp").value;
  const ft = document.getElementById("fTr").value;
  const fcon = document.getElementById("fFp").value;
  const fo = document.getElementById("fOut").checked;
  const fw = document.getElementById("fWatch").checked;
  const fh = document.getElementById("fHidden").checked;

  const filtered = ds.accounts.filter(a =>
    (!fp || a.pay === fp) &&
    (!fs || a.sp === fs) &&
    (!ft || a.tr === ft) &&
    (!fcon || a.fp === fcon) &&
    (!fo || a.out) &&
    (!fw || isWatch(a)) &&
    (!fh || isHiddenRisk(a)) &&
    (!q || a.id.toLowerCase().includes(q) || a.drv.toLowerCase().includes(q))
  );
  lastFiltered = filtered;

  const riskScore = x => (x.pay === "DELINQUENT_DISTRESSED" ? 3 : x.tr === "EMERGING_STRESS" ? 2 : x.tr === "SILENT_ATTRITION" ? 1 : 0);
  filtered.sort((a, b) => {
    if (sortCol === "spend") return sortDir * (a.spend - b.spend);
    if (sortCol === "limit") return sortDir * (a.limit - b.limit);
    if (sortCol === "util") return sortDir * ((a.util || 0) - (b.util || 0));
    return (riskScore(b) - riskScore(a)) || (b.spend - a.spend);
  });

  const banner = document.getElementById("sampledBanner");
  if (ds.sampled) {
    const totN = (ds.total_accounts || ds.accounts.length).toLocaleString();
    banner.style.display = "block";
    banner.textContent = `Embedded Explorer sample: showing ${ds.accounts.length.toLocaleString()} of ${totN} accounts (all priority watchlist & outliers preserved, plus stratified sample). All KPIs, charts & profiles reflect 100% of ${totN} accounts; full table is in classifications.csv.`;
  } else {
    banner.style.display = "none";
  }

  const filtSpend = filtered.reduce((s, a) => s + a.spend, 0);
  const filtLimit = filtered.reduce((s, a) => s + a.limit, 0);
  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  if (explorerPage >= totalPages) explorerPage = totalPages - 1;
  const startIdx = explorerPage * PAGE_SIZE;
  const shown = filtered.slice(startIdx, startIdx + PAGE_SIZE);
  const rangeTxt = filtered.length ? `${startIdx + 1}–${startIdx + shown.length}` : "0";
  document.getElementById("explorerCount").textContent =
    `Showing ${rangeTxt} of ${filtered.length} matching accounts · Spend: ${fmtChf(filtSpend)}/mo · Limit: ${fmtChf(filtLimit)}`;

  const chips = [];
  if (fp) chips.push(["Payment: " + lbl(fp), {pay:""}]);
  if (fs) chips.push(["Spend: " + lbl(fs), {sp:""}]);
  if (ft) chips.push(["Trajectory: " + lbl(ft), {tr:""}]);
  if (fcon) chips.push(["Contract: " + fcon, {fp:""}]);
  if (fo) chips.push(["Outliers only", {out:false}]);
  if (fw) chips.push(["Watchlist only", {watch:false}]);
  if (fh) chips.push(["Hidden Risk: FULL + Stressed Payment", {hidden:false}]);
  if (q) chips.push([`Search: "${q}"`, {q:""}]);

  const chipBox = document.getElementById("activeChips");
  chipBox.innerHTML = chips.map(([txt], i) => `<span class="fchip" data-idx="${i}">${esc(txt)} &times;</span>`).join("") +
    (chips.length ? `<button class="btn-outline" id="clearFiltersBtn" style="padding:3px 9px;font-size:11px">Clear all</button>` : "");
  chipBox.querySelectorAll(".fchip").forEach(el => {
    el.onclick = () => applyFilter(chips[Number(el.dataset.idx)][1], {scroll:false});
  });
  const cb = document.getElementById("clearFiltersBtn");
  if (cb) cb.onclick = clearFilters;

  document.getElementById("explorerBody").innerHTML = shown.map(a => `<tr>
    <td class="mono">${esc(a.id)} ${a.out ? '<span class="pill" style="background:#f43f5e22;color:var(--danger)">OUT</span>' : ''}</td>
    <td>${badge(a.pay, a.pay_c)}</td>
    <td>${badge(a.sp, a.sp_c)}</td>
    <td>${badge(a.tr, a.tr_c)}</td>
    <td class="num">${fmtChf(a.spend)}</td>
    <td class="num">${fmtChf(a.limit)}</td>
    <td class="num mono" title="Median Util / Median Pay Ratio / Missed-Late Rate">${((a.util||0)*100).toFixed(0)}% · ${((a.payr||0)*100).toFixed(0)}% · ${((a.late||0)*100).toFixed(0)}%</td>
    <td class="mono" title="${esc(a.fp)} / ${esc(a.seg)} / ${esc(a.prod)}">${esc(a.fp)}/${esc(a.seg.slice(0,4))}</td>
    <td class="mono" style="color:var(--muted);white-space:normal;min-width:220px;line-height:1.35">${esc(a.drv)}</td>
  </tr>`).join("");

  const pagerBar = document.getElementById("pagerBar");
  if (filtered.length > PAGE_SIZE) {
    pagerBar.style.display = "flex";
    document.getElementById("prevPageBtn").disabled = explorerPage <= 0;
    document.getElementById("nextPageBtn").disabled = explorerPage >= totalPages - 1;
    document.getElementById("pageInfo").textContent = `Page ${explorerPage + 1} of ${totalPages}`;
  } else {
    pagerBar.style.display = "none";
  }
}

function exportFilteredCsv() {
  const cols = ["account_id","payment_class","payment_conf","spend_persona","spend_conf","trajectory_class","trajectory_conf","is_outlier","mean_cycle_spend_chf","credit_limit_chf","median_utilization","median_pay_ratio","full_pay_rate","missed_or_late_rate","pay_ratio_delta","spend_velocity_ratio","fixed_payment_code","segment_code","product","top_drivers"];
  const escCsv = v => {
    let s = String(v ?? "");
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [cols.join(",")];
  lastFiltered.forEach(a => {
    lines.push([a.id,a.pay,a.pay_c,a.sp,a.sp_c,a.tr,a.tr_c,a.out,a.spend,a.limit,a.util,a.payr,a.fpr,a.late,a.pdel,a.svel,a.fp,a.seg,a.prod,a.drv].map(escCsv).join(","));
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

function renderAll() {
  document.querySelectorAll(".ds-pill").forEach(b => b.classList.toggle("active", b.textContent === currentDs));
  const ds = DATA.datasets[currentDs];
  const refTxt = (refDs && refDs !== currentDs) ? ` · Compared vs: ${refDs}` : "";
  document.getElementById("printMeta").textContent = `Active Dataset: ${currentDs}${refTxt} · Generated: ${new Date().toISOString().slice(0,16)}Z`;
  renderKPIs(ds);
  renderShiftStrip();
  renderAxes(ds);
  renderPCA();
  renderAlluvial(ds);
  renderHeatmap(ds);
  renderAudit(ds);
  renderProfiles();
  renderWeights(ds);
  renderExplorer();
}

initControls();
renderAll();
</script>
</body>
</html>
"""
