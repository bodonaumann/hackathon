"""Production CLI for 3-axis Swiss credit-card customer classification and diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from hackathon.contract import DataContractError, load_dataset
from hackathon.contract.loader import resolve_wallet_ids
from hackathon.features.extract import extract_features
from hackathon.model import CustomerClassifier
from hackathon.model.account_gmm import fit_gmm, predict_gmm, profile_migration
from hackathon.report import render_dashboard_html
from hackathon.store.protocol import (
    CARD_USED_LABEL,
    TOKEN_USED_LABEL,
    derive_card_product_strategy,
    resolve_primary_card_product,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hackathon-classify",
        description="Classify Swiss credit-card accounts across payment, spend, and trajectory axes.",
    )
    parser.add_argument("--in", dest="input_path", required=True, help="Input CSV folder or .zip")
    parser.add_argument("--out", dest="output_dir", required=True, help="Output folder")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic model seed")
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Skip generating interactive dashboard.html (recommended for large batch runs)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train-gmm", action="store_true", help="Fit and save account_gmm.json")
    group.add_argument("--apply-gmm", type=Path, help="Score with a saved account GMM")
    return parser


def _escape_md_cell(val: object) -> str:
    return (
        str(val)
        .replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("|", r"\|")
    )


def _render_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(_escape_md_cell(c) for c in cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_escape_md_cell(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _render_summary_md(
    input_path: Path,
    diag_dict: dict[str, object],
    weights_dict: dict[str, object],
    preds: pd.DataFrame,
    profiles: pd.DataFrame,
) -> str:
    lines: list[str] = [
        f"# Classification Executive Summary — `{input_path.name}`",
        "",
        "## 1. Data Contract & Noise Diagnostics",
        f"- Accounts classified: **{len(preds)}**",
        (f"- Detected monetary scales: statement=`{diag_dict['statement_scale']}x`, "
        f"balance=`{diag_dict['balance_scale']}x`"),
        f"- Statement accounting reconciliation: **{diag_dict['statement_math_ok_rate']:.1%}**",
        (f"- Missing MCC (organic): `{diag_dict['missing_mcc_rate_organic']:.2%}`, "
        f"Unknown txn codes: `{diag_dict['unknown_txn_type_rate']:.2%}`, "
        f"Reversals: `{diag_dict['reversal_rate']:.2%}`"),
        (f"- Whale spikes Winsorized: **{diag_dict['whale_spike_count']}** "
        f"(data-derived fence CHF `{diag_dict['whale_fence_chf']}`)"),
        f"- Dropped constant features: `{weights_dict['dropped_features']}`",
        "",
    ]

    axis_titles = (
        ("customer_segment", "## 2. Customer Segmentation (6 Core Segments)"),
        ("payment_class", "## 3. Payment Behavior"),
        ("spend_persona", "## 4. Spend & Usage Persona"),
        ("trajectory_class", "## 5. Temporal Trajectory (Drift)"),
    )
    for axis_key, heading in axis_titles:
        sub = profiles[profiles["axis"] == axis_key].drop(columns=["axis"])
        lines.append(heading)
        lines.append("")
        lines.append(_render_markdown_table(sub))
        lines.append("")

    # Watchlist: highest-confidence EMERGING_STRESS / DELINQUENT_DISTRESSED / SILENT_ATTRITION / REVOLVER
    watch = preds[
        preds["trajectory_class"].isin({"EMERGING_STRESS", "SILENT_ATTRITION"})
        | (preds["payment_class"] == "DELINQUENT_DISTRESSED")
        | preds["customer_segment"].isin({"REVOLVER", "DECLINING_ACTIVITY"})
    ].sort_values(["trajectory_conf", "payment_conf"], ascending=False)
    lines.append("## 6. Priority Drift & Stress Watchlist (Top 10)")
    lines.append("")
    if not watch.empty:
        top10 = watch.head(10).reset_index()[
            [
                "account_id",
                "customer_segment",
                "payment_class",
                "spend_persona",
                "trajectory_class",
                "is_outlier",
                "top_drivers",
            ]
        ]
        lines.append(_render_markdown_table(top10))
    else:
        lines.append("_No accounts flagged._")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_path = Path(args.input_path)
    out_dir = Path(args.output_dir)

    try:
        bundle = load_dataset(in_path)
        result = CustomerClassifier(seed=args.seed).fit_predict(bundle)
    except (DataContractError, zipfile.BadZipFile, FileNotFoundError) as exc:
        print(f"hackathon-classify: error: {exc}", file=sys.stderr)
        return 2

    diag_dict = bundle.diagnostics.to_dict()
    weights_dict = result.adaptive_weights.to_dict()
    diag_payload = {
        "input": str(in_path),
        "diagnostics": diag_dict,
        "cluster_quality": result.cluster_quality.to_dict(),
        "adaptive_weights": weights_dict,
    }
    account_model = None
    if args.train_gmm or args.apply_gmm:
        try:
            account_model = (
                fit_gmm(result.feature_matrix, args.seed, covariance_type="tied", robust=True)
                if args.train_gmm
                else json.loads(args.apply_gmm.read_text(encoding="utf-8"))
            )
            clusters, metrics = predict_gmm(result.feature_matrix, account_model)
        except (ValueError, TypeError, OSError) as exc:
            print(f"hackathon-classify: error: {exc}", file=sys.stderr)
            return 2
        result.predictions[clusters.columns] = clusters
        migration = profile_migration(bundle)
        result.predictions[migration.columns] = migration
        diag_payload["account_gmm"] = metrics
    summary_md = _render_summary_md(
        in_path,
        diag_dict,
        weights_dict,
        result.predictions,
        result.segment_profiles,
    )
    dash_html = (
        None
        if args.no_dashboard
        else render_dashboard_html(datasets={in_path.name: (bundle, result)})
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp-classify-", dir=out_dir) as tmp:
        stage = Path(tmp)
        staged_files: list[str] = [
            "classifications.csv",
            "segment_profiles.csv",
            "diagnostics.json",
            "summary.md",
        ]
        cls_df = result.predictions.reset_index()
        if not bundle.accounts.empty and {"account_id", "customer_id"} <= set(bundle.accounts.columns):
            cid_map = (
                bundle.accounts[["account_id", "customer_id"]]
                .drop_duplicates(subset=["account_id"])
                .set_index("account_id")["customer_id"]
            )
            cls_df.insert(1, "customer_id", cls_df["account_id"].map(cid_map).fillna(""))
        tok_aids: set[str] = set()
        if not bundle.transactions.empty and "account_id" in bundle.transactions.columns:
            tx_df = bundle.transactions
            org_tx = (
                tx_df[tx_df["txn_role"].astype(str) == "organic_spend"]
                if "txn_role" in tx_df.columns
                else tx_df
            )
            if not org_tx.empty:
                wids = resolve_wallet_ids(org_tx)
                tok_aids = set(
                    org_tx.loc[wids != "", "account_id"].astype(str).str.strip()
                ) - {""}
        cls_df["Token_used"] = cls_df["account_id"].astype(str).str.strip().isin(tok_aids)
        cls_df["token_status"] = cls_df["Token_used"].map(
            lambda used: TOKEN_USED_LABEL if used else CARD_USED_LABEL
        )

        feat_df = result.feature_matrix
        ctx_raw = getattr(result, "profile_context", None)
        ctx_df = ctx_raw if ctx_raw is not None else extract_features(bundle).profile_context
        cards_by_aid: dict[str, list[dict[str, object]]] = {}
        if not bundle.cards.empty and "account_id" in bundle.cards.columns:
            for crow in bundle.cards.to_dict(orient="records"):
                aid_k = str(crow.get("account_id") or "").strip()
                if aid_k:
                    cards_by_aid.setdefault(aid_k, []).append(crow)
        man_st_by_aid: dict[str, str] = {}
        if not bundle.accounts.empty and {"account_id", "manual_status_code"} <= set(bundle.accounts.columns):
            man_st_by_aid = {
                str(a): str(st or "").strip().upper()
                for a, st in zip(
                    bundle.accounts["account_id"],
                    bundle.accounts["manual_status_code"],
                    strict=False,
                )
            }

        c_prods: list[str] = []
        upg_prods: list[str] = []
        risks: list[str] = []
        opps: list[str] = []
        risk_opps: list[str] = []
        offers: list[str] = []
        strategies: list[str] = []
        for r_dict in cls_df.to_dict(orient="records"):
            aid_s = str(r_dict.get("account_id") or "").strip()
            fb_prod = str(ctx_df.loc[aid_s, "product"]) if aid_s in ctx_df.index else "Classic"
            p_curr, _ = resolve_primary_card_product(cards_by_aid.get(aid_s, []), fallback=fb_prod)
            util_v = float(feat_df.loc[aid_s, "median_utilization"]) if aid_s in feat_df.index else 0.0
            late_v = float(feat_df.loc[aid_s, "missed_or_late_rate"]) if aid_s in feat_df.index else 0.0
            fp_v = str(ctx_df.loc[aid_s, "fixed_payment_code"]) if aid_s in ctx_df.index else "FULL"
            strat = derive_card_product_strategy(
                product=p_curr,
                customer_segment=str(r_dict.get("customer_segment") or "DINING_EVERYDAY"),
                payment_class=str(r_dict.get("payment_class") or "TRANSACTOR"),
                spend_persona=str(r_dict.get("spend_persona") or "EVERYDAY_DOMESTIC"),
                trajectory_class=str(r_dict.get("trajectory_class") or "STABLE"),
                utilization=util_v,
                missed_or_late_rate=late_v,
                fixed_payment_code=fp_v,
                is_closed=(man_st_by_aid.get(aid_s, "") == "CLOS"),
            )
            c_prods.append(strat["current_product"])
            upg_prods.append(strat["upgrade_target_product"])
            risks.append(strat["risk"])
            opps.append(strat["opportunity"])
            risk_opps.append(strat["risk_or_opportunity"])
            offers.append(strat["campaign_offer"])
            strategies.append(strat["retention_upsell_strategy"])
        cls_df["card_product"] = c_prods
        cls_df["upgrade_target_product"] = upg_prods
        cls_df["risk"] = risks
        cls_df["opportunity"] = opps
        cls_df["risk_or_opportunity"] = risk_opps
        cls_df["campaign_offer"] = offers
        cls_df["retention_upsell_strategy"] = strategies
        cls_df.to_csv(stage / "classifications.csv", index=False)
        result.segment_profiles.to_csv(stage / "segment_profiles.csv", index=False)
        (stage / "diagnostics.json").write_text(
            json.dumps(diag_payload, indent=2), encoding="utf-8"
        )
        (stage / "summary.md").write_text(summary_md, encoding="utf-8")
        if args.train_gmm:
            (stage / "account_gmm.json").write_text(
                json.dumps(account_model, indent=2, allow_nan=False), encoding="utf-8"
            )
            staged_files.append("account_gmm.json")
        if dash_html is not None:
            (stage / "dashboard.html").write_text(dash_html, encoding="utf-8")
            staged_files.append("dashboard.html")

        for fname in staged_files:
            os.replace(stage / fname, out_dir / fname)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
