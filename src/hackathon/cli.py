"""Production CLI for 3-axis Swiss credit-card customer classification and diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hackathon.contract import load_dataset
from hackathon.model import CustomerClassifier
from hackathon.report import render_dashboard_html


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hackathon-classify",
        description="Classify Swiss credit-card accounts across payment, spend, and trajectory axes.",
    )
    parser.add_argument("--in", dest="input_path", required=True, help="Input CSV folder or .zip")
    parser.add_argument("--out", dest="output_dir", required=True, help="Output folder")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic model seed")
    return parser


def _render_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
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
        ("payment_class", "## 2. Payment Behavior"),
        ("spend_persona", "## 3. Spend & Usage Persona"),
        ("trajectory_class", "## 4. Temporal Trajectory (Drift)"),
    )
    for axis_key, heading in axis_titles:
        sub = profiles[profiles["axis"] == axis_key].drop(columns=["axis"])
        lines.append(heading)
        lines.append("")
        lines.append(_render_markdown_table(sub))
        lines.append("")

    # Watchlist: highest-confidence EMERGING_STRESS / DELINQUENT_DISTRESSED / SILENT_ATTRITION
    watch = preds[
        preds["trajectory_class"].isin({"EMERGING_STRESS", "SILENT_ATTRITION"})
        | (preds["payment_class"] == "DELINQUENT_DISTRESSED")
    ].sort_values(["trajectory_conf", "payment_conf"], ascending=False)
    lines.append("## 5. Priority Drift & Stress Watchlist (Top 10)")
    lines.append("")
    if not watch.empty:
        top10 = watch.head(10).reset_index()[
            [
                "account_id",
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
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(in_path)
    result = CustomerClassifier(seed=args.seed).fit_predict(bundle)

    result.predictions.reset_index().to_csv(out_dir / "classifications.csv", index=False)
    result.segment_profiles.to_csv(out_dir / "segment_profiles.csv", index=False)

    diag_payload = {
        "input": str(in_path),
        "diagnostics": bundle.diagnostics.to_dict(),
        "cluster_quality": result.cluster_quality.to_dict(),
        "adaptive_weights": result.adaptive_weights.to_dict(),
    }
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diag_payload, indent=2), encoding="utf-8"
    )

    summary_md = _render_summary_md(
        in_path,
        bundle.diagnostics.to_dict(),
        result.adaptive_weights.to_dict(),
        result.predictions,
        result.segment_profiles,
    )
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    dash_html = render_dashboard_html(datasets={in_path.name: (bundle, result)})
    (out_dir / "dashboard.html").write_text(dash_html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
