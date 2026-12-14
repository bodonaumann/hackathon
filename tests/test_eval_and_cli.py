from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from hackathon.cli import main as cli_main
from hackathon.eval import run_multiworld_benchmark
from hackathon.synth.generate import generate_dataset


def test_cli_end_to_end_writes_classifications_diagnostics_and_summary(tmp_path: Path) -> None:
    ds_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    generate_dataset(customers_n=60, months=12, end_ym="2026-11", seed=123, out_dir=ds_dir)

    rc = cli_main(["--in", str(ds_dir), "--out", str(out_dir)])
    assert rc == 0

    cls_p = out_dir / "classifications.csv"
    diag_p = out_dir / "diagnostics.json"
    sum_p = out_dir / "summary.md"
    assert cls_p.exists()
    assert diag_p.exists()
    assert sum_p.exists()

    cls_df = pd.read_csv(cls_p)
    assert len(cls_df) == 60
    assert {
        "account_id",
        "payment_class",
        "payment_conf",
        "spend_persona",
        "spend_conf",
        "trajectory_class",
        "trajectory_conf",
        "is_outlier",
        "top_drivers",
    } <= set(cls_df.columns)

    diag = json.loads(diag_p.read_text(encoding="utf-8"))
    assert diag["diagnostics"]["statement_scale"] == 100.0
    assert "feature_weights" in diag["adaptive_weights"]

    summary = sum_p.read_text(encoding="utf-8")
    assert "Payment Behavior" in summary
    assert "Spend & Usage Persona" in summary
    assert "Temporal Trajectory" in summary


def test_multiworld_benchmark_enforces_invariance_and_cross_world_bars() -> None:
    report = run_multiworld_benchmark(customers=160, months=12, seed=404)
    assert len(report.worlds) == 5
    assert report.static_leakage_agreement == 1.0
    assert report.scale_invariance_pay >= 0.98
    assert report.scale_invariance_spend >= 0.95
    assert report.scale_invariance_traj >= 0.95
    assert report.noise_invariance_pay >= 0.90
    assert report.noise_invariance_spend >= 0.85

    mean_pay_f1 = sum(w.payment_macro_f1 for w in report.worlds) / len(report.worlds)
    mean_spend_ari = sum(w.spend_ari for w in report.worlds) / len(report.worlds)
    mean_traj_f1 = sum(w.trajectory_macro_f1 for w in report.worlds) / len(report.worlds)
    assert mean_pay_f1 >= 0.75, f"mean payment macro-F1 {mean_pay_f1:.3f}"
    assert mean_spend_ari >= 0.80, f"mean spend ARI {mean_spend_ari:.3f}"
    assert mean_traj_f1 >= 0.80, f"mean trajectory macro-F1 {mean_traj_f1:.3f}"
