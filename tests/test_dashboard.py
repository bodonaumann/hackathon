from __future__ import annotations

from pathlib import Path

from hackathon.cli import main as cli_main
from hackathon.contract import load_dataset
from hackathon.model import CustomerClassifier
from hackathon.report import render_dashboard_html
from hackathon.synth.generate import generate_dataset


def test_render_dashboard_html_embeds_profiles_pca_weights_and_accounts(tmp_path: Path) -> None:
    ds_dir = tmp_path / "base"
    generate_dataset(customers_n=60, months=12, end_ym="2026-11", seed=55, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=55).fit_predict(bundle)

    html = render_dashboard_html(datasets={"baseline": (bundle, result)})
    assert html.startswith("<!DOCTYPE html>")
    assert "Swiss Card Behavioral" in html
    assert "pcaCanvas" in html
    assert "pca_poles" in html
    assert "alluvialBox" in html
    assert "shiftStripBox" in html
    assert "exportCsvBtn" in html
    assert "feature_weights" in html
    assert "TRANSACTOR" in html
    assert "EVERYDAY_DOMESTIC" in html
    # Must be self-contained (zero external CDN script/stylesheet links)
    assert "https://cdn." not in html
    assert "unpkg.com" not in html


def test_cli_also_generates_dashboard_html(tmp_path: Path) -> None:
    ds_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    generate_dataset(customers_n=50, months=12, end_ym="2026-11", seed=88, out_dir=ds_dir)
    rc = cli_main(["--in", str(ds_dir), "--out", str(out_dir)])
    assert rc == 0
    dash_p = out_dir / "dashboard.html"
    assert dash_p.exists()
    content = dash_p.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "pcaCanvas" in content
