from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from hackathon.cli import _render_markdown_table
from hackathon.cli import main as cli_main
from hackathon.contract import load_dataset
from hackathon.model import CustomerClassifier
from hackathon.report import render_dashboard_html
from hackathon.synth.generate import generate_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_embedded_data(html: str) -> dict:
    m = re.search(r"const DATA = (\{.*?\});\n", html, flags=re.DOTALL)
    assert m is not None, "const DATA payload not found in HTML"
    raw = m.group(1).replace("<\\/", "</").replace("<\\!--", "<!--")
    return json.loads(raw)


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
    # Progressive disclosure tabs & plain-English self-explanatory UX (Issue #1)
    assert "tab-overview" in html
    assert "tab-customers" in html
    assert "tab-technical" in html
    assert "heroTakeaway" in html
    assert "why" in html  # plain-English per-account explanation
    # Issue #2: 6 Canonical Customer Segments featured in dashboard
    assert "HIGH_VALUE_HIGH_ENGAGEMENT" in html
    assert "FREQUENT_SHOPPERS" in html
    assert "TRAVEL_ORIENTED" in html
    assert "DINING_EVERYDAY" in html
    assert "DECLINING_ACTIVITY" in html
    assert "REVOLVER" in html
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


def test_cli_no_dashboard_skips_html_and_returns_zero(tmp_path: Path) -> None:
    ds_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    generate_dataset(customers_n=40, months=12, end_ym="2026-11", seed=91, out_dir=ds_dir)
    rc = cli_main(["--in", str(ds_dir), "--out", str(out_dir), "--no-dashboard"])
    assert rc == 0
    assert (out_dir / "classifications.csv").exists()
    assert (out_dir / "segment_profiles.csv").exists()
    assert (out_dir / "diagnostics.json").exists()
    assert (out_dir / "summary.md").exists()
    assert not (out_dir / "dashboard.html").exists()


def test_cli_invalid_or_missing_input_returns_exit_2_without_partial_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Missing path
    out1 = tmp_path / "out_missing"
    rc1 = cli_main(["--in", str(tmp_path / "does_not_exist"), "--out", str(out1)])
    assert rc1 == 2
    err1 = capsys.readouterr().err
    assert err1.strip()
    assert "Traceback" not in err1
    assert not out1.exists() or not list(out1.iterdir())

    # 2. Corrupt zip
    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not a zip archive")
    out2 = tmp_path / "out_badzip"
    rc2 = cli_main(["--in", str(bad_zip), "--out", str(out2)])
    assert rc2 == 2
    err2 = capsys.readouterr().err
    assert err2.strip()
    assert "Traceback" not in err2
    assert not out2.exists() or not list(out2.iterdir())

    # 3. Incomplete folder (DataContractError)
    empty_in = tmp_path / "empty_in"
    empty_in.mkdir()
    out3 = tmp_path / "out_contract"
    rc3 = cli_main(["--in", str(empty_in), "--out", str(out3)])
    assert rc3 == 2
    err3 = capsys.readouterr().err
    assert err3.strip()
    assert "Traceback" not in err3
    assert not out3.exists() or not list(out3.iterdir())


def test_markdown_table_escapes_pipes_and_newlines() -> None:
    df = pd.DataFrame([{"col|1": "a|b\nc\r\nd", "ok": "plain"}])
    md = _render_markdown_table(df)
    lines = md.splitlines()
    assert len(lines) == 3
    assert r"col\|1" in lines[0]
    assert r"a\|b c d" in lines[2]


def test_dashboard_sampling_cap_preserves_exact_portfolio_totals(tmp_path: Path) -> None:
    ds_dir = tmp_path / "sample_ds"
    generate_dataset(customers_n=60, months=12, end_ym="2026-11", seed=77, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=77).fit_predict(bundle)

    html = render_dashboard_html(datasets={"baseline": (bundle, result)}, max_accounts=20)
    data = _extract_embedded_data(html)
    ds = data["datasets"]["baseline"]

    assert len(ds["accounts"]) == 20
    assert ds["sampled"] is True
    assert ds["total_accounts"] == 60
    assert sum(ds["heatmap"]["counts"].values()) == 60
    assert sum(ds["alluvial"]["counts"].values()) == 60
    assert "sampledBanner" in html
    assert "showAllBtn" not in html
    assert "prevPageBtn" in html
    assert "nextPageBtn" in html
    assert "requestAnimationFrame" in html

    # Unsampled case
    html_full = render_dashboard_html(datasets={"baseline": (bundle, result)}, max_accounts=2500)
    ds_full = _extract_embedded_data(html_full)["datasets"]["baseline"]
    assert len(ds_full["accounts"]) == 60
    assert ds_full["sampled"] is False
    assert ds_full["total_accounts"] == 60


def test_dashboard_security_escapes_html_comment_and_csv_formula_injection(tmp_path: Path) -> None:
    ds_dir = tmp_path / "sec_ds"
    generate_dataset(customers_n=30, months=12, end_ym="2026-11", seed=42, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=42).fit_predict(bundle)

    html = render_dashboard_html(datasets={"ds<!--inject": (bundle, result)})
    m = re.search(r"const DATA = (\{.*?\});\n", html, flags=re.DOTALL)
    assert m is not None
    raw_blob = m.group(1)
    assert "<!--" not in raw_blob
    assert "<\\!--" in raw_blob

    # CSV formula injection guard & RFC-4180 quoting
    assert r"/^[=+\-@\t\r]/" in html
    assert r'/[",\r\n]/' in html

    # XSS escaping in SVG titles and droppedBox
    assert "<title>${esc(c)} contract" in html
    assert "<title>${esc(w.scenario)}" in html
    assert "<code>${esc(x)} (${esc(reasons[x]" in html


def test_nginx_and_compose_hardening() -> None:
    nginx_conf = (REPO_ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert "listen 8080;" in nginx_conf
    assert "listen 80;" not in nginx_conf
    assert "server_tokens off;" in nginx_conf
    assert "gzip_vary on;" in nginx_conf
    assert "Permissions-Policy" in nginx_conf
    assert "limit_except GET HEAD" in nginx_conf
    assert "=404" in nginx_conf
    assert "try_files $uri $uri/ /index.html;" not in nginx_conf

    compose = (REPO_ROOT / "docker" / "docker-compose.dashboard.yml").read_text(encoding="utf-8")
    assert "nginxinc/nginx-unprivileged:1.27-alpine" in compose
    assert "cap_add" not in compose
    assert "cap_drop:" in compose
    assert "loadbalancer.server.port=8080" in compose
    assert "healthcheck:" in compose
    assert "http://127.0.0.1:8080/healthz" in compose
    assert "mem_limit: 128m" in compose
    assert 'cpus: "0.5"' in compose
    assert "pids_limit: 64" in compose
    assert "logging:" in compose
    assert "json-file" in compose


def test_dashboard_reuses_profile_context_without_duplicate_extract_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from hackathon.features.extract import extract_features
    from hackathon.report import dashboard as dash_mod

    ds_dir = tmp_path / "reuse_ds"
    generate_dataset(customers_n=30, months=12, end_ym="2026-11", seed=19, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=19).fit_predict(bundle)
    ff = extract_features(bundle)

    wrapped = SimpleNamespace(
        predictions=result.predictions,
        feature_matrix=result.feature_matrix,
        segment_profiles=result.segment_profiles,
        cluster_quality=result.cluster_quality,
        adaptive_weights=result.adaptive_weights,
        profile_context=ff.profile_context,
    )

    def _boom(_bundle: object) -> object:
        raise AssertionError("extract_features should not be called when profile_context exists")

    monkeypatch.setattr(dash_mod, "extract_features", _boom)
    html = render_dashboard_html(datasets={"cached": (bundle, wrapped)})  # type: ignore[arg-type]
    ds = _extract_embedded_data(html)["datasets"]["cached"]
    assert ds["total_accounts"] == 30
    assert len(ds["accounts"]) == 30
