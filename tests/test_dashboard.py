from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from hackathon.cli import _render_markdown_table, build_parser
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
    assert '<html lang="en" data-theme="light">' in html
    assert 'id="themeBtn" title="Switch light / dark theme">Dark Mode</button>' in html
    assert "--brand-red: #E60000;" in html
    assert "--control-height: 32px;" in html
    assert "min-height: var(--control-height);" in html
    assert "<title>Segment X Behavioral &amp; Payment Intelligence</title>" in html
    assert "<h1>Segment X Behavioral &amp; Payment Intelligence</h1>" in html
    assert "Sign In — Segment X Intelligence" in html
    assert "Swiss Card Behavioral" not in html
    assert "Swiss Card Intelligence" not in html
    assert "pcaCanvas" in html
    assert "pca_poles" in html
    assert "alluvialBox" in html
    assert "alluvialModeToggle" in html
    assert "kpiHiddenRisk" in html
    assert "kpiSilentUpgrade" in html
    assert "kpiMismatch" not in html
    assert "Contract vs Real Payment Behavior" in html
    assert 'id="fFp"' in html
    assert 'id="fSilent"' in html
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
    assert "<title>${esc(r.category)}:" in html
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


def test_dashboard_customer_view_and_multi_structure_drilldown(tmp_path: Path) -> None:
    ds_dir = tmp_path / "multi_struct_ds"
    generate_dataset(customers_n=25, months=12, end_ym="2026-11", seed=31, out_dir=ds_dir)

    # Mutate accounts/cards so customer 0 owns 2 accounts (PRIVATE/FULL + COMMERCIAL/MINP)
    # and is ALSO a co-cardholder on account 2 (owned by another customer),
    # while account 0 has physical + virtual + partner cards.
    accts_p = ds_dir / "accounts.csv"
    cards_p = ds_dir / "cards.csv"
    accts_df = pd.read_csv(accts_p, dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(cards_p, dtype=str, keep_default_na=False)

    acct0_id = accts_df.loc[0, "account_id"]
    acct1_id = accts_df.loc[1, "account_id"]
    acct2_id = accts_df.loc[2, "account_id"]
    multi_cid = accts_df.loc[0, "customer_id"]
    orig_acct1_cid = accts_df.loc[1, "customer_id"]
    acct2_owner_cid = accts_df.loc[2, "customer_id"]
    assert multi_cid != orig_acct1_cid
    assert multi_cid != acct2_owner_cid

    # Reassign account 1 to multi_cid with distinct segment/contract
    accts_df.loc[0, "segment_code"] = "PRIVATE"
    accts_df.loc[0, "fixed_payment_code"] = "FULL"
    accts_df.loc[1, "customer_id"] = multi_cid
    accts_df.loc[1, "segment_code"] = "COMMERCIAL"
    accts_df.loc[1, "fixed_payment_code"] = "MINP"

    # Update account 1 primary card owner to multi_cid
    acct1_cards = cards_df.index[cards_df["account_id"] == acct1_id]
    cards_df.loc[acct1_cards[0], "customer_id"] = multi_cid

    # Add a virtual card on account 0 for multi_cid and a co-holder card on account 2 for multi_cid
    base_card0 = cards_df[cards_df["account_id"] == acct0_id].iloc[0].copy()
    base_card0["card_id"] = "0CVIRT0000000001"
    base_card0["card_number_hash"] = "HASH_VIRT_0001"
    base_card0["pan"] = "4000000000009001"
    base_card0["is_virtual"] = "1"
    base_card0["card_status"] = "READY"
    base_card0["customer_id"] = multi_cid

    base_card2 = cards_df[cards_df["account_id"] == acct2_id].iloc[0].copy()
    base_card2["card_id"] = "0CCOHOLD00000002"
    base_card2["card_number_hash"] = "HASH_COHOLD_0002"
    base_card2["pan"] = "4000000000009002"
    base_card2["is_virtual"] = "0"
    base_card2["card_status"] = "READY"
    base_card2["customer_id"] = multi_cid

    # Also ensure account 0 has a co-holder card belonging to orig_acct1_cid
    base_card0_co = cards_df[cards_df["account_id"] == acct0_id].iloc[0].copy()
    base_card0_co["card_id"] = "0CPARTNER0000003"
    base_card0_co["card_number_hash"] = "HASH_PARTNER_0003"
    base_card0_co["pan"] = "4000000000009003"
    base_card0_co["is_virtual"] = "0"
    base_card0_co["card_status"] = "READY"
    base_card0_co["customer_id"] = orig_acct1_cid

    cards_df = pd.concat(
        [cards_df, pd.DataFrame([base_card0, base_card2, base_card0_co])],
        ignore_index=True,
    )
    accts_df.to_csv(accts_p, index=False)
    cards_df.to_csv(cards_p, index=False)

    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=31).fit_predict(bundle)
    html = render_dashboard_html(datasets={"multi": (bundle, result)})
    ds = _extract_embedded_data(html)["datasets"]["multi"]

    # 1. Portfolio-level customer & multi-structure metrics
    port = ds["portfolio"]
    assert port["total_customers"] >= 25
    assert port["owner_customers"] == 24  # 25 accounts across 24 unique owners
    assert port["multi_account_customers"] >= 1
    assert port["multi_structure_customers"] >= 1
    assert port["multi_card_accounts"] >= 1
    assert port["shared_accounts"] >= 2
    assert port["total_cards"] == len(bundle.cards)

    # 2. Enriched account rows include customer link & structure counts
    acct_by_id = {a["id"]: a for a in ds["accounts"]}
    assert acct_by_id[acct0_id]["cid"] == multi_cid
    assert acct_by_id[acct1_id]["cid"] == multi_cid
    assert acct_by_id[acct0_id]["cust_accts_n"] == 3
    assert acct_by_id[acct0_id]["cards_n"] >= 3
    assert acct_by_id[acct0_id]["holders_n"] >= 2
    assert acct_by_id[acct0_id]["multi_struct"] is True

    # 3. Customer rollup & multi-structure graph
    assert "customers" in ds
    cust_by_id = {c["cid"]: c for c in ds["customers"]}
    assert multi_cid in cust_by_id
    mc = cust_by_id[multi_cid]
    assert mc["owned_n"] == 2
    assert mc["cohold_n"] == 1
    assert mc["acct_n"] == 3
    assert mc["multi_acct"] is True
    assert mc["multi_struct"] is True
    assert mc["has_virtual"] is True
    assert mc["has_coholders"] is True
    assert len(mc["structures"]) == 3
    rels = {s["aid"]: s["rel"] for s in mc["structures"]}
    assert rels == {acct0_id: "OWNER", acct1_id: "OWNER", acct2_id: "CO_HOLDER"}
    assert "3 Accounts" in mc["struct_tags"]
    assert "Owner + Co-Holder" in mc["struct_tags"]
    assert "Private + Commercial" in mc["struct_tags"]
    assert "Mixed Contracts" in mc["struct_tags"]
    assert "Physical + Virtual" in mc["struct_tags"]

    # Owned totals roll up exact sum of owned accounts
    expected_spend = round(acct_by_id[acct0_id]["spend"] + acct_by_id[acct1_id]["spend"], 1)
    expected_limit = round(acct_by_id[acct0_id]["limit"] + acct_by_id[acct1_id]["limit"], 0)
    assert mc["spend"] == pytest.approx(expected_spend, abs=0.2)
    assert mc["limit"] == pytest.approx(expected_limit, abs=1.0)

    # Structure cards carry cardholder & virtual/status details
    s0 = next(s for s in mc["structures"] if s["aid"] == acct0_id)
    card_ids_s0 = {card["id"] for card in s0["cards"]}
    assert "0CVIRT0000000001" in card_ids_s0
    assert "0CPARTNER0000003" in card_ids_s0
    partner_card = next(card for card in s0["cards"] if card["id"] == "0CPARTNER0000003")
    assert partner_card["cid"] == orig_acct1_cid
    assert partner_card["role"] == "CO_HOLDER"

    # Secondary-only co-holder customer is visible too
    assert orig_acct1_cid in cust_by_id
    co_c = cust_by_id[orig_acct1_cid]
    assert co_c["owned_n"] == 0
    assert co_c["cohold_n"] >= 1
    assert "Co-Holder Only" in co_c["struct_tags"]

    # 4. Dashboard HTML includes Customer View toggle, Multi-Structure preset, & Drill-Down UI
    assert 'id="explorerViewToggle"' in html
    assert 'data-view="customers"' in html
    assert 'data-view="accounts"' in html
    assert 'data-preset="multi"' in html
    assert 'id="customerDetailView"' in html
    assert 'id="customerStructTree"' in html
    assert 'id="customerStructuresList"' in html
    assert "window.openCustomerDrilldown" in html
    assert "window.openCustomerByAccount" in html
    assert "window.openCustomerByAccount(aid)" in html

    # 5. Sampling preserves exact full-dataset portfolio customer/structure metrics
    html_sampled = render_dashboard_html(datasets={"multi": (bundle, result)}, max_accounts=10)
    ds_sampled = _extract_embedded_data(html_sampled)["datasets"]["multi"]
    assert len(ds_sampled["accounts"]) == 10
    assert ds_sampled["portfolio"]["total_customers"] == port["total_customers"]
    assert ds_sampled["portfolio"]["multi_account_customers"] == port["multi_account_customers"]
    assert ds_sampled["portfolio"]["multi_structure_customers"] == port["multi_structure_customers"]


def test_swiss_hierarchy_private_haka_2ka_zuka_and_commercial_tla_kost(tmp_path: Path) -> None:
    """Pin TLA -> HAKA/2.KA/ZUKA (PRIVATE) and TLA -> KOST (up to 4 levels) -> HAKA (COMMERCIAL)."""
    ds_dir = tmp_path / "swiss_hier_ds"
    generate_dataset(customers_n=20, months=12, end_ym="2026-11", seed=47, out_dir=ds_dir)

    accts_p = ds_dir / "accounts.csv"
    cards_p = ds_dir / "cards.csv"
    accts_df = pd.read_csv(accts_p, dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(cards_p, dtype=str, keep_default_na=False)

    # Account 0: PRIVATE fallback when account_type_code is unmapped/blank -> 1 HAKA, 1 2.KA, 1 ZUKA
    priv_aid = accts_df.loc[0, "account_id"]
    priv_cid = accts_df.loc[0, "customer_id"]
    partner_cid = accts_df.loc[3, "customer_id"]
    accts_df.loc[0, "segment_code"] = "PRIVATE"
    accts_df.loc[0, "account_type_code"] = ""

    # Account 1: COMMERCIAL with 3 cards across 2 branches (branch_proxy KOST) — ALL must be HAKA
    com_aid = accts_df.loc[1, "account_id"]
    com_cid = accts_df.loc[1, "customer_id"]
    com_emp_cid = accts_df.loc[4, "customer_id"]
    accts_df.loc[1, "segment_code"] = "COMMERCIAL"

    # Account 2: COMMERCIAL with explicit 4-level KOST path (L1 TLA -> L2 -> L3 -> L4 -> HAKA)
    com4_aid = accts_df.loc[2, "account_id"]
    com4_cid = accts_df.loc[2, "customer_id"]
    accts_df.loc[2, "segment_code"] = "COMMERCIAL"
    cards_df["kost_path"] = ""

    # Clean cards on priv_aid so it has 1 physical owner READY card, then add 2.KA + ZUKA
    priv_cards = cards_df[cards_df["account_id"] == priv_aid].copy()
    cards_df = cards_df[cards_df["account_id"] != priv_aid].copy()
    haka_card = priv_cards[priv_cards["customer_id"] == priv_cid].iloc[0].copy()
    haka_card["is_virtual"] = "0"
    haka_card["card_status"] = "READY"

    sec_card = haka_card.copy()
    sec_card["card_id"] = "0C2KA00000000001"
    sec_card["card_number_hash"] = "HASH_2KA_0001"
    sec_card["pan"] = "4000000000010001"
    sec_card["is_virtual"] = "1"
    sec_card["card_status"] = "READY"
    sec_card["customer_id"] = priv_cid

    zuka_card = haka_card.copy()
    zuka_card["card_id"] = "0CZUKA0000000002"
    zuka_card["card_number_hash"] = "HASH_ZUKA_0002"
    zuka_card["pan"] = "4000000000010002"
    zuka_card["is_virtual"] = "0"
    zuka_card["card_status"] = "READY"
    zuka_card["customer_id"] = partner_cid

    # Commercial account 1 cards: 2 branches (CHZH, CHGE), 1 owner + 1 employee + 1 virtual — ALL HAKA
    com_cards = cards_df[cards_df["account_id"] == com_aid].copy()
    cards_df = cards_df[cards_df["account_id"] != com_aid].copy()
    c1_a = com_cards.iloc[0].copy()
    c1_a["customer_id"] = com_cid
    c1_a["branch_code"] = "CHZH"
    c1_a["is_virtual"] = "0"
    c1_a["card_status"] = "READY"

    c1_b = c1_a.copy()
    c1_b["card_id"] = "0CCOMHAKA0000003"
    c1_b["card_number_hash"] = "HASH_COM_0003"
    c1_b["pan"] = "4000000000010003"
    c1_b["customer_id"] = com_emp_cid
    c1_b["branch_code"] = "CHGE"
    c1_b["is_virtual"] = "0"

    c1_c = c1_a.copy()
    c1_c["card_id"] = "0CCOMHAKA0000004"
    c1_c["card_number_hash"] = "HASH_COM_0004"
    c1_c["pan"] = "4000000000010004"
    c1_c["customer_id"] = com_cid
    c1_c["branch_code"] = "CHZH"
    c1_c["is_virtual"] = "1"

    # Commercial account 2 explicit 4-level KOST path with HAKA attached at L2, L3, AND L4
    com4_cards = cards_df[cards_df["account_id"] == com4_aid].copy()
    cards_df = cards_df[cards_df["account_id"] != com4_aid].copy()
    c4_l2 = com4_cards.iloc[0].copy()
    c4_l2["customer_id"] = com4_cid
    c4_l2["kost_path"] = "EMEA"
    c4_l3 = c4_l2.copy()
    c4_l3["card_id"] = "0CCOM4L300000005"
    c4_l3["card_number_hash"] = "HASH_COM4_0005"
    c4_l3["pan"] = "4000000000010005"
    c4_l3["kost_path"] = "EMEA/CH"
    c4_l4 = c4_l2.copy()
    c4_l4["card_id"] = "0CCOM4L400000006"
    c4_l4["card_number_hash"] = "HASH_COM4_0006"
    c4_l4["pan"] = "4000000000010006"
    c4_l4["kost_path"] = "EMEA/CH/TREASURY"

    # Commercial account 5 using explicit kost_id + parent_kost_id adjacency
    com_adj_aid = accts_df.loc[5, "account_id"]
    com_adj_cid = accts_df.loc[5, "customer_id"]
    accts_df.loc[5, "segment_code"] = "COMMERCIAL"
    cards_df["kost_id"] = ""
    cards_df["parent_kost_id"] = ""
    c5_base = cards_df[cards_df["account_id"] == com_adj_aid].iloc[0].copy()
    cards_df = cards_df[cards_df["account_id"] != com_adj_aid].copy()
    c5_hq = c5_base.copy()
    c5_hq["customer_id"] = com_adj_cid
    c5_hq["kost_id"] = "KOST-HQ"
    c5_hq["parent_kost_id"] = ""
    c5_sales = c5_base.copy()
    c5_sales["card_id"] = "0CADJSALES000007"
    c5_sales["card_number_hash"] = "HASH_ADJ_0007"
    c5_sales["pan"] = "4000000000010007"
    c5_sales["kost_id"] = "KOST-SALES"
    c5_sales["parent_kost_id"] = "KOST-HQ"
    c5_field = c5_base.copy()
    c5_field["card_id"] = "0CADJFIELD000008"
    c5_field["card_number_hash"] = "HASH_ADJ_0008"
    c5_field["pan"] = "4000000000010008"
    c5_field["kost_id"] = "KOST-FIELD"
    c5_field["parent_kost_id"] = "KOST-SALES"

    # Ensure owner customer of com_aid has branch CHZH so CHZH is L2 parent KOST and CHGE is L3 child KOST
    custs_p = ds_dir / "customers.csv"
    custs_df = pd.read_csv(custs_p, dtype=str, keep_default_na=False)
    custs_df.loc[custs_df["customer_id"] == com_cid, "branch_code"] = "CHZH"
    custs_df.to_csv(custs_p, index=False)

    cards_df = pd.concat(
        [
            cards_df,
            pd.DataFrame([haka_card, sec_card, zuka_card, c1_a, c1_b, c1_c, c4_l2, c4_l3, c4_l4, c5_hq, c5_sales, c5_field]),
        ],
        ignore_index=True,
    )
    accts_df.to_csv(accts_p, index=False)
    cards_df.to_csv(cards_p, index=False)

    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=47).fit_predict(bundle)
    html = render_dashboard_html(datasets={"swiss": (bundle, result)})
    ds = _extract_embedded_data(html)["datasets"]["swiss"]

    # Portfolio hierarchy counts
    port = ds["portfolio"]
    assert port["private_tla_count"] >= 1
    assert port["commercial_tla_count"] >= 3
    assert port["haka_count"] >= 9
    assert port["second_card_count"] >= 1
    assert port["zuka_count"] >= 1
    assert port["kost_count"] >= 6

    cust_by_id = {c["cid"]: c for c in ds["customers"]}

    # 1. PRIVATE structure: TLA -> HAKA (1), 2.KA (1), ZUKA (1)
    ps = next(s for s in cust_by_id[priv_cid]["structures"] if s["aid"] == priv_aid)
    assert ps["struct_type"] == "PRIVATE"
    assert ps["tla_id"] == priv_aid
    assert ps["hierarchy_depth"] == 2
    assert ps["card_counts"] == {"HAKA": 1, "2.KA": 1, "ZUKA": 1}
    p_roles = {card["id"]: card["card_type"] for card in ps["cards"]}
    assert p_roles[haka_card["card_id"]] == "HAKA"
    assert p_roles["0C2KA00000000001"] == "2.KA"
    assert p_roles["0CZUKA0000000002"] == "ZUKA"

    # 2. COMMERCIAL structure (branch proxy): L1 TLA -> L2 Parent KOST (CHZH, 2 direct HAKA) -> L3 Child KOST (CHGE, 1 direct HAKA)
    cs = next(s for s in cust_by_id[com_cid]["structures"] if s["aid"] == com_aid)
    assert cs["struct_type"] == "COMMERCIAL"
    assert cs["tla_id"] == com_aid
    assert cs["kost_source"] == "branch_proxy"
    assert cs["max_levels"] == 4
    assert cs["hierarchy_depth"] == 3  # L1 TLA -> L2 CHZH -> L3 CHGE
    assert cs["card_counts"] == {"HAKA": 3, "2.KA": 0, "ZUKA": 0}
    assert all(card["card_type"] == "HAKA" for card in cs["cards"])
    assert len(cs["kost_tree"]) == 1
    k_parent = cs["kost_tree"][0]
    assert k_parent["level"] == 2 and k_parent["code"] == "CHZH"
    assert k_parent["parent_code"] == com_aid
    assert k_parent["direct_haka_count"] == 2
    assert k_parent["child_kost_count"] == 1
    assert k_parent["card_count"] == 3
    k_child = k_parent["children"][0]
    assert k_child["level"] == 3 and k_child["code"] == "CHGE"
    assert k_child["parent_code"] == "CHZH"
    assert k_child["direct_haka_count"] == 1
    assert k_child["child_kost_count"] == 0

    # 3. COMMERCIAL 4-level explicit hierarchy with HAKA attached at EVERY KOST level (L2, L3, AND L4)
    cs4 = next(s for s in cust_by_id[com4_cid]["structures"] if s["aid"] == com4_aid)
    assert cs4["struct_type"] == "COMMERCIAL"
    assert cs4["kost_source"] == "explicit"
    assert cs4["hierarchy_depth"] == 4
    assert all(card["card_type"] == "HAKA" for card in cs4["cards"])
    l2 = cs4["kost_tree"][0]
    assert l2["level"] == 2 and l2["code"] == "EMEA"
    assert l2["direct_haka_count"] == 1 and l2["child_kost_count"] == 1 and l2["card_count"] == 3
    l3 = l2["children"][0]
    assert l3["level"] == 3 and l3["code"] == "CH" and l3["parent_code"] == "EMEA"
    assert l3["direct_haka_count"] == 1 and l3["child_kost_count"] == 1 and l3["card_count"] == 2
    l4 = l3["children"][0]
    assert l4["level"] == 4 and l4["code"] == "TREASURY" and l4["parent_code"] == "CH"
    assert l4["direct_haka_count"] == 1 and l4["child_kost_count"] == 0 and len(l4["cards"]) == 1

    # 4. COMMERCIAL explicit parent_kost_id adjacency resolves L1 TLA -> L2 KOST-HQ -> L3 KOST-SALES -> L4 KOST-FIELD
    cs_adj = next(s for s in cust_by_id[com_adj_cid]["structures"] if s["aid"] == com_adj_aid)
    assert cs_adj["kost_source"] == "explicit"
    assert cs_adj["hierarchy_depth"] == 4
    hq = cs_adj["kost_tree"][0]
    assert hq["code"] == "KOST-HQ" and hq["direct_haka_count"] == 1 and hq["child_kost_count"] == 1
    sales = hq["children"][0]
    assert sales["code"] == "KOST-SALES" and sales["parent_code"] == "KOST-HQ" and sales["direct_haka_count"] == 1
    field = sales["children"][0]
    assert field["code"] == "KOST-FIELD" and field["parent_code"] == "KOST-SALES" and field["direct_haka_count"] == 1

    # 5. Account-level summary also exposes hierarchy counts & type for Account View
    acct_by_id = {a["id"]: a for a in ds["accounts"]}
    assert acct_by_id[priv_aid]["struct_type"] == "PRIVATE"
    assert acct_by_id[priv_aid]["card_counts"] == {"HAKA": 1, "2.KA": 1, "ZUKA": 1}
    assert acct_by_id[com_aid]["struct_type"] == "COMMERCIAL"
    assert acct_by_id[com_aid]["card_counts"] == {"HAKA": 3, "2.KA": 0, "ZUKA": 0}
    assert acct_by_id[com_aid]["kost_n"] == 2
    assert acct_by_id[com_aid]["hierarchy_depth"] == 3

    # 6. UI contains hierarchy filter, SVG org-chart renderer, and Swiss labels
    assert 'id="fStructType"' in html
    assert "renderHierarchySvg" in html
    assert "hier-svg" in html
    assert "HAKA" in html
    assert "2.KA" in html
    assert "ZUKA" in html


def test_account_type_code_identifies_private_haka_2ka_zuka_and_commercial_haka_only(
    tmp_path: Path,
) -> None:
    """Pin accounts.account_type_code -> HAKA (0001), 2.KA (0002), ZUKA (0003) on PRIVATE; COMMERCIAL is HAKA-only with KOST."""
    ds_dir = tmp_path / "atc_hier_ds"
    generate_dataset(customers_n=12, months=12, end_ym="2026-11", seed=53, out_dir=ds_dir)

    accts_p = ds_dir / "accounts.csv"
    cards_p = ds_dir / "cards.csv"
    accts_df = pd.read_csv(accts_p, dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(cards_p, dtype=str, keep_default_na=False)
    cards_df["kost_path"] = ""

    # Account 0: PRIVATE 0001 -> HAKA (even if an extra co-holder plastic is attached to the HAKA account)
    aid_haka = accts_df.loc[0, "account_id"]
    cid_owner = accts_df.loc[0, "customer_id"]
    cid_other = accts_df.loc[4, "customer_id"]
    accts_df.loc[0, "segment_code"] = "PRIVATE"
    accts_df.loc[0, "account_type_code"] = "0001"
    # Even if kost_path is present on a PRIVATE card row, PRIVATE never builds KOST
    cards_df.loc[cards_df["account_id"] == aid_haka, "kost_path"] = "SHOULD_IGNORE/ON_PRIVATE"
    c0_extra = cards_df[cards_df["account_id"] == aid_haka].iloc[0].copy()
    c0_extra["card_id"] = "0CHAKAEXTRA00001"
    c0_extra["card_number_hash"] = "HASH_HAKA_EXTRA_1"
    c0_extra["pan"] = "4000000099990001"
    c0_extra["customer_id"] = cid_other

    # Account 1: PRIVATE 0002 -> 2.KA (single primary physical owner card MUST be 2.KA, NOT HAKA)
    aid_2ka = accts_df.loc[1, "account_id"]
    accts_df.loc[1, "customer_id"] = cid_owner
    accts_df.loc[1, "segment_code"] = "PRIVATE"
    accts_df.loc[1, "account_type_code"] = "0002"
    cards_df = cards_df[cards_df["account_id"] != aid_2ka].copy()
    c_2ka = c0_extra.copy()
    c_2ka["card_id"] = "0CATC2KA00000002"
    c_2ka["account_id"] = aid_2ka
    c_2ka["customer_id"] = cid_owner
    c_2ka["card_number_hash"] = "HASH_ATC_2KA_002"
    c_2ka["pan"] = "4000000099990002"
    c_2ka["is_virtual"] = "0"
    c_2ka["card_status"] = "READY"
    c_2ka["kost_path"] = ""

    # Account 2: PRIVATE 0003 -> ZUKA partner card (single primary physical owner-matched card MUST be ZUKA, NOT HAKA)
    aid_zuka = accts_df.loc[2, "account_id"]
    cid_zuka = accts_df.loc[2, "customer_id"]
    accts_df.loc[2, "segment_code"] = "PRIVATE"
    accts_df.loc[2, "account_type_code"] = "0003"
    cards_df = cards_df[cards_df["account_id"] != aid_zuka].copy()
    c_zuka = c_2ka.copy()
    c_zuka["card_id"] = "0CATCZUKA0000003"
    c_zuka["account_id"] = aid_zuka
    c_zuka["customer_id"] = cid_zuka
    c_zuka["card_number_hash"] = "HASH_ATC_ZUKA_03"
    c_zuka["pan"] = "4000000099990003"

    # Account 3: COMMERCIAL with account_type_code="0003" and partner customer_id -> MUST still be 100% HAKA with KOST (never 2.KA/ZUKA)
    aid_com = accts_df.loc[3, "account_id"]
    cid_com = accts_df.loc[3, "customer_id"]
    accts_df.loc[3, "segment_code"] = "COMMERCIAL"
    accts_df.loc[3, "account_type_code"] = "0003"
    cards_df = cards_df[cards_df["account_id"] != aid_com].copy()
    c_com1 = c_2ka.copy()
    c_com1["card_id"] = "0CATCCOM00000004"
    c_com1["account_id"] = aid_com
    c_com1["customer_id"] = cid_com
    c_com1["card_number_hash"] = "HASH_ATC_COM_004"
    c_com1["pan"] = "4000000099990004"
    c_com1["kost_path"] = "CH/HQ"
    c_com2 = c_com1.copy()
    c_com2["card_id"] = "0CATCCOM00000005"
    c_com2["customer_id"] = cid_other
    c_com2["card_number_hash"] = "HASH_ATC_COM_005"
    c_com2["pan"] = "4000000099990005"
    c_com2["kost_path"] = "CH/HQ/SALES"

    # Account 5: PRIVATE literal "ZUKA" account_type_code -> ZUKA
    aid_lit = accts_df.loc[5, "account_id"]
    accts_df.loc[5, "segment_code"] = "PRIVATE"
    accts_df.loc[5, "account_type_code"] = "ZUKA"

    cards_df = pd.concat(
        [cards_df, pd.DataFrame([c0_extra, c_2ka, c_zuka, c_com1, c_com2])],
        ignore_index=True,
    )
    accts_df.to_csv(accts_p, index=False)
    cards_df.to_csv(cards_p, index=False)

    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=53).fit_predict(bundle)
    html = render_dashboard_html(datasets={"atc": (bundle, result)})
    ds = _extract_embedded_data(html)["datasets"]["atc"]

    acct_by_id = {a["id"]: a for a in ds["accounts"]}
    cust_by_id = {c["cid"]: c for c in ds["customers"]}

    # PRIVATE 0001 -> all cards on account are HAKA, zero KOST
    s_haka = next(s for s in cust_by_id[cid_owner]["structures"] if s["aid"] == aid_haka)
    assert s_haka["struct_type"] == "PRIVATE"
    assert s_haka["atype"] == "0001"
    assert s_haka["atype_role"] == "HAKA"
    assert s_haka["kost_n"] == 0 and s_haka["kost_tree"] == []
    assert all(c["card_type"] == "HAKA" for c in s_haka["cards"])
    assert s_haka["card_counts"]["2.KA"] == 0 and s_haka["card_counts"]["ZUKA"] == 0

    # PRIVATE 0002 -> 2.KA (even for single physical READY owner card)
    s_2ka = next(s for s in cust_by_id[cid_owner]["structures"] if s["aid"] == aid_2ka)
    assert s_2ka["atype"] == "0002"
    assert s_2ka["atype_role"] == "2.KA"
    assert s_2ka["card_counts"] == {"HAKA": 0, "2.KA": 1, "ZUKA": 0}
    assert [c["card_type"] for c in s_2ka["cards"]] == ["2.KA"]
    assert acct_by_id[aid_2ka]["card_counts"] == {"HAKA": 0, "2.KA": 1, "ZUKA": 0}
    assert acct_by_id[aid_2ka]["atype_role"] == "2.KA"

    # PRIVATE 0003 -> ZUKA partner card (even when card customer_id == account customer_id)
    s_zuka = next(s for s in cust_by_id[cid_zuka]["structures"] if s["aid"] == aid_zuka)
    assert s_zuka["atype"] == "0003"
    assert s_zuka["atype_role"] == "ZUKA"
    assert s_zuka["card_counts"] == {"HAKA": 0, "2.KA": 0, "ZUKA": 1}
    assert [c["card_type"] for c in s_zuka["cards"]] == ["ZUKA"]
    assert acct_by_id[aid_zuka]["card_counts"] == {"HAKA": 0, "2.KA": 0, "ZUKA": 1}
    assert acct_by_id[aid_zuka]["atype_role"] == "ZUKA"

    # PRIVATE literal "ZUKA" -> ZUKA
    assert acct_by_id[aid_lit]["atype_role"] == "ZUKA"
    assert acct_by_id[aid_lit]["card_counts"]["HAKA"] == 0
    assert acct_by_id[aid_lit]["card_counts"]["ZUKA"] >= 1

    # COMMERCIAL with account_type_code="0003" -> still 100% HAKA under KOST (never 2.KA or ZUKA)
    s_com = next(s for s in cust_by_id[cid_com]["structures"] if s["aid"] == aid_com)
    assert s_com["struct_type"] == "COMMERCIAL"
    assert s_com["atype_role"] == "HAKA"
    assert s_com["kost_n"] == 3
    assert s_com["card_counts"] == {"HAKA": 2, "2.KA": 0, "ZUKA": 0}
    assert all(c["card_type"] == "HAKA" for c in s_com["cards"])

    # Static contract invariance: changing account_type_code MUST NOT alter behavioral classifications
    accts_df["account_type_code"] = "0003"
    accts_df.to_csv(accts_p, index=False)
    bundle_shifted = load_dataset(ds_dir)
    result_shifted = CustomerClassifier(seed=53).fit_predict(bundle_shifted)
    pd.testing.assert_series_equal(
        result.predictions["customer_segment"], result_shifted.predictions["customer_segment"]
    )
    pd.testing.assert_series_equal(
        result.predictions["payment_class"], result_shifted.predictions["payment_class"]
    )
    assert "KOST" in html
    assert "TLA" in html


def test_dashboard_plastics_transactions_cardless_tla_and_closed_status(tmp_path: Path) -> None:
    """Pin plastic-level txn visualization, cardless TLA umbrella, and open/closed status counts."""
    ds_dir = tmp_path / "plastics_ds"
    generate_dataset(customers_n=20, months=12, end_ym="2026-11", seed=63, out_dir=ds_dir)

    accts_p = ds_dir / "accounts.csv"
    cards_p = ds_dir / "cards.csv"
    accts_df = pd.read_csv(accts_p, dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(cards_p, dtype=str, keep_default_na=False)

    # Mark account 0 OPEN with 1 active PROD plastic + 1 destroyed DEST/CANI plastic; account 1 CLOS
    open_aid = accts_df.loc[0, "account_id"]
    open_cid = accts_df.loc[0, "customer_id"]
    closed_aid = accts_df.loc[1, "account_id"]
    accts_df.loc[0, "manual_status_code"] = ""
    accts_df.loc[1, "manual_status_code"] = "CLOS"
    cards_df.loc[cards_df["account_id"] == closed_aid, "card_status"] = "CLOSED"

    base_c = cards_df[cards_df["account_id"] == open_aid].iloc[0].copy()
    dest_c = base_c.copy()
    dest_c["card_id"] = "0CDESTCARD000001"
    dest_c["plastic_id"] = "0CDESTPLAS000001"
    dest_c["plastic_issue_nbr"] = "4"
    dest_c["card_number_hash"] = "HASH_DEST_0001"
    dest_c["pan"] = "4000000000020001"
    dest_c["card_status"] = "BLOCKED"
    dest_c["plastic_status_code"] = "CANI"
    dest_c["production_status_code"] = "DEST"
    dest_c["is_virtual"] = "0"
    cards_df = pd.concat([cards_df, pd.DataFrame([dest_c])], ignore_index=True)

    accts_df.to_csv(accts_p, index=False)
    cards_df.to_csv(cards_p, index=False)

    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=63).fit_predict(bundle)
    html = render_dashboard_html(datasets={"plastics": (bundle, result)})
    ds = _extract_embedded_data(html)["datasets"]["plastics"]

    port = ds["portfolio"]
    assert port["active_accounts_count"] + port["closed_accounts_count"] == 20
    assert port["closed_accounts_count"] >= 1
    assert port["total_plastics"] == len(bundle.cards)
    assert port["active_plastics_count"] >= 1
    assert port["destroyed_plastics_count"] >= 1
    assert port["plastics_with_txns_count"] >= 1

    cust_by_id = {c["cid"]: c for c in ds["customers"]}
    s_open = next(s for s in cust_by_id[open_cid]["structures"] if s["aid"] == open_aid)
    assert s_open["is_closed"] is False
    assert s_open["plastic_txns"] > 0
    assert s_open["acct_level_txns"] >= 0

    dest_card = next(card for card in s_open["cards"] if card["id"] == "0CDESTCARD000001")
    assert dest_card["plastic_id"] == "0CDESTPLAS000001"
    assert dest_card["issue_nbr"] == "4"
    assert dest_card["prod_status"] == "DEST"
    assert dest_card["plastic_st"] == "CANI"
    assert dest_card["total_txns"] == 0
    assert len(dest_card["plastics"]) == 1
    assert dest_card["plastics"][0]["plastic_id"] == "0CDESTPLAS000001"

    prod_card = next(card for card in s_open["cards"] if card["id"] != "0CDESTCARD000001" and card["role"] == "OWNER")
    assert prod_card["prod_status"] == "PROD"
    assert prod_card["plastic_id"] != ""
    assert prod_card["total_txns"] > 0
    assert prod_card["plastics"][0]["txns"] == prod_card["total_txns"]

    acct_by_id = {a["id"]: a for a in ds["accounts"]}
    assert acct_by_id[open_aid]["is_closed"] is False
    assert acct_by_id[closed_aid]["is_closed"] is True

    # UI renders cardless TLA umbrella, Plastic nodes, and Open/Closed account status filter
    assert 'id="fAcctStatus"' in html
    assert '"PLASTIC_DEST" : "PLASTIC"' in html
    assert "0 direct cards" in html
    assert "Plastic ID" in html


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(parts)


def test_issue20_segment_profiles_charts_ai_insights_and_6m_synth(tmp_path: Path) -> None:
    """Pin Issue #20 acceptance criteria on 6-month synthetic data (+ empty-segment resilience)."""
    import shutil
    import subprocess

    ds_dir = tmp_path / "synth_6m"
    generate_dataset(customers_n=80, months=6, end_ym="2026-11", seed=2026, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=2026).fit_predict(bundle)

    html = render_dashboard_html(datasets={"Synth · Last 6 Months": (bundle, result)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Synth · Last 6 Months"]

    # AC 1: >= 4 required focus segments classified; every customer belongs to 1 primary segment
    focus_required = {
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "FREQUENT_SHOPPERS",
        "TRAVEL_ORIENTED",
        "DECLINING_ACTIVITY",
    }
    assert focus_required.issubset(set(payload["focusSegments"]))
    assert "segment_details" in ds
    seg_details = ds["segment_details"]
    assert focus_required.issubset(set(seg_details.keys()))

    total_seg_customers = sum(int(d["customer_count"]) for d in seg_details.values())
    assert total_seg_customers == ds["portfolio"]["segmented_customers"] == len(bundle.customers)
    assert len(bundle.customers) >= 80
    assert sum(int(d["account_count"]) for d in seg_details.values()) == len(bundle.accounts) == 80

    # Sampling cap MUST NOT distort full-dataset primary customer segment counts
    html_sampled = render_dashboard_html(
        datasets={"Synth · Last 6 Months": (bundle, result)}, max_accounts=20
    )
    ds_sampled = _extract_embedded_data(html_sampled)["datasets"]["Synth · Last 6 Months"]
    assert (
        sum(int(d["customer_count"]) for d in ds_sampled["segment_details"].values())
        == len(bundle.customers)
    )

    # AC 2 & AC 3: 6-month trend horizon + per-segment spend, frequency, recency, channels, categories
    trend_months = ds["segment_trend_months"]
    assert len(trend_months) == 6
    assert trend_months[0] == "2026-06"
    assert trend_months[-1] == "2026-11"

    non_empty_segs = 0
    for seg_key, d in seg_details.items():
        assert d["segment"] == seg_key
        assert d["label"] == payload["labels"][seg_key]
        assert d["definition"] == payload["descriptions"][seg_key]
        assert isinstance(d["is_focus"], bool)
        assert len(d["monthly_trend"]) == 6

        # Narrative summary: strictly 2..4 sentences (and naive dot split also 2..4)
        narrative = str(d["narrative_summary"]).strip()
        assert 2 <= _count_sentences(narrative) <= 4, f"Bad sentence count for {seg_key}: {narrative}"
        naive_dots = [s.strip() for s in narrative.split(".") if s.strip()]
        assert 2 <= len(naive_dots) <= 4, f"Decimals/abbrevs leaked into narrative: {narrative}"

        # AC 4: AI recommendations (campaign/offer, retention/upsell strategy, risk/opportunity)
        ins = d["ai_insights"]
        assert str(ins["campaign_offer"]).strip()
        assert str(ins["retention_upsell_strategy"]).strip()
        assert str(ins["risk_or_opportunity"]).strip()
        assert ins["risk_level"] in {"opportunity", "watch", "high_risk"}

        if d["account_count"] > 0:
            non_empty_segs += 1
            assert d["total_spend_chf"] > 0
            assert d["avg_monthly_spend_chf"] > 0
            assert d["avg_monthly_txns"] > 0
            assert d["median_recency_days"] >= 0
            assert 0.0 <= d["active_cycle_pct"] <= 100.0
            ch_sum = sum(float(ch["share_pct"]) for ch in d["channels"])
            assert ch_sum == pytest.approx(100.0, abs=0.5)
            assert d["preferred_channel"] in {ch["channel"] for ch in d["channels"]}
            assert len(d["categories"]) >= 1
            assert d["top_category"] == d["categories"][0]["category"]
            assert len(d["card_products"]) >= 1

    assert non_empty_segs >= 4

    # Empty-segment & zero-reversal resilience (0% FX / 0% travel / 0 spend reversals)
    txns_p = ds_dir / "cleared_transactions.csv"
    txns_df = pd.read_csv(txns_p, dtype=str, keep_default_na=False)
    txns_df = txns_df[txns_df["debit_credit_code"] != "CRED"].copy()
    txns_df["txn_currency"] = "CHF"
    txns_df["posting_currency"] = "CHF"
    txns_df["merchant_country"] = "CHE"
    txns_df.loc[txns_df["mcc"].isin(["4511", "7011", "7512", "4722"]), "mcc"] = "5411"
    txns_df.to_csv(txns_p, index=False)
    no_fx_bundle = load_dataset(ds_dir)
    no_fx_res = CustomerClassifier(seed=2026).fit_predict(no_fx_bundle)
    no_fx_ds = _extract_embedded_data(
        render_dashboard_html(datasets={"no_fx": (no_fx_bundle, no_fx_res)})
    )["datasets"]["no_fx"]
    trav_d = no_fx_ds["segment_details"]["TRAVEL_ORIENTED"]
    assert trav_d["customer_count"] == 0
    assert trav_d["total_spend_chf"] == 0.0
    assert 2 <= _count_sentences(trav_d["narrative_summary"]) <= 4

    # AC 2, AC 3, AC 5: UI tabs, click-to-profile, side-by-side comparison, bar/pie/line charts, glossary
    assert 'id="tab-segments"' in html
    assert 'id="panel-segments"' in html
    assert 'id="segmentProfileDetail"' in html
    assert 'id="segCategoryBarChart"' in html
    assert 'id="segChannelPieChart"' in html
    assert 'id="segTrendLineChart"' in html
    assert 'id="segmentCompareTable"' in html
    assert 'id="segmentDefinitionsPanel"' in html
    assert "window.openSegmentProfile" in html

    # Verify emitted JS parses cleanly in Node
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        js_file = tmp_path / "issue20_check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"JS syntax error:\n{proc.stderr}"


def test_issue21_rule_based_priority_boundaries() -> None:
    """Pin exact Issue #21 rule thresholds and priority waterfall order."""
    from hackathon.report import dashboard as dash_mod

    eval_fn = getattr(dash_mod, "evaluate_rule_segment", None)
    assert callable(eval_fn), "evaluate_rule_segment must be defined in hackathon.report.dashboard"

    assert list(getattr(dash_mod, "RULE_SEGMENTS", ())) == [
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "TRAVEL_ORIENTED",
        "REVOLVER",
        "FREQUENT_SHOPPERS",
        "DECLINING_ACTIVITY",
        "OTHERS",
    ]

    # 1. Exact High-Value / High-Engagement boundary (>=1000, >=6, <=30) & top priority override
    assert (
        eval_fn(
            total_spend_12m=1000.0,
            txn_count_6m=6,
            days_since_last_txn=30.0,
            travel_spend_share=0.9,
            spend_trend=-0.6,
        )
        == "HIGH_VALUE_HIGH_ENGAGEMENT"
    )

    # 2. Travel-Oriented (>=0.5 travel share, >=2 txns in 6m) overrides Frequent Shoppers & Declining
    assert (
        eval_fn(
            total_spend_12m=850.0,
            txn_count_6m=8,
            days_since_last_txn=15.0,
            travel_spend_share=0.5,
            spend_trend=-0.5,
        )
        == "TRAVEL_ORIENTED"
    )
    # Travel share >= 0.5 but txn_count_6m < 2 must NOT match Travel-Oriented
    assert (
        eval_fn(
            total_spend_12m=1500.0,
            txn_count_6m=1,
            days_since_last_txn=40.0,
            travel_spend_share=0.8,
            spend_trend=0.0,
        )
        == "OTHERS"
    )

    # 3. Frequent Shoppers (>=6 txns in 6m, <1000 CHF 12m spend, <=60 days recency) overrides Declining
    assert (
        eval_fn(
            total_spend_12m=999.99,
            txn_count_6m=6,
            days_since_last_txn=60.0,
            travel_spend_share=0.49,
            spend_trend=-0.5,
        )
        == "FREQUENT_SHOPPERS"
    )
    # Frequent shopper with recency > 60 days falls through
    assert (
        eval_fn(
            total_spend_12m=500.0,
            txn_count_6m=7,
            days_since_last_txn=61.0,
            travel_spend_share=0.1,
            spend_trend=0.0,
        )
        == "OTHERS"
    )

    # 4. Declining Activity (spend_trend <= -0.3 OR days_since_last_txn > 90)
    assert (
        eval_fn(
            total_spend_12m=1400.0,
            txn_count_6m=4,
            days_since_last_txn=25.0,
            travel_spend_share=0.1,
            spend_trend=-0.3,
        )
        == "DECLINING_ACTIVITY"
    )
    assert (
        eval_fn(
            total_spend_12m=1400.0,
            txn_count_6m=0,
            days_since_last_txn=90.1,
            travel_spend_share=0.0,
            spend_trend=0.0,
        )
        == "DECLINING_ACTIVITY"
    )

    # 5. Others fallback when none of rules 1..4 match
    assert (
        eval_fn(
            total_spend_12m=1400.0,
            txn_count_6m=4,
            days_since_last_txn=90.0,
            travel_spend_share=0.2,
            spend_trend=-0.29,
        )
        == "OTHERS"
    )


def test_issue21_rule_based_dashboard_views_all_five_segments_and_6m_synth(tmp_path: Path) -> None:
    """Pin Issue #21 rule-based segmentation, all 5 segments, charts, AI insights, and 6m synth load."""
    import shutil
    import subprocess

    ds_dir = tmp_path / "synth_6m_rules"
    generate_dataset(customers_n=60, months=6, end_ym="2026-11", seed=2026, out_dir=ds_dir)

    # Craft 5 deterministic accounts (0..4) exercising all 5 rule segments end-to-end
    accts_df = pd.read_csv(ds_dir / "accounts.csv", dtype=str, keep_default_na=False)
    txns_p = ds_dir / "cleared_transactions.csv"
    txns_df = pd.read_csv(txns_p, dtype=str, keep_default_na=False)
    stmts_df = pd.read_csv(ds_dir / "account_statements.csv", dtype=str, keep_default_na=False)

    ref_date_str = max(
        pd.to_datetime(txns_df["txn_date"], format="mixed", dayfirst=True).max(),
        pd.to_datetime(stmts_df["period_end_date"], format="mixed", dayfirst=True).max(),
    ).strftime("%Y-%m-%d")
    ref_dt = pd.Timestamp(ref_date_str)

    target_aids = [accts_df.loc[i, "account_id"] for i in range(6)]
    target_cids = [accts_df.loc[i, "customer_id"] for i in range(6)]
    # Pin deterministic payment_history across all accounts linked to target customers 0..5
    accts_p = ds_dir / "accounts.csv"
    cards_df = pd.read_csv(ds_dir / "cards.csv", dtype=str, keep_default_na=False)
    for idx_c, cid_t in enumerate(target_cids):
        linked_mask = (accts_df["customer_id"] == cid_t) | accts_df["account_id"].isin(
            cards_df.loc[cards_df["customer_id"] == cid_t, "account_id"]
        )
        accts_df.loc[linked_mask, "payment_history"] = (
            "MBBBBB1BBBBBZZZZZZZZZZZZ" if idx_c == 5 else "BBBBBBBBBBBBZZZZZZZZZZZZ"
        )
    accts_df.to_csv(accts_p, index=False)
    template_row = txns_df[txns_df["debit_credit_code"] == "DEBT"].iloc[0].copy()
    txns_df = txns_df[~txns_df["account_id"].isin(target_aids)].copy()

    crafted_rows: list[pd.Series] = []
    seq = 900000

    def _add_txn(aid: str, days_ago: int, amt: float, mcc: str = "5411") -> None:
        nonlocal seq
        seq += 1
        r = template_row.copy()
        d_str = (ref_dt - pd.Timedelta(days=days_ago)).strftime("%Y-%m-%d")
        r["transaction_id"] = f"2026{seq:012d}"
        r["account_id"] = aid
        r["txn_type_code"] = "1030"
        r["debit_credit_code"] = "DEBT"
        r["txn_date"] = d_str
        r["posting_date"] = d_str
        r["txn_amount"] = f"{amt:.2f}"
        r["posting_amount"] = f"{amt:.2f}"
        r["txn_currency"] = "CHF"
        r["posting_currency"] = "CHF"
        r["merchant_country"] = "CHE"
        r["mcc"] = mcc
        crafted_rows.append(r)

    # Account 0 -> HIGH_VALUE_HIGH_ENGAGEMENT (>=1000 CHF, >=6 txns in 6m, <=30d recency)
    for idx_t in range(6):
        _add_txn(target_aids[0], 5 + idx_t * 10, 250.0, "5411")
    # Account 1 -> TRAVEL_ORIENTED (<1000 CHF so not HV, >=50% travel MCC 4511, >=2 txns in 6m)
    _add_txn(target_aids[1], 10, 400.0, "4511")
    _add_txn(target_aids[1], 25, 200.0, "7011")
    _add_txn(target_aids[1], 30, 100.0, "5411")
    # Account 2 -> FREQUENT_SHOPPERS (>=6 txns, <1000 CHF, <=60d recency, <50% travel)
    for idx_t in range(7):
        _add_txn(target_aids[2], 12 + idx_t * 6, 80.0, "5311")
    # Account 3 -> DECLINING_ACTIVITY (inactive > 90 days)
    _add_txn(target_aids[3], 120, 300.0, "5411")
    _add_txn(target_aids[3], 140, 300.0, "5411")
    # Account 4 -> OTHERS (3 txns < 6, <50% travel, active 20d ago <=90, growing/flat spend_trend > -0.3)
    _add_txn(target_aids[4], 140, 200.0, "5411")
    _add_txn(target_aids[4], 45, 150.0, "5411")
    _add_txn(target_aids[4], 20, 150.0, "5411")
    # Account 5 -> REVOLVER (M / 1..9 in payment_history, <1000 CHF so not HV, <50% travel)
    _add_txn(target_aids[5], 15, 220.0, "5411")
    _add_txn(target_aids[5], 40, 180.0, "5311")

    txns_df = pd.concat([txns_df, pd.DataFrame(crafted_rows)], ignore_index=True)
    txns_df.to_csv(txns_p, index=False)

    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=2026).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Synth · Last 6 Months": (bundle, result)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Synth · Last 6 Months"]

    # AC 1: 6 rule-based segments in exact Issue #27 priority order; every customer in exactly 1 primary segment
    expected_order = [
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "TRAVEL_ORIENTED",
        "REVOLVER",
        "FREQUENT_SHOPPERS",
        "DECLINING_ACTIVITY",
        "OTHERS",
    ]
    assert payload["ruleSegments"] == expected_order
    assert set(payload["ruleFocusSegments"]) == {
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "TRAVEL_ORIENTED",
        "REVOLVER",
        "FREQUENT_SHOPPERS",
        "DECLINING_ACTIVITY",
    }
    rule_details = ds["rule_segment_details"]
    assert list(rule_details.keys()) == expected_order

    total_rule_custs = sum(int(d["customer_count"]) for d in rule_details.values())
    assert total_rule_custs == ds["portfolio"]["segmented_customers"] == len(bundle.customers)
    assert sum(int(d["account_count"]) for d in rule_details.values()) == len(bundle.accounts)

    # Verify crafted customers 0..5 landed in their exact expected rule segments
    cust_by_id = {c["cid"]: c for c in ds["customers"]}
    assert cust_by_id[target_cids[0]]["rule_seg"] == "HIGH_VALUE_HIGH_ENGAGEMENT"
    assert cust_by_id[target_cids[1]]["rule_seg"] == "TRAVEL_ORIENTED"
    assert cust_by_id[target_cids[2]]["rule_seg"] == "FREQUENT_SHOPPERS"
    assert cust_by_id[target_cids[3]]["rule_seg"] == "DECLINING_ACTIVITY"
    assert cust_by_id[target_cids[4]]["rule_seg"] == "OTHERS"
    assert cust_by_id[target_cids[5]]["rule_seg"] == "REVOLVER"

    # Sampling cap invariance for rule-based customer counts
    ds_sampled = _extract_embedded_data(
        render_dashboard_html(datasets={"Synth · Last 6 Months": (bundle, result)}, max_accounts=15)
    )["datasets"]["Synth · Last 6 Months"]
    assert (
        sum(int(d["customer_count"]) for d in ds_sampled["rule_segment_details"].values())
        == len(bundle.customers)
    )

    # AC 2, AC 3, AC 4: All 5 rule segments populated here; check metrics, trends, 2..4 sentence narrative, AI insights
    assert len(ds["rule_segment_trend_months"]) == 6
    for idx_s, seg_key in enumerate(expected_order, start=1):
        d = rule_details[seg_key]
        assert d["customer_count"] >= 1
        assert d["priority_rank"] == idx_s
        assert str(d["rule_formula"]).strip()
        assert str(d["definition"]).strip()
        assert len(d["monthly_trend"]) == 6
        assert d["total_spend_chf"] > 0
        assert d["avg_spend_12m_chf"] > 0
        assert d["avg_txn_count_6m"] >= 0
        assert 0.0 <= d["avg_travel_spend_share_pct"] <= 100.0
        ch_sum = sum(float(ch["share_pct"]) for ch in d["channels"])
        assert ch_sum == pytest.approx(100.0, abs=0.5)
        assert len(d["categories"]) >= 1

        narrative = str(d["narrative_summary"]).strip()
        assert 2 <= _count_sentences(narrative) <= 4, f"Bad sentence count for {seg_key}: {narrative}"
        naive_dots = [s.strip() for s in narrative.split(".") if s.strip()]
        assert 2 <= len(naive_dots) <= 4, f"Decimals/abbrevs leaked into narrative: {narrative}"

        ins = d["ai_insights"]
        assert str(ins["campaign_offer"]).strip()
        assert str(ins["retention_upsell_strategy"]).strip()
        assert str(ins["risk_or_opportunity"]).strip()
        assert ins["risk_level"] in {"opportunity", "watch", "high_risk"}

    # AC 5: UI tab, overview switcher, profile detail, 3 SVG chart containers, comparison matrix, rule glossary, lookup filter
    for elem_id in (
        "tab-rules",
        "panel-rules",
        "overviewSegModeToggle",
        "ruleSegProfilePicker",
        "ruleSegmentProfileDetail",
        "ruleCategoryBarChart",
        "ruleChannelPieChart",
        "ruleTrendLineChart",
        "ruleSegmentCompareTable",
        "ruleDefinitionsPanel",
        "fRuleSeg",
    ):
        assert f'id="{elem_id}"' in html, f"Missing UI element #{elem_id}"
    assert "window.openRuleSegmentProfile" in html

    # Verify emitted JS parses cleanly in Node
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        js_file = tmp_path / "issue21_check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"JS syntax error:\n{proc.stderr}"


def test_dashboard_exposes_24m_payment_history_strip_on_accounts_and_structures(
    tmp_path: Path,
) -> None:
    ds_dir = tmp_path / "ph_ui"
    generate_dataset(customers_n=30, months=12, end_ym="2026-11", seed=515, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=515).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Synth": (bundle, res)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Synth"]

    assert all(len(a.get("ph", "")) == 24 for a in ds["accounts"])
    assert all(
        len(s.get("ph", "")) == 24 for c in ds["customers"] for s in c.get("structures", [])
    )
    assert "renderPaymentHistoryStrip" in html
    assert "ph_min_pay_rate" in payload["featureBlocks"]["payment_discipline"]


def test_customer_search_by_ids_name_first_name_last_name(tmp_path: Path) -> None:
    """Pin customer search across IDs (customer/contact/account/TLA/card/plastic), full name, first name, and last name."""
    ds_dir = tmp_path / "cust_search_ds"
    generate_dataset(customers_n=18, months=12, end_ym="2026-11", seed=612, out_dir=ds_dir)

    custs_p = ds_dir / "customers.csv"
    accts_p = ds_dir / "accounts.csv"
    cards_p = ds_dir / "cards.csv"
    custs_df = pd.read_csv(custs_p, dtype=str, keep_default_na=False)
    accts_df = pd.read_csv(accts_p, dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(cards_p, dtype=str, keep_default_na=False)

    # Customer 0: Swiss umlaut names + distinct main_contact_id
    cid_umlaut = accts_df.loc[0, "customer_id"]
    aid_umlaut = accts_df.loc[0, "account_id"]
    custs_df.loc[custs_df["customer_id"] == cid_umlaut, "first_name"] = "Jörg"
    custs_df.loc[custs_df["customer_id"] == cid_umlaut, "family_name"] = "Müller-Kägi"
    custs_df.loc[custs_df["customer_id"] == cid_umlaut, "main_contact_id"] = "CNT-CH-9901"
    cards_df.loc[(cards_df["account_id"] == aid_umlaut) & (cards_df["customer_id"] == cid_umlaut), "holder_first_name"] = "Jörg"
    cards_df.loc[(cards_df["account_id"] == aid_umlaut) & (cards_df["customer_id"] == cid_umlaut), "holder_family_name"] = "Müller-Kägi"
    aid_umlaut_holders = sorted(
        {cid_umlaut} | set(cards_df.loc[cards_df["account_id"] == aid_umlaut, "customer_id"])
    )

    # Customer 1 (Anna Zürcher-Search) owns aid_shared with co-holder Customer 2 (Petervo Keller-Search)
    cid_anna = accts_df.loc[1, "customer_id"]
    aid_shared = accts_df.loc[1, "account_id"]
    cid_peter = accts_df.loc[2, "customer_id"]
    custs_df.loc[custs_df["customer_id"] == cid_anna, "first_name"] = "Annavo"
    custs_df.loc[custs_df["customer_id"] == cid_anna, "family_name"] = "Zürcher-Search"
    cards_df.loc[cards_df["customer_id"] == cid_anna, "holder_first_name"] = "Annavo"
    cards_df.loc[cards_df["customer_id"] == cid_anna, "holder_family_name"] = "Zürcher-Search"
    custs_df.loc[custs_df["customer_id"] == cid_peter, "first_name"] = "Petervo"
    custs_df.loc[custs_df["customer_id"] == cid_peter, "family_name"] = "Keller-Search"
    cards_df.loc[cards_df["customer_id"] == cid_peter, "holder_first_name"] = "Petervo"
    cards_df.loc[cards_df["customer_id"] == cid_peter, "holder_family_name"] = "Keller-Search"

    # Attach a partner card for Petervo Keller-Search onto Annavo Zürcher-Search's account
    base_card = cards_df[cards_df["account_id"] == aid_shared].iloc[0].copy()
    base_card["card_id"] = "CRD-SEARCH-7788"
    base_card["plastic_id"] = "PLS-SEARCH-4455"
    base_card["card_number_hash"] = "HASH_SEARCH_PARTNER_7788"
    base_card["pan"] = "499988******7788"
    base_card["customer_id"] = cid_peter
    base_card["holder_first_name"] = "Petervo"
    base_card["holder_family_name"] = "Keller-Search"
    cards_df = pd.concat([cards_df, pd.DataFrame([base_card])], ignore_index=True)

    # Customer 3: First name equals Customer 1's last name ("Zürcher-Search" as first_name, "Berset-Search" as family_name)
    cid_swap = accts_df.loc[3, "customer_id"]
    custs_df.loc[custs_df["customer_id"] == cid_swap, "first_name"] = "Zürcher-Search"
    custs_df.loc[custs_df["customer_id"] == cid_swap, "family_name"] = "Berset-Search"
    cards_df.loc[cards_df["customer_id"] == cid_swap, "holder_first_name"] = "Zürcher-Search"
    cards_df.loc[cards_df["customer_id"] == cid_swap, "holder_family_name"] = "Berset-Search"

    custs_df.to_csv(custs_p, index=False)
    accts_df.to_csv(accts_p, index=False)
    cards_df.to_csv(cards_p, index=False)

    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=612).fit_predict(bundle)
    html = render_dashboard_html(datasets={"SearchDS": (bundle, res)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["SearchDS"]

    # 1. Serialized first_name, last_name, contact_id on customers & accounts
    cust_by_id = {c["cid"]: c for c in ds["customers"]}
    c_um = cust_by_id[cid_umlaut]
    assert c_um["first_name"] == "Jörg"
    assert c_um["last_name"] == "Müller-Kägi"
    assert c_um["name"] == "Jörg Müller-Kägi"
    assert c_um["contact_id"] == "CNT-CH-9901"

    acct_by_id = {a["id"]: a for a in ds["accounts"]}
    a_um = acct_by_id[aid_umlaut]
    assert a_um["first_name"] == "Jörg"
    assert a_um["last_name"] == "Müller-Kägi"
    assert "CRD-SEARCH-7788" in acct_by_id[aid_shared]["card_ids"]
    assert "PLS-SEARCH-4455" in acct_by_id[aid_shared]["plastic_ids"]

    # 2. UI exposes global header customer search + dedicated ID / Name / First Name / Last Name inputs
    for elem_id in (
        "globalCustomerSearchWrap",
        "globalCustomerSearchInput",
        "globalCustomerSearchResults",
        "searchInput",
        "fSearchId",
        "fFirstName",
        "fLastName",
    ):
        assert f'id="{elem_id}"' in html, f"Missing customer search UI element #{elem_id}"

    # 3. Runtime JS matching checks in Node (exact/partial IDs, reversed full name, Swiss umlauts, strict first/last pair)
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(
            r"/\* === CUSTOMER SEARCH ENGINE START === \*/(.*?)/\* === CUSTOMER SEARCH ENGINE END === \*/",
            html,
            flags=re.DOTALL,
        )
        assert m is not None, "Missing CUSTOMER SEARCH ENGINE block in dashboard JS"

        harness = f"""
const DATA = {json.dumps(payload)};
let currentDs = "SearchDS";
function lbl(code) {{ return (DATA.labels && DATA.labels[code]) || code || ""; }}
{m.group(1)}

const ds = DATA.datasets.SearchDS;
const assertEq = (actual, expected, msg) => {{
  const a = JSON.stringify(actual), e = JSON.stringify(expected);
  if (a !== e) throw new Error(msg + ": got " + a + ", expected " + e);
}};

// A. Search by IDs (customer_id, contact_id, account_id, card_id, plastic_id)
let hits = searchCustomers({{ idQ: {json.dumps(cid_umlaut)} }}, ds).map(h => h.customer.cid);
assertEq(hits, [{json.dumps(cid_umlaut)}], "customer_id lookup");

hits = searchCustomers({{ idQ: "cnt-ch-9901" }}, ds).map(h => h.customer.cid);
assertEq(hits, [{json.dumps(cid_umlaut)}], "contact_id lookup");

let acctHits = searchCustomers({{ idQ: {json.dumps(aid_umlaut)} }}, ds);
assertEq(acctHits[0].customer.cid, {json.dumps(cid_umlaut)}, "account_id ranks account owner #1");
assertEq(acctHits.map(h => h.customer.cid).sort(), {json.dumps(aid_umlaut_holders)}, "account_id finds owner & co-holders");
assertEq(acctHits[0].focusAid, {json.dumps(aid_umlaut)}, "account_id focusAid");

let cardHits = searchCustomers({{ idQ: "CRD-SEARCH-7788" }}, ds);
assertEq(cardHits[0].customer.cid, {json.dumps(cid_peter)}, "card_id ranks cardholder #1");
const cardCids = cardHits.map(h => h.customer.cid).sort();
assertEq(cardCids, [{json.dumps(cid_anna)}, {json.dumps(cid_peter)}].sort(), "card_id finds owner & holder");
assertEq(cardHits[0].focusAid, {json.dumps(aid_shared)}, "card_id focusAid");

let plasHits = searchCustomers({{ idQ: "pls-search-4455" }}, ds).map(h => h.customer.cid).sort();
assertEq(plasHits, [{json.dumps(cid_anna)}, {json.dumps(cid_peter)}].sort(), "plastic_id lookup");

// idQ must NOT false-match names
assertEq(searchCustomers({{ idQ: "Müller-Kägi" }}, ds).length, 0, "idQ must not match last_name");

// B. Search by Full Name (First Last, Last First, Last, First, and Swiss umlaut transliteration)
for (const q of ["Jörg Müller-Kägi", "Müller-Kägi Jörg", "Müller-Kägi, Jörg", "Joerg Mueller-Kaegi", "Mueller-Kaegi Joerg", "Jorg Muller-Kagi"]) {{
  const r = searchCustomers({{ q }}, ds).map(h => h.customer.cid);
  if (!r.includes({json.dumps(cid_umlaut)})) throw new Error("Failed full-name query: " + q);
}}

// C. Strict First Name vs Last Name separation ("Zürcher-Search" as first_name vs "Zürcher-Search" as last_name)
const firstZ = searchCustomers({{ firstQ: "Zuercher-Search" }}, ds).map(h => h.customer.cid);
assertEq(firstZ, [{json.dumps(cid_swap)}], "firstQ must match only first_name");

const lastZ = searchCustomers({{ lastQ: "Zuercher-Search" }}, ds).map(h => h.customer.cid);
assertEq(lastZ, [{json.dumps(cid_anna)}], "lastQ must match only last_name");

// D. Combined First + Last Name must match SAME person (must NOT false-match Annavo Zürcher-Search + co-holder Petervo Keller-Search)
const crossPerson = searchCustomers({{ firstQ: "Petervo", lastQ: "Zürcher-Search" }}, ds);
assertEq(crossPerson.length, 0, "First + Last across different people on shared account must not match");

const peterKeller = searchCustomers({{ firstQ: "Petervo", lastQ: "Keller-Search" }}, ds);
assertEq(peterKeller.map(h => h.customer.cid), [{json.dumps(cid_peter)}], "Customer View first+last matches exact customer without co-holder pollution");

// E. Account View matching by card_id, plastic_id, first_name, last_name (including co-holder cards on shared account)
const acctMatchesCard = ds.accounts.filter(a => matchAccountSearch(a, {{ idQ: "PLS-SEARCH-4455" }}));
assertEq(acctMatchesCard.map(a => a.id), [{json.dumps(aid_shared)}], "Account View plastic_id search");
const acctMatchesCoholder = ds.accounts.filter(a => matchAccountSearch(a, {{ firstQ: "Petervo", lastQ: "Keller-Search" }})).map(a => a.id);
if (!acctMatchesCoholder.includes({json.dumps(aid_shared)})) throw new Error("Account View must find shared account by co-holder first+last");
const acctMatchesUmlaut = ds.accounts.filter(a => matchAccountSearch(a, {{ firstQ: "Joerg", lastQ: "Mueller-Kaegi" }}));
assertEq(acctMatchesUmlaut.map(a => a.id), [{json.dumps(aid_umlaut)}], "Account View umlaut first+last search");
"""
        js_file = tmp_path / "customer_search_check.js"
        js_file.write_text(harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(js_file)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Customer search JS runtime test failed:\n{proc.stderr}"

        full_script = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert full_script is not None
        syntax_js = tmp_path / "full_dashboard_syntax.js"
        syntax_js.write_text(full_script.group(1), encoding="utf-8")
        sproc = subprocess.run(
            [node_bin, "--check", str(syntax_js)], capture_output=True, text=True, check=False
        )
        assert sproc.returncode == 0, f"Full dashboard JS syntax error:\n{sproc.stderr}"


def test_overview_key_facts_bullets_and_customer_segment_decisions_issues_23_25(
    tmp_path: Path,
) -> None:
    """Issues #23 & #25: Key-fact bullet hero, customer-only Overview, churn %, 4-tier cards, revenue/customer, concise AI & prominent campaigns."""
    ds1_dir = tmp_path / "ov_base"
    ds2_dir = tmp_path / "ov_stress"
    generate_dataset(
        customers_n=65, months=6, end_ym="2026-11", seed=303, out_dir=ds1_dir, scenario="baseline"
    )
    generate_dataset(
        customers_n=65,
        months=6,
        end_ym="2026-11",
        seed=304,
        out_dir=ds2_dir,
        scenario="recession-stress",
    )
    b1 = load_dataset(ds1_dir)
    b2 = load_dataset(ds2_dir)
    clf = CustomerClassifier(seed=303)
    r1 = clf.fit_predict(b1)
    r2 = clf.fit_predict(b2)

    html = render_dashboard_html(
        datasets={"Baseline 6M": (b1, r1), "Recession 6M": (b2, r2)}, max_accounts=25
    )
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Baseline 6M"]

    # 1. Rename "Dining & Everyday Spend" -> "Everyday Spend" (no "Dining" in segment label)
    assert payload["labels"]["DINING_EVERYDAY"] == "Everyday Spend"
    assert "Dining" not in payload["labels"]["DINING_EVERYDAY"]

    # 2. Portfolio churn risk, currency, reporting period, and customer-level alluvial parity
    port = ds["portfolio"]
    seg_cust_total = int(port["segmented_customers"])
    assert seg_cust_total == len(b1.customers)
    assert port["currency"] == "CHF"
    assert "2026" in str(port["reporting_period"])
    assert str(port["churn_risk_definition"]).strip()
    assert 0 <= int(port["churn_risk_customers"]) <= seg_cust_total
    assert port["churn_risk_pct"] == pytest.approx(
        round(100.0 * int(port["churn_risk_customers"]) / seg_cust_total, 1), abs=0.15
    )
    assert port["total_revenue_chf"] > 0.0
    assert port["revenue_per_customer_chf"] == pytest.approx(
        round(float(port["total_revenue_chf"]) / seg_cust_total, 2), abs=0.05
    )

    # Customer-aligned Contract vs Real Payment Behavior (invariant to max_accounts=25 sampling!)
    cust_alluv = ds["customer_alluvial"]
    assert sum(int(v) for v in cust_alluv["counts"].values()) == seg_cust_total

    # 3. Per-segment 3-tier card breakdown (Classic [incl. Silver], Gold, Platinum), revenue ÷ customers, churn %, concise AI narrative
    expected_tiers = ["Classic", "Gold", "Platinum"]
    for details_map in (ds["segment_details"], ds["rule_segment_details"]):
        for seg_key, d in details_map.items():
            tiers = d["card_tier_breakdown"]
            assert [t["tier"] for t in tiers] == expected_tiers, f"Missing 3-tier breakdown on {seg_key}"
            assert all(p["product"] in expected_tiers for p in d["card_products"])
            assert "Silver" not in str(d["narrative_summary"])
            assert "Silver" not in str(d["ai_insights"]["retention_upsell_strategy"])
            assert d["currency"] == "CHF"
            assert d["reporting_period"] == port["reporting_period"]
            assert "÷" in d["revenue_formula"] or "/" in d["revenue_formula"]
            assert "churn_risk_pct" in d and 0.0 <= float(d["churn_risk_pct"]) <= 100.0

            cust_n = int(d["customer_count"])
            rev = float(d["segment_revenue_chf"])
            assert rev >= 0.0
            if cust_n > 0:
                assert float(d["revenue_per_customer_chf"]) == pytest.approx(
                    rev / cust_n, abs=0.06
                )
            else:
                assert float(d["revenue_per_customer_chf"]) == 0.0

            if int(d["account_count"]) > 0:
                tier_sum = sum(float(t["share_pct"]) for t in tiers)
                assert tier_sum == pytest.approx(100.0, abs=0.5)
                # Concise narrative: 2..4 sentences, avoids repeating exact top customer count & total spend
                narr = str(d["narrative_summary"]).strip()
                assert 2 <= _count_sentences(narr) <= 4
                assert f"{cust_n:,} customers" not in narr, (
                    f"Narrative repeats top customer count for {seg_key}: {narr}"
                )

    # 4. CSS & DOM structure checks (Issue #23 bullet list + Issue #25 prominent campaign + customer-only Overview)
    assert ".hero-facts" in html
    assert ".seg-campaign-callout" in html
    assert '<p class="hero-text">' not in html

    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        # Execute real dashboard DOM render in Node stubbing minimal DOM elements
        js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

// 1. Default render (no Compare vs reference selected)
const hero1 = elements["heroTakeaway"].innerHTML;
if (!hero1.includes('<ul class="hero-facts">')) throw new Error("Missing ul.hero-facts");
if (hero1.includes("hero-text")) throw new Error("Legacy p.hero-text still rendered");
if (hero1.toLowerCase().includes("multi-structure") || hero1.toLowerCase().includes("multi-account")) {{
  throw new Error("Multi-structure breakdown leaked into Overview hero: " + hero1);
}}
const liCountNoRef = (hero1.match(/<li\\b/g) || []).length;
if (liCountNoRef !== 4) throw new Error("Expected 4 key-fact bullets without Compare vs, got " + liCountNoRef);
if (!hero1.toLowerCase().includes("contract vs")) {{
  throw new Error("Contract vs Behavior missing from Overview hero: " + hero1);
}}

// KPI Grid on Overview must be customer-only and split Contract vs Behavior into two separate clickable filters
const kpiHtml = elements["kpiGrid"].innerHTML;
if (kpiHtml.toLowerCase().includes("multi-structure") || kpiHtml.includes(" multi<")) {{
  throw new Error("Multi-structure breakdown leaked into Overview KPIs: " + kpiHtml);
}}
if (kpiHtml.includes("kpiMismatch")) {{
  throw new Error("Legacy combined kpiMismatch still rendered in Overview KPIs: " + kpiHtml);
}}
if (!kpiHtml.includes('id="kpiHiddenRisk"') || !kpiHtml.includes('id="kpiSilentUpgrade"')) {{
  throw new Error("Expected two separate Overview filters (#kpiHiddenRisk and #kpiSilentUpgrade): " + kpiHtml);
}}
if (!kpiHtml.toLowerCase().includes("churn")) {{
  throw new Error("Churn risk missing from Overview KPIs: " + kpiHtml);
}}

// Clicking #kpiHiddenRisk vs #kpiSilentUpgrade filters Customer Lookup independently with exact customer_alluvial parity
explorerView = "customers";
elements["kpiHiddenRisk"].onclick();
const expectedHid = DATA.datasets[currentDs].customers.filter(c => c.hidden).length;
if (lastFiltered.length !== expectedHid || !lastFiltered.every(c => c.hidden)) {{
  throw new Error("Expected #kpiHiddenRisk to filter strictly hidden-risk customers");
}}
if (elements["fSilent"].checked || !elements["fHidden"].checked) {{
  throw new Error("Expected #kpiHiddenRisk to set fHidden=true and fSilent=false");
}}
elements["kpiSilentUpgrade"].onclick();
const expectedSil = DATA.datasets[currentDs].customers.filter(c => c.silent).length;
if (lastFiltered.length !== expectedSil || !lastFiltered.every(c => c.silent)) {{
  throw new Error("Expected #kpiSilentUpgrade to filter strictly silent-good upgrade customers");
}}
if (!elements["fSilent"].checked || elements["fHidden"].checked) {{
  throw new Error("Expected #kpiSilentUpgrade to set fSilent=true and fHidden=false");
}}
clearFilters();
if (elements["fSilent"].checked || elements["fHidden"].checked) {{
  throw new Error("Expected clearFilters() to reset both fHidden and fSilent");
}}

// Alluvial on Overview renders both separate filter banners (#akHidden, #akSilent) with zero account-label mismatch
const alluvHtml = elements["alluvialBox"].innerHTML + elements["alluvialKpis"].innerHTML;
if (!alluvHtml.includes('id="akHidden"') || !alluvHtml.includes('id="akSilent"')) {{
  throw new Error("Expected separate #akHidden and #akSilent filter cards in alluvialKpis");
}}
if (alluvHtml.includes(" accts") || alluvHtml.includes("these accounts")) {{
  throw new Error("Contract vs Behavior has customer/account label mismatch: " + alluvHtml);
}}

// Segment cards on Overview + Segment Profiles + Comparison Table must show 3 tiers (Classic, Gold, Platinum) without Silver
const segHtml = elements["seg6Grid"].innerHTML;
for (const tier of ["Classic", "Gold", "Platinum"]) {{
  if (!segHtml.includes(tier)) throw new Error("Missing card tier " + tier + " in Overview seg6Grid");
}}
if (segHtml.includes("Silver")) throw new Error("Silver leaked into Overview seg6Grid: " + segHtml);
if ((elements["overviewSegHint"].textContent || "").includes("Silver")) {{
  throw new Error("Silver leaked into overviewSegHint: " + elements["overviewSegHint"].textContent);
}}
renderSegmentProfilesTab(DATA.datasets[currentDs]);
if (elements["segDetailMetrics"].innerHTML.includes("Silver") || elements["segDetailMetrics"].innerHTML.includes("4-tier")) {{
  throw new Error("Silver or 4-tier leaked into segDetailMetrics: " + elements["segDetailMetrics"].innerHTML);
}}
if (elements["segmentCompareTable"].innerHTML.includes("Silver")) {{
  throw new Error("Silver leaked into segmentCompareTable: " + elements["segmentCompareTable"].innerHTML);
}}
renderRuleSegmentsTab(DATA.datasets[currentDs]);
if (elements["ruleSegDetailMetrics"].innerHTML.toUpperCase().includes("SILVER")) {{
  throw new Error("SILVER leaked into ruleSegDetailMetrics: " + elements["ruleSegDetailMetrics"].innerHTML);
}}
if (!segHtml.includes("seg-campaign-callout")) throw new Error("Missing prominent campaign callout in seg6Grid");
if (!segHtml.includes("CHF") || (!segHtml.includes("÷") && !segHtml.includes("/ customer"))) {{
  throw new Error("Missing CHF revenue per customer explanation in seg6Grid");
}}

// 2. Switching overviewSegMode to 'rules' updates heroTakeaway segment bullet
overviewSegMode = "rules";
renderHeroAndKPIs(DATA.datasets[currentDs]);
const heroRules = elements["heroTakeaway"].innerHTML;
if (!heroRules.includes("Rule-Based")) {{
  throw new Error("Expected heroTakeaway segment bullet to reflect Rule-Based mode: " + heroRules);
}}

// 3. Enabling Compare vs reference dataset adds the 5th conditional comparison bullet
refDs = "Recession 6M";
renderHeroAndKPIs(DATA.datasets[currentDs]);
const heroCmp = elements["heroTakeaway"].innerHTML;
const liCountWithRef = (heroCmp.match(/<li\\b/g) || []).length;
if (liCountWithRef !== 5) throw new Error("Expected 5 key-fact bullets with Compare vs active, got " + liCountWithRef);
if (!heroCmp.includes("Recession 6M")) throw new Error("Expected refDs name in comparison bullet");
"""
        harness_p = tmp_path / "issues_23_25_dom.js"
        harness_p.write_text(js_harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(harness_p)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Overview #23/#25 JS DOM verification failed:\n{proc.stderr}"


def test_issue26_token_used_rule_and_channel_boundaries(tmp_path: Path) -> None:
    """Issue #26: wallet_id present -> Token_used (True / 'Token_used'), else Card_used across POS & Online."""
    import numpy as np

    from hackathon.store import protocol as store_proto
    from hackathon.store.memory_store import InMemoryEventStore

    assert hasattr(store_proto, "is_wallet_token_used") and hasattr(store_proto, "classify_token_used")
    is_wallet_token_used = store_proto.is_wallet_token_used
    classify_token_used = store_proto.classify_token_used

    # 1. Exact transaction-level rule boundaries
    assert is_wallet_token_used("A1B2C3D4E5F60718") is True
    assert classify_token_used("A1B2C3D4E5F60718") == "Token_used"
    assert is_wallet_token_used("  beef001122334455  ") is True
    assert classify_token_used("  beef001122334455  ") == "Token_used"
    for empty_val in (None, "", "   ", "NULL", "null", "None", "nan", "<NA>"):
        assert is_wallet_token_used(empty_val) is False
        assert classify_token_used(empty_val) == "Card_used"

    # 2. Legacy 25-column CSV without wallet_id column gets deterministic WalletIdAssigner parity with EventStore
    base_dir = tmp_path / "issue26_base"
    generate_dataset(
        customers_n=40, months=6, end_ym="2026-11", seed=2026, out_dir=base_dir, scenario="baseline"
    )
    bundle = load_dataset(base_dir)
    assert "wallet_id" in bundle.transactions.columns
    assert "Token_used" in bundle.transactions.columns
    assert "token_status" in bundle.transactions.columns

    mem_store = InMemoryEventStore()
    mem_store.import_dataset_zip(base_dir)
    store_wids = {
        r["transaction_id"]: (r["wallet_id"] or "")
        for r in mem_store.list_cleared_transactions(limit=50_000)
    }
    loader_wids = dict(
        zip(
            bundle.transactions["transaction_id"].astype(str),
            bundle.transactions["wallet_id"].astype(str),
            strict=True,
        )
    )
    assert loader_wids == store_wids

    # Check exact Token_used / token_status relation on every transaction row
    has_wid = bundle.transactions["wallet_id"].astype(str).str.strip() != ""
    assert (bundle.transactions["Token_used"] == has_wid).all()
    assert (
        bundle.transactions["token_status"]
        == np.where(has_wid, "Token_used", "Card_used")
    ).all()

    # 3. Explicit wallet_id column in cleared_transactions.csv is respected verbatim (POS + Online + 0% / 100% / empty)
    custom_dir = tmp_path / "issue26_explicit"
    shutil.copytree(base_dir, custom_dir)
    tx_p = custom_dir / "cleared_transactions.csv"
    tx_df = pd.read_csv(tx_p, dtype=str, keep_default_na=False)

    # Mark alternating 1030 POS (terminal_id != '') and 1030 Online (terminal_id == '' or mcc 5964) with explicit wallet_id
    pos_mask = (
        (tx_df["txn_type_code"] == "1030")
        & (tx_df["terminal_id"].str.strip() != "")
        & (tx_df["merchant_country"].isin(["CHE", ""]))
        & (tx_df["txn_currency"] == tx_df["posting_currency"])
        & (~tx_df["mcc"].isin(["5964", "5999", "4814", "4899"]))
    )
    ecom_mask = (tx_df["txn_type_code"] == "1030") & (
        (tx_df["terminal_id"].str.strip() == "") | (tx_df["mcc"] == "5964")
    )
    tx_df["wallet_id"] = ""
    pos_idx = tx_df.index[pos_mask]
    ecom_idx = tx_df.index[ecom_mask]
    assert len(pos_idx) >= 10 and len(ecom_idx) >= 6
    tx_df.loc[pos_idx[::2], "wallet_id"] = "1122334455667788"
    tx_df.loc[ecom_idx[::2], "wallet_id"] = "99AABBCCDDEEFF00"
    tx_df.to_csv(tx_p, index=False)

    exp_bundle = load_dataset(custom_dir)
    # Blank wallet_id rows must stay blank (no unwanted backfill when wallet_id column exists)
    assert int(exp_bundle.transactions["Token_used"].sum()) == len(pos_idx[::2]) + len(ecom_idx[::2])

    exp_res = CustomerClassifier(seed=2026).fit_predict(exp_bundle)
    html = render_dashboard_html(datasets={"Explicit Token Mix": (exp_bundle, exp_res)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Explicit Token Mix"]

    tot_pos_tok = 0
    tot_ecom_tok = 0
    for seg_map in (ds["segment_details"], ds["rule_segment_details"]):
        for seg_key, d in seg_map.items():
            tu = d["tokens_used"]
            tot_tx = int(d["total_txns"])
            assert tu["total_txns"] == tot_tx
            assert tu["token_used_count"] + tu["card_used_count"] == tot_tx
            assert d["token_used_count"] == tu["token_used_count"]
            assert d["card_used_count"] == tu["card_used_count"]
            bd = {row["field"]: row for row in tu["breakdown"]}
            assert set(bd.keys()) == {"Token_used", "Card_used"}
            assert bd["Token_used"]["token_used"] is True
            assert bd["Card_used"]["token_used"] is False
            assert bd["Token_used"]["txn_count"] == tu["token_used_count"]
            assert bd["Card_used"]["txn_count"] == tu["card_used_count"]

            if tot_tx > 0:
                assert tu["token_used_pct"] + tu["card_used_pct"] == pytest.approx(100.0, abs=0.2)
            else:
                assert tu["token_used_pct"] == 0.0
                assert tu["card_used_pct"] == 0.0

            ch_tok_sum = sum(int(ch["token_used_count"]) for ch in d["channels"])
            ch_card_sum = sum(int(ch["card_used_count"]) for ch in d["channels"])
            assert ch_tok_sum == tu["token_used_count"], f"Mismatch in {seg_key}"
            assert ch_card_sum == tu["card_used_count"], f"Mismatch in {seg_key}"
            for ch in d["channels"]:
                assert ch["token_used_count"] + ch["card_used_count"] == ch["txn_count"]
                if seg_map is ds["segment_details"]:
                    if ch["channel"] == "In-Store POS":
                        tot_pos_tok += int(ch["token_used_count"])
                    elif ch["channel"] == "Online & E-Commerce":
                        tot_ecom_tok += int(ch["token_used_count"])

    assert tot_pos_tok > 0, "Expected POS transactions with Token_used"
    assert tot_ecom_tok > 0, "Expected Online E-Commerce transactions with Token_used"

    # 4. 0% Token_used (all Card_used) boundary
    zero_dir = tmp_path / "issue26_zero"
    shutil.copytree(custom_dir, zero_dir)
    z_df = pd.read_csv(zero_dir / "cleared_transactions.csv", dtype=str, keep_default_na=False)
    z_df["wallet_id"] = ""
    z_df.to_csv(zero_dir / "cleared_transactions.csv", index=False)
    z_bundle = load_dataset(zero_dir)
    z_res = CustomerClassifier(seed=2026).fit_predict(z_bundle)
    z_ds = _extract_embedded_data(render_dashboard_html(datasets={"Zero": (z_bundle, z_res)}))["datasets"]["Zero"]
    for d in z_ds["segment_details"].values():
        if d["total_txns"] > 0:
            assert d["tokens_used"]["token_used_count"] == 0
            assert d["tokens_used"]["token_used_pct"] == 0.0
            assert d["tokens_used"]["card_used_count"] == d["total_txns"]
            assert d["tokens_used"]["card_used_pct"] == 100.0

    # 5. DOM verification: "Tokens Used" section rendered inside Preferred Purchase Channels pie chart (both tabs)
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

renderSegmentProfilesTab(DATA.datasets[currentDs]);
renderRuleSegmentsTab(DATA.datasets[currentDs]);

for (const chartId of ["segChannelPieChart", "ruleChannelPieChart"]) {{
  const pieHtml = elements[chartId].innerHTML;
  if (!pieHtml.includes("Tokens Used")) {{
    throw new Error("Missing 'Tokens Used' section in #" + chartId + ": " + pieHtml);
  }}
  if (!pieHtml.includes("tokens-used-section")) {{
    throw new Error("Missing .tokens-used-section container in #" + chartId);
  }}
  if (!pieHtml.includes("Token_used") || !pieHtml.includes("Card_used")) {{
    throw new Error("Missing Token_used / Card_used labels in #" + chartId + ": " + pieHtml);
  }}
  if (!pieHtml.includes("In-Store POS") || !pieHtml.includes("Online &amp; E-Commerce")) {{
    throw new Error("Missing POS / Online E-Commerce breakdown in #" + chartId + ": " + pieHtml);
  }}
}}
"""
        harness_p = tmp_path / "issue26_dom.js"
        harness_p.write_text(js_harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(harness_p)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Issue #26 JS DOM verification failed:\n{proc.stderr}"


def test_issue27_revolver_rule_boundaries_and_priority_waterfall() -> None:
    """Pin Issue #27 24-byte payment_history Revolver flags (M, 1..9 vs Z, B, N) and 6-tier priority waterfall."""
    from hackathon.report import dashboard as dash_mod

    is_rev_fn = getattr(dash_mod, "is_revolver_payment_history", None)
    assert callable(is_rev_fn), "is_revolver_payment_history must be defined in hackathon.report.dashboard"
    eval_fn = dash_mod.evaluate_rule_segment

    assert list(dash_mod.RULE_SEGMENTS) == [
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "TRAVEL_ORIENTED",
        "REVOLVER",
        "FREQUENT_SHOPPERS",
        "DECLINING_ACTIVITY",
        "OTHERS",
    ]
    assert list(dash_mod.RULE_FOCUS_SEGMENTS) == [
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "TRAVEL_ORIENTED",
        "REVOLVER",
        "FREQUENT_SHOPPERS",
        "DECLINING_ACTIVITY",
    ]

    # 1. Exact 24-byte payment_history token semantics: Z, B, N -> False; M and 1..9 -> True
    for clean_ph in (
        None,
        "",
        "   ",
        "Z" * 24,
        "B" * 24,
        "N" * 24,
        "BZNBBZZNNBBZ" * 2,
        "000000ZZZZZZZZZZZZZZZZZZ",
        "Z" * 24 + "M",  # byte 25 outside 24-month field must be ignored
        "B" * 24 + "9",
    ):
        assert is_rev_fn(clean_ph) is False, f"Expected non-revolver for {clean_ph!r}"

    # M flag at byte 1 (last statement month), middle byte, and byte 24 (oldest of 24 months)
    assert is_rev_fn("M" + "Z" * 23) is True
    assert is_rev_fn("b" * 11 + "m" + "z" * 12) is True  # case-insensitive
    assert is_rev_fn("B" * 23 + "M") is True

    # Every delinquency level 1..9 triggers Revolver anywhere in bytes 1..24
    for digit in "123456789":
        assert is_rev_fn(digit + "B" * 23) is True, f"Digit {digit} at byte 1 must match Revolver"
        assert is_rev_fn("Z" * 23 + digit) is True, f"Digit {digit} at byte 24 must match Revolver"

    # 2. Priority 1 (High-Value / High-Engagement) overrides Travel-Oriented AND Revolver
    assert (
        eval_fn(
            total_spend_12m=1200.0,
            txn_count_6m=8,
            days_since_last_txn=10.0,
            travel_spend_share=0.75,
            spend_trend=-0.5,
            payment_history="9M1BBBBBBBBBZZZZZZZZZZZZ",
        )
        == "HIGH_VALUE_HIGH_ENGAGEMENT"
    )

    # 3. Priority 2 (Travel-Oriented) overrides Revolver, Frequent Shoppers, and Declining Activity
    assert (
        eval_fn(
            total_spend_12m=800.0,
            txn_count_6m=7,
            days_since_last_txn=12.0,
            travel_spend_share=0.5,
            spend_trend=-0.45,
            payment_history="M2BBBBBBBBBBZZZZZZZZZZZZ",
        )
        == "TRAVEL_ORIENTED"
    )

    # 4. Priority 3 (Revolver) overrides Frequent Shoppers AND Declining Activity
    assert (
        eval_fn(
            total_spend_12m=650.0,
            txn_count_6m=9,
            days_since_last_txn=8.0,
            travel_spend_share=0.2,
            spend_trend=-0.6,
            payment_history="BBBBBM" + "Z" * 18,
        )
        == "REVOLVER"
    )
    assert (
        eval_fn(
            total_spend_12m=0.0,
            txn_count_6m=0,
            days_since_last_txn=180.0,
            travel_spend_share=0.0,
            spend_trend=-0.9,
            payment_history="ZZZZZZZZZZZ1ZZZZZZZZZZZZ",
        )
        == "REVOLVER"
    )
    assert (
        eval_fn(
            total_spend_12m=500.0,
            txn_count_6m=8,
            days_since_last_txn=15.0,
            travel_spend_share=0.1,
            spend_trend=0.0,
            is_revolver=True,
        )
        == "REVOLVER"
    )

    # 5. Clean Z/B/N payment_history falls through to Frequent Shoppers -> Declining Activity -> Others
    assert (
        eval_fn(
            total_spend_12m=650.0,
            txn_count_6m=9,
            days_since_last_txn=8.0,
            travel_spend_share=0.2,
            spend_trend=-0.6,
            payment_history="BBBNBZ" + "Z" * 18,
        )
        == "FREQUENT_SHOPPERS"
    )
    assert (
        eval_fn(
            total_spend_12m=400.0,
            txn_count_6m=2,
            days_since_last_txn=120.0,
            travel_spend_share=0.0,
            spend_trend=-0.4,
            payment_history="BBNNZZ" + "Z" * 18,
        )
        == "DECLINING_ACTIVITY"
    )
    assert (
        eval_fn(
            total_spend_12m=400.0,
            txn_count_6m=3,
            days_since_last_txn=25.0,
            travel_spend_share=0.1,
            spend_trend=0.05,
            payment_history="BBNNZZ" + "Z" * 18,
        )
        == "OTHERS"
    )


def test_issue27_revolver_multi_account_pool_and_dashboard_dom(tmp_path: Path) -> None:
    """Pin multi-account Revolver aggregation and Rule-Based (6) dashboard UI rendering."""
    import shutil
    import subprocess

    ds_dir = tmp_path / "issue27_multi"
    generate_dataset(customers_n=40, months=6, end_ym="2026-11", seed=2027, out_dir=ds_dir)

    accts_p = ds_dir / "accounts.csv"
    cards_p = ds_dir / "cards.csv"
    txns_p = ds_dir / "cleared_transactions.csv"
    accts_df = pd.read_csv(accts_p, dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(cards_p, dtype=str, keep_default_na=False)
    txns_df = pd.read_csv(txns_p, dtype=str, keep_default_na=False)
    stmts_df = pd.read_csv(ds_dir / "account_statements.csv", dtype=str, keep_default_na=False)

    ref_dt = max(
        pd.to_datetime(txns_df["txn_date"], format="mixed", dayfirst=True).max(),
        pd.to_datetime(stmts_df["period_end_date"], format="mixed", dayfirst=True).max(),
    )

    # Customer A owns two accounts: primary clean ('BBBB...'), secondary has single delinquency byte '3' at month 14
    cid_multi = accts_df.loc[0, "customer_id"]
    aid_primary = accts_df.loc[0, "account_id"]
    aid_second = accts_df.loc[1, "account_id"]
    accts_df.loc[1, "customer_id"] = cid_multi
    cards_df.loc[cards_df["account_id"] == aid_second, "customer_id"] = cid_multi

    all_multi_mask = (accts_df["customer_id"] == cid_multi) | accts_df["account_id"].isin(
        cards_df.loc[cards_df["customer_id"] == cid_multi, "account_id"]
    )
    accts_df.loc[all_multi_mask, "payment_history"] = "BBBBBBBBBBBBZZZZZZZZZZZZ"
    accts_df.loc[accts_df["account_id"] == aid_second, "payment_history"] = "ZZZZZZZZZZZZZ3ZZZZZZZZZZ"

    # Keep Customer A spend < 1000 CHF & non-travel, while matching Frequent Shoppers (>=6 txns) so Revolver must beat it
    multi_aids = set(accts_df.loc[all_multi_mask, "account_id"])
    template_row = txns_df[txns_df["debit_credit_code"] == "DEBT"].iloc[0].copy()
    txns_df = txns_df[~txns_df["account_id"].isin(multi_aids)].copy()
    extra_txns: list[pd.Series] = []
    for idx_t in range(7):
        r = template_row.copy()
        d_str = (ref_dt - pd.Timedelta(days=6 + idx_t * 5)).strftime("%Y-%m-%d")
        r["transaction_id"] = f"202799{idx_t:010d}"
        r["account_id"] = aid_primary
        r["txn_type_code"] = "1030"
        r["debit_credit_code"] = "DEBT"
        r["txn_date"] = d_str
        r["posting_date"] = d_str
        r["txn_amount"] = "75.00"
        r["posting_amount"] = "75.00"
        r["txn_currency"] = "CHF"
        r["posting_currency"] = "CHF"
        r["merchant_country"] = "CHE"
        r["mcc"] = "5411"
        extra_txns.append(r)
    txns_df = pd.concat([txns_df, pd.DataFrame(extra_txns)], ignore_index=True)

    accts_df.to_csv(accts_p, index=False)
    cards_df.to_csv(cards_p, index=False)
    txns_df.to_csv(txns_p, index=False)

    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=2027).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Issue27DS": (bundle, result)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Issue27DS"]

    cust_by_id = {c["cid"]: c for c in ds["customers"]}
    assert cust_by_id[cid_multi]["rule_seg"] == "REVOLVER"
    rev_detail = ds["rule_segment_details"]["REVOLVER"]
    assert rev_detail["priority_rank"] == 3
    assert rev_detail["customer_count"] >= 1
    assert "payment_history" in payload["ruleFormulas"]["REVOLVER"]

    assert "Rule-Based (6)" in html
    assert "Focus 5 Segments" in html
    assert "All 6 Segments" in html
    assert "Rule-Based (5)" not in html
    assert "All 5 Segments" not in html

    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.devicePixelRatio = 1;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

overviewSegMode = "rules";
renderHeroAndKPIs(DATA.datasets[currentDs]);
const heroRules = elements["heroTakeaway"].innerHTML;
if (!heroRules.includes("Rule-Based (6)")) {{
  throw new Error("Expected Rule-Based (6) in Overview hero: " + heroRules);
}}
if (!heroRules.includes("Revolvers")) {{
  throw new Error("Expected Revolvers count in Rule-Based Overview hero: " + heroRules);
}}

openRuleSegmentProfile("REVOLVER", {{ jumpToTab: false }});
renderRuleSegmentsTab(DATA.datasets[currentDs]);
const headHtml = elements["ruleSegDetailHeader"].innerHTML;
if (!headHtml.includes("Revolver") || !headHtml.includes("Priority #3")) {{
  throw new Error("Expected Revolver Priority #3 in ruleSegDetailHeader: " + headHtml);
}}
const cmpHtml = elements["ruleSegmentCompareTable"].innerHTML;
if (!cmpHtml.includes("Revolver") || !cmpHtml.includes("payment_history")) {{
  throw new Error("Expected Revolver and payment_history row in ruleSegmentCompareTable");
}}
const defHtml = elements["ruleDefinitionsGrid"].innerHTML;
if (!defHtml.includes("Revolver") || !defHtml.includes("Priority #3") || !defHtml.includes("payment_history")) {{
  throw new Error("Expected Revolver Priority #3 & payment_history definition in ruleDefinitionsGrid: " + defHtml);
}}
"""
        harness_p = tmp_path / "issue27_dom.js"
        harness_p.write_text(js_harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(harness_p)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Issue #27 JS DOM verification failed:\n{proc.stderr}"


def test_issue28_non_token_customers_flag_and_pie_chart_display(tmp_path: Path) -> None:
    """Issue #28: Token flag on AI customer segments & display customers not using wallet/token below pie chart."""
    from hackathon.cli import main as cli_main

    base_dir = tmp_path / "issue28_mix"
    generate_dataset(
        customers_n=36, months=6, end_ym="2026-11", seed=2028, out_dir=base_dir, scenario="baseline"
    )
    accts_df = pd.read_csv(base_dir / "accounts.csv", dtype=str, keep_default_na=False)
    custs_df = pd.read_csv(base_dir / "customers.csv", dtype=str, keep_default_na=False)
    tx_p = base_dir / "cleared_transactions.csv"
    tx_df = pd.read_csv(tx_p, dtype=str, keep_default_na=False)

    # Pick 4 distinct customers with organic purchase transactions and force them to Card_used only (no wallet_id)
    org_mask = tx_df["txn_type_code"].isin(["1030", "1040", "1100"])
    aid_to_cid = dict(zip(accts_df["account_id"], accts_df["customer_id"], strict=False))
    tx_cids = tx_df.loc[org_mask, "account_id"].map(aid_to_cid).dropna().unique().tolist()
    assert len(tx_cids) >= 10
    forced_non_token_cids = set(sorted(tx_cids)[:4])
    forced_non_token_aids = set(
        accts_df.loc[accts_df["customer_id"].isin(forced_non_token_cids), "account_id"]
    )

    # Give every other customer's organic transactions a wallet_id so the split is 100% deterministic
    tx_df["wallet_id"] = ""
    other_org_mask = org_mask & (~tx_df["account_id"].isin(forced_non_token_aids))
    tx_df.loc[other_org_mask, "wallet_id"] = "AABBCCDDEE112233"
    tx_df.to_csv(tx_p, index=False)

    bundle = load_dataset(base_dir)
    res = CustomerClassifier(seed=2028).fit_predict(bundle)

    # 1. Sampling invariance: max_accounts=8 must still report exact full-portfolio non-token customer counts
    sampled_html = render_dashboard_html(
        datasets={"Sampled28": (bundle, res)}, max_accounts=8
    )
    sampled_ds = _extract_embedded_data(sampled_html)["datasets"]["Sampled28"]

    html = render_dashboard_html(datasets={"Issue28Mix": (bundle, res)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Issue28Mix"]

    cust_by_id = {c["cid"]: c for c in ds["customers"]}
    name_by_cid = {
        r["customer_id"]: f"{r['first_name']} {r['family_name']}".strip()
        for _, r in custs_df.iterrows()
    }
    expected_non_token_cids: set[str] = set()
    for cid, c in cust_by_id.items():
        assert "token_used" in c and "token_status" in c
        assert "token_used_txns" in c and "card_used_txns" in c
        if cid in forced_non_token_cids:
            assert c["token_used"] is False
            assert c["token_status"] == "Card_used"
            assert c["token_used_txns"] == 0
            assert c["card_used_txns"] > 0
            expected_non_token_cids.add(cid)
        elif c["token_used_txns"] == 0:
            assert c["token_used"] is False
            assert c["token_status"] == "Card_used"
            expected_non_token_cids.add(cid)
        else:
            assert c["token_used"] is True
            assert c["token_status"] == "Token_used"
            assert c["token_used_txns"] > 0

    for a in ds["accounts"]:
        assert "token_used" in a and "token_status" in a
        if a["id"] in forced_non_token_aids:
            assert a["token_used"] is False
            assert a["token_status"] == "Card_used"

    # 2. Segment details (AI customer segments + rule segments) partition customers cleanly
    for seg_key_name in ("segment_details", "rule_segment_details"):
        seg_details = ds[seg_key_name]
        sampled_seg_details = sampled_ds[seg_key_name]
        found_non_tok_cids: set[str] = set()
        tot_non_tok = 0
        tot_tok = 0
        for seg, d in seg_details.items():
            tu = d["tokens_used"]
            assert d["non_token_customer_count"] == tu["non_token_customer_count"]
            assert d["token_customer_count"] == tu["token_customer_count"]
            assert d["non_token_customer_pct"] == tu["non_token_customer_pct"]
            assert d["non_token_customer_count"] + d["token_customer_count"] == d["customer_count"]
            assert sampled_seg_details[seg]["non_token_customer_count"] == d["non_token_customer_count"]
            tot_non_tok += int(d["non_token_customer_count"])
            tot_tok += int(d["token_customer_count"])
            listed = tu["non_token_customers"]
            assert len(listed) == d["non_token_customer_count"]
            for entry in listed:
                assert entry["token_used"] is False
                assert entry["token_status"] == "Card_used"
                assert entry["token_used_txns"] == 0
                assert entry["name"] == name_by_cid.get(entry["cid"], entry["cid"])
                found_non_tok_cids.add(entry["cid"])
        assert found_non_tok_cids == expected_non_token_cids
        assert tot_non_tok == len(expected_non_token_cids)
        assert tot_non_tok + tot_tok == ds["portfolio"]["segmented_customers"]

    # 3. 100% Token_used boundary (0 customers without wallet/token)
    all_tok_dir = tmp_path / "issue28_all_tok"
    shutil.copytree(base_dir, all_tok_dir)
    all_tx = pd.read_csv(all_tok_dir / "cleared_transactions.csv", dtype=str, keep_default_na=False)
    all_tx.loc[all_tx["txn_type_code"].isin(["1030", "1040", "1100"]), "wallet_id"] = "FFEEDDCCBBAA9988"
    all_tx.to_csv(all_tok_dir / "cleared_transactions.csv", index=False)
    all_b = load_dataset(all_tok_dir)
    all_r = CustomerClassifier(seed=2028).fit_predict(all_b)
    all_html = render_dashboard_html(datasets={"AllTok": (all_b, all_r)})
    all_ds = _extract_embedded_data(all_html)["datasets"]["AllTok"]
    for d in all_ds["segment_details"].values():
        active_non_tok = d["tokens_used"]["card_only_active_customer_count"]
        assert active_non_tok == 0

    # 4. CLI classifications.csv carries Token_used & token_status flag
    cli_out = tmp_path / "cli_out"
    assert cli_main(["--in", str(base_dir), "--out", str(cli_out), "--no-dashboard"]) == 0
    cls_df = pd.read_csv(cli_out / "classifications.csv")
    assert {"Token_used", "token_status"} <= set(cls_df.columns)
    cls_by_aid = cls_df.set_index("account_id")
    for aid in forced_non_token_aids:
        if aid in cls_by_aid.index:
            assert bool(cls_by_aid.loc[aid, "Token_used"]) is False
            assert str(cls_by_aid.loc[aid, "token_status"]) == "Card_used"

    # 5. JS DOM verification: non-token customers displayed BELOW the pie chart + Lookup filter
    target_cid = min(forced_non_token_cids)
    target_seg = cust_by_id[target_cid]["seg6"]
    target_rule_seg = cust_by_id[target_cid]["rule_seg"]
    target_name = cust_by_id[target_cid]["name"]

    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

openSegmentProfile({json.dumps(target_seg)}, {{ jumpToTab: false }});
renderSegmentProfilesTab(DATA.datasets[currentDs]);
const segPieHtml = elements["segChannelPieChart"].innerHTML;
const pieIdx = segPieHtml.indexOf("pie-layout");
const nonTokIdx = segPieHtml.indexOf("non-token-customers-section");
if (pieIdx < 0 || nonTokIdx <= pieIdx) {{
  throw new Error("Expected .non-token-customers-section below .pie-layout in #segChannelPieChart: " + segPieHtml);
}}
if (!segPieHtml.includes({json.dumps(target_cid)}) || !segPieHtml.includes({json.dumps(target_name)})) {{
  throw new Error("Expected non-token customer " + {json.dumps(target_cid)} + " / " + {json.dumps(target_name)} + " below pie chart: " + segPieHtml);
}}

openRuleSegmentProfile({json.dumps(target_rule_seg)}, {{ jumpToTab: false }});
renderRuleSegmentsTab(DATA.datasets[currentDs]);
const rulePieHtml = elements["ruleChannelPieChart"].innerHTML;
if (!rulePieHtml.includes("non-token-customers-section") || !rulePieHtml.includes({json.dumps(target_cid)})) {{
  throw new Error("Expected non-token customer in #ruleChannelPieChart: " + rulePieHtml);
}}

applyFilter({{ seg6: {json.dumps(target_seg)}, tokenFlag: "CARD_ONLY" }}, {{ jumpToCustomers: false }});
const bodyHtml = elements["explorerBody"].innerHTML;
if (!bodyHtml.includes({json.dumps(target_cid)})) {{
  throw new Error("Expected filtered Customer Lookup to include non-token customer " + {json.dumps(target_cid)});
}}
for (const c of DATA.datasets[currentDs].customers) {{
  if (c.seg6 === {json.dumps(target_seg)} && c.token_used && bodyHtml.includes(c.cid)) {{
    throw new Error("Filtered CARD_ONLY Customer Lookup leaked token-using customer " + c.cid);
  }}
}}
"""
        harness_p = tmp_path / "issue28_dom.js"
        harness_p.write_text(js_harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(harness_p)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Issue #28 JS DOM verification failed:\n{proc.stderr}"


def test_issue34_individual_customer_and_account_card_product_recommendations(
    tmp_path: Path,
) -> None:
    """Issue #34: individual customer & account Risk/Opportunity, Campaign/Offer, and Retention/Upsell Strategy from cards.product."""
    from hackathon.cli import main as cli_main
    from hackathon.store import protocol as store_proto
    from hackathon.store.memory_store import InMemoryEventStore

    # 1. Priority ladder: 1. Diamond > 2. Gold > 3. Silver > 4. Classic
    assert hasattr(store_proto, "CARD_PRODUCT_PRIORITY")
    assert store_proto.CARD_PRODUCT_PRIORITY == ("Diamond", "Gold", "Silver", "Classic")
    assert store_proto.CARD_PRODUCT_RANK == {
        "Diamond": 1,
        "Gold": 2,
        "Silver": 3,
        "Classic": 4,
    }

    norm = store_proto.normalize_card_product
    nxt = store_proto.next_upgrade_card_product
    resolve_prod = store_proto.resolve_primary_card_product
    derive = store_proto.derive_card_product_strategy

    assert norm("DIAMOND") == "Diamond"
    assert norm("  diamond ") == "Diamond"
    assert norm("PLATINUM") == "Diamond"
    assert norm("GOLD") == "Gold"
    assert norm("SILVER") == "Silver"
    assert norm("CLASSIC") == "Classic"
    assert norm("") == "Classic"
    assert norm(None) == "Classic"

    assert nxt("Classic") == "Silver"
    assert nxt("Silver") == "Gold"
    assert nxt("Gold") == "Diamond"
    assert nxt("Diamond") == ""

    # Active card outranks destroyed/blocked higher-tier historical plastic; active highest tier wins
    p_primary, p_held = resolve_prod(
        [
            {"product": "DIAMOND", "card_status": "BLOCKED", "prod_status": "DEST"},
            {"product": "CLASSIC", "card_status": "READY", "prod_status": "PROD"},
            {"product": "GOLD", "card_status": "READY", "prod_status": "PROD"},
        ]
    )
    assert p_primary == "Gold"
    assert p_held == ["Gold", "Classic"]

    # 2. Exact behavioral × product decision matrix covering Upgrade, Increase card limit,
    #    Reducing membership fee, Increasing Bonus points, and credit-stress guardrails
    for raw_prod, expected_curr, expected_upg in (
        ("CLASSIC", "Classic", "Silver"),
        ("SILVER", "Silver", "Gold"),
        ("GOLD", "Gold", "Diamond"),
        ("DIAMOND", "Diamond", ""),
    ):
        st_hv = derive(
            product=raw_prod,
            customer_segment="HIGH_VALUE_HIGH_ENGAGEMENT",
            payment_class="TRANSACTOR",
            spend_persona="AFFLUENT_TRAVEL_FX",
            trajectory_class="GROWING",
            utilization=0.30,
        )
        assert st_hv["current_product"] == expected_curr
        assert st_hv["upgrade_target_product"] == expected_upg
        assert st_hv["risk_level"] == "opportunity"
        assert expected_curr in st_hv["risk_or_opportunity"]
        assert expected_curr in st_hv["retention_upsell_strategy"]
        if expected_upg:
            assert "Upgrade" in st_hv["campaign_offer"]
            assert expected_upg in st_hv["campaign_offer"]
            assert (
                store_proto.CARD_PRODUCT_RANK[st_hv["upgrade_target_product"]]
                < store_proto.CARD_PRODUCT_RANK[st_hv["current_product"]]
            )
        else:
            # Rank #1 Diamond must never suggest a higher tier upgrade; offers limit increase + bonus points
            assert "Upgrade" not in st_hv["campaign_offer"]
            assert "Increase the Card Limit" in st_hv["campaign_offer"]
            assert "Increasing Bonus Points" in st_hv["campaign_offer"]

    # High utilization full-pay transactor -> Increase the Card Limit
    st_lim = derive(
        product="SILVER",
        customer_segment="DINING_EVERYDAY",
        payment_class="TRANSACTOR",
        spend_persona="EVERYDAY_DOMESTIC",
        trajectory_class="STABLE",
        utilization=0.62,
    )
    assert "Increase the Card Limit" in st_lim["campaign_offer"]
    assert st_lim["upgrade_target_product"] == "Gold"

    # Declining / silent attrition -> Reducing the Membership Fee & Increasing Bonus Points (no upgrade)
    st_churn = derive(
        product="GOLD",
        customer_segment="DECLINING_ACTIVITY",
        payment_class="TRANSACTOR",
        spend_persona="EVERYDAY_DOMESTIC",
        trajectory_class="SILENT_ATTRITION",
        utilization=0.12,
    )
    assert st_churn["upgrade_target_product"] == ""
    assert st_churn["risk_level"] == "watch"
    assert "Reducing the Membership Fee" in st_churn["campaign_offer"]
    assert "Increasing Bonus Points" in st_churn["campaign_offer"]

    # Everyday steady Silver/Gold/Diamond transactor -> Increasing Bonus Points
    st_pts = derive(
        product="SILVER",
        customer_segment="DINING_EVERYDAY",
        payment_class="TRANSACTOR",
        spend_persona="EVERYDAY_DOMESTIC",
        trajectory_class="STABLE",
        utilization=0.18,
    )
    assert "Increasing Bonus Points" in st_pts["campaign_offer"]

    # Revolver / Delinquent / Closed -> never upgrade or increase card limit
    for bad_kwargs, exp_lvl in (
        (
            {
                "product": "CLASSIC",
                "customer_segment": "REVOLVER",
                "payment_class": "CHRONIC_REVOLVER",
                "trajectory_class": "EMERGING_STRESS",
                "utilization": 0.78,
            },
            "high_risk",
        ),
        (
            {
                "product": "GOLD",
                "customer_segment": "REVOLVER",
                "payment_class": "DELINQUENT_DISTRESSED",
                "missed_or_late_rate": 0.25,
                "utilization": 0.85,
            },
            "high_risk",
        ),
        (
            {
                "product": "SILVER",
                "customer_segment": "HIGH_VALUE_HIGH_ENGAGEMENT",
                "payment_class": "TRANSACTOR",
                "is_closed": True,
            },
            "watch",
        ),
    ):
        st_bad = derive(**bad_kwargs)
        assert st_bad["upgrade_target_product"] == ""
        assert st_bad["risk_level"] == exp_lvl
        assert "Upgrade " not in st_bad["campaign_offer"]
        assert "Increase the Card Limit" not in st_bad["campaign_offer"]

    # 3. End-to-end dataset + multi-account multi-product customer + zero static leakage invariant
    base_dir = tmp_path / "issue34_ds"
    generate_dataset(
        customers_n=45, months=12, end_ym="2026-11", seed=2026, out_dir=base_dir, scenario="baseline"
    )
    accts_df = pd.read_csv(base_dir / "accounts.csv", dtype=str, keep_default_na=False)
    cards_df = pd.read_csv(base_dir / "cards.csv", dtype=str, keep_default_na=False)

    # Give customer 0 a second account with a different card product (DIAMOND vs CLASSIC)
    c0_id = accts_df.loc[0, "customer_id"]
    a0_id = accts_df.loc[0, "account_id"]
    a1_id = accts_df.loc[1, "account_id"]
    accts_df.loc[1, "customer_id"] = c0_id
    accts_df.to_csv(base_dir / "accounts.csv", index=False)
    cards_df.loc[cards_df["account_id"] == a0_id, "product"] = "DIAMOND"
    cards_df.loc[cards_df["account_id"] == a1_id, "product"] = "CLASSIC"
    cards_df.loc[cards_df["account_id"] == a1_id, "customer_id"] = c0_id
    cards_df.to_csv(base_dir / "cards.csv", index=False)

    bundle = load_dataset(base_dir)
    res = CustomerClassifier(seed=2026).fit_predict(bundle)

    # Static leakage invariant: flipping all cards.product to GOLD must NOT change behavioral predictions
    flipped_dir = tmp_path / "issue34_flipped"
    shutil.copytree(base_dir, flipped_dir)
    f_cards = pd.read_csv(flipped_dir / "cards.csv", dtype=str, keep_default_na=False)
    f_cards["product"] = "GOLD"
    f_cards.to_csv(flipped_dir / "cards.csv", index=False)
    f_res = CustomerClassifier(seed=2026).fit_predict(load_dataset(flipped_dir))
    pd.testing.assert_series_equal(res.predictions["customer_segment"], f_res.predictions["customer_segment"])
    pd.testing.assert_series_equal(res.predictions["payment_class"], f_res.predictions["payment_class"])
    pd.testing.assert_series_equal(res.predictions["spend_persona"], f_res.predictions["spend_persona"])
    pd.testing.assert_series_equal(res.predictions["trajectory_class"], f_res.predictions["trajectory_class"])

    # 1.8x CHF inflation scale invariance: dimensionless utilization keeps strategy unchanged
    st_scale_1x = derive(
        product="GOLD",
        customer_segment="FREQUENT_SHOPPERS",
        payment_class="TRANSACTOR",
        spend_persona="DIGITAL_ECOM",
        trajectory_class="STABLE",
        utilization=5400.0 / 10000.0,
    )
    st_scale_18x = derive(
        product="GOLD",
        customer_segment="FREQUENT_SHOPPERS",
        payment_class="TRANSACTOR",
        spend_persona="DIGITAL_ECOM",
        trajectory_class="STABLE",
        utilization=(5400.0 * 1.8) / (10000.0 * 1.8),
    )
    assert st_scale_1x == st_scale_18x

    html = render_dashboard_html(datasets={"Seed": (bundle, res)})
    ds = _extract_embedded_data(html)["datasets"]["Seed"]

    # Every account and customer record must carry product-aware ai_insights / fields
    ranks = store_proto.CARD_PRODUCT_RANK
    seen_offers: list[str] = []
    for a in ds["accounts"]:
        assert a["card_product"] in ranks
        assert a["risk_or_opportunity"].strip()
        if a["seg6"] != "REVOLVER":
            assert a["campaign_offer"].strip()
        assert a["retention_upsell_strategy"].strip()
        seen_offers.append(a["campaign_offer"])
        if a["upgrade_target_product"]:
            assert ranks[a["upgrade_target_product"]] < ranks[a["card_product"]]

    for c in ds["customers"]:
        assert c["card_product"] in ranks
        assert len(c["card_products"]) >= 1
        assert c["risk_or_opportunity"].strip()
        if c["seg6"] != "REVOLVER":
            assert c["campaign_offer"].strip()
        assert c["retention_upsell_strategy"].strip()
        if c["upgrade_target_product"]:
            assert ranks[c["upgrade_target_product"]] < ranks[c["card_product"]]
        for s in c["structures"]:
            assert s["card_product"] in ranks
            assert s["risk_or_opportunity"].strip()
            if s["seg6"] != "REVOLVER":
                assert s["campaign_offer"].strip()
            assert s["retention_upsell_strategy"].strip()

    # Multi-account customer c0 holds both Diamond (a0) and Classic (a1) with distinct account-level products
    c0_obj = next(c for c in ds["customers"] if c["cid"] == c0_id)
    assert c0_obj["card_product"] == "Diamond"
    assert c0_obj["card_products"] == ["Diamond", "Classic"]
    s_by_aid = {s["aid"]: s for s in c0_obj["structures"]}
    assert s_by_aid[a0_id]["card_product"] == "Diamond"
    assert s_by_aid[a0_id]["upgrade_target_product"] == ""
    assert s_by_aid[a1_id]["card_product"] == "Classic"
    assert s_by_aid[a0_id]["campaign_offer"] != s_by_aid[a1_id]["campaign_offer"]

    # 4. CLI classifications.csv & Live Customer DB (InMemoryEventStore) parity
    cli_out = tmp_path / "issue34_cli_out"
    assert cli_main(["--in", str(base_dir), "--out", str(cli_out), "--no-dashboard"]) == 0
    cls_df = pd.read_csv(cli_out / "classifications.csv", keep_default_na=False)
    assert {
        "card_product",
        "upgrade_target_product",
        "risk_or_opportunity",
        "campaign_offer",
        "retention_upsell_strategy",
    } <= set(cls_df.columns)
    assert set(cls_df["card_product"]).issubset(set(ranks.keys()))
    non_rev_mask = cls_df["customer_segment"] != "REVOLVER"
    assert (cls_df.loc[non_rev_mask, "campaign_offer"].str.strip() != "").all()

    mem_store = InMemoryEventStore()
    mem_store.import_dataset_zip(base_dir)
    live_list = mem_store.list_customers(limit=50)
    assert live_list["total"] > 0
    for lc in live_list["customers"]:
        assert norm(lc["primary_product"]) in ranks
        assert lc["risk_or_opportunity"].strip()
        if lc["customer_segment"] != "REVOLVER":
            assert lc["campaign_offer"].strip()
        assert lc["retention_upsell_strategy"].strip()
    live_detail = mem_store.get_customer(c0_id)
    assert live_detail is not None
    assert live_detail["risk_or_opportunity"].strip()
    if live_detail["primary_segment"] != "REVOLVER":
        assert live_detail["campaign_offer"].strip()
    assert live_detail["retention_upsell_strategy"].strip()
    assert len(live_detail["accounts"]) >= 2
    for la in live_detail["accounts"]:
        assert la["risk_or_opportunity"].strip()
        if la["customer_segment"] != "REVOLVER":
            assert la["campaign_offer"].strip()
        assert la["retention_upsell_strategy"].strip()

    # Rolling live cycle_spend_chf >> credit_limit_chf must NOT inflate credit-limit utilization >100%
    live_acct = store_proto.build_customer_account_record(
        {
            "account_id": "ACC-LIVE-01",
            "customer_id": "CUST-LIVE-01",
            "credit_limit_chf": 10_000.0,
            "current_balance_chf": 1_500.0,
            "fixed_payment_code": "FULL",
        },
        {
            "customer_segment": "TRAVEL_ORIENTED",
            "payment_class": "TRANSACTOR",
            "spend_persona": "AFFLUENT_TRAVEL_FX",
            "trajectory_class": "GROWING",
            "cycle_spend_chf": 62_400.0,
        },
        [{"product": "GOLD", "card_status": "READY"}],
    )
    assert "624%" not in live_acct.risk_or_opportunity
    assert live_acct.upgrade_target_product == "Diamond"

    # 5. DOM verification: Customer View, Account View, Card Product filter (#fCardProd), and Customer 360° Drill-Down
    assert 'id="fCardProd"' in html
    assert 'id="cdAiStrategyPanel"' in html
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

// Customer View table renders card product & campaign offer
explorerView = "customers";
renderExplorer();
const custBody = elements["explorerBody"].innerHTML;
if (!custBody.includes("Diamond") && !custBody.includes("Classic")) {{
  throw new Error("Expected card product badges in Customer View explorerBody");
}}

// Card Product filter (#fCardProd) narrows rows to Diamond holders
elements["fCardProd"].value = "Diamond";
renderExplorer();
if (!lastFiltered.length || !lastFiltered.every(c => c.card_product === "Diamond" || (c.card_products || []).includes("Diamond"))) {{
  throw new Error("Expected #fCardProd=Diamond to filter only Diamond customers");
}}
elements["fCardProd"].value = "";

// Account View table renders account card product and separate Risk, Opportunity, Campaign/Offer, Strategy columns
explorerView = "accounts";
renderExplorer();
const acctHead = elements["explorerHead"].innerHTML;
const acctBody = elements["explorerBody"].innerHTML;
if (!acctHead.includes("Card Product") || !acctHead.includes("Suggested Campaign / Offer") || !acctHead.includes("Retention / Upsell Strategy")) {{
  throw new Error("Expected Card Product, Suggested Campaign / Offer & Retention / Upsell Strategy columns in Account View header: " + acctHead);
}}
if (!acctBody.includes("Diamond") && !acctBody.includes("Classic")) {{
  throw new Error("Expected card products in Account View body");
}}

// Customer 360° Drill-Down renders customer-level #cdAiStrategyPanel and per-account .acct-ai-strategy
window.openCustomerDrilldown({json.dumps(c0_id)});
const cdAiHtml = elements["cdAiStrategyPanel"].innerHTML;
if ((!cdAiHtml.includes(">Risk<") && !cdAiHtml.includes("Risk or Opportunity")) || !cdAiHtml.includes("Suggested Campaign") || !cdAiHtml.includes("Retention")) {{
  throw new Error("Missing customer-level AI strategy sections in #cdAiStrategyPanel: " + cdAiHtml);
}}
const structsHtml = elements["customerStructuresList"].innerHTML;
if (!structsHtml.includes("acct-ai-strategy") || !structsHtml.includes("Diamond") || !structsHtml.includes("Classic")) {{
  throw new Error("Missing per-account product strategy boxes in #customerStructuresList");
}}
"""
        harness_p = tmp_path / "issue34_dom.js"
        harness_p.write_text(js_harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(harness_p)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Issue #34 JS DOM verification failed:\n{proc.stderr}"


def test_issue38_separate_risk_and_opportunity_panels(tmp_path: Path) -> None:
    """Issue #38: Overview separates Risk and Opportunity into two distinct panels by type, synced with mode & filters."""
    base_dir = tmp_path / "issue38_base"
    rec_dir = tmp_path / "issue38_recession"
    generate_dataset(
        customers_n=60, months=6, end_ym="2026-11", seed=2038, out_dir=base_dir, scenario="baseline"
    )
    generate_dataset(
        customers_n=60,
        months=6,
        end_ym="2026-11",
        seed=2038,
        out_dir=rec_dir,
        scenario="recession-stress",
    )
    base_bundle = load_dataset(base_dir)
    rec_bundle = load_dataset(rec_dir)
    clf = CustomerClassifier(seed=2038)
    base_res = clf.fit_predict(base_bundle)
    rec_res = clf.fit_predict(rec_bundle)

    html = render_dashboard_html(
        datasets={"Baseline": (base_bundle, base_res), "Recession": (rec_bundle, rec_res)}
    )
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["Baseline"]

    # 1. Segment insights explicitly classify type into 'risk' vs 'opportunity' matching risk_level
    for details_key in ("segment_details", "rule_segment_details"):
        risk_segs = set()
        opp_segs = set()
        for seg_key, d in ds[details_key].items():
            ins = d["ai_insights"]
            assert ins.get("insight_type") in {"risk", "opportunity"}, (
                f"Missing insight_type on {details_key}.{seg_key}: {ins}"
            )
            if ins["risk_level"] in {"high_risk", "watch"}:
                assert ins["insight_type"] == "risk"
                risk_segs.add(seg_key)
            else:
                assert ins["risk_level"] == "opportunity"
                assert ins["insight_type"] == "opportunity"
                opp_segs.add(seg_key)
        assert risk_segs == {"REVOLVER", "DECLINING_ACTIVITY"}
        assert opp_segs & risk_segs == set()
        assert len(opp_segs) == 4

    # 2. Portfolio customer Risk vs Opportunity partition & sampling invariance (max_accounts=12 vs 2500)
    p = ds["portfolio"]
    for req_key in (
        "risk_customers",
        "risk_customer_pct",
        "high_risk_customers",
        "watch_risk_customers",
        "opportunity_customers",
        "opportunity_customer_pct",
        "upgrade_opportunity_customers",
        "loyalty_opportunity_customers",
    ):
        assert req_key in p, f"Missing portfolio key {req_key}"
    assert p["risk_customers"] == p["high_risk_customers"] + p["watch_risk_customers"]
    assert (
        p["opportunity_customers"]
        == p["upgrade_opportunity_customers"] + p["loyalty_opportunity_customers"]
    )
    assert p["risk_customers"] + p["opportunity_customers"] == p["segmented_customers"]
    assert p["risk_customers"] > 0 and p["opportunity_customers"] > 0

    sampled_html = render_dashboard_html(
        datasets={"Baseline": (base_bundle, base_res)}, max_accounts=12
    )
    sampled_p = _extract_embedded_data(sampled_html)["datasets"]["Baseline"]["portfolio"]
    for inv_key in (
        "risk_customers",
        "high_risk_customers",
        "watch_risk_customers",
        "opportunity_customers",
        "upgrade_opportunity_customers",
        "loyalty_opportunity_customers",
    ):
        assert sampled_p[inv_key] == p[inv_key]

    # 3. 1.8x CHF scale invariance preserves Risk vs Opportunity customer partition
    scaled_dir = tmp_path / "issue38_scaled"
    scaled_dir.mkdir(parents=True, exist_ok=True)
    for csv_p in base_dir.glob("*.csv"):
        df_s = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name == "accounts.csv":
            for col in ("credit_limit_amt", "cash_limit_amt", "current_balance_amt", "highest_payment_amt"):
                vals = pd.to_numeric(df_s[col], errors="coerce") * 1.8
                df_s[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        elif csv_p.name == "cards.csv":
            for col in ("spending_limit_amt", "cash_limit_amt", "available_amt", "transferable_credit_amt"):
                vals = pd.to_numeric(df_s[col], errors="coerce") * 1.8
                df_s[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        elif csv_p.name == "account_statements.csv":
            for col in (
                "opening_balance_amt",
                "total_debits_amt",
                "total_credits_amt",
                "closing_balance_amt",
                "closing_min_payment_amt",
                "credit_limit_amt",
            ):
                vals = pd.to_numeric(df_s[col], errors="coerce") * 1.8
                df_s[col] = vals.map(lambda x: "" if pd.isna(x) else f"{round(x)}")
        elif csv_p.name == "cleared_transactions.csv":
            for col in ("txn_amount", "posting_amount", "markup_amt"):
                vals = pd.to_numeric(df_s[col], errors="coerce") * 1.8
                df_s[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        df_s.to_csv(scaled_dir / csv_p.name, index=False)
    scaled_bundle = load_dataset(scaled_dir)
    scaled_res = CustomerClassifier(seed=2038).fit_predict(scaled_bundle)
    scaled_p = _extract_embedded_data(
        render_dashboard_html(datasets={"Scaled": (scaled_bundle, scaled_res)})
    )["datasets"]["Scaled"]["portfolio"]
    tot_c = max(1, p["segmented_customers"])
    assert abs(scaled_p["risk_customers"] - p["risk_customers"]) / tot_c <= 0.05
    assert abs(scaled_p["opportunity_customers"] - p["opportunity_customers"]) / tot_c <= 0.05

    # 4. Overview tab DOM contains two separate panels (#overviewRiskPanel & #overviewOpportunityPanel)
    ov_start = html.index('id="panel-overview"')
    ov_end = html.index('id="panel-segments"')
    ov_html = html[ov_start:ov_end]
    assert 'id="overviewRiskOpportunityGrid"' in ov_html
    assert 'id="overviewRiskPanel"' in ov_html
    assert 'id="overviewOpportunityPanel"' in ov_html
    assert (
        ov_html.index('id="customerSegmentsCard"')
        < ov_html.index('id="overviewRiskOpportunityGrid"')
        < ov_html.index('id="axesGrid"')
    )
    assert 'id="fRiskType"' in html

    # 5. Real Node JS DOM verification of strict separation, mode switching, filters, and empty boundaries
    node_bin = shutil.which("node")
    assert node_bin is not None
    m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert m is not None
    js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

// A. Initial AI Clustering mode: Risk panel has ONLY risk segments; Opportunity panel has ONLY opportunity segments
const riskSegHtml = elements["overviewRiskSegments"].innerHTML;
const oppSegHtml = elements["overviewOpportunitySegments"].innerHTML;
for (const rSeg of ["REVOLVER", "DECLINING_ACTIVITY"]) {{
  if (!riskSegHtml.includes('data-ro-seg="' + rSeg + '"')) {{
    throw new Error("Expected risk segment " + rSeg + " in #overviewRiskSegments: " + riskSegHtml);
  }}
  if (oppSegHtml.includes('data-ro-seg="' + rSeg + '"')) {{
    throw new Error("Risk segment " + rSeg + " leaked into #overviewOpportunitySegments!");
  }}
}}
for (const oSeg of ["HIGH_VALUE_HIGH_ENGAGEMENT", "FREQUENT_SHOPPERS", "TRAVEL_ORIENTED", "DINING_EVERYDAY"]) {{
  if (!oppSegHtml.includes('data-ro-seg="' + oSeg + '"')) {{
    throw new Error("Expected opportunity segment " + oSeg + " in #overviewOpportunitySegments: " + oppSegHtml);
  }}
  if (riskSegHtml.includes('data-ro-seg="' + oSeg + '"')) {{
    throw new Error("Opportunity segment " + oSeg + " leaked into #overviewRiskSegments!");
  }}
}}

// B. Switching overviewSegMode to 'rules' updates both Risk & Opportunity panels
overviewSegMode = "rules";
renderRiskAndOpportunityPanels(DATA.datasets[currentDs]);
const riskRuleHtml = elements["overviewRiskSegments"].innerHTML;
const oppRuleHtml = elements["overviewOpportunitySegments"].innerHTML;
if (!oppRuleHtml.includes('data-ro-seg="OTHERS"') || oppRuleHtml.includes('data-ro-seg="DINING_EVERYDAY"')) {{
  throw new Error("Rule-based Opportunity panel did not switch DINING_EVERYDAY -> OTHERS: " + oppRuleHtml);
}}
if (!riskRuleHtml.includes('data-ro-seg="REVOLVER"') || !riskRuleHtml.includes('data-ro-seg="DECLINING_ACTIVITY"')) {{
  throw new Error("Rule-based Risk panel missing REVOLVER or DECLINING_ACTIVITY: " + riskRuleHtml);
}}

// C. Customer Lookup #fRiskType filter works across risk, high_risk, watch, opportunity, upgrade in Customer & Account views
explorerView = "customers";
applyFilter({{ riskType: "risk" }}, {{ jumpToCustomers: false }});
if (!lastFiltered.length || !lastFiltered.every(c => c.risk_level === "high_risk" || c.risk_level === "watch")) {{
  throw new Error("Expected riskType=risk to filter only risk customers");
}}
applyFilter({{ riskType: "opportunity" }}, {{ jumpToCustomers: false }});
if (!lastFiltered.length || !lastFiltered.every(c => c.risk_level === "opportunity")) {{
  throw new Error("Expected riskType=opportunity to filter only opportunity customers");
}}
applyFilter({{ riskType: "upgrade" }}, {{ jumpToCustomers: false }});
if (!lastFiltered.every(c => c.risk_level === "opportunity" && !!c.upgrade_target_product)) {{
  throw new Error("Expected riskType=upgrade to filter only upgrade-eligible opportunity customers");
}}
explorerView = "accounts";
applyFilter({{ riskType: "risk" }}, {{ jumpToCustomers: false }});
if (!lastFiltered.length || !lastFiltered.every(a => a.risk_level === "high_risk" || a.risk_level === "watch")) {{
  throw new Error("Expected riskType=risk in Account View to filter only risk accounts");
}}
clearFilters();
if (elements["fRiskType"].value !== "") {{
  throw new Error("Expected clearFilters() to reset #fRiskType");
}}

// D. Empty / zero-count dataset resilience (no NaN or crash)
renderRiskAndOpportunityPanels({{
  portfolio: {{ segmented_customers: 0, risk_customers: 0, risk_customer_pct: 0, high_risk_customers: 0, watch_risk_customers: 0, opportunity_customers: 0, opportunity_customer_pct: 0, upgrade_opportunity_customers: 0, loyalty_opportunity_customers: 0 }},
  segment_details: {{}},
  rule_segment_details: {{}},
  profiles: [],
}});
if (elements["overviewRiskSegments"].innerHTML.includes("NaN") || elements["overviewOpportunitySegments"].innerHTML.includes("NaN")) {{
  throw new Error("NaN rendered on empty dataset in Risk/Opportunity panels");
}}
"""
    harness_p = tmp_path / "issue38_dom.js"
    harness_p.write_text(js_harness, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, str(harness_p)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"Issue #38 JS DOM verification failed:\n{proc.stderr}"


def test_account_gmm_train_and_reuse(tmp_path: Path) -> None:
    import numpy as np

    data = tmp_path / "train"
    generate_dataset(customers_n=80, months=12, end_ym="2026-11", seed=19, out_dir=data)
    train = tmp_path / "fit"
    args = ["--in", str(data), "--out", str(train)]
    assert "--train-gmm" in build_parser().format_help()
    assert cli_main([*args, "--train-gmm"]) == 0
    model = train / "account_gmm.json"
    assert "Account segmentation · GMM" in (train / "dashboard.html").read_text()
    assert "Mixed profiles and migration" in (train / "dashboard.html").read_text()
    assert "segment_code" not in model.read_text()
    config = json.loads(model.read_text())
    assert config["covariance_type"] == "tied"
    assert config["robust"] is True
    pred = pd.read_csv(train / "classifications.csv")
    probs = pred[[f"gmm_p{i}" for i in range(1, 7)]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    np.testing.assert_array_equal(pred.gmm_cluster, probs.argmax(axis=1) + 1)
    reuse = tmp_path / "reuse"
    assert cli_main(["--in", str(data), "--out", str(reuse), "--apply-gmm", str(model),
                     "--seed", "99", "--no-dashboard"]) == 0
    again = pd.read_csv(reuse / "classifications.csv")
    pd.testing.assert_frame_equal(pred.filter(regex="^gmm_"), again.filter(regex="^gmm_"))
    assert not (reuse / "account_gmm.json").exists()
    pd.testing.assert_frame_equal(pred[["profiles_h1", "profiles_h2", "profile_change"]],
                                  again[["profiles_h1", "profiles_h2", "profile_change"]])


def test_profile_migration_uses_recurring_categories_and_aligned_cycles(tmp_path: Path) -> None:
    from dataclasses import replace

    from hackathon.model import account_gmm

    data = tmp_path / "portfolio"
    generate_dataset(customers_n=2, months=12, end_ym="2026-11", seed=19, out_dir=data)
    bundle = load_dataset(data)
    assert hasattr(account_gmm, "profile_migration")
    stmts = bundle.statements.sort_values("period_end_date_dt")
    first, second = bundle.accounts.account_id
    rows = []
    for account in (first, second):
        for i, sid in enumerate(stmts.loc[stmts.account_id == account, "statement_id"]):
            codes = ["5999", "4511"] if account == second else ["5999" if i < 6 else "4511"]
            for code in codes:
                rows.append((account, sid, code, "organic_spend"))
            if i in (0, 1):
                rows.append((account, sid, "5411", "organic_spend"))
            if i == 1:
                rows.append((account, sid, "5411", "spend_reversal"))
    tx = pd.DataFrame(rows, columns=["account_id", "statement_id", "mcc_clean", "txn_role"])
    sample = replace(bundle, transactions=tx, statements=stmts.iloc[::-1])
    result = account_gmm.profile_migration(sample)
    assert result.loc[first, "profiles_h1"] == "Shopping"
    assert result.loc[first, "profiles_h2"] == "Travel"
    assert result.loc[first, "profile_change"] == "Changed"
    assert result.loc[first, "migration_p"] == pytest.approx(2 / 924)
    assert result.loc[second, "profiles_h1"] == "Shopping + Travel"
    assert result.loc[second, "profiles_h2"] == "Shopping + Travel"
    assert result.loc[second, "profile_change"] == "No confirmed change"
    assert result.loc[second, "migration_p"] == 1
    # A missing month cannot be bridged by an earlier, nonconsecutive statement.
    gap = stmts.copy()
    gap.loc[gap.index[:2], "period_end_date_dt"] -= pd.DateOffset(months=1)
    for partial in (
        replace(sample, statements=gap),
        replace(sample, statements=stmts.iloc[2:]),
        replace(sample, transactions=tx.iloc[:0]),
    ):
        missing = account_gmm.profile_migration(partial)
        assert missing.profile_change.eq("Insufficient data").all()
        assert missing.migration_p.isna().all()


def test_issue39_separate_columns_risk_opportunity_campaign_strategy(tmp_path: Path) -> None:
    """Issue #39: Separate columns & fields for Risk, Opportunity, Suggested Campaign / Offer, and Retention / Upsell Strategy."""
    from hackathon.live_contracts import (
        CustomerAccountRecord,
        CustomerDetailResponse,
        CustomerSegmentView,
    )
    from hackathon.store import InMemoryEventStore
    from hackathon.store import protocol as store_proto

    derive = store_proto.derive_card_product_strategy

    # 1. Every behavioral x card-product branch emits distinct non-empty risk, opportunity, campaign_offer, retention_upsell_strategy
    matrix_cases = [
        {"product": "CLASSIC", "customer_segment": "HIGH_VALUE_HIGH_ENGAGEMENT", "payment_class": "TRANSACTOR", "trajectory_class": "GROWING", "utilization": 0.25},
        {"product": "SILVER", "customer_segment": "DINING_EVERYDAY", "payment_class": "TRANSACTOR", "trajectory_class": "STABLE", "utilization": 0.58},
        {"product": "SILVER", "customer_segment": "DINING_EVERYDAY", "payment_class": "TRANSACTOR", "trajectory_class": "STABLE", "utilization": 0.18},
        {"product": "CLASSIC", "customer_segment": "DINING_EVERYDAY", "payment_class": "TRANSACTOR", "trajectory_class": "STABLE", "utilization": 0.15},
        {"product": "GOLD", "customer_segment": "TRAVEL_ORIENTED", "payment_class": "TRANSACTOR", "spend_persona": "AFFLUENT_TRAVEL_FX", "utilization": 0.22},
        {"product": "DIAMOND", "customer_segment": "HIGH_VALUE_HIGH_ENGAGEMENT", "payment_class": "TRANSACTOR", "utilization": 0.50},
        {"product": "DIAMOND", "customer_segment": "DINING_EVERYDAY", "payment_class": "TRANSACTOR", "utilization": 0.12},
        {"product": "GOLD", "customer_segment": "DECLINING_ACTIVITY", "payment_class": "TRANSACTOR", "trajectory_class": "SILENT_ATTRITION", "utilization": 0.10},
        {"product": "CLASSIC", "customer_segment": "REVOLVER", "payment_class": "CHRONIC_REVOLVER", "fixed_payment_code": "FULL", "utilization": 0.76},
        {"product": "GOLD", "customer_segment": "REVOLVER", "payment_class": "DELINQUENT_DISTRESSED", "missed_or_late_rate": 0.25, "utilization": 0.88},
        {"product": "SILVER", "customer_segment": "HIGH_VALUE_HIGH_ENGAGEMENT", "payment_class": "TRANSACTOR", "is_closed": True},
    ]
    for kwargs in matrix_cases:
        out = derive(**kwargs)
        is_non_paying_rev = (
            kwargs.get("customer_segment") == "REVOLVER"
            and (
                kwargs.get("payment_class") == "DELINQUENT_DISTRESSED"
                or float(kwargs.get("missed_or_late_rate", 0.0)) > 0.0
            )
        )
        for col_key in ("risk", "opportunity", "campaign_offer", "retention_upsell_strategy"):
            assert col_key in out, f"Missing {col_key} in derive_card_product_strategy({kwargs})"
            if col_key == "campaign_offer" and is_non_paying_rev:
                assert out[col_key] == "", f"Expected blank campaign_offer for non-paying Revolver {kwargs}"
            else:
                assert str(out[col_key]).strip(), f"Empty {col_key} for {kwargs}"
        assert out["risk"] != out["opportunity"]

    # 1.8x CHF scale invariance holds across all 4 separate fields
    s_1x = derive(
        product="GOLD",
        customer_segment="TRAVEL_ORIENTED",
        payment_class="TRANSACTOR",
        utilization=4800.0 / 10000.0,
    )
    s_18x = derive(
        product="GOLD",
        customer_segment="TRAVEL_ORIENTED",
        payment_class="TRANSACTOR",
        utilization=(4800.0 * 1.8) / (10000.0 * 1.8),
    )
    assert s_1x == s_18x

    # 2. Dashboard payload, CLI classifications.csv, and Live Customer DB contracts expose all 4 separate fields
    ds_dir = tmp_path / "issue39_ds"
    generate_dataset(
        customers_n=40, months=6, end_ym="2026-11", seed=2039, out_dir=ds_dir, scenario="recession-stress"
    )
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=2039).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Seed": (bundle, res)})
    ds = _extract_embedded_data(html)["datasets"]["Seed"]

    for a in ds["accounts"]:
        assert a["risk"].strip()
        assert a["opportunity"].strip()
        if a["seg6"] != "REVOLVER":
            assert a["campaign_offer"].strip()
        assert a["retention_upsell_strategy"].strip()
        assert a["risk"] != a["opportunity"]

    for c in ds["customers"]:
        assert c["risk"].strip()
        assert c["opportunity"].strip()
        if c["seg6"] != "REVOLVER":
            assert c["campaign_offer"].strip()
        assert c["retention_upsell_strategy"].strip()
        assert c["risk"] != c["opportunity"]
        for s in c["structures"]:
            assert s["risk"].strip()
            assert s["opportunity"].strip()
            if s["seg6"] != "REVOLVER":
                assert s["campaign_offer"].strip()
            assert s["retention_upsell_strategy"].strip()

    for details_key in ("segment_details", "rule_segment_details"):
        for seg_code, seg_d in ds[details_key].items():
            ins = seg_d["ai_insights"]
            for k in ("risk", "opportunity", "campaign_offer", "retention_upsell_strategy"):
                assert str(ins.get(k, "")).strip(), f"Missing {k} on {details_key}[{seg_code}]"
            assert ins["risk"] != ins["opportunity"]

    cli_out = tmp_path / "issue39_cli"
    assert cli_main(["--in", str(ds_dir), "--out", str(cli_out), "--no-dashboard"]) == 0
    cls_df = pd.read_csv(cli_out / "classifications.csv", keep_default_na=False)
    for col in ("risk", "opportunity", "campaign_offer", "retention_upsell_strategy"):
        assert col in cls_df.columns, f"Missing {col} in classifications.csv"
        if col == "campaign_offer":
            assert (cls_df.loc[cls_df["customer_segment"] != "REVOLVER", col].str.strip() != "").all()
        else:
            assert (cls_df[col].str.strip() != "").all()

    mem_store = InMemoryEventStore()
    mem_store.import_dataset_zip(ds_dir)
    live_custs = mem_store.list_customers(limit=25)["customers"]
    assert len(live_custs) > 0
    for lc in live_custs:
        view_obj = CustomerSegmentView.from_dict(lc)
        assert view_obj.risk.strip()
        assert view_obj.opportunity.strip()
        if view_obj.customer_segment != "REVOLVER":
            assert view_obj.campaign_offer.strip()
        assert view_obj.retention_upsell_strategy.strip()
    detail_dict = mem_store.get_customer(live_custs[0]["customer_id"])
    assert detail_dict is not None
    detail_obj = CustomerDetailResponse.from_dict(detail_dict)
    assert detail_obj.risk.strip()
    assert detail_obj.opportunity.strip()
    if detail_obj.primary_segment != "REVOLVER":
        assert detail_obj.campaign_offer.strip()
    assert detail_obj.retention_upsell_strategy.strip()
    for la in detail_obj.accounts:
        assert isinstance(la, CustomerAccountRecord)
        assert la.risk.strip()
        assert la.opportunity.strip()
        if la.customer_segment != "REVOLVER":
            assert la.campaign_offer.strip()
        assert la.retention_upsell_strategy.strip()

    # Live Customer DB HTML table headers include separate columns
    for live_th in (
        "<th>Risk</th>",
        "<th>Opportunity</th>",
        "<th>Suggested Campaign / Offer</th>",
        "<th>Retention / Upsell Strategy</th>",
    ):
        assert live_th in html, f"Missing {live_th} in dashboard/live HTML"

    # 3. JS DOM execution: Customer View, Account View, Segment Comparison matrices, Drill-Down, and CSV Export
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
        assert m is not None
        first_cid = ds["customers"][0]["cid"]
        js_harness = f"""
const elements = {{}};
let capturedCsvText = "";
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    href: "",
    download: "",
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    removeChild() {{}},
    insertBefore() {{}},
    click() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.Blob = class Blob {{
  constructor(parts) {{
    capturedCsvText = parts.join("");
  }}
}};
global.URL = {{
  createObjectURL() {{ return "blob:test"; }},
  revokeObjectURL() {{}},
}};
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  body: makeEl("body"),
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

function extractThTexts(theadHtml) {{
  return [...theadHtml.matchAll(/<th[^>]*>([\\s\\S]*?)<\\/th>/g)].map(x => x[1].replace(/<[^>]+>/g, "").trim());
}}
function countFirstRowTds(tbodyHtml) {{
  const trMatch = tbodyHtml.match(/<tr[^>]*>([\\s\\S]*?)<\\/tr>/);
  if (!trMatch) return 0;
  return [...trMatch[1].matchAll(/<td\\b/g)].length;
}}

for (const viewMode of ["customers", "accounts"]) {{
  explorerView = viewMode;
  renderExplorer();
  const headHtml = elements["explorerHead"].innerHTML;
  const bodyHtml = elements["explorerBody"].innerHTML;
  if (headHtml.includes("Risk / Opportunity")) {{
    throw new Error("Combined Risk / Opportunity header still present in " + viewMode + ": " + headHtml);
  }}
  const ths = extractThTexts(headHtml);
  for (const reqCol of ["Risk", "Opportunity", "Suggested Campaign / Offer", "Retention / Upsell Strategy"]) {{
    if (!ths.includes(reqCol)) {{
      throw new Error("Missing separate column '" + reqCol + "' in " + viewMode + " headers: " + JSON.stringify(ths));
    }}
  }}
  const tdCount = countFirstRowTds(bodyHtml);
  if (tdCount !== ths.length) {{
    throw new Error("Column/cell count mismatch in " + viewMode + ": " + ths.length + " headers vs " + tdCount + " cells");
  }}

  exportFilteredCsv();
  const headerCols = capturedCsvText.split("\\n")[0].split(",");
  for (const csvCol of ["risk", "opportunity", "campaign_offer", "retention_upsell_strategy"]) {{
    if (!headerCols.includes(csvCol)) {{
      throw new Error("Missing CSV column '" + csvCol + "' in " + viewMode + " export: " + headerCols.join(","));
    }}
  }}
}}

// Segment comparison matrices also separate Risk and Opportunity rows
renderSegmentComparison(DATA.datasets[currentDs]);
const segCmp = elements["segmentCompareTable"].innerHTML;
if (!segCmp.includes(">Risk<") || !segCmp.includes(">Opportunity<") || segCmp.includes(">Risk or Opportunity<")) {{
  throw new Error("segmentCompareTable did not separate Risk and Opportunity rows");
}}
renderRuleSegmentComparison(DATA.datasets[currentDs]);
const ruleCmp = elements["ruleSegmentCompareTable"].innerHTML;
if (!ruleCmp.includes(">Risk<") || !ruleCmp.includes(">Opportunity<") || ruleCmp.includes(">Risk or Opportunity<")) {{
  throw new Error("ruleSegmentCompareTable did not separate Risk and Opportunity rows");
}}

// Customer 360 drill-down separates Risk and Opportunity
window.openCustomerDrilldown({json.dumps(first_cid)});
const cdAi = elements["cdAiStrategyPanel"].innerHTML;
if (!cdAi.includes(">Risk<") || !cdAi.includes(">Opportunity<")) {{
  throw new Error("cdAiStrategyPanel did not separate Risk and Opportunity cards: " + cdAi);
}}
"""
        harness_p = tmp_path / "issue39_dom.js"
        harness_p.write_text(js_harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(harness_p)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"Issue #39 JS DOM verification failed:\n{proc.stderr}"


def test_classic_and_silver_merged_into_classic_tier_across_dashboard(tmp_path: Path) -> None:
    """Classic and Silver raw card products merge additively into 'Classic' across the 3-tier dashboard contract."""
    from hackathon.report.dashboard import CARD_TIER_ORDER, normalize_card_tier

    assert CARD_TIER_ORDER == ("Classic", "Gold", "Platinum")
    for raw_classic in ("CLASSIC", "SILVER", "  silver ", "Standard", "", None):
        assert normalize_card_tier(raw_classic) == "Classic"
    assert normalize_card_tier("GOLD") == "Gold"
    assert normalize_card_tier("PLATINUM") == "Platinum"
    assert normalize_card_tier("DIAMOND") == "Platinum"

    ds_dir = tmp_path / "merge_classic_silver"
    generate_dataset(
        customers_n=45, months=6, end_ym="2026-11", seed=411, out_dir=ds_dir, scenario="baseline"
    )
    bundle = load_dataset(ds_dir)
    assert (bundle.cards["product"].str.upper() == "SILVER").any()
    assert (bundle.cards["product"].str.upper() == "CLASSIC").any()

    res = CustomerClassifier(seed=411).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Merged": (bundle, res)})
    ds = _extract_embedded_data(html)["datasets"]["Merged"]

    raw_prods = bundle.cards["product"].astype(str).str.strip().str.upper()
    expected_classic_cards = int(
        (~raw_prods.str.contains("GOLD|PLATINUM|DIAMOND", regex=True)).sum()
    )
    expected_gold_cards = int(raw_prods.str.contains("GOLD", regex=False).sum())
    expected_plat_cards = int(raw_prods.str.contains("PLATINUM|DIAMOND", regex=True).sum())

    for details_map in (ds["segment_details"], ds["rule_segment_details"]):
        tot_by_tier = {"Classic": 0, "Gold": 0, "Platinum": 0}
        for d in details_map.values():
            tiers = {t["tier"]: int(t["count"]) for t in d["card_tier_breakdown"]}
            assert list(tiers.keys()) == ["Classic", "Gold", "Platinum"]
            for k, v in tiers.items():
                tot_by_tier[k] += v
        assert tot_by_tier["Classic"] == expected_classic_cards
        assert tot_by_tier["Gold"] == expected_gold_cards
        assert tot_by_tier["Platinum"] == expected_plat_cards


def test_overview_pie_chart_and_simplified_selected_segment(tmp_path: Path) -> None:
    """Overview shows segment pie chart between quick filters & segmentation filters and a single simplified selected segment card."""
    ds_dir = tmp_path / "ov_pie_ds"
    generate_dataset(
        customers_n=45, months=6, end_ym="2026-11", seed=2035, out_dir=ds_dir, scenario="baseline"
    )
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=2035).fit_predict(bundle)
    html = render_dashboard_html(datasets={"OverviewPie": (bundle, res)})
    payload = _extract_embedded_data(html)
    ds = payload["datasets"]["OverviewPie"]

    # 1. DOM order on #panel-overview: #kpiGrid (quick filters) -> #overviewSegPieCard -> #customerSegmentsCard
    ov_start = html.index('id="panel-overview"')
    ov_end = html.index('id="panel-segments"')
    ov_html = html[ov_start:ov_end]
    assert 'id="overviewSegPieCard"' in ov_html
    kpi_idx = ov_html.index('id="kpiGrid"')
    pie_idx = ov_html.index('id="overviewSegPieCard"')
    seg_card_idx = ov_html.index('id="customerSegmentsCard"')
    assert kpi_idx < pie_idx < seg_card_idx
    assert 'id="overviewSegPieChart"' in ov_html

    # 2. Simplified plain-English action text across all AI & Rule segments (no corporate jargon)
    banned_jargon = (
        "top-of-wallet",
        "cross-sell",
        "upsell",
        "proactive limit care",
        "median recency",
        "fx share",
        "graduate ",
    )
    for details_key in ("segment_details", "rule_segment_details"):
        for seg_key, d in ds[details_key].items():
            strat = str(d["ai_insights"]["retention_upsell_strategy"]).strip()
            assert strat, f"Empty strategy for {details_key}.{seg_key}"
            low = strat.lower()
            for term in banned_jargon:
                assert term not in low, f"Jargon {term!r} still in {seg_key} action text: {strat}"

    # 3. Real JS execution verifying pie chart, single selected segment, simplified card, Card Type header, and action callout
    node_bin = shutil.which("node")
    assert node_bin is not None
    m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert m is not None
    js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "dark"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

// A. Pie chart renders SVG slices & legend for all 6 AI segments
const pieHtml = elements["overviewSegPieChart"].innerHTML;
if (!pieHtml.includes("<svg") || !pieHtml.includes("data-select-seg=")) {{
  throw new Error("Expected interactive SVG pie chart in #overviewSegPieChart: " + pieHtml);
}}
for (const seg of DATA.axes.customer_segment) {{
  if (!pieHtml.includes('data-select-seg="' + seg + '"')) {{
    throw new Error("Missing segment " + seg + " in overview pie chart");
  }}
}}

// B. Only the 1 selected segment is rendered in #seg6Grid (not all 6)
const segHtml1 = elements["seg6Grid"].innerHTML;
const tileCount1 = (segHtml1.match(/class="seg6-tile\\b/g) || []).length;
if (tileCount1 !== 1) {{
  throw new Error("Expected exactly 1 selected segment tile in #seg6Grid, got " + tileCount1);
}}
const firstSeg = DATA.axes.customer_segment[0];
if (!segHtml1.includes('data-seg6="' + firstSeg + '"')) {{
  throw new Error("Expected default selected segment " + firstSeg + " in #seg6Grid");
}}

// C. Simplified content: Monthly Spend, Revenue, Churn Risk kept; next section reduced to Revenue per Customer only
for (const kpiLbl of ["Monthly Spend", "Revenue", "Churn Risk"]) {{
  if (!segHtml1.includes(kpiLbl)) throw new Error("Missing KPI " + kpiLbl + " in selected segment card");
}}
if (!segHtml1.includes("seg-rev-box") || !segHtml1.includes("/ customer")) {{
  throw new Error("Missing revenue per customer box in selected segment card");
}}
if (segHtml1.includes("Total spend") || segHtml1.includes("seg-rev-note") || segHtml1.includes("Churn def:") || segHtml1.includes("seg-narrative-mini")) {{
  throw new Error("Cluttered revenue calc / total spend / narrative remained in selected segment card: " + segHtml1);
}}

// D. Card Type naming simplified, no repeated tier list in header, pills kept under bar
if (!segHtml1.includes("<span>Card Type</span>")) {{
  throw new Error("Expected simplified 'Card Type' heading: " + segHtml1);
}}
if (segHtml1.includes("Card-Type Mix") || segHtml1.includes("Classic ·")) {{
  throw new Error("Repeated Card-Type Mix definition remained in header: " + segHtml1);
}}
const barPos = segHtml1.indexOf("seg-tier-bar");
const pillsPos = segHtml1.indexOf("seg-tier-pills");
if (barPos < 0 || pillsPos <= barPos) {{
  throw new Error("Expected .seg-tier-pills descriptions under .seg-tier-bar");
}}

// E. Suggested campaign replaced with simplified action text (formerly grey text under box), not repeated under box
const d0 = DATA.datasets[currentDs].segment_details[firstSeg];
const expectedAction = d0.ai_insights.retention_upsell_strategy;
const oldOffer = d0.ai_insights.campaign_offer;
if (!segHtml1.includes(expectedAction)) {{
  throw new Error("Expected simplified action text inside callout box: " + expectedAction);
}}
if (segHtml1.includes(oldOffer)) {{
  throw new Error("Old promo campaign_offer still rendered on Overview tile: " + oldOffer);
}}
const actionOccurrences = segHtml1.split(expectedAction).length - 1;
if (actionOccurrences !== 1) {{
  throw new Error("Expected action text once (inside box, not repeated under box), got " + actionOccurrences);
}}

// F. Selecting another segment updates the single card, and switching to Rule-Based updates pie + falls back cleanly
selectOverviewSegment("DINING_EVERYDAY");
const segHtmlDining = elements["seg6Grid"].innerHTML;
if ((segHtmlDining.match(/class="seg6-tile\\b/g) || []).length !== 1 || !segHtmlDining.includes('data-seg6="DINING_EVERYDAY"')) {{
  throw new Error("Selecting DINING_EVERYDAY failed to render single DINING_EVERYDAY tile");
}}
overviewSegMode = "rules";
renderCustomerSegments(DATA.datasets[currentDs]);
const segHtmlRules = elements["seg6Grid"].innerHTML;
if ((segHtmlRules.match(/class="seg6-tile\\b/g) || []).length !== 1 || segHtmlRules.includes('data-seg6="DINING_EVERYDAY"')) {{
  throw new Error("Switching to rules mode did not fall back from DINING_EVERYDAY to valid rule segment");
}}
if (!elements["overviewSegPieChart"].innerHTML.includes('data-select-seg="OTHERS"')) {{
  throw new Error("Rule-Based overview pie chart missing OTHERS segment");
}}

// G. Boundary cases: single non-empty segment (100% circle) and zero-customer dataset
const oneActive = renderOverviewSegPieHtml([
  {{ seg: "REVOLVER", label: "Revolver", count: 12, share: 100.0, color: "#f87171", deltaBadge: "" }},
  {{ seg: "OTHERS", label: "Others", count: 0, share: 0.0, color: "#94a3b8", deltaBadge: "" }},
], "REVOLVER", 12);
if (!oneActive.includes('<circle') || oneActive.includes("NaN")) {{
  throw new Error("Single-segment pie boundary failed: " + oneActive);
}}
const zeroActive = renderOverviewSegPieHtml([
  {{ seg: "OTHERS", label: "Others", count: 0, share: 0.0, color: "#94a3b8", deltaBadge: "" }},
], "OTHERS", 0);
if (zeroActive.includes("NaN")) {{
  throw new Error("Zero-customer pie boundary produced NaN: " + zeroActive);
}}
"""
    harness_p = tmp_path / "ov_pie_dom.js"
    harness_p.write_text(js_harness, encoding="utf-8")
    proc = subprocess.run([node_bin, str(harness_p)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Overview pie & simplified card JS check failed:\n{proc.stderr}"


def test_customer_segment_icons_across_overview_and_tabs(tmp_path: Path) -> None:
    """All 7 customer segments render unique 24x24 1.5px-stroke UCC SVG icons across Overview and segment views."""
    ds_dir = tmp_path / "seg_icons_ds"
    generate_dataset(
        customers_n=50, months=6, end_ym="2026-11", seed=2041, out_dir=ds_dir, scenario="baseline"
    )
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=2041).fit_predict(bundle)
    html = render_dashboard_html(datasets={"IconsDS": (bundle, res)})

    assert "SEGMENT_ICON_PATHS" in html
    assert ".seg-icon" in html

    node_bin = shutil.which("node")
    assert node_bin is not None
    m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert m is not None
    js_harness = f"""
const elements = {{}};
function makeEl(id) {{
  return {{
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    hidden: false,
    style: {{}},
    dataset: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    appendChild() {{}},
    insertBefore() {{}},
    addEventListener() {{}},
    removeEventListener() {{}},
    getBoundingClientRect() {{ return {{ width: 640, height: 420, left: 0, top: 0 }}; }},
    getContext() {{ return new Proxy({{}}, {{ get: () => () => ({{ width: 24 }}) }}); }},
    scrollIntoView() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}
global.window = {{
  addEventListener() {{}},
  location: {{ protocol: "file:", hash: "", search: "", pathname: "/dashboard.html" }},
  history: {{ pushState() {{}}, replaceState() {{}} }},
}};
global.location = global.window.location;
global.history = global.window.history;
global.requestAnimationFrame = () => {{}};
global.document = {{
  hidden: false,
  documentElement: {{ getAttribute() {{ return "light"; }}, setAttribute() {{}} }},
  getElementById(id) {{
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  }},
  querySelector() {{ return makeEl("qs"); }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};
{m.group(1)}

const allSegs = [
  "HIGH_VALUE_HIGH_ENGAGEMENT",
  "FREQUENT_SHOPPERS",
  "TRAVEL_ORIENTED",
  "DINING_EVERYDAY",
  "DECLINING_ACTIVITY",
  "REVOLVER",
  "OTHERS",
];
const seenPaths = new Set();
for (const s of allSegs) {{
  const p = SEGMENT_ICON_PATHS[s];
  if (!p || typeof p !== "string" || !p.includes("<")) {{
    throw new Error("Missing SVG path definition for " + s);
  }}
  seenPaths.add(p);
  const ic = segIcon(s, 16, "#059669");
  if (!ic.includes('data-seg-icon="' + s + '"') || !ic.includes('viewBox="0 0 24 24"') || !ic.includes('stroke-width="1.5"')) {{
    throw new Error("UCC 24x24 1.5px SVG contract violated for " + s + ": " + ic);
  }}
}}
if (seenPaths.size !== allSegs.length) {{
  throw new Error("Expected 7 distinct SVG icon paths, got " + seenPaths.size);
}}

// Non-segment codes and empty strings must fall back cleanly to .dot without broken SVG
for (const nonSeg of ["TRANSACTOR", "STABLE", ""]) {{
  const fb = segIcon(nonSeg, 16, "#34d399");
  if (!fb.includes('class="dot"') || fb.includes("<svg")) {{
    throw new Error("Expected .dot fallback for non-segment code " + nonSeg + ": " + fb);
  }}
}}

// Overview AI Clustering mode: pie legend, filter chips, selected segment card badge, Risk/Opportunity items
for (const s of DATA.axes.customer_segment) {{
  if (!elements["overviewSegPieChart"].innerHTML.includes('data-seg-icon="' + s + '"')) {{
    throw new Error("Overview pie legend missing icon for " + s);
  }}
  if (!elements["overviewSegFilterBar"].innerHTML.includes('data-seg-icon="' + s + '"')) {{
    throw new Error("Overview filter chip missing icon for " + s);
  }}
}}
if (!elements["seg6Grid"].innerHTML.includes("seg-icon-badge") || !elements["seg6Grid"].innerHTML.includes('data-seg-icon="HIGH_VALUE_HIGH_ENGAGEMENT"')) {{
  throw new Error("Overview selected segment card missing boxed icon badge: " + elements["seg6Grid"].innerHTML);
}}
const roCombined = elements["overviewRiskSegments"].innerHTML + elements["overviewOpportunitySegments"].innerHTML;
for (const s of DATA.axes.customer_segment) {{
  if (!roCombined.includes('data-seg-icon="' + s + '"')) {{
    throw new Error("Overview Risk/Opportunity panel missing icon for " + s);
  }}
}}

// Overview Rule-Based mode (includes OTHERS)
overviewSegMode = "rules";
selectedOverviewSeg = "OTHERS";
renderCustomerSegments(DATA.datasets[currentDs]);
for (const s of DATA.ruleSegments) {{
  if (!elements["overviewSegPieChart"].innerHTML.includes('data-seg-icon="' + s + '"')) {{
    throw new Error("Rule-Based overview pie legend missing icon for " + s);
  }}
  if (!elements["overviewSegFilterBar"].innerHTML.includes('data-seg-icon="' + s + '"')) {{
    throw new Error("Rule-Based overview filter chip missing icon for " + s);
  }}
}}
if (!elements["seg6Grid"].innerHTML.includes('data-seg-icon="OTHERS"')) {{
  throw new Error("Rule-Based selected OTHERS tile missing icon");
}}

// Segment Profiles & Rule-Based Segments tabs + badge() pills
renderSegmentProfilesTab(DATA.datasets[currentDs]);
renderRuleSegmentsTab(DATA.datasets[currentDs]);
for (const elId of ["segProfilePicker", "segDetailHeader", "segCompareChips", "segmentCompareTable", "segmentDefinitionsGrid"]) {{
  if (!elements[elId].innerHTML.includes("data-seg-icon=")) {{
    throw new Error("Missing segment icon in #" + elId);
  }}
}}
for (const elId of ["ruleSegProfilePicker", "ruleSegDetailHeader", "ruleSegCompareChips", "ruleSegmentCompareTable", "ruleDefinitionsGrid"]) {{
  if (!elements[elId].innerHTML.includes("data-seg-icon=")) {{
    throw new Error("Missing rule segment icon in #" + elId);
  }}
}}
if (!badge("FREQUENT_SHOPPERS").includes('data-seg-icon="FREQUENT_SHOPPERS"')) {{
  throw new Error("badge(FREQUENT_SHOPPERS) missing segment icon");
}}
if (badge("TRANSACTOR").includes("data-seg-icon=")) {{
  throw new Error("badge(TRANSACTOR) should not attach customer segment icon");
}}
"""
    harness_p = tmp_path / "seg_icons_dom.js"
    harness_p.write_text(js_harness, encoding="utf-8")
    proc = subprocess.run([node_bin, str(harness_p)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Customer segment icons JS check failed:\n{proc.stderr}"


def test_issue40_individual_customer_ai_suggested_offers_by_segment(tmp_path: Path) -> None:
    """Issue #40: Segment-specific AI suggested offers on individual customer (1 or max 2; blank for non-paying Revolver)."""
    from hackathon.report.live_ui import render_live_js
    from hackathon.store import InMemoryEventStore
    from hackathon.store import protocol as store_proto

    derive = store_proto.derive_card_product_strategy

    def _split_offers(res: dict[str, object]) -> list[str]:
        assert "suggested_offers" in res, "derive_card_product_strategy must return suggested_offers"
        offers = list(res["suggested_offers"])  # type: ignore[arg-type]
        joined = " · ".join(offers)
        assert res["campaign_offer"] == joined
        assert len(offers) <= 2, f"Expected max 2 offers, got {len(offers)}: {offers}"
        return offers

    # 1. Traveller: Extra miles on every purchase, hotel booking discounts, reduced foreign transaction fees, or travel insurance
    traveller_allowed = {
        "Extra miles on every purchase",
        "Hotel booking discounts",
        "Reduced foreign transaction fees",
        "Travel insurance",
    }
    tr_uninsured_fx = derive(
        product="GOLD",
        customer_segment="TRAVEL_ORIENTED",
        payment_class="TRANSACTOR",
        spend_persona="AFFLUENT_TRAVEL_FX",
        fx_txn_share=0.52,
        hotel_spend_share=0.10,
        has_travel_insurance=False,
    )
    offers_tr1 = _split_offers(tr_uninsured_fx)
    assert 1 <= len(offers_tr1) <= 2
    assert set(offers_tr1) <= traveller_allowed
    assert "Travel insurance" in offers_tr1
    assert "Reduced foreign transaction fees" in offers_tr1

    tr_insured_hotel = derive(
        product="GOLD",
        customer_segment="TRAVEL_ORIENTED",
        payment_class="TRANSACTOR",
        spend_persona="AFFLUENT_TRAVEL_FX",
        fx_txn_share=0.58,
        hotel_spend_share=0.26,
        has_travel_insurance=True,
    )
    offers_tr2 = _split_offers(tr_insured_hotel)
    assert 1 <= len(offers_tr2) <= 2
    assert set(offers_tr2) <= traveller_allowed
    assert "Travel insurance" not in offers_tr2
    assert "Hotel booking discounts" in offers_tr2
    assert "Reduced foreign transaction fees" in offers_tr2

    tr_domestic_miles = derive(
        product="SILVER",
        customer_segment="TRAVEL_ORIENTED",
        payment_class="TRANSACTOR",
        spend_persona="EVERYDAY_DOMESTIC",
        trajectory_class="STABLE",
        utilization=0.12,
        fx_txn_share=0.05,
        hotel_spend_share=0.04,
        has_travel_insurance=True,
    )
    offers_tr3 = _split_offers(tr_domestic_miles)
    assert offers_tr3 == ["Extra miles on every purchase"]

    # 2. High-value customer: Bonus points, card product upgrades, credit limit increase subject to eligibility, or reduced FX fees
    hv_gold_fx = derive(
        product="GOLD",
        customer_segment="HIGH_VALUE_HIGH_ENGAGEMENT",
        payment_class="TRANSACTOR",
        spend_persona="AFFLUENT_TRAVEL_FX",
        trajectory_class="GROWING",
        utilization=0.32,
        fx_txn_share=0.35,
    )
    offers_hv1 = _split_offers(hv_gold_fx)
    assert len(offers_hv1) == 2
    assert any("upgrade" in o.lower() and "Diamond" in o for o in offers_hv1)
    assert "Reduced foreign transaction fees" in offers_hv1

    hv_silver_headroom = derive(
        product="SILVER",
        customer_segment="HIGH_VALUE_HIGH_ENGAGEMENT",
        payment_class="TRANSACTOR",
        trajectory_class="STABLE",
        utilization=0.64,
        fx_txn_share=0.02,
    )
    offers_hv2 = _split_offers(hv_silver_headroom)
    assert len(offers_hv2) == 2
    assert any("upgrade" in o.lower() and "Gold" in o for o in offers_hv2)
    assert any("credit limit increase" in o.lower() for o in offers_hv2)

    hv_ineligible = derive(
        product="GOLD",
        customer_segment="HIGH_VALUE_HIGH_ENGAGEMENT",
        payment_class="CHRONIC_REVOLVER",
        trajectory_class="EMERGING_STRESS",
        utilization=0.72,
        missed_or_late_rate=0.15,
        fx_txn_share=0.05,
    )
    offers_hv3 = _split_offers(hv_ineligible)
    assert 1 <= len(offers_hv3) <= 2
    assert hv_ineligible["upgrade_target_product"] == ""
    assert not any("upgrade" in o.lower() for o in offers_hv3)
    assert not any("limit increase" in o.lower() for o in offers_hv3)
    assert any("bonus points" in o.lower() for o in offers_hv3)

    # 3. Frequent shopper: Discount coupons for relevant products or family rewards
    fs_solo = derive(
        product="CLASSIC",
        customer_segment="FREQUENT_SHOPPERS",
        payment_class="TRANSACTOR",
        has_family_cards=False,
        top_spend_category="E-commerce",
    )
    offers_fs1 = _split_offers(fs_solo)
    assert len(offers_fs1) == 1
    assert "discount coupons" in offers_fs1[0].lower()
    assert "E-commerce" in offers_fs1[0]

    fs_family = derive(
        product="SILVER",
        customer_segment="FREQUENT_SHOPPERS",
        payment_class="TRANSACTOR",
        has_family_cards=True,
        top_spend_category="Groceries",
    )
    offers_fs2 = _split_offers(fs_family)
    assert len(offers_fs2) == 2
    assert any("discount coupons" in o.lower() and "Groceries" in o for o in offers_fs2)
    assert "Family rewards" in offers_fs2

    # Sanitization guard: Gambling / ATM / Uncategorized never echoed as coupon or preference discount
    fs_gambling_cat = derive(
        product="CLASSIC",
        customer_segment="FREQUENT_SHOPPERS",
        payment_class="TRANSACTOR",
        has_family_cards=False,
        top_spend_category="Gambling",
    )
    assert "gambling" not in fs_gambling_cat["campaign_offer"].lower()

    # 4. Revolver: Suggest a product upsell if the customer is making payments; otherwise, leave blank
    rev_paying = derive(
        product="CLASSIC",
        customer_segment="REVOLVER",
        payment_class="CHRONIC_REVOLVER",
        utilization=0.74,
        missed_or_late_rate=0.0,
        payment_ratio=0.06,
        payment_history="MMMMBMMMMMMMZZZZZZZZZZZZ",
    )
    offers_rev_ok = _split_offers(rev_paying)
    assert len(offers_rev_ok) == 1
    assert "upsell" in offers_rev_ok[0].lower()
    assert "Silver" in offers_rev_ok[0]

    for non_paying_kwargs in (
        {"payment_class": "DELINQUENT_DISTRESSED", "missed_or_late_rate": 0.25, "utilization": 0.85},
        {"payment_class": "CHRONIC_REVOLVER", "missed_or_late_rate": 0.08, "utilization": 0.80},
        {"payment_class": "CHRONIC_REVOLVER", "missed_or_late_rate": 0.0, "payment_history": "MMM1MMMMMMMMZZZZZZZZZZZZ", "utilization": 0.80},
        {"payment_class": "CHRONIC_REVOLVER", "missed_or_late_rate": 0.0, "payment_ratio": 0.0, "utilization": 0.80},
        {"payment_class": "CHRONIC_REVOLVER", "missed_or_late_rate": 0.0, "is_closed": True, "utilization": 0.50},
    ):
        rev_blank = derive(product="GOLD", customer_segment="REVOLVER", **non_paying_kwargs)
        assert _split_offers(rev_blank) == []
        assert rev_blank["campaign_offer"] == ""

    # 5. Declining customer: Personalized retention offer, bonus points, or time-limited discount based on previous spending preferences
    dec_gold_groc = derive(
        product="GOLD",
        customer_segment="DECLINING_ACTIVITY",
        payment_class="TRANSACTOR",
        trajectory_class="SILENT_ATTRITION",
        utilization=0.11,
        top_spend_category="Groceries",
    )
    offers_dec1 = _split_offers(dec_gold_groc)
    assert 1 <= len(offers_dec1) <= 2
    assert any("personalized retention offer" in o.lower() for o in offers_dec1)
    assert any("time-limited discount" in o.lower() and "Groceries" in o for o in offers_dec1)

    dec_silver_ecom = derive(
        product="SILVER",
        customer_segment="DECLINING_ACTIVITY",
        payment_class="TRANSACTOR",
        trajectory_class="SILENT_ATTRITION",
        utilization=0.14,
        top_spend_category="E-commerce",
    )
    offers_dec2 = _split_offers(dec_silver_ecom)
    assert 1 <= len(offers_dec2) <= 2
    assert any("time-limited discount" in o.lower() and "E-commerce" in o for o in offers_dec2)
    assert any("bonus points" in o.lower() for o in offers_dec2)
    assert dec_gold_groc["campaign_offer"] != dec_silver_ecom["campaign_offer"]

    # 6. 1.8x CHF inflation invariance across all 5 segments
    for seg_code in (
        "TRAVEL_ORIENTED",
        "HIGH_VALUE_HIGH_ENGAGEMENT",
        "FREQUENT_SHOPPERS",
        "REVOLVER",
        "DECLINING_ACTIVITY",
    ):
        s_a = derive(
            product="GOLD",
            customer_segment=seg_code,
            payment_class="TRANSACTOR" if seg_code != "REVOLVER" else "CHRONIC_REVOLVER",
            utilization=3600.0 / 10000.0,
            fx_txn_share=1800.0 / 3600.0,
            hotel_spend_share=900.0 / 3600.0,
            payment_ratio=180.0 / 3600.0,
            top_spend_category="Retail",
        )
        s_b = derive(
            product="GOLD",
            customer_segment=seg_code,
            payment_class="TRANSACTOR" if seg_code != "REVOLVER" else "CHRONIC_REVOLVER",
            utilization=(3600.0 * 1.8) / (10000.0 * 1.8),
            fx_txn_share=(1800.0 * 1.8) / (3600.0 * 1.8),
            hotel_spend_share=(900.0 * 1.8) / (3600.0 * 1.8),
            payment_ratio=(180.0 * 1.8) / (3600.0 * 1.8),
            top_spend_category="Retail",
        )
        assert s_a == s_b

    # 7. End-to-end Recession Stress dataset: 1..2 offer cap + paying vs non-paying Revolver parity across Dashboard, CLI, and Live DB
    ds_dir = tmp_path / "issue40_recession"
    generate_dataset(
        customers_n=60, months=12, end_ym="2026-11", seed=2040, out_dir=ds_dir, scenario="recession-stress"
    )
    bundle = load_dataset(ds_dir)
    res = CustomerClassifier(seed=2040).fit_predict(bundle)
    html = render_dashboard_html(datasets={"Recession": (bundle, res)})
    ds = _extract_embedded_data(html)["datasets"]["Recession"]

    rev_paying_seen = 0
    rev_blank_seen = 0
    for rec_list in (ds["accounts"], ds["customers"]):
        for item in rec_list:
            offers_i = item["suggested_offers"]
            assert isinstance(offers_i, list)
            assert len(offers_i) <= 2
            assert item["campaign_offer"] == " · ".join(offers_i)
            if item["seg6"] == "REVOLVER":
                if item["campaign_offer"] == "":
                    assert offers_i == []
                    rev_blank_seen += 1
                else:
                    assert len(offers_i) == 1
                    assert "upsell" in item["campaign_offer"].lower()
                    rev_paying_seen += 1
            else:
                assert 1 <= len(offers_i) <= 2
    assert rev_paying_seen > 0, "Expected at least one paying Revolver receiving a product upsell"
    assert rev_blank_seen > 0, "Expected at least one non-paying Revolver with blank campaign_offer"

    cli_out = tmp_path / "issue40_cli"
    assert cli_main(["--in", str(ds_dir), "--out", str(cli_out), "--no-dashboard"]) == 0
    cls_df = pd.read_csv(cli_out / "classifications.csv", keep_default_na=False)
    ph_map = dict(zip(bundle.accounts["account_id"], bundle.accounts["payment_history"], strict=False))
    for _, r in cls_df.iterrows():
        aid_k = str(r["account_id"])
        off_str = str(r["campaign_offer"])
        parts = [p for p in off_str.split(" · ") if p] if off_str else []
        assert len(parts) <= 2
        if r["customer_segment"] == "REVOLVER":
            paying = store_proto.is_customer_making_payments(
                payment_class=str(r["payment_class"]),
                missed_or_late_rate=float(res.feature_matrix.loc[aid_k, "missed_or_late_rate"]),
                payment_ratio=float(res.feature_matrix.loc[aid_k, "median_pay_ratio"]),
                payment_history=str(ph_map.get(aid_k, "")),
                utilization=float(res.feature_matrix.loc[aid_k, "median_utilization"]),
            )
            if not paying:
                assert off_str == ""
            else:
                assert len(parts) == 1
                assert "upsell" in off_str.lower()
        else:
            assert 1 <= len(parts) <= 2

    # Live EventStore + live_ui.py blank-offer rendering (must NOT fall back to recommended_action when campaign_offer == "")
    mem_store = InMemoryEventStore()
    mem_store.import_dataset_zip(ds_dir)
    mem_store.upsert_account_states(
        [
            {
                "account_id": str(r["account_id"]),
                "customer_segment": str(r["customer_segment"]),
                "payment_class": str(r["payment_class"]),
                "spend_persona": str(r["spend_persona"]),
                "trajectory_class": str(r["trajectory_class"]),
                "cycle_spend_chf": 450.0,
                "updated_ts_ms": 1_781_524_810_000,
            }
            for _, r in cls_df.iterrows()
        ]
    )
    live_rev = mem_store.list_customers(segment="REVOLVER", limit=100)["customers"]
    assert any(c["campaign_offer"] == "" for c in live_rev)
    assert any("upsell" in c["campaign_offer"].lower() for c in live_rev if c["campaign_offer"])

    live_js = render_live_js()
    assert 'hasOwnProperty.call(c, "campaign_offer")' in live_js



