from __future__ import annotations

import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from hackathon.contract import load_dataset
from hackathon.live_contracts import (
    ALLOWED_FRAUD_SIGNATURES,
    ALLOWED_SCENARIOS,
    ALLOWED_SURGE_STATES,
)
from hackathon.model import CustomerClassifier
from hackathon.report import build_multi_dataset_dashboard, render_dashboard_html
from hackathon.report.live_ui import (
    BPMN_NODE_IDS,
    HISTORY_LRU_MAX,
    LIVE_EDGE_MAX_LAG_MS,
    LIVE_EDGE_MAX_SPAN_MS,
    LIVE_STATES,
    MAX_SPAN_MS,
    MIN_SPAN_MS,
    RING_BUFFER_MAX,
    SERIES_DEBOUNCE_MS,
    TICKER_MAX_ROWS,
)
from hackathon.synth.generate import generate_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
BPMN_PATH = REPO_ROOT / "workflows" / "portfolio_monitor.bpmn20.xml"
BPMN_NS = {"bpmn": "http://www.omg.org/spec/BPMN/20100524/MODEL"}

EXPECTED_BPMN_NODES = (
    "startMonitor",
    "gather_window",
    "validate_and_drift",
    "reclassify_portfolio",
    "alert_or_drift_gate",
    "publish_snapshot",
    "triage_alerts",
    "review_triaged_alerts",
    "endNormal",
    "endAlert",
)


@pytest.fixture(scope="module")
def rendered_html(tmp_path_factory: pytest.TempPathFactory) -> str:
    ds_dir = tmp_path_factory.mktemp("live_ui_ds")
    generate_dataset(customers_n=40, months=12, end_ym="2026-11", seed=61, out_dir=ds_dir)
    bundle = load_dataset(ds_dir)
    result = CustomerClassifier(seed=61).fit_predict(bundle)
    return render_dashboard_html(datasets={"baseline": (bundle, result)})


def test_live_tab_hidden_by_default_and_tabs_1_to_3_intact(rendered_html: str) -> None:
    # Tabs 1-3 untouched
    assert 'id="tab-overview"' in rendered_html
    assert 'id="tab-customers"' in rendered_html
    assert 'id="tab-technical"' in rendered_html
    assert 'id="panel-overview"' in rendered_html
    assert 'id="panel-customers"' in rendered_html
    assert 'id="panel-technical"' in rendered_html

    # Tab 4 exists and MUST have hidden attribute by default for offline zero-break fallback
    tab_btn_match = re.search(
        r'<button[^>]*\bid="tab-live"[^>]*>', rendered_html
    )
    assert tab_btn_match is not None, "Missing #tab-live button"
    tag = tab_btn_match.group(0)
    assert 'class="tab-btn"' in tag
    assert 'data-tab="live"' in tag
    assert re.search(r"\bhidden\b", tag) is not None, "#tab-live must have hidden attribute"
    assert "Live Monitor" in rendered_html
    assert 'id="panel-live"' in rendered_html
    # MCC reference labels embedded and resolved cleanly (never raw "MCC 5411" codes)
    assert '"5411": "Grocery stores, supermarkets"' in rendered_html
    assert '"5814": "Fast food"' in rendered_html
    assert "mccDisplayLabel(" in rendered_html
    assert "`MCC ${rawMcc}`" not in rendered_html

    # Tasks, Process Inspector, pgAdmin, Presenter button, and operator findings MUST stay hidden until signed in
    for gated_id in (
        "operatorMenuWrap",
        "operatorMenuBtn",
        "operatorMenuDropdown",
        "tab-tasks",
        "tab-vlm",
        "tab-inspector",
        "tab-pgadmin",
        "liveLockBtn",
        "liveKpiFraud",
        "liveKpiHiddenCard",
        "liveKpiStressCard",
        "bpmnControlCard",
        "liveAlertsWrap",
        "clearingPipelineCard",
    ):
        el_match = re.search(rf'<[a-z]+[^>]*\bid="{gated_id}"[^>]*>', rendered_html)
        assert el_match is not None, f"Missing gated element #{gated_id}"
        assert re.search(r"\bhidden\b", el_match.group(0)) is not None, (
            f"#{gated_id} must be hidden by default until signed in"
        )

    # Process Inspector & pgAdmin nav items link directly to external tools (no local panel)
    assert '<a class="tab-btn" id="tab-inspector"' in rendered_html
    assert '<a class="tab-btn" id="tab-pgadmin"' in rendered_html
    assert "pgAdmin &#8599;" in rendered_html
    assert "pgadmin_public_url" in rendered_html
    assert "!(canPresent && pgadminPublicUrl)" in rendered_html
    assert 'target="_blank"' in rendered_html
    assert 'id="panel-inspector"' not in rendered_html
    assert 'id="panel-pgadmin"' not in rendered_html

    # Task list separates compact inbox (#tasksListView) from dedicated task completion front end (#taskDetailView)
    assert 'id="tasksListView"' in rendered_html
    assert 'id="taskDetailView"' in rendered_html
    assert 'id="taskCompleteForm"' in rendered_html

    # Live Monitor tab MUST appear first (before Overview, Customer Lookup, Technical Proof)
    pos_live = rendered_html.index('id="tab-live"')
    pos_overview = rendered_html.index('id="tab-overview"')
    pos_customers = rendered_html.index('id="tab-customers"')
    pos_technical = rendered_html.index('id="tab-technical"')
    assert pos_live < pos_overview < pos_customers < pos_technical


def test_tabs_reachable_via_url_and_live_default_when_online(rendered_html: str) -> None:
    # URL hash + query routing & Back/Forward listeners
    assert "readTabFromUrl" in rendered_html
    assert "hashchange" in rendered_html
    assert "popstate" in rendered_html
    assert "URLSearchParams" in rendered_html
    assert "history.pushState" in rendered_html
    assert "history.replaceState" in rendered_html
    # Online boot defaults to live view unless another tab was explicitly requested via URL/click
    assert 'setTab("live"' in rendered_html
    assert "__requestedInitialTab" in rendered_html


def test_build_multi_dataset_dashboard_embeds_hidden_live_tab(tmp_path: Path) -> None:
    ds_dir = tmp_path / "base"
    out_html = tmp_path / "site.html"
    generate_dataset(customers_n=35, months=6, end_ym="2026-11", seed=73, out_dir=ds_dir)
    info = build_multi_dataset_dashboard(
        sources={"Baseline": ds_dir},
        out_html=out_html,
        include_benchmark=False,
        seed=73,
    )
    assert info["datasets"] == ["Baseline"]
    html = out_html.read_text(encoding="utf-8")
    assert 'id="tab-live"' in html
    assert 'data-tab="live"' in html
    assert 'id="panel-live"' in html


def test_boot_probe_and_wire_protocol_endpoints(rendered_html: str) -> None:
    # Offline file:// guard + /api/health boot probe with 1500ms timeout
    assert 'location.protocol !== "file:"' in rendered_html
    assert "/api/health" in rendered_html
    assert "AbortSignal.timeout(1500)" in rendered_html

    # Core API + SSE endpoints
    assert "/api/snapshot" in rendered_html
    assert "/api/series" in rendered_html
    assert "/api/stream?dim=ALL" in rendered_html
    assert "EventSource" in rendered_html
    assert "/api/control/scenario" in rendered_html
    assert "/api/control/bpmn/trigger" in rendered_html
    assert "X-Admin-Token" in rendered_html

    # Named SSE events
    for ev_name in ("hello", "tick", "model_snapshot", "alert", "bpmn_state", "resync"):
        assert f'"{ev_name}"' in rendered_html, f"Missing SSE listener for {ev_name}"


def test_semantic_zoom_controls_canvas_and_presets(rendered_html: str) -> None:
    # HiDPI canvas
    assert 'id="liveCanvas"' in rendered_html
    assert "devicePixelRatio" in rendered_html

    # Presets: LIVE 60s, 15m, 6h, 7d, 12m
    for preset in ("LIVE 60s", "15m", "6h", "7d", "12m"):
        assert preset in rendered_html, f"Missing zoom preset pill: {preset}"

    # Log-scale zoom slider min=0 max=1000
    slider_match = re.search(
        r'<input[^>]*\bid="liveZoomSlider"[^>]*>', rendered_html
    )
    assert slider_match is not None, "Missing #liveZoomSlider"
    slider_tag = slider_match.group(0)
    assert 'type="range"' in slider_tag
    assert 'min="0"' in slider_tag
    assert 'max="1000"' in slider_tag

    # Jump to Live badge button
    assert "Jump to Live" in rendered_html

    # Domain bounds (10s to 12m), cursor-anchored wheel zoom, pinch zoom, clock offset
    assert "10000" in rendered_html or "10_000" in rendered_html
    assert "0.0015" in rendered_html
    assert "pointerdown" in rendered_html
    assert "clockOffset" in rendered_html


def test_zoom_to_live_state_machine_watermark_and_backpressure(rendered_html: str) -> None:
    # Exact 4 state machine states
    for state in ("OFFLINE", "LIVE_ATTACHED", "HISTORICAL_DETACHED", "RECONNECTING"):
        assert f'"{state}"' in rendered_html, f"Missing live state: {state}"

    # Live-edge criteria: span <= 120_000 and serverNow - tEnd <= 3_000
    assert "120000" in rendered_html or "120_000" in rendered_html
    assert "3000" in rendered_html or "3_000" in rendered_html

    # Gapless watermark_seq_id handoff
    assert "watermark_seq_id" in rendered_html
    assert "seq_id" in rendered_html

    # Debounce 120ms + AbortController
    assert "AbortController" in rendered_html
    assert "120" in rendered_html

    # Backpressure constants: ring buffer 600, ticker cap 30, LRU 16, rAF coalescing + document.hidden
    assert "RING_BUFFER_MAX = 600" in rendered_html
    assert "TICKER_MAX_ROWS = 30" in rendered_html
    assert "HISTORY_LRU_MAX = 16" in rendered_html
    assert "document.hidden" in rendered_html
    assert "requestAnimationFrame" in rendered_html


def test_bpmn_svg_nodes_match_flowable_xml_verbatim(rendered_html: str) -> None:
    # Parse authoritative BPMN 2.0 XML and verify exact alignment
    root = ET.fromstring(BPMN_PATH.read_text(encoding="utf-8"))
    proc = root.find("bpmn:process", BPMN_NS)
    assert proc is not None
    assert proc.attrib["id"] == "portfolioMonitor"

    xml_node_ids = []
    for tag in ("startEvent", "serviceTask", "userTask", "exclusiveGateway", "endEvent"):
        for el in proc.findall(f"bpmn:{tag}", BPMN_NS):
            xml_node_ids.append(el.attrib["id"])

    assert set(xml_node_ids) == set(EXPECTED_BPMN_NODES)

    for node_id in EXPECTED_BPMN_NODES:
        assert f'id="{node_id}"' in rendered_html, (
            f"BPMN SVG missing exact node id={node_id!r} from portfolio_monitor.bpmn20.xml"
        )

    # All 4 BPMN statuses and both branches handled
    for status in ("STARTED", "COMPLETED", "GATEWAY_TAKEN", "FAILED"):
        assert f'"{status}"' in rendered_html
    assert '"normal"' in rendered_html
    assert '"alert"' in rendered_html

    # Allowlisted scenarios present for presenter controls
    for sc in ALLOWED_SCENARIOS:
        assert sc in rendered_html


def test_security_csp_and_print_invariants(rendered_html: str) -> None:
    # Zero localStorage usage (sessionStorage for admin token and explicit tab theme)
    assert "localStorage" not in rendered_html
    assert "sessionStorage" in rendered_html

    # Zero eval or new Function
    assert re.search(r"\beval\s*\(", rendered_html) is None
    assert re.search(r"\bnew\s+Function\s*\(", rendered_html) is None

    # Zero external http:// or https:// URLs in HTML/CSS/JS
    assert "http://" not in rendered_html
    assert "https://" not in rendered_html

    # @media print hides live toolbars/controls cleanly
    print_idx = rendered_html.find("@media print")
    assert print_idx != -1
    print_section = rendered_html[print_idx:]
    assert ".live-toolbar" in print_section
    assert ".presenter-bar" in print_section
    assert "#panel-live:not(.live-enabled)" in print_section


def test_live_ui_operational_constants_and_js_syntax(
    rendered_html: str, tmp_path: Path
) -> None:
    assert BPMN_NODE_IDS == EXPECTED_BPMN_NODES
    assert LIVE_STATES == ("OFFLINE", "LIVE_ATTACHED", "HISTORICAL_DETACHED", "RECONNECTING")
    assert MIN_SPAN_MS == 10_000
    assert MAX_SPAN_MS == 365 * 86_400_000
    assert LIVE_EDGE_MAX_SPAN_MS == 120_000
    assert LIVE_EDGE_MAX_LAG_MS == 3_000
    assert SERIES_DEBOUNCE_MS == 120
    assert RING_BUFFER_MAX == 600
    assert TICKER_MAX_ROWS == 30
    assert HISTORY_LRU_MAX == 16

    m = re.search(r"<script>(.*)</script>", rendered_html, flags=re.DOTALL)
    assert m is not None
    script_src = m.group(1)
    assert "textContent" in script_src

    node_bin = shutil.which("node")
    if node_bin is not None:
        js_file = tmp_path / "dashboard_check.js"
        js_file.write_text(script_src, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Emitted dashboard JS syntax error:\n{proc.stderr}"


def test_review_fixes_bpmn_order_handoff_race_rollup_parity_and_reconnecting(
    rendered_html: str,
) -> None:
    # 1. bpmn_trace returned newest-first must be replayed oldest-first on boot
    assert "data.bpmn_trace.slice().reverse().forEach(applyBpmnState)" in rendered_html

    # 2. Overlapping attachLiveWithHandoff() race guard + detach cleanup
    assert "const ctrl = new AbortController();" in rendered_html
    assert rendered_html.count("if (ctrl !== seriesAbortCtrl) return;") >= 2
    assert "handoffPending = false;" in rendered_html

    # 3. foldTickIntoRing() exact EventStore spend/reversal role parity
    assert '"organic_spend"' in rendered_html
    assert '"spend"' in rendered_html
    assert '"spend_reversal"' in rendered_html
    assert '"payment_reversal"' in rendered_html
    assert "SPEND_ROLES.has(" in rendered_html
    assert "REVERSAL_ROLES.has(" in rendered_html

    # 4. RECONNECTING keeps rendering liveRing (only HISTORICAL_DETACHED uses historyPoints)
    assert rendered_html.count('liveState === "HISTORICAL_DETACHED" ? historyPoints : liveRing') >= 2
    assert 'liveState === "LIVE_ATTACHED" ? liveRing : historyPoints' not in rendered_html

    # 5. BPMN node DOM mutation guarded by BPMN_NODES allowlist
    assert "BPMN_NODES.includes(ev.task_id)" in rendered_html


def test_fraud_surge_banner_hidden_by_default_and_cross_tab_badge(rendered_html: str) -> None:
    # Sticky top fraud surge banner with role="alert" and hidden by default (NORMAL)
    banner_match = re.search(r'<div[^>]*\bid="fraudSurgeBanner"[^>]*>', rendered_html)
    assert banner_match is not None, "Missing #fraudSurgeBanner"
    banner_tag = banner_match.group(0)
    assert 'role="alert"' in banner_tag
    assert re.search(r"\bhidden\b", banner_tag) is not None, "#fraudSurgeBanner must be hidden by default"

    assert 'id="fraudSurgeHeadline"' in rendered_html
    assert 'id="fraudSurgeChips"' in rendered_html
    assert 'id="fraudSurgeFilterBtn"' in rendered_html
    assert "Filter Fraud Feed" in rendered_html

    # Cross-tab alert badge inside #tab-live button (hidden by default)
    tab_btn_full = re.search(
        r'<button[^>]*\bid="tab-live"[^>]*>.*?</button>', rendered_html, flags=re.DOTALL
    )
    assert tab_btn_full is not None
    assert 'id="liveTabSurgeBadge"' in tab_btn_full.group(0)
    badge_match = re.search(r'<span[^>]*\bid="liveTabSurgeBadge"[^>]*>', tab_btn_full.group(0))
    assert badge_match is not None
    assert re.search(r"\bhidden\b", badge_match.group(0)) is not None

    for state in ALLOWED_SURGE_STATES:
        assert f'"{state}"' in rendered_html, f"Missing surge state {state}"


def test_fraud_kpi_card_and_presenter_wave_controls(rendered_html: str) -> None:
    # Dedicated Fraud Rate vs Baseline KPI card
    assert 'id="liveKpiFraud"' in rendered_html
    assert 'id="liveKpiFraudBadge"' in rendered_html
    assert 'id="liveKpiFraudRate"' in rendered_html
    assert 'id="liveKpiFraudSub"' in rendered_html
    assert "CUSUM" in rendered_html

    # Presenter bar includes signature mix select + Trigger Fraud Wave button
    presenter_match = re.search(
        r'<div[^>]*\bid="presenterBar"[^>]*>.*?</div>', rendered_html, flags=re.DOTALL
    )
    assert presenter_match is not None, "Missing #presenterBar"
    presenter_html = presenter_match.group(0)
    assert 'id="liveFraudMixSelect"' in presenter_html
    assert 'id="liveTriggerFraudWaveBtn"' in presenter_html
    assert "Trigger Fraud Wave" in presenter_html
    assert 'id="liveStopFraudWaveBtn"' in presenter_html
    assert "Disable Fraud Wave" in presenter_html
    assert 'value="fraud-wave"' in presenter_html

    mix_match = re.search(
        r'<select[^>]*\bid="liveFraudMixSelect"[^>]*>(.*?)</select>',
        presenter_html,
        flags=re.DOTALL,
    )
    assert mix_match is not None
    mix_body = mix_match.group(1)
    assert 'value="mixed"' in mix_body
    for sig in ALLOWED_FRAUD_SIGNATURES:
        assert f'value="{sig}"' in mix_body, f"Missing signature option {sig} in #liveFraudMixSelect"

    # Wire call to POST /api/control/fraud-wave and POST /api/control/fraud-wave/stop
    assert "/api/control/fraud-wave" in rendered_html
    assert "/api/control/fraud-wave/stop" in rendered_html
    # UX audit pins: SVG padlock (no tofu emoji), grouped presenter bar, banner quick-stop, ratio cap, chart legend
    assert "&#128274;" not in rendered_html
    assert 'class="presenter-group"' in rendered_html
    assert 'id="fraudSurgeStopBtn"' in rendered_html
    assert 'id="liveWaveStatusPill"' in rendered_html
    assert "function fmtRateRatio(" in rendered_html
    assert 'id="liveChartLegend"' in rendered_html
    assert "signature_mix" in rendered_html
    assert "duration_s" in rendered_html
    assert "intensity" in rendered_html


def test_fraud_wire_protocol_sse_ucl_overlay_and_signatures(rendered_html: str) -> None:
    # Named SSE listener for fraud_surge + snapshot hydration of fraud_surge & recent_fraud
    assert '"fraud_surge"' in rendered_html
    assert "data.fraud_surge" in rendered_html
    assert "data.recent_fraud" in rendered_html

    # Series & ring buffer fraud fields + SPC UCL overlay fields
    for field in (
        "is_fraud_suspect",
        "fraud_score",
        "fraud_signatures",
        "fraud_count",
        "fraud_chf",
        "baseline_fraud_rate",
        "ucl_warn",
        "ucl_crit",
        "Usual Fraud Ceiling (UCL)",
    ):
        assert field in rendered_html, f"Missing fraud wire/overlay field: {field}"

    # All 7 canonical fraud signatures + plain-English labels present
    for sig in ALLOWED_FRAUD_SIGNATURES:
        assert sig in rendered_html, f"Missing fraud signature {sig}"
    for human_lbl in ("Card Testing", "Split Structuring", "Impossible Travel"):
        assert human_lbl in rendered_html, f"Missing plain-English label {human_lbl}"


def test_ticker_filter_pills_and_print_hides_fraud_controls(rendered_html: str) -> None:
    from hackathon.report.live_ui import (
        FRAUD_SIGNATURE_LABELS,
        FRAUD_WAVE_DEFAULT_DURATION_S,
        FRAUD_WAVE_DEFAULT_INTENSITY,
        TICKER_FILTERS,
    )

    assert TICKER_FILTERS == ("all", "stress", "fraud")
    assert set(FRAUD_SIGNATURE_LABELS.keys()) == set(ALLOWED_FRAUD_SIGNATURES)
    assert FRAUD_WAVE_DEFAULT_DURATION_S == 60
    assert FRAUD_WAVE_DEFAULT_INTENSITY == 6.0

    # Filter pills All | Stress | Fraud
    for flt, label in (("all", "All"), ("stress", "Stress"), ("fraud", "Fraud")):
        assert f'data-ticker-filter="{flt}"' in rendered_html
        assert label in rendered_html

    # @media print hides fraud interactive controls while keeping frozen canvas
    print_idx = rendered_html.find("@media print")
    assert print_idx != -1
    print_section = rendered_html[print_idx:]
    assert "#liveTriggerFraudWaveBtn" in print_section
    assert "#liveStopFraudWaveBtn" in print_section
    assert "#liveFraudMixSelect" in print_section
    assert ".live-ticker-filters" in print_section
    assert "#fraudSurgeFilterBtn" in print_section

    # EventStore fraud_count / fraud_chf parity in foldTickIntoRing & replaceRingFromPoints
    assert "ev.is_fraud_suspect ? 1 : 0" in rendered_html
    assert "ev.is_fraud_suspect ? amt : 0" in rendered_html
    assert "Number(p.fraud_count || 0)" in rendered_html
    assert "Number(p.fraud_chf || 0)" in rendered_html


def test_fraud_surge_banner_hoisted_to_top_of_main(
    rendered_html: str, tmp_path: Path
) -> None:
    # Because dashboard.py injects __LIVE_PANEL_HTML__ at bottom of <main>,
    # live_ui.py MUST hoist #fraudSurgeBanner to main.firstChild so sticky top works on Tabs 1-3.
    assert "function hoistFraudSurgeBanner()" in rendered_html
    assert "mainEl.insertBefore(banner, mainEl.firstChild)" in rendered_html
    assert rendered_html.count("hoistFraudSurgeBanner();") >= 2

    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(
            r"function hoistFraudSurgeBanner\(\)\s*\{.*?\n  \}",
            rendered_html,
            flags=re.DOTALL,
        )
        assert m is not None, "Could not extract hoistFraudSurgeBanner() body"
        harness = f"""
const children = [
  {{ id: "panel-overview" }},
  {{ id: "panel-customers" }},
  {{ id: "panel-technical" }},
  {{ id: "fraudSurgeBanner" }},
  {{ id: "panel-live" }}
];
const mainEl = {{
  get firstChild() {{ return children[0] || null; }},
  insertBefore(node, ref) {{
    const idx = children.indexOf(node);
    if (idx !== -1) children.splice(idx, 1);
    const refIdx = ref ? children.indexOf(ref) : children.length;
    children.splice(refIdx === -1 ? children.length : refIdx, 0, node);
    return node;
  }}
}};
children[3].closest = sel => (sel === "main" ? mainEl : null);
const $ = id => children.find(c => c.id === id) || null;
const document = {{ querySelector: sel => (sel === "main" ? mainEl : null) }};
{m.group(0)}
hoistFraudSurgeBanner();
if (children[0].id !== "fraudSurgeBanner") {{
  throw new Error("Expected fraudSurgeBanner at main.firstChild, got " + children[0].id);
}}
// Idempotent second call
hoistFraudSurgeBanner();
if (children[0].id !== "fraudSurgeBanner" || children[1].id !== "panel-overview") {{
  throw new Error("Unexpected DOM order after second hoist: " + children.map(c => c.id).join(","));
}}
"""
        js_file = tmp_path / "hoist_check.js"
        js_file.write_text(harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"hoistFraudSurgeBanner runtime check failed:\n{proc.stderr}"






def test_pulse_live_transaction_review(rendered_html: str) -> None:
    assert 'id="pulseReview"' in rendered_html
    assert "Fraud review &amp; transaction anomalies" in rendered_html
    assert "Pulse Bank" not in rendered_html
    assert "Pulse anomaly" not in rendered_html
    assert 'id="pulseRows"' in rendered_html
    assert 'fetch("/api/pulse"' in rendered_html
    for label in ("Isolation Forest", "Local Outlier Factor", "PCA", "Rule flags", "Anomalies"):
        assert label in rendered_html


def test_manual_theme_survives_delayed_profile_and_print(rendered_html: str) -> None:
    assert 'color-scheme: only light;' in rendered_html
    assert 'setAttribute("data-theme", currentUserProfile' not in rendered_html
    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for theme interaction test")
    theme = rendered_html.split("const isLight =", 1)[1].split("const colOf =", 1)[0]
    controls = rendered_html.split('document.getElementById("themeBtn").onclick', 1)[1].split(
        'document.addEventListener("keydown"', 1
    )[0]
    script = """
    const assert = require("node:assert/strict");
    const storage = new Map();
    const sessionStorage = {getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)};
    function page() {
      let current = 'light';
      const button = {}, print = {}, handlers = {};
      const document = {
        documentElement:{getAttribute:()=>current, setAttribute:(k,v)=>{current=v}},
        getElementById:id=>id==='themeBtn'?button:print
      };
      const window = {addEventListener:(name,fn)=>handlers[name]=fn};
      function renderAll() {}
      const isLight = """ + theme + """
      document.getElementById("themeBtn").onclick""" + controls + """
      return {button,handlers,profile:applyProfileTheme,theme:()=>current};
    }
    const p=page();
    p.profile("dark");
    assert.equal(p.theme(),"dark");
    assert.equal(p.button.textContent,"Light Mode");
    p.button.onclick();
    p.profile("dark");
    assert.equal(p.theme(),"light");
    assert.equal(p.button.textContent,"Dark Mode");
    const reload=page();
    reload.profile("dark");
    assert.equal(reload.theme(),"light");
    reload.button.onclick();
    reload.handlers.beforeprint();
    assert.equal(reload.theme(),"light");
    reload.handlers.afterprint();
    assert.equal(reload.theme(),"dark");
    reload.button.onclick();
    reload.handlers.afterprint();
    assert.equal(reload.theme(),"light");
    """
    subprocess.run([node, "-e", script], check=True)
