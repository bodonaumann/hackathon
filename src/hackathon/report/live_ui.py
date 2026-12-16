"""Zero-dependency Live Monitor UI (Tab 4): semantic zoom canvas, SSE handoff & BPMN trace.

# ponytail: Single-series HiDPI Canvas + 600-point ring buffer + 16-entry LRU targets one
# active dim (`ALL`) at 60fps with zero dependencies; multi-dim overlay comparison upgrades
# cleanly by keying `liveRing` and `historyCache` by `dim` without changing the wire contract.
"""

from __future__ import annotations

import html as html_lib
import json

from hackathon.contract.schema import ISO_MCC_LABELS, MCC_GROUP_LABELS
from hackathon.live_contracts import (
    ALLOWED_FRAUD_SIGNATURES,
    ALLOWED_SCENARIOS,
    ALLOWED_SURGE_STATES,
)

FRAUD_SIGNATURE_LABELS: dict[str, str] = {
    "CARD_TESTING_LADDER": "Card Testing",
    "VELOCITY_BURST": "Velocity Burst",
    "IMPOSSIBLE_TRAVEL": "Impossible Travel",
    "DORMANT_ATO": "Dormant ATO",
    "PEER_CHANNEL_BREAK": "Peer Channel Break",
    "BIN_MERCHANT_WAVE": "BIN / Merchant Wave",
    "SPLIT_TICKET_STRUCTURING": "Split Structuring",
}

TICKER_FILTERS: tuple[str, ...] = ("all", "stress", "fraud")
FRAUD_WAVE_DEFAULT_DURATION_S: int = 60
FRAUD_WAVE_DEFAULT_INTENSITY: float = 6.0

BPMN_NODE_IDS: tuple[str, ...] = (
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

LIVE_STATES: tuple[str, ...] = (
    "OFFLINE",
    "LIVE_ATTACHED",
    "HISTORICAL_DETACHED",
    "RECONNECTING",
)

# Operational UI constants documented in SPEC.md [LIVE-UI-1].
MIN_SPAN_MS: int = 10_000
MAX_SPAN_MS: int = 365 * 86_400_000
LIVE_EDGE_MAX_SPAN_MS: int = 120_000
LIVE_EDGE_MAX_LAG_MS: int = 3_000
SERIES_DEBOUNCE_MS: int = 120
BOOT_PROBE_TIMEOUT_MS: int = 1_500
RING_BUFFER_MAX: int = 600
TICKER_MAX_ROWS: int = 30
HISTORY_LRU_MAX: int = 16


def render_live_css() -> str:
    """Return inline CSS styles for Tab 4 (Live Monitor), BPMN SVG, and print rules."""
    return r"""
/* ==================== TAB 4: LIVE MONITOR ==================== */
.live-dot {
  display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  background: var(--ok); margin-left: 6px; vertical-align: middle;
  box-shadow: 0 0 0 2px var(--ok-bg);
}
.live-dot.reconnecting { background: var(--warn); }
.live-dot.detached { background: var(--accent); }
.live-dot.offline { background: var(--muted); }
.live-dot.fraud-elevated { background: var(--warn); box-shadow: 0 0 0 3px rgba(251,191,36,.28); }
.live-dot.fraud-surge {
  background: #dc2626; box-shadow: 0 0 0 3px rgba(220,38,38,.35);
  animation: fraudDotPulse 1.2s ease-in-out infinite;
}
.live-surge-pill {
  display: inline-block; margin-left: 6px; padding: 1px 6px; border-radius: 999px;
  font-size: 10px; font-weight: 800; letter-spacing: .04em; vertical-align: middle;
  background: #dc2626; color: #fff;
}
.live-surge-pill[data-state="ELEVATED"] { background: var(--warn); color: #0f172a; }
.live-surge-pill[hidden] { display: none; }

@keyframes fraudDotPulse {
  0%, 100% { box-shadow: 0 0 0 2px rgba(220,38,38,.35); }
  50% { box-shadow: 0 0 0 6px rgba(220,38,38,.12); }
}
@keyframes fraudBannerPulse {
  0%, 100% { border-color: #dc2626; box-shadow: 0 0 0 0 rgba(220,38,38,.32); }
  50% { border-color: #ef4444; box-shadow: 0 0 0 5px rgba(220,38,38,.12); }
}

.fraud-surge-banner {
  position: sticky; top: 68px; z-index: 25;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  padding: 12px 16px; border-radius: 11px; margin-bottom: 16px;
  background: var(--surface); border: 2px solid var(--warn);
}
.fraud-surge-banner[hidden] { display: none !important; }
.fraud-surge-banner[data-state="ELEVATED"] {
  background: linear-gradient(135deg, rgba(251,191,36,.18), rgba(251,191,36,.06)), var(--surface);
  border-color: var(--warn);
}
.fraud-surge-banner[data-state="SURGE"] {
  background: linear-gradient(135deg, rgba(220,38,38,.24), rgba(220,38,38,.10)), var(--surface);
  border-color: #dc2626;
  animation: fraudBannerPulse 1.6s ease-in-out infinite;
}
.fraud-surge-actions { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.fraud-surge-main { display: flex; flex-direction: column; gap: 6px; min-width: 240px; flex: 1; }
.fraud-surge-headline { font-size: 13.5px; font-weight: 800; color: var(--text); }
.fraud-surge-banner[data-state="SURGE"] .fraud-surge-headline { color: #fca5a5; }
[data-theme="light"] .fraud-surge-banner[data-state="SURGE"] .fraud-surge-headline { color: #991b1b; }
.fraud-surge-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.fraud-sig-chip {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
  background: rgba(220,38,38,.16); border: 1px solid rgba(220,38,38,.55); color: #fca5a5;
}
[data-theme="light"] .fraud-sig-chip { color: #991b1b; background: rgba(220,38,38,.10); }

#liveKpiFraud .label { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.fraud-state-badge {
  display: inline-block; padding: 1px 6px; border-radius: 999px;
  font-size: 10px; font-weight: 800; background: var(--ok-bg); color: var(--ok);
  border: 1px solid var(--ok-border); white-space: nowrap;
}
#liveKpiFraud[data-state="ELEVATED"] { border-top-color: var(--warn); }
#liveKpiFraud[data-state="ELEVATED"] .fraud-state-badge {
  background: rgba(251,191,36,.16); color: var(--warn); border-color: var(--warn);
}
#liveKpiFraud[data-state="SURGE"] {
  border-top-color: #dc2626; border-color: rgba(220,38,38,.65);
}
#liveKpiFraud[data-state="SURGE"] .fraud-state-badge {
  background: #dc2626; color: #fff; border-color: #dc2626;
}
.btn-fraud-wave { border-color: rgba(220,38,38,.7); color: #f87171; }
[data-theme="light"] .btn-fraud-wave { color: #b91c1c; }
.btn-fraud-wave:hover { border-color: #dc2626; background: rgba(220,38,38,.12); }
.btn-stop-wave.is-active { border-color: var(--ok-border); color: var(--ok); background: var(--ok-bg); font-weight: 700; }
.wave-status-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
  background: rgba(220,38,38,.18); border: 1px solid rgba(220,38,38,.55); color: #fca5a5;
  white-space: nowrap;
}
[data-theme="light"] .wave-status-pill { color: #991b1b; background: rgba(220,38,38,.10); }
.wave-status-pill[hidden] { display: none !important; }

.live-ticker-filters { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
.ticker-filter-btn { font-size: 11.5px; padding: 4px 10px; }
.live-feed-row.is-fraud {
  border-left: 3px solid #dc2626; background: rgba(220,38,38,.08);
  flex-direction: column; align-items: stretch; gap: 4px;
}
.live-feed-top { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.live-feed-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.live-feed-drivers { font-size: 10.5px; color: var(--muted); }

.live-head-bar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px; margin-bottom: 14px;
}
.live-head-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.live-state-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 11px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
  background: var(--surface2); border: 1px solid var(--border); color: var(--muted);
}
.live-state-pill[data-state="LIVE_ATTACHED"] {
  background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok);
}
.live-state-pill[data-state="HISTORICAL_DETACHED"] {
  background: rgba(56,189,248,.14); border-color: var(--accent); color: var(--accent);
}
.live-state-pill[data-state="RECONNECTING"] {
  background: rgba(251,191,36,.14); border-color: var(--warn); color: var(--warn);
}

.live-lock-btn {
  display: inline-flex; align-items: center; gap: 6px;
  background: var(--surface2); color: var(--muted); border: 1px solid var(--border);
  padding: 5px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.live-lock-btn:hover { color: var(--text); border-color: var(--accent); }
.live-lock-btn.unlocked { color: var(--ok); border-color: var(--ok-border); background: var(--ok-bg); }

.presenter-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px 12px;
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--warn);
  border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 12px;
}
.presenter-bar[hidden] { display: none; }
.presenter-group {
  display: inline-flex; flex-wrap: nowrap; align-items: center; gap: 6px;
  padding-right: 10px; border-right: 1px solid var(--border);
}
.presenter-group-last { border-right: none; padding-right: 0; }
@media (max-width: 720px) {
  .presenter-group { flex-wrap: wrap; border-right: none; padding-right: 0; width: 100%; }
}
.presenter-group label { white-space: nowrap; color: var(--muted); font-weight: 600; }
.presenter-bar input, .presenter-bar select {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 5px 9px; border-radius: 7px; font-size: 12px;
}
.presenter-status { font-size: 11.5px; color: var(--muted); margin-left: auto; }

.chart-legend {
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
  font-size: 11px; color: var(--muted); margin: 2px 0 8px;
}
.chart-legend-item { display: inline-flex; align-items: center; gap: 5px; }
.chart-swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
.chart-swatch-line { display: inline-block; width: 14px; height: 0; border-top: 2px dashed #dc2626; }
.chart-swatch-curve { display: inline-block; width: 14px; height: 0; border-top: 2px solid #ef4444; }
.chart-swatch-diamond {
  display: inline-block; width: 8px; height: 8px; background: #dc2626;
  border: 1px solid #fff; transform: rotate(45deg);
}
#liveTickerCard { scroll-margin-top: 150px; }
.live-alert-action { font-weight: 700; color: var(--text); font-size: 11.5px; margin-top: 2px; }

.live-kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px; margin-bottom: 18px;
}
.live-kpi-grid .kpi { padding: 12px 14px; }
.live-kpi-grid .kpi .val { font-size: 20px; }

.live-toolbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  justify-content: space-between; margin-bottom: 10px;
}
.live-presets { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.live-slider-wrap {
  display: flex; align-items: center; gap: 8px; flex: 1; min-width: 210px; max-width: 380px;
}
.live-slider-wrap label { font-size: 11.5px; font-weight: 600; color: var(--muted); white-space: nowrap; }
#liveZoomSlider { flex: 1; accent-color: var(--accent); cursor: pointer; }
.live-jump-btn { border-color: var(--ok-border); color: var(--ok); }
.live-jump-btn.has-unseen { background: var(--ok-bg); font-weight: 700; }

.live-canvas-wrap { position: relative; width: 100%; }
#liveCanvas {
  width: 100%; height: 320px; background: var(--canvas-bg);
  border: 1px solid var(--border); border-radius: 10px;
  display: block; cursor: grab; touch-action: none;
}
#liveCanvas.dragging { cursor: grabbing; }

.bpmn-svg { width: 100%; max-width: 860px; height: auto; display: block; margin: 0 auto 10px; }
.bpmn-node rect, .bpmn-node circle, .bpmn-node polygon {
  fill: var(--surface2); stroke: var(--border); stroke-width: 1.8; transition: fill .2s, stroke .2s;
}
.bpmn-node text { fill: var(--text); font-size: 11px; font-weight: 600; pointer-events: none; }
.bpmn-node.bpmn-started rect, .bpmn-node.bpmn-started circle, .bpmn-node.bpmn-started polygon {
  fill: rgba(56,189,248,.18); stroke: var(--accent); stroke-width: 2.6;
}
.bpmn-node.bpmn-completed rect, .bpmn-node.bpmn-completed circle, .bpmn-node.bpmn-completed polygon {
  fill: var(--ok-bg); stroke: var(--ok); stroke-width: 2.2;
}
.bpmn-node.bpmn-gateway rect, .bpmn-node.bpmn-gateway circle, .bpmn-node.bpmn-gateway polygon {
  fill: rgba(251,191,36,.18); stroke: var(--warn); stroke-width: 2.5;
}
.bpmn-node.bpmn-failed rect, .bpmn-node.bpmn-failed circle, .bpmn-node.bpmn-failed polygon {
  fill: rgba(248,113,113,.2); stroke: var(--danger); stroke-width: 2.6;
}
.bpmn-edge { fill: none; stroke: var(--border); stroke-width: 1.6; transition: stroke .2s, stroke-width .2s; }
.bpmn-edge.bpmn-edge-active { stroke: var(--ok); stroke-width: 2.6; }
.bpmn-edge.bpmn-edge-alert { stroke: var(--danger); stroke-width: 2.6; }
.bpmn-edge-label { fill: var(--muted); font-size: 10px; font-weight: 600; }

.live-feed-box {
  max-height: 230px; overflow-y: auto; border: 1px solid var(--border);
  border-radius: 8px; background: var(--stat-bg); padding: 6px;
}
.live-feed-row {
  display: flex; align-items: baseline; justify-content: space-between; gap: 8px;
  padding: 5px 7px; border-bottom: 1px solid var(--border); font-size: 11.5px;
}
.live-feed-row:last-child { border-bottom: none; }
.live-feed-row .meta { color: var(--muted); font-size: 11px; white-space: nowrap; }
.live-alert-row {
  padding: 7px 9px; border-bottom: 1px solid var(--border); font-size: 12px;
}
.live-alert-row:last-child { border-bottom: none; }
.live-alert-head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 2px; }
.live-alert-sub { font-size: 11px; color: var(--muted); }
.live-empty { padding: 14px; text-align: center; color: var(--muted); font-size: 12px; }

@media print {
  #panel-live:not(.live-enabled) { display: none !important; }
  #panel-tasks, #panel-inspector, #authModalBackdrop { display: none !important; }
  #fraudSurgeBanner[hidden] { display: none !important; }
  .live-toolbar, .presenter-bar, #liveLockBtn, #jumpToLiveBtn, #liveTickerCard, #liveTip,
  #liveTriggerFraudWaveBtn, #liveStopFraudWaveBtn, #fraudSurgeStopBtn, #liveFraudMixSelect, .live-ticker-filters, #fraudSurgeFilterBtn { display: none !important; }
}
.live-lock-btn[hidden],
.live-ticker-filters[hidden],
[data-auth-required="1"][hidden],
[data-auth-presenter="1"][hidden],
#liveLegacyTokenWrap[hidden] { display: none !important; }
.auth-chip { display: inline-flex; align-items: center; gap: 6px; font-weight: 700; }
.role-pill {
  display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 10px; font-weight: 800;
  background: rgba(56,189,248,.18); color: var(--accent); border: 1px solid rgba(56,189,248,.4);
}
.status-pill {
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10.5px; font-weight: 800;
  letter-spacing: .03em; border: 1px solid var(--border);
}
.status-pill.is-active { background: rgba(56,189,248,.16); color: var(--accent); border-color: rgba(56,189,248,.45); }
.status-pill.is-completed { background: var(--ok-bg); color: var(--ok); border-color: var(--ok-border); }
.status-pill.is-failed { background: rgba(220,38,38,.18); color: #f87171; border-color: rgba(220,38,38,.55); }
.acct-link-btn {
  background: none; border: none; padding: 0; color: var(--accent); cursor: pointer;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: inherit; font-weight: 700;
  text-decoration: underline; text-underline-offset: 2px;
}
.acct-link-btn:hover { opacity: .8; }
.bpmn-scroll-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.bpmn-scroll-wrap .bpmn-svg { width: 100%; min-width: 0; }
@media (max-width: 960px) {
  .bpmn-scroll-wrap .bpmn-svg { min-width: 680px; }
}
.engine-health-strip {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  padding: 9px 12px; margin-bottom: 12px; border-radius: 9px;
  background: var(--bg); border: 1px solid var(--border); font-size: 12.5px;
}
.inspector-toolbar {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px;
}
.inspector-toolbar input, .inspector-toolbar select {
  padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--bg); color: var(--text); font-size: 12.5px;
}
.inspector-detail-card {
  margin-top: 14px; padding: 14px; border-radius: 10px; border: 1px solid var(--border);
  background: var(--bg); display: flex; flex-direction: column; gap: 12px;
}
.inspector-detail-card[hidden] { display: none !important; }
.inspector-diagram-box {
  border: 1px solid var(--border); border-radius: 10px; padding: 10px;
  background: var(--surface); overflow-x: auto;
}
.inspector-diagram-head {
  display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  margin-bottom: 8px; font-size: 11.5px; color: var(--muted);
}
.inspector-diagram-legend { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.inspector-diagram-legend span { display: inline-flex; align-items: center; gap: 5px; }
.inspector-diagram-dot { width: 9px; height: 9px; border-radius: 999px; display: inline-block; }
.inspector-diagram-svg { width: 100%; min-width: 520px; height: auto; max-height: 280px; display: block; }
.inspector-meta-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 8px;
}
.inspector-meta-item {
  padding: 8px 10px; border-radius: 8px; background: var(--surface); border: 1px solid var(--border);
}
.inspector-meta-item .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
.inspector-meta-item .v { font-size: 13px; font-weight: 700; margin-top: 2px; word-break: break-word; }
.exc-table { width: 100%; border-collapse: collapse; font-size: 12px; margin: 4px 0; }
.exc-table th, .exc-table td {
  padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left;
}
.exc-table th { font-size: 10.5px; text-transform: uppercase; color: var(--muted); }
.task-actions select, .task-actions input {
  padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface); color: var(--text); font-size: 12.5px;
}
.task-status-banner {
  padding: 7px 11px; border-radius: 8px; font-size: 12.5px; margin-bottom: 10px;
  background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border);
}
.task-status-banner[hidden] { display: none !important; }
.task-status-banner.is-error {
  background: rgba(220,38,38,.14); color: #fca5a5; border-color: rgba(220,38,38,.45);
}
.modal-backdrop {
  position: fixed; inset: 0; z-index: 90; background: rgba(2,6,23,.68);
  display: flex; align-items: center; justify-content: center; padding: 16px;
}
.modal-backdrop[hidden] { display: none !important; }
.modal-card {
  width: 100%; max-width: 460px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 14px; padding: 20px; box-shadow: 0 24px 64px rgba(0,0,0,.45);
}
.modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
.modal-form { display: flex; flex-direction: column; gap: 10px; }
.modal-form label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); font-weight: 600; }
.modal-form input, .modal-form select, .modal-form textarea {
  padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--bg); color: var(--text); font-size: 13px;
}
.modal-actions { display: flex; gap: 8px; justify-content: flex-end; margin-top: 8px; flex-wrap: wrap; }
.task-card {
  border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 10px;
  background: var(--bg); display: flex; flex-direction: column; gap: 8px;
}
.task-card-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }
.task-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.clearing-kpi-row {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 12px;
}
.clearing-mini-kpi {
  background: var(--bg); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
}
.clearing-mini-kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
.clearing-mini-kpi .v { font-size: 18px; font-weight: 800; margin-top: 2px; }
.inspector-detail-box {
  margin-top: 12px; padding: 12px; border-radius: 10px; border: 1px solid var(--border);
  background: var(--bg); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px; white-space: pre-wrap; max-height: 320px; overflow: auto;
}
.tab-count-pill {
  display: inline-block; margin-left: 5px; padding: 0 6px; border-radius: 999px;
  font-size: 10px; font-weight: 800; background: var(--accent); color: var(--accent-ink);
}
.tab-count-pill[hidden] { display: none; }
"""


def render_live_tab_button() -> str:
    """Return feature-gated live tabs (Live Monitor, Tasks, Process Inspector — hidden offline)."""
    return (
        '<button class="tab-btn" id="tab-live" data-tab="live" hidden>'
        'Live Monitor <span class="live-dot offline" id="liveTabDot" aria-hidden="true"></span>'
        '<span class="live-surge-pill" id="liveTabSurgeBadge" hidden>SURGE</span>'
        "</button>"
        '<button class="tab-btn" id="tab-tasks" data-tab="tasks" hidden>'
        'Tasks <span class="tab-count-pill" id="tasksTabBadge" hidden>0</span>'
        "</button>"
        '<button class="tab-btn" id="tab-inspector" data-tab="inspector" hidden>'
        "Process Inspector"
        "</button>"
    )


def render_live_panel_html() -> str:
    """Return Tab 4 HTML panel with semantic zoom canvas, Flowable BPMN SVG, and ticker."""
    scenario_opts = "".join(
        f'<option value="{html_lib.escape(sc)}">{html_lib.escape(sc)}</option>'
        for sc in ALLOWED_SCENARIOS
    )
    fraud_mix_opts = '<option value="mixed">Mixed (All 7 Signatures)</option>' + "".join(
        f'<option value="{html_lib.escape(sig)}">'
        f"{html_lib.escape(FRAUD_SIGNATURE_LABELS.get(sig, sig))}"
        f"</option>"
        for sig in ALLOWED_FRAUD_SIGNATURES
    )
    return f"""
  <!-- ==================== CROSS-TAB FRAUD SURGE BANNER (HIDDEN WHEN NORMAL) ==================== -->
  <div class="fraud-surge-banner" id="fraudSurgeBanner" role="alert" aria-live="assertive" data-state="NORMAL" hidden>
    <div class="fraud-surge-main">
      <div class="fraud-surge-headline" id="fraudSurgeHeadline"></div>
      <div class="fraud-surge-chips" id="fraudSurgeChips"></div>
    </div>
    <div class="fraud-surge-actions">
      <button class="btn-outline" id="fraudSurgeFilterBtn" type="button">Filter Fraud Feed</button>
      <button class="btn-outline btn-stop-wave" id="fraudSurgeStopBtn" type="button" hidden>Stop Wave</button>
    </div>
  </div>

  <!-- ==================== TAB 4: LIVE MONITOR (FEATURE-GATED) ==================== -->
  <div class="tab-panel" id="panel-live">
    <div class="live-head-bar">
      <div class="live-head-meta">
        <span class="live-state-pill" id="liveStatePill" data-state="OFFLINE">OFFLINE</span>
        <span class="shift-tag mono" id="liveWatermarkTag">watermark: 0</span>
        <span class="shift-tag" id="liveScenarioTag">scenario: baseline</span>
        <span class="shift-tag mono" id="liveSimClockTag" data-auth-required="1" hidden>sim: — (1x)</span>
      </div>
      <button class="live-lock-btn" id="liveLockBtn" type="button" aria-expanded="false" title="Presenter Controls" data-auth-presenter="1" hidden><svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="1.5"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/></svg><span id="liveLockBtnLabel">Presenter</span></button>
    </div>

    <div class="presenter-bar" id="presenterBar" hidden>
      <span class="presenter-group" id="liveLegacyTokenWrap">
        <span id="livePresenterAuthHint" style="font-size:12px;color:var(--muted)">Sign in as Operator/Admin:</span>
        <button class="btn-outline" id="liveOpenLoginBtn" type="button">Sign In</button>
        <label for="liveAdminToken" style="display:none">Admin Token:</label>
        <input id="liveAdminToken" type="password" autocomplete="off" placeholder="optional token" style="width:120px" />
        <button class="btn-outline" id="liveSaveTokenBtn" type="button">Unlock</button>
        <button class="btn-outline" id="liveClearTokenBtn" type="button">Lock</button>
      </span>
      <span class="presenter-group">
        <label for="liveSpeedupSelect">Speedup:</label>
        <select id="liveSpeedupSelect">
          <option value="1">1x (Real-time)</option>
          <option value="60">60x (1m / s)</option>
          <option value="3600">3600x (1h / s)</option>
          <option value="14400">14400x (1d / 6s)</option>
          <option value="86400">86400x (1d / s)</option>
        </select>
        <button class="btn-outline" id="liveApplySpeedupBtn" type="button">Apply</button>
        <button class="btn-outline" id="liveRunClearingBtn" type="button">Run Daily Clearing</button>
        <button class="btn-outline" id="liveRunClearingExcBtn" type="button" title="Run daily clearing with 1 variance exception to trigger a Flowable task">Clearing + Exception</button>
      </span>
      <span class="presenter-group">
        <label for="liveScenarioSelect">Scenario:</label>
        <select id="liveScenarioSelect">{scenario_opts}</select>
        <button class="btn-outline" id="liveSwitchScenarioBtn" type="button">Switch</button>
        <button class="btn-outline" id="liveTriggerBpmnBtn" type="button">Trigger BPMN</button>
      </span>
      <span class="presenter-group presenter-group-last">
        <label for="liveFraudMixSelect">Fraud Mix:</label>
        <select id="liveFraudMixSelect">{fraud_mix_opts}</select>
        <button class="btn-outline btn-fraud-wave" id="liveTriggerFraudWaveBtn" type="button">Trigger Fraud Wave</button>
        <button class="btn-outline btn-stop-wave" id="liveStopFraudWaveBtn" type="button">Disable Fraud Wave</button>
        <span class="wave-status-pill" id="liveWaveStatusPill" hidden></span>
      </span>
      <span class="presenter-status" id="liveControlStatus"></span>
    </div>

    <section class="live-kpi-grid" id="liveKpiGrid">
      <div class="kpi">
        <div class="label">Active Scenario</div>
        <div class="val" id="liveKpiScenario">baseline</div>
        <div class="sub" id="liveKpiClock">clock synced: —</div>
      </div>
      <div class="kpi">
        <div class="label">Rate &amp; Spend</div>
        <div class="val" id="liveKpiRate">0 txn/s</div>
        <div class="sub" id="liveKpiVolume">CHF 0 in window</div>
      </div>
      <div class="kpi" id="liveKpiFraud" data-state="NORMAL" data-auth-required="1" hidden>
        <div class="label">Fraud Rate vs Baseline <span class="fraud-state-badge" id="liveKpiFraudBadge">NORMAL</span></div>
        <div class="val" id="liveKpiFraudRate">0.00%</div>
        <div class="sub" id="liveKpiFraudSub">1.0x baseline &middot; CUSUM OK &middot; CHF 0 at risk</div>
      </div>
      <div class="kpi">
        <div class="label">JSD Drift vs Baseline</div>
        <div class="val" id="liveKpiJsd">0.000</div>
        <div class="sub" id="liveKpiMath">statement math: —</div>
      </div>
      <div class="kpi warn" id="liveKpiHiddenCard" data-auth-required="1" hidden>
        <div class="label">Hidden Risk Accounts</div>
        <div class="val" id="liveKpiHidden">0</div>
        <div class="sub">Full-Pay contract + stressed pay</div>
      </div>
      <div class="kpi danger" id="liveKpiStressCard" data-auth-required="1" hidden>
        <div class="label">Emerging Stress</div>
        <div class="val" id="liveKpiStress">0</div>
        <div class="sub" id="liveKpiAlerts">0 active alerts</div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Continuous Semantic Zoom Timeline</h2>
          <div class="hint">Wheel / pinch to zoom (10s &harr; 12m), drag to pan &middot; Zooming into the live edge (&le;2m) auto-attaches SSE &middot; Hover bars or red diamonds for details</div>
        </div>
        <span class="shift-tag mono" id="liveWindowLabel">60s &middot; 1s</span>
      </div>
      <div class="live-toolbar">
        <div class="live-presets" id="livePresetGroup">
          <button class="preset-btn active" type="button" data-live-preset="60000" data-live-edge="1">LIVE 60s</button>
          <button class="preset-btn" type="button" data-live-preset="900000">15m</button>
          <button class="preset-btn" type="button" data-live-preset="21600000">6h</button>
          <button class="preset-btn" type="button" data-live-preset="604800000">7d</button>
          <button class="preset-btn" type="button" data-live-preset="31536000000">12m</button>
        </div>
        <div class="live-slider-wrap">
          <label for="liveZoomSlider">Scale</label>
          <input type="range" id="liveZoomSlider" min="0" max="1000" value="175" aria-label="Continuous log-scale time window zoom" />
        </div>
        <button class="btn-outline live-jump-btn" id="jumpToLiveBtn" type="button">Jump to Live</button>
      </div>
      <div class="chart-legend" id="liveChartLegend">
        <span class="chart-legend-item"><span class="chart-swatch" style="background:var(--accent)"></span>Spend (CHF)</span>
        <span class="chart-legend-item"><span class="chart-swatch" style="background:var(--warn)"></span>FX</span>
        <span class="chart-legend-item"><span class="chart-swatch" style="background:var(--danger)"></span>Credit Stress</span>
        <span class="chart-legend-item" data-auth-required="1" hidden><span class="chart-swatch" style="background:#dc2626"></span>Flagged Fraud CHF</span>
        <span class="chart-legend-item" data-auth-required="1" hidden><span class="chart-swatch-curve"></span>Smoothed Fraud %</span>
        <span class="chart-legend-item" data-auth-required="1" hidden><span class="chart-swatch-line"></span>Usual Fraud Ceiling (UCL)</span>
        <span class="chart-legend-item" data-auth-required="1" hidden><span class="chart-swatch-diamond"></span>Fraud Signature</span>
      </div>
      <div class="live-canvas-wrap">
        <canvas id="liveCanvas"></canvas>
        <div class="tooltip" id="liveTip"></div>
      </div>
      <div class="legend" id="liveSegmentLegend"></div>
    </section>

    <section class="grid-2">
      <div class="card" id="bpmnControlCard" data-auth-required="1" hidden>
        <div class="card-head">
          <div>
            <h2>Flowable BPMN 2.0 Control Plane (portfolioMonitor)</h2>
            <div class="hint" id="bpmnRunMeta">Waiting for BPMN control-plane events...</div>
          </div>
          <span class="shift-tag mono" id="bpmnBranchTag">branch: —</span>
        </div>
        <div class="bpmn-scroll-wrap">
        <svg id="bpmnSvg" class="bpmn-svg" viewBox="0 0 1000 220" role="img" aria-label="Flowable BPMN portfolioMonitor process trace">
          <defs>
            <marker id="bpmnArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)" />
            </marker>
          </defs>
          <!-- Sequence flows matching workflows/portfolio_monitor.bpmn20.xml -->
          <path id="flow_start_gather" class="bpmn-edge" d="M 54 110 L 86 110" marker-end="url(#bpmnArrow)" />
          <path id="flow_gather_validate" class="bpmn-edge" d="M 204 110 L 234 110" marker-end="url(#bpmnArrow)" />
          <path id="flow_validate_reclassify" class="bpmn-edge" d="M 358 110 L 388 110" marker-end="url(#bpmnArrow)" />
          <path id="flow_reclassify_gate" class="bpmn-edge" d="M 512 110 L 538 110" marker-end="url(#bpmnArrow)" />
          <path id="flow_normal" class="bpmn-edge" d="M 564 86 L 564 53 L 634 53" marker-end="url(#bpmnArrow)" />
          <path id="flow_alert" class="bpmn-edge" d="M 564 134 L 564 167 L 634 167" marker-end="url(#bpmnArrow)" />
          <path id="flow_publish_end" class="bpmn-edge" d="M 758 53 L 932 53" marker-end="url(#bpmnArrow)" />
          <path id="flow_triage_review" class="bpmn-edge" d="M 758 167 L 786 167" marker-end="url(#bpmnArrow)" />
          <path id="flow_review_end" class="bpmn-edge" d="M 910 167 L 932 167" marker-end="url(#bpmnArrow)" />
          <text x="572" y="45" class="bpmn-edge-label">Normal</text>
          <text x="572" y="182" class="bpmn-edge-label">Alert / Drift</text>

          <!-- Exact BPMN 2.0 nodes -->
          <g id="startMonitor" class="bpmn-node">
            <circle cx="38" cy="110" r="16" />
            <text x="38" y="140" text-anchor="middle">Start</text>
          </g>
          <g id="gather_window" class="bpmn-node">
            <rect x="88" y="82" width="116" height="56" rx="8" />
            <text x="146" y="106" text-anchor="middle">Gather</text>
            <text x="146" y="122" text-anchor="middle">Window</text>
          </g>
          <g id="validate_and_drift" class="bpmn-node">
            <rect x="236" y="82" width="122" height="56" rx="8" />
            <text x="297" y="106" text-anchor="middle">Validate &amp;</text>
            <text x="297" y="122" text-anchor="middle">Detect Drift</text>
          </g>
          <g id="reclassify_portfolio" class="bpmn-node">
            <rect x="390" y="82" width="122" height="56" rx="8" />
            <text x="451" y="106" text-anchor="middle">Reclassify</text>
            <text x="451" y="122" text-anchor="middle">Portfolio</text>
          </g>
          <g id="alert_or_drift_gate" class="bpmn-node">
            <polygon points="564,86 588,110 564,134 540,110" />
            <text x="564" y="114" text-anchor="middle">&times;</text>
          </g>
          <g id="publish_snapshot" class="bpmn-node">
            <rect x="636" y="28" width="122" height="50" rx="8" />
            <text x="697" y="50" text-anchor="middle">Publish</text>
            <text x="697" y="65" text-anchor="middle">Snapshot</text>
          </g>
          <g id="endNormal" class="bpmn-node">
            <circle cx="952" cy="53" r="16" />
            <circle cx="952" cy="53" r="12" />
            <text x="952" y="82" text-anchor="middle">Normal</text>
          </g>
          <g id="triage_alerts" class="bpmn-node">
            <rect x="636" y="142" width="122" height="50" rx="8" />
            <text x="697" y="164" text-anchor="middle">Triage</text>
            <text x="697" y="179" text-anchor="middle">Alerts</text>
          </g>
          <g id="review_triaged_alerts" class="bpmn-node">
            <rect x="788" y="142" width="122" height="50" rx="8" />
            <text x="849" y="164" text-anchor="middle">Review Alert</text>
            <text x="849" y="179" text-anchor="middle">(User Task)</text>
          </g>
          <g id="endAlert" class="bpmn-node">
            <circle cx="952" cy="167" r="16" />
            <circle cx="952" cy="167" r="12" />
            <text x="952" y="196" text-anchor="middle">Resolved</text>
          </g>
        </svg>
        </div>
        <div class="hint" style="margin-bottom:6px">BPMN Audit Trace</div>
        <div class="live-feed-box" id="bpmnAuditLog">
          <div class="live-empty">No BPMN trace events recorded yet.</div>
        </div>
      </div>

      <div class="card" id="liveTickerCard">
        <div class="card-head">
          <div>
            <h2 id="liveTickerHeading">Live Transaction Ticker</h2>
            <div class="hint">Hover ticker to pause auto-prepend (capped at 30 rows &middot; click account ID to open Customer Lookup)</div>
          </div>
          <span class="shift-tag" id="liveTickerPauseBadge" style="display:none">Paused on hover</span>
        </div>
        <div class="live-ticker-filters" id="liveTickerFilters" role="group" aria-label="Filter live transaction feed" data-auth-required="1" hidden>
          <button class="preset-btn ticker-filter-btn active" type="button" data-ticker-filter="all">All (0)</button>
          <button class="preset-btn ticker-filter-btn" type="button" data-ticker-filter="stress">Stress (0)</button>
          <button class="preset-btn ticker-filter-btn" type="button" data-ticker-filter="fraud">Fraud (0)</button>
        </div>
        <div class="live-feed-box" id="liveTickerList" style="margin-bottom:12px">
          <div class="live-empty">Waiting for live transaction stream...</div>
        </div>
        <div id="liveAlertsWrap" data-auth-required="1" hidden>
          <div class="hint" style="margin-bottom:6px">Active Alert Cases</div>
          <div class="live-feed-box" id="liveAlertList">
            <div class="live-empty">No active alerts.</div>
          </div>
        </div>
      </div>
    </section>

    <section class="card" id="clearingPipelineCard" data-auth-required="1" hidden style="margin-top:16px">
      <div class="card-head">
        <div>
          <h2>Authorized &rarr; Daily Clearing &rarr; Cleared Transactions Pipeline</h2>
          <div class="hint">Generated transactions enter <code>authorized_transactions</code> (PENDING) and move into <code>cleared_transactions</code> when each simulated day&apos;s clearing file matches them.</div>
        </div>
        <span class="shift-tag mono" id="clearingLastDayTag">last clearing: —</span>
      </div>
      <div class="clearing-kpi-row">
        <div class="clearing-mini-kpi"><div class="k">Pending Auth</div><div class="v" id="clrPendingCount">0</div></div>
        <div class="clearing-mini-kpi"><div class="k">Pending CHF</div><div class="v" id="clrPendingChf">CHF 0</div></div>
        <div class="clearing-mini-kpi"><div class="k">Matched &amp; Cleared</div><div class="v" id="clrMatchedCount">0</div></div>
        <div class="clearing-mini-kpi"><div class="k">Exceptions</div><div class="v" id="clrUnmatchedCount">0</div></div>
        <div class="clearing-mini-kpi"><div class="k">Total Cleared DB</div><div class="v" id="clrTotalDbCount">0</div></div>
      </div>
      <div class="grid-2">
        <div>
          <div class="hint" style="margin-bottom:6px">Recent Pending Authorizations</div>
          <div class="live-feed-box" id="clearingPendingList"><div class="live-empty">No pending authorizations yet.</div></div>
        </div>
        <div>
          <div class="hint" style="margin-bottom:6px">Recent Daily Clearing Files</div>
          <div class="live-feed-box" id="clearingBatchList"><div class="live-empty">No clearing batches run yet.</div></div>
        </div>
      </div>
    </section>
  </div>

  <!-- ==================== TAB 5: FLOWABLE HUMAN TASKS ==================== -->
  <div class="tab-panel" id="panel-tasks">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Flowable Task List</h2>
          <div class="hint">Claim and resolve human tasks from active Flowable BPMN processes (Alert Case Reviews &amp; Clearing Exceptions). Requires Responder, Operator, or Admin sign-in to mutate.</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <button class="preset-btn active" type="button" data-task-filter="all">All Open</button>
          <button class="preset-btn" type="button" data-task-filter="mine">Assigned to Me</button>
          <button class="preset-btn" type="button" data-task-filter="unassigned">Unassigned</button>
          <button class="btn-outline" id="tasksRefreshBtn" type="button">Refresh</button>
        </div>
      </div>
      <div id="tasksStatusMsg" class="task-status-banner" hidden></div>
      <div id="tasksListContainer"><div class="live-empty">Loading Flowable tasks...</div></div>
    </section>
  </div>

  <!-- ==================== TAB 6: PROCESS INSPECTOR (x3kcl) ==================== -->
  <div class="tab-panel" id="panel-inspector">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Process Inspector (x3kcl / Flowable 7.1)</h2>
          <div class="hint" id="inspectorSourceHint">Inspect live and historic BPMN process instances backed by Process Inspector BFF.</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <button class="btn-outline" id="inspectorRefreshBtn" type="button">Refresh</button>
          <a class="btn-outline" id="inspectorOpenExternalBtn" href="#" target="_blank" rel="noopener noreferrer" hidden style="text-decoration:none">Open Full Process Inspector &nearr;</a>
        </div>
      </div>
      <div class="engine-health-strip" id="inspectorEnginesRow"></div>
      <div class="inspector-toolbar">
        <input id="inspectorSearchInput" type="search" placeholder="Filter by instance ID or process..." style="flex:1;min-width:190px" />
        <button class="preset-btn active" type="button" data-insp-status="ALL">All</button>
        <button class="preset-btn" type="button" data-insp-status="ACTIVE">Active</button>
        <button class="preset-btn" type="button" data-insp-status="COMPLETED">Completed</button>
        <select id="inspectorProcessFilter">
          <option value="ALL">All Processes</option>
          <option value="clearingExceptionReview">Clearing Exception Review</option>
          <option value="portfolioMonitor">Portfolio Monitor</option>
        </select>
      </div>
      <div id="inspectorDetailWrap" class="inspector-detail-card" hidden>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
          <strong id="inspectorDetailTitle">Instance Detail</strong>
          <div style="display:flex;gap:8px;align-items:center">
            <button class="btn-outline" id="inspectorOpenTaskBtn" type="button" hidden>Open Active Task</button>
            <button class="btn-outline" id="inspectorDetailCloseBtn" type="button">Close Detail</button>
          </div>
        </div>
        <div class="inspector-meta-grid" id="inspectorDetailMeta"></div>
        <div class="inspector-diagram-box" id="inspectorDetailDiagram" hidden>
          <div class="inspector-diagram-head">
            <strong>Process Model (BPMN 2.0)</strong>
            <div class="inspector-diagram-legend">
              <span><i class="inspector-diagram-dot" style="background:#16a34a"></i>Completed</span>
              <span><i class="inspector-diagram-dot" style="background:#f59e0b"></i>Active</span>
              <span><i class="inspector-diagram-dot" style="background:#64748b"></i>Not visited</span>
            </div>
          </div>
          <div id="inspectorDetailDiagramCanvas"></div>
        </div>
        <div id="inspectorDetailVars"></div>
        <details>
          <summary class="hint" style="cursor:pointer">Raw JSON payload</summary>
          <div class="inspector-detail-box" id="inspectorDetailBox"></div>
        </details>
      </div>
      <div class="table-scroll" style="margin-top:10px">
        <table>
          <thead>
            <tr>
              <th>Instance ID</th>
              <th>Process</th>
              <th>Status</th>
              <th>Started (UTC)</th>
              <th>Duration</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody id="inspectorInstancesBody">
            <tr><td colspan="6" class="live-empty">Loading process instances...</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>

  <!-- ==================== LOGIN & USER PROFILE MODAL ==================== -->
  <div class="modal-backdrop" id="authModalBackdrop" hidden>
    <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="authModalTitle">
      <div class="modal-head">
        <h2 id="authModalTitle" style="margin:0;font-size:16px">Sign In</h2>
        <button class="btn-outline" id="authModalCloseBtn" type="button">Close</button>
      </div>
      <div id="authLoginView">
        <p class="hint" style="margin-top:0">Sign in with your Process Inspector account (<code>viewer</code>, <code>responder</code>, <code>operator</code> / <code>presenter</code>, or <code>admin</code>). Role controls presenter tools and Flowable task actions.</p>
        <form class="modal-form" id="authLoginForm">
          <label>Username
            <input id="authLoginUser" type="text" autocomplete="username" placeholder="operator" required />
          </label>
          <label>Password
            <input id="authLoginPass" type="password" autocomplete="current-password" required />
          </label>
          <div id="authLoginError" style="color:var(--danger);font-size:12px"></div>
          <div class="modal-actions">
            <button class="btn-outline" type="submit" id="authLoginSubmitBtn">Sign In</button>
          </div>
        </form>
      </div>
      <div id="authProfileView" hidden>
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px">
          <strong id="profUsernameLbl">—</strong>
          <span class="role-pill" id="profRoleBadge">VIEWER</span>
          <span class="hint" id="profSourceLbl"></span>
        </div>
        <form class="modal-form" id="authProfileForm">
          <label>Display Name
            <input id="profDisplayName" type="text" maxlength="80" />
          </label>
          <label>Email
            <input id="profEmail" type="email" maxlength="120" />
          </label>
          <label>Preferred Theme
            <select id="profTheme">
              <option value="dark">Dark</option>
              <option value="light">Light</option>
            </select>
          </label>
          <label>Default Simulation Speedup
            <select id="profSpeedup">
              <option value="1">1x (Real-time)</option>
              <option value="60">60x (1m / s)</option>
              <option value="3600">3600x (1h / s)</option>
              <option value="14400">14400x (1d / 6s)</option>
              <option value="86400">86400x (1d / s)</option>
            </select>
          </label>
          <label>Analyst Notes
            <textarea id="profNotes" rows="3" maxlength="500"></textarea>
          </label>
          <div id="profStatusMsg" style="font-size:12px"></div>
          <div class="modal-actions">
            <button class="btn-outline" type="button" id="authLogoutBtn" style="margin-right:auto">Sign Out</button>
            <button class="btn-outline" type="submit" id="profSaveBtn">Save Profile</button>
          </div>
        </form>
      </div>
    </div>
  </div>
"""


def render_live_js() -> str:
    """Return zero-dependency inline JS for Tab 4 boot probe, semantic zoom, SSE & BPMN."""
    scenarios_json = json.dumps(list(ALLOWED_SCENARIOS))
    bpmn_nodes_json = json.dumps(list(BPMN_NODE_IDS))
    fraud_sigs_json = json.dumps(list(ALLOWED_FRAUD_SIGNATURES))
    surge_states_json = json.dumps(list(ALLOWED_SURGE_STATES))
    fraud_labels_json = json.dumps(FRAUD_SIGNATURE_LABELS)
    mcc_labels_json = json.dumps(ISO_MCC_LABELS)
    mcc_group_labels_json = json.dumps(MCC_GROUP_LABELS)
    return (
        r"""
/* ==================== TAB 4: LIVE MONITOR ENGINE ==================== */
(function initLiveMonitor() {
  const MIN_SPAN_MS = 10000;
  const MAX_SPAN_MS = 365 * 86400000;
  const LIVE_EDGE_MAX_SPAN_MS = 120000;
  const LIVE_EDGE_MAX_LAG_MS = 3000;
  const SERIES_DEBOUNCE_MS = 120;
  const RING_BUFFER_MAX = 600;
  const TICKER_MAX_ROWS = 30;
  const HISTORY_LRU_MAX = 16;
  const AUDIT_MAX_ROWS = 30;
  const ALERT_MAX_ROWS = 20;
  const FRAUD_MARKERS_MAX = 200;
  const FRAUD_WAVE_DURATION_S = 60;
  const FRAUD_WAVE_INTENSITY = 6.0;
  const ADMIN_TOKEN_KEY = "hackathon_admin_token";
  const LOG_SPAN_RATIO = Math.log(MAX_SPAN_MS / MIN_SPAN_MS);
  const ALLOWED_SCENARIOS = __ALLOWED_SCENARIOS__;
  const BPMN_NODES = __BPMN_NODES__;
  const ALLOWED_FRAUD_SIGNATURES = __ALLOWED_FRAUD_SIGNATURES__;
  const ALLOWED_SURGE_STATES = __ALLOWED_SURGE_STATES__;
  const FRAUD_SIG_LABELS = __FRAUD_SIG_LABELS__;
  const MCC_LABELS = Object.assign({}, __MCC_LABELS__);
  const MCC_GROUP_LABELS = Object.assign({}, __MCC_GROUP_LABELS__);
  const SPEND_ROLES = new Set(["organic_spend", "spend"]);
  const REVERSAL_ROLES = new Set(["spend_reversal", "payment_reversal"]);

  let liveEnabled = false;
  let liveTabActive = false;
  let liveBootstrapped = false;
  let liveState = "OFFLINE";
  let clockOffset = 0;
  let watermarkSeqId = 0;
  let currentScenario = "baseline";
  let activeResolution = "1s";
  let tEnd = Date.now();
  let tStart = tEnd - 60000;
  let unseenLiveCount = 0;
  let handoffPending = false;
  let sseBuffer = [];
  let eventSource = null;
  let seriesAbortCtrl = null;
  let seriesDebounceTimer = null;
  let rafPending = false;
  let tickerHoverPaused = false;
  let lastBpmnRunId = null;
  let tickerFilter = "all";
  let fraudSurgeState = "NORMAL";
  let latestFraudSurge = null;
  let seriesBaselineFraudRate = null;
  let currentAuthUser = null;
  let refreshClearingStatus = () => {};
  let refreshTasks = () => {};
  let seriesUclWarn = null;
  let seriesUclCrit = null;
  let activeWaveUntilMs = null;
  let ctrlStatusTimer = null;

  const liveRing = [];
  let historyPoints = [];
  const segmentRibbon = [];
  const recentAlerts = [];
  const alertMarkers = [];
  const tickerRows = [];
  const fraudFeedRows = [];
  const fraudMarkers = [];
  const bpmnAuditRows = [];
  const historyCache = new Map();
  let plottedBars = [];
  let plottedFraudMarkers = [];
  let latestSnapshot = null;

  const $ = id => document.getElementById(id);

  function serverNow() {
    return Date.now() + clockOffset;
  }

  function syncClock(serverTsMs) {
    if (typeof serverTsMs === "number" && Number.isFinite(serverTsMs) && serverTsMs > 0) {
      clockOffset = serverTsMs - Date.now();
      const el = $("liveKpiClock");
      if (el) el.textContent = "clock offset: " + (clockOffset >= 0 ? "+" : "") + Math.round(clockOffset) + "ms";
    }
  }

  const STATE_DISPLAY_LABELS = {
    LIVE_ATTACHED: "LIVE",
    HISTORICAL_DETACHED: "HISTORY",
    RECONNECTING: "RECONNECTING",
    OFFLINE: "OFFLINE"
  };

  function setLiveState(next) {
    liveState = next;
    const pill = $("liveStatePill");
    if (pill) {
      pill.textContent = STATE_DISPLAY_LABELS[next] || next;
      pill.setAttribute("data-state", next);
    }
    syncTabDotState();
  }

  function fmtRateRatio(ratio, baseRate) {
    if (!Number.isFinite(ratio) || ratio <= 0) return "0.0x";
    if (ratio >= 100 || (typeof baseRate === "number" && baseRate < 0.0001 && ratio > 50)) {
      return ">99x";
    }
    return ratio.toFixed(1) + "x";
  }

  function syncWaveControls() {
    let hasTok = false;
    try { hasTok = !!(sessionStorage.getItem(ADMIN_TOKEN_KEY) || "").trim(); } catch (_) {}
    const now = serverNow();
    const waveRemSec = (typeof activeWaveUntilMs === "number" && activeWaveUntilMs > now)
      ? Math.ceil((activeWaveUntilMs - now) / 1000) : 0;
    const isWaveRunning = waveRemSec > 0 || currentScenario === "fraud-wave";
    const needsStop = isWaveRunning || fraudSurgeState !== "NORMAL";

    const wavePill = $("liveWaveStatusPill");
    if (wavePill) {
      wavePill.hidden = !isWaveRunning;
      if (isWaveRunning) {
        wavePill.textContent = waveRemSec > 0 ? `Wave active · ${waveRemSec}s left` : "Wave scenario active";
      }
    }
    const stopBtn = $("liveStopFraudWaveBtn");
    if (stopBtn) stopBtn.classList.toggle("is-active", needsStop);
    const bannerStop = $("fraudSurgeStopBtn");
    if (bannerStop) bannerStop.hidden = !(hasTok && needsStop);
    const lockBtn = $("liveLockBtn");
    const lockLbl = $("liveLockBtnLabel");
    if (lockBtn) lockBtn.classList.toggle("unlocked", hasTok);
    if (lockLbl) lockLbl.textContent = hasTok ? "Presenter · Unlocked" : "Presenter";
  }

  function syncTabDotState() {
    const dot = $("liveTabDot");
    if (!dot) return;
    if (fraudSurgeState === "SURGE") {
      dot.className = "live-dot fraud-surge";
      return;
    }
    if (fraudSurgeState === "ELEVATED") {
      dot.className = "live-dot fraud-elevated";
      return;
    }
    dot.className = "live-dot " + (
      liveState === "LIVE_ATTACHED" ? "" :
      liveState === "HISTORICAL_DETACHED" ? "detached" :
      liveState === "RECONNECTING" ? "reconnecting" : "offline"
    );
  }

  function fraudSigLabel(sig) {
    return FRAUD_SIG_LABELS[sig] || String(sig || "");
  }

  function mccDisplayLabel(rawMcc, mccGroup) {
    const code = String(rawMcc || "").trim();
    if (code && code.toUpperCase() !== "UNKNOWN" && MCC_LABELS[code]) {
      return MCC_LABELS[code];
    }
    const grp = String(mccGroup || "").trim();
    if (grp && MCC_GROUP_LABELS[grp]) {
      return MCC_GROUP_LABELS[grp];
    }
    return "Uncategorized";
  }

  function extractFraudDrivers(ev) {
    if (!ev || typeof ev !== "object") return [];
    if (Array.isArray(ev.drivers) && ev.drivers.length) return ev.drivers.map(String);
    if (ev.payload && Array.isArray(ev.payload.fraud_drivers) && ev.payload.fraud_drivers.length) {
      return ev.payload.fraud_drivers.map(String);
    }
    const parts = [];
    if (ev.payload && ev.payload.merchant_name) parts.push(String(ev.payload.merchant_name));
    if (ev.payload && ev.payload.merchant_city) parts.push(String(ev.payload.merchant_city));
    const rawMcc = ev.payload && ev.payload.mcc ? String(ev.payload.mcc) : "";
    if (rawMcc || ev.mcc_group) parts.push(mccDisplayLabel(rawMcc, ev.mcc_group));
    if (ev.is_fx) parts.push("FX");
    return parts;
  }

  function applySeriesOverlayMeta(data) {
    if (!data || typeof data !== "object") return;
    if (typeof data.baseline_fraud_rate === "number" && Number.isFinite(data.baseline_fraud_rate)) {
      seriesBaselineFraudRate = data.baseline_fraud_rate;
    }
    if (typeof data.ucl_warn === "number" && Number.isFinite(data.ucl_warn)) {
      seriesUclWarn = data.ucl_warn;
    }
    if (typeof data.ucl_crit === "number" && Number.isFinite(data.ucl_crit)) {
      seriesUclCrit = data.ucl_crit;
    }
  }

  function applyFraudSurge(ev) {
    if (!ev || typeof ev !== "object") return;
    const st = ALLOWED_SURGE_STATES.includes(ev.state) ? ev.state : "NORMAL";
    latestFraudSurge = ev;
    fraudSurgeState = st;
    applySeriesOverlayMeta(ev);

    const curRate = Number(ev.current_fraud_rate || 0);
    const baseRate = Number(ev.baseline_fraud_rate || 0);
    const ratio = Number(ev.rate_ratio || 0);
    const chfRisk = Number(ev.window_fraud_chf || 0);
    const cusumStat = Number(ev.cusum_stat || 0);
    const cusumThr = Number(ev.cusum_threshold || 0);
    const curPct = (curRate * 100).toFixed(2) + "%";
    const basePct = (baseRate * 100).toFixed(2) + "%";

    // Sticky top banner (hidden when NORMAL)
    const banner = $("fraudSurgeBanner");
    const headline = $("fraudSurgeHeadline");
    const chips = $("fraudSurgeChips");
    if (banner) {
      banner.setAttribute("data-state", st);
      banner.hidden = (!currentAuthUser || st === "NORMAL");
    }
    if (headline && st !== "NORMAL") {
      const prefix = st === "SURGE" ? "FRAUD SURGE" : "ELEVATED FRAUD";
      const ratioTxt = fmtRateRatio(ratio, baseRate);
      headline.textContent =
        `${prefix} — ${ratioTxt} usual rate (${curPct} vs ${basePct} baseline · ${fmtChf(chfRisk)} at risk · 5m)`;
    }
    if (chips) {
      chips.textContent = "";
      const sc = (ev.signature_counts && typeof ev.signature_counts === "object") ? ev.signature_counts : {};
      const entries = Object.entries(sc)
        .filter(([k, v]) => ALLOWED_FRAUD_SIGNATURES.includes(k) && Number(v) > 0)
        .sort((a, b) => Number(b[1]) - Number(a[1]));
      for (const [sig, cnt] of entries) {
        const chip = document.createElement("span");
        chip.className = "fraud-sig-chip";
        chip.textContent = `${fraudSigLabel(sig)} (${Number(cnt)})`;
        chips.appendChild(chip);
      }
      if (!entries.length && ev.dominant_signature && ALLOWED_FRAUD_SIGNATURES.includes(ev.dominant_signature)) {
        const chip = document.createElement("span");
        chip.className = "fraud-sig-chip";
        chip.textContent = fraudSigLabel(ev.dominant_signature);
        chips.appendChild(chip);
      }
    }

    // Cross-tab alert badge on #tab-live
    const tabBadge = $("liveTabSurgeBadge");
    if (tabBadge) {
      tabBadge.hidden = (!currentAuthUser || st === "NORMAL");
      tabBadge.setAttribute("data-state", st);
      tabBadge.textContent = st === "SURGE" ? "SURGE" : "ELEVATED";
    }
    syncTabDotState();

    // Fraud Rate vs Baseline KPI tile
    const kpiCard = $("liveKpiFraud");
    if (kpiCard) kpiCard.setAttribute("data-state", st);
    const kpiBadge = $("liveKpiFraudBadge");
    if (kpiBadge) kpiBadge.textContent = st;
    const kpiRate = $("liveKpiFraudRate");
    if (kpiRate) kpiRate.textContent = curPct;
    const kpiSub = $("liveKpiFraudSub");
    if (kpiSub) {
      const cusumTxt = cusumThr > 0 && cusumStat > 0
        ? (cusumStat >= cusumThr ? "CUSUM BREACH" : `CUSUM ${Math.min(99, Math.round((cusumStat / cusumThr) * 100))}%`)
        : "CUSUM OK";
      const ratioTxt = fmtRateRatio(ratio, baseRate);
      kpiSub.textContent = `${ratioTxt} of ${basePct} base · ${cusumTxt} · ${fmtChf(chfRisk)} (5m)`;
    }
    syncWaveControls();
    scheduleRender();
  }

  function recordFraudMarker(ev) {
    if (!ev || typeof ev !== "object") return;
    const ts = Number(ev.ts_ms || serverNow());
    const acct = String(ev.account_id || "");
    const evId = ev.event_id ? String(ev.event_id) : `${ts}:${acct}`;
    if (fraudMarkers.some(m => m.id === evId)) return;
    const sigs = Array.isArray(ev.fraud_signatures)
      ? ev.fraud_signatures.map(String)
      : [];
    fraudMarkers.push({
      id: evId,
      t: ts,
      account_id: acct,
      fraud_score: Number(ev.fraud_score || 0),
      fraud_signatures: sigs,
      drivers: extractFraudDrivers(ev),
      amount_chf: Number(ev.amount_chf || 0)
    });
    while (fraudMarkers.length > FRAUD_MARKERS_MAX) fraudMarkers.shift();
  }

  function isAtLiveEdge(start, end, now) {
    const span = end - start;
    return (span <= LIVE_EDGE_MAX_SPAN_MS) && ((now - end) <= LIVE_EDGE_MAX_LAG_MS);
  }

  function clampDomain(start, end) {
    const now = serverNow();
    const span = Math.max(MIN_SPAN_MS, Math.min(MAX_SPAN_MS, end - start));
    let e = Math.min(now, end);
    let s = e - span;
    if (s < 0) {
      s = 0;
      e = span;
    }
    return [s, e];
  }

  function spanToSlider(span) {
    const clamped = Math.max(MIN_SPAN_MS, Math.min(MAX_SPAN_MS, span));
    return Math.round(1000 * Math.log(clamped / MIN_SPAN_MS) / LOG_SPAN_RATIO);
  }

  function sliderToSpan(val) {
    const v = Math.max(0, Math.min(1000, Number(val) || 0));
    return Math.round(MIN_SPAN_MS * Math.exp((v / 1000) * LOG_SPAN_RATIO));
  }

  function fmtSpan(ms) {
    if (ms < 120000) return Math.round(ms / 1000) + "s";
    if (ms < 7200000) return Math.round(ms / 60000) + "m";
    if (ms < 172800000) return (ms / 3600000).toFixed(1).replace(/\.0$/, "") + "h";
    if (ms < 60 * 86400000) return Math.round(ms / 86400000) + "d";
    return Math.round(ms / (30.4 * 86400000)) + "mo";
  }

  function fmtAxisTime(tsMs, span) {
    const d = new Date(tsMs);
    const pad = n => String(n).padStart(2, "0");
    if (span <= 6 * 3600000) {
      return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
    }
    if (span <= 14 * 86400000) {
      return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
    }
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }

  function lruGet(key) {
    if (!historyCache.has(key)) return null;
    const val = historyCache.get(key);
    historyCache.delete(key);
    historyCache.set(key, val);
    return val;
  }

  function lruSet(key, val) {
    if (historyCache.has(key)) historyCache.delete(key);
    historyCache.set(key, val);
    while (historyCache.size > HISTORY_LRU_MAX) {
      const oldest = historyCache.keys().next().value;
      historyCache.delete(oldest);
    }
  }

  function updateWatermarkDisplay() {
    const el = $("liveWatermarkTag");
    if (el) el.textContent = "watermark: " + watermarkSeqId;
  }

  function updateScenarioDisplay(sc) {
    if (sc && ALLOWED_SCENARIOS.includes(sc)) currentScenario = sc;
    const tag = $("liveScenarioTag");
    if (tag) tag.textContent = "scenario: " + currentScenario;
    const kpi = $("liveKpiScenario");
    if (kpi) kpi.textContent = currentScenario;
    const sel = $("liveScenarioSelect");
    if (sel && sel.value !== currentScenario && ALLOWED_SCENARIOS.includes(currentScenario)) {
      sel.value = currentScenario;
    }
  }

  function updateJumpBadge() {
    const btn = $("jumpToLiveBtn");
    if (!btn) return;
    if (unseenLiveCount > 0 && liveState === "HISTORICAL_DETACHED") {
      btn.textContent = `Jump to Live (+${unseenLiveCount})`;
      btn.classList.add("has-unseen");
    } else {
      btn.textContent = "Jump to Live";
      btn.classList.remove("has-unseen");
    }
  }

  function syncZoomControls() {
    const span = tEnd - tStart;
    const slider = $("liveZoomSlider");
    if (slider) slider.value = String(spanToSlider(span));
    const lblEl = $("liveWindowLabel");
    if (lblEl) lblEl.textContent = `${fmtSpan(span)} · ${activeResolution}`;
    document.querySelectorAll("#livePresetGroup .preset-btn").forEach(btn => {
      const target = Number(btn.dataset.livePreset);
      const active = Math.abs(span - target) / Math.max(1, target) < 0.08 &&
        (!btn.dataset.liveEdge || isAtLiveEdge(tStart, tEnd, serverNow()));
      btn.classList.toggle("active", active);
    });
  }

  function foldTickIntoRing(ev) {
    const bucketT = Math.floor(Number(ev.ts_ms || serverNow()) / 1000) * 1000;
    const amt = Number(ev.amount_chf || 0);
    const spend = SPEND_ROLES.has(ev.txn_role) ? amt : 0;
    const rev = REVERSAL_ROLES.has(ev.txn_role) ? amt : 0;
    const fx = ev.is_fx ? 1 : 0;
    const stress = ev.is_stress ? 1 : 0;
    const fraudCount = ev.is_fraud_suspect ? 1 : 0;
    const fraudChf = ev.is_fraud_suspect ? amt : 0;
    const last = liveRing.length ? liveRing[liveRing.length - 1] : null;
    if (last && last.t === bucketT) {
      last.n += 1;
      last.spend += spend;
      last.spend_sq += spend * spend;
      last.rev += rev;
      last.fx += fx;
      last.stress += stress;
      last.fraud_count += fraudCount;
      last.fraud_chf += fraudChf;
      last.min = Math.min(last.min, amt);
      last.max = Math.max(last.max, amt);
    } else if (!last || bucketT > last.t) {
      liveRing.push({
        t: bucketT, n: 1, spend, spend_sq: spend * spend,
        rev, fx, stress, fraud_count: fraudCount, fraud_chf: fraudChf, min: amt, max: amt
      });
      while (liveRing.length > RING_BUFFER_MAX) liveRing.shift();
    } else {
      // Out-of-order tick within existing ring window
      const existing = liveRing.find(b => b.t === bucketT);
      if (existing) {
        existing.n += 1;
        existing.spend += spend;
        existing.spend_sq += spend * spend;
        existing.rev += rev;
        existing.fx += fx;
        existing.stress += stress;
        existing.fraud_count += fraudCount;
        existing.fraud_chf += fraudChf;
        existing.min = Math.min(existing.min, amt);
        existing.max = Math.max(existing.max, amt);
      }
    }
  }

  function replaceRingFromPoints(points) {
    liveRing.length = 0;
    const slice = (points || []).slice(-RING_BUFFER_MAX);
    for (const p of slice) {
      liveRing.push({
        t: Number(p.t), n: Number(p.n || 0), spend: Number(p.spend || 0),
        spend_sq: Number(p.spend_sq || 0), rev: Number(p.rev || 0),
        fx: Number(p.fx || 0), stress: Number(p.stress || 0),
        fraud_count: Number(p.fraud_count || 0), fraud_chf: Number(p.fraud_chf || 0),
        min: Number(p.min || 0), max: Number(p.max || 0)
      });
    }
  }

  function updateRateKpis() {
    const pts = liveState === "HISTORICAL_DETACHED" ? historyPoints : liveRing;
    const visible = pts.filter(p => p.t >= tStart && p.t <= tEnd);
    const totalN = visible.reduce((s, p) => s + p.n, 0);
    const totalSpend = visible.reduce((s, p) => s + p.spend, 0);
    const spanSec = Math.max(1, (tEnd - tStart) / 1000);
    const rate = totalN / spanSec;
    const rateEl = $("liveKpiRate");
    if (rateEl) rateEl.textContent = (rate >= 10 ? rate.toFixed(0) : rate.toFixed(1)) + " txn/s";
    const volEl = $("liveKpiVolume");
    if (volEl) volEl.textContent = `${fmtChf(totalSpend)} · ${totalN.toLocaleString()} txns`;

    if (!latestFraudSurge || liveState === "HISTORICAL_DETACHED") {
      const totalFraudN = visible.reduce((s, p) => s + Number(p.fraud_count || 0), 0);
      const totalFraudChf = visible.reduce((s, p) => s + Number(p.fraud_chf || 0), 0);
      const fraudRate = totalN > 0 ? totalFraudN / totalN : 0;
      const base = (typeof seriesBaselineFraudRate === "number" && seriesBaselineFraudRate > 0)
        ? seriesBaselineFraudRate : 0;
      const mult = base > 0 ? (fraudRate / base) : 0;
      const fRateEl = $("liveKpiFraudRate");
      if (fRateEl) fRateEl.textContent = (fraudRate * 100).toFixed(2) + "%";
      const fSubEl = $("liveKpiFraudSub");
      if (fSubEl) {
        const multTxt = base > 0 ? `${fmtRateRatio(mult, base)} of ${(base * 100).toFixed(2)}% base` : `${totalFraudN} flagged`;
        const scopeTxt = liveState === "HISTORICAL_DETACHED" ? "window" : "CUSUM OK";
        fSubEl.textContent = `${multTxt} · ${scopeTxt} · ${fmtChf(totalFraudChf)}`;
      }
    }
  }

  function applyPortfolioSnapshot(snap) {
    if (!snap || typeof snap !== "object") return;
    latestSnapshot = snap;
    if (snap.scenario) updateScenarioDisplay(snap.scenario);
    const jsdEl = $("liveKpiJsd");
    if (jsdEl && typeof snap.jsd_vs_baseline === "number") {
      jsdEl.textContent = snap.jsd_vs_baseline.toFixed(3);
    }
    const mathEl = $("liveKpiMath");
    if (mathEl && typeof snap.statement_math_ok_rate === "number") {
      mathEl.textContent = "statement math: " + (snap.statement_math_ok_rate * 100).toFixed(1) + "%";
    }
    const hidEl = $("liveKpiHidden");
    if (hidEl && snap.hidden_risk_count !== undefined) {
      hidEl.textContent = String(snap.hidden_risk_count);
    }
    const strEl = $("liveKpiStress");
    if (strEl && snap.emerging_stress_count !== undefined) {
      strEl.textContent = String(snap.emerging_stress_count);
    }
    if (snap.segment_counts && typeof snap.segment_counts === "object") {
      segmentRibbon.push({
        t: Number(snap.ts_ms || serverNow()),
        counts: snap.segment_counts
      });
      while (segmentRibbon.length > RING_BUFFER_MAX) segmentRibbon.shift();
      renderSegmentLegend(snap.segment_counts);
    }
    scheduleRender();
  }

  function renderSegmentLegend(counts) {
    const leg = $("liveSegmentLegend");
    if (!leg) return;
    const keys = (DATA.axes && DATA.axes.customer_segment) || Object.keys(counts || {});
    const total = Math.max(1, Object.values(counts || {}).reduce((s, v) => s + Number(v || 0), 0));
    leg.innerHTML = "";
    keys.forEach(k => {
      const chip = document.createElement("span");
      chip.className = "leg-chip";
      chip.style.cursor = "default";
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = colOf(k);
      const pct = (((counts && counts[k]) || 0) / total * 100).toFixed(0);
      chip.appendChild(dot);
      chip.appendChild(document.createTextNode(`${lbl(k)} (${pct}%)`));
      leg.appendChild(chip);
    });
  }

  function updateTickerFilterCounts() {
    const stressCount = tickerRows.filter(e => e.is_stress).length;
    const counts = { all: tickerRows.length, stress: stressCount, fraud: fraudFeedRows.length };
    const labels = { all: "All", stress: "Stress", fraud: "Fraud" };
    document.querySelectorAll("#liveTickerFilters .ticker-filter-btn").forEach(btn => {
      const f = btn.dataset.tickerFilter;
      if (f && labels[f]) {
        const n = counts[f] || 0;
        const suffix = (f === "fraud" && n >= TICKER_MAX_ROWS) ? `${n}+` : `${n}`;
        btn.textContent = `${labels[f]} (${suffix})`;
        btn.classList.toggle("active", f === tickerFilter);
      }
    });
  }

  function setTickerFilter(nextFilter) {
    if (nextFilter !== "all" && nextFilter !== "stress" && nextFilter !== "fraud") return;
    tickerFilter = nextFilter;
    updateTickerFilterCounts();
    renderTickerDom();
  }

  function renderTickerDom() {
    const box = $("liveTickerList");
    if (!box) return;
    const rows = tickerFilter === "fraud"
      ? fraudFeedRows
      : (tickerFilter === "stress" ? tickerRows.filter(e => e.is_stress) : tickerRows);
    if (!rows.length) {
      box.textContent = "";
      const empty = document.createElement("div");
      empty.className = "live-empty";
      empty.textContent = tickerFilter === "fraud"
        ? "No flagged fraud events yet."
        : (tickerFilter === "stress" ? "No stress transactions in buffer." : "Waiting for live transaction stream...");
      box.appendChild(empty);
      return;
    }
    box.textContent = "";
    for (const ev of rows) {
      const isFraud = !!ev.is_fraud_suspect;
      const row = document.createElement("div");
      row.className = isFraud ? "live-feed-row is-fraud" : "live-feed-row";

      const top = document.createElement("div");
      top.className = isFraud ? "live-feed-top" : "";
      if (!isFraud) {
        top.style.display = "contents";
      }

      const left = document.createElement("span");
      const acctBtn = document.createElement("button");
      acctBtn.type = "button";
      acctBtn.className = "acct-link-btn";
      acctBtn.textContent = String(ev.account_id || "");
      acctBtn.title = "Open account in Customer Lookup";
      acctBtn.addEventListener("click", () => {
        if (typeof window.applyFilter === "function") {
          window.applyFilter({ q: String(ev.account_id || "") }, { jumpToCustomers: true });
        }
      });
      left.appendChild(acctBtn);
      const flags = (isFraud ? " [FRAUD]" : "") + (ev.is_stress ? " [STRESS]" : "") + (ev.is_fx ? " [FX]" : "");
      const rawMcc = (ev.payload && ev.payload.mcc) ? String(ev.payload.mcc).trim() : "";
      const semLbl = (ev.payload && ev.payload.txn_semantic)
        ? String(ev.payload.txn_semantic).replace(/_/g, " ")
        : String(ev.txn_role || "").replace(/_/g, " ");
      const catDisp = rawMcc && rawMcc.toUpperCase() !== "UNKNOWN"
        ? mccDisplayLabel(rawMcc, ev.mcc_group)
        : (semLbl && semLbl !== "organic spend" ? semLbl : mccDisplayLabel("", ev.mcc_group));
      const cityDisp = (ev.payload && ev.payload.merchant_city) ? ` · ${String(ev.payload.merchant_city)}` : "";
      const desc = ` · ${catDisp}${cityDisp}${flags}`;
      left.appendChild(document.createTextNode(desc));
      if (isFraud || ev.is_stress) left.style.color = "var(--danger)";

      const right = document.createElement("span");
      right.className = "meta mono";
      const tStr = fmtAxisTime(Number(ev.ts_ms || serverNow()), 60000);
      const scoreTxt = isFraud && typeof ev.fraud_score === "number"
        ? `score ${ev.fraud_score.toFixed(2)} · ` : "";
      right.textContent = `${scoreTxt}CHF ${Number(ev.amount_chf || 0).toFixed(2)} · ${tStr}`;

      if (isFraud) {
        top.appendChild(left);
        top.appendChild(right);
        row.appendChild(top);
        const sigs = Array.isArray(ev.fraud_signatures) ? ev.fraud_signatures : [];
        if (sigs.length) {
          const chipsWrap = document.createElement("div");
          chipsWrap.className = "live-feed-chips";
          for (const sig of sigs) {
            const chip = document.createElement("span");
            chip.className = "fraud-sig-chip";
            chip.textContent = fraudSigLabel(sig);
            chipsWrap.appendChild(chip);
          }
          row.appendChild(chipsWrap);
        }
        const drivers = extractFraudDrivers(ev);
        if (drivers.length) {
          const drvEl = document.createElement("div");
          drvEl.className = "live-feed-drivers";
          drvEl.textContent = drivers.join(" · ");
          row.appendChild(drvEl);
        }
      } else {
        row.appendChild(left);
        row.appendChild(right);
      }
      box.appendChild(row);
    }
  }

  function addFraudFeedRow(ev) {
    if (!ev || !ev.is_fraud_suspect) return;
    if (ev.event_id && fraudFeedRows.some(x => x.event_id === ev.event_id)) return;
    fraudFeedRows.unshift(ev);
    while (fraudFeedRows.length > TICKER_MAX_ROWS) fraudFeedRows.pop();
    recordFraudMarker(ev);
  }

  function prependTickerRow(ev) {
    if (!ev) return;
    tickerRows.unshift(ev);
    while (tickerRows.length > TICKER_MAX_ROWS) tickerRows.pop();
    if (ev.is_fraud_suspect) addFraudFeedRow(ev);
    updateTickerFilterCounts();
    if (!tickerHoverPaused) renderTickerDom();
  }

  function renderAlertsDom() {
    const box = $("liveAlertList");
    const kpi = $("liveKpiAlerts");
    if (kpi) {
      const cntTxt = recentAlerts.length >= ALERT_MAX_ROWS ? `${recentAlerts.length}+` : `${recentAlerts.length}`;
      kpi.textContent = `${cntTxt} active fraud/risk alerts`;
    }
    if (!box) return;
    if (!recentAlerts.length) {
      box.innerHTML = '<div class="live-empty">No active alerts.</div>';
      return;
    }
    box.innerHTML = "";
    for (const a of recentAlerts) {
      const row = document.createElement("div");
      row.className = "live-alert-row";
      const head = document.createElement("div");
      head.className = "live-alert-head";

      const sev = document.createElement("span");
      sev.className = "pill";
      const sevCol = (a.severity === "CRITICAL" || a.severity === "HIGH") ? "var(--danger)" : "var(--warn)";
      sev.style.border = `1px solid ${sevCol}`;
      sev.style.color = sevCol;
      sev.textContent = String(a.severity || "MEDIUM");

      const typ = document.createElement("strong");
      typ.textContent = String(a.alert_type || "");

      const acct = document.createElement("span");
      acct.className = "mono";
      acct.textContent = String(a.account_id || "");

      head.appendChild(sev);
      head.appendChild(typ);
      head.appendChild(acct);

      const actEl = document.createElement("div");
      actEl.className = "live-alert-action";
      actEl.textContent = String(a.recommended_action || "");

      row.appendChild(head);
      row.appendChild(actEl);
      const drvs = Array.isArray(a.drivers) ? a.drivers.join(" · ") : "";
      if (drvs) {
        const sub = document.createElement("div");
        sub.className = "live-alert-sub";
        sub.textContent = drvs;
        row.appendChild(sub);
      }
      box.appendChild(row);
    }
  }

  function addAlertCase(al) {
    if (!al || !al.case_id) return;
    if (recentAlerts.some(x => x.case_id === al.case_id)) return;
    recentAlerts.unshift(al);
    while (recentAlerts.length > ALERT_MAX_ROWS) recentAlerts.pop();
    alertMarkers.push({
      t: Number(al.ts_ms || serverNow()),
      alert_type: String(al.alert_type || ""),
      severity: String(al.severity || ""),
      account_id: String(al.account_id || ""),
      drivers: Array.isArray(al.drivers) ? al.drivers.map(String) : []
    });
    while (alertMarkers.length > 200) alertMarkers.shift();
    if (al.alert_type === "FRAUD_SIGNATURE") {
      const matchedSigs = ALLOWED_FRAUD_SIGNATURES.filter(s =>
        (Array.isArray(al.drivers) && al.drivers.some(d => String(d).includes(s)))
      );
      recordFraudMarker({
        event_id: al.case_id,
        ts_ms: al.ts_ms,
        account_id: al.account_id,
        fraud_score: al.severity === "CRITICAL" ? 0.95 : 0.75,
        fraud_signatures: matchedSigs,
        drivers: Array.isArray(al.drivers) ? al.drivers : []
      });
    }
    renderAlertsDom();
    scheduleRender();
  }

  function resetBpmnSvgClasses() {
    BPMN_NODES.forEach(id => {
      const el = $(id);
      if (el) el.setAttribute("class", "bpmn-node");
    });
    [
      "flow_start_gather", "flow_gather_validate", "flow_validate_reclassify",
      "flow_reclassify_gate", "flow_normal", "flow_alert", "flow_publish_end", "flow_triage_end"
    ].forEach(fid => {
      const el = $(fid);
      if (el) el.setAttribute("class", "bpmn-edge");
    });
  }

  function applyBpmnState(ev) {
    if (!ev || typeof ev !== "object") return;
    if (ev.run_id && ev.run_id !== lastBpmnRunId) {
      lastBpmnRunId = ev.run_id;
      resetBpmnSvgClasses();
      const startEl = $("startMonitor");
      if (startEl) startEl.setAttribute("class", "bpmn-node bpmn-completed");
      const f0 = $("flow_start_gather");
      if (f0) f0.setAttribute("class", "bpmn-edge bpmn-edge-active");
    }
    const meta = $("bpmnRunMeta");
    if (meta) meta.textContent = `Run ${String(ev.run_id || "—")} · ${String(ev.task_name || ev.task_id || "")} (${String(ev.status || "")})`;
    const bTag = $("bpmnBranchTag");
    if (bTag && ev.branch) bTag.textContent = "branch: " + String(ev.branch);

    const statusCls =
      ev.status === "STARTED" ? "bpmn-started" :
      ev.status === "COMPLETED" ? "bpmn-completed" :
      ev.status === "GATEWAY_TAKEN" ? "bpmn-gateway" :
      ev.status === "FAILED" ? "bpmn-failed" : "";
    const nodeEl = (ev.task_id && BPMN_NODES.includes(ev.task_id)) ? $(ev.task_id) : null;
    if (nodeEl && statusCls) nodeEl.setAttribute("class", "bpmn-node " + statusCls);

    if (ev.task_id === "gather_window" && ev.status === "COMPLETED") {
      const f = $("flow_gather_validate");
      if (f) f.setAttribute("class", "bpmn-edge bpmn-edge-active");
    } else if (ev.task_id === "validate_and_drift" && ev.status === "COMPLETED") {
      const f = $("flow_validate_reclassify");
      if (f) f.setAttribute("class", "bpmn-edge bpmn-edge-active");
    } else if (ev.task_id === "reclassify_portfolio" && ev.status === "COMPLETED") {
      const f = $("flow_reclassify_gate");
      if (f) f.setAttribute("class", "bpmn-edge bpmn-edge-active");
    }
    if (ev.branch === "normal") {
      const fn = $("flow_normal");
      if (fn) fn.setAttribute("class", "bpmn-edge bpmn-edge-active");
      if (ev.task_id === "publish_snapshot" && ev.status === "COMPLETED") {
        const fe = $("flow_publish_end");
        if (fe) fe.setAttribute("class", "bpmn-edge bpmn-edge-active");
        const en = $("endNormal");
        if (en) en.setAttribute("class", "bpmn-node bpmn-completed");
      }
    } else if (ev.branch === "alert") {
      const fa = $("flow_alert");
      if (fa) fa.setAttribute("class", "bpmn-edge bpmn-edge-alert");
      if (ev.task_id === "triage_alerts" && ev.status === "COMPLETED") {
        const fe = $("flow_triage_end");
        if (fe) fe.setAttribute("class", "bpmn-edge bpmn-edge-alert");
        const ea = $("endAlert");
        if (ea) ea.setAttribute("class", "bpmn-node bpmn-completed");
      }
    }

    bpmnAuditRows.unshift(ev);
    while (bpmnAuditRows.length > AUDIT_MAX_ROWS) bpmnAuditRows.pop();
    renderBpmnAuditDom();
  }

  function renderBpmnAuditDom() {
    const box = $("bpmnAuditLog");
    if (!box) return;
    if (!bpmnAuditRows.length) {
      box.innerHTML = '<div class="live-empty">No BPMN trace events recorded yet.</div>';
      return;
    }
    box.innerHTML = "";
    for (const ev of bpmnAuditRows) {
      const row = document.createElement("div");
      row.className = "live-feed-row";
      const left = document.createElement("span");
      const st = document.createElement("strong");
      st.textContent = String(ev.status || "");
      st.style.color =
        ev.status === "FAILED" ? "var(--danger)" :
        ev.status === "GATEWAY_TAKEN" ? "var(--warn)" :
        ev.status === "COMPLETED" ? "var(--ok)" : "var(--accent)";
      left.appendChild(st);
      const branchTxt = ev.branch ? ` [${String(ev.branch)}]` : "";
      left.appendChild(document.createTextNode(` · ${String(ev.task_id || "")}${branchTxt}`));
      const right = document.createElement("span");
      right.className = "meta mono";
      right.textContent = fmtAxisTime(Number(ev.ts_ms || serverNow()), 60000);
      row.appendChild(left);
      row.appendChild(right);
      box.appendChild(row);
    }
  }

  function scheduleRender() {
    if (!liveTabActive || document.hidden || rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      if (!liveTabActive || document.hidden) return;
      renderLiveCanvas();
      updateRateKpis();
    });
  }

  function renderLiveCanvas() {
    const canvas = $("liveCanvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(300, Math.round(rect.width || 720));
    const H = 320;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const styles = getComputedStyle(document.documentElement);
    const bg = styles.getPropertyValue("--canvas-bg").trim() || "#070d19";
    const grid = styles.getPropertyValue("--grid-line").trim() || "#1e293b";
    const muted = styles.getPropertyValue("--muted").trim() || "#94a3b8";
    const accent = styles.getPropertyValue("--accent").trim() || "#38bdf8";
    const danger = styles.getPropertyValue("--danger").trim() || "#f87171";
    const warn = styles.getPropertyValue("--warn").trim() || "#fbbf24";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    const padL = 62, padR = 52, padT = 24;
    const ribbonH = 34, ribbonGap = 12, padB = 26;
    const chartH = H - padT - ribbonH - ribbonGap - padB;
    const plotW = Math.max(40, W - padL - padR);
    const span = Math.max(MIN_SPAN_MS, tEnd - tStart);
    const sx = ts => padL + ((ts - tStart) / span) * plotW;

    const pts = (liveState === "HISTORICAL_DETACHED" ? historyPoints : liveRing)
      .filter(p => p.t >= tStart - span * 0.05 && p.t <= tEnd + span * 0.05);
    const maxSpend = Math.max(10, ...pts.map(p => p.spend || 0));

    // Horizontal grid & left Y labels (CHF)
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = padT + chartH * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      const v = maxSpend * frac;
      const lblY = v >= 1000 ? (v / 1000).toFixed(1) + "k" : Math.round(v).toString();
      ctx.fillText(lblY, padL - 7, y);
    }
    ctx.fillText("CHF", padL - 7, padT - 12);

    // Bars (rolling spend with stress/FX emphasis + crimson fraud surge bands & sub-bars)
    const activeUclWarn = (typeof seriesUclWarn === "number" && seriesUclWarn > 0)
      ? seriesUclWarn
      : (latestFraudSurge && latestFraudSurge.ucl_warn > 0 ? latestFraudSurge.ucl_warn : null);
    const activeUclCrit = (typeof seriesUclCrit === "number" && seriesUclCrit > 0)
      ? seriesUclCrit
      : (latestFraudSurge && latestFraudSurge.ucl_crit > 0 ? latestFraudSurge.ucl_crit : null);

    plottedBars = [];
    const approxBarW = pts.length > 1
      ? Math.max(2, Math.min(28, (plotW / Math.max(12, pts.length)) * 0.78))
      : 8;
    const bandW = pts.length > 1 ? Math.max(approxBarW + 2, plotW / Math.max(12, pts.length)) : 12;

    // Shaded surge bands when bucket fraud rate exceeds UCL warn/crit
    if (activeUclWarn !== null || activeUclCrit !== null) {
      for (const p of pts) {
        const fc = Number(p.fraud_count || 0);
        if (fc <= 0 || !p.n) continue;
        const rate = fc / p.n;
        const x = sx(p.t);
        if (x < padL - bandW || x > W - padR + bandW) continue;
        if (activeUclCrit !== null && rate >= activeUclCrit) {
          ctx.fillStyle = "rgba(220,38,38,0.16)";
          ctx.fillRect(x - bandW / 2, padT, bandW, chartH);
        } else if (activeUclWarn !== null && rate >= activeUclWarn) {
          ctx.fillStyle = "rgba(251,191,36,0.11)";
          ctx.fillRect(x - bandW / 2, padT, bandW, chartH);
        }
      }
    }

    for (const p of pts) {
      const x = sx(p.t);
      if (x < padL - approxBarW || x > W - padR + approxBarW) continue;
      const bh = Math.max(1.5, ((p.spend || 0) / maxSpend) * (chartH - 4));
      const y = padT + chartH - bh;
      const fill = p.stress > 0 ? danger : (p.fx > 0 ? warn : accent);
      ctx.fillStyle = fill;
      ctx.globalAlpha = 0.82;
      ctx.fillRect(x - approxBarW / 2, y, approxBarW, bh);
      ctx.globalAlpha = 1;
      // Crimson fraud volume sub-bar anchored at baseline
      const fc = Number(p.fraud_count || 0);
      const fChf = Number(p.fraud_chf || 0);
      if (currentAuthUser && (fc > 0 || fChf > 0)) {
        const fbh = Math.min(chartH - 2, Math.max(4, (fChf / maxSpend) * (chartH - 4)));
        ctx.fillStyle = "#dc2626";
        ctx.fillRect(x - approxBarW / 2, padT + chartH - fbh, approxBarW, fbh);
      }
      plottedBars.push({ x, y, w: approxBarW, h: bh, p });
    }

    // Dashed horizontal "Usual Fraud Ceiling (UCL)" reference line + smoothed fraud-rate curve + right % axis (signed-in only)
    if (currentAuthUser && (activeUclWarn !== null || activeUclCrit !== null)) {
      const smoothedRates = [];
      let emaR = 0;
      for (const p of pts) {
        const r = p.n > 0 ? Number(p.fraud_count || 0) / p.n : 0;
        emaR = smoothedRates.length === 0 ? r : (0.35 * r + 0.65 * emaR);
        smoothedRates.push({ t: p.t, n: p.n, r: emaR });
      }
      const peakSmoothRate = smoothedRates.reduce((mx, s) => Math.max(mx, s.r), 0);
      const maxRate = Math.min(
        1.0,
        Math.max(
          0.02,
          peakSmoothRate * 1.2,
          (activeUclCrit || 0) * 1.6,
          (activeUclWarn || 0) * 2.0
        )
      );
      const rateToY = r => padT + chartH - Math.min(1, Math.max(0, r / maxRate)) * (chartH - 8);

      // Right-hand Fraud % Y-axis ticks
      ctx.save();
      ctx.fillStyle = "rgba(248,113,113,0.85)";
      ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("Fraud %", W - padR + 6, padT - 12);
      for (const frac of [0, 0.5, 1]) {
        const ry = padT + chartH - frac * (chartH - 8);
        const pctVal = maxRate * frac * 100;
        const pctStr = pctVal >= 10 ? pctVal.toFixed(0) + "%" : pctVal.toFixed(1) + "%";
        ctx.fillText(pctStr, W - padR + 6, ry);
      }
      ctx.restore();

      // Smoothed crimson fraud rate curve across buckets
      if (smoothedRates.length > 1) {
        ctx.save();
        ctx.strokeStyle = "rgba(239,68,68,0.8)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        let started = false;
        for (const sr of smoothedRates) {
          if (!sr.n) continue;
          const rx = sx(sr.t);
          if (rx < padL || rx > W - padR) continue;
          const ry = rateToY(sr.r);
          if (!started) { ctx.moveTo(rx, ry); started = true; } else { ctx.lineTo(rx, ry); }
        }
        if (started) ctx.stroke();
        ctx.restore();
      }

      if (activeUclWarn !== null && (activeUclCrit === null || Math.abs(activeUclCrit - activeUclWarn) > 1e-6)) {
        const wy = rateToY(activeUclWarn);
        ctx.save();
        ctx.strokeStyle = warn;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(padL, wy);
        ctx.lineTo(W - padR, wy);
        ctx.stroke();
        ctx.restore();
      }
      const primaryUcl = activeUclCrit !== null ? activeUclCrit : activeUclWarn;
      const uy = rateToY(primaryUcl);
      ctx.save();
      ctx.strokeStyle = "#dc2626";
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(padL, uy);
      ctx.lineTo(W - padR, uy);
      ctx.stroke();
      ctx.setLineDash([]);
      const uclLabel = `Usual Fraud Ceiling (UCL) ${(primaryUcl * 100).toFixed(2)}%`;
      ctx.font = "700 10px -apple-system, BlinkMacSystemFont, sans-serif";
      const tw = ctx.measureText(uclLabel).width;
      const pillY = Math.min(padT + chartH - 18, Math.max(padT + 4, uy - 17));
      const pillX = W - padR - tw - 14;
      ctx.fillStyle = "rgba(10,16,28,0.88)";
      ctx.fillRect(pillX, pillY, tw + 10, 15);
      ctx.fillStyle = "#fca5a5";
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      ctx.fillText(uclLabel, W - padR - 9, pillY + 2);
      ctx.restore();
    }

    // Alert vertical markers (signed-in only)
    for (const m of (currentAuthUser ? alertMarkers : [])) {
      if (m.t < tStart || m.t > tEnd) continue;
      const mx = sx(m.t);
      ctx.save();
      ctx.strokeStyle = danger;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(mx, padT);
      ctx.lineTo(mx, padT + chartH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = danger;
      ctx.beginPath();
      ctx.moveTo(mx, padT + 2);
      ctx.lineTo(mx + 5, padT + 7);
      ctx.lineTo(mx, padT + 12);
      ctx.lineTo(mx - 5, padT + 7);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // Clustered crimson diamond markers for flagged fraud signatures (signed-in only)
    plottedFraudMarkers = [];
    const visFraud = (currentAuthUser ? fraudMarkers : [])
      .filter(fm => fm.t >= tStart && fm.t <= tEnd)
      .sort((a, b) => a.t - b.t);
    const clusters = [];
    for (const fm of visFraud) {
      const fx = sx(fm.t);
      const prev = clusters.length ? clusters[clusters.length - 1] : null;
      if (prev && Math.abs(fx - prev.x) < 12) {
        prev.count += 1;
        prev.m = fm;
      } else {
        clusters.push({ x: fx, y: padT + 16, count: 1, m: fm });
      }
    }
    for (const cl of clusters) {
      ctx.save();
      ctx.fillStyle = "#dc2626";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cl.x, cl.y - 6);
      ctx.lineTo(cl.x + 6, cl.y);
      ctx.lineTo(cl.x, cl.y + 6);
      ctx.lineTo(cl.x - 6, cl.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      if (cl.count > 1) {
        ctx.fillStyle = "#fca5a5";
        ctx.font = "700 9px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(`×${cl.count}`, cl.x, cl.y + 7);
      }
      ctx.restore();
      plottedFraudMarkers.push({ x: cl.x, y: cl.y, m: cl.m });
    }

    // Stacked 6-segment share ribbon
    const ribbonY = padT + chartH + ribbonGap;
    ctx.fillStyle = muted;
    ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("Segments", padL - 7, ribbonY + ribbonH / 2);
    ctx.strokeStyle = grid;
    ctx.strokeRect(padL, ribbonY, plotW, ribbonH);
    const segKeys = (DATA.axes && DATA.axes.customer_segment) || [];
    const ribbonSamples = segmentRibbon.length
      ? segmentRibbon
      : (latestSnapshot && latestSnapshot.segment_counts ? [{ t: tEnd, counts: latestSnapshot.segment_counts }] : []);
    if (ribbonSamples.length && segKeys.length) {
      const cols = Math.min(48, Math.max(1, ribbonSamples.length));
      const sliceW = plotW / cols;
      for (let i = 0; i < cols; i++) {
        const sample = ribbonSamples[Math.floor((i / cols) * ribbonSamples.length)];
        const counts = sample.counts || {};
        const tot = Math.max(1, segKeys.reduce((s, k) => s + Number(counts[k] || 0), 0));
        let cy = ribbonY;
        for (const k of segKeys) {
          const sh = (Number(counts[k] || 0) / tot) * ribbonH;
          if (sh <= 0.2) continue;
          ctx.fillStyle = colOf(k);
          ctx.fillRect(padL + i * sliceW, cy, Math.ceil(sliceW), sh);
          cy += sh;
        }
      }
    } else {
      ctx.fillStyle = muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Segment-share ribbon hydrates on first portfolio snapshot", padL + plotW / 2, ribbonY + ribbonH / 2);
    }

    // X-axis time ticks (adaptive spacing so mobile never collides)
    ctx.fillStyle = muted;
    ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textBaseline = "alphabetic";
    const nTicks = Math.max(2, Math.min(6, Math.floor(plotW / 135)));
    for (let i = 0; i <= nTicks; i++) {
      const frac = i / nTicks;
      const x = padL + frac * plotW;
      const ts = tStart + frac * span;
      ctx.textAlign = i === 0 ? "left" : (i === nTicks ? "right" : "center");
      ctx.fillText(fmtAxisTime(ts, span), x, H - 7);
    }
  }

  function ensureEventSource() {
    if (eventSource && eventSource.readyState !== EventSource.CLOSED) return;
    eventSource = new EventSource("/api/stream?dim=ALL");

    eventSource.addEventListener("hello", e => {
      try {
        const msg = JSON.parse(e.data);
        syncClock(msg.server_ts_ms);
        if (msg.scenario) updateScenarioDisplay(msg.scenario);
        if (typeof msg.watermark_seq_id === "number") {
          watermarkSeqId = Math.max(watermarkSeqId, msg.watermark_seq_id);
          updateWatermarkDisplay();
        }
        if (liveState === "RECONNECTING") {
          if (isAtLiveEdge(tStart, tEnd, serverNow())) {
            attachLiveWithHandoff();
          } else {
            setLiveState("HISTORICAL_DETACHED");
          }
        }
      } catch (_) {}
    });

    eventSource.addEventListener("tick", e => {
      try {
        const msg = JSON.parse(e.data);
        const seq = Number(msg.seq_id || 0);
        const ev = msg.event;
        if (!ev) return;
        if (handoffPending) {
          sseBuffer.push({ seq_id: seq, event: ev });
          if (sseBuffer.length > RING_BUFFER_MAX * 2) sseBuffer.shift();
          return;
        }
        if (seq > 0 && seq <= watermarkSeqId) return;
        if (seq > watermarkSeqId) {
          watermarkSeqId = seq;
          updateWatermarkDisplay();
        }
        if (liveState === "LIVE_ATTACHED") {
          foldTickIntoRing(ev);
          const span = tEnd - tStart;
          tEnd = Math.max(tEnd, serverNow());
          tStart = tEnd - span;
          prependTickerRow(ev);
          scheduleRender();
        } else if (liveState === "HISTORICAL_DETACHED") {
          unseenLiveCount += 1;
          updateJumpBadge();
          prependTickerRow(ev);
        }
      } catch (_) {}
    });

    eventSource.addEventListener("model_snapshot", e => {
      try { applyPortfolioSnapshot(JSON.parse(e.data)); } catch (_) {}
    });

    eventSource.addEventListener("clearing_batch", () => {
      try { refreshClearingStatus(); refreshTasks(); } catch (_) {}
    });

    eventSource.addEventListener("task_update", () => {
      try { refreshTasks(); } catch (_) {}
    });

    eventSource.addEventListener("alert", e => {
      try { addAlertCase(JSON.parse(e.data)); } catch (_) {}
    });

    eventSource.addEventListener("bpmn_state", e => {
      try { applyBpmnState(JSON.parse(e.data)); } catch (_) {}
    });

    eventSource.addEventListener("fraud_surge", e => {
      try { applyFraudSurge(JSON.parse(e.data)); } catch (_) {}
    });

    eventSource.addEventListener("resync", e => {
      try {
        const msg = JSON.parse(e.data);
        syncClock(msg.server_ts_ms);
        historyCache.clear();
        if (isAtLiveEdge(tStart, tEnd, serverNow())) {
          attachLiveWithHandoff();
        } else {
          scheduleHistoryFetch();
        }
      } catch (_) {}
    });

    eventSource.onerror = () => {
      if (liveEnabled) setLiveState("RECONNECTING");
    };
  }

  function attachLiveWithHandoff() {
    ensureEventSource();
    handoffPending = true;
    sseBuffer = [];
    if (seriesAbortCtrl) seriesAbortCtrl.abort();
    const ctrl = new AbortController();
    seriesAbortCtrl = ctrl;
    const now = serverNow();
    const span = Math.min(LIVE_EDGE_MAX_SPAN_MS, Math.max(MIN_SPAN_MS, tEnd - tStart));
    tEnd = now;
    tStart = now - span;
    syncZoomControls();

    const url = `/api/series?from=${Math.floor(tStart)}&to=${Math.floor(tEnd)}&bucket=auto&dim=ALL&max_points=300`;
    fetch(url, { cache: "no-store", signal: ctrl.signal })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (ctrl !== seriesAbortCtrl) return;
        if (!data) {
          handoffPending = false;
          return;
        }
        syncClock(data.server_ts_ms);
        applySeriesOverlayMeta(data);
        activeResolution = data.resolution || "1s";
        const wm = Number(data.watermark_seq_id || 0);
        watermarkSeqId = Math.max(watermarkSeqId, wm);
        updateWatermarkDisplay();
        replaceRingFromPoints(data.points || []);

        // Gapless handoff: drop buffered SSE ticks <= watermark_seq_id, apply > watermark_seq_id
        for (const item of sseBuffer) {
          if (item.seq_id > watermarkSeqId) {
            watermarkSeqId = item.seq_id;
            foldTickIntoRing(item.event);
            prependTickerRow(item.event);
          }
        }
        sseBuffer = [];
        handoffPending = false;
        unseenLiveCount = 0;
        updateWatermarkDisplay();
        updateJumpBadge();
        if (isAtLiveEdge(tStart, tEnd, serverNow())) {
          setLiveState("LIVE_ATTACHED");
        }
        syncZoomControls();
        scheduleRender();
      })
      .catch(err => {
        if (ctrl !== seriesAbortCtrl) return;
        handoffPending = false;
        if (!err || err.name !== "AbortError") setLiveState("RECONNECTING");
      });
  }

  function fetchHistorySeries() {
    if (seriesAbortCtrl) {
      seriesAbortCtrl.abort();
      seriesAbortCtrl = null;
    }
    const span = tEnd - tStart;
    const quantStep = Math.max(1000, Math.round(span / 40));
    const qFrom = Math.floor(tStart / quantStep) * quantStep;
    const qTo = Math.ceil(tEnd / quantStep) * quantStep;
    const cacheKey = `${quantStep}:${qFrom}:${qTo}`;
    const cached = lruGet(cacheKey);
    if (cached) {
      applySeriesOverlayMeta(cached);
      historyPoints = cached.points || [];
      activeResolution = cached.resolution || "auto";
      syncZoomControls();
      scheduleRender();
      return;
    }
    const ctrl = new AbortController();
    seriesAbortCtrl = ctrl;
    const url = `/api/series?from=${Math.floor(tStart)}&to=${Math.floor(tEnd)}&bucket=auto&dim=ALL&max_points=300`;
    fetch(url, { cache: "no-store", signal: ctrl.signal })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (ctrl !== seriesAbortCtrl || !data) return;
        syncClock(data.server_ts_ms);
        applySeriesOverlayMeta(data);
        activeResolution = data.resolution || "auto";
        historyPoints = data.points || [];
        lruSet(cacheKey, data);
        syncZoomControls();
        scheduleRender();
      })
      .catch(() => {});
  }

  function scheduleHistoryFetch() {
    clearTimeout(seriesDebounceTimer);
    seriesDebounceTimer = setTimeout(fetchHistorySeries, SERIES_DEBOUNCE_MS);
  }

  function onDomainChanged(nextStart, nextEnd) {
    const [s, e] = clampDomain(nextStart, nextEnd);
    tStart = s;
    tEnd = e;
    syncZoomControls();
    const atEdge = isAtLiveEdge(tStart, tEnd, serverNow());
    if (atEdge) {
      if (liveState !== "LIVE_ATTACHED") {
        attachLiveWithHandoff();
      } else {
        scheduleRender();
      }
    } else {
      handoffPending = false;
      sseBuffer = [];
      if (seriesAbortCtrl) {
        seriesAbortCtrl.abort();
        seriesAbortCtrl = null;
      }
      if (liveState !== "HISTORICAL_DETACHED") {
        setLiveState("HISTORICAL_DETACHED");
        updateJumpBadge();
      }
      scheduleHistoryFetch();
      scheduleRender();
    }
  }

  function jumpToLive(spanMs) {
    const span = Math.max(MIN_SPAN_MS, Math.min(LIVE_EDGE_MAX_SPAN_MS, spanMs || 60000));
    const now = serverNow();
    tEnd = now;
    tStart = now - span;
    unseenLiveCount = 0;
    updateJumpBadge();
    attachLiveWithHandoff();
  }

  function bootstrapLiveSession() {
    if (liveBootstrapped) return;
    liveBootstrapped = true;
    fetch("/api/snapshot", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (!data) return;
        syncClock(data.server_ts_ms);
        if (data.scenario) updateScenarioDisplay(data.scenario);
        if (typeof data.watermark_seq_id === "number") {
          watermarkSeqId = Math.max(watermarkSeqId, data.watermark_seq_id);
          updateWatermarkDisplay();
        }
        if (data.snapshot) applyPortfolioSnapshot(data.snapshot);
        if (Array.isArray(data.alerts)) {
          data.alerts.slice().reverse().forEach(addAlertCase);
        }
        if (Array.isArray(data.bpmn_trace)) {
          data.bpmn_trace.slice().reverse().forEach(applyBpmnState);
        }
        if (typeof data.active_wave_until_ms === "number") {
          activeWaveUntilMs = data.active_wave_until_ms;
        }
        if (data.fraud_surge) applyFraudSurge(data.fraud_surge);
        syncWaveControls();
        if (Array.isArray(data.recent_fraud)) {
          data.recent_fraud.slice().reverse().forEach(addFraudFeedRow);
          updateTickerFilterCounts();
          renderTickerDom();
        }
      })
      .catch(() => {})
      .finally(() => {
        jumpToLive(60000);
      });
  }

  function bindLiveInteractions() {
    // Preset pills
    document.querySelectorAll("#livePresetGroup .preset-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const span = Number(btn.dataset.livePreset || 60000);
        const now = serverNow();
        if (btn.dataset.liveEdge) {
          jumpToLive(span);
        } else {
          onDomainChanged(now - span, now);
        }
      });
    });

    // Log-scale zoom slider
    const slider = $("liveZoomSlider");
    if (slider) {
      slider.addEventListener("input", () => {
        const newSpan = sliderToSpan(slider.value);
        const anchorEnd = isAtLiveEdge(tStart, tEnd, serverNow()) ? serverNow() : tEnd;
        onDomainChanged(anchorEnd - newSpan, anchorEnd);
      });
    }

    // Jump to Live button
    const jumpBtn = $("jumpToLiveBtn");
    if (jumpBtn) jumpBtn.addEventListener("click", () => jumpToLive(60000));

    // Canvas wheel zoom, drag pan, 2-finger pointer pinch, hover tooltip
    const canvas = $("liveCanvas");
    const tip = $("liveTip");
    if (canvas) {
      const padL = 56, padR = 16;

      canvas.addEventListener("wheel", e => {
        e.preventDefault();
        const rect = canvas.getBoundingClientRect();
        const plotW = Math.max(40, rect.width - padL - padR);
        const u = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / plotW));
        const span = tEnd - tStart;
        const tAnchor = tStart + u * span;
        const k = Math.exp(e.deltaY * 0.0015);
        const newSpan = Math.max(MIN_SPAN_MS, Math.min(MAX_SPAN_MS, span * k));
        onDomainChanged(tAnchor - u * newSpan, tAnchor + (1 - u) * newSpan);
      }, { passive: false });

      const activePointers = new Map();
      let dragStartX = 0, dragStartT0 = 0, dragStartT1 = 0;
      let pinchStartDist = 0, pinchStartSpan = 0, pinchAnchorT = 0, pinchAnchorU = 0.5;

      canvas.addEventListener("pointerdown", e => {
        canvas.setPointerCapture(e.pointerId);
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (activePointers.size === 1) {
          canvas.classList.add("dragging");
          dragStartX = e.clientX;
          dragStartT0 = tStart;
          dragStartT1 = tEnd;
        } else if (activePointers.size === 2) {
          const pts = Array.from(activePointers.values());
          pinchStartDist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
          pinchStartSpan = tEnd - tStart;
          const rect = canvas.getBoundingClientRect();
          const plotW = Math.max(40, rect.width - padL - padR);
          const midX = (pts[0].x + pts[1].x) / 2;
          pinchAnchorU = Math.max(0, Math.min(1, (midX - rect.left - padL) / plotW));
          pinchAnchorT = tStart + pinchAnchorU * pinchStartSpan;
        }
      });

      canvas.addEventListener("pointermove", e => {
        if (activePointers.has(e.pointerId)) {
          activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
          const rect = canvas.getBoundingClientRect();
          const plotW = Math.max(40, rect.width - padL - padR);
          if (activePointers.size === 2 && pinchStartDist > 0) {
            const pts = Array.from(activePointers.values());
            const dist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
            const newSpan = Math.max(MIN_SPAN_MS, Math.min(MAX_SPAN_MS, pinchStartSpan * (pinchStartDist / dist)));
            onDomainChanged(pinchAnchorT - pinchAnchorU * newSpan, pinchAnchorT + (1 - pinchAnchorU) * newSpan);
            return;
          }
          if (activePointers.size === 1) {
            const dx = e.clientX - dragStartX;
            const dt = -(dx / plotW) * (dragStartT1 - dragStartT0);
            onDomainChanged(dragStartT0 + dt, dragStartT1 + dt);
            return;
          }
        }
        // Hover tooltip
        if (!tip) return;
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        let bestFraud = null, bestFDx = 14;
        for (const fm of plottedFraudMarkers) {
          const d = Math.hypot(fm.x - mx, fm.y - my);
          if (d < bestFDx) { bestFDx = d; bestFraud = fm; }
        }
        let best = null, bestDx = 18;
        for (const bar of plottedBars) {
          const dx = Math.abs(bar.x - mx);
          if (dx < bestDx) { bestDx = dx; best = bar; }
        }
        if (!best && !bestFraud) {
          tip.style.display = "none";
          return;
        }
        tip.textContent = "";
        if (best) {
          const p = best.p;
          const h1 = document.createElement("div");
          h1.className = "mono";
          h1.style.color = "var(--accent)";
          h1.style.fontWeight = "700";
          h1.textContent = `${fmtAxisTime(p.t, tEnd - tStart)} (${activeResolution})`;
          const h2 = document.createElement("div");
          h2.textContent = `Txns: ${p.n} · Spend: ${fmtChf(p.spend)}`;
          const h3 = document.createElement("div");
          h3.style.color = "var(--muted)";
          h3.textContent = `FX: ${p.fx} · Stress: ${p.stress} · Rev: ${fmtChf(p.rev)}`;
          tip.appendChild(h1);
          tip.appendChild(h2);
          tip.appendChild(h3);
          if (Number(p.fraud_count || 0) > 0) {
            const hf = document.createElement("div");
            hf.style.color = "#f87171";
            hf.style.fontWeight = "700";
            hf.style.marginTop = "3px";
            const frPct = p.n > 0 ? ((p.fraud_count / p.n) * 100).toFixed(1) + "%" : "0%";
            hf.textContent = `Fraud: ${p.fraud_count} (${frPct}) · ${fmtChf(p.fraud_chf || 0)}`;
            tip.appendChild(hf);
          }
          const nearAlert = alertMarkers.find(m => Math.abs(m.t - p.t) <= Math.max(2000, (tEnd - tStart) * 0.02));
          if (nearAlert) {
            const h4 = document.createElement("div");
            h4.style.color = "var(--danger)";
            h4.style.marginTop = "4px";
            h4.textContent = `Alert: ${nearAlert.alert_type} (${nearAlert.severity}) · ${nearAlert.account_id}`;
            tip.appendChild(h4);
          }
          if (!bestFraud) {
            const nearFm = plottedFraudMarkers.find(fm => Math.abs(fm.m.t - p.t) <= Math.max(2000, (tEnd - tStart) * 0.02));
            if (nearFm) bestFraud = nearFm;
          }
        }
        if (bestFraud) {
          const fm = bestFraud.m;
          const fHead = document.createElement("div");
          fHead.style.color = "#f87171";
          fHead.style.fontWeight = "700";
          fHead.style.marginTop = best ? "4px" : "0";
          const sigTxt = fm.fraud_signatures.length
            ? fm.fraud_signatures.map(s => `${fraudSigLabel(s)} (${s})`).join(", ")
            : "Fraud Suspect";
          fHead.textContent = `Fraud Signature: ${sigTxt}`;
          const fMeta = document.createElement("div");
          fMeta.className = "mono";
          fMeta.textContent = `${fm.account_id} · score ${fm.fraud_score.toFixed(2)}` +
            (fm.amount_chf > 0 ? ` · ${fmtChf(fm.amount_chf)}` : "");
          tip.appendChild(fHead);
          tip.appendChild(fMeta);
          if (fm.drivers && fm.drivers.length) {
            const fDrv = document.createElement("div");
            fDrv.style.color = "var(--muted)";
            fDrv.textContent = "Drivers: " + fm.drivers.join(" · ");
            tip.appendChild(fDrv);
          }
        }
        tip.style.display = "block";
        const tipW = tip.offsetWidth || 250;
        const tipH = tip.offsetHeight || 90;
        tip.style.left = Math.min(rect.width - tipW - 8, Math.max(8, mx + 14)) + "px";
        tip.style.top = Math.min(rect.height - tipH - 8, Math.max(8, my - 24)) + "px";
      });

      const releasePointer = e => {
        activePointers.delete(e.pointerId);
        if (activePointers.size === 0) canvas.classList.remove("dragging");
      };
      canvas.addEventListener("pointerup", releasePointer);
      canvas.addEventListener("pointercancel", releasePointer);
      canvas.addEventListener("mouseleave", () => { if (tip) tip.style.display = "none"; });
    }

    // Ticker filter pills (All | Stress | Fraud) + Banner one-click filter
    document.querySelectorAll("#liveTickerFilters .ticker-filter-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        setTickerFilter(btn.dataset.tickerFilter || "all");
      });
    });

    const surgeFilterBtn = $("fraudSurgeFilterBtn");
    if (surgeFilterBtn) {
      surgeFilterBtn.addEventListener("click", () => {
        setTickerFilter("fraud");
        if (typeof setTab === "function") setTab("live", { fromUser: true });
        const card = $("liveTickerCard");
        if (card && typeof card.scrollIntoView === "function") {
          card.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
    }

    // Ticker pause on hover
    const tickerEl = $("liveTickerList");
    const pauseBadge = $("liveTickerPauseBadge");
    if (tickerEl) {
      tickerEl.addEventListener("mouseenter", () => {
        tickerHoverPaused = true;
        if (pauseBadge) pauseBadge.style.display = "inline-block";
      });
      tickerEl.addEventListener("mouseleave", () => {
        tickerHoverPaused = false;
        if (pauseBadge) pauseBadge.style.display = "none";
        renderTickerDom();
      });
    }

    // Presenter controls (sessionStorage ONLY — never persistent storage or URL params)
    const lockBtn = $("liveLockBtn");
    const bar = $("presenterBar");
    const tokInput = $("liveAdminToken");
    const statusEl = $("liveControlStatus");

    const setCtrlStatus = (msg, isErr) => {
      if (!statusEl) return;
      statusEl.textContent = msg;
      statusEl.style.color = isErr ? "var(--danger)" : "var(--ok)";
      if (ctrlStatusTimer) clearTimeout(ctrlStatusTimer);
      if (msg) {
        ctrlStatusTimer = setTimeout(() => {
          if (statusEl && statusEl.textContent === msg) statusEl.textContent = "";
        }, 8000);
      }
    };

    const getAdminToken = () => {
      try { return sessionStorage.getItem(ADMIN_TOKEN_KEY) || ""; } catch (_) { return ""; }
    };

    if (lockBtn && bar) {
      lockBtn.addEventListener("click", () => {
        const nextHidden = !bar.hidden;
        bar.hidden = nextHidden;
        lockBtn.setAttribute("aria-expanded", String(!nextHidden));
        if (!nextHidden && tokInput && getAdminToken()) {
          tokInput.value = getAdminToken();
        }
        syncWaveControls();
      });
    }

    const saveBtn = $("liveSaveTokenBtn");
    if (saveBtn && tokInput) {
      saveBtn.addEventListener("click", () => {
        const v = tokInput.value.trim();
        if (!v) { setCtrlStatus("Enter admin token first", true); return; }
        try { sessionStorage.setItem(ADMIN_TOKEN_KEY, v); } catch (_) {}
        setCtrlStatus("Unlocked (sessionStorage)", false);
        syncWaveControls();
      });
    }

    const clearBtn = $("liveClearTokenBtn");
    if (clearBtn && tokInput) {
      clearBtn.addEventListener("click", () => {
        tokInput.value = "";
        try { sessionStorage.removeItem(ADMIN_TOKEN_KEY); } catch (_) {}
        setCtrlStatus("Locked (token cleared)", false);
        syncWaveControls();
      });
    }

    // Auth session, User Profile, Simulation Speedup, Daily Clearing, Tasks & Process Inspector
    let currentUserProfile = null;
    let currentTaskFilter = "all";
    let cachedInspectorInstances = [];
    let currentInspStatus = "ALL";

    const TXN_TYPE_LABELS = {
      "1010": "Debit Interest", "1020": "Credit Interest", "1030": "Retail Purchase",
      "1040": "Gambling", "1050": "Gaming Credit", "1060": "Late Fee", "1070": "Annual Fee",
      "1080": "Payment", "1090": "Payment Reversal", "1140": "ATM Cash", "1160": "TWINT",
    };
    const PROC_LABELS = {
      "clearingExceptionReview": "Clearing Exception Review",
      "portfolioMonitor": "Portfolio Monitor",
    };
    const fmtChfSwiss = (n) => {
      const val = Number(n || 0);
      const parts = val.toFixed(2).split(".");
      parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, "'");
      return `CHF ${parts[0]}.${parts[1]}`;
    };
    const fmtIsoUtc = (iso) => {
      if (!iso) return "—";
      try {
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) return String(iso);
        return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
      } catch (_) { return String(iso); }
    };
    const fmtAge = (iso) => {
      if (!iso) return "";
      const ms = Date.now() - new Date(iso).getTime();
      if (!Number.isFinite(ms) || ms < 0) return "just now";
      const s = Math.floor(ms / 1000);
      if (s < 60) return `${s}s ago`;
      const m = Math.floor(s / 60);
      if (m < 60) return `${m}m ago`;
      const h = Math.floor(m / 60);
      if (h < 24) return `${h}h ${m % 60}m ago`;
      return `${Math.floor(h / 24)}d ago`;
    };
    const fmtDurationMs = (ms) => {
      if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
      const v = Number(ms);
      if (v < 1000) return `${Math.round(v)} ms`;
      if (v < 60000) return `${(v / 1000).toFixed(1)} s`;
      return `${(v / 60000).toFixed(1)} m`;
    };
    const makeAcctLink = (acctId) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "acct-link-btn";
      b.textContent = String(acctId || "—");
      b.title = "Open account in Customer Lookup";
      b.addEventListener("click", () => {
        if (typeof window.applyFilter === "function") {
          window.applyFilter({ q: String(acctId || "") }, { jumpToCustomers: true });
        } else {
          setTab("customers", { updateUrl: true, fromUser: true });
        }
      });
      return b;
    };

    const buildAuthHeaders = () => {
      const headers = { "Content-Type": "application/json" };
      const tok = getAdminToken() || (tokInput ? tokInput.value.trim() : "");
      if (tok) headers["X-Admin-Token"] = tok;
      return headers;
    };

    const hasPresenterAuth = () => {
      if (currentAuthUser && currentAuthUser.can_present) return true;
      return Boolean(getAdminToken() || (tokInput ? tokInput.value.trim() : ""));
    };

    const syncAuthUi = () => {
      const signedIn = Boolean(currentAuthUser);
      const canPresent = Boolean(currentAuthUser && currentAuthUser.can_present);
      const btn = $("authUserBtn");
      const legacyWrap = $("liveLegacyTokenWrap");
      const tickerHeading = $("liveTickerHeading");
      if (btn) {
        btn.hidden = false;
        const nameLbl = (currentUserProfile && currentUserProfile.display_name) || (currentAuthUser && currentAuthUser.username) || "";
        btn.textContent = signedIn ? `${nameLbl} · ${currentAuthUser.role}` : "Sign In";
      }
      if (tickerHeading) {
        tickerHeading.textContent = signedIn
          ? "Live Transaction Ticker & Active Alerts"
          : "Live Transaction Ticker";
      }
      if (legacyWrap) {
        // Hide legacy token clutter once signed in via session cookie
        legacyWrap.hidden = signedIn;
      }
      // Tasks tab, Process Inspector tab, and all operator findings remain hidden until signed in
      const tasksTab = $("tab-tasks");
      const inspTab = $("tab-inspector");
      if (tasksTab) tasksTab.hidden = !signedIn;
      if (inspTab) inspTab.hidden = !signedIn;
      document.querySelectorAll("[data-auth-required='1']").forEach(el => {
        el.hidden = !signedIn;
      });
      if (lockBtn) lockBtn.hidden = !canPresent;
      if (bar && !canPresent) {
        bar.hidden = true;
        if (lockBtn) lockBtn.setAttribute("aria-expanded", "false");
      }
      const banner = $("fraudSurgeBanner");
      const tabBadge = $("liveTabSurgeBadge");
      if (!signedIn) {
        if (banner) banner.hidden = true;
        if (tabBadge) tabBadge.hidden = true;
        if ($("tasksListContainer")) $("tasksListContainer").textContent = "";
        if ($("inspectorInstancesBody")) $("inspectorInstancesBody").textContent = "";
        if ($("inspectorDetailWrap")) $("inspectorDetailWrap").hidden = true;
        const activePanel = document.querySelector(".tab-panel.active");
        if (activePanel && (activePanel.id === "panel-tasks" || activePanel.id === "panel-inspector")) {
          setTab("live", { updateUrl: true, replaceUrl: true });
        }
      } else {
        if (latestFraudSurge) applyFraudSurge(latestFraudSurge);
      }
      scheduleRender();
    };

    const openAuthModal = () => {
      const bd = $("authModalBackdrop");
      const title = $("authModalTitle");
      const loginView = $("authLoginView");
      const profView = $("authProfileView");
      if (!bd) return;
      bd.hidden = false;
      if (currentAuthUser) {
        if (title) title.textContent = "User Profile";
        if (loginView) loginView.hidden = true;
        if (profView) profView.hidden = false;
        if ($("profUsernameLbl")) $("profUsernameLbl").textContent = currentAuthUser.username;
        if ($("profRoleBadge")) $("profRoleBadge").textContent = currentAuthUser.role;
        if ($("profSourceLbl")) $("profSourceLbl").textContent = `via ${currentAuthUser.source || "process-inspector"}`;
        const p = currentUserProfile || {};
        if ($("profDisplayName")) $("profDisplayName").value = p.display_name || currentAuthUser.username;
        if ($("profEmail")) $("profEmail").value = p.email || "";
        if ($("profTheme")) $("profTheme").value = p.theme || "dark";
        if ($("profSpeedup")) $("profSpeedup").value = String(p.default_speedup || 1);
        if ($("profNotes")) $("profNotes").value = p.notes || "";
      } else {
        if (title) title.textContent = "Sign In — Swiss Card Intelligence";
        if (loginView) loginView.hidden = false;
        if (profView) profView.hidden = true;
        if ($("authLoginError")) $("authLoginError").textContent = "";
      }
    };

    const closeAuthModal = () => {
      const bd = $("authModalBackdrop");
      if (bd) bd.hidden = true;
    };

    const renderInspectorBpmnDiagram = (dg, det) => {
      const box = $("inspectorDetailDiagram");
      const canvas = $("inspectorDetailDiagramCanvas");
      if (!box || !canvas) return;
      canvas.textContent = "";
      const xmlText = dg && typeof dg === "object" ? String(dg.xml || "") : String(dg || "");
      if (!xmlText || !xmlText.includes("BPMNDiagram")) {
        box.hidden = true;
        return;
      }
      const doc = new DOMParser().parseFromString(xmlText, "application/xml");
      if (doc.getElementsByTagName("parsererror").length) {
        box.hidden = true;
        return;
      }
      const byLocal = (root, name) => Array.from(root.getElementsByTagName("*")).filter(el => el.localName === name);
      const nodes = {};
      ["startEvent", "endEvent", "serviceTask", "userTask", "exclusiveGateway"].forEach(kind => {
        byLocal(doc, kind).forEach(el => {
          const id = el.getAttribute("id");
          if (id) nodes[id] = { kind, name: el.getAttribute("name") || id };
        });
      });
      const flowNames = {};
      byLocal(doc, "sequenceFlow").forEach(el => {
        const id = el.getAttribute("id");
        if (id) flowNames[id] = el.getAttribute("name") || "";
      });
      const completedIds = new Set(Array.isArray(dg && dg.completedActivityIds) ? dg.completedActivityIds : []);
      const activeIds = new Set(Array.isArray(dg && dg.activeActivityIds) ? dg.activeActivityIds : []);
      const failedIds = new Set(Array.isArray(dg && dg.deadLetterActivityIds) ? dg.deadLetterActivityIds : []);
      const curActs = Array.isArray(det && det.currentActivities) ? det.currentActivities : [];
      curActs.forEach(a => {
        const aid = a && (a.activityId || a.activity_id || a.id);
        if (aid) activeIds.add(aid);
      });
      const acts = Array.isArray(det && det.activities) ? det.activities : [];
      acts.forEach(a => {
        const aid = a && (a.activityId || a.activity_id || a.id);
        if (!aid) return;
        if (a.endTime || a.end_time) completedIds.add(aid);
        else activeIds.add(aid);
      });
      if (det && det.currentActivityId) activeIds.add(det.currentActivityId);

      const shapes = [];
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      const trackPt = (x, y) => {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      };
      byLocal(doc, "BPMNShape").forEach(sh => {
        const ref = sh.getAttribute("bpmnElement");
        const b = byLocal(sh, "Bounds")[0];
        if (!ref || !b || !nodes[ref]) return;
        const x = Number(b.getAttribute("x") || 0);
        const y = Number(b.getAttribute("y") || 0);
        const w = Number(b.getAttribute("width") || 100);
        const h = Number(b.getAttribute("height") || 60);
        trackPt(x, y);
        trackPt(x + w, y + h + 22);
        shapes.push({ ref, node: nodes[ref], x, y, w, h });
      });
      if (!shapes.length) {
        box.hidden = true;
        return;
      }
      const edges = [];
      byLocal(doc, "BPMNEdge").forEach(ed => {
        const ref = ed.getAttribute("bpmnElement") || "";
        const pts = byLocal(ed, "waypoint").map(wp => [Number(wp.getAttribute("x") || 0), Number(wp.getAttribute("y") || 0)]);
        pts.forEach(([x, y]) => trackPt(x, y));
        const lblEl = byLocal(ed, "BPMNLabel")[0];
        const lb = lblEl ? byLocal(lblEl, "Bounds")[0] : null;
        const labelPos = lb ? { x: Number(lb.getAttribute("x") || 0), y: Number(lb.getAttribute("y") || 0) } : null;
        if (pts.length >= 2) edges.push({ ref, name: flowNames[ref] || "", pts, labelPos });
      });

      const existingSvg = document.querySelector("svg");
      const SVG_NS = existingSvg ? existingSvg.namespaceURI : ["http:", "", "www.w3.org", "2000", "svg"].join("/");
      const elSvg = (tag, attrs) => {
        const n = document.createElementNS(SVG_NS, tag);
        Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
        return n;
      };
      const pad = 28;
      const vbX = Math.floor(minX - pad);
      const vbY = Math.floor(minY - pad);
      const vbW = Math.ceil(maxX - minX + pad * 2);
      const vbH = Math.ceil(maxY - minY + pad * 2);
      const svg = elSvg("svg", {
        class: "inspector-diagram-svg",
        viewBox: `${vbX} ${vbY} ${vbW} ${vbH}`,
        role: "img",
        "aria-label": "BPMN 2.0 Process Model"
      });
      const defs = elSvg("defs");
      const marker = elSvg("marker", { id: "inspBpmnArrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "6", markerHeight: "6", orient: "auto-start-reverse" });
      marker.appendChild(elSvg("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "#94a3b8" }));
      defs.appendChild(marker);
      svg.appendChild(defs);

      edges.forEach(ed => {
        svg.appendChild(elSvg("polyline", {
          points: ed.pts.map(p => `${p[0]},${p[1]}`).join(" "),
          fill: "none",
          stroke: "#94a3b8",
          "stroke-width": "1.8",
          "marker-end": "url(#inspBpmnArrow)"
        }));
        if (ed.name) {
          const lx = ed.labelPos ? ed.labelPos.x : ed.pts[1][0];
          const ly = ed.labelPos ? ed.labelPos.y + 10 : ed.pts[1][1] - 6;
          const lt = elSvg("text", { x: lx, y: ly, fill: "#94a3b8", "font-size": "11", "font-weight": "600" });
          lt.textContent = ed.name;
          svg.appendChild(lt);
        }
      });

      const wrapText = (text, maxChars) => {
        const words = String(text || "").split(/\s+/);
        const lines = [];
        let cur = "";
        words.forEach(w => {
          if ((cur + " " + w).trim().length > maxChars && cur) {
            lines.push(cur);
            cur = w;
          } else {
            cur = (cur + " " + w).trim();
          }
        });
        if (cur) lines.push(cur);
        return lines.slice(0, 3);
      };

      shapes.forEach(s => {
        const isFailed = failedIds.has(s.ref);
        const isActive = !isFailed && activeIds.has(s.ref);
        const isDone = !isFailed && !isActive && completedIds.has(s.ref);
        const stroke = isFailed ? "#dc2626" : isActive ? "#f59e0b" : isDone ? "#16a34a" : "#64748b";
        const fill = isFailed
          ? "rgba(220,38,38,0.18)"
          : isActive
            ? "rgba(245,158,11,0.18)"
            : isDone
              ? "rgba(22,163,74,0.16)"
              : "rgba(148,163,184,0.10)";
        const cx = s.x + s.w / 2;
        const cy = s.y + s.h / 2;
        const g = elSvg("g", { "data-bpmn-id": s.ref });
        if (s.node.kind === "startEvent" || s.node.kind === "endEvent") {
          g.appendChild(elSvg("circle", {
            cx, cy, r: Math.min(s.w, s.h) / 2,
            fill, stroke,
            "stroke-width": s.node.kind === "endEvent" ? "3.4" : "2"
          }));
          const t = elSvg("text", { x: cx, y: s.y + s.h + 15, "text-anchor": "middle", fill: "currentColor", "font-size": "10.5", "font-weight": "600" });
          t.textContent = s.node.name;
          g.appendChild(t);
        } else if (s.node.kind === "exclusiveGateway") {
          const pts = `${cx},${s.y} ${s.x + s.w},${cy} ${cx},${s.y + s.h} ${s.x},${cy}`;
          g.appendChild(elSvg("polygon", { points: pts, fill, stroke, "stroke-width": "2" }));
          const xTxt = elSvg("text", { x: cx, y: cy + 5, "text-anchor": "middle", fill: stroke, "font-size": "16", "font-weight": "800" });
          xTxt.textContent = "×";
          g.appendChild(xTxt);
          const lbl = elSvg("text", { x: cx, y: s.y - 8, "text-anchor": "middle", fill: "currentColor", "font-size": "10.5", "font-weight": "600" });
          lbl.textContent = s.node.name;
          g.appendChild(lbl);
        } else {
          g.appendChild(elSvg("rect", {
            x: s.x, y: s.y, width: s.w, height: s.h, rx: "9",
            fill, stroke, "stroke-width": isActive ? "2.6" : "2"
          }));
          const badge = elSvg("text", { x: s.x + 8, y: s.y + 15, fill: stroke, "font-size": "9", "font-weight": "800" });
          badge.textContent = s.node.kind === "userTask" ? "USER TASK" : "SERVICE";
          g.appendChild(badge);
          const lines = wrapText(s.node.name, Math.max(12, Math.floor(s.w / 7.5)));
          const startY = cy + 4 - ((lines.length - 1) * 7);
          lines.forEach((ln, idx) => {
            const t = elSvg("text", { x: cx, y: startY + idx * 14, "text-anchor": "middle", fill: "currentColor", "font-size": "11.5", "font-weight": "700" });
            t.textContent = ln;
            g.appendChild(t);
          });
        }
        svg.appendChild(g);
      });

      canvas.appendChild(svg);
      box.hidden = false;
    };

    const openInspectorDetail = (engId, instId) => {
      if (!currentAuthUser) return;
      setTab("inspector", { updateUrl: true, fromUser: true });
      fetch(`/api/inspector/instances/${encodeURIComponent(engId)}/${encodeURIComponent(instId)}`, {
        credentials: "same-origin",
        cache: "no-store"
      })
        .then(r => (r.ok ? r.json() : null))
        .then(d => {
          if (!d) return;
          const wrap = $("inspectorDetailWrap");
          const box = $("inspectorDetailBox");
          const ttl = $("inspectorDetailTitle");
          const metaEl = $("inspectorDetailMeta");
          const varsEl = $("inspectorDetailVars");
          const det = d.detail || d;
          if (wrap) wrap.hidden = false;
          const pKey = det.definitionKey || det.processDefinitionKey || "";
          const diagUrl = `/api/inspector/instances/${encodeURIComponent(engId)}/${encodeURIComponent(instId)}/diagram${pKey ? `?process_key=${encodeURIComponent(pKey)}` : ""}`;
          fetch(diagUrl, { credentials: "same-origin", cache: "no-store" })
            .then(r => (r.ok ? r.json() : null))
            .then(dg => renderInspectorBpmnDiagram(dg, det))
            .catch(() => renderInspectorBpmnDiagram(null, det));
          if (ttl) {
            const pName = det.definitionName || PROC_LABELS[det.definitionKey] || det.definitionKey || "Process Instance";
            ttl.textContent = `${pName} · ${instId}`;
          }
          const openTaskShortcut = $("inspectorOpenTaskBtn");
          if (openTaskShortcut) {
            const isActive = (det.status || (det.endTime ? "COMPLETED" : "ACTIVE")) === "ACTIVE";
            openTaskShortcut.hidden = !isActive;
          }
          if (metaEl) {
            metaEl.textContent = "";
            const stVal = det.status || (det.endTime ? "COMPLETED" : "ACTIVE");
            const metaPairs = [
              ["Status", stVal],
              ["Engine", det.engineId || engId],
              ["Version", det.definitionVersion ? `v${det.definitionVersion}` : "—"],
              ["Started", fmtIsoUtc(det.startTime)],
              ["Ended", det.endTime ? fmtIsoUtc(det.endTime) : "Running"],
              ["Duration", fmtDurationMs(det.durationMs ?? det.durationInMillis)],
            ];
            metaPairs.forEach(([k, v]) => {
              const item = document.createElement("div");
              item.className = "inspector-meta-item";
              const ke = document.createElement("div");
              ke.className = "k";
              ke.textContent = k;
              const ve = document.createElement("div");
              ve.className = "v";
              ve.textContent = String(v);
              item.appendChild(ke);
              item.appendChild(ve);
              metaEl.appendChild(item);
            });
          }
          if (varsEl) {
            varsEl.textContent = "";
            const rawVars = det.variables || [];
            const rows = Array.isArray(rawVars)
              ? rawVars.filter(v => v && v.name && !["apiBaseUrl", "internalToken"].includes(v.name))
              : Object.entries(rawVars)
                  .filter(([k]) => !["apiBaseUrl", "internalToken"].includes(k))
                  .map(([name, value]) => ({ name, value }));
            if (rows.length) {
              const lbl = document.createElement("div");
              lbl.className = "hint";
              lbl.style.marginBottom = "4px";
              lbl.textContent = "Process Variables";
              varsEl.appendChild(lbl);
              const tbl = document.createElement("table");
              tbl.className = "exc-table";
              const thead = document.createElement("thead");
              const thr = document.createElement("tr");
              ["Variable", "Value"].forEach(h => {
                const th = document.createElement("th");
                th.textContent = h;
                thr.appendChild(th);
              });
              thead.appendChild(thr);
              tbl.appendChild(thead);
              const tb = document.createElement("tbody");
              rows.slice(0, 20).forEach(v => {
                const tr = document.createElement("tr");
                const td1 = document.createElement("td");
                td1.className = "mono";
                td1.textContent = String(v.name);
                const td2 = document.createElement("td");
                td2.className = "mono";
                const rawVal = v.value;
                td2.textContent = typeof rawVal === "object" && rawVal !== null
                  ? JSON.stringify(rawVal).slice(0, 180)
                  : String(rawVal ?? "—");
                tr.appendChild(td1);
                tr.appendChild(td2);
                tb.appendChild(tr);
              });
              tbl.appendChild(tb);
              varsEl.appendChild(tbl);
            }
          }
          if (box) box.textContent = JSON.stringify(d, null, 2);
        })
        .catch(() => {});
    };

    const refreshAuthMe = () => {
      fetch("/api/auth/me", { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (data && data.authenticated && data.user) {
            currentAuthUser = data.user;
            currentUserProfile = data.profile || null;
            if (currentUserProfile && currentUserProfile.theme) {
              document.documentElement.setAttribute("data-theme", currentUserProfile.theme);
            }
          } else {
            currentAuthUser = null;
            currentUserProfile = null;
          }
          syncAuthUi();
          if (currentAuthUser) {
            refreshClearingStatus();
            refreshTasks();
            refreshInspector();
            const reqTab = window.__requestedInitialTab;
            if (reqTab === "tasks" || reqTab === "inspector") {
              setTab(reqTab, { updateUrl: true, replaceUrl: true });
            }
          }
        })
        .catch(() => {});
    };

    refreshClearingStatus = () => {
      if (!currentAuthUser) return;
      fetch("/api/clearing/status?limit=10", { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (!data) return;
          if ($("clrPendingCount")) $("clrPendingCount").textContent = Number(data.pending_count || 0).toLocaleString("en-CH");
          if ($("clrPendingChf")) $("clrPendingChf").textContent = fmtChfSwiss(data.pending_chf || 0);
          if ($("clrMatchedCount")) $("clrMatchedCount").textContent = Number(data.matched_count || 0).toLocaleString("en-CH");
          if ($("clrUnmatchedCount")) $("clrUnmatchedCount").textContent = Number(data.unmatched_count || 0).toLocaleString("en-CH");
          if ($("clrTotalDbCount")) $("clrTotalDbCount").textContent = Number(data.cleared_total_count || 0).toLocaleString("en-CH");
          if (data.sim) {
            if ($("liveSimClockTag")) $("liveSimClockTag").textContent = `sim: ${data.sim.sim_iso} (${data.sim.speedup}x)`;
            if ($("clearingLastDayTag")) $("clearingLastDayTag").textContent = `last clearing: ${data.sim.last_clearing_date || "—"}`;
            const spSel = $("liveSpeedupSelect");
            if (spSel && document.activeElement !== spSel) spSel.value = String(data.sim.speedup || 1);
          }
          const pendBox = $("clearingPendingList");
          if (pendBox) {
            pendBox.textContent = "";
            const rows = data.recent_pending || [];
            if (!rows.length) {
              const em = document.createElement("div");
              em.className = "live-empty";
              em.textContent = "No pending authorizations right now.";
              pendBox.appendChild(em);
            } else {
              rows.forEach(item => {
                const row = document.createElement("div");
                row.className = "live-feed-row";
                const left = document.createElement("span");
                left.className = "mono";
                left.appendChild(document.createTextNode(`${item.auth_date} · `));
                left.appendChild(makeAcctLink(item.account_id));
                left.appendChild(document.createTextNode(` · auth ${item.authorization_code}`));
                const right = document.createElement("span");
                const lbl = item.merchant_name || (item.mcc ? mccDisplayLabel(item.mcc, "") : "") || TXN_TYPE_LABELS[item.txn_type_code] || item.txn_type_code;
                right.textContent = `${fmtChfSwiss(item.posting_amount)} · ${lbl}`;
                row.appendChild(left);
                row.appendChild(right);
                pendBox.appendChild(row);
              });
            }
          }
          const batchBox = $("clearingBatchList");
          if (batchBox) {
            batchBox.textContent = "";
            const batches = data.recent_batches || [];
            if (!batches.length) {
              const em = document.createElement("div");
              em.className = "live-empty";
              em.textContent = "No daily clearing files processed yet. Set Speedup >= 14400x or click Run Daily Clearing.";
              batchBox.appendChild(em);
            } else {
              batches.forEach(b => {
                const row = document.createElement("div");
                row.className = "live-feed-row";
                const left = document.createElement("span");
                left.className = "mono";
                left.textContent = `${b.clearing_date} · ${b.file_name}`;
                const right = document.createElement("span");
                right.textContent = `${b.matched_count}/${b.total_records} matched · ${b.unmatched_count} exc · ${fmtChfSwiss(b.total_cleared_chf)}`;
                if (Number(b.unmatched_count || 0) > 0) {
                  const jumpBtn = document.createElement("button");
                  jumpBtn.type = "button";
                  jumpBtn.className = "acct-link-btn";
                  jumpBtn.style.marginLeft = "8px";
                  jumpBtn.textContent = "Review Task";
                  jumpBtn.addEventListener("click", () => setTab("tasks", { updateUrl: true, fromUser: true }));
                  right.appendChild(jumpBtn);
                }
                row.appendChild(left);
                row.appendChild(right);
                batchBox.appendChild(row);
              });
            }
          }
        })
        .catch(() => {});
    };

    refreshTasks = () => {
      if (!currentAuthUser) return;
      const qs = currentTaskFilter === "mine" ? "?mine=1" : (currentTaskFilter === "unassigned" ? "?unassigned=1" : "");
      fetch("/api/tasks" + qs, { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (!data) return;
          const tasks = data.tasks || [];
          const badge = $("tasksTabBadge");
          if (badge) {
            badge.textContent = String(tasks.length);
            badge.hidden = tasks.length === 0;
          }
          const box = $("tasksListContainer");
          if (!box) return;
          box.textContent = "";
          if (!tasks.length) {
            const em = document.createElement("div");
            em.className = "live-empty";
            em.textContent = "No open Flowable tasks. Trigger a Fraud Wave or Clearing + Exception to generate human review tasks.";
            box.appendChild(em);
            return;
          }
          tasks.forEach(t => {
            const card = document.createElement("div");
            card.className = "task-card";
            const head = document.createElement("div");
            head.className = "task-card-head";

            const titleWrap = document.createElement("div");
            titleWrap.style.display = "flex";
            titleWrap.style.alignItems = "center";
            titleWrap.style.gap = "8px";
            titleWrap.style.flexWrap = "wrap";
            const title = document.createElement("strong");
            title.textContent = t.name || "Human Task";
            const ageTag = document.createElement("span");
            ageTag.className = "hint";
            ageTag.textContent = t.create_time ? `Opened ${fmtAge(t.create_time)} (${fmtIsoUtc(t.create_time)})` : "";
            titleWrap.appendChild(title);
            if (ageTag.textContent) titleWrap.appendChild(ageTag);

            const metaWrap = document.createElement("div");
            metaWrap.style.display = "flex";
            metaWrap.style.alignItems = "center";
            metaWrap.style.gap = "8px";
            metaWrap.style.flexWrap = "wrap";
            const assignPill = document.createElement("span");
            assignPill.className = `status-pill ${t.assignee ? "is-active" : ""}`;
            assignPill.textContent = t.assignee ? `Assigned: ${t.assignee}` : "Unassigned";
            const procLink = document.createElement("button");
            procLink.type = "button";
            procLink.className = "btn-outline";
            procLink.style.fontSize = "11px";
            procLink.style.padding = "3px 8px";
            procLink.textContent = "Inspect Process ↗";
            procLink.addEventListener("click", () =>
              openInspectorDetail("hackathon-flowable", t.process_instance_id)
            );
            metaWrap.appendChild(assignPill);
            if (t.process_instance_id) metaWrap.appendChild(procLink);

            head.appendChild(titleWrap);
            head.appendChild(metaWrap);
            card.appendChild(head);

            if (t.description) {
              const desc = document.createElement("div");
              desc.className = "hint";
              desc.textContent = t.description;
              card.appendChild(desc);
            }

            const vars = t.variables || {};
            // Structured Clearing Exception Table when exception data is attached
            let excRows = Array.isArray(vars.exceptionRecords) ? vars.exceptionRecords : [];
            if (!excRows.length && vars.exceptionAccountId) {
              excRows = [{
                account_id: vars.exceptionAccountId,
                authorization_code: vars.exceptionAuthCode || "—",
                auth_amount_chf: vars.exceptionAuthAmountChf,
                clearing_amount_chf: vars.exceptionClearingAmountChf,
                variance_chf: vars.exceptionVarianceChf,
                merchant_name: vars.exceptionMerchant || "—",
                reason: vars.exceptionReason || "AMOUNT_VARIANCE",
              }];
            }
            if (excRows.length) {
              const tbl = document.createElement("table");
              tbl.className = "exc-table";
              const thead = document.createElement("thead");
              const hr = document.createElement("tr");
              ["Account", "Auth Code", "Auth CHF", "Clearing CHF", "Variance", "Merchant", "Reason"].forEach(h => {
                const th = document.createElement("th");
                th.textContent = h;
                hr.appendChild(th);
              });
              thead.appendChild(hr);
              tbl.appendChild(thead);
              const tb = document.createElement("tbody");
              excRows.slice(0, 10).forEach(ex => {
                const tr = document.createElement("tr");
                const tdAcct = document.createElement("td");
                tdAcct.appendChild(makeAcctLink(ex.account_id));
                tr.appendChild(tdAcct);
                [
                  ex.authorization_code || "—",
                  ex.auth_amount_chf != null ? fmtChfSwiss(ex.auth_amount_chf) : "—",
                  ex.clearing_amount_chf != null ? fmtChfSwiss(ex.clearing_amount_chf) : "—",
                  ex.variance_chf != null ? `+${fmtChfSwiss(ex.variance_chf)}` : "—",
                  ex.merchant_name || "—",
                  ex.reason || "VARIANCE",
                ].forEach(val => {
                  const td = document.createElement("td");
                  td.className = "mono";
                  td.textContent = String(val);
                  tr.appendChild(td);
                });
                tb.appendChild(tr);
              });
              tbl.appendChild(tb);
              card.appendChild(tbl);
            } else {
              const domainKeys = Object.keys(vars).filter(
                k => vars[k] !== null && vars[k] !== "" && typeof vars[k] !== "object"
                  && !["apiBaseUrl", "internalToken", "driftSpike", "newAlertCount"].includes(k)
              );
              if (domainKeys.length) {
                const vDiv = document.createElement("div");
                vDiv.className = "mono";
                vDiv.style.fontSize = "11.5px";
                vDiv.style.color = "var(--muted)";
                vDiv.textContent = domainKeys.slice(0, 6).map(k => `${k}: ${vars[k]}`).join(" · ");
                card.appendChild(vDiv);
              }
            }

            const actions = document.createElement("div");
            actions.className = "task-actions";
            const decSel = document.createElement("select");
            const isClearingTask = t.task_definition_key === "resolve_clearing_exception";
            const opts = isClearingTask
              ? [
                  ["MANUAL_MATCH", "Manual Match & Clear"],
                  ["FORCE_CLEAR", "Force-Clear Variance"],
                  ["DISPUTE", "Open Merchant Dispute"],
                  ["REJECT", "Reject Record"],
                ]
              : [
                  ["ESCALATE_FRAUD", "Escalate to Fraud Ops"],
                  ["CONTACT_CUSTOMER", "Customer Outreach"],
                  ["FALSE_POSITIVE", "Close — False Positive"],
                  ["RESOLVED", "Mark Resolved"],
                ];
            opts.forEach(([val, lbl]) => {
              const o = document.createElement("option");
              o.value = val;
              o.textContent = lbl;
              decSel.appendChild(o);
            });
            const noteInput = document.createElement("input");
            noteInput.type = "text";
            noteInput.placeholder = "Analyst resolution note...";
            noteInput.style.flex = "1";
            noteInput.style.minWidth = "180px";

            const setTaskBanner = (msg, isErr) => {
              const el = $("tasksStatusMsg");
              if (!el) return;
              el.hidden = !msg;
              el.textContent = msg;
              el.classList.toggle("is-error", !!isErr);
            };

            const doTaskAction = (action, bodyObj) => {
              fetch(`/api/tasks/${encodeURIComponent(t.id)}/${action}`, {
                method: "POST",
                credentials: "same-origin",
                headers: buildAuthHeaders(),
                body: JSON.stringify(bodyObj || {})
              })
                .then(r => r.json().then(j => ({ ok: r.ok, status: r.status, body: j })))
                .then(res => {
                  if (!res.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
                  const verbs = { claim: "claimed", unclaim: "released to queue", complete: "completed" };
                  setTaskBanner(`${t.name} ${verbs[action] || action}.`, false);
                  refreshTasks();
                  refreshInspector();
                })
                .catch(err => {
                  setTaskBanner(`Task ${action} failed: ${err.message} (Responder/Operator/Admin required)`, true);
                });
            };

            const claimBtn = document.createElement("button");
            claimBtn.type = "button";
            claimBtn.className = "btn-outline";
            if (!t.assignee) {
              claimBtn.textContent = "Claim";
              claimBtn.addEventListener("click", () => doTaskAction("claim", {}));
            } else {
              claimBtn.textContent = "Unclaim";
              claimBtn.addEventListener("click", () => doTaskAction("unclaim", {}));
            }
            const completeBtn = document.createElement("button");
            completeBtn.type = "button";
            completeBtn.className = "btn-outline";
            completeBtn.textContent = t.assignee ? "Complete Task" : "Claim & Complete";
            completeBtn.addEventListener("click", () =>
              doTaskAction("complete", { decision: decSel.value, comment: noteInput.value.trim() })
            );

            actions.appendChild(claimBtn);
            actions.appendChild(decSel);
            actions.appendChild(noteInput);
            actions.appendChild(completeBtn);
            card.appendChild(actions);
            box.appendChild(card);
          });
        })
        .catch(() => {});
    };

    const renderInspectorTable = () => {
      const tbody = $("inspectorInstancesBody");
      if (!tbody) return;
      tbody.textContent = "";
      const q = (($("inspectorSearchInput") && $("inspectorSearchInput").value) || "").trim().toLowerCase();
      const procFilter = ($("inspectorProcessFilter") && $("inspectorProcessFilter").value) || "ALL";
      const filtered = cachedInspectorInstances.filter(inst => {
        const st = String(inst.status || inst.derivedStatus || "ACTIVE").toUpperCase();
        const pk = String(inst.process_definition_key || inst.processDefinitionKey || "");
        const id = String(inst.id || inst.processInstanceId || "");
        if (currentInspStatus !== "ALL" && st !== currentInspStatus) return false;
        if (procFilter !== "ALL" && pk !== procFilter) return false;
        if (q && !id.toLowerCase().includes(q) && !pk.toLowerCase().includes(q) && !st.toLowerCase().includes(q)) {
          return false;
        }
        return true;
      });
      if (!filtered.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "live-empty";
        td.textContent = "No matching Flowable process instances.";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }
      filtered.forEach(inst => {
        const tr = document.createElement("tr");
        const instId = inst.id || inst.processInstanceId || "—";
        const engId = inst.engine_id || inst.engineId || "hackathon-flowable";
        const defKey = inst.process_definition_key || inst.processDefinitionKey || "";
        const defLabel = inst.processDefinitionName || PROC_LABELS[defKey] || defKey || "—";
        const st = String(inst.status || inst.derivedStatus || "ACTIVE").toUpperCase();
        const startIso = inst.start_time || inst.startTime;
        const endIso = inst.end_time || inst.endTime;
        const durMs = inst.duration_ms ?? inst.durationInMillis ?? (
          startIso && endIso ? (new Date(endIso).getTime() - new Date(startIso).getTime()) : null
        );

        const tdId = document.createElement("td");
        tdId.className = "mono";
        tdId.title = instId;
        tdId.textContent = instId.length > 18 ? `${instId.slice(0, 8)}…${instId.slice(-6)}` : instId;
        tr.appendChild(tdId);

        const tdProc = document.createElement("td");
        tdProc.textContent = defLabel;
        tr.appendChild(tdProc);

        const tdSt = document.createElement("td");
        const stPill = document.createElement("span");
        stPill.className = `status-pill ${st === "COMPLETED" ? "is-completed" : (st === "FAILED" ? "is-failed" : "is-active")}`;
        stPill.textContent = st;
        tdSt.appendChild(stPill);
        tr.appendChild(tdSt);

        const tdStart = document.createElement("td");
        tdStart.className = "mono";
        tdStart.textContent = fmtIsoUtc(startIso);
        tr.appendChild(tdStart);

        const tdDur = document.createElement("td");
        tdDur.className = "mono";
        tdDur.textContent = st === "ACTIVE" ? `running (${fmtAge(startIso)})` : fmtDurationMs(durMs);
        tr.appendChild(tdDur);

        const tdAct = document.createElement("td");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-outline";
        btn.textContent = "Inspect";
        btn.addEventListener("click", () => openInspectorDetail(engId, instId));
        tdAct.appendChild(btn);
        tr.appendChild(tdAct);
        tbody.appendChild(tr);
      });
    };

    const refreshInspector = () => {
      if (!currentAuthUser) return;
      fetch("/api/inspector/overview", { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (!data) return;
          const hint = $("inspectorSourceHint");
          if (hint) {
            hint.textContent = data.source === "process-inspector"
              ? "Connected to x3kcl/process-inspector BFF inspecting Hackathon Flowable 7.1."
              : (data.connected
                  ? "Connected directly to Hackathon Flowable 7.1 REST API."
                  : "Process Inspector offline.");
          }
          const extBtn = $("inspectorOpenExternalBtn");
          if (extBtn && data.public_url) {
            extBtn.href = data.public_url;
            extBtn.hidden = false;
          }
          const engRow = $("inspectorEnginesRow");
          if (engRow) {
            engRow.textContent = "";
            (data.engines || []).forEach(eng => {
              const name = eng.name || eng.id || "Flowable";
              const up = eng.reachable !== false && eng.status !== "DOWN";
              const pill = document.createElement("span");
              pill.className = `status-pill ${up ? "is-completed" : "is-failed"}`;
              pill.textContent = `${name} · ${up ? "UP" : "DOWN"}`;
              engRow.appendChild(pill);
              if (eng.engineVersion) {
                const vSpan = document.createElement("span");
                vSpan.className = "mono";
                vSpan.style.color = "var(--muted)";
                vSpan.textContent = `Flowable ${eng.engineVersion}`;
                engRow.appendChild(vSpan);
              }
              const dlq = eng.jobLanes ? Number(eng.jobLanes.deadletter || 0) : 0;
              const starts24h = eng.throughput && eng.throughput.starts24h ? Number(eng.throughput.starts24h.current || 0) : null;
              const statSpan = document.createElement("span");
              statSpan.className = "hint";
              statSpan.textContent = starts24h !== null
                ? `${starts24h} starts (24h) · ${dlq} dead-letter jobs`
                : `${dlq} dead-letter jobs`;
              engRow.appendChild(statSpan);
            });
          }
          cachedInspectorInstances = data.instances || [];
          renderInspectorTable();
        })
        .catch(() => {});
    };

    if ($("inspectorSearchInput")) $("inspectorSearchInput").addEventListener("input", renderInspectorTable);
    if ($("inspectorProcessFilter")) $("inspectorProcessFilter").addEventListener("change", renderInspectorTable);
    document.querySelectorAll("[data-insp-status]").forEach(btn => {
      btn.addEventListener("click", () => {
        currentInspStatus = btn.dataset.inspStatus || "ALL";
        document.querySelectorAll("[data-insp-status]").forEach(b => b.classList.toggle("active", b === btn));
        renderInspectorTable();
      });
    });
    if ($("inspectorDetailCloseBtn")) {
      $("inspectorDetailCloseBtn").addEventListener("click", () => {
        if ($("inspectorDetailWrap")) $("inspectorDetailWrap").hidden = true;
      });
    }
    if ($("inspectorOpenTaskBtn")) {
      $("inspectorOpenTaskBtn").addEventListener("click", () => {
        setTab("tasks", { updateUrl: true, fromUser: true });
      });
    }

    if ($("authUserBtn")) $("authUserBtn").addEventListener("click", openAuthModal);
    if ($("liveOpenLoginBtn")) $("liveOpenLoginBtn").addEventListener("click", openAuthModal);
    if ($("authModalCloseBtn")) $("authModalCloseBtn").addEventListener("click", closeAuthModal);

    if ($("authLoginForm")) {
      $("authLoginForm").addEventListener("submit", ev => {
        ev.preventDefault();
        const u = ($("authLoginUser") && $("authLoginUser").value.trim()) || "";
        const p = ($("authLoginPass") && $("authLoginPass").value) || "";
        fetch("/api/auth/login", {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username: u, password: p })
        })
          .then(r => r.json().then(j => ({ ok: r.ok, body: j })))
          .then(res => {
            if (!res.ok) throw new Error(res.body.error || "Sign in failed");
            currentAuthUser = res.body.user;
            currentUserProfile = res.body.profile;
            if ($("authLoginPass")) $("authLoginPass").value = "";
            if (currentUserProfile && currentUserProfile.theme) {
              document.documentElement.setAttribute("data-theme", currentUserProfile.theme);
            }
            syncAuthUi();
            closeAuthModal();
            refreshClearingStatus();
            refreshTasks();
            refreshInspector();
            setCtrlStatus(`Signed in as ${currentAuthUser.username} (${currentAuthUser.role})`, false);
            syncWaveControls();
          })
          .catch(err => {
            if ($("authLoginError")) $("authLoginError").textContent = err.message;
          });
      });
    }

    if ($("authProfileForm")) {
      $("authProfileForm").addEventListener("submit", ev => {
        ev.preventDefault();
        const payload = {
          display_name: ($("profDisplayName") && $("profDisplayName").value.trim()) || "",
          email: ($("profEmail") && $("profEmail").value.trim()) || "",
          theme: ($("profTheme") && $("profTheme").value) || "dark",
          default_speedup: Number(($("profSpeedup") && $("profSpeedup").value) || 1),
          notes: ($("profNotes") && $("profNotes").value) || ""
        };
        fetch("/api/profile", {
          method: "PUT",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        })
          .then(r => r.json().then(j => ({ ok: r.ok, body: j })))
          .then(res => {
            if (!res.ok) throw new Error(res.body.error || "Save failed");
            currentUserProfile = res.body.profile;
            document.documentElement.setAttribute("data-theme", currentUserProfile.theme || "dark");
            if ($("profStatusMsg")) {
              $("profStatusMsg").textContent = "Profile saved.";
              $("profStatusMsg").style.color = "var(--ok)";
            }
            syncAuthUi();
          })
          .catch(err => {
            if ($("profStatusMsg")) {
              $("profStatusMsg").textContent = err.message;
              $("profStatusMsg").style.color = "var(--danger)";
            }
          });
      });
    }

    if ($("authLogoutBtn")) {
      $("authLogoutBtn").addEventListener("click", () => {
        fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" })
          .finally(() => {
            currentAuthUser = null;
            currentUserProfile = null;
            syncAuthUi();
            closeAuthModal();
            setCtrlStatus("Signed out", false);
          });
      });
    }

    if ($("liveApplySpeedupBtn")) {
      $("liveApplySpeedupBtn").addEventListener("click", () => {
        if (!hasPresenterAuth()) { setCtrlStatus("Sign in as Operator/Admin first", true); return; }
        const val = Number(($("liveSpeedupSelect") && $("liveSpeedupSelect").value) || 1);
        fetch("/api/sim/speedup", {
          method: "POST",
          credentials: "same-origin",
          headers: buildAuthHeaders(),
          body: JSON.stringify({ speedup: val })
        })
          .then(r => r.json().then(j => ({ ok: r.ok, status: r.status, body: j })))
          .then(res => {
            if (!res.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
            setCtrlStatus(`Simulation speedup set to ${res.body.speedup}x`, false);
            refreshClearingStatus();
          })
          .catch(err => setCtrlStatus("Speedup failed: " + err.message, true));
      });
    }

    const triggerManualClearing = (injectException) => {
      if (!hasPresenterAuth()) { setCtrlStatus("Sign in as Operator/Admin first", true); return; }
      fetch("/api/clearing/run", {
        method: "POST",
        credentials: "same-origin",
        headers: buildAuthHeaders(),
        body: JSON.stringify({ inject_exception: !!injectException })
      })
        .then(r => r.json().then(j => ({ ok: r.ok, status: r.status, body: j })))
        .then(res => {
          if (!res.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
          const b = res.body.batch || {};
          setCtrlStatus(
            `Clearing ${b.file_name}: ${b.matched_count}/${b.total_records} matched (${b.unmatched_count} exc)`,
            false
          );
          refreshClearingStatus();
          refreshTasks();
          refreshInspector();
        })
        .catch(err => setCtrlStatus("Clearing failed: " + err.message, true));
    };

    if ($("liveRunClearingBtn")) $("liveRunClearingBtn").addEventListener("click", () => triggerManualClearing(false));
    if ($("liveRunClearingExcBtn")) $("liveRunClearingExcBtn").addEventListener("click", () => triggerManualClearing(true));

    document.querySelectorAll("[data-task-filter]").forEach(btn => {
      btn.addEventListener("click", () => {
        currentTaskFilter = btn.dataset.taskFilter || "all";
        document.querySelectorAll("[data-task-filter]").forEach(b => b.classList.toggle("active", b === btn));
        refreshTasks();
      });
    });
    if ($("tasksRefreshBtn")) $("tasksRefreshBtn").addEventListener("click", refreshTasks);
    if ($("inspectorRefreshBtn")) $("inspectorRefreshBtn").addEventListener("click", refreshInspector);

    // Hydrate live DB merchant_categories reference data (overrides/extends built-in ISO 18245 map)
    fetch("/api/reference/mccs", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(ref => {
        if (ref && ref.mccs) Object.assign(MCC_LABELS, ref.mccs);
        if (ref && ref.groups) Object.assign(MCC_GROUP_LABELS, ref.groups);
        renderTickerDom();
      })
      .catch(() => {});

    refreshAuthMe();
    setInterval(refreshClearingStatus, 4000);
    setInterval(refreshTasks, 10000);

    const switchBtn = $("liveSwitchScenarioBtn");
    if (switchBtn) {
      switchBtn.addEventListener("click", () => {
        const sel = $("liveScenarioSelect");
        const sc = sel ? sel.value : currentScenario;
        if (!hasPresenterAuth()) { setCtrlStatus("Sign in as Operator/Admin or enter token", true); return; }
        if (!ALLOWED_SCENARIOS.includes(sc)) { setCtrlStatus("Invalid scenario", true); return; }
        fetch("/api/control/scenario", {
          method: "POST",
          credentials: "same-origin",
          headers: buildAuthHeaders(),
          body: JSON.stringify({ scenario: sc })
        })
          .then(r => {
            if (!r.ok) throw new Error("HTTP " + r.status);
            updateScenarioDisplay(sc);
            setCtrlStatus("Switched scenario to " + sc, false);
          })
          .catch(err => setCtrlStatus("Scenario switch failed: " + err.message, true));
      });
    }

    const trigBtn = $("liveTriggerBpmnBtn");
    if (trigBtn) {
      trigBtn.addEventListener("click", () => {
        if (!hasPresenterAuth()) { setCtrlStatus("Sign in as Operator/Admin or enter token", true); return; }
        fetch("/api/control/bpmn/trigger", {
          method: "POST",
          credentials: "same-origin",
          headers: buildAuthHeaders(),
          body: JSON.stringify({ trigger: "manual", scenario: currentScenario })
        })
          .then(r => {
            if (!r.ok) throw new Error("HTTP " + r.status);
            setCtrlStatus("BPMN run triggered", false);
            setTimeout(() => { refreshTasks(); refreshInspector(); }, 1200);
          })
          .catch(err => setCtrlStatus("BPMN trigger failed: " + err.message, true));
      });
    }

    const fraudWaveBtn = $("liveTriggerFraudWaveBtn");
    if (fraudWaveBtn) {
      fraudWaveBtn.addEventListener("click", () => {
        const mixSel = $("liveFraudMixSelect");
        const mix = mixSel ? mixSel.value : "mixed";
        if (!hasPresenterAuth()) { setCtrlStatus("Sign in as Operator/Admin or enter token", true); return; }
        if (mix !== "mixed" && !ALLOWED_FRAUD_SIGNATURES.includes(mix)) {
          setCtrlStatus("Invalid fraud signature mix", true);
          return;
        }
        fetch("/api/control/fraud-wave", {
          method: "POST",
          credentials: "same-origin",
          headers: buildAuthHeaders(),
          body: JSON.stringify({
            signature_mix: mix,
            duration_s: FRAUD_WAVE_DURATION_S,
            intensity: FRAUD_WAVE_INTENSITY
          })
        })
          .then(r => {
            if (!r.ok) throw new Error("HTTP " + r.status);
            return r.json();
          })
          .then(data => {
            if (data && typeof data.active_until_ms === "number") {
              activeWaveUntilMs = data.active_until_ms;
            }
            syncWaveControls();
            setCtrlStatus(`Fraud wave triggered (${mix}, ${FRAUD_WAVE_DURATION_S}s, ${FRAUD_WAVE_INTENSITY}x)`, false);
          })
          .catch(err => setCtrlStatus("Fraud wave trigger failed: " + err.message, true));
      });
    }

    const triggerStopFraudWave = () => {
      if (!hasPresenterAuth()) { setCtrlStatus("Sign in as Operator/Admin or enter token", true); return; }
      fetch("/api/control/fraud-wave/stop", {
        method: "POST",
        credentials: "same-origin",
        headers: buildAuthHeaders(),
        body: JSON.stringify({})
      })
        .then(r => {
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        })
        .then(data => {
          activeWaveUntilMs = null;
          if (data && data.scenario) {
            currentScenario = data.scenario;
            if ($("liveScenarioTag")) $("liveScenarioTag").textContent = `scenario: ${data.scenario}`;
            if ($("liveKpiScenario")) $("liveKpiScenario").textContent = data.scenario;
            const scSel = $("liveScenarioSelect");
            if (scSel && scSel.value !== data.scenario) scSel.value = data.scenario;
          }
          if (data && data.fraud_surge) {
            applyFraudSurge(data.fraud_surge);
          } else {
            applyFraudSurge({
              state: "NORMAL",
              current_fraud_rate: 0,
              baseline_fraud_rate: seriesBaselineFraudRate || 0.002,
              rate_ratio: 0,
              window_fraud_chf: 0,
              cusum_stat: 0,
              cusum_threshold: 0,
              signature_counts: {}
            });
          }
          syncWaveControls();
          const cleared = Number((data && data.events_cancelled) || 0);
          setCtrlStatus(
            cleared > 0
              ? `Fraud wave disabled (${cleared} queued events cleared)`
              : "Fraud wave disabled · surge monitor reset to NORMAL",
            false
          );
        })
        .catch(err => setCtrlStatus("Fraud wave disable failed: " + err.message, true));
    };

    const stopFraudWaveBtn = $("liveStopFraudWaveBtn");
    if (stopFraudWaveBtn) stopFraudWaveBtn.addEventListener("click", triggerStopFraudWave);
    const bannerStopBtn = $("fraudSurgeStopBtn");
    if (bannerStopBtn) bannerStopBtn.addEventListener("click", triggerStopFraudWave);
    setInterval(syncWaveControls, 1000);
    syncWaveControls();

    // Visibility, theme, resize, print hooks
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && liveTabActive) scheduleRender();
    });
    window.addEventListener("resize", () => {
      if (liveTabActive) scheduleRender();
    });
    window.addEventListener("beforeprint", () => {
      if (liveEnabled) renderLiveCanvas();
    });
    new MutationObserver(() => {
      if (liveTabActive) scheduleRender();
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }

  function hoistFraudSurgeBanner() {
    const banner = $("fraudSurgeBanner");
    if (!banner) return;
    const mainEl = (typeof banner.closest === "function" && banner.closest("main")) || document.querySelector("main");
    if (mainEl && mainEl.firstChild !== banner) {
      mainEl.insertBefore(banner, mainEl.firstChild);
    }
  }

  function enableLiveTab() {
    if (liveEnabled) return;
    liveEnabled = true;
    hoistFraudSurgeBanner();
    // Only unhide Live Monitor + Sign In button anonymously; Tasks, Inspector & operator findings unlock on login.
    ["tab-live", "authUserBtn"].forEach(id => {
      const el = $(id);
      if (el) el.hidden = false;
    });
    syncTabDotState();
    const panel = $("panel-live");
    if (panel) panel.classList.add("live-enabled");
    bindLiveInteractions();
    bootstrapLiveSession();
    const reqTab = window.__requestedInitialTab;
    if (!window.__userPickedTab && (!reqTab || reqTab === "live")) {
      setTab("live", { updateUrl: true, replaceUrl: true });
    }
  }

  hoistFraudSurgeBanner();

  window.__onLiveTabToggle = function onLiveTabToggle(isLive, tabName) {
    liveTabActive = !!isLive;
    if (liveTabActive && liveEnabled) {
      bootstrapLiveSession();
      scheduleRender();
    } else if (liveEnabled && tabName === "tasks" && $("tasksRefreshBtn")) {
      $("tasksRefreshBtn").click();
    } else if (liveEnabled && tabName === "inspector" && $("inspectorRefreshBtn")) {
      $("inspectorRefreshBtn").click();
    }
  };

  // Offline-safe boot probe: silent no-op on file:// or unreachable API
  if (location.protocol !== "file:") {
    try {
      const opts = {
        cache: "no-store",
        signal: (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function")
          ? AbortSignal.timeout(1500)
          : undefined
      };
      fetch("/api/health", opts)
        .then(r => { if (r && r.ok) enableLiveTab(); })
        .catch(() => {});
    } catch (_) {}
  }
})();
"""
        .replace("__ALLOWED_SCENARIOS__", scenarios_json)
        .replace("__BPMN_NODES__", bpmn_nodes_json)
        .replace("__ALLOWED_FRAUD_SIGNATURES__", fraud_sigs_json)
        .replace("__ALLOWED_SURGE_STATES__", surge_states_json)
        .replace("__FRAUD_SIG_LABELS__", fraud_labels_json)
        .replace("__MCC_LABELS__", mcc_labels_json)
        .replace("__MCC_GROUP_LABELS__", mcc_group_labels_json)
    )
