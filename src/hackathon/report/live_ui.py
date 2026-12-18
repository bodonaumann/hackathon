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
#pulseReview { min-width: 0; }
#pulseReview summary { cursor: pointer; color: var(--accent); }
#pulseReview td { vertical-align: top; padding: 12px 10px; }
#pulseReview th { position: sticky; top: 0; z-index: 1; }
#pulseReview td:nth-child(3) { min-width: 240px; white-space: normal; }
#pulseReview small { display: block; overflow-wrap: anywhere; max-width: 180px; color: var(--muted); }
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
  #panel-tasks, #authModalBackdrop { display: none !important; }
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
a.tab-btn { text-decoration: none; display: inline-flex; align-items: center; }
a.tab-btn[hidden] { display: none !important; }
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
.modal-card.customer-drawer-card {
  max-width: 820px; max-height: 88vh; overflow-y: auto;
}
#liveCustomerDbPanel[hidden] { display: none !important; }
.live-cust-toolbar {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px;
}
.live-cust-toolbar input, .live-cust-toolbar select {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 10px; border-radius: 8px; font-size: 12.5px;
}
.live-cust-row { cursor: pointer; }
.synth-pill {
  display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 9.5px; font-weight: 800;
  background: rgba(16,185,129,.15); color: var(--ok); border: 1px solid var(--ok-border); letter-spacing: .04em;
}
@media print {
  #liveCustomerDrawerModal, #liveCustomerDbPanel .live-cust-toolbar { display: none !important; }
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
.task-btn-primary {
  background: var(--accent); color: var(--accent-ink); border: 1px solid var(--accent);
  padding: 6px 12px; border-radius: 9px; font-size: 12.5px; font-weight: 700; cursor: pointer;
}
.task-btn-primary:hover { filter: brightness(1.08); }
.task-btn-primary:disabled { opacity: .55; cursor: not-allowed; }
.task-detail-wrap { display: flex; flex-direction: column; gap: 14px; }
.task-detail-wrap[hidden], #tasksListView[hidden] { display: none !important; }
.task-detail-meta {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 8px;
}
.task-detail-tile {
  padding: 9px 11px; border-radius: 9px; background: var(--bg); border: 1px solid var(--border);
}
.task-detail-tile .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
.task-detail-tile .v { font-size: 13px; font-weight: 700; margin-top: 2px; word-break: break-word; }
.task-form-box {
  padding: 14px; border-radius: 10px; background: var(--bg); border: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 12px;
}
.task-form-box label { display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); font-weight: 600; }
.task-form-box select, .task-form-box textarea {
  padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface); color: var(--text); font-size: 13px; font-family: inherit;
}
.clearing-kpi-row {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 12px;
}
.clearing-mini-kpi {
  background: var(--bg); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
}
.clearing-mini-kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
.clearing-mini-kpi .v { font-size: 18px; font-weight: 800; margin-top: 2px; }
.tab-count-pill {
  display: inline-block; margin-left: 5px; padding: 0 6px; border-radius: 999px;
  font-size: 10px; font-weight: 800; background: var(--accent); color: var(--accent-ink);
}
.tab-count-pill[hidden] { display: none; }

/* ==================== TAB 6: VLM GATE & HERMES WORKSPACE ==================== */
.vlm-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 10px; margin: 8px 0 14px;
}
.vlm-tile {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 9px;
  padding: 9px 11px; min-width: 0; font-variant-numeric: tabular-nums;
}
.vlm-tile .k {
  color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: .05em;
}
.vlm-tile .b { float: right; color: var(--muted); font-size: 10.5px; margin-left: 6px; font-weight: 700; }
.vlm-tile .v { font-size: 16px; font-weight: 800; margin-top: 3px; color: var(--text); }
.vlm-tile .s { color: var(--muted); font-size: 11px; margin-top: 2px; }
.vlm-tile.good .v { color: var(--ok); }
.vlm-tile.warn .v { color: var(--warn); }
.vlm-tile.bad .v { color: var(--danger); }

.vlm-lanes { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 12px; }
.vlm-lane-chip {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 999px;
  padding: 2px 10px; font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums;
}
.vlm-lane-chip b { color: var(--text); margin-left: 4px; }

.vlm-flow {
  display: grid;
  grid-template-columns: minmax(195px, 235px) minmax(105px, 1fr) minmax(290px, 1.45fr);
  gap: 0; align-items: stretch; margin: 8px 0 6px;
}
@media (max-width: 860px) {
  .vlm-flow { grid-template-columns: 1fr; gap: 10px; }
  .vlm-flow-mid { display: none; }
}
.vlm-flow-src {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 10px;
  padding: 12px; display: flex; flex-direction: column; justify-content: center; gap: 7px; align-self: center;
}
.vlm-flow-src .src-title { font-size: 13px; font-weight: 700; color: var(--text); }
.vlm-flow-src .src-sub { font-size: 11px; color: var(--muted); }
.vlm-flow-src .src-big { font-size: 30px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
.vlm-flow-src .src-big.active { color: var(--ok); }
.vlm-flow-src .src-pills { display: flex; flex-wrap: wrap; gap: 5px; }
.vlm-flow-mid { position: relative; align-self: stretch; min-height: 80px; }
.vlm-flow-svg { position: absolute; inset: 0; width: 100%; height: 100%; display: block; overflow: visible; }
.vlm-flow-path { fill: none; stroke-width: 2.2; stroke-linecap: round; stroke: var(--border); }
.vlm-flow-path.consuming {
  stroke: var(--ok); stroke-width: 2.8; stroke-dasharray: 8 6;
  animation: vlmFlowDash 0.9s linear infinite;
}
.vlm-flow-path.leased { stroke: var(--warn); stroke-dasharray: 5 5; }
.vlm-flow-path.offline { stroke: var(--danger); stroke-dasharray: 3 6; opacity: .55; }
@keyframes vlmFlowDash { to { stroke-dashoffset: -28; } }

.vlm-flow-nodes { display: flex; flex-direction: column; gap: 8px; justify-content: center; }
.vlm-flow-node {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 10px;
  padding: 9px 12px;
}
.vlm-flow-node.consuming { border-color: var(--ok); box-shadow: inset 3px 0 0 var(--ok); }
.vlm-flow-node.leased { border-color: var(--warn); box-shadow: inset 3px 0 0 var(--warn); }
.vlm-flow-node.offline { opacity: .6; }
.vlm-fn-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
.vlm-fn-name { font-weight: 700; color: var(--accent); font-size: 13px; }
.vlm-fn-meta {
  display: flex; flex-wrap: wrap; gap: 6px 10px; margin-top: 5px;
  font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums;
}
.vlm-fn-res {
  color: var(--text); font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px;
  background: var(--bg); border: 1px solid var(--border); padding: 1px 6px; border-radius: 4px;
}
.vlm-fn-tps { color: var(--ok); font-weight: 700; }
.vlm-ubar { height: 5px; background: var(--bg); border-radius: 99px; overflow: hidden; margin-top: 6px; }
.vlm-ubar > span { display: block; height: 100%; background: var(--accent); }
.vlm-flow-node.consuming .vlm-ubar > span { background: var(--ok); }

.vlm-hosts-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 12px;
}
.vlm-host-card {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
}
.vlm-host-card.offline { opacity: .65; }
.vlm-host-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }

.vlm-toolbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px; margin-bottom: 10px;
}
.vlm-toolbar select {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 10px; border-radius: 8px; font-size: 12.5px;
}
.vlm-ws-bar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  background: var(--surface2); border: 1px solid var(--border); border-left: 3px solid var(--accent);
  border-radius: 9px; padding: 8px 12px; margin-bottom: 10px; font-size: 12px;
}
.vlm-ws-bar[hidden] { display: none !important; }
.vlm-diff-pre {
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px; margin: 0 0 10px; max-height: 240px; overflow: auto;
  font-size: 11.5px; font-family: ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap;
}
.vlm-diff-pre[hidden] { display: none !important; }
.vlm-quick-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.vlm-transcript {
  background: var(--bg); border: 1px solid var(--border); border-radius: 10px;
  padding: 12px; min-height: 190px; max-height: 430px; overflow-y: auto;
  display: flex; flex-direction: column; gap: 10px; margin-bottom: 10px;
}
.vlm-msg {
  padding: 9px 12px; border-radius: 9px; border: 1px solid var(--border);
  font-size: 13px; line-height: 1.48; white-space: pre-wrap; word-break: break-word;
}
.vlm-msg.user {
  align-self: flex-end; max-width: 86%;
  background: rgba(56,189,248,.13); border-color: rgba(56,189,248,.4);
}
.vlm-msg.assistant {
  align-self: flex-start; max-width: 94%;
  background: var(--surface2);
}
.vlm-msg.error { border-color: var(--danger); color: var(--danger); }
.vlm-msg-meta {
  display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;
  font-size: 11px; color: var(--muted); font-family: ui-monospace, Menlo, Consolas, monospace;
}
.vlm-prompt-form { display: flex; gap: 8px; align-items: flex-end; flex-wrap: wrap; }
.vlm-prompt-form textarea {
  flex: 1 1 320px; min-height: 54px; max-height: 160px; resize: vertical;
  padding: 9px 11px; border-radius: 9px; border: 1px solid var(--border);
  background: var(--surface2); color: var(--text); font-size: 13px; font-family: inherit;
}

/* ==================== EXPANDABLE OPERATOR MENU ==================== */
.subbar { position: relative; z-index: 28; }
.op-menu-wrap { position: relative; display: inline-flex; align-items: center; }
.op-menu-wrap[hidden] { display: none !important; }
.op-menu-trigger {
  display: inline-flex; align-items: center; gap: 6px;
}
.op-menu-caret {
  display: inline-block; font-size: 11px; line-height: 1; transition: transform .15s ease;
}
.op-menu-trigger[aria-expanded="true"] .op-menu-caret { transform: rotate(180deg); }
.op-menu-dropdown {
  position: absolute; top: calc(100% + 7px); left: 0; z-index: 45;
  min-width: 224px; padding: 6px;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  box-shadow: 0 12px 28px rgba(0,0,0,.38);
  display: flex; flex-direction: column; gap: 4px;
}
.op-menu-dropdown[hidden] { display: none !important; }
.op-menu-dropdown .tab-btn {
  width: 100%; border-radius: 8px; padding: 8px 11px;
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  text-align: left; background: transparent; border-color: transparent;
}
.op-menu-dropdown .tab-btn[hidden] { display: none !important; }
.op-menu-dropdown .tab-btn:hover {
  background: var(--surface2); border-color: var(--border); color: var(--text);
}
.op-menu-dropdown .tab-btn.active {
  background: var(--accent); color: var(--accent-ink); border-color: var(--accent);
}
@media print {
  #vlmPromptForm, .vlm-quick-chips, #vlmClearChatBtn, #vlmWsDiffBtn, #vlmWsResetBtn, #operatorMenuWrap { display: none !important; }
}
"""


def render_live_tab_button() -> str:
    """Return feature-gated Live Monitor tab + expandable Operator menu (Tasks, VLM Gate, Inspector, pgAdmin)."""
    return (
        '<button class="tab-btn" id="tab-live" data-tab="live" hidden>'
        'Live Monitor <span class="live-dot offline" id="liveTabDot" aria-hidden="true"></span>'
        '<span class="live-surge-pill" id="liveTabSurgeBadge" hidden>SURGE</span>'
        "</button>"
        '<div class="op-menu-wrap" id="operatorMenuWrap" hidden>'
        '<button class="tab-btn op-menu-trigger" id="operatorMenuBtn" type="button" aria-haspopup="true" aria-expanded="false" hidden>'
        '<span id="operatorMenuLabel">Operator</span>'
        '<span class="live-dot offline" id="operatorMenuDot" aria-hidden="true"></span>'
        '<span class="tab-count-pill" id="operatorMenuBadge" hidden>0</span>'
        '<span class="op-menu-caret" aria-hidden="true">&#9662;</span>'
        "</button>"
        '<div class="op-menu-dropdown" id="operatorMenuDropdown" role="menu" hidden>'
        '<button class="tab-btn" id="tab-tasks" data-tab="tasks" role="menuitem" hidden>'
        'Tasks <span class="tab-count-pill" id="tasksTabBadge" hidden>0</span>'
        "</button>"
        '<button class="tab-btn" id="tab-vlm" data-tab="vlm" role="menuitem" hidden>'
        'VLM Gate <span class="live-dot offline" id="vlmTabDot" aria-hidden="true"></span>'
        '<span class="tab-count-pill" id="vlmTabBadge" hidden>0</span>'
        "</button>"
        '<a class="tab-btn" id="tab-inspector" href="#" target="_blank" rel="noopener noreferrer" role="menuitem" hidden>'
        "Process Inspector &#8599;"
        "</a>"
        '<a class="tab-btn" id="tab-pgadmin" href="#" target="_blank" rel="noopener noreferrer" role="menuitem" hidden>'
        "pgAdmin &#8599;"
        "</a>"
        "</div>"
        "</div>"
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

    <section class="card" id="pulseReview">
      <div class="card-head">
        <div>
          <h2>Fraud review &amp; transaction anomalies</h2>
          <div class="hint">Latest transactions, independent of chart zoom. Flags are for review, not confirmed fraud.</div>
        </div>
        <button type="button" id="pulsePause" class="btn-outline" aria-pressed="false">Pause updates</button>
      </div>
      <p id="pulseStatus" role="status" class="hint">Loading transaction analysis…</p>
      <div id="pulseContent" hidden>
        <div class="preset-row" id="pulseFilters" role="group" aria-label="Transaction review filters">
          <button type="button" class="preset-btn active" aria-pressed="true" data-review="flags">Rule flags</button>
          <button type="button" class="preset-btn" aria-pressed="false" data-review="pulse">Anomalies</button>
          <button type="button" class="preset-btn" aria-pressed="false" data-review="both">Both</button>
          <button type="button" class="preset-btn" aria-pressed="false" data-review="all">All scored</button>
        </div>
        <div id="pulseHint" class="hint"></div>
        <div class="table-scroll" style="max-height:390px;margin:12px 0">
          <table aria-label="Transaction review with model percentiles">
            <thead><tr><th>Time / Account</th><th>Transaction</th><th>Reason for review</th>
              <th>Isolation Forest</th><th>Local Outlier Factor</th><th>PCA</th><th>Median</th></tr></thead>
            <tbody id="pulseRows"></tbody>
          </table>
        </div>
        <details><summary>How to read these scores</summary>
          <p>Rule flags use fraud signatures. The rule score measures evidence on a 0–1 scale. Anomaly detection uses 12 features describing amounts, purchase frequency, merchant history and calendar patterns.</p>
          <p>Isolation Forest measures how easily a transaction is isolated. Local Outlier Factor compares it to nearby examples. PCA measures how poorly the usual patterns reconstruct it.</p>
          <p>Scores are percentiles within the latest 100 transactions, not probabilities. At least two models must rank a transaction at the 90th percentile or above. Ranks can change as the window moves. A dash means the flag is outside the scored window. The amount ratio compares the transaction with prior transactions of this type on the same account, falling back to the account median or the current amount if no history exists. Counts use the current window. Context is descriptive, not a causal explanation.</p>
        </details>
      </div>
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
    <section class="card" id="tasksListView">
      <div class="card-head">
        <div>
          <h2>Flowable Task List</h2>
          <div class="hint">Browse open human tasks from active Flowable BPMN processes. Claim a task or click Open to launch its completion workspace.</div>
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

    <section class="card task-detail-wrap" id="taskDetailView" hidden>
      <div class="card-head" style="margin-bottom:0">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <button class="btn-outline" id="taskDetailBackBtn" type="button">&larr; Back to Task List</button>
          <div>
            <h2 id="taskDetailTitle" style="margin:0">Task Workspace</h2>
            <div class="hint" id="taskDetailSub">Complete Flowable human task</div>
          </div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <span class="status-pill" id="taskDetailAssignPill">Unassigned</span>
          <button class="btn-outline" id="taskDetailClaimBtn" type="button">Claim</button>
          <a class="btn-outline" id="taskDetailProcessLink" href="#" target="_blank" rel="noopener noreferrer" hidden style="text-decoration:none">Inspect Process &#8599;</a>
        </div>
      </div>

      <div class="task-detail-meta" id="taskDetailMeta"></div>
      <div class="hint" id="taskDetailDesc" style="font-size:13px"></div>
      <div id="taskDetailEvidence"></div>

      <form class="task-form-box" id="taskCompleteForm">
        <strong style="font-size:14px">Complete Task</strong>
        <label>Resolution Decision
          <select id="taskDecisionSelect" required></select>
        </label>
        <label>Analyst Notes / Audit Rationale
          <textarea id="taskCommentInput" rows="3" maxlength="500" placeholder="Document verification steps, customer contact, or variance justification..."></textarea>
        </label>
        <div id="taskDetailError" style="color:var(--danger);font-size:12.5px" hidden></div>
        <div class="task-actions" style="justify-content:flex-end">
          <button class="btn-outline" id="taskDetailCancelBtn" type="button">Cancel</button>
          <button class="task-btn-primary" id="taskCompleteSubmitBtn" type="submit">Complete Task</button>
        </div>
      </form>
    </section>
  </div>

  <!-- ==================== TAB 6: VLM GATE & HERMES WORKSPACE (SIGNED-IN) ==================== -->
  <div class="tab-panel" id="panel-vlm">
    <section class="card" id="vlmConsoleCard">
      <div class="card-head">
        <div>
          <h2>Interactive VLM Gate &amp; Hermes Workspace Prompt</h2>
          <div class="hint">Chat directly with models behind <code>vlm-gate</code> or switch to <strong>Hermes Workspace Agent</strong> (Operator/Admin) to inspect &amp; request code changes in Workspace #3.</div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <button class="preset-btn active" id="vlmModeChatBtn" type="button">VLM Gate Chat</button>
          <button class="preset-btn" id="vlmModeWorkspaceBtn" type="button">Hermes Workspace Agent</button>
        </div>
      </div>

      <div class="vlm-toolbar">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <label class="hint" for="vlmModelSelect">Model</label>
          <select id="vlmModelSelect" aria-label="VLM Model">
            <option value="auto">auto (resident)</option>
          </select>
          <label class="hint" for="vlmHostSelect">Node</label>
          <select id="vlmHostSelect" aria-label="Target VLM Node">
            <option value="auto">auto (priority gate)</option>
          </select>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <span class="hint mono" id="vlmRunStateLbl">idle</span>
          <button class="btn-outline" id="vlmClearChatBtn" type="button">Clear Session</button>
        </div>
      </div>

      <div class="vlm-ws-bar" id="vlmWorkspaceBar" hidden>
        <div>
          <strong>Workspace #3 (Hermes Agent):</strong>
          <span class="mono" id="vlmWsStatusTxt">probing...</span>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <button class="btn-outline" id="vlmWsDiffBtn" type="button">View Git Diff</button>
          <button class="btn-outline" id="vlmWsResetBtn" type="button">Reset Scratch Edits</button>
        </div>
      </div>
      <pre class="vlm-diff-pre" id="vlmWsDiffPre" hidden></pre>

      <div class="vlm-quick-chips">
        <button class="preset-btn" type="button" data-vlm-preset="chat:Summarize how the 3-axis Swiss credit-card customer segmentation and SPC fraud surge detector work.">Explain 3-Axis &amp; Fraud Architecture</button>
        <button class="preset-btn" type="button" data-vlm-preset="chat:Which resident model are you running on, and how should an operator triage a velocity-burst alert?">Probe Resident Model &amp; Triage</button>
        <button class="preset-btn" type="button" data-vlm-preset="workspace:Check git status and recent 3 commits in this workspace repository, and summarize the server routes in src/hackathon/server/app.py.">Hermes: Inspect Workspace Repo</button>
      </div>

      <div class="vlm-transcript" id="vlmChatTranscript" aria-live="polite">
        <div class="live-empty" id="vlmChatEmpty">Send a prompt below to query the VLM Gate or run Hermes Agent in Workspace #3.</div>
      </div>

      <form class="vlm-prompt-form" id="vlmPromptForm">
        <textarea id="vlmPromptInput" rows="2" maxlength="16000" placeholder="Ask VLM Gate a question (Ctrl+Enter to send)..." required></textarea>
        <button class="task-btn-primary" id="vlmSendBtn" type="submit">Send to VLM Gate</button>
      </form>
    </section>

    <section class="card" id="vlmSummaryCard" style="margin-top:14px">
      <div class="card-head">
        <div>
          <h2>VLM Gate &amp; GPU Cluster Telemetry</h2>
          <div class="hint">Live priority gate status, queue lanes, active model residents, and per-node GPU health (same view as MikroTik <code>/gpu</code>).</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <span class="status-pill" id="vlmGateStatePill">PROBING</span>
          <button class="btn-outline" id="vlmRefreshBtn" type="button">Refresh</button>
        </div>
      </div>
      <div class="vlm-grid" id="vlmTotalsGrid"></div>

      <div id="vlmClusterCard" style="border-top:1px solid var(--border);padding-top:12px;margin-top:6px">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:6px">
          <strong style="font-size:14px">Cluster VLM Queue &amp; Live Consumption Flow</strong>
          <div id="vlmClusterPills" style="display:inline-flex;gap:6px;flex-wrap:wrap"></div>
        </div>
        <div class="vlm-grid" id="vlmClusterTiles"></div>
        <div class="vlm-lanes" id="vlmClusterLanes"></div>
        <div class="vlm-flow" id="vlmClusterFlow">
          <div class="live-empty">Loading VLM Gate cluster flow...</div>
        </div>
      </div>
    </section>

    <section class="card" id="vlmHostsCard" style="margin-top:14px">
      <div class="card-head">
        <div>
          <h2>GPU Worker Nodes</h2>
          <div class="hint">Per-host thermal, utilisation, VRAM, and power tiles from <code>vlm-gate</code> workers.</div>
        </div>
      </div>
      <div class="vlm-hosts-grid" id="vlmHostsGrid"><div class="live-empty">Loading GPU hosts...</div></div>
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

  <!-- ==================== ISSUE #19: LIVE CUSTOMER DB EXPLORER & PROFILE DRAWER ==================== -->
  <section class="card" id="liveCustomerDbPanel" hidden>
    <div class="card-head">
      <div>
        <h2>Live Customer DB (PostgreSQL) — Segment-to-Customer Lookup</h2>
        <div class="hint" id="liveCustSummaryHint">Querying individual synthetic customers linked to live PostgreSQL accounts &amp; classifications</div>
      </div>
      <button class="btn-outline" id="liveCustExitBtn" type="button">Switch to Embedded Batch Dataset</button>
    </div>
    <div class="live-cust-toolbar">
      <input id="liveCustSearchInput" type="search" maxlength="100" autocomplete="off" placeholder="Search live DB by name, customer_id, account_id, city..." style="min-width:250px;flex:1" />
      <select id="liveCustSegFilter" aria-label="Filter live Customer DB by segment">
        <option value="">All 6 Customer Segments</option>
      </select>
      <select id="liveCustSortSelect" aria-label="Sort live Customer DB">
        <option value="spend">Sort: Cycle Spend</option>
        <option value="risk">Sort: Risk Severity</option>
        <option value="limit">Sort: Credit Limit</option>
        <option value="name">Sort: Customer Name</option>
        <option value="updated">Sort: Recently Active</option>
      </select>
      <button class="btn-outline" id="liveCustRefreshBtn" type="button">Refresh</button>
    </div>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Customer (Synthetic)</th>
            <th>IDs &amp; Branch</th>
            <th>Card Product</th>
            <th>Primary Segment</th>
            <th>3-Axis Behavior</th>
            <th class="num">Cycle Spend</th>
            <th class="num">Credit Limit</th>
            <th>Risk</th>
            <th>Opportunity</th>
            <th>Suggested Campaign / Offer</th>
            <th>Retention / Upsell Strategy</th>
          </tr>
        </thead>
        <tbody id="liveCustTableBody"></tbody>
      </table>
    </div>
  </section>

  <div class="modal-backdrop" id="liveCustomerDrawerModal" hidden>
    <div class="modal-card customer-drawer-card" role="dialog" aria-modal="true" aria-labelledby="liveCustDrawerTitle">
      <div class="modal-head">
        <div>
          <h2 id="liveCustDrawerTitle" style="margin:0;font-size:17px">Individual Customer Profile</h2>
          <div class="hint" id="liveCustDrawerSub"></div>
        </div>
        <button class="btn-outline" id="liveCustDrawerCloseBtn" type="button">Close</button>
      </div>
      <div id="liveCustDrawerBody"></div>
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
  let inspectorPublicUrl = "";
  let pgadminPublicUrl = "";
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
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "leg-chip";
      chip.dataset.segment = String(k);
      chip.title = `Inspect individual ${lbl(k)} customers in Live Customer DB (PostgreSQL)`;
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = colOf(k);
      const cnt = Number((counts && counts[k]) || 0);
      const pct = (cnt / total * 100).toFixed(0);
      chip.appendChild(dot);
      chip.appendChild(document.createTextNode(`${lbl(k)} (${cnt} · ${pct}%)`));
      chip.addEventListener("click", () => {
        if (typeof window.openLiveCustomerSegment === "function") {
          window.openLiveCustomerSegment(String(k));
        }
      });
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
      acctBtn.title = "Drill down to Customer View for this account";
      acctBtn.addEventListener("click", () => {
        const aid = String(ev.account_id || "");
        if (typeof window.openLiveAccountCustomer === "function") {
          window.openLiveAccountCustomer(aid);
        } else if (typeof window.openCustomerByAccount === "function") {
          window.openCustomerByAccount(aid);
        } else if (typeof window.applyFilter === "function") {
          window.applyFilter({ q: aid }, { jumpToCustomers: true });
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

      const acct = document.createElement("button");
      acct.type = "button";
      acct.className = "acct-link-btn mono";
      acct.textContent = String(a.account_id || "");
      acct.title = "Open Individual Customer Profile from PostgreSQL Customer DB";
      acct.addEventListener("click", () => {
        const aid = String(a.account_id || "");
        if (typeof window.openLiveAccountCustomer === "function") {
          window.openLiveAccountCustomer(aid);
        } else if (typeof window.openCustomerByAccount === "function") {
          window.openCustomerByAccount(aid);
        }
      });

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

    // Auth session, User Profile, Simulation Speedup, Daily Clearing & Tasks
    let currentUserProfile = null;
    let currentTaskFilter = "all";
    let cachedTasks = [];
    let openTaskId = null;

    const TXN_TYPE_LABELS = {
      "1010": "Debit Interest", "1020": "Credit Interest", "1030": "Retail Purchase",
      "1040": "Gambling", "1050": "Gaming Credit", "1060": "Late Fee", "1070": "Annual Fee",
      "1080": "Payment", "1090": "Payment Reversal", "1140": "ATM Cash", "1160": "TWINT",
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
    const makeAcctLink = (acctId) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "acct-link-btn";
      b.textContent = String(acctId || "—");
      b.title = "Drill down to Customer View for this account";
      b.addEventListener("click", () => {
        const aid = String(acctId || "");
        if (typeof window.openCustomerByAccount === "function") {
          window.openCustomerByAccount(aid);
        } else if (typeof window.applyFilter === "function") {
          window.applyFilter({ q: aid }, { jumpToCustomers: true });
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
      reviewVersion++;
      reviewPaused = false;
      $("pulsePause").textContent = "Pause updates";
      $("pulsePause").setAttribute("aria-pressed", "false");
      reviewData = null;
      $("pulseRows").textContent = "";
      $("pulseContent").hidden = true;
      $("pulseStatus").textContent = "Loading transaction analysis…";
      refreshReview();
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
      // Expandable Operator menu (Tasks, VLM Gate, Process Inspector, pgAdmin) stays hidden until signed in
      const opWrap = $("operatorMenuWrap");
      const opBtn = $("operatorMenuBtn");
      const opDrop = $("operatorMenuDropdown");
      const tasksTab = $("tab-tasks");
      const vlmTab = $("tab-vlm");
      const inspTab = $("tab-inspector");
      const pgadminTab = $("tab-pgadmin");
      if (opWrap) opWrap.hidden = !signedIn;
      if (opBtn) opBtn.hidden = !signedIn;
      if (!signedIn && opDrop) {
        opDrop.hidden = true;
        if (opBtn) opBtn.setAttribute("aria-expanded", "false");
      }
      if (tasksTab) tasksTab.hidden = !signedIn;
      if (vlmTab) vlmTab.hidden = !signedIn;
      if ($("vlmModeWorkspaceBtn")) {
        $("vlmModeWorkspaceBtn").disabled = !canPresent;
        $("vlmModeWorkspaceBtn").title = canPresent
          ? "Run prompt via Hermes Agent CLI in Workspace #3"
          : "Requires OPERATOR or ADMIN role";
      }
      if (inspTab) {
        if (inspectorPublicUrl) inspTab.href = inspectorPublicUrl;
        inspTab.hidden = !(signedIn && inspectorPublicUrl);
      }
      if (pgadminTab) {
        if (pgadminPublicUrl) pgadminTab.href = pgadminPublicUrl;
        pgadminTab.hidden = !(canPresent && pgadminPublicUrl);
      }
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
        openTaskId = null;
        cachedTasks = [];
        if ($("tasksListContainer")) $("tasksListContainer").textContent = "";
        if ($("taskDetailView")) $("taskDetailView").hidden = true;
        if ($("tasksListView")) $("tasksListView").hidden = false;
        const activePanel = document.querySelector(".tab-panel.active");
        if (activePanel && (activePanel.id === "panel-tasks" || activePanel.id === "panel-vlm")) {
          setTab("live", { updateUrl: true, replaceUrl: true });
        }
        resetVlmSessionUi();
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
        if ($("profTheme")) $("profTheme").value = selectedTheme;
        if ($("profSpeedup")) $("profSpeedup").value = String(p.default_speedup || 1);
        if ($("profNotes")) $("profNotes").value = p.notes || "";
      } else {
        if (title) title.textContent = "Sign In — Segment X Intelligence";
        if (loginView) loginView.hidden = false;
        if (profView) profView.hidden = true;
        if ($("authLoginError")) $("authLoginError").textContent = "";
      }
    };

    const closeAuthModal = () => {
      const bd = $("authModalBackdrop");
      if (bd) bd.hidden = true;
    };

    const refreshAuthMe = () => {
      fetch("/api/auth/me", { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (data && data.authenticated && data.user) {
            currentAuthUser = data.user;
            currentUserProfile = data.profile || null;
            if (currentUserProfile && currentUserProfile.theme) {
              applyProfileTheme(currentUserProfile.theme);
            }
          } else {
            currentAuthUser = null;
            currentUserProfile = null;
          }
          syncAuthUi();
          if (currentAuthUser) {
            refreshClearingStatus();
            refreshTasks();
            refreshVlmOverview();
            const reqTab = window.__requestedInitialTab;
            if (reqTab === "tasks" || reqTab === "vlm") {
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

    const setTaskBanner = (msg, isErr) => {
      const el = $("tasksStatusMsg");
      if (!el) return;
      el.hidden = !msg;
      el.textContent = msg;
      el.classList.toggle("is-error", !!isErr);
    };

    const setTaskDetailError = (msg) => {
      const el = $("taskDetailError");
      if (!el) return;
      el.hidden = !msg;
      el.textContent = msg || "";
    };

    const taskDecisionOptions = (t) => {
      if (t.task_definition_key === "resolve_clearing_exception") {
        return [
          ["MANUAL_MATCH", "Manual Match & Clear — confirm legitimate variance"],
          ["FORCE_CLEAR", "Force-Clear Variance — post clearing adjustment"],
          ["DISPUTE", "Open Merchant Dispute — raise acquirer chargeback"],
          ["REJECT", "Reject Record — hold and return to clearing queue"],
        ];
      }
      return [
        ["ESCALATE_FRAUD", "Escalate to Fraud Ops — card freeze / SOC review"],
        ["CONTACT_CUSTOMER", "Customer Outreach — early-warning / retention contact"],
        ["FALSE_POSITIVE", "Close — False Positive"],
        ["RESOLVED", "Mark Resolved"],
      ];
    };

    const taskContextSummary = (t) => {
      const vars = t.variables || {};
      if (t.task_definition_key === "resolve_clearing_exception") {
        const cnt = Array.isArray(vars.exceptionRecords) ? vars.exceptionRecords.length : (vars.exceptionCount || 1);
        const batch = vars.batchId || vars.clearingDate || "";
        return batch ? `Clearing · ${batch} (${cnt} exc)` : `Clearing Exception (${cnt} exc)`;
      }
      const sc = vars.scenario || "portfolio";
      const trig = vars.trigger || "";
      const alerts = vars.newAlertCount != null ? `${vars.newAlertCount} alerts` : "";
      return [sc, trig, alerts].filter(Boolean).join(" · ");
    };

    const closeTaskDetail = () => {
      openTaskId = null;
      setTaskDetailError("");
      if ($("taskDetailView")) $("taskDetailView").hidden = true;
      if ($("tasksListView")) $("tasksListView").hidden = false;
    };

    const doTaskAction = (t, action, bodyObj, { fromDetail = false } = {}) => {
      const submitBtn = $("taskCompleteSubmitBtn");
      if (fromDetail && submitBtn) submitBtn.disabled = true;
      setTaskDetailError("");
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
          if (action === "complete") {
            closeTaskDetail();
            setTaskBanner(`${t.name} completed (${(bodyObj && bodyObj.decision) || "RESOLVED"}).`, false);
          } else {
            setTaskBanner(`${t.name} ${verbs[action] || action}.`, false);
          }
          refreshTasks();
        })
        .catch(err => {
          const msg = `Task ${action} failed: ${err.message} (Responder/Operator/Admin required)`;
          if (fromDetail) setTaskDetailError(msg);
          else setTaskBanner(msg, true);
        })
        .finally(() => {
          if (submitBtn) submitBtn.disabled = false;
        });
    };

    const renderTaskDetail = (t, { preserveForm = false } = {}) => {
      const listView = $("tasksListView");
      const detView = $("taskDetailView");
      if (!t || !detView) return;
      openTaskId = t.id;
      if (listView) listView.hidden = true;
      detView.hidden = false;

      if ($("taskDetailTitle")) $("taskDetailTitle").textContent = t.name || "Human Task";
      if ($("taskDetailSub")) {
        $("taskDetailSub").textContent = t.task_definition_key === "resolve_clearing_exception"
          ? "Clearing Exception Reconciliation Front End"
          : "Portfolio Risk & Fraud Alert Review Front End";
      }

      const pill = $("taskDetailAssignPill");
      if (pill) {
        pill.className = `status-pill ${t.assignee ? "is-active" : ""}`;
        pill.textContent = t.assignee ? `Assigned: ${t.assignee}` : "Unassigned";
      }

      const claimBtn = $("taskDetailClaimBtn");
      if (claimBtn) {
        claimBtn.textContent = t.assignee ? "Unclaim" : "Claim";
        claimBtn.onclick = () => doTaskAction(t, t.assignee ? "unclaim" : "claim", {}, { fromDetail: true });
      }

      const procLink = $("taskDetailProcessLink");
      if (procLink) {
        if (t.process_instance_id && inspectorPublicUrl) {
          procLink.href = `${inspectorPublicUrl}/inspect/hackathon-flowable/${encodeURIComponent(t.process_instance_id)}`;
          procLink.hidden = false;
        } else {
          procLink.hidden = true;
        }
      }

      const metaEl = $("taskDetailMeta");
      if (metaEl) {
        metaEl.textContent = "";
        const tiles = [
          ["Task ID", t.id || "—"],
          ["Process Instance", t.process_instance_id || "—"],
          ["Opened", t.create_time ? `${fmtIsoUtc(t.create_time)} (${fmtAge(t.create_time)})` : "—"],
          ["Context", taskContextSummary(t) || "—"],
        ];
        tiles.forEach(([k, v]) => {
          const tile = document.createElement("div");
          tile.className = "task-detail-tile";
          const ke = document.createElement("div");
          ke.className = "k";
          ke.textContent = k;
          const ve = document.createElement("div");
          ve.className = "v mono";
          ve.textContent = String(v);
          tile.appendChild(ke);
          tile.appendChild(ve);
          metaEl.appendChild(tile);
        });
      }

      const descEl = $("taskDetailDesc");
      if (descEl) {
        descEl.textContent = t.description || "";
        descEl.hidden = !t.description;
      }

      const evEl = $("taskDetailEvidence");
      if (evEl) {
        evEl.textContent = "";
        const vars = t.variables || {};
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
          const h = document.createElement("div");
          h.style.fontWeight = "700";
          h.style.fontSize = "13px";
          h.style.marginBottom = "6px";
          h.textContent = `Exception Records (${excRows.length})`;
          evEl.appendChild(h);
          const scroll = document.createElement("div");
          scroll.className = "table-scroll";
          const tbl = document.createElement("table");
          tbl.className = "exc-table";
          const thead = document.createElement("thead");
          const hr = document.createElement("tr");
          ["Account", "Auth Code", "Auth CHF", "Clearing CHF", "Variance", "Merchant", "Reason"].forEach(col => {
            const th = document.createElement("th");
            th.textContent = col;
            hr.appendChild(th);
          });
          thead.appendChild(hr);
          tbl.appendChild(thead);
          const tb = document.createElement("tbody");
          excRows.slice(0, 20).forEach(ex => {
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
          scroll.appendChild(tbl);
          evEl.appendChild(scroll);
        } else {
          const domainKeys = Object.keys(vars).filter(
            k => vars[k] !== null && vars[k] !== "" && typeof vars[k] !== "object"
              && !["apiBaseUrl", "internalToken"].includes(k)
          );
          if (domainKeys.length) {
            const h = document.createElement("div");
            h.style.fontWeight = "700";
            h.style.fontSize = "13px";
            h.style.marginBottom = "6px";
            h.textContent = "Process Case Details";
            evEl.appendChild(h);
            const tbl = document.createElement("table");
            tbl.className = "exc-table";
            const tb = document.createElement("tbody");
            domainKeys.slice(0, 14).forEach(k => {
              const tr = document.createElement("tr");
              const td1 = document.createElement("td");
              td1.className = "mono";
              td1.style.color = "var(--muted)";
              td1.textContent = k;
              const td2 = document.createElement("td");
              td2.className = "mono";
              td2.textContent = String(vars[k]);
              tr.appendChild(td1);
              tr.appendChild(td2);
              tb.appendChild(tr);
            });
            tbl.appendChild(tb);
            evEl.appendChild(tbl);
          }
        }
      }

      if (!preserveForm) {
        setTaskDetailError("");
        const sel = $("taskDecisionSelect");
        if (sel) {
          sel.textContent = "";
          taskDecisionOptions(t).forEach(([val, lbl]) => {
            const o = document.createElement("option");
            o.value = val;
            o.textContent = lbl;
            sel.appendChild(o);
          });
        }
        if ($("taskCommentInput")) $("taskCommentInput").value = "";
      }

      const submitBtn = $("taskCompleteSubmitBtn");
      if (submitBtn) {
        submitBtn.textContent = t.assignee ? "Complete Task" : "Claim & Complete Task";
      }
    };

    const renderTasksList = (tasks) => {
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
      const scroll = document.createElement("div");
      scroll.className = "table-scroll";
      const tbl = document.createElement("table");
      tbl.className = "exc-table";
      const thead = document.createElement("thead");
      const hr = document.createElement("tr");
      ["Task", "Context", "Assignee", "Opened", "Actions"].forEach(col => {
        const th = document.createElement("th");
        th.textContent = col;
        hr.appendChild(th);
      });
      thead.appendChild(hr);
      tbl.appendChild(thead);

      const tb = document.createElement("tbody");
      tasks.forEach(t => {
        const tr = document.createElement("tr");

        const tdName = document.createElement("td");
        const strong = document.createElement("strong");
        strong.textContent = t.name || "Human Task";
        tdName.appendChild(strong);
        tr.appendChild(tdName);

        const tdCtx = document.createElement("td");
        tdCtx.className = "mono";
        tdCtx.style.color = "var(--muted)";
        tdCtx.textContent = taskContextSummary(t) || "—";
        tr.appendChild(tdCtx);

        const tdAss = document.createElement("td");
        const pill = document.createElement("span");
        pill.className = `status-pill ${t.assignee ? "is-active" : ""}`;
        pill.textContent = t.assignee ? t.assignee : "Unassigned";
        tdAss.appendChild(pill);
        tr.appendChild(tdAss);

        const tdOpen = document.createElement("td");
        tdOpen.className = "mono";
        tdOpen.textContent = t.create_time ? `${fmtAge(t.create_time)} · ${fmtIsoUtc(t.create_time)}` : "—";
        tr.appendChild(tdOpen);

        const tdAct = document.createElement("td");
        const acts = document.createElement("div");
        acts.className = "task-actions";

        const claimBtn = document.createElement("button");
        claimBtn.type = "button";
        claimBtn.className = "btn-outline";
        claimBtn.textContent = t.assignee ? "Unclaim" : "Claim";
        claimBtn.addEventListener("click", () => doTaskAction(t, t.assignee ? "unclaim" : "claim", {}));

        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "task-btn-primary";
        openBtn.textContent = "Open";
        openBtn.addEventListener("click", () => renderTaskDetail(t, { preserveForm: false }));

        acts.appendChild(claimBtn);
        acts.appendChild(openBtn);
        tdAct.appendChild(acts);
        tr.appendChild(tdAct);

        tb.appendChild(tr);
      });
      tbl.appendChild(tb);
      scroll.appendChild(tbl);
      box.appendChild(scroll);
    };

    if ($("taskDetailBackBtn")) $("taskDetailBackBtn").addEventListener("click", closeTaskDetail);
    if ($("taskDetailCancelBtn")) $("taskDetailCancelBtn").addEventListener("click", closeTaskDetail);
    if ($("taskCompleteForm")) {
      $("taskCompleteForm").addEventListener("submit", ev => {
        ev.preventDefault();
        const activeTask = cachedTasks.find(x => x.id === openTaskId);
        if (!activeTask) { closeTaskDetail(); return; }
        const decision = ($("taskDecisionSelect") && $("taskDecisionSelect").value) || "RESOLVED";
        const comment = ($("taskCommentInput") && $("taskCommentInput").value.trim()) || "";
        doTaskAction(activeTask, "complete", { decision, comment }, { fromDetail: true });
      });
    }

    refreshTasks = () => {
      if (!currentAuthUser) return;
      const qs = currentTaskFilter === "mine" ? "?mine=1" : (currentTaskFilter === "unassigned" ? "?unassigned=1" : "");
      fetch("/api/tasks" + qs, { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (!data) return;
          const tasks = data.tasks || [];
          cachedTasks = tasks;
          const badge = $("tasksTabBadge");
          if (badge) {
            badge.textContent = String(tasks.length);
            badge.hidden = tasks.length === 0;
          }
          syncOperatorMenuBadges();
          renderTasksList(tasks);
          if (openTaskId) {
            const updated = tasks.find(x => x.id === openTaskId);
            if (updated) {
              renderTaskDetail(updated, { preserveForm: true });
            } else {
              closeTaskDetail();
            }
          }
        })
        .catch(() => {});
    };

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
              applyProfileTheme(currentUserProfile.theme);
            }
            syncAuthUi();
            closeAuthModal();
            refreshClearingStatus();
            refreshTasks();
            refreshVlmOverview();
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
          theme: ($("profTheme") && $("profTheme").value) || selectedTheme,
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
            chooseTheme(currentUserProfile.theme);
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
            resetSessionTheme();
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
            setTimeout(refreshTasks, 1200);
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

    // ==================== VLM GATE & HERMES WORKSPACE TAB ====================
    let vlmMode = "chat";
    let vlmChatHistory = [];
    let vlmWorkspaceSessionId = "";
    let vlmPromptInFlight = false;
    let latestVlmOverview = null;

    const makeVlmTile = (label, value, sub, band) => {
      const d = document.createElement("div");
      d.className = "vlm-tile" + (band ? " " + band : "");
      const k = document.createElement("div");
      k.className = "k";
      if (band) {
        const b = document.createElement("span");
        b.className = "b";
        b.textContent = band === "good" ? "ok" : (band === "bad" ? "crit" : band);
        k.appendChild(b);
      }
      k.appendChild(document.createTextNode(String(label || "")));
      const v = document.createElement("div");
      v.className = "v";
      v.textContent = String(value != null ? value : "—");
      d.appendChild(k);
      d.appendChild(v);
      if (sub) {
        const s = document.createElement("div");
        s.className = "s";
        s.textContent = String(sub);
        d.appendChild(s);
      }
      return d;
    };

    const drawVlmFlowSvg = () => {
      const flowBox = $("vlmClusterFlow");
      if (!flowBox) return;
      const svg = flowBox.querySelector("svg.vlm-flow-svg");
      const srcEl = flowBox.querySelector(".vlm-flow-src");
      const midEl = flowBox.querySelector(".vlm-flow-mid");
      const nodeEls = flowBox.querySelectorAll(".vlm-flow-node");
      if (!svg || !srcEl || !midEl || !nodeEls.length) return;
      const midRect = midEl.getBoundingClientRect();
      if (midRect.width < 10 || midRect.height < 10) return;
      svg.setAttribute("viewBox", `0 0 ${Math.round(midRect.width)} ${Math.round(midRect.height)}`);
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      const srcRect = srcEl.getBoundingClientRect();
      const y0 = Math.max(8, Math.min(midRect.height - 8, srcRect.top + srcRect.height / 2 - midRect.top));
      const x1 = midRect.width;
      const c1 = Math.round(x1 * 0.44);
      const c2 = Math.round(x1 * 0.56);
      const svgNs = svg.namespaceURI || ($("bpmnSvg") && $("bpmnSvg").namespaceURI) || "";
      nodeEls.forEach(nel => {
        const nr = nel.getBoundingClientRect();
        const y1 = Math.max(8, Math.min(midRect.height - 8, nr.top + nr.height / 2 - midRect.top));
        const p = svgNs ? document.createElementNS(svgNs, "path") : document.createElement("path");
        const stateCls = nel.dataset.flowState || "idle";
        p.setAttribute("class", `vlm-flow-path ${stateCls}`);
        p.setAttribute("d", `M 0 ${y0.toFixed(1)} C ${c1} ${y0.toFixed(1)}, ${c2} ${y1.toFixed(1)}, ${x1} ${y1.toFixed(1)}`);
        svg.appendChild(p);
      });
    };

    const renderVlmOverview = (ov) => {
      latestVlmOverview = ov;
      const dot = $("vlmTabDot");
      const opDot = $("operatorMenuDot");
      const badge = $("vlmTabBadge");
      const statePill = $("vlmGateStatePill");
      const online = Boolean(ov && ov.online);
      if (dot) {
        dot.className = "live-dot " + (online ? "" : "offline");
      }
      if (opDot) {
        opDot.className = "live-dot " + (online ? "" : "offline");
      }
      const gpu = (ov && ov.gpu) || {};
      const gt = gpu.totals || {};
      const cl = (ov && ov.cluster) || {};
      const ct = cl.totals || {};
      const tp = cl.throughput || {};
      const st = (ov && ov.status) || {};
      const ws = (ov && ov.workspace) || {};
      const consumingN = Number(ct.nodes_consuming || 0);
      if (badge) {
        badge.textContent = String(consumingN);
        badge.hidden = consumingN <= 0;
      }
      syncOperatorMenuBadges();
      if (statePill) {
        statePill.textContent = online
          ? (consumingN > 0 ? `CONSUMING (${consumingN})` : "VLM GATE LIVE")
          : (ov && ov.configured ? "GATE OFFLINE" : "UNCONFIGURED");
      }

      // 1. Summary Totals KPI strip
      const totalsEl = $("vlmTotalsGrid");
      if (totalsEl) {
        totalsEl.textContent = "";
        const hostsTotal = Number(gt.hosts || (gpu.hosts || []).length || 0);
        const hostsOnline = Number(gt.online || 0);
        const routerMode = (st.router && st.router.mode) || "vlm-gate";
        const wsSummary = ws.online
          ? `${ws.branch || "HEAD"} @ ${ws.head_sha || "—"}`
          : (ws.configured ? "offline" : "not configured");
        const wsSub = ws.online
          ? ((ws.dirty_files && ws.dirty_files.length) ? `${ws.dirty_files.length} modified file(s)` : "clean working tree")
          : (ws.error || "");
        [
          makeVlmTile("Hosts Online", `${hostsOnline} / ${hostsTotal}`, "vlm-gate workers", hostsOnline > 0 && hostsOnline === hostsTotal ? "good" : (hostsOnline > 0 ? "warn" : "bad")),
          makeVlmTile("GPU Power (Online)", `${Number(gt.gpu_w || 0).toFixed(1)} W`, "live draw", online ? "good" : ""),
          makeVlmTile("System Power Est.", `${Number(gt.system_w || 0).toFixed(1)} W`, "online nodes", ""),
          makeVlmTile("Gate Router", routerMode, `lanes: operator=${st.priority ?? 0}, agent=${st.agent_priority ?? 0.5}`, online ? "good" : ""),
          makeVlmTile("Workspace #3 (Hermes)", wsSummary, wsSub, ws.online ? "good" : (ws.configured ? "warn" : "")),
        ].forEach(t => totalsEl.appendChild(t));
      }

      // 2. Populate Model & Host selectors without clobbering active user selection
      const mSel = $("vlmModelSelect");
      if (mSel && Array.isArray(ov && ov.models) && ov.models.length) {
        const prev = mSel.value;
        const ids = ov.models.map(m => String(m.id));
        if (!ids.includes("auto")) ids.push("auto");
        mSel.textContent = "";
        ids.forEach(id => {
          const o = document.createElement("option");
          o.value = id;
          o.textContent = id === "auto" ? "auto (gate resident)" : id;
          mSel.appendChild(o);
        });
        mSel.value = ids.includes(prev) ? prev : ids[0];
      }

      const nodes = Array.isArray(cl.nodes) && cl.nodes.length
        ? cl.nodes
        : (Array.isArray(st.hosts) ? st.hosts : []);
      const hSel = $("vlmHostSelect");
      if (hSel) {
        const prevH = hSel.value;
        const hostIds = ["auto", ...nodes.map(n => String(n.host)).filter(Boolean)];
        hSel.textContent = "";
        hostIds.forEach(hid => {
          const o = document.createElement("option");
          o.value = hid;
          const nObj = nodes.find(x => x.host === hid);
          o.textContent = hid === "auto"
            ? "auto (priority gate)"
            : `${hid}${nObj && nObj.label ? " · " + nObj.label : ""}`;
          hSel.appendChild(o);
        });
        hSel.value = hostIds.includes(prevH) ? prevH : "auto";
      }

      // 3. Cluster Queue Tiles, Lanes & SVG Consumption Flow
      const cTiles = $("vlmClusterTiles");
      const cLanes = $("vlmClusterLanes");
      const cFlow = $("vlmClusterFlow");
      const cPills = $("vlmClusterPills");
      const fl = cl.flap || {};
      const cq = fl.cluster_queue || {};
      const dr = cl.drain || {};
      if (cPills) {
        cPills.textContent = "";
        const p1 = document.createElement("span");
        p1.className = "status-pill";
        p1.textContent = fl.online ? (fl.armed === false ? "DISARMED" : "ARMED") : (online ? "GATE LIVE" : "OFFLINE");
        const p2 = document.createElement("span");
        p2.className = "status-pill";
        p2.textContent = String(dr.phase || (consumingN > 0 ? "running" : "idle")).toUpperCase();
        cPills.appendChild(p1);
        cPills.appendChild(p2);
      }
      if (cTiles) {
        cTiles.textContent = "";
        const tpVal = tp.gen_tok_s != null ? `${Number(tp.gen_tok_s).toFixed(1)} tok/s` : "—";
        const tpSub = tp.nodes_online != null
          ? `${tp.nodes_measured ?? 0}/${tp.nodes_online} nodes measured`
          : "priority gate throughput";
        [
          makeVlmTile("Total Queued", String(ct.waiting ?? 0), `drain ${ct.drain_waiting ?? 0} + DB ${ct.cluster_queued ?? 0} + gates ${ct.gate_pending ?? 0}`, (ct.waiting || 0) > 0 ? "good" : ""),
          makeVlmTile("Drain Backlog", String(ct.drain_waiting ?? 0), `staged ${dr.staged_waiting ?? 0} · library ${dr.library_waiting ?? 0}`, ""),
          makeVlmTile("Cluster DB Queue", fl.online ? `${cq.queued ?? 0} / ${cq.claimed ?? 0}` : "0 / 0", fl.online ? `done ${cq.done ?? 0}` : "direct gate mode", fl.online ? "good" : ""),
          makeVlmTile("Nodes Consuming", `${consumingN} / ${ct.nodes_total ?? nodes.length}`, `${ct.nodes_online ?? nodes.filter(n => n.online).length} online`, consumingN > 0 ? "good" : ""),
          makeVlmTile("Cluster Throughput", tpVal, tpSub, tp.gen_tok_s != null ? "good" : ""),
        ].forEach(t => cTiles.appendChild(t));
      }
      if (cLanes) {
        cLanes.textContent = "";
        const byLane = cq.queuedByLane || {};
        const sumGate = (lk) => nodes.reduce((acc, n) => acc + Number(((n.depth || {})[lk]) || 0), 0);
        [
          ["PROD", byLane.PROD ?? sumGate("prod")],
          ["OPERATOR", byLane.OPERATOR ?? sumGate("operator")],
          ["AGENT", byLane.AGENT ?? sumGate("agent")],
          ["STAGED", dr.staged_waiting ?? byLane.STAGED ?? 0],
          ["STUDY", byLane.STUDY ?? sumGate("study")],
          ["BATCH", byLane.BATCH ?? sumGate("batch")],
        ].forEach(([lbl, val]) => {
          const chip = document.createElement("span");
          chip.className = "vlm-lane-chip";
          chip.appendChild(document.createTextNode(lbl + " "));
          const b = document.createElement("b");
          b.textContent = String(val ?? 0);
          chip.appendChild(b);
          cLanes.appendChild(chip);
        });
      }
      if (cFlow) {
        cFlow.textContent = "";
        if (!nodes.length) {
          const em = document.createElement("div");
          em.className = "live-empty";
          em.textContent = (ov && ov.error) ? `VLM Gate unreachable: ${ov.error}` : "No VLM Gate worker nodes reported.";
          cFlow.appendChild(em);
        } else {
          const src = document.createElement("div");
          src.className = "vlm-flow-src";
          const stTitle = document.createElement("div");
          stTitle.className = "src-title";
          stTitle.textContent = "VLM Priority Gate";
          const stBig = document.createElement("div");
          const activeTotal = Number(ct.waiting || 0) + Number(ct.in_flight || consumingN || 0);
          stBig.className = "src-big" + (activeTotal > 0 ? " active" : "");
          stBig.textContent = String(activeTotal);
          const stSub = document.createElement("div");
          stSub.className = "src-sub";
          stSub.textContent = `${ct.waiting ?? 0} queued · ${ct.in_flight ?? consumingN} in flight`;
          src.appendChild(stTitle);
          src.appendChild(stBig);
          src.appendChild(stSub);

          const mid = document.createElement("div");
          mid.className = "vlm-flow-mid";
          const svgNs = ($("bpmnSvg") && $("bpmnSvg").namespaceURI) || "";
          const svg = svgNs ? document.createElementNS(svgNs, "svg") : document.createElement("svg");
          svg.setAttribute("class", "vlm-flow-svg");
          mid.appendChild(svg);

          const right = document.createElement("div");
          right.className = "vlm-flow-nodes";
          nodes.forEach(n => {
            const state = !n.online ? "offline" : (n.consuming ? "consuming" : (n.leased_by ? "leased" : "idle"));
            const card = document.createElement("div");
            card.className = `vlm-flow-node ${state}`;
            card.dataset.flowState = state;

            const top = document.createElement("div");
            top.className = "vlm-fn-top";
            const nm = document.createElement("span");
            nm.className = "vlm-fn-name";
            nm.textContent = `${n.host}${n.label ? " · " + n.label : ""}`;
            const badgeEl = document.createElement("span");
            badgeEl.className = "status-pill";
            badgeEl.textContent = state.toUpperCase();
            top.appendChild(nm);
            top.appendChild(badgeEl);

            const meta = document.createElement("div");
            meta.className = "vlm-fn-meta";
            const resSpan = document.createElement("span");
            resSpan.className = "vlm-fn-res";
            resSpan.textContent = n.resident || "idle";
            meta.appendChild(resSpan);
            if (n.gen_tok_s != null) {
              const tpsSpan = document.createElement("span");
              tpsSpan.className = "vlm-fn-tps";
              tpsSpan.textContent = `${Number(n.gen_tok_s).toFixed(1)} tok/s`;
              meta.appendChild(tpsSpan);
            }
            if (n.in_flight_lane) {
              const lnSpan = document.createElement("span");
              lnSpan.textContent = `lane: ${n.in_flight_lane}`;
              meta.appendChild(lnSpan);
            }
            if (n.temp_c != null) {
              const tSpan = document.createElement("span");
              tSpan.textContent = `${n.temp_c}°C · GPU ${n.util_gpu ?? 0}%`;
              meta.appendChild(tSpan);
            }

            card.appendChild(top);
            card.appendChild(meta);
            if (n.mem_total_mib) {
              const pct = Math.max(0, Math.min(100, Math.round((Number(n.mem_used_mib || 0) / Number(n.mem_total_mib)) * 100)));
              const bar = document.createElement("div");
              bar.className = "vlm-ubar";
              const fill = document.createElement("span");
              fill.style.width = `${pct}%`;
              bar.appendChild(fill);
              card.appendChild(bar);
            }
            right.appendChild(card);
          });

          cFlow.appendChild(src);
          cFlow.appendChild(mid);
          cFlow.appendChild(right);
          requestAnimationFrame(drawVlmFlowSvg);
        }
      }

      // 4. Workspace #3 status bar
      updateVlmWorkspaceBar(ws);

      // 5. Per-Host GPU Cards
      const hostsEl = $("vlmHostsGrid");
      if (hostsEl) {
        hostsEl.textContent = "";
        const gHosts = Array.isArray(gpu.hosts) && gpu.hosts.length ? gpu.hosts : nodes;
        if (!gHosts.length) {
          const em = document.createElement("div");
          em.className = "live-empty";
          em.textContent = "No GPU hosts configured.";
          hostsEl.appendChild(em);
        } else {
          gHosts.forEach(h => {
            const hc = document.createElement("div");
            hc.className = "vlm-host-card" + (h.online ? "" : " offline");
            const hh = document.createElement("div");
            hh.className = "vlm-host-head";
            const hTitle = document.createElement("strong");
            hTitle.textContent = `${h.host}${h.label ? " · " + h.label : ""}`;
            const hPill = document.createElement("span");
            hPill.className = "status-pill";
            hPill.textContent = h.online ? "LIVE" : "OFFLINE";
            hh.appendChild(hTitle);
            hh.appendChild(hPill);
            hc.appendChild(hh);

            const tg = document.createElement("div");
            tg.className = "vlm-grid";
            const tiles = Array.isArray(h.tiles) && h.tiles.length
              ? h.tiles
              : [
                  { label: "GPU temp", value: h.temp_c != null ? `${h.temp_c} °C` : "—", band: "good" },
                  { label: "GPU util", value: h.util_gpu != null ? `${h.util_gpu} %` : "—", band: "good" },
                  { label: "VRAM", value: h.mem_total_mib ? `${h.mem_used_mib ?? 0} / ${h.mem_total_mib} MiB` : "—", band: "good" },
                  { label: "Power", value: h.power_w != null ? `${h.power_w} W` : "—", band: "good" },
                ];
            tiles.forEach(t => tg.appendChild(makeVlmTile(t.label, t.value, t.sub, t.band)));
            hc.appendChild(tg);
            hostsEl.appendChild(hc);
          });
        }
      }
    };

    const updateVlmWorkspaceBar = (ws) => {
      const wsBar = $("vlmWorkspaceBar");
      const wsTxt = $("vlmWsStatusTxt");
      if (!wsBar || !wsTxt) return;
      wsBar.hidden = vlmMode !== "workspace";
      if (!ws || !ws.configured) {
        wsTxt.textContent = "not configured";
        return;
      }
      if (!ws.online) {
        wsTxt.textContent = `offline (${ws.error || "unreachable"})`;
        return;
      }
      const dirtyN = Array.isArray(ws.dirty_files) ? ws.dirty_files.length : 0;
      const dirtyLbl = dirtyN > 0 ? `${dirtyN} changed (${ws.dirty_files.slice(0, 3).join(", ")})` : "clean";
      wsTxt.textContent = `${ws.branch || "HEAD"} @ ${ws.head_sha || "—"} · ${dirtyLbl} · ${ws.hermes_version || "hermes"}`;
    };

    function refreshVlmOverview() {
      if (!currentAuthUser) return;
      fetch("/api/vlm/overview", { credentials: "same-origin", cache: "no-store" })
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (data) renderVlmOverview(data);
        })
        .catch(() => {});
    }

    const setVlmMode = (nextMode) => {
      if (nextMode === "workspace" && !(currentAuthUser && currentAuthUser.can_present)) {
        return;
      }
      vlmMode = nextMode === "workspace" ? "workspace" : "chat";
      if ($("vlmModeChatBtn")) $("vlmModeChatBtn").classList.toggle("active", vlmMode === "chat");
      if ($("vlmModeWorkspaceBtn")) $("vlmModeWorkspaceBtn").classList.toggle("active", vlmMode === "workspace");
      if ($("vlmWorkspaceBar")) $("vlmWorkspaceBar").hidden = vlmMode !== "workspace";
      if ($("vlmWsDiffPre") && vlmMode !== "workspace") $("vlmWsDiffPre").hidden = true;
      if ($("vlmPromptInput")) {
        $("vlmPromptInput").placeholder = vlmMode === "workspace"
          ? "Ask Hermes Agent to inspect files, run tests, or make changes in Workspace #3 (Ctrl+Enter to send)..."
          : "Ask VLM Gate a question (Ctrl+Enter to send)...";
      }
      if ($("vlmSendBtn") && !vlmPromptInFlight) {
        $("vlmSendBtn").textContent = vlmMode === "workspace" ? "Run in Workspace (Hermes)" : "Send to VLM Gate";
      }
      if (latestVlmOverview && latestVlmOverview.workspace) {
        updateVlmWorkspaceBar(latestVlmOverview.workspace);
      }
    };

    const appendVlmTranscriptMsg = (role, text, metaItems, isError) => {
      const box = $("vlmChatTranscript");
      if (!box) return;
      const emptyEl = $("vlmChatEmpty");
      if (emptyEl) emptyEl.hidden = true;
      const div = document.createElement("div");
      div.className = `vlm-msg ${role}` + (isError ? " error" : "");
      div.textContent = String(text || "");
      if (Array.isArray(metaItems) && metaItems.length) {
        const meta = document.createElement("div");
        meta.className = "vlm-msg-meta";
        metaItems.filter(Boolean).forEach(item => {
          const sp = document.createElement("span");
          sp.textContent = String(item);
          meta.appendChild(sp);
        });
        div.appendChild(meta);
      }
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    };

    function resetVlmSessionUi() {
      vlmChatHistory = [];
      vlmWorkspaceSessionId = "";
      latestVlmOverview = null;
      const box = $("vlmChatTranscript");
      if (box) {
        box.textContent = "";
        const em = document.createElement("div");
        em.className = "live-empty";
        em.id = "vlmChatEmpty";
        em.textContent = "Send a prompt below to query the VLM Gate or run Hermes Agent in Workspace #3.";
        box.appendChild(em);
      }
      if ($("vlmWsDiffPre")) {
        $("vlmWsDiffPre").textContent = "";
        $("vlmWsDiffPre").hidden = true;
      }
      if ($("vlmRunStateLbl")) $("vlmRunStateLbl").textContent = "idle";
    }

    if ($("vlmRefreshBtn")) $("vlmRefreshBtn").addEventListener("click", refreshVlmOverview);
    if ($("vlmModeChatBtn")) $("vlmModeChatBtn").addEventListener("click", () => setVlmMode("chat"));
    if ($("vlmModeWorkspaceBtn")) $("vlmModeWorkspaceBtn").addEventListener("click", () => setVlmMode("workspace"));
    if ($("vlmClearChatBtn")) $("vlmClearChatBtn").addEventListener("click", resetVlmSessionUi);

    document.querySelectorAll("[data-vlm-preset]").forEach(btn => {
      btn.addEventListener("click", () => {
        const raw = String(btn.dataset.vlmPreset || "");
        const colon = raw.indexOf(":");
        const targetMode = colon > 0 ? raw.slice(0, colon) : "chat";
        const promptTxt = colon > 0 ? raw.slice(colon + 1) : raw;
        if (targetMode === "workspace" && !(currentAuthUser && currentAuthUser.can_present)) {
          appendVlmTranscriptMsg("assistant", "Hermes Workspace Agent mode requires OPERATOR or ADMIN sign-in.", [], true);
          return;
        }
        setVlmMode(targetMode);
        if ($("vlmPromptInput")) {
          $("vlmPromptInput").value = promptTxt;
          $("vlmPromptInput").focus();
        }
      });
    });

    if ($("vlmWsDiffBtn")) {
      $("vlmWsDiffBtn").addEventListener("click", () => {
        const pre = $("vlmWsDiffPre");
        if (!pre) return;
        if (!pre.hidden) { pre.hidden = true; return; }
        fetch("/api/vlm/workspace/action", {
          method: "POST",
          credentials: "same-origin",
          headers: buildAuthHeaders(),
          body: JSON.stringify({ action: "diff" })
        })
          .then(r => r.json().then(j => ({ ok: r.ok, body: j })))
          .then(res => {
            if (!res.ok) throw new Error(res.body.error || "Failed to load diff");
            pre.textContent = res.body.diff || "(No uncommitted changes in Workspace #3.)";
            pre.hidden = false;
            if (res.body.workspace) updateVlmWorkspaceBar({ configured: true, ...res.body.workspace });
          })
          .catch(err => appendVlmTranscriptMsg("assistant", "Workspace diff failed: " + err.message, [], true));
      });
    }

    if ($("vlmWsResetBtn")) {
      $("vlmWsResetBtn").addEventListener("click", () => {
        fetch("/api/vlm/workspace/action", {
          method: "POST",
          credentials: "same-origin",
          headers: buildAuthHeaders(),
          body: JSON.stringify({ action: "reset" })
        })
          .then(r => r.json().then(j => ({ ok: r.ok, body: j })))
          .then(res => {
            if (!res.ok) throw new Error(res.body.error || "Reset failed");
            if ($("vlmWsDiffPre")) $("vlmWsDiffPre").hidden = true;
            if (res.body.workspace) updateVlmWorkspaceBar({ configured: true, ...res.body.workspace });
            appendVlmTranscriptMsg("assistant", "Workspace #3 uncommitted edits reset cleanly to HEAD.", ["git checkout -- ."]);
            refreshVlmOverview();
          })
          .catch(err => appendVlmTranscriptMsg("assistant", "Workspace reset failed: " + err.message, [], true));
      });
    }

    const submitVlmPrompt = () => {
      if (vlmPromptInFlight || !currentAuthUser) return;
      const inp = $("vlmPromptInput");
      if (!inp) return;
      const text = inp.value.trim();
      if (!text) return;
      const model = ($("vlmModelSelect") && $("vlmModelSelect").value) || "auto";
      const host = ($("vlmHostSelect") && $("vlmHostSelect").value) || "auto";

      inp.value = "";
      vlmPromptInFlight = true;
      const sendBtn = $("vlmSendBtn");
      const stateLbl = $("vlmRunStateLbl");
      if (sendBtn) {
        sendBtn.disabled = true;
        sendBtn.textContent = vlmMode === "workspace" ? "Hermes running..." : "Querying VLM Gate...";
      }
      if (stateLbl) stateLbl.textContent = vlmMode === "workspace" ? "hermes agent active..." : "vlm-gate in flight...";

      appendVlmTranscriptMsg(
        "user",
        text,
        [vlmMode === "workspace" ? "mode: hermes-workspace-3" : `mode: vlm-gate (${host})`, `model: ${model}`],
        false
      );

      let payload;
      if (vlmMode === "workspace") {
        payload = { mode: "workspace", model, prompt: text, session_id: vlmWorkspaceSessionId };
      } else {
        vlmChatHistory.push({ role: "user", content: text });
        payload = { mode: "chat", model, host, messages: vlmChatHistory.slice(-24) };
      }

      // Poll overview faster while request is running so live GPU CONSUMING animation updates
      const fastPoll = setInterval(refreshVlmOverview, 1500);
      setTimeout(refreshVlmOverview, 350);

      fetch("/api/vlm/prompt", {
        method: "POST",
        credentials: "same-origin",
        headers: buildAuthHeaders(),
        body: JSON.stringify(payload)
      })
        .then(r => r.json().then(j => ({ ok: r.ok, status: r.status, body: j })))
        .then(res => {
          if (!res.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
          const b = res.body;
          if (b.mode === "workspace") {
            if (b.session_id) vlmWorkspaceSessionId = b.session_id;
            const ws = b.workspace || {};
            const dirtyCnt = Array.isArray(ws.dirty_files) ? ws.dirty_files.length : 0;
            appendVlmTranscriptMsg(
              "assistant",
              b.reply,
              [
                "Hermes Agent · Workspace #3",
                ws.branch ? `${ws.branch}@${ws.head_sha || ""}` : "",
                dirtyCnt > 0 ? `${dirtyCnt} file(s) modified` : "working tree clean",
                b.duration_ms != null ? `${(b.duration_ms / 1000).toFixed(1)}s` : "",
                b.session_id ? `session: ${b.session_id}` : "",
              ],
              false
            );
            updateVlmWorkspaceBar({ configured: true, ...ws });
          } else {
            vlmChatHistory.push({ role: "assistant", content: b.reply || "" });
            const gm = b.gate_meta || {};
            const us = b.usage || {};
            appendVlmTranscriptMsg(
              "assistant",
              b.reply,
              [
                gm.host ? `node: ${gm.host}` : "",
                gm.resident ? `resident: ${gm.resident}` : "",
                gm.lane ? `lane: ${gm.lane}` : "",
                gm.gen_tok_s != null ? `${Number(gm.gen_tok_s).toFixed(1)} tok/s` : "",
                us.total_tokens ? `${us.total_tokens} tok` : "",
                b.duration_ms != null ? `${(b.duration_ms / 1000).toFixed(2)}s` : "",
              ],
              false
            );
          }
        })
        .catch(err => {
          if (vlmMode === "chat" && vlmChatHistory.length && vlmChatHistory[vlmChatHistory.length - 1].role === "user") {
            vlmChatHistory.pop();
          }
          appendVlmTranscriptMsg("assistant", "Error: " + err.message, [], true);
        })
        .finally(() => {
          clearInterval(fastPoll);
          vlmPromptInFlight = false;
          if (sendBtn) {
            sendBtn.disabled = false;
            sendBtn.textContent = vlmMode === "workspace" ? "Run in Workspace (Hermes)" : "Send to VLM Gate";
          }
          if (stateLbl) stateLbl.textContent = "idle";
          refreshVlmOverview();
        });
    };

    if ($("vlmPromptForm")) {
      $("vlmPromptForm").addEventListener("submit", ev => {
        ev.preventDefault();
        submitVlmPrompt();
      });
    }
    if ($("vlmPromptInput")) {
      $("vlmPromptInput").addEventListener("keydown", ev => {
        if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) {
          ev.preventDefault();
          submitVlmPrompt();
        }
      });
    }
    window.addEventListener("resize", () => {
      const p = $("panel-vlm");
      if (p && p.classList.contains("active")) drawVlmFlowSvg();
    });
    setInterval(() => {
      const p = $("panel-vlm");
      if (currentAuthUser && p && p.classList.contains("active") && !document.hidden && !vlmPromptInFlight) {
        refreshVlmOverview();
      }
    }, 5000);

    // ==================== EXPANDABLE OPERATOR MENU INTERACTIONS ====================
    function closeOperatorMenu() {
      const drop = $("operatorMenuDropdown");
      const trig = $("operatorMenuBtn");
      if (drop) drop.hidden = true;
      if (trig) trig.setAttribute("aria-expanded", "false");
    }

    function syncOperatorMenuBadges() {
      const opBadge = $("operatorMenuBadge");
      if (!opBadge) return;
      const tCnt = Array.isArray(cachedTasks) ? cachedTasks.length : 0;
      const vCnt = Number((((latestVlmOverview && latestVlmOverview.cluster) || {}).totals || {}).nodes_consuming || 0);
      const total = tCnt + vCnt;
      opBadge.textContent = String(total);
      opBadge.hidden = total <= 0;
    }

    const opBtnEl = $("operatorMenuBtn");
    const opDropEl = $("operatorMenuDropdown");
    const opWrapEl = $("operatorMenuWrap");
    if (opBtnEl && opDropEl) {
      opBtnEl.addEventListener("click", ev => {
        ev.stopPropagation();
        const nextOpen = opDropEl.hidden;
        opDropEl.hidden = !nextOpen;
        opBtnEl.setAttribute("aria-expanded", nextOpen ? "true" : "false");
      });
      opDropEl.addEventListener("click", ev => {
        const hit = ev.target && typeof ev.target.closest === "function" ? ev.target.closest(".tab-btn") : null;
        if (hit) closeOperatorMenu();
      });
      document.addEventListener("click", ev => {
        if (!opDropEl.hidden && opWrapEl && !opWrapEl.contains(ev.target)) {
          closeOperatorMenu();
        }
      });
      document.addEventListener("keydown", ev => {
        if (ev.key === "Escape" && !opDropEl.hidden) {
          closeOperatorMenu();
          opBtnEl.focus();
        }
      });
    }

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

  const LIVE_DB_OPTION_VAL = "__LIVE_CUSTOMER_DB__";
  let liveCustAbortCtrl = null;
  let liveCustDebounceTimer = null;
  let liveCustModeActive = false;

  function makePillEl(code) {
    const span = document.createElement("span");
    span.className = "pill";
    const c = colOf(code);
    span.style.background = c + "22";
    span.style.color = c;
    span.style.border = "1px solid " + c + "55";
    span.textContent = lbl(code);
    return span;
  }

  function hoistLiveCustomerDbPanel() {
    const panel = $("liveCustomerDbPanel");
    const custTabPanel = $("panel-customers");
    if (panel && custTabPanel && panel.parentNode !== custTabPanel) {
      custTabPanel.insertBefore(panel, custTabPanel.firstChild);
    }
  }

  function setLiveCustomerDbMode(on, { segment = null } = {}) {
    liveCustModeActive = !!on;
    hoistLiveCustomerDbPanel();
    const panel = $("liveCustomerDbPanel");
    if (panel) panel.hidden = !liveCustModeActive;
    const dsSel = $("dsSelect");
    if (dsSel && liveCustModeActive && dsSel.value !== LIVE_DB_OPTION_VAL) {
      dsSel.value = LIVE_DB_OPTION_VAL;
    }
    if (segment !== null) {
      const segSel = $("liveCustSegFilter");
      if (segSel) segSel.value = segment || "";
    }
    if (liveCustModeActive) {
      fetchLiveCustomers();
    }
  }

  function fetchLiveCustomers() {
    if (!liveEnabled) return;
    if (liveCustAbortCtrl) liveCustAbortCtrl.abort();
    liveCustAbortCtrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    const q = ($("liveCustSearchInput") && $("liveCustSearchInput").value.trim()) || "";
    const seg = ($("liveCustSegFilter") && $("liveCustSegFilter").value) || "";
    const sort = ($("liveCustSortSelect") && $("liveCustSortSelect").value) || "spend";
    const params = new URLSearchParams({ limit: "50", offset: "0", sort, dir: sort === "name" ? "asc" : "desc" });
    if (seg) params.set("segment", seg);
    if (q) params.set("q", q.slice(0, 100));
    const tbody = $("liveCustTableBody");
    const hint = $("liveCustSummaryHint");
    fetch("/api/customers?" + params.toString(), {
      cache: "no-store",
      signal: liveCustAbortCtrl ? liveCustAbortCtrl.signal : undefined
    })
      .then(r => (r && r.ok ? r.json() : null))
      .then(data => {
        if (!data || !tbody) return;
        tbody.textContent = "";
        if (hint) {
          hint.textContent = `Showing ${data.customers.length} of ${data.total} PostgreSQL customers (100% synthetic demo records) · Click any row to open Individual Customer Profile`;
        }
        if (!data.customers.length) {
          const tr = document.createElement("tr");
          const td = document.createElement("td");
          td.colSpan = 11;
          td.className = "hint";
          td.textContent = "No matching customers in PostgreSQL Customer DB.";
          tr.appendChild(td);
          tbody.appendChild(tr);
          return;
        }
        for (const c of data.customers) {
          const tr = document.createElement("tr");
          tr.className = "live-cust-row";
          tr.addEventListener("click", () => openLiveCustomerDrawerById(String(c.customer_id || "")));

          const tdName = document.createElement("td");
          const nmStrong = document.createElement("strong");
          nmStrong.textContent = String(c.full_name || c.customer_id || "");
          tdName.appendChild(nmStrong);
          if (c.is_synthetic) {
            const sp = document.createElement("span");
            sp.className = "synth-pill";
            sp.style.marginLeft = "6px";
            sp.textContent = "SYNTHETIC";
            tdName.appendChild(sp);
          }
          const emDiv = document.createElement("div");
          emDiv.className = "hint";
          emDiv.textContent = String(c.email || "");
          tdName.appendChild(emDiv);

          const tdIds = document.createElement("td");
          const idLine = document.createElement("div");
          idLine.className = "mono";
          idLine.textContent = `${String(c.customer_id || "")} · ${String(c.primary_account_id || "")}`;
          const brLine = document.createElement("div");
          brLine.className = "hint";
          brLine.textContent = `${String(c.city || c.branch_code || "")} (${String(c.branch_code || "")} · ${String(c.language_code || "")}) · ${Number(c.account_count || 1)} acct / ${Number(c.card_count || 1)} card`;
          tdIds.appendChild(idLine);
          tdIds.appendChild(brLine);

          const tdProd = document.createElement("td");
          const prodTag = document.createElement("span");
          prodTag.className = "synth-pill";
          const cProd = String(c.primary_product || "Classic");
          prodTag.textContent = c.upgrade_target_product
            ? `${cProd} -> ${String(c.upgrade_target_product)}`
            : cProd;
          tdProd.appendChild(prodTag);

          const tdSeg = document.createElement("td");
          tdSeg.appendChild(makePillEl(String(c.customer_segment || "DINING_EVERYDAY")));

          const tdAxes = document.createElement("td");
          [c.payment_class, c.spend_persona, c.trajectory_class].forEach((ax, idx) => {
            if (!ax) return;
            if (idx > 0) tdAxes.appendChild(document.createTextNode(" "));
            tdAxes.appendChild(makePillEl(String(ax)));
          });

          const tdSpend = document.createElement("td");
          tdSpend.className = "num";
          tdSpend.textContent = fmtChf(Number(c.cycle_spend_chf || 0));

          const tdLim = document.createElement("td");
          tdLim.className = "num";
          tdLim.textContent = fmtChf(Number(c.total_credit_limit_chf || 0));

          const tdRisk = document.createElement("td");
          tdRisk.style.whiteSpace = "normal";
          tdRisk.style.minWidth = "175px";
          tdRisk.textContent = String(c.risk || c.risk_or_opportunity || "");

          const tdOpp = document.createElement("td");
          tdOpp.style.whiteSpace = "normal";
          tdOpp.style.minWidth = "175px";
          tdOpp.textContent = String(c.opportunity || "");

          const tdOffer = document.createElement("td");
          tdOffer.style.whiteSpace = "normal";
          tdOffer.style.minWidth = "185px";
          const offSpan = document.createElement("strong");
          const hasExplicitOffer = Object.prototype.hasOwnProperty.call(c, "campaign_offer");
          offSpan.textContent = String(hasExplicitOffer ? (c.campaign_offer ?? "") : (c.recommended_action || ""));
          tdOffer.appendChild(offSpan);

          const tdStrat = document.createElement("td");
          tdStrat.style.whiteSpace = "normal";
          tdStrat.style.minWidth = "185px";
          tdStrat.className = "hint";
          tdStrat.textContent = String(c.retention_upsell_strategy || "");

          [tdName, tdIds, tdProd, tdSeg, tdAxes, tdSpend, tdLim, tdRisk, tdOpp, tdOffer, tdStrat].forEach(cell => tr.appendChild(cell));
          tbody.appendChild(tr);
        }
      })
      .catch(() => {});
  }

  function renderCustomerDrawerDom(detail) {
    const modal = $("liveCustomerDrawerModal");
    const titleEl = $("liveCustDrawerTitle");
    const subEl = $("liveCustDrawerSub");
    const bodyEl = $("liveCustDrawerBody");
    if (!modal || !bodyEl || !detail || !detail.customer) return;
    const c = detail.customer;
    const fullName = `${String(c.first_name || "")} ${String(c.family_name || "")}`.trim() || String(c.customer_id || "");
    if (titleEl) titleEl.textContent = `${fullName} · ${String(c.customer_id || "")}`;
    if (subEl) {
      subEl.textContent = `${String(c.city || "")} (${String(c.branch_code || "")} · ${String(c.language_code || "")}) · ${String(c.email || "")} · ${String(c.phone || "")}`;
    }
    bodyEl.textContent = "";

    // Top classification & action summary
    const topBox = document.createElement("div");
    topBox.className = "task-form-box";
    topBox.style.marginBottom = "12px";
    const badgesRow = document.createElement("div");
    badgesRow.style.display = "flex";
    badgesRow.style.flexWrap = "wrap";
    badgesRow.style.gap = "6px";
    badgesRow.style.alignItems = "center";
    if (c.is_synthetic) {
      const syn = document.createElement("span");
      syn.className = "synth-pill";
      syn.textContent = "SYNTHETIC DEMO RECORD";
      badgesRow.appendChild(syn);
    }
    [detail.primary_segment, detail.payment_class, detail.spend_persona, detail.trajectory_class].forEach(code => {
      if (code) badgesRow.appendChild(makePillEl(String(code)));
    });
    if (detail.primary_product) {
      const pBadge = document.createElement("span");
      pBadge.className = "synth-pill";
      pBadge.textContent = detail.upgrade_target_product
        ? `Card Product: ${String(detail.primary_product)} -> Upgrade ${String(detail.upgrade_target_product)}`
        : `Card Product: ${String(detail.primary_product)}`;
      badgesRow.appendChild(pBadge);
    }
    topBox.appendChild(badgesRow);
    if (detail.risk || detail.risk_or_opportunity) {
      const rDiv = document.createElement("div");
      rDiv.style.fontSize = "12px";
      rDiv.style.fontWeight = "600";
      rDiv.style.marginTop = "6px";
      rDiv.textContent = "Risk: " + String(detail.risk || detail.risk_or_opportunity);
      topBox.appendChild(rDiv);
    }
    if (detail.opportunity) {
      const oppDiv = document.createElement("div");
      oppDiv.style.fontSize = "12px";
      oppDiv.style.fontWeight = "600";
      oppDiv.style.color = "var(--ok)";
      oppDiv.textContent = "Opportunity: " + String(detail.opportunity);
      topBox.appendChild(oppDiv);
    }
    const hasDetailOffer = Object.prototype.hasOwnProperty.call(detail, "campaign_offer");
    const detailOfferTxt = String(hasDetailOffer ? (detail.campaign_offer ?? "") : (detail.recommended_action || ""));
    if (detailOfferTxt) {
      const actDiv = document.createElement("div");
      actDiv.style.fontWeight = "700";
      actDiv.style.color = "var(--accent)";
      actDiv.textContent = "Suggested Campaign / Offer: " + detailOfferTxt;
      topBox.appendChild(actDiv);
    }
    if (detail.retention_upsell_strategy) {
      const stDiv = document.createElement("div");
      stDiv.className = "hint";
      stDiv.textContent = "Retention / Upsell Strategy: " + String(detail.retention_upsell_strategy);
      topBox.appendChild(stDiv);
    }
    if (detail.top_drivers) {
      const drvDiv = document.createElement("div");
      drvDiv.className = "hint";
      drvDiv.textContent = "Behavioral Drivers: " + String(detail.top_drivers);
      topBox.appendChild(drvDiv);
    }
    bodyEl.appendChild(topBox);

    // Linked Accounts grid
    const accts = Array.isArray(detail.accounts) ? detail.accounts : [];
    const acctHead = document.createElement("h3");
    acctHead.style.margin = "8px 0 6px";
    acctHead.style.fontSize = "13.5px";
    acctHead.textContent = `Linked Accounts (${accts.length})`;
    bodyEl.appendChild(acctHead);
    const metaGrid = document.createElement("div");
    metaGrid.className = "task-detail-meta";
    metaGrid.style.marginBottom = "12px";
    for (const a of accts) {
      const tile = document.createElement("div");
      tile.className = "task-detail-tile";
      if (detail.focus_account_id && a.account_id === detail.focus_account_id) {
        tile.style.borderColor = "var(--accent)";
      }
      const k = document.createElement("div");
      k.className = "k";
      k.textContent = `${String(a.account_id)} · ${String(a.primary_product || "CLASSIC")} · ${String(a.fixed_payment_code || "FULL")}`;
      const v = document.createElement("div");
      v.className = "v";
      v.textContent = `Limit ${fmtChf(Number(a.credit_limit_chf || 0))} · Spend ${fmtChf(Number(a.cycle_spend_chf || 0))}`;
      const s = document.createElement("div");
      s.className = "hint";
      s.textContent = `${lbl(String(a.customer_segment || ""))} · Bal ${fmtChf(Number(a.current_balance_chf || 0))}`;
      tile.appendChild(k);
      tile.appendChild(v);
      tile.appendChild(s);
      if (a.risk || a.risk_or_opportunity) {
        const rEl = document.createElement("div");
        rEl.className = "hint";
        rEl.style.marginTop = "4px";
        rEl.textContent = "Risk: " + String(a.risk || a.risk_or_opportunity);
        tile.appendChild(rEl);
      }
      if (a.opportunity) {
        const oppEl = document.createElement("div");
        oppEl.className = "hint";
        oppEl.style.color = "var(--ok)";
        oppEl.textContent = "Opportunity: " + String(a.opportunity);
        tile.appendChild(oppEl);
      }
      if (a.campaign_offer) {
        const offEl = document.createElement("div");
        offEl.style.fontSize = "11.5px";
        offEl.style.fontWeight = "700";
        offEl.style.color = "var(--accent)";
        offEl.textContent = "Suggested Campaign / Offer: " + String(a.campaign_offer);
        tile.appendChild(offEl);
      }
      if (a.retention_upsell_strategy) {
        const stEl = document.createElement("div");
        stEl.className = "hint";
        stEl.textContent = "Retention / Upsell Strategy: " + String(a.retention_upsell_strategy);
        tile.appendChild(stEl);
      }
      metaGrid.appendChild(tile);
    }
    bodyEl.appendChild(metaGrid);

    // Recent transactions
    const txns = Array.isArray(detail.recent_transactions) ? detail.recent_transactions : [];
    const txHead = document.createElement("h3");
    txHead.style.margin = "8px 0 6px";
    txHead.style.fontSize = "13.5px";
    txHead.textContent = `Recent Transactions (${txns.length})`;
    bodyEl.appendChild(txHead);
    if (!txns.length) {
      const emp = document.createElement("div");
      emp.className = "hint";
      emp.textContent = "No recent transactions recorded.";
      bodyEl.appendChild(emp);
    } else {
      const tbl = document.createElement("table");
      tbl.className = "exc-table";
      const tb = document.createElement("tbody");
      for (const tx of txns.slice(0, 12)) {
        const tr = document.createElement("tr");
        const c1 = document.createElement("td");
        c1.className = "mono";
        c1.textContent = String(tx.account_id || "");
        const c2 = document.createElement("td");
        const mTxt = [tx.merchant_name, tx.merchant_city, tx.txn_role].filter(Boolean).join(" · ");
        c2.textContent = mTxt || "Transaction";
        if (tx.wallet_id) {
          const wSpan = document.createElement("span");
          wSpan.className = "synth-pill";
          wSpan.style.marginLeft = "6px";
          wSpan.textContent = "Token_used · Wallet " + String(tx.wallet_id);
          c2.appendChild(wSpan);
        } else {
          const cSpan = document.createElement("span");
          cSpan.className = "synth-pill";
          cSpan.style.marginLeft = "6px";
          cSpan.style.opacity = "0.75";
          cSpan.textContent = "Card_used";
          c2.appendChild(cSpan);
        }
        const c3 = document.createElement("td");
        c3.className = "num mono";
        c3.textContent = `CHF ${Number(tx.amount_chf || 0).toFixed(2)}`;
        tr.appendChild(c1);
        tr.appendChild(c2);
        tr.appendChild(c3);
        tb.appendChild(tr);
      }
      tbl.appendChild(tb);
      bodyEl.appendChild(tbl);
    }

    // Recent alerts
    const alerts = Array.isArray(detail.recent_alerts) ? detail.recent_alerts : [];
    if (alerts.length) {
      const alHead = document.createElement("h3");
      alHead.style.margin = "10px 0 6px";
      alHead.style.fontSize = "13.5px";
      alHead.textContent = `Active Alerts (${alerts.length})`;
      bodyEl.appendChild(alHead);
      for (const al of alerts.slice(0, 6)) {
        const d = document.createElement("div");
        d.className = "hint";
        d.style.marginBottom = "4px";
        d.textContent = `[${String(al.severity || "")}] ${String(al.alert_type || "")} (${String(al.account_id || "")}) — ${String(al.recommended_action || "")}`;
        bodyEl.appendChild(d);
      }
    }
    modal.hidden = false;
  }

  function openLiveCustomerDrawerById(customerId) {
    if (!customerId) return;
    if (!liveEnabled) return;
    fetch("/api/customers/" + encodeURIComponent(customerId), { cache: "no-store" })
      .then(r => (r && r.ok ? r.json() : null))
      .then(detail => { if (detail) renderCustomerDrawerDom(detail); })
      .catch(() => {});
  }

  window.openLiveAccountCustomer = function openLiveAccountCustomer(accountId) {
    const aid = String(accountId || "").trim();
    if (!aid) return;
    if (!liveEnabled) {
      if (typeof window.openCustomerByAccount === "function") window.openCustomerByAccount(aid);
      return;
    }
    fetch("/api/accounts/" + encodeURIComponent(aid) + "/customer", { cache: "no-store" })
      .then(r => (r && r.ok ? r.json() : null))
      .then(detail => {
        if (detail) renderCustomerDrawerDom(detail);
        else if (typeof window.openCustomerByAccount === "function") window.openCustomerByAccount(aid);
      })
      .catch(() => {
        if (typeof window.openCustomerByAccount === "function") window.openCustomerByAccount(aid);
      });
  };

  window.openLiveCustomerSegment = function openLiveCustomerSegment(segmentCode) {
    const seg = String(segmentCode || "").trim();
    if (!liveEnabled) {
      if (typeof window.applyFilter === "function") window.applyFilter({ seg6: seg });
      return;
    }
    setTab("customers", { updateUrl: true, fromUser: true });
    setLiveCustomerDbMode(true, { segment: seg });
    const panel = $("liveCustomerDbPanel");
    if (panel && typeof panel.scrollIntoView === "function") {
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  function initLiveCustomerDbControls() {
    hoistLiveCustomerDbPanel();
    const segSel = $("liveCustSegFilter");
    if (segSel && segSel.options && segSel.options.length <= 1) {
      const segs = (DATA.axes && DATA.axes.customer_segment) || [];
      segs.forEach(s => {
        const opt = document.createElement("option");
        opt.value = s;
        opt.textContent = lbl(s);
        segSel.appendChild(opt);
      });
      segSel.addEventListener("change", () => fetchLiveCustomers());
    }
    const sortSel = $("liveCustSortSelect");
    if (sortSel) sortSel.addEventListener("change", () => fetchLiveCustomers());
    const refBtn = $("liveCustRefreshBtn");
    if (refBtn) refBtn.addEventListener("click", () => fetchLiveCustomers());
    const inp = $("liveCustSearchInput");
    if (inp) {
      inp.addEventListener("input", () => {
        clearTimeout(liveCustDebounceTimer);
        liveCustDebounceTimer = setTimeout(() => fetchLiveCustomers(), 150);
      });
    }
    const exitBtn = $("liveCustExitBtn");
    if (exitBtn) {
      exitBtn.addEventListener("click", () => {
        setLiveCustomerDbMode(false);
        const dsSel = $("dsSelect");
        if (dsSel && DATA.datasetOrder && DATA.datasetOrder.length) {
          dsSel.value = currentDs || DATA.datasetOrder[0];
        }
      });
    }
    const closeBtn = $("liveCustDrawerCloseBtn");
    const modal = $("liveCustomerDrawerModal");
    if (closeBtn && modal) {
      closeBtn.addEventListener("click", () => { modal.hidden = true; });
      modal.addEventListener("click", e => { if (e.target === modal) modal.hidden = true; });
    }
    document.addEventListener("keydown", e => {
      if (e.key === "Escape" && modal && !modal.hidden) modal.hidden = true;
    });

    // Inject "Live Customer DB (PostgreSQL)" option into #dsSelect when online
    const dsSel = $("dsSelect");
    if (dsSel && !Array.from(dsSel.options || []).some(o => o.value === LIVE_DB_OPTION_VAL)) {
      const opt = document.createElement("option");
      opt.value = LIVE_DB_OPTION_VAL;
      opt.textContent = "Live Customer DB (PostgreSQL)";
      dsSel.appendChild(opt);
      const origOnChange = dsSel.onchange;
      dsSel.onchange = e => {
        if (dsSel.value === LIVE_DB_OPTION_VAL) {
          setTab("customers", { updateUrl: true, fromUser: true });
          setLiveCustomerDbMode(true);
        } else {
          setLiveCustomerDbMode(false);
          if (typeof origOnChange === "function") origOnChange(e);
        }
      };
    }
  }

  let reviewData = null, reviewMode = "flags", reviewPaused = false, reviewBusy = false;
  let reviewVersion = 0;

  function renderReview() {
    if (!reviewData) return;
    const scored = reviewData.scored;
    const byId = new Map(scored.map(row => [row.event_id, row]));
    const groups = {
      flags: reviewData.recent_flags.map(row => byId.get(row.event_id) || row),
      pulse: scored.filter(row => row.anomaly),
      both: scored.filter(row => row.anomaly && row.flagged),
      all: scored
    };
    const labels = {flags:"Rule flags", pulse:"Anomalies", both:"Both", all:"All scored"};
    $("pulseContent").hidden = false;
    $("pulseStatus").textContent = reviewData.status === "ready"
      ? `Latest scored event: ${new Date(scored[0].ts_ms).toLocaleString("en-GB")} · ${scored.filter(r => r.flagged).length} rule flags and ${groups.pulse.length} anomalies in 100 transactions · ${groups.both.length} overlap`
      : reviewData.status === "constant" ? "Anomaly detection needs more varied transaction data."
      : `Preparing anomaly detection · ${reviewData.available} / ${reviewData.required} transactions. Rule flags remain available.`;
    $("pulseFilters").querySelectorAll("button").forEach(btn => {
      const key = btn.dataset.review;
      btn.textContent = labels[key] + " (" + groups[key].length + ")";
      btn.classList.toggle("active", key === reviewMode);
      btn.setAttribute("aria-pressed", String(key === reviewMode));
    });
    $("pulseHint").textContent = reviewMode === "flags"
      ? "Latest 30 suspected fraud events, including earlier flags. Model columns show percentiles where available."
      : "Model percentiles within the latest 100 transactions. Two or more at 90 or above indicate an anomaly.";
    const body = $("pulseRows");
    body.textContent = "";
    const rows = groups[reviewMode];
    if (!rows.length) {
      const empty = body.insertRow().insertCell();
      empty.colSpan = 7;
      empty.textContent = "No matching transactions in this window.";
    }
    for (const ev of rows) {
      const tr = body.insertRow();
      function cell(title, note, color) {
        const td = tr.insertCell();
        td.textContent = title;
        if (color) td.style.color = color;
        if (note) {
          const text = document.createElement("div");
          text.className = "hint";
          text.textContent = note;
          td.appendChild(text);
        }
        return td;
      }
      const time = cell(new Date(ev.ts_ms).toLocaleString("en-GB"), ev.account_id);
      const id = document.createElement("small");
      id.textContent = ev.event_id;
      time.appendChild(id);
      cell("CHF " + Number(ev.amount_chf).toFixed(2), [ev.merchant, ev.city].filter(Boolean).join(" · "));
      const title = [];
      const why = [];
      if (ev.flagged) {
        title.push("Suspected fraud · " + ev.signatures.map(fraudSigLabel).join(", ") + " · score " + ev.score.toFixed(2));
        for (const reason of ev.drivers) why.push(String(reason).replace(/^[A-Z_]+: /, ""));
      }
      if (ev.anomaly) {
        title.push("Model anomaly");
        why.push(ev.percentiles.filter(n => n >= 90).length + " of 3 models at ≥90th percentile");
      }
      if (ev.percentiles) {
        why.push(`Today (UTC): ${ev.daily_count} events · ${ev.merchant_count} at this merchant · amount ${ev.amount_ratio}× reference median`);
      }
      cell(title.join(" · ") || "No flag", why.join(" · "), ev.flagged ? "var(--danger)" : ev.anomaly ? "var(--accent)" : "");
      for (const value of [...(ev.percentiles || [null,null,null]), ev.consensus]) {
        const td = cell(value == null ? "—" : value.toFixed(1));
        td.className = "num";
        if (value >= 90) { td.style.background = "var(--ok-bg)"; td.style.fontWeight = "700"; }
      }
    }
  }

  async function refreshReview() {
    if (!liveEnabled || !liveTabActive || document.hidden || reviewPaused || reviewBusy) return;
    const version = reviewVersion;
    reviewBusy = true;
    try {
      const response = await fetch("/api/pulse", {cache:"no-store", signal:
        typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(15000) : undefined});
      if (version !== reviewVersion || reviewPaused) return;
      if (!response.ok) {
        reviewData = null;
        $("pulseContent").hidden = true;
        $("pulseRows").textContent = "";
        $("pulseStatus").textContent = response.status === 401 ? "Sign in to review transactions." : "Transaction analysis unavailable.";
        return;
      }
      const data = await response.json();
      if (version !== reviewVersion || reviewPaused) return;
      reviewData = data;
      renderReview();
    } catch (_) {
      if (version === reviewVersion) $("pulseStatus").textContent = "Updates interrupted. Displayed results may be stale.";
    } finally {
      reviewBusy = false;
      if (version !== reviewVersion) refreshReview();
    }
  }

  function enableLiveTab() {
    if (liveEnabled) return;
    liveEnabled = true;
    hoistFraudSurgeBanner();
    initLiveCustomerDbControls();
    // Only unhide Live Monitor + Sign In button anonymously; Tasks, Inspector & operator findings unlock on login.
    ["tab-live", "authUserBtn"].forEach(id => {
      const el = $(id);
      if (el) el.hidden = false;
    });
    syncTabDotState();
    const panel = $("panel-live");
    if (panel) panel.classList.add("live-enabled");
    $("pulseFilters").querySelectorAll("button").forEach(btn => {
      btn.onclick = () => { reviewMode = btn.dataset.review; renderReview(); };
    });
    $("pulsePause").onclick = () => {
      reviewPaused = !reviewPaused;
      $("pulsePause").textContent = reviewPaused ? "Resume updates" : "Pause updates";
      $("pulsePause").setAttribute("aria-pressed", String(reviewPaused));
      if (!reviewPaused) refreshReview();
    };
    setInterval(refreshReview, 10000);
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
    const opBtn = $("operatorMenuBtn");
    const opLbl = $("operatorMenuLabel");
    const opDrop = $("operatorMenuDropdown");
    if (opBtn) {
      const isOpTab = tabName === "tasks" || tabName === "vlm";
      opBtn.classList.toggle("active", isOpTab);
      opBtn.setAttribute("aria-expanded", "false");
      if (opLbl) {
        opLbl.textContent = tabName === "tasks"
          ? "Operator · Tasks"
          : (tabName === "vlm" ? "Operator · VLM Gate" : "Operator");
      }
    }
    if (opDrop) opDrop.hidden = true;
    if (liveTabActive && liveEnabled) {
      refreshReview();
      bootstrapLiveSession();
      scheduleRender();
    } else if (liveEnabled && tabName === "tasks" && $("tasksRefreshBtn")) {
      $("tasksRefreshBtn").click();
    } else if (liveEnabled && tabName === "vlm" && $("vlmRefreshBtn")) {
      $("vlmRefreshBtn").click();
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
        .then(r => (r && r.ok ? r.json().catch(() => ({})) : null))
        .then(health => {
          if (!health) return;
          if (health.inspector_public_url) {
            inspectorPublicUrl = String(health.inspector_public_url).replace(/\/+$/, "");
          }
          if (health.pgadmin_public_url) {
            pgadminPublicUrl = String(health.pgadmin_public_url).replace(/\/+$/, "");
          }
          enableLiveTab();
        })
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
