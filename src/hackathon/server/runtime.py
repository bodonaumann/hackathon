"""Live API server configuration and runtime lifecycle."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import httpx

from hackathon.live_contracts import (
    ALLOWED_SCENARIOS,
    AlertCaseEvent,
    BpmnStateEvent,
    FraudWaveCommand,
    IngestResult,
    PortfolioSnapshotEvent,
    TxnEvent,
)
from hackathon.server.auth import AuthService
from hackathon.server.sse import (
    DEFAULT_CLIENT_QUEUE_SIZE,
    DEFAULT_KEEPALIVE_S,
    DEFAULT_MAX_SSE_CLIENTS,
    DEFAULT_REPLAY_CAP,
    SseHub,
)
from hackathon.server.vlm_gate import VlmGateClient
from hackathon.store import EventStore, InMemoryEventStore, PostgresStore
from hackathon.stream.alerts import AlertDetector
from hackathon.stream.fraud import (
    FraudBatchResult,
    FraudSignatureDetector,
    FraudSurgeMonitor,
)
from hackathon.stream.generator import (
    DEFAULT_BACKFILL_ACCOUNTS,
    DEFAULT_BACKFILL_MONTHS,
    DEFAULT_RATE_PER_SEC,
    CallableSink,
    LiveEventGenerator,
)
from hackathon.stream.scorer import TwoSpeedScorer
from hackathon.synth.generate import generate_dataset
from hackathon.workflow import (
    CLEARING_BPMN_PATH,
    CLEARING_DEPLOYMENT_NAME,
    CLEARING_PROCESS_ID,
    DEFAULT_BPMN_PATH,
    PROCESS_ID,
    BpmnCallbackDelegate,
    BpmnTaskHandlers,
    FlowableClient,
    FlowableError,
    triage_alert_cases,
)

logger = logging.getLogger(__name__)

_MAX_PENDING_RUN_STATES = 64
_SEED_MAX_EPOCH_MS = 4_102_444_800_000
ALLOWED_SPEEDUPS: tuple[int, ...] = (1, 60, 3600, 14400, 86400)


def _env_str(env: Mapping[str, str], key: str, default: str = "") -> str:
    val = env.get(key)
    return val.strip() if isinstance(val, str) and val.strip() else default


def _env_bool(env: Mapping[str, str], key: str, default: bool = False) -> bool:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(env: Mapping[str, str], key: str, default: int, *, min_val: int = 0) -> int:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    val = int(raw.strip())
    if val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


def _env_float(env: Mapping[str, str], key: str, default: float, *, min_val: float = 0.0) -> float:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    val = float(raw.strip())
    if val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Operational server configuration loaded from environment variables."""

    database_url: str = field(default="", repr=False)
    flowable_url: str = ""
    flowable_user: str = "rest-admin"
    flowable_password: str = field(default="test", repr=False)
    api_internal_url: str = "http://127.0.0.1:8000"
    ingest_token: str = field(default="", repr=False)
    admin_token: str = field(default="", repr=False)
    internal_bpmn_token: str = field(default="", repr=False)
    max_sse_clients: int = DEFAULT_MAX_SSE_CLIENTS
    sse_queue_size: int = DEFAULT_CLIENT_QUEUE_SIZE
    sse_replay_cap: int = DEFAULT_REPLAY_CAP
    sse_keepalive_s: float = DEFAULT_KEEPALIVE_S
    demo_generator_enabled: bool = False
    demo_rate_per_sec: float = DEFAULT_RATE_PER_SEC
    demo_backfill_months: int = DEFAULT_BACKFILL_MONTHS
    demo_backfill_accounts: int = DEFAULT_BACKFILL_ACCOUNTS
    monitor_interval_s: float = 0.0
    retention_interval_s: float = 0.0
    scorer_debounce_s: float = 30.0
    scorer_window_ms: int = 86_400_000
    alert_cooldown_s: float = 300.0
    initial_scenario: str = "baseline"
    seed: int = 2026
    inspector_url: str = ""
    inspector_public_url: str = ""
    pgadmin_public_url: str = ""
    inspector_api_user: str = "operator"
    inspector_api_password: str = field(default="", repr=False)
    session_secret: str = field(default="", repr=False)
    dev_users_password: str = field(default="", repr=False)
    vlm_gate_url: str = ""
    vlm_api_key: str = field(default="", repr=False)
    workspace_agent_url: str = ""
    workspace_agent_token: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if self.initial_scenario not in ALLOWED_SCENARIOS:
            raise ValueError(
                f"initial_scenario must be one of {ALLOWED_SCENARIOS}, got {self.initial_scenario!r}"
            )
        if self.max_sse_clients < 1:
            raise ValueError(f"max_sse_clients must be >= 1, got {self.max_sse_clients}")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ServerConfig:
        env = os.environ if environ is None else environ
        ingest_tok = _env_str(env, "INGEST_TOKEN") or _env_str(env, "HACKATHON_INGEST_TOKEN")
        return cls(
            database_url=_env_str(env, "DATABASE_URL"),
            flowable_url=_env_str(env, "FLOWABLE_URL"),
            flowable_user=_env_str(env, "FLOWABLE_USER", "rest-admin"),
            flowable_password=_env_str(env, "FLOWABLE_PASSWORD", "test"),
            api_internal_url=_env_str(env, "API_INTERNAL_URL", "http://127.0.0.1:8000"),
            ingest_token=ingest_tok,
            admin_token=_env_str(env, "ADMIN_TOKEN"),
            internal_bpmn_token=_env_str(env, "INTERNAL_BPMN_TOKEN"),
            max_sse_clients=_env_int(env, "MAX_SSE_CLIENTS", DEFAULT_MAX_SSE_CLIENTS, min_val=1),
            sse_queue_size=_env_int(env, "SSE_QUEUE_SIZE", DEFAULT_CLIENT_QUEUE_SIZE, min_val=1),
            sse_replay_cap=_env_int(env, "SSE_REPLAY_CAP", DEFAULT_REPLAY_CAP, min_val=1),
            sse_keepalive_s=_env_float(env, "SSE_KEEPALIVE_S", DEFAULT_KEEPALIVE_S, min_val=0.05),
            demo_generator_enabled=_env_bool(env, "DEMO_GENERATOR_ENABLED", False),
            demo_rate_per_sec=_env_float(env, "DEMO_RATE_PER_SEC", DEFAULT_RATE_PER_SEC, min_val=0.1),
            demo_backfill_months=_env_int(
                env, "DEMO_BACKFILL_MONTHS", DEFAULT_BACKFILL_MONTHS, min_val=1
            ),
            demo_backfill_accounts=_env_int(
                env, "DEMO_BACKFILL_ACCOUNTS", DEFAULT_BACKFILL_ACCOUNTS, min_val=1
            ),
            monitor_interval_s=_env_float(env, "MONITOR_INTERVAL_S", 0.0, min_val=0.0),
            retention_interval_s=_env_float(env, "RETENTION_INTERVAL_S", 0.0, min_val=0.0),
            scorer_debounce_s=_env_float(env, "SCORER_DEBOUNCE_S", 30.0, min_val=0.0),
            scorer_window_ms=_env_int(env, "SCORER_WINDOW_MS", 86_400_000, min_val=1_000),
            alert_cooldown_s=_env_float(env, "ALERT_COOLDOWN_S", 300.0, min_val=0.0),
            initial_scenario=_env_str(env, "INITIAL_SCENARIO", "baseline"),
            seed=_env_int(env, "DEMO_SEED", 2026, min_val=0),
            inspector_url=_env_str(env, "INSPECTOR_URL"),
            inspector_public_url=_env_str(env, "INSPECTOR_PUBLIC_URL"),
            pgadmin_public_url=_env_str(env, "PGADMIN_PUBLIC_URL"),
            inspector_api_user=_env_str(env, "INSPECTOR_API_USER", "operator"),
            inspector_api_password=_env_str(env, "INSPECTOR_API_PASSWORD")
            or _env_str(env, "INSPECTOR_DEV_PASSWORD"),
            session_secret=_env_str(env, "SESSION_SECRET")
            or _env_str(env, "INTERNAL_BPMN_TOKEN")
            or _env_str(env, "ADMIN_TOKEN"),
            dev_users_password=_env_str(env, "DEV_USERS_PASSWORD")
            or _env_str(env, "INSPECTOR_DEV_PASSWORD"),
            vlm_gate_url=_env_str(env, "VLM_GATE_URL") or _env_str(env, "VLM_UPSTREAM_URL"),
            vlm_api_key=_env_str(env, "VLM_API_KEY") or _env_str(env, "HACKATHON_LLM_API_KEY"),
            workspace_agent_url=_env_str(env, "WORKSPACE_AGENT_INTERNAL_URL")
            or _env_str(env, "WORKSPACE_AGENT_URL"),
            workspace_agent_token=_env_str(env, "WORKSPACE_AGENT_TOKEN"),
        )


class LiveRuntime:
    """Owns EventStore, FlowableClient, generator, two-speed scorer, alerts, BPMN & SSE hub."""

    def __init__(
        self,
        config: ServerConfig | None = None,
        *,
        store: EventStore | None = None,
        flowable: FlowableClient | None = None,
        generator: LiveEventGenerator | None = None,
        scorer: TwoSpeedScorer | None = None,
        alert_detector: AlertDetector | None = None,
        fraud_detector: FraudSignatureDetector | None = None,
        fraud_surge_monitor: FraudSurgeMonitor | None = None,
        sse_hub: SseHub | None = None,
    ) -> None:
        self.config = config or ServerConfig()
        self._owns_store = store is None
        if store is not None:
            self.store: EventStore = store
        elif self.config.database_url:
            self.store = PostgresStore(self.config.database_url)
        else:
            self.store = InMemoryEventStore()

        self._owns_flowable = flowable is None
        if flowable is not None:
            self.flowable: FlowableClient | None = flowable
        elif self.config.flowable_url:
            self.flowable = FlowableClient(
                self.config.flowable_url,
                username=self.config.flowable_user,
                password=self.config.flowable_password,
            )
        else:
            self.flowable = None

        self.generator = generator or LiveEventGenerator(
            seed=self.config.seed,
            scenario=self.config.initial_scenario,
            rate_per_sec=self.config.demo_rate_per_sec,
            accounts=self.config.demo_backfill_accounts,
        )
        self.scorer = scorer or TwoSpeedScorer(
            debounce_s=self.config.scorer_debounce_s,
            default_window_ms=self.config.scorer_window_ms,
            seed=self.config.seed,
        )
        self.alert_detector = alert_detector or AlertDetector(
            cooldown_s=self.config.alert_cooldown_s
        )
        self.fraud_detector = fraud_detector or FraudSignatureDetector()
        self.fraud_surge_monitor = fraud_surge_monitor or FraudSurgeMonitor()

        self._lock = threading.RLock()
        self._scenario = self.generator.scenario
        self._pending_runs: dict[str, dict[str, Any]] = {}
        self._thread_stop = threading.Event()
        self._bg_tasks: list[asyncio.Task[None]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._surge_bpmn_inflight = False
        self._started = False
        now_ms = int(time.time() * 1000)
        self._speedup: int = 1
        self._sim_anchor_real_ms: int = now_ms
        self._sim_anchor_sim_ms: int = now_ms
        self._last_clearing_sim_day: str = datetime.fromtimestamp(
            now_ms / 1000.0, tz=UTC
        ).strftime("%Y-%m-%d")
        self._clearing_seq: int = 0
        self._local_tasks: dict[str, dict[str, Any]] = {}
        self.auth = AuthService(
            inspector_url=self.config.inspector_url,
            session_secret=self.config.session_secret,
            dev_password=self.config.dev_users_password,
        )
        self.vlm_gate = VlmGateClient(
            vlm_gate_url=self.config.vlm_gate_url,
            vlm_api_key=self.config.vlm_api_key,
            workspace_agent_url=self.config.workspace_agent_url,
            workspace_agent_token=self.config.workspace_agent_token,
        )

        self.bpmn_handlers = BpmnTaskHandlers(
            delegate=BpmnCallbackDelegate(
                gather=self._bpmn_gather,
                validate_drift=self._bpmn_validate_drift,
                reclassify=self._bpmn_reclassify,
                publish_snapshot=self._bpmn_publish_snapshot,
                triage_alerts=self._bpmn_triage_alerts,
            ),
            on_event=self._on_bpmn_event,
            process_id=PROCESS_ID,
        )
        self.sse_hub = sse_hub or SseHub(
            self.store,
            max_clients=self.config.max_sse_clients,
            client_queue_size=self.config.sse_queue_size,
            replay_cap=self.config.sse_replay_cap,
            keepalive_s=self.config.sse_keepalive_s,
            scenario_getter=lambda: self.scenario,
        )

    @property
    def scenario(self) -> str:
        with self._lock:
            return self._scenario

    def _notify_safe(self, payload: dict[str, Any], fallback: dict[str, Any]) -> None:
        try:
            self.store.notify_channel(payload, channel="hackathon_events")
        except ValueError:
            # Payload exceeded PostgreSQL 7999-byte NOTIFY cap; send compact pointer for hydration.
            self.store.notify_channel(fallback, channel="hackathon_events")
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - defensive runtime log
            logger.warning("Failed to broadcast NOTIFY payload: %s", exc)

    def _run_id_of(self, payload: Mapping[str, Any]) -> str:
        raw = payload.get("processInstanceId") or payload.get("run_id") or "local-run"
        rid = str(raw).strip()
        return rid or "local-run"

    def _scenario_of(self, payload: Mapping[str, Any]) -> str:
        raw = payload.get("scenario")
        if isinstance(raw, str) and raw in ALLOWED_SCENARIOS:
            return raw
        return self.scenario

    def _get_run_state(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._pending_runs.get(run_id)
            if state is None:
                if len(self._pending_runs) >= _MAX_PENDING_RUN_STATES:
                    oldest = next(iter(self._pending_runs))
                    self._pending_runs.pop(oldest, None)
                state = {}
                self._pending_runs[run_id] = state
            return state

    def _on_bpmn_event(self, event: BpmnStateEvent) -> None:
        self.store.save_bpmn_event(event)
        self._notify_safe(
            {"kind": "bpmn_state", "data": event.to_dict()},
            {"kind": "bpmn_state", "run_id": event.run_id, "task_id": event.task_id},
        )

    def _bpmn_gather(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        run_id = self._run_id_of(payload)
        scenario = self._scenario_of(payload)
        now_ms = int(time.time() * 1000)
        from_ms = max(0, now_ms - self.config.scorer_window_ms)
        watermark = self.store.current_watermark()
        events = self.store.fetch_events_window(from_ms, now_ms)
        state = self._get_run_state(run_id)
        state.update(
            {
                "scenario": scenario,
                "from_ms": from_ms,
                "to_ms": now_ms,
                "watermark_seq_id": watermark,
                "window_txns": len(events),
            }
        )
        return {
            "windowTxns": len(events),
            "watermarkSeqId": watermark,
            "scenario": scenario,
        }

    def _bpmn_validate_drift(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        run_id = self._run_id_of(payload)
        snap = self.store.latest_snapshot()
        jsd_val = snap.jsd_vs_baseline if snap is not None else 0.0
        stmt_ok = snap.statement_math_ok_rate if snap is not None else 1.0
        threshold = self.alert_detector.jsd_threshold
        drift_spike = jsd_val > threshold
        fraud_surge = self.fraud_surge_monitor.state == "SURGE"
        state = self._get_run_state(run_id)
        state["drift_spike"] = drift_spike
        state["fraud_surge"] = fraud_surge
        state["jsd_val"] = jsd_val
        return {
            "driftSpike": drift_spike,
            "fraudSurge": fraud_surge,
            "jsdValue": jsd_val,
            "jsdThreshold": threshold,
            "statementMathOkRate": stmt_ok,
        }

    def _bpmn_reclassify(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        run_id = self._run_id_of(payload)
        scenario = self._scenario_of(payload)
        now_ms = int(time.time() * 1000)
        refit = self.scorer.refit_portfolio(
            self.store,
            scenario=scenario,
            now_ms=now_ms,
            force=True,
            persist=True,
        )
        assert refit is not None  # force=True always returns SlowRefitResult
        self.scorer.sync_account_states(self.store)
        if refit.account_states:
            self.fraud_detector.update_peer_context(refit.account_states)
        alerts = self.alert_detector.evaluate_refit(refit)

        state = self._get_run_state(run_id)
        state["snapshot"] = refit.snapshot
        state["alerts"] = alerts
        return {
            "newAlertCount": len(alerts),
            "snapshotId": refit.snapshot.snapshot_id,
            "jsdValue": refit.snapshot.jsd_vs_baseline,
            "windowTxns": refit.snapshot.window_txns,
            "hiddenRiskCount": refit.snapshot.hidden_risk_count,
            "emergingStressCount": refit.snapshot.emerging_stress_count,
        }

    def _bpmn_publish_snapshot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        run_id = self._run_id_of(payload)
        state = self._get_run_state(run_id)
        snap: PortfolioSnapshotEvent | None = state.get("snapshot") or self.store.latest_snapshot()
        if snap is None:
            return {"published": False, "snapshotId": ""}
        self.store.save_snapshot(snap)
        self._notify_safe(
            {"kind": "model_snapshot", "data": snap.to_dict()},
            {"kind": "model_snapshot", "snapshot_id": snap.snapshot_id},
        )
        return {
            "published": True,
            "snapshotId": snap.snapshot_id,
            "seqId": snap.seq_id,
        }

    def _bpmn_triage_alerts(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        run_id = self._run_id_of(payload)
        state = self._get_run_state(run_id)
        raw_alerts: list[AlertCaseEvent | Mapping[str, Any]] = []
        seen_ids: set[str] = set()

        for item in state.get("alerts", []):
            if isinstance(item, AlertCaseEvent) and item.case_id not in seen_ids:
                seen_ids.add(item.case_id)
                raw_alerts.append(item)

        payload_alerts = payload.get("alerts")
        if isinstance(payload_alerts, list):
            for item in payload_alerts:
                if isinstance(item, Mapping):
                    cid = str(item.get("case_id", ""))
                    if cid and cid not in seen_ids:
                        seen_ids.add(cid)
                        raw_alerts.append(item)

        triaged = triage_alert_cases(raw_alerts)
        if triaged:
            self.store.save_alerts(triaged)
            for alert in triaged:
                self._notify_safe(
                    {"kind": "alert", "data": alert.to_dict()},
                    {"kind": "alert", "case_id": alert.case_id},
                )

        snap: PortfolioSnapshotEvent | None = state.get("snapshot") or self.store.latest_snapshot()
        if snap is not None:
            self._notify_safe(
                {"kind": "model_snapshot", "data": snap.to_dict()},
                {"kind": "model_snapshot", "snapshot_id": snap.snapshot_id},
            )

        return {
            "alerts": triaged,
            "snapshotId": snap.snapshot_id if snap is not None else "",
        }

    def seed_fraud_baseline(self, *, now_ms: int | None = None) -> tuple[float, float]:
        """Calibrate FraudSurgeMonitor baseline mu_0/sigma_0 from historical 1h/1d rollups."""
        eff_to = _SEED_MAX_EPOCH_MS if now_ms is None else max(1, int(now_ms))
        buckets_1h = self.store.query_series(
            0, eff_to, "1h", dim_key="ALL", max_points=500
        ).points
        valid_1h = [b for b in buckets_1h if b.n >= 10]
        if len(valid_1h) >= 3:
            chosen = valid_1h
        else:
            buckets_1d = self.store.query_series(
                0, eff_to, "1d", dim_key="ALL", max_points=500
            ).points
            valid_1d = [b for b in buckets_1d if b.n > 0]
            chosen = valid_1d if len(valid_1d) > len(valid_1h) else valid_1h
        # Keep endemic prior (0.2%) if historical rollups predate fraud telemetry (median rate == 0).
        if chosen:
            rates = [b.fraud_count / b.n for b in chosen if b.n > 0]
            if rates and sorted(rates)[len(rates) // 2] > 0.0:
                return self.fraud_surge_monitor.seed_baseline(chosen)
        spc = self.fraud_surge_monitor.spc_params()
        return float(spc["baseline_fraud_rate"]), float(spc["sigma_0"])

    def _peer_context_for_batch(
        self, events: Sequence[TxnEvent]
    ) -> dict[str, dict[str, Any]] | None:
        peer_ctx: dict[str, dict[str, Any]] = {}
        for aid in {ev.account_id for ev in events}:
            st = self.scorer.get_account_state(aid)
            if st is not None and (
                st.current_segment is not None
                or st.spend_persona is not None
                or st.trajectory_class is not None
            ):
                peer_ctx[aid] = {
                    "customer_segment": st.current_segment,
                    "spend_persona": st.spend_persona,
                    "trajectory_class": st.trajectory_class,
                }
        return peer_ctx or None

    def _on_surge_bpmn_done(self, task: asyncio.Task[None]) -> None:
        try:
            self._bg_tasks.remove(task)
        except ValueError:
            pass

    async def _run_surge_bpmn(self, scenario: str) -> None:
        try:
            await self.trigger_bpmn(trigger="fraud_surge", scenario=scenario)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            logger.warning("Fraud surge BPMN escalation failed: %s", exc)
        finally:
            with self._lock:
                self._surge_bpmn_inflight = False

    def _spawn_surge_bpmn_task(self, scenario: str) -> None:
        if self._thread_stop.is_set():
            with self._lock:
                self._surge_bpmn_inflight = False
            return
        task = asyncio.create_task(
            self._run_surge_bpmn(scenario),
            name="fraud-surge-bpmn",
        )
        self._bg_tasks.append(task)
        task.add_done_callback(self._on_surge_bpmn_done)

    def _schedule_surge_bpmn(self) -> None:
        """Trigger portfolioMonitor asynchronously on SURGE, coalesced per in-flight run."""
        with self._lock:
            if self._surge_bpmn_inflight or self._thread_stop.is_set():
                return
            loop = self._loop
            scenario = self._scenario
            if loop is None or loop.is_closed():
                return
            self._surge_bpmn_inflight = True
        try:
            loop.call_soon_threadsafe(self._spawn_surge_bpmn_task, scenario)
        except RuntimeError:
            with self._lock:
                self._surge_bpmn_inflight = False

    def ingest_events(
        self, events: Sequence[TxnEvent], *, broadcast: bool = True
    ) -> IngestResult:
        """Score fraud signatures, commit atomically, update fast scorer & surge SPC."""
        if not events:
            return self.store.ingest_batch(events, notify=broadcast)

        peer_ctx = self._peer_context_for_batch(events)
        fraud_batch = self.fraud_detector.score_batch(events, peer_context=peer_ctx)

        result = self.store.ingest_batch(fraud_batch.events, notify=broadcast)
        if not result.inserted:
            return result

        inserted_events = [ev for _, ev in result.inserted]
        self.scorer.score_batch(inserted_events)

        if not broadcast:
            return result

        # Generated live transactions enter authorized_transactions as PENDING until daily clearing matches them.
        sim_ms = self.sim_now_ms()
        auth_rows = [self._event_to_authorized_txn(ev, sim_ms) for ev in inserted_events]
        self.store.save_authorized_transactions(auth_rows)

        now_ms = max(ev.ts_ms for ev in inserted_events)
        with self._lock:
            prev_state = self.fraud_surge_monitor.state
            surge_event = self.fraud_surge_monitor.record_batch(inserted_events, now_ms=now_ms)
            entered_surge = prev_state != "SURGE" and self.fraud_surge_monitor.state == "SURGE"

        inserted_ids = {ev.event_id for ev in inserted_events}
        if len(inserted_ids) == len(fraud_batch.events):
            committed_batch = fraud_batch
        else:
            committed_dets = tuple(d for d in fraud_batch.detections if d.event_id in inserted_ids)
            committed_flagged = tuple(ev for ev in inserted_events if ev.is_fraud_suspect)
            committed_sigs: dict[str, int] = {}
            for d in committed_dets:
                for sig in d.signatures:
                    committed_sigs[sig] = committed_sigs.get(sig, 0) + 1
            committed_batch = FraudBatchResult(
                events=tuple(inserted_events),
                flagged_events=committed_flagged,
                detections=committed_dets,
                signature_counts=committed_sigs,
                total_txns=len(inserted_events),
                fraud_txns=len(committed_flagged),
                fraud_chf=round(sum(ev.amount_chf for ev in committed_flagged), 2),
                elapsed_ms=fraud_batch.elapsed_ms,
            )

        if surge_event is not None:
            self.store.save_fraud_surge(surge_event)
            self._notify_safe(
                {"kind": "fraud_surge", "data": surge_event.to_dict()},
                {"kind": "fraud_surge", "surge_id": surge_event.surge_id},
            )

        raw_fraud_alerts = self.alert_detector.evaluate_fraud(
            batch_result=committed_batch if committed_batch.detections else None,
            surge_event=surge_event,
            now_ms=now_ms,
        )
        if raw_fraud_alerts:
            triaged = triage_alert_cases(raw_fraud_alerts, now_ms=now_ms)
            self.store.save_alerts(triaged)
            for alert in triaged:
                self._notify_safe(
                    {"kind": "alert", "data": alert.to_dict()},
                    {"kind": "alert", "case_id": alert.case_id},
                )

        if entered_surge:
            self._schedule_surge_bpmn()

        return result

    def trigger_fraud_wave(
        self,
        *,
        signature_mix: str = "mixed",
        duration_s: int = 90,
        intensity: float = 5.0,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Validate and trigger a live fraud wave on LiveEventGenerator."""
        cmd = FraudWaveCommand(
            signature_mix=signature_mix,
            duration_s=duration_s,
            intensity=intensity,
        )
        eff_now = int(time.time() * 1000) if now_ms is None else now_ms
        info = self.generator.inject_fraud_wave(
            signature_mix=cmd.signature_mix,
            duration_s=cmd.duration_s,
            intensity=cmd.intensity,
            now_ms=eff_now,
        )
        return {
            "wave_id": info["wave_id"],
            "signature_mix": info["signature_mix"],
            "duration_s": info["duration_s"],
            "intensity": info["intensity"],
            "active_until_ms": info["end_ts_ms"],
            "episodes_queued": info["episodes_queued"],
            "events_queued": info["events_queued"],
        }

    def stop_fraud_wave(self, *, now_ms: int | None = None) -> dict[str, Any]:
        """Stop any active fraud wave, reset transient windows & SPC to NORMAL, and notify SSE clients."""
        eff_now = int(time.time() * 1000) if now_ms is None else now_ms
        with self._lock:
            info = self.generator.stop_fraud_wave()
            self._scenario = str(info["scenario"])
            self.fraud_detector.reset_transient_windows()
            normal_ev = self.fraud_surge_monitor.reset_to_normal(ts_ms=eff_now)
        self.store.save_fraud_surge(normal_ev)
        self._notify_safe(
            {"kind": "fraud_surge", "data": normal_ev.to_dict()},
            {"kind": "fraud_surge", "surge_id": normal_ev.surge_id},
        )
        return {
            **info,
            "fraud_surge_state": normal_ev.state,
            "surge_id": normal_ev.surge_id,
            "fraud_surge": normal_ev.to_dict(),
        }

    def switch_scenario(self, scenario: str) -> str:
        """Validate and switch active scenario across generator and runtime."""
        if scenario not in ALLOWED_SCENARIOS:
            raise ValueError(f"scenario must be one of {ALLOWED_SCENARIOS}, got {scenario!r}")
        with self._lock:
            self.generator.switch_scenario(scenario)
            self._scenario = scenario
            return self._scenario

    def _run_in_process_bpmn(self, run_id: str, scenario: str, trigger: str) -> str:
        ctx = {"processInstanceId": run_id, "scenario": scenario, "trigger": trigger}
        self.bpmn_handlers.handle_gather(ctx)
        vd = self.bpmn_handlers.handle_validate_drift(ctx)
        rc = self.bpmn_handlers.handle_reclassify(ctx)
        if (
            bool(vd.get("driftSpike"))
            or bool(vd.get("fraudSurge"))
            or int(rc.get("newAlertCount", 0)) > 0
        ):
            self.bpmn_handlers.handle_triage_alerts(ctx)
            # In-process fallback also opens a local human review task mirroring Flowable's userTask.
            self._create_local_task(
                name="Review Alert Case",
                task_key="review_triaged_alerts",
                process_instance_id=run_id,
                process_definition_key=PROCESS_ID,
                description=f"Review triaged alerts for scenario {scenario} (trigger={trigger})",
                variables={"scenario": scenario, "trigger": trigger},
            )
            return "alert"
        self.bpmn_handlers.handle_publish_snapshot(ctx)
        return "normal"

    # -----------------------------------------------------------------------
    # Simulation clock, Speedup, Authorized -> Cleared daily clearing engine
    # -----------------------------------------------------------------------

    def sim_now_ms(self, *, real_now_ms: int | None = None) -> int:
        now = int(time.time() * 1000) if real_now_ms is None else int(real_now_ms)
        with self._lock:
            elapsed = max(0, now - self._sim_anchor_real_ms)
            return self._sim_anchor_sim_ms + elapsed * self._speedup

    def sim_status(self) -> dict[str, Any]:
        real_now = int(time.time() * 1000)
        sim_ms = self.sim_now_ms(real_now_ms=real_now)
        dt_sim = datetime.fromtimestamp(sim_ms / 1000.0, tz=UTC)
        with self._lock:
            speedup = self._speedup
            last_day = self._last_clearing_sim_day
        return {
            "speedup": speedup,
            "allowed_speedups": list(ALLOWED_SPEEDUPS),
            "sim_ts_ms": sim_ms,
            "sim_iso": dt_sim.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "sim_date": dt_sim.strftime("%Y-%m-%d"),
            "last_clearing_date": last_day,
            "server_ts_ms": real_now,
        }

    def set_speedup(self, speedup: int) -> dict[str, Any]:
        if isinstance(speedup, bool) or not isinstance(speedup, int) or speedup not in ALLOWED_SPEEDUPS:
            raise ValueError(f"speedup must be one of {ALLOWED_SPEEDUPS}, got {speedup!r}")
        real_now = int(time.time() * 1000)
        with self._lock:
            current_sim = self._sim_anchor_sim_ms + max(0, real_now - self._sim_anchor_real_ms) * self._speedup
            self._sim_anchor_real_ms = real_now
            self._sim_anchor_sim_ms = current_sim
            self._speedup = speedup
        return self.sim_status()

    def _event_to_authorized_txn(self, ev: TxnEvent, sim_ts_ms: int) -> dict[str, Any]:
        p = ev.payload or {}
        dt_sim = datetime.fromtimestamp(sim_ts_ms / 1000.0, tz=UTC)
        digest = hashlib.sha256(ev.event_id.encode("utf-8")).hexdigest()
        auth_code = str(p.get("authorization_code") or f"{int(digest[:8], 16) % 1_000_000:06d}")
        txn_type = str(p.get("txn_type_code") or "1030")
        dc_code = str(p.get("debit_credit_code") or ("CRED" if ev.signed_chf < 0 else "DEBT"))
        if dc_code not in {"DEBT", "CRED"}:
            dc_code = "DEBT"
        return {
            "auth_id": f"AUTH-{ev.event_id}",
            "account_id": ev.account_id,
            "card_number_hash": p.get("card_number_hash") or None,
            "txn_type_code": txn_type,
            "auth_date": dt_sim.strftime("%Y-%m-%d"),
            "auth_time": dt_sim.strftime("%H:%M:%S"),
            "txn_currency": str(p.get("txn_currency") or ("978" if ev.is_fx else "756")),
            "txn_amount": round(float(p.get("txn_amount") or ev.amount_chf), 2),
            "posting_currency": "756",
            "posting_amount": round(float(ev.amount_chf), 2),
            "debit_credit_code": dc_code,
            "mcc": str(p.get("mcc")) if p.get("mcc") else None,
            "authorization_code": auth_code,
            "merchant_id": str(p.get("merchant_id")) if p.get("merchant_id") else None,
            "merchant_name": str(p.get("merchant_name")) if p.get("merchant_name") else None,
            "merchant_city": str(p.get("merchant_city")) if p.get("merchant_city") else None,
            "merchant_country": str(p.get("merchant_country")) if p.get("merchant_country") else None,
            "terminal_id": str(p.get("terminal_id")) if p.get("terminal_id") else None,
            "dcc_flag": bool(p.get("dcc_flag", False)),
            "status": "PENDING",
            "created_ts_ms": ev.ts_ms,
        }

    async def run_daily_clearing(
        self, *, clearing_date: str | None = None, inject_exception: bool = False
    ) -> dict[str, Any]:
        """Generate a daily clearing file from PENDING authorizations, match & move to cleared_transactions."""
        real_now = int(time.time() * 1000)
        sim_ms = self.sim_now_ms(real_now_ms=real_now)
        eff_date = clearing_date or datetime.fromtimestamp(sim_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")

        pending = await anyio.to_thread.run_sync(
            lambda: self.store.list_authorized_transactions(status="PENDING", limit=500)
        )
        seq = await anyio.to_thread.run_sync(self.store.next_clearing_sequence, eff_date)
        with self._lock:
            self._clearing_seq = max(self._clearing_seq + 1, seq)
            self._last_clearing_sim_day = eff_date

        batch_suffix = uuid.uuid4().hex[:6]
        batch_id = f"CLR-{eff_date.replace('-', '')}-{seq:04d}-{batch_suffix}"
        file_name = f"clearing_{eff_date.replace('-', '')}_{seq:04d}.csv"

        records: list[dict[str, Any]] = []
        for idx, auth in enumerate(pending):
            amt = float(auth.get("posting_amount", 0.0))
            if inject_exception and idx == 0:
                amt = round(amt * 1.35 + 12.0, 2)
            records.append(
                {
                    "transaction_id": f"CLR-{eff_date.replace('-', '')}-{seq:04d}-{batch_suffix}-{idx + 1:05d}",
                    "account_id": auth["account_id"],
                    "authorization_code": auth["authorization_code"],
                    "posting_amount": amt,
                    "clearing_date": eff_date,
                }
            )

        result = await anyio.to_thread.run_sync(
            lambda: self.store.run_clearing_batch(
                batch_id=batch_id,
                clearing_date=eff_date,
                file_name=file_name,
                clearing_records=records,
                now_ms=real_now,
            )
        )
        public_batch = {k: v for k, v in result.items() if k != "unmatched_items"}
        self._notify_safe(
            {"kind": "clearing_batch", "data": public_batch},
            {"kind": "clearing_batch", "data": public_batch},
        )

        # Spawn Flowable clearingExceptionReview human task with full exception records for analyst review
        if int(result.get("unmatched_count", 0)) > 0:
            unmatched_items = list(result.get("unmatched_items") or [])[:25]
            first_exc = unmatched_items[0] if unmatched_items else {}
            exc_vars = {
                "batchId": batch_id,
                "clearingDate": eff_date,
                "fileName": file_name,
                "unmatchedCount": int(result["unmatched_count"]),
                "matchedCount": int(result["matched_count"]),
                "exceptionAccountId": str(first_exc.get("account_id") or ""),
                "exceptionAuthCode": str(first_exc.get("authorization_code") or ""),
                "exceptionAuthAmountChf": first_exc.get("auth_amount_chf"),
                "exceptionClearingAmountChf": first_exc.get("clearing_amount_chf"),
                "exceptionVarianceChf": first_exc.get("variance_chf"),
                "exceptionMerchant": str(first_exc.get("merchant_name") or ""),
                "exceptionReason": str(first_exc.get("reason") or "AMOUNT_VARIANCE"),
                "exceptionRecords": unmatched_items,
                "scenario": self.scenario,
            }
            if self.flowable is not None:
                try:
                    proc_id = await self.flowable.start_process(
                        CLEARING_PROCESS_ID,
                        variables=exc_vars,
                        api_base_url=self.config.api_internal_url,
                        internal_token=self.config.internal_bpmn_token,
                        trigger="clearing_exception",
                        scenario=self.scenario,
                    )
                    public_batch["exception_process_id"] = proc_id
                except FlowableError as exc:
                    logger.warning("Flowable clearingExceptionReview start failed: %s", exc)
            else:
                self._create_local_task(
                    name="Resolve Clearing Exception",
                    task_key="resolve_clearing_exception",
                    process_instance_id=f"local-clr-{batch_id}",
                    process_definition_key=CLEARING_PROCESS_ID,
                    description=f"Batch {batch_id} ({eff_date}) had {result['unmatched_count']} unmatched clearing item(s).",
                    variables=exc_vars,
                )

        return public_batch

    # -----------------------------------------------------------------------
    # Flowable Human Tasks & Process Inspector Integration
    # -----------------------------------------------------------------------

    def _create_local_task(
        self,
        *,
        name: str,
        task_key: str,
        process_instance_id: str,
        process_definition_key: str,
        description: str,
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        tid = f"local-task-{uuid.uuid4().hex[:10]}"
        task = {
            "id": tid,
            "name": name,
            "task_definition_key": task_key,
            "description": description,
            "assignee": None,
            "create_time": datetime.now(tz=UTC).isoformat(),
            "process_instance_id": process_instance_id,
            "process_definition_id": f"{process_definition_key}:1",
            "variables": dict(variables),
        }
        with self._lock:
            self._local_tasks[tid] = task
        return dict(task)

    async def list_tasks(
        self, *, assignee: str | None = None, unassigned: bool = False, size: int = 50
    ) -> list[dict[str, Any]]:
        if self.flowable is not None:
            try:
                return await self.flowable.list_tasks(
                    assignee=assignee, unassigned=unassigned, size=size
                )
            except FlowableError as exc:
                logger.warning("Flowable list_tasks failed: %s", exc)
        with self._lock:
            tasks = list(self._local_tasks.values())
        if assignee:
            tasks = [t for t in tasks if t.get("assignee") == assignee]
        if unassigned:
            tasks = [t for t in tasks if not t.get("assignee")]
        return [dict(t) for t in tasks[:size]]

    async def claim_task(self, task_id: str, username: str) -> dict[str, Any]:
        if self.flowable is not None and not task_id.startswith("local-task-"):
            await self.flowable.claim_task(task_id, username)
        else:
            with self._lock:
                t = self._local_tasks.get(task_id)
                if t is None:
                    raise KeyError(f"Task not found: {task_id}")
                t["assignee"] = username
        payload = {"action": "claim", "task_id": task_id, "assignee": username}
        self._notify_safe({"kind": "task_update", "data": payload}, {"kind": "task_update", "data": payload})
        return payload

    async def unclaim_task(self, task_id: str) -> dict[str, Any]:
        if self.flowable is not None and not task_id.startswith("local-task-"):
            await self.flowable.unclaim_task(task_id)
        else:
            with self._lock:
                t = self._local_tasks.get(task_id)
                if t is None:
                    raise KeyError(f"Task not found: {task_id}")
                t["assignee"] = None
        payload = {"action": "unclaim", "task_id": task_id, "assignee": None}
        self._notify_safe({"kind": "task_update", "data": payload}, {"kind": "task_update", "data": payload})
        return payload

    async def complete_task(
        self,
        task_id: str,
        *,
        username: str,
        decision: str = "APPROVED",
        comment: str = "",
    ) -> dict[str, Any]:
        variables = {
            "resolvedBy": username,
            "resolutionDecision": decision,
            "resolutionComment": comment,
            "resolvedAt": datetime.now(tz=UTC).isoformat(),
        }
        if self.flowable is not None and not task_id.startswith("local-task-"):
            await self.flowable.complete_task(task_id, variables=variables)
        else:
            with self._lock:
                if task_id not in self._local_tasks:
                    raise KeyError(f"Task not found: {task_id}")
                self._local_tasks.pop(task_id, None)
        payload = {"action": "complete", "task_id": task_id, "resolved_by": username, "decision": decision}
        self._notify_safe({"kind": "task_update", "data": payload}, {"kind": "task_update", "data": payload})
        return payload

    async def _inspector_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
    ) -> Any | None:
        base = self.config.inspector_url.rstrip("/")
        if not base or not self.config.inspector_api_password:
            return None
        try:
            async with httpx.AsyncClient(
                base_url=base,
                auth=httpx.BasicAuth(
                    self.config.inspector_api_user, self.config.inspector_api_password
                ),
                timeout=httpx.Timeout(8.0),
            ) as client:
                resp = await client.request(method, path, params=params, json=json_body)
            if resp.status_code == 200:
                return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Process Inspector %s %s failed: %s", method, path, exc)
        return None

    async def inspector_overview(self) -> dict[str, Any]:
        """Query Process Inspector BFF for engines & instances, falling back cleanly to FlowableClient."""
        engines = await self._inspector_request("GET", "/api/engines")
        if isinstance(engines, list):
            search = await self._inspector_request(
                "POST", "/api/search", json_body={"pageSize": 50}
            )
            items = []
            if isinstance(search, dict):
                items = (
                    search.get("rows")
                    or search.get("items")
                    or search.get("results")
                    or search.get("content")
                    or []
                )
            return {
                "connected": True,
                "source": "process-inspector",
                "public_url": self.config.inspector_public_url,
                "engines": engines,
                "instances": items if isinstance(items, list) else [],
            }

        # Graceful fallback directly to Flowable REST when Process Inspector BFF is disabled (e.g. unit tests)
        instances: list[dict[str, Any]] = []
        flw_ok = False
        if self.flowable is not None:
            try:
                flw_ok = await self.flowable.health()
                if flw_ok:
                    instances = await self.flowable.list_process_instances(size=50)
            except FlowableError:
                pass
        return {
            "connected": flw_ok,
            "source": "flowable-direct" if flw_ok else "disabled",
            "public_url": self.config.inspector_public_url,
            "engines": (
                [{"id": "hackathon-flowable", "name": "Hackathon Flowable 7.1", "status": "UP"}]
                if flw_ok
                else []
            ),
            "instances": instances,
        }

    async def inspector_instance_detail(self, engine_id: str, instance_id: str) -> dict[str, Any]:
        detail = await self._inspector_request("GET", f"/api/instances/{engine_id}/{instance_id}")
        if isinstance(detail, dict):
            return {"source": "process-inspector", "detail": detail}
        if self.flowable is not None:
            trace = await self.flowable.get_process_trace(instance_id)
            return {
                "source": "flowable-direct",
                "detail": {"id": instance_id, "engineId": engine_id, "activities": trace},
            }
        raise KeyError(f"Process instance {instance_id} not available")

    async def inspector_instance_diagram(
        self, engine_id: str, instance_id: str, *, process_key: str = ""
    ) -> dict[str, Any]:
        """Return BPMN 2.0 XML (with BPMN-DI coordinates) plus active/completed activity IDs."""
        diagram = await self._inspector_request(
            "GET", f"/api/instances/{engine_id}/{instance_id}/diagram"
        )
        active_ids: list[str] = []
        dead_letter_ids: list[str] = []
        completed_ids: list[str] = []
        xml = ""
        source = "local-bpmn-di"

        if isinstance(diagram, dict):
            raw_xml = str(diagram.get("xml") or "")
            active_ids = [str(x) for x in (diagram.get("activeActivityIds") or []) if x]
            dead_letter_ids = [str(x) for x in (diagram.get("deadLetterActivityIds") or []) if x]
            if "BPMNDiagram" in raw_xml:
                xml = raw_xml
                source = "process-inspector"
            elif not process_key:
                if f'id="{CLEARING_PROCESS_ID}"' in raw_xml:
                    process_key = CLEARING_PROCESS_ID
                elif f'id="{PROCESS_ID}"' in raw_xml:
                    process_key = PROCESS_ID

        if self.flowable is not None:
            try:
                trace = await self.flowable.get_process_trace(instance_id)
                for act in trace:
                    aid = str(act.get("activity_id") or "")
                    if not aid:
                        continue
                    if act.get("end_time"):
                        if aid not in completed_ids:
                            completed_ids.append(aid)
                    elif aid not in active_ids:
                        active_ids.append(aid)
            except FlowableError:
                pass

        if not xml:
            # Fallback to current local BPMN-DI model (covers offline tests & pre-DI historical instances)
            local_path = (
                CLEARING_BPMN_PATH if process_key == CLEARING_PROCESS_ID else DEFAULT_BPMN_PATH
            )
            if not local_path.is_file():
                raise KeyError(f"Process diagram for {instance_id} not available")
            xml = local_path.read_text(encoding="utf-8")

        return {
            "source": source,
            "xml": xml,
            "activeActivityIds": active_ids,
            "completedActivityIds": completed_ids,
            "deadLetterActivityIds": dead_letter_ids,
        }

    async def trigger_bpmn(
        self, *, trigger: str = "manual", scenario: str | None = None
    ) -> dict[str, Any]:
        """Trigger Flowable portfolioMonitor process, or fall back cleanly in-process."""
        eff_scenario = scenario if scenario is not None else self.scenario
        if eff_scenario not in ALLOWED_SCENARIOS:
            raise ValueError(f"scenario must be one of {ALLOWED_SCENARIOS}, got {eff_scenario!r}")

        if self.flowable is not None:
            try:
                run_id = await self.flowable.start_process(
                    PROCESS_ID,
                    api_base_url=self.config.api_internal_url,
                    internal_token=self.config.internal_bpmn_token,
                    trigger=trigger,
                    scenario=eff_scenario,
                    variables={"fraudSurge": self.fraud_surge_monitor.state == "SURGE"},
                )
                return {
                    "run_id": run_id,
                    "mode": "flowable",
                    "scenario": eff_scenario,
                    "trigger": trigger,
                }
            except FlowableError as exc:
                logger.warning(
                    "Flowable start_process failed (%s); falling back to in-process pipeline", exc
                )

        run_id = f"local-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
        branch = await anyio.to_thread.run_sync(
            self._run_in_process_bpmn, run_id, eff_scenario, trigger
        )
        return {
            "run_id": run_id,
            "mode": "in_process",
            "scenario": eff_scenario,
            "trigger": trigger,
            "branch": branch,
        }

    async def flowable_status(self) -> str:
        """Return 'disabled', 'ok', or 'degraded' for Flowable health check."""
        if self.flowable is None:
            return "disabled"
        return "ok" if await self.flowable.health() else "degraded"

    def _seed_demo_canonical_roster_sync(self) -> list[dict[str, Any]]:
        """Seed canonical 7-table Customer DB roster when demo boots on an empty store."""
        now_dt = datetime.now(tz=UTC)
        end_ym = f"{now_dt.year:04d}-{now_dt.month:02d}"
        with tempfile.TemporaryDirectory(prefix="hackathon_cust_seed_") as tmp:
            out_dir = Path(tmp)
            generate_dataset(
                customers_n=self.config.demo_backfill_accounts,
                months=self.config.demo_backfill_months,
                end_ym=end_ym,
                seed=self.config.seed,
                out_dir=out_dir,
                scenario=self.scenario,
            )
            self.store.import_dataset_zip(out_dir)
        return self.store.fetch_canonical_accounts(
            limit=max(500, self.config.demo_backfill_accounts * 3)
        )

    def _run_initial_refit_if_needed_sync(self) -> None:
        """Populate initial PortfolioSnapshotEvent & account_live_state after cold backfill."""
        now_ms = int(time.time() * 1000)
        window_ms = max(self.config.scorer_window_ms, 400 * 86_400_000)
        refit = self.scorer.refit_portfolio(
            self.store,
            scenario=self.scenario,
            now_ms=now_ms,
            window_ms=window_ms,
            force=True,
            persist=True,
        )
        if refit is not None and refit.refitted:
            self.scorer.sync_account_states(self.store)
            if refit.account_states:
                self.fraud_detector.update_peer_context(refit.account_states)
            self._notify_safe(
                {"kind": "model_snapshot", "data": refit.snapshot.to_dict()},
                {"kind": "model_snapshot", "snapshot_id": refit.snapshot.snapshot_id},
            )

    async def _demo_loop(self) -> None:
        try:
            wm = await anyio.to_thread.run_sync(self.store.current_watermark)
            if wm == 0:
                sink = CallableSink(
                    lambda evs, broadcast=False: self.ingest_events(evs, broadcast=broadcast)
                )
                await anyio.to_thread.run_sync(
                    lambda: self.generator.run_backfill(
                        sink,
                        months=self.config.demo_backfill_months,
                        accounts=self.config.demo_backfill_accounts,
                        end_ts_ms=int(time.time() * 1000),
                    )
                )
                await anyio.to_thread.run_sync(self.seed_fraud_baseline)
            if await anyio.to_thread.run_sync(self.store.latest_snapshot) is None:
                await anyio.to_thread.run_sync(self._run_initial_refit_if_needed_sync)

            while not self._thread_stop.is_set():
                now_ms = int(time.time() * 1000)
                batch = self.generator.next_batch(count=1, now_ms=now_ms)
                await anyio.to_thread.run_sync(
                    lambda b=batch: self.ingest_events(b, broadcast=True)
                )
                # Trigger daily clearing automatically whenever the simulated day rolls over
                sim_day = datetime.fromtimestamp(self.sim_now_ms() / 1000.0, tz=UTC).strftime(
                    "%Y-%m-%d"
                )
                with self._lock:
                    day_rolled = sim_day > self._last_clearing_sim_day
                if day_rolled:
                    try:
                        await self.run_daily_clearing(clearing_date=sim_day)
                    except Exception as clr_exc:  # noqa: BLE001
                        logger.warning("Auto daily clearing failed: %s", clr_exc)
                await asyncio.sleep(1.0 / self.generator.rate_per_sec)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - defensive background guard
            logger.warning("Demo generator background loop stopped with error: %s", exc)

    async def _monitor_loop(self) -> None:
        while not self._thread_stop.is_set():
            await asyncio.sleep(self.config.monitor_interval_s)
            if self._thread_stop.is_set():
                break
            try:
                await self.trigger_bpmn(trigger="timer")
            except Exception as exc:  # noqa: BLE001  # pragma: no cover
                logger.warning("Periodic monitor trigger failed: %s", exc)

    async def _retention_loop(self) -> None:
        while not self._thread_stop.is_set():
            await asyncio.sleep(self.config.retention_interval_s)
            if self._thread_stop.is_set():
                break
            try:
                await anyio.to_thread.run_sync(
                    self.store.prune_retention, int(time.time() * 1000)
                )
            except Exception as exc:  # noqa: BLE001  # pragma: no cover
                logger.warning("Periodic retention prune failed: %s", exc)

    async def start(self) -> None:
        """Initialize store schema, deploy BPMN (if configured), start SSE hub & workers."""
        if self._started:
            return
        self._thread_stop.clear()
        self._loop = asyncio.get_running_loop()
        await anyio.to_thread.run_sync(self.store.init_schema)
        canonical_accounts = await anyio.to_thread.run_sync(
            self.store.fetch_canonical_accounts, 500
        )
        if not canonical_accounts and self.config.demo_generator_enabled:
            canonical_accounts = await anyio.to_thread.run_sync(
                self._seed_demo_canonical_roster_sync
            )
        if canonical_accounts:
            seeded_n = self.generator.seed_canonical_accounts(canonical_accounts)
            logger.info("Seeded LiveEventGenerator with %d canonical accounts from store", seeded_n)
        await anyio.to_thread.run_sync(self.seed_fraud_baseline)
        if self.config.demo_generator_enabled:
            # Clear stale pre-restart SURGE/ELEVATED row from DB so fresh live demo boots cleanly in NORMAL.
            prev_surge = await anyio.to_thread.run_sync(self.store.latest_fraud_surge)
            if (
                prev_surge is None
                or prev_surge.state != "NORMAL"
                or prev_surge.baseline_fraud_rate <= 0.0
            ):
                await anyio.to_thread.run_sync(
                    self.store.save_fraud_surge,
                    self.fraud_surge_monitor.current_status(ts_ms=int(time.time() * 1000)),
                )
        await self.sse_hub.start()

        if self.flowable is not None:
            try:
                await self.flowable.deploy_process(DEFAULT_BPMN_PATH)
                await self.flowable.deploy_process(
                    CLEARING_BPMN_PATH, deployment_name=CLEARING_DEPLOYMENT_NAME
                )
            except (FlowableError, FileNotFoundError) as exc:
                logger.warning("Flowable BPMN deploy deferred (degraded mode): %s", exc)

        if self.config.demo_generator_enabled:
            self._bg_tasks.append(asyncio.create_task(self._demo_loop(), name="demo-generator"))
        if self.config.monitor_interval_s > 0:
            self._bg_tasks.append(asyncio.create_task(self._monitor_loop(), name="bpmn-monitor"))
        if self.config.retention_interval_s > 0:
            self._bg_tasks.append(
                asyncio.create_task(self._retention_loop(), name="store-retention")
            )
        self._started = True

    async def stop(self) -> None:
        """Gracefully cancel background tasks, close SSE hub, Flowable client & EventStore."""
        self._thread_stop.set()
        tasks = list(self._bg_tasks)
        self._bg_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        await self.sse_hub.stop()
        if self._owns_flowable and self.flowable is not None:
            await self.flowable.aclose()
        if self._owns_store:
            await anyio.to_thread.run_sync(self.store.close)
        with self._lock:
            self._loop = None
            self._surge_bpmn_inflight = False
        self._started = False
