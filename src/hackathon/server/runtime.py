"""Live API server configuration and runtime lifecycle."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import anyio

from hackathon.live_contracts import (
    ALLOWED_SCENARIOS,
    AlertCaseEvent,
    BpmnStateEvent,
    IngestResult,
    PortfolioSnapshotEvent,
    TxnEvent,
)
from hackathon.server.sse import (
    DEFAULT_CLIENT_QUEUE_SIZE,
    DEFAULT_KEEPALIVE_S,
    DEFAULT_MAX_SSE_CLIENTS,
    DEFAULT_REPLAY_CAP,
    SseHub,
)
from hackathon.store import EventStore, InMemoryEventStore, PostgresStore
from hackathon.stream.alerts import AlertDetector
from hackathon.stream.generator import (
    DEFAULT_BACKFILL_ACCOUNTS,
    DEFAULT_BACKFILL_MONTHS,
    DEFAULT_RATE_PER_SEC,
    CallableSink,
    LiveEventGenerator,
)
from hackathon.stream.scorer import TwoSpeedScorer
from hackathon.workflow import (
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

        self._lock = threading.RLock()
        self._scenario = self.generator.scenario
        self._pending_runs: dict[str, dict[str, Any]] = {}
        self._thread_stop = threading.Event()
        self._bg_tasks: list[asyncio.Task[None]] = []
        self._started = False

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
        state = self._get_run_state(run_id)
        state["drift_spike"] = drift_spike
        state["jsd_val"] = jsd_val
        return {
            "driftSpike": drift_spike,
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

    def ingest_events(
        self, events: Sequence[TxnEvent], *, broadcast: bool = True
    ) -> IngestResult:
        """Commit events to EventStore and update fast-path per-account counters."""
        result = self.store.ingest_batch(events, notify=broadcast)
        if result.inserted:
            self.scorer.score_batch([ev for _, ev in result.inserted])
        return result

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
        if bool(vd.get("driftSpike")) or int(rc.get("newAlertCount", 0)) > 0:
            self.bpmn_handlers.handle_triage_alerts(ctx)
            return "alert"
        self.bpmn_handlers.handle_publish_snapshot(ctx)
        return "normal"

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

            while not self._thread_stop.is_set():
                now_ms = int(time.time() * 1000)
                batch = self.generator.next_batch(count=1, now_ms=now_ms)
                await anyio.to_thread.run_sync(
                    lambda b=batch: self.ingest_events(b, broadcast=True)
                )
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
        await anyio.to_thread.run_sync(self.store.init_schema)
        await self.sse_hub.start()

        if self.flowable is not None:
            try:
                await self.flowable.deploy_process(DEFAULT_BPMN_PATH)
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
        self._started = False
