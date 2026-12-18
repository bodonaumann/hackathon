"""SSE fan-out hub backed by PostgreSQL LISTEN/NOTIFY."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import anyio

from hackathon.live_contracts import TxnEvent
from hackathon.store.protocol import EventStore

logger = logging.getLogger(__name__)

# Operational defaults documented in SPEC.md [API-1].
DEFAULT_MAX_SSE_CLIENTS: int = 100
DEFAULT_CLIENT_QUEUE_SIZE: int = 256
DEFAULT_REPLAY_CAP: int = 2000
DEFAULT_KEEPALIVE_S: float = 15.0
DEFAULT_LISTEN_CHANNEL: str = "hackathon_events"

SSE_HEADERS: dict[str, str] = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
}

_DIM_VAL_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_BROADCAST_KINDS: frozenset[str] = frozenset(
    {"model_snapshot", "alert", "bpmn_state", "fraud_surge", "clearing_batch", "task_update"}
)

_QueueItem = tuple[int | None, str, dict[str, Any]] | None


def validate_dim_key(dim: str) -> str:
    """Validate SSE / series dim filter (`ALL`, `scenario:<name>`, `mcc:<group>`)."""
    if not isinstance(dim, str) or not dim:
        raise ValueError("dim must be a non-empty string")
    if dim == "ALL":
        return dim
    if dim.startswith("scenario:"):
        val = dim[len("scenario:") :]
        if _DIM_VAL_RE.match(val):
            return dim
    elif dim.startswith("mcc:"):
        val = dim[len("mcc:") :]
        if _DIM_VAL_RE.match(val):
            return dim
    raise ValueError(f"invalid dim filter: {dim!r}")


def matches_dim(ev: TxnEvent, dim: str) -> bool:
    """Return True if TxnEvent satisfies the subscriber's dim filter."""
    if dim == "ALL":
        return True
    if dim.startswith("scenario:"):
        return ev.scenario == dim[len("scenario:") :]
    if dim.startswith("mcc:"):
        return ev.mcc_group == dim[len("mcc:") :]
    return False


def format_sse(
    event: str,
    data: Mapping[str, Any],
    *,
    event_id: int | str | None = None,
) -> str:
    """Format a single Server-Sent Event frame."""
    payload = json.dumps(data, separators=(",", ":"), sort_keys=False)
    if event_id is not None:
        return f"id: {event_id}\nevent: {event}\ndata: {payload}\n\n"
    return f"event: {event}\ndata: {payload}\n\n"


@dataclass(slots=True)
class SseSubscriber:
    """Bounded per-client SSE subscription state."""

    sub_id: int
    dim: str
    queue: asyncio.Queue[_QueueItem]
    dropped: bool = False
    drop_reason: str = ""


class SseHub:
    """Single-listener PG LISTEN/NOTIFY fan-out hub with gapless Last-Event-ID resume.

    # ponytail: in-process fan-out caps a single API worker at MAX_SSE_CLIENTS (default 100);
    # horizontal scaling runs multiple workers all listening to PG LISTEN/NOTIFY without
    # sticky sessions.
    """

    def __init__(
        self,
        store: EventStore,
        *,
        max_clients: int = DEFAULT_MAX_SSE_CLIENTS,
        client_queue_size: int = DEFAULT_CLIENT_QUEUE_SIZE,
        replay_cap: int = DEFAULT_REPLAY_CAP,
        keepalive_s: float = DEFAULT_KEEPALIVE_S,
        channel: str = DEFAULT_LISTEN_CHANNEL,
        scenario_getter: Callable[[], str] | None = None,
        reconnect_backoff_s: float = 0.25,
        max_reconnect_backoff_s: float = 5.0,
    ) -> None:
        if max_clients < 1:
            raise ValueError(f"max_clients must be >= 1, got {max_clients}")
        if client_queue_size < 1:
            raise ValueError(f"client_queue_size must be >= 1, got {client_queue_size}")
        if replay_cap < 1:
            raise ValueError(f"replay_cap must be >= 1, got {replay_cap}")
        if keepalive_s <= 0:
            raise ValueError(f"keepalive_s must be > 0, got {keepalive_s}")

        self._store = store
        self._max_clients = max_clients
        self._client_queue_size = client_queue_size
        self._replay_cap = replay_cap
        self._keepalive_s = float(keepalive_s)
        self._channel = channel
        self._scenario_getter = scenario_getter or (lambda: "baseline")
        self._reconnect_backoff_s = float(reconnect_backoff_s)
        self._max_reconnect_backoff_s = float(max_reconnect_backoff_s)

        self._subscribers: dict[int, SseSubscriber] = {}
        self._next_sub_id = 1
        self._last_dispatched_seq = 0
        self._stopping = False
        self._listener_task: asyncio.Task[None] | None = None

    @property
    def client_count(self) -> int:
        return len(self._subscribers)

    @property
    def max_clients(self) -> int:
        return self._max_clients

    @property
    def is_running(self) -> bool:
        return self._listener_task is not None and not self._listener_task.done()

    @property
    def last_dispatched_seq(self) -> int:
        return self._last_dispatched_seq

    async def start(self) -> None:
        """Start the single dedicated LISTEN/NOTIFY background task."""
        if self.is_running:
            return
        self._stopping = False
        self._last_dispatched_seq = await anyio.to_thread.run_sync(self._store.current_watermark)
        self._listener_task = asyncio.create_task(self._listen_loop(), name="sse-pg-listener")
        # Allow listener task to enter listen_channel() before returning.
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    async def stop(self) -> None:
        """Stop the listener task and cleanly close all connected subscribers."""
        self._stopping = True
        task = self._listener_task
        self._listener_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        for sub in list(self._subscribers.values()):
            self._signal_close(sub)

    def register(self, dim: str = "ALL") -> SseSubscriber | None:
        """Register a subscriber queue BEFORE replay so zero live events are missed."""
        valid_dim = validate_dim_key(dim)
        if len(self._subscribers) >= self._max_clients:
            return None
        sub_id = self._next_sub_id
        self._next_sub_id += 1
        sub = SseSubscriber(
            sub_id=sub_id,
            dim=valid_dim,
            queue=asyncio.Queue(maxsize=self._client_queue_size),
        )
        self._subscribers[sub_id] = sub
        return sub

    def unregister(self, sub: SseSubscriber) -> None:
        """Remove a subscriber on disconnect or error."""
        self._subscribers.pop(sub.sub_id, None)

    def _drain_queue(self, queue: asyncio.Queue[_QueueItem]) -> None:
        while not queue.empty():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _signal_close(self, sub: SseSubscriber) -> None:
        self._drain_queue(sub.queue)
        try:
            sub.queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    def _enqueue(self, sub: SseSubscriber, item: tuple[int | None, str, dict[str, Any]]) -> None:
        if sub.dropped:
            return
        try:
            sub.queue.put_nowait(item)
        except asyncio.QueueFull:
            sub.dropped = True
            sub.drop_reason = "slow_client"
            self._signal_close(sub)

    def _broadcast_tick(self, seq_id: int, ev: TxnEvent) -> None:
        if not self._subscribers:
            return
        payload = {"seq_id": seq_id, "event": ev.to_dict()}
        item: tuple[int | None, str, dict[str, Any]] = (seq_id, "tick", payload)
        for sub in list(self._subscribers.values()):
            if matches_dim(ev, sub.dim):
                self._enqueue(sub, item)

    def _broadcast_event(self, event_name: str, data: dict[str, Any]) -> None:
        if not self._subscribers:
            return
        item: tuple[int | None, str, dict[str, Any]] = (None, event_name, data)
        for sub in list(self._subscribers.values()):
            self._enqueue(sub, item)

    async def _hydrate_kind_payload(
        self, kind: str, payload: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        data = payload.get("data")
        if isinstance(data, dict):
            return data
        if kind == "model_snapshot":
            snap = await anyio.to_thread.run_sync(self._store.latest_snapshot)
            return snap.to_dict() if snap is not None else None
        if kind == "alert":
            alerts = await anyio.to_thread.run_sync(self._store.recent_alerts, 50)
            case_id = payload.get("case_id")
            if case_id:
                for a in alerts:
                    if a.case_id == case_id:
                        return a.to_dict()
            return alerts[0].to_dict() if alerts else None
        if kind == "bpmn_state":
            evts = await anyio.to_thread.run_sync(self._store.recent_bpmn_events, 50)
            run_id = payload.get("run_id")
            task_id = payload.get("task_id")
            if run_id:
                for e in evts:
                    if e.run_id == run_id and (not task_id or e.task_id == task_id):
                        return e.to_dict()
            return evts[0].to_dict() if evts else None
        if kind == "fraud_surge":
            surge = await anyio.to_thread.run_sync(self._store.latest_fraud_surge)
            return surge.to_dict() if surge is not None else None
        return None

    async def _handle_notification(self, payload: Mapping[str, Any]) -> None:
        if "max_seq" in payload or "min_seq" in payload:
            min_seq = payload.get("min_seq")
            max_seq = payload.get("max_seq")
            if isinstance(min_seq, int) and not isinstance(min_seq, bool) and min_seq >= 1:
                self._last_dispatched_seq = max(self._last_dispatched_seq, min_seq - 1)
            upper_seq = (
                max_seq
                if isinstance(max_seq, int) and not isinstance(max_seq, bool) and max_seq >= 1
                else None
            )

            while not self._stopping:
                if upper_seq is not None and self._last_dispatched_seq >= upper_seq:
                    break
                rows = await anyio.to_thread.run_sync(
                    self._store.fetch_events_after,
                    self._last_dispatched_seq,
                    self._replay_cap,
                )
                if not rows:
                    break
                for seq_id, ev in rows:
                    if upper_seq is not None and seq_id > upper_seq:
                        break
                    self._last_dispatched_seq = max(self._last_dispatched_seq, seq_id)
                    self._broadcast_tick(seq_id, ev)
                if len(rows) < self._replay_cap or (
                    upper_seq is not None and rows[-1][0] >= upper_seq
                ):
                    break
            return

        kind = payload.get("kind")
        if isinstance(kind, str) and kind in _BROADCAST_KINDS:
            data = await self._hydrate_kind_payload(kind, payload)
            if data is not None:
                self._broadcast_event(kind, data)

    async def _listen_loop(self) -> None:
        backoff = self._reconnect_backoff_s
        while not self._stopping:
            try:
                async for payload in self._store.listen_channel(self._channel):
                    if self._stopping:
                        break
                    backoff = self._reconnect_backoff_s
                    if isinstance(payload, Mapping):
                        await self._handle_notification(payload)
                if self._stopping:
                    break
                await asyncio.sleep(backoff)
            except Exception as exc:  # noqa: BLE001
                if self._stopping:
                    break
                logger.warning("SSE LISTEN loop error (%s); reconnecting in %.2fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(self._max_reconnect_backoff_s, backoff * 2.0)

    async def stream(
        self,
        sub: SseSubscriber,
        *,
        last_event_id: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield SSE frames with gapless Last-Event-ID replay, dedup, keepalive, and drop guard."""
        try:
            watermark = await anyio.to_thread.run_sync(self._store.current_watermark)
            yield format_sse(
                "hello",
                {
                    "server_ts_ms": int(time.time() * 1000),
                    "watermark_seq_id": watermark,
                    "scenario": self._scenario_getter(),
                },
            )

            last_sent_seq = watermark
            if last_event_id is not None:
                if last_event_id > watermark:
                    yield format_sse(
                        "resync",
                        {
                            "reason": "cursor_ahead",
                            "watermark_seq_id": watermark,
                            "server_ts_ms": int(time.time() * 1000),
                        },
                    )
                    last_sent_seq = watermark
                elif watermark - last_event_id > self._replay_cap:
                    yield format_sse(
                        "resync",
                        {
                            "reason": "gap_exceeded",
                            "watermark_seq_id": watermark,
                            "server_ts_ms": int(time.time() * 1000),
                        },
                    )
                    last_sent_seq = watermark
                else:
                    last_sent_seq = last_event_id
                    missed = await anyio.to_thread.run_sync(
                        self._store.fetch_events_after,
                        last_event_id,
                        self._replay_cap + 1,
                    )
                    if len(missed) > self._replay_cap:
                        yield format_sse(
                            "resync",
                            {
                                "reason": "gap_exceeded",
                                "watermark_seq_id": watermark,
                                "server_ts_ms": int(time.time() * 1000),
                            },
                        )
                        last_sent_seq = watermark
                    else:
                        for seq_id, ev in missed:
                            last_sent_seq = max(last_sent_seq, seq_id)
                            if matches_dim(ev, sub.dim):
                                yield format_sse(
                                    "tick",
                                    {"seq_id": seq_id, "event": ev.to_dict()},
                                    event_id=seq_id,
                                )

            while not self._stopping:
                if sub.dropped:
                    wm = await anyio.to_thread.run_sync(self._store.current_watermark)
                    yield format_sse(
                        "resync",
                        {
                            "reason": sub.drop_reason or "slow_client",
                            "watermark_seq_id": wm,
                            "server_ts_ms": int(time.time() * 1000),
                        },
                    )
                    break

                try:
                    item = await asyncio.wait_for(sub.queue.get(), timeout=self._keepalive_s)
                except TimeoutError:
                    if sub.dropped:
                        wm = await anyio.to_thread.run_sync(self._store.current_watermark)
                        yield format_sse(
                            "resync",
                            {
                                "reason": sub.drop_reason or "slow_client",
                                "watermark_seq_id": wm,
                                "server_ts_ms": int(time.time() * 1000),
                            },
                        )
                        break
                    yield ": keepalive\n\n"
                    continue

                if item is None:
                    if sub.dropped:
                        wm = await anyio.to_thread.run_sync(self._store.current_watermark)
                        yield format_sse(
                            "resync",
                            {
                                "reason": sub.drop_reason or "slow_client",
                                "watermark_seq_id": wm,
                                "server_ts_ms": int(time.time() * 1000),
                            },
                        )
                    break

                ev_id, ev_name, data = item
                if ev_name == "tick" and ev_id is not None:
                    if ev_id <= last_sent_seq:
                        continue
                    last_sent_seq = ev_id
                yield format_sse(ev_name, data, event_id=ev_id)
        finally:
            self.unregister(sub)
