"""Repository protocol and shared additive-rollup helpers for EventStore."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from hackathon.live_contracts import (
    ALLOWED_CHANNELS,
    ALLOWED_RESOLUTIONS,
    BUCKET_MS_MAP,
    MAX_SERIES_POINTS,
    AlertCaseEvent,
    BpmnStateEvent,
    FraudSurgeEvent,
    IngestResult,
    PortfolioSnapshotEvent,
    SeriesBucket,
    SeriesResponse,
    TxnEvent,
)

DAY_MS: int = 86_400_000

RETENTION_MS: dict[str, int] = {
    "raw_events": DAY_MS,  # 24 hours
    "rollup_10s": 7 * DAY_MS,  # 7 days
    "rollup_1m": 30 * DAY_MS,  # 30 days
    "rollup_1h": 730 * DAY_MS,  # 2 years
}

FIXED_ROLLUP_TABLES: dict[str, str] = {
    "10s": "rollup_10s",
    "1m": "rollup_1m",
    "1h": "rollup_1h",
    "1d": "rollup_1d",
}

SPEND_ROLES: frozenset[str] = frozenset({"organic_spend", "spend"})
REVERSAL_ROLES: frozenset[str] = frozenset({"spend_reversal", "payment_reversal"})
NOTIFY_MAX_BYTES: int = 7999


@dataclass(slots=True)
class MutableRollup:
    """Additive sufficient-statistic accumulator shared by memory and PG stores."""

    n: int
    spend: float
    spend_sq: float
    rev: float
    fx: int
    stress: int
    min_amt: float
    max_amt: float
    fraud_count: int = 0
    fraud_chf: float = 0.0

    @classmethod
    def from_event(cls, ev: TxnEvent) -> MutableRollup:
        spend = ev.amount_chf if ev.txn_role in SPEND_ROLES else 0.0
        rev = ev.amount_chf if ev.txn_role in REVERSAL_ROLES else 0.0
        return cls(
            n=1,
            spend=spend,
            spend_sq=spend * spend,
            rev=rev,
            fx=1 if ev.is_fx else 0,
            stress=1 if ev.is_stress else 0,
            min_amt=ev.amount_chf,
            max_amt=ev.amount_chf,
            fraud_count=1 if ev.is_fraud_suspect else 0,
            fraud_chf=ev.amount_chf if ev.is_fraud_suspect else 0.0,
        )

    def add_event(self, ev: TxnEvent) -> None:
        spend = ev.amount_chf if ev.txn_role in SPEND_ROLES else 0.0
        rev = ev.amount_chf if ev.txn_role in REVERSAL_ROLES else 0.0
        self.n += 1
        self.spend += spend
        self.spend_sq += spend * spend
        self.rev += rev
        self.fx += 1 if ev.is_fx else 0
        self.stress += 1 if ev.is_stress else 0
        self.min_amt = min(self.min_amt, ev.amount_chf)
        self.max_amt = max(self.max_amt, ev.amount_chf)
        if ev.is_fraud_suspect:
            self.fraud_count += 1
            self.fraud_chf += ev.amount_chf

    def merge(self, other: MutableRollup) -> None:
        self.n += other.n
        self.spend += other.spend
        self.spend_sq += other.spend_sq
        self.rev += other.rev
        self.fx += other.fx
        self.stress += other.stress
        self.min_amt = min(self.min_amt, other.min_amt)
        self.max_amt = max(self.max_amt, other.max_amt)
        self.fraud_count += other.fraud_count
        self.fraud_chf += other.fraud_chf

    def copy(self) -> MutableRollup:
        return MutableRollup(
            n=self.n,
            spend=self.spend,
            spend_sq=self.spend_sq,
            rev=self.rev,
            fx=self.fx,
            stress=self.stress,
            min_amt=self.min_amt,
            max_amt=self.max_amt,
            fraud_count=self.fraud_count,
            fraud_chf=self.fraud_chf,
        )

    def to_bucket(self, t: int) -> SeriesBucket:
        return SeriesBucket(
            t=t,
            n=self.n,
            spend=self.spend,
            spend_sq=self.spend_sq,
            rev=self.rev,
            fx=self.fx,
            stress=self.stress,
            min=self.min_amt,
            max=self.max_amt,
            fraud_count=self.fraud_count,
            fraud_chf=self.fraud_chf,
        )


def event_dim_keys(ev: TxnEvent) -> tuple[str, str, str]:
    return ("ALL", f"scenario:{ev.scenario}", f"mcc:{ev.mcc_group}")


def ts_to_cycle_ym(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m")


def cycle_ym_to_ts_ms(ym: str) -> int:
    year = int(ym[0:4])
    month = int(ym[5:7])
    return int(datetime(year, month, 1, tzinfo=UTC).timestamp() * 1000)


def preaggregate_rollups(
    events: Sequence[TxnEvent],
) -> tuple[dict[str, dict[tuple[int, str], MutableRollup]], dict[tuple[str, str], MutableRollup]]:
    """Aggregate newly inserted events into per-resolution rollup deltas."""
    fixed: dict[str, dict[tuple[int, str], MutableRollup]] = {
        res: {} for res in FIXED_ROLLUP_TABLES
    }
    cycle: dict[tuple[str, str], MutableRollup] = {}

    for ev in events:
        dims = event_dim_keys(ev)
        ym = ts_to_cycle_ym(ev.ts_ms)
        for res in FIXED_ROLLUP_TABLES:
            bms = BUCKET_MS_MAP[res]
            bucket_t = (ev.ts_ms // bms) * bms
            table_map = fixed[res]
            for dk in dims:
                key = (bucket_t, dk)
                acc = table_map.get(key)
                if acc is None:
                    table_map[key] = MutableRollup.from_event(ev)
                else:
                    acc.add_event(ev)
        for dk in dims:
            ckey = (ym, dk)
            cacc = cycle.get(ckey)
            if cacc is None:
                cycle[ckey] = MutableRollup.from_event(ev)
            else:
                cacc.add_event(ev)

    return fixed, cycle


def validate_query_args(from_ms: int, to_ms: int, resolution: str, max_points: int) -> int:
    if resolution not in ALLOWED_RESOLUTIONS:
        raise ValueError(f"unsupported resolution {resolution!r}; expected {ALLOWED_RESOLUTIONS}")
    if isinstance(from_ms, bool) or not isinstance(from_ms, int) or from_ms < 0:
        raise ValueError(f"from_ms must be a non-negative int, got {from_ms!r}")
    if isinstance(to_ms, bool) or not isinstance(to_ms, int) or to_ms < from_ms:
        raise ValueError(f"to_ms ({to_ms!r}) must be >= from_ms ({from_ms!r})")
    if isinstance(max_points, bool) or not isinstance(max_points, int):
        raise TypeError(f"max_points must be an int, got {max_points!r}")
    return max(1, min(max_points, MAX_SERIES_POINTS))


def encode_notify_payload(payload: dict[str, Any], channel: str) -> tuple[str, str]:
    if channel not in ALLOWED_CHANNELS:
        raise ValueError(f"channel {channel!r} not in allowlist {ALLOWED_CHANNELS}")
    if not isinstance(payload, dict):
        raise TypeError("notify payload must be a dict")
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    if len(raw.encode("utf-8")) > NOTIFY_MAX_BYTES:
        raise ValueError(f"notify payload exceeds {NOTIFY_MAX_BYTES} byte PG NOTIFY cap")
    return channel, raw


@runtime_checkable
class EventStore(Protocol):
    def init_schema(self) -> None: ...
    def ingest_batch(self, events: Sequence[TxnEvent], notify: bool = True) -> IngestResult: ...
    def query_series(
        self,
        from_ms: int,
        to_ms: int,
        resolution: str,
        dim_key: str = "ALL",
        max_points: int = 500,
    ) -> SeriesResponse: ...
    def fetch_events_after(self, seq_id: int, limit: int = 2000) -> list[tuple[int, TxnEvent]]: ...
    def fetch_events_window(
        self, from_ms: int, to_ms: int, limit: int = 50000
    ) -> list[TxnEvent]: ...
    def current_watermark(self) -> int: ...
    def save_snapshot(self, snapshot: PortfolioSnapshotEvent) -> None: ...
    def latest_snapshot(self) -> PortfolioSnapshotEvent | None: ...
    def save_alerts(self, alerts: Sequence[AlertCaseEvent]) -> int: ...
    def recent_alerts(self, limit: int = 50) -> list[AlertCaseEvent]: ...
    def save_bpmn_event(self, event: BpmnStateEvent) -> None: ...
    def recent_bpmn_events(self, limit: int = 50) -> list[BpmnStateEvent]: ...
    def save_fraud_surge(self, event: FraudSurgeEvent) -> None: ...
    def latest_fraud_surge(self) -> FraudSurgeEvent | None: ...
    def recent_fraud_events(self, limit: int = 50) -> list[tuple[int, TxnEvent]]: ...
    def upsert_account_states(self, states: Sequence[dict[str, Any]]) -> None: ...
    def list_account_states(self, limit: int = 500) -> list[dict[str, Any]]: ...
    def prune_retention(self, now_ms: int) -> dict[str, int]: ...
    def health_check(self) -> bool: ...
    def notify_channel(
        self, payload: dict[str, Any], channel: str = "hackathon_events"
    ) -> None: ...
    def listen_channel(
        self, channel: str = "hackathon_events"
    ) -> AsyncIterator[dict[str, Any]]: ...
    def close(self) -> None: ...
