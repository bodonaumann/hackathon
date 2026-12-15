"""Thread-safe in-memory EventStore test double with full PostgresStore parity."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from hackathon.live_contracts import (
    ALLOWED_CHANNELS,
    BUCKET_MS_MAP,
    AlertCaseEvent,
    BpmnStateEvent,
    FraudSurgeEvent,
    IngestResult,
    PortfolioSnapshotEvent,
    SeriesBucket,
    SeriesResponse,
    TxnEvent,
)
from hackathon.store.protocol import (
    CANONICAL_LOAD_ORDER,
    FIXED_ROLLUP_TABLES,
    RETENTION_MS,
    MutableRollup,
    cycle_ym_to_ts_ms,
    encode_notify_payload,
    iter_canonical_csv_tables,
    preaggregate_rollups,
    ts_to_cycle_ym,
    validate_query_args,
)


class InMemoryEventStore:
    """In-memory EventStore for DB-less CI and unit tests."""

    # ponytail: single process-local RLock; fine for unit tests & small in-memory runs.
    # Production deployments use PostgresStore with MVCC and LISTEN/NOTIFY.

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._next_seq = 1
        self._events_by_seq: dict[int, TxnEvent] = {}
        self._seen_event_ids: set[str] = set()
        self._rollups: dict[str, dict[tuple[int, str], MutableRollup]] = {
            res: {} for res in FIXED_ROLLUP_TABLES
        }
        self._cycle_rollups: dict[tuple[str, str], MutableRollup] = {}
        self._snapshots: dict[str, PortfolioSnapshotEvent] = {}
        self._alerts: dict[str, AlertCaseEvent] = {}
        self._next_bpmn_id = 1
        self._bpmn_events: list[tuple[int, BpmnStateEvent]] = []
        self._fraud_surges: dict[str, FraudSurgeEvent] = {}
        self._account_states: dict[str, dict[str, Any]] = {}
        self._canonical_tables: dict[str, dict[str, dict[str, str]]] = {
            tbl: {} for tbl in CANONICAL_LOAD_ORDER
        }
        self._listeners: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]]
        ] = {ch: [] for ch in ALLOWED_CHANNELS}

    def init_schema(self) -> None:
        with self._lock:
            self._closed = False

    def ingest_batch(self, events: Sequence[TxnEvent], notify: bool = True) -> IngestResult:
        notify_msg: dict[str, Any] | None = None
        with self._lock:
            inserted: list[tuple[int, TxnEvent]] = []
            deduped = 0
            for ev in events:
                if ev.event_id in self._seen_event_ids:
                    deduped += 1
                    continue
                seq = self._next_seq
                self._next_seq += 1
                self._seen_event_ids.add(ev.event_id)
                self._events_by_seq[seq] = ev
                inserted.append((seq, ev))

            if inserted:
                new_events = [ev for _, ev in inserted]
                fixed_deltas, cycle_deltas = preaggregate_rollups(new_events)
                for res, delta_map in fixed_deltas.items():
                    target = self._rollups[res]
                    for key, delta in delta_map.items():
                        existing = target.get(key)
                        if existing is None:
                            target[key] = delta
                        else:
                            existing.merge(delta)
                for ckey, cdelta in cycle_deltas.items():
                    existing = self._cycle_rollups.get(ckey)
                    if existing is None:
                        self._cycle_rollups[ckey] = cdelta
                    else:
                        existing.merge(cdelta)

                if notify:
                    notify_msg = {
                        "min_seq": inserted[0][0],
                        "max_seq": inserted[-1][0],
                        "count": len(inserted),
                    }

            watermark = max(self._events_by_seq.keys(), default=0)
            result = IngestResult(
                accepted=len(inserted),
                deduped=deduped,
                watermark_seq_id=watermark,
                inserted=tuple(inserted),
            )

        if notify_msg is not None:
            self.notify_channel(notify_msg, channel="hackathon_events")
        return result

    def query_series(
        self,
        from_ms: int,
        to_ms: int,
        resolution: str,
        dim_key: str = "ALL",
        max_points: int = 500,
    ) -> SeriesResponse:
        limit = validate_query_args(from_ms, to_ms, resolution, max_points)
        with self._lock:
            watermark = max(self._events_by_seq.keys(), default=0)
            buckets: list[SeriesBucket] = []

            if resolution == "1s":
                acc_map: dict[int, MutableRollup] = {}
                for ev in self._events_by_seq.values():
                    if ev.ts_ms < from_ms or ev.ts_ms > to_ms:
                        continue
                    if not _matches_dim_key(ev, dim_key):
                        continue
                    bt = (ev.ts_ms // 1_000) * 1_000
                    acc = acc_map.get(bt)
                    if acc is None:
                        acc_map[bt] = MutableRollup.from_event(ev)
                    else:
                        acc.add_event(ev)
                buckets = [acc_map[t].to_bucket(t) for t in sorted(acc_map)]

            elif resolution == "5m":
                bms = BUCKET_MS_MAP["5m"]
                start_b = (from_ms // bms) * bms
                end_b = (to_ms // bms) * bms
                acc_map = {}
                for (b_t, dk), r in self._rollups["1m"].items():
                    if dk != dim_key:
                        continue
                    re_t = (b_t // bms) * bms
                    if re_t < start_b or re_t > end_b:
                        continue
                    acc = acc_map.get(re_t)
                    if acc is None:
                        acc_map[re_t] = r.copy()
                    else:
                        acc.merge(r)
                buckets = [acc_map[t].to_bucket(t) for t in sorted(acc_map)]

            elif resolution in FIXED_ROLLUP_TABLES:
                bms = BUCKET_MS_MAP[resolution]
                start_b = (from_ms // bms) * bms
                end_b = (to_ms // bms) * bms
                matched = [
                    (b_t, r)
                    for (b_t, dk), r in self._rollups[resolution].items()
                    if dk == dim_key and start_b <= b_t <= end_b
                ]
                matched.sort(key=lambda item: item[0])
                buckets = [r.to_bucket(b_t) for b_t, r in matched]

            else:  # "cycle"
                from_ym = ts_to_cycle_ym(from_ms)
                to_ym = ts_to_cycle_ym(to_ms)
                matched_c = [
                    (ym, r)
                    for (ym, dk), r in self._cycle_rollups.items()
                    if dk == dim_key and from_ym <= ym <= to_ym
                ]
                matched_c.sort(key=lambda item: item[0])
                buckets = [r.to_bucket(cycle_ym_to_ts_ms(ym)) for ym, r in matched_c]

        truncated = len(buckets) > limit
        if truncated:
            buckets = buckets[-limit:]

        return SeriesResponse(
            resolution=resolution,
            bucket_ms=BUCKET_MS_MAP[resolution],
            watermark_seq_id=watermark,
            truncated=truncated,
            points=buckets,
            server_ts_ms=int(time.time() * 1000),
        )

    def fetch_events_after(self, seq_id: int, limit: int = 2000) -> list[tuple[int, TxnEvent]]:
        if limit <= 0:
            return []
        with self._lock:
            items = [(s, ev) for s, ev in self._events_by_seq.items() if s > seq_id]
            items.sort(key=lambda pair: pair[0])
            return items[:limit]

    def fetch_events_window(self, from_ms: int, to_ms: int, limit: int = 50000) -> list[TxnEvent]:
        if limit <= 0:
            return []
        with self._lock:
            items = [
                (ev.ts_ms, s, ev)
                for s, ev in self._events_by_seq.items()
                if from_ms <= ev.ts_ms <= to_ms
            ]
            items.sort(key=lambda tup: (tup[0], tup[1]))
            return [ev for _, _, ev in items[:limit]]

    def current_watermark(self) -> int:
        with self._lock:
            return max(self._events_by_seq.keys(), default=0)

    def save_snapshot(self, snapshot: PortfolioSnapshotEvent) -> None:
        with self._lock:
            self._snapshots[snapshot.snapshot_id] = snapshot

    def latest_snapshot(self) -> PortfolioSnapshotEvent | None:
        with self._lock:
            if not self._snapshots:
                return None
            return max(self._snapshots.values(), key=lambda s: (s.ts_ms, s.seq_id))

    def save_alerts(self, alerts: Sequence[AlertCaseEvent]) -> int:
        with self._lock:
            inserted = 0
            for alert in alerts:
                if alert.case_id not in self._alerts:
                    self._alerts[alert.case_id] = alert
                    inserted += 1
            return inserted

    def recent_alerts(self, limit: int = 50) -> list[AlertCaseEvent]:
        if limit <= 0:
            return []
        with self._lock:
            ordered = sorted(
                self._alerts.values(), key=lambda a: (a.ts_ms, a.case_id), reverse=True
            )
            return ordered[:limit]

    def save_bpmn_event(self, event: BpmnStateEvent) -> None:
        with self._lock:
            eid = self._next_bpmn_id
            self._next_bpmn_id += 1
            self._bpmn_events.append((eid, event))

    def recent_bpmn_events(self, limit: int = 50) -> list[BpmnStateEvent]:
        if limit <= 0:
            return []
        with self._lock:
            ordered = sorted(
                self._bpmn_events, key=lambda pair: (pair[1].ts_ms, pair[0]), reverse=True
            )
            return [ev for _, ev in ordered[:limit]]

    def save_fraud_surge(self, event: FraudSurgeEvent) -> None:
        with self._lock:
            self._fraud_surges[event.surge_id] = event

    def latest_fraud_surge(self) -> FraudSurgeEvent | None:
        with self._lock:
            if not self._fraud_surges:
                return None
            return max(self._fraud_surges.values(), key=lambda e: (e.ts_ms, e.surge_id))

    def recent_fraud_events(self, limit: int = 50) -> list[tuple[int, TxnEvent]]:
        if limit <= 0:
            return []
        with self._lock:
            matched = [
                (seq, ev) for seq, ev in self._events_by_seq.items() if ev.is_fraud_suspect
            ]
            matched.sort(key=lambda pair: (pair[1].ts_ms, pair[0]), reverse=True)
            return matched[:limit]

    def upsert_account_states(self, states: Sequence[dict[str, Any]]) -> None:
        with self._lock:
            for st in states:
                acct_id = st.get("account_id")
                if not isinstance(acct_id, str) or not acct_id.strip():
                    raise ValueError("account state must contain non-empty 'account_id'")
                self._account_states[acct_id] = copy.deepcopy(dict(st))

    def list_account_states(self, limit: int = 500) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._lock:
            ordered = sorted(
                self._account_states.values(),
                key=lambda s: (int(s.get("updated_ts_ms", 0)), str(s["account_id"])),
                reverse=True,
            )
            return [copy.deepcopy(s) for s in ordered[:limit]]

    def prune_retention(self, now_ms: int) -> dict[str, int]:
        deleted: dict[str, int] = {}
        with self._lock:
            raw_cutoff = now_ms - RETENTION_MS["raw_events"]
            to_drop = [s for s, ev in self._events_by_seq.items() if ev.ts_ms < raw_cutoff]
            for s in to_drop:
                ev = self._events_by_seq.pop(s)
                self._seen_event_ids.discard(ev.event_id)
            deleted["raw_events"] = len(to_drop)

            for res, tbl in (("10s", "rollup_10s"), ("1m", "rollup_1m"), ("1h", "rollup_1h")):
                cutoff = now_ms - RETENTION_MS[tbl]
                rmap = self._rollups[res]
                rdrop = [k for k in rmap if k[0] < cutoff]
                for k in rdrop:
                    del rmap[k]
                deleted[tbl] = len(rdrop)

        return deleted

    def health_check(self) -> bool:
        with self._lock:
            return not self._closed

    def import_dataset_zip(self, source: str | Path) -> dict[str, int]:
        pk_map = {
            "merchant_categories": "mcc",
            "txn_type_codes": "txn_type_code",
            "customers": "customer_id",
            "accounts": "account_id",
            "cards": "card_id",
            "account_statements": "statement_id",
            "cleared_transactions": "transaction_id",
        }
        loaded = list(iter_canonical_csv_tables(source))
        with self._lock:
            for tbl, _cols, rows in loaded:
                pk_col = pk_map[tbl]
                bucket = self._canonical_tables[tbl]
                for row in rows:
                    pk_val = row[pk_col]
                    if pk_val not in bucket:
                        bucket[pk_val] = dict(row)
            return {tbl: len(self._canonical_tables[tbl]) for tbl in CANONICAL_LOAD_ORDER}

    def fetch_canonical_accounts(self, limit: int = 500) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        with self._lock:
            customers = self._canonical_tables["customers"]
            rows: list[dict[str, Any]] = []
            for acct_id in sorted(self._canonical_tables["accounts"]):
                a = self._canonical_tables["accounts"][acct_id]
                c = customers.get(a.get("customer_id", ""), {})
                rows.append(
                    {
                        "account_id": acct_id,
                        "customer_id": a.get("customer_id", ""),
                        "credit_limit_chf": float(a.get("credit_limit_amt") or 0.0),
                        "current_balance_chf": round(
                            int(a.get("current_balance_amt") or 0) / 100.0, 2
                        ),
                        "fixed_payment_code": a.get("fixed_payment_code") or "FULL",
                        "segment_code": a.get("segment_code") or "PRIVATE",
                        "branch_code": c.get("branch_code") or "",
                    }
                )
                if len(rows) >= limit:
                    break
            return rows

    def canonical_dataset_summary(self) -> dict[str, Any]:
        with self._lock:
            counts = {tbl: len(self._canonical_tables[tbl]) for tbl in CANONICAL_LOAD_ORDER}
            accts = list(self._canonical_tables["accounts"].values())
            stmts = list(self._canonical_tables["account_statements"].values())
            acct_n = len(accts)
            tot_limit = sum(float(a.get("credit_limit_amt") or 0.0) for a in accts)
            tot_bal = sum(int(a.get("current_balance_amt") or 0) / 100.0 for a in accts)
            stmt_n = len(stmts)
            stmt_ok = sum(
                1
                for s in stmts
                if int(s.get("opening_balance_amt") or 0)
                + int(s.get("total_debits_amt") or 0)
                - int(s.get("total_credits_amt") or 0)
                == int(s.get("closing_balance_amt") or 0)
            )
            return {
                "loaded": acct_n > 0,
                "counts": counts,
                "accounts_chf": {
                    "count": acct_n,
                    "total_credit_limit_chf": round(tot_limit, 2),
                    "avg_credit_limit_chf": round(tot_limit / acct_n, 2) if acct_n else 0.0,
                    "total_current_balance_chf": round(tot_bal, 2),
                },
                "statements_chf": {
                    "count": stmt_n,
                    "statement_math_ok_count": stmt_ok,
                    "statement_math_ok_rate": round(stmt_ok / stmt_n, 6) if stmt_n else 1.0,
                },
            }

    def notify_channel(self, payload: dict[str, Any], channel: str = "hackathon_events") -> None:
        ch, raw = encode_notify_payload(payload, channel)
        with self._lock:
            subs = list(self._listeners[ch])
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, json.loads(raw))

    async def listen_channel(
        self, channel: str = "hackathon_events"
    ) -> AsyncIterator[dict[str, Any]]:
        if channel not in ALLOWED_CHANNELS:
            raise ValueError(f"channel {channel!r} not in allowlist {ALLOWED_CHANNELS}")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        entry = (loop, queue)
        with self._lock:
            self._listeners[channel].append(entry)
        try:
            while True:
                msg = await queue.get()
                if msg is None:
                    break
                yield msg
        finally:
            with self._lock:
                if entry in self._listeners[channel]:
                    self._listeners[channel].remove(entry)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            all_subs = [sub for subs in self._listeners.values() for sub in subs]
        for loop, queue in all_subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, None)


def _matches_dim_key(ev: TxnEvent, dim_key: str) -> bool:
    if dim_key == "ALL":
        return True
    if dim_key.startswith("scenario:"):
        return ev.scenario == dim_key[len("scenario:") :]
    if dim_key.startswith("mcc:"):
        return ev.mcc_group == dim_key[len("mcc:") :]
    return False
