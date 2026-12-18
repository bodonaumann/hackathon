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

from hackathon.contract.schema import ISO_MCC_LABELS, MCC_GROUP_LABELS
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
    DEFAULT_WALLET_TOKEN_RATE,
    FIXED_ROLLUP_TABLES,
    RETENTION_MS,
    MutableRollup,
    WalletIdAssigner,
    assemble_customer_detail_dict,
    assemble_customer_list_and_counts,
    build_customer_account_record,
    build_customer_record_from_row,
    cycle_ym_to_ts_ms,
    encode_notify_payload,
    iter_canonical_csv_tables,
    preaggregate_rollups,
    summarize_organic_spend_preferences,
    synthesize_customer_contact,
    ts_to_cycle_ym,
    validate_customer_list_args,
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
        self._authorized_txns: dict[str, dict[str, Any]] = {}
        self._clearing_batches: list[dict[str, Any]] = []
        self._user_profiles: dict[str, dict[str, Any]] = {}
        self._listeners: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]]
        ] = {ch: [] for ch in ALLOWED_CHANNELS}

    def init_schema(self) -> None:
        with self._lock:
            self._closed = False
            self.backfill_wallet_ids()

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
                self.ensure_live_accounts_registered([ev.account_id for _, ev in inserted])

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

    def recent_events(self, limit: int) -> list[tuple[int, TxnEvent]]:
        if limit <= 0:
            return []
        with self._lock:
            return sorted(
                self._events_by_seq.items(), key=lambda pair: (pair[1].ts_ms, pair[0]), reverse=True
            )[:limit]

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
            acct_ids: list[str] = []
            for st in states:
                acct_id = st.get("account_id")
                if not isinstance(acct_id, str) or not acct_id.strip():
                    raise ValueError("account state must contain non-empty 'account_id'")
                acct_ids.append(acct_id)
                self._account_states[acct_id] = copy.deepcopy(dict(st))
            if acct_ids:
                self.ensure_live_accounts_registered(acct_ids)

    def ensure_live_accounts_registered(self, account_ids: Sequence[str]) -> int:
        created = 0
        with self._lock:
            accts_tbl = self._canonical_tables["accounts"]
            custs_tbl = self._canonical_tables["customers"]
            for raw_aid in account_ids:
                aid = str(raw_aid or "").strip()
                if not aid or aid in accts_tbl:
                    continue
                cid = f"CUST-{aid}"
                if cid not in custs_tbl:
                    synth = synthesize_customer_contact(customer_id=cid)
                    custs_tbl[cid] = {
                        "customer_id": cid,
                        "first_name": synth["first_name"],
                        "family_name": synth["family_name"],
                        "birth_date": "1985-06-15",
                        "language_code": synth["language_code"],
                        "gender_code": "",
                        "branch_code": synth["branch_code"],
                        "main_contact_id": f"CNT-{aid}",
                        "email": synth["email"],
                        "phone": synth["phone"],
                        "city": synth["city"],
                        "country_code": synth["country_code"],
                        "is_synthetic": "1",
                    }
                st = self._account_states.get(aid, {})
                lim = float(st.get("credit_limit_amt") or 10_000.0)
                if lim <= 0.0:
                    lim = 10_000.0
                accts_tbl[aid] = {
                    "institution_code": "ABC1",
                    "account_type_code": "0001",
                    "account_id": aid,
                    "customer_id": cid,
                    "credit_limit_amt": f"{lim:.2f}",
                    "cash_limit_amt": f"{round(lim * 0.2, 2):.2f}",
                    "current_cycle_nbr": "1",
                    "preferred_cycle_day": "15",
                    "number_active_cards": "1",
                    "current_balance_amt": "0",
                    "auto_status_code": "",
                    "manual_status_code": "",
                    "direct_debit_flag": "1",
                    "open_date": "2024-01-15",
                    "payment_history": "BBBBBBBBBBBBZZZZZZZZZZZZ",
                    "highest_payment_date": "",
                    "highest_payment_amt": "0",
                    "guarantee_type_code": "",
                    "fixed_payment_code": str(st.get("fixed_payment_code") or "FULL"),
                    "travel_insurance_flag": "0",
                    "segment_code": "PRIVATE",
                }
                created += 1
        return created

    def upsert_customers(
        self,
        customers: Sequence[dict[str, Any]],
        accounts: Sequence[dict[str, Any]] = (),
    ) -> dict[str, int]:
        c_cnt = 0
        a_cnt = 0
        with self._lock:
            custs_tbl = self._canonical_tables["customers"]
            accts_tbl = self._canonical_tables["accounts"]
            for c in customers:
                cid = str(c.get("customer_id") or "").strip()
                if not cid:
                    raise ValueError("customer record must contain non-empty 'customer_id'")
                synth = synthesize_customer_contact(
                    customer_id=cid,
                    first_name=str(c.get("first_name") or ""),
                    family_name=str(c.get("family_name") or ""),
                    branch_code=str(c.get("branch_code") or ""),
                    language_code=str(c.get("language_code") or ""),
                    email=str(c.get("email") or ""),
                    phone=str(c.get("phone") or ""),
                    city=str(c.get("city") or ""),
                    country_code=str(c.get("country_code") or ""),
                    is_synthetic=bool(c.get("is_synthetic", True)),
                )
                custs_tbl[cid] = {
                    "customer_id": cid,
                    "first_name": synth["first_name"],
                    "family_name": synth["family_name"],
                    "birth_date": str(c.get("birth_date") or ""),
                    "language_code": synth["language_code"],
                    "gender_code": str(c.get("gender_code") or ""),
                    "branch_code": synth["branch_code"],
                    "main_contact_id": str(c.get("main_contact_id") or ""),
                    "email": synth["email"],
                    "phone": synth["phone"],
                    "city": synth["city"],
                    "country_code": synth["country_code"],
                    "is_synthetic": "1" if synth["is_synthetic"] else "0",
                }
                c_cnt += 1
            for a in accounts:
                aid = str(a.get("account_id") or "").strip()
                cid = str(a.get("customer_id") or "").strip()
                if not aid or not cid:
                    raise ValueError("account record requires non-empty 'account_id' and 'customer_id'")
                if cid not in custs_tbl:
                    synth = synthesize_customer_contact(customer_id=cid)
                    custs_tbl[cid] = {
                        "customer_id": cid,
                        "first_name": synth["first_name"],
                        "family_name": synth["family_name"],
                        "birth_date": "",
                        "language_code": synth["language_code"],
                        "gender_code": "",
                        "branch_code": synth["branch_code"],
                        "main_contact_id": "",
                        "email": synth["email"],
                        "phone": synth["phone"],
                        "city": synth["city"],
                        "country_code": synth["country_code"],
                        "is_synthetic": "1",
                    }
                lim = float(a.get("credit_limit_chf", a.get("credit_limit_amt", 10_000.0)) or 0.0)
                if "current_balance_chf" in a:
                    bal_rappen = round(float(a.get("current_balance_chf") or 0.0) * 100)
                else:
                    bal_rappen = int(float(a.get("current_balance_amt") or 0))
                accts_tbl[aid] = {
                    "institution_code": str(a.get("institution_code") or "ABC1"),
                    "account_type_code": str(a.get("account_type_code") or "0001"),
                    "account_id": aid,
                    "customer_id": cid,
                    "credit_limit_amt": f"{lim:.2f}",
                    "cash_limit_amt": f"{float(a.get('cash_limit_chf', round(lim * 0.2, 2))):.2f}",
                    "current_cycle_nbr": str(a.get("current_cycle_nbr") or 1),
                    "preferred_cycle_day": str(a.get("preferred_cycle_day") or 15),
                    "number_active_cards": str(a.get("number_active_cards") or 1),
                    "current_balance_amt": str(bal_rappen),
                    "auto_status_code": str(a.get("auto_status_code") or ""),
                    "manual_status_code": str(a.get("manual_status_code") or ""),
                    "direct_debit_flag": "1" if a.get("direct_debit_flag", True) else "0",
                    "open_date": str(a.get("open_date") or "2024-01-15"),
                    "payment_history": str(a.get("payment_history") or "BBBBBBBBBBBBZZZZZZZZZZZZ"),
                    "highest_payment_date": "",
                    "highest_payment_amt": "0",
                    "guarantee_type_code": "",
                    "fixed_payment_code": str(a.get("fixed_payment_code") or "FULL"),
                    "travel_insurance_flag": "1" if a.get("travel_insurance_flag", False) else "0",
                    "segment_code": str(a.get("segment_code") or "PRIVATE"),
                }
                a_cnt += 1
        return {"customers_upserted": c_cnt, "accounts_upserted": a_cnt}

    def _build_memory_customer_maps_locked(self) -> tuple[dict[str, Any], dict[str, list[Any]], dict[str, list[dict[str, Any]]]]:
        custs_tbl = self._canonical_tables["customers"]
        accts_tbl = self._canonical_tables["accounts"]
        cards_tbl = self._canonical_tables["cards"]
        mccs_tbl = self._canonical_tables.get("merchant_categories", {})
        txns_tbl = self._canonical_tables.get("cleared_transactions", {})
        mcc_map = {
            str(m.get("mcc") or "").strip(): str(m.get("group_name") or m.get("category_name") or "").strip()
            for m in mccs_tbl.values()
            if str(m.get("mcc") or "").strip()
        }
        prefs_by_aid = summarize_organic_spend_preferences(list(txns_tbl.values()), mcc_map)
        cards_by_acct: dict[str, list[dict[str, Any]]] = {}
        for cr in cards_tbl.values():
            cards_by_acct.setdefault(str(cr.get("account_id") or ""), []).append(dict(cr))
        customers_by_id = {}
        for cid, crow in custs_tbl.items():
            raw_c = dict(crow)
            raw_c["is_synthetic"] = str(crow.get("is_synthetic", "1")).strip().lower() not in {"0", "false", "f"}
            customers_by_id[cid] = build_customer_record_from_row(raw_c)
        accounts_by_cid: dict[str, list[Any]] = {}
        for aid, arow in accts_tbl.items():
            cid = str(arow.get("customer_id") or "").strip()
            if not cid:
                continue
            if cid not in customers_by_id:
                customers_by_id[cid] = build_customer_record_from_row({"customer_id": cid})
            arec = build_customer_account_record(
                arow,
                self._account_states.get(aid),
                cards_by_acct.get(aid, []),
                spend_pref=prefs_by_aid.get(aid),
            )
            accounts_by_cid.setdefault(cid, []).append(arec)
        return customers_by_id, accounts_by_cid, cards_by_acct

    def list_customers(
        self,
        *,
        segment: str | None = None,
        payment_class: str | None = None,
        spend_persona: str | None = None,
        trajectory_class: str | None = None,
        branch_code: str | None = None,
        query: str | None = None,
        sort_by: str = "spend",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        seg, pay, sp, tr, br, q, sb, sd, lim, off = validate_customer_list_args(
            segment=segment,
            payment_class=payment_class,
            spend_persona=spend_persona,
            trajectory_class=trajectory_class,
            branch_code=branch_code,
            query=query,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        with self._lock:
            customers_by_id, accounts_by_cid, _ = self._build_memory_customer_maps_locked()
        return assemble_customer_list_and_counts(
            customers_by_id=customers_by_id,
            accounts_by_cid=accounts_by_cid,
            segment=seg,
            payment_class=pay,
            spend_persona=sp,
            trajectory_class=tr,
            branch_code=br,
            query=q,
            sort_by=sb,
            sort_dir=sd,
            limit=lim,
            offset=off,
        )

    def get_customer(
        self,
        customer_id: str,
        *,
        txn_limit: int = 25,
        alert_limit: int = 20,
    ) -> dict[str, Any] | None:
        cid = str(customer_id or "").strip()
        if not cid:
            return None
        t_lim = max(1, min(int(txn_limit), 100))
        a_lim = max(1, min(int(alert_limit), 100))
        with self._lock:
            customers_by_id, accounts_by_cid, cards_by_acct = self._build_memory_customer_maps_locked()
            crec = customers_by_id.get(cid)
            if crec is None:
                return None
            accts = accounts_by_cid.get(cid, [])
            aid_set = {a.account_id for a in accts}
            cards_out: list[dict[str, Any]] = []
            for aid in sorted(aid_set):
                for c in cards_by_acct.get(aid, []):
                    cards_out.append(
                        {
                            "card_id": str(c.get("card_id") or ""),
                            "account_id": aid,
                            "product": str(c.get("product") or "CLASSIC"),
                            "card_status": str(c.get("card_status") or "READY"),
                            "plastic_id": str(c.get("plastic_id") or ""),
                            "is_virtual": str(c.get("is_virtual") or "0") in {"1", "true", "True"},
                        }
                    )
            live_txns = [
                {
                    "event_id": ev.event_id,
                    "ts_ms": ev.ts_ms,
                    "account_id": ev.account_id,
                    "amount_chf": ev.amount_chf,
                    "txn_role": ev.txn_role,
                    "mcc_group": ev.mcc_group,
                    "merchant_name": str(ev.payload.get("merchant_name") or ""),
                    "merchant_city": str(ev.payload.get("merchant_city") or ""),
                    "is_fx": ev.is_fx,
                    "is_stress": ev.is_stress,
                    "is_fraud_suspect": ev.is_fraud_suspect,
                    "wallet_id": None,
                }
                for _, ev in sorted(self._events_by_seq.items(), key=lambda p: (p[1].ts_ms, p[0]), reverse=True)
                if ev.account_id in aid_set
            ][:t_lim]
            if not live_txns:
                clr_rows = [
                    r for r in self._canonical_tables["cleared_transactions"].values()
                    if str(r.get("account_id") or "") in aid_set
                ]
                clr_rows.sort(key=lambda r: (str(r.get("txn_date") or ""), str(r.get("transaction_id") or "")), reverse=True)
                for r in clr_rows[:t_lim]:
                    live_txns.append(
                        {
                            "event_id": str(r.get("transaction_id") or ""),
                            "ts_ms": 0,
                            "txn_date": str(r.get("txn_date") or ""),
                            "account_id": str(r.get("account_id") or ""),
                            "amount_chf": float(r.get("posting_amount") or 0.0),
                            "txn_role": str(r.get("txn_type_code") or ""),
                            "mcc_group": str(r.get("mcc") or ""),
                            "merchant_name": str(r.get("merchant_name") or ""),
                            "merchant_city": str(r.get("merchant_city") or ""),
                            "is_fx": str(r.get("txn_currency") or "756") != str(r.get("posting_currency") or "756"),
                            "is_stress": False,
                            "is_fraud_suspect": False,
                            "wallet_id": str(r.get("wallet_id") or "") or None,
                        }
                    )
            alerts_out = [
                al.to_dict()
                for al in sorted(self._alerts.values(), key=lambda x: (x.ts_ms, x.case_id), reverse=True)
                if al.account_id in aid_set
            ][:a_lim]

        return assemble_customer_detail_dict(
            customer=crec,
            accounts=accts,
            cards=cards_out,
            recent_transactions=live_txns,
            recent_alerts=alerts_out,
            server_ts_ms=int(time.time() * 1000),
        )

    def get_customer_by_account(
        self,
        account_id: str,
        *,
        txn_limit: int = 25,
        alert_limit: int = 20,
    ) -> dict[str, Any] | None:
        aid = str(account_id or "").strip()
        if not aid:
            return None
        with self._lock:
            arow = self._canonical_tables["accounts"].get(aid)
            if arow is None:
                return None
            cid = str(arow.get("customer_id") or "").strip()
        if not cid:
            return None
        detail = self.get_customer(cid, txn_limit=txn_limit, alert_limit=alert_limit)
        if detail is not None:
            detail["focus_account_id"] = aid
        return detail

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
                        rec = dict(row)
                        if tbl == "cleared_transactions":
                            rec.setdefault("wallet_id", "")
                        bucket[pk_val] = rec
            self.backfill_wallet_ids()
            return {tbl: len(self._canonical_tables[tbl]) for tbl in CANONICAL_LOAD_ORDER}

    def backfill_wallet_ids(
        self, *, token_rate: float = DEFAULT_WALLET_TOKEN_RATE, seed: int = 2026
    ) -> int:
        with self._lock:
            cleared_bucket = self._canonical_tables["cleared_transactions"]
            existing_pairs = [
                (r.get("card_number_hash"), r.get("wallet_id"))
                for r in cleared_bucket.values()
                if str(r.get("wallet_id") or "").strip()
            ]
            assigner = WalletIdAssigner(
                existing_pairs=existing_pairs, token_rate=token_rate, seed=seed
            )
            updated = 0
            for txn_id in sorted(cleared_bucket):
                row = cleared_bucket[txn_id]
                cur_wid = str(row.get("wallet_id") or "").strip()
                if cur_wid:
                    continue
                wid = assigner.assign_transaction(
                    transaction_id=txn_id,
                    txn_type_code=str(row.get("txn_type_code") or ""),
                    card_number_hash=row.get("card_number_hash"),
                )
                if wid is not None:
                    row["wallet_id"] = wid
                    updated += 1
            return updated

    def list_cleared_transactions(
        self,
        *,
        account_id: str | None = None,
        txn_type_code: str | None = None,
        wallet_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        eff_limit = min(limit, 50_000)
        with self._lock:
            out: list[dict[str, Any]] = []
            for row in self._canonical_tables["cleared_transactions"].values():
                if account_id is not None and str(row.get("account_id") or "") != str(account_id):
                    continue
                if txn_type_code is not None and str(row.get("txn_type_code") or "") != str(txn_type_code):
                    continue
                wid_raw = str(row.get("wallet_id") or "").strip()
                wid = wid_raw if wid_raw else None
                if wallet_only and wid is None:
                    continue
                chash_raw = str(row.get("card_number_hash") or "").strip()
                mcc_raw = str(row.get("mcc") or "").strip()
                out.append(
                    {
                        "transaction_id": str(row.get("transaction_id") or ""),
                        "account_id": str(row.get("account_id") or ""),
                        "txn_type_code": str(row.get("txn_type_code") or ""),
                        "txn_date": str(row.get("txn_date") or ""),
                        "txn_currency": str(row.get("txn_currency") or ""),
                        "txn_amount": float(row.get("txn_amount") or 0.0),
                        "posting_currency": str(row.get("posting_currency") or ""),
                        "posting_amount": float(row.get("posting_amount") or 0.0),
                        "card_number_hash": chash_raw or None,
                        "debit_credit_code": str(row.get("debit_credit_code") or ""),
                        "mcc": mcc_raw or None,
                        "posting_date": str(row.get("posting_date") or "") or None,
                        "authorization_code": str(row.get("authorization_code") or "") or None,
                        "merchant_id": str(row.get("merchant_id") or "") or None,
                        "merchant_name": str(row.get("merchant_name") or "") or None,
                        "merchant_city": str(row.get("merchant_city") or "") or None,
                        "merchant_country": str(row.get("merchant_country") or "") or None,
                        "terminal_id": str(row.get("terminal_id") or "") or None,
                        "dcc_flag": str(row.get("dcc_flag") or "0") in {"1", "true", "True", "TRUE"},
                        "wallet_id": wid,
                    }
                )
        out.sort(key=lambda r: (str(r["txn_date"]), str(r["transaction_id"])), reverse=True)
        return out[:eff_limit]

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

    def fetch_merchant_categories(self) -> dict[str, dict[str, str]]:
        mccs = dict(ISO_MCC_LABELS)
        groups = dict(MCC_GROUP_LABELS)
        with self._lock:
            for row in self._canonical_tables["merchant_categories"].values():
                code = str(row.get("mcc") or "").strip()
                cat = str(row.get("category_name") or "").strip()
                grp = str(row.get("mcc_group") or "").strip()
                gname = str(row.get("group_name") or "").strip()
                if code and cat:
                    mccs[code] = cat
                if grp and gname:
                    groups[grp] = gname
        return {"mccs": mccs, "groups": groups}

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

    def save_authorized_transactions(self, txns: Sequence[dict[str, Any]]) -> int:
        if not txns:
            return 0
        inserted = 0
        with self._lock:
            for item in txns:
                aid = str(item["auth_id"])
                if aid not in self._authorized_txns:
                    rec = dict(item)
                    rec.setdefault("status", "PENDING")
                    rec.setdefault("clearing_batch_id", None)
                    rec.setdefault("matched_transaction_id", None)
                    rec.setdefault("cleared_ts_ms", None)
                    self._authorized_txns[aid] = rec
                    inserted += 1
        return inserted

    def list_authorized_transactions(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = [
                dict(r)
                for r in self._authorized_txns.values()
                if status is None or r.get("status") == status
            ]
        rows.sort(key=lambda r: (int(r.get("created_ts_ms", 0)), str(r.get("auth_id", ""))), reverse=True)
        return rows[:limit]

    def run_clearing_batch(
        self,
        *,
        batch_id: str,
        clearing_date: str,
        file_name: str,
        clearing_records: Sequence[dict[str, Any]],
        now_ms: int,
    ) -> dict[str, Any]:
        matched_count = 0
        unmatched_count = 0
        total_cleared_chf = 0.0
        unmatched_items: list[dict[str, Any]] = []
        with self._lock:
            pending_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            for rec in self._authorized_txns.values():
                if rec.get("status") == "PENDING":
                    key = (str(rec["account_id"]), str(rec["authorization_code"]))
                    pending_by_key[key] = rec

            cleared_bucket = self._canonical_tables["cleared_transactions"]
            existing_wallet_pairs = [
                (r.get("card_number_hash"), r.get("wallet_id"))
                for r in cleared_bucket.values()
                if str(r.get("wallet_id") or "").strip()
            ]
            wallet_assigner = WalletIdAssigner(existing_pairs=existing_wallet_pairs)
            for idx, item in enumerate(clearing_records, start=1):
                key = (str(item.get("account_id", "")), str(item.get("authorization_code", "")))
                auth = pending_by_key.get(key)
                clr_amt = float(item.get("posting_amount", 0.0))
                if auth is not None and abs(float(auth.get("posting_amount", 0.0)) - clr_amt) <= max(
                    0.05, 0.05 * float(auth.get("posting_amount", 0.0))
                ):
                    txn_id = str(item.get("transaction_id") or f"CLR-{batch_id}-{idx:06d}")
                    auth["status"] = "MATCHED"
                    auth["clearing_batch_id"] = batch_id
                    auth["matched_transaction_id"] = txn_id
                    auth["cleared_ts_ms"] = now_ms
                    wid = wallet_assigner.assign_transaction(
                        transaction_id=txn_id,
                        txn_type_code=str(auth["txn_type_code"]),
                        card_number_hash=str(auth.get("card_number_hash") or ""),
                        existing_wallet_id=item.get("wallet_id"),
                    )
                    cleared_bucket[txn_id] = {
                        "transaction_id": txn_id,
                        "account_id": str(auth["account_id"]),
                        "txn_type_code": str(auth["txn_type_code"]),
                        "txn_date": str(auth["auth_date"]),
                        "txn_currency": str(auth["txn_currency"]),
                        "txn_amount": str(auth["txn_amount"]),
                        "posting_currency": str(auth["posting_currency"]),
                        "posting_amount": f"{clr_amt:.2f}",
                        "card_number_hash": str(auth.get("card_number_hash") or ""),
                        "debit_credit_code": str(auth["debit_credit_code"]),
                        "mcc": str(auth.get("mcc") or ""),
                        "on_statement_flag": "1",
                        "txn_time": str(auth.get("auth_time") or "00:00:00"),
                        "txn_description": str(auth.get("merchant_name") or ""),
                        "posting_date": clearing_date,
                        "markup_pct": "",
                        "markup_amt": "",
                        "exchange_rate": "",
                        "authorization_code": str(auth["authorization_code"]),
                        "merchant_id": str(auth.get("merchant_id") or ""),
                        "merchant_name": str(auth.get("merchant_name") or ""),
                        "merchant_city": str(auth.get("merchant_city") or ""),
                        "merchant_country": str(auth.get("merchant_country") or ""),
                        "terminal_id": str(auth.get("terminal_id") or ""),
                        "dcc_flag": "1" if auth.get("dcc_flag") else "0",
                        "wallet_id": wid or "",
                    }
                    matched_count += 1
                    total_cleared_chf += clr_amt
                else:
                    if auth is not None:
                        auth["status"] = "UNMATCHED"
                        auth["clearing_batch_id"] = batch_id
                    unmatched_count += 1
                    unmatched_items.append(
                        {
                            "account_id": str(item.get("account_id", "")),
                            "authorization_code": str(item.get("authorization_code", "")),
                            "auth_amount_chf": round(float(auth.get("posting_amount", 0.0)), 2)
                            if auth is not None
                            else None,
                            "clearing_amount_chf": round(clr_amt, 2),
                            "variance_chf": round(
                                clr_amt - float(auth.get("posting_amount", 0.0)), 2
                            )
                            if auth is not None
                            else round(clr_amt, 2),
                            "merchant_name": str(auth.get("merchant_name") or "")
                            if auth is not None
                            else "",
                            "auth_date": str(auth.get("auth_date") or clearing_date)
                            if auth is not None
                            else clearing_date,
                            "reason": "AMOUNT_VARIANCE" if auth is not None else "NO_MATCHING_AUTH",
                        }
                    )

            status = "PARTIAL_EXCEPTIONS" if unmatched_count > 0 else "COMPLETED"
            batch = {
                "batch_id": batch_id,
                "clearing_date": clearing_date,
                "file_name": file_name,
                "total_records": len(clearing_records),
                "matched_count": matched_count,
                "unmatched_count": unmatched_count,
                "total_cleared_chf": round(total_cleared_chf, 2),
                "status": status,
                "created_ts_ms": now_ms,
                "unmatched_items": unmatched_items,
            }
            self._clearing_batches.append(batch)
            return dict(batch)

    def clearing_summary(self, *, limit: int = 10) -> dict[str, Any]:
        with self._lock:
            pending = [r for r in self._authorized_txns.values() if r.get("status") == "PENDING"]
            matched = sum(1 for r in self._authorized_txns.values() if r.get("status") == "MATCHED")
            unmatched = sum(
                1 for r in self._authorized_txns.values() if r.get("status") == "UNMATCHED"
            )
            pending_chf = sum(float(r.get("posting_amount", 0.0)) for r in pending)
            cleared_total = len(self._canonical_tables["cleared_transactions"])
            recent_batches = sorted(
                self._clearing_batches, key=lambda b: int(b["created_ts_ms"]), reverse=True
            )[:limit]
            recent_pending = sorted(
                pending, key=lambda r: int(r.get("created_ts_ms", 0)), reverse=True
            )[:limit]
            return {
                "pending_count": len(pending),
                "pending_chf": round(pending_chf, 2),
                "matched_count": matched,
                "unmatched_count": unmatched,
                "cleared_total_count": cleared_total,
                "recent_batches": [
                    {k: v for k, v in b.items() if k != "unmatched_items"} for b in recent_batches
                ],
                "recent_pending": [dict(r) for r in recent_pending],
            }

    def next_clearing_sequence(self, clearing_date: str) -> int:
        with self._lock:
            existing = sum(
                1 for b in self._clearing_batches if str(b.get("clearing_date")) == clearing_date
            )
            return existing + 1

    def get_user_profile(self, username: str) -> dict[str, Any] | None:
        with self._lock:
            prof = self._user_profiles.get(username.strip().lower())
            return dict(prof) if prof is not None else None

    def upsert_user_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        uname = str(profile["username"]).strip().lower()
        clean = {
            "username": uname,
            "display_name": str(profile.get("display_name") or uname).strip(),
            "email": str(profile.get("email") or "").strip(),
            "role": str(profile.get("role") or "VIEWER").strip().upper(),
            "theme": "dark" if str(profile.get("theme", "light")).lower() == "dark" else "light",
            "default_speedup": max(1, int(profile.get("default_speedup", 1))),
            "notes": str(profile.get("notes") or "")[:500],
            "updated_ts_ms": int(profile.get("updated_ts_ms") or int(time.time() * 1000)),
        }
        with self._lock:
            self._user_profiles[uname] = clean
            return dict(clean)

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
