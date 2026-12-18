"""Live synthetic event generator and historical backfill pusher.

Reuses scenario weights, persona profiles, Swiss merchants, FX destinations, and
canonical 7-table generation from ``hackathon.synth.generate`` without modifying it.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import heapq
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from hackathon.contract.schema import TXN_ROLE_MAP, TXN_SEMANTIC_MAP
from hackathon.live_contracts import (
    ALLOWED_FRAUD_SIGNATURES,
    ALLOWED_SCENARIOS,
    FraudWaveCommand,
    IngestResult,
    TxnEvent,
)
from hackathon.synth.generate import (
    ECOM_MCCS,
    FOREIGN_DESTS,
    LONG_HAUL_DESTS,
    MERCHANT_CATEGORIES,
    MERCHANTS_BY_MCC,
    MONTH_ABBR,
    PERSONA_PROFILES,
    SCENARIOS,
    SWISS_CITIES,
    generate_dataset,
)

# Operational defaults & hard caps documented in SPEC.md [STREAM-1].
DEFAULT_RATE_PER_SEC: float = 2.0
MAX_RATE_PER_SEC: float = 25.0
DEFAULT_BACKFILL_BATCH_SIZE: int = 2000
DEFAULT_BACKFILL_MONTHS: int = 12
DEFAULT_BACKFILL_ACCOUNTS: int = 120
DEFAULT_HTTP_TIMEOUT_S: float = 10.0
DEFAULT_HTTP_MAX_RETRIES: int = 3
DEFAULT_HTTP_BACKOFF_S: float = 0.2

MCC_TO_GROUP: dict[str, str] = {mcc: grp for mcc, _cat, grp, _gname in MERCHANT_CATEGORIES}
_MONTH_INDEX: dict[str, int] = {abbr: i + 1 for i, abbr in enumerate(MONTH_ABBR)}

# Domain-structural stress transaction codes & MCCs (SPEC.md [MODEL-1] / [DATA-3]).
STRESS_TXN_CODES: frozenset[str] = frozenset({"1010", "1040", "1060", "1090", "1140"})
STRESS_MCCS: frozenset[str] = frozenset({"6011", "7995"})
BRANCH_TO_CITY: dict[str, str] = {
    "CHZH": "ZURICH",
    "CHBS": "BASEL",
    "CHBE": "BERN",
    "CHGE": "GENEVA",
    "CHSG": "ST. GALLEN",
    "CHTI": "LUGANO",
}
_FULL_PAY_RATIO_FLOOR: float = 0.99  # Accounting boundary: >= 0.99 is full payment
_NON_MERCHANT_CODES: frozenset[str] = frozenset({"1010", "1060", "1070", "1080", "1090", "1160"})
_BENIGN_TRAVEL_MIN_GAP_MS: int = 8 * 3_600 * 1_000  # > 8h physical flight gap
_MAX_TRUTH_RING: int = 20_000  # ponytail: bounded in-memory truth ring for blind offline eval only


def validate_rate(rate: float) -> float:
    """Validate event emission rate; clamp finite excessive rates to MAX_RATE_PER_SEC."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise TypeError(f"rate must be a finite positive number, got {rate!r}")
    r = float(rate)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"rate must be finite and > 0, got {rate!r}")
    return min(r, MAX_RATE_PER_SEC)


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    return val


def _require_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {val!r}")
    return val


def _validate_scenario(name: str) -> str:
    if not isinstance(name, str) or name not in ALLOWED_SCENARIOS:
        raise ValueError(f"scenario must be one of {ALLOWED_SCENARIOS}, got {name!r}")
    return name


def _weighted_choice(rng: random.Random, weights: Mapping[str, float]) -> str:
    keys = list(weights.keys())
    vals = [float(weights[k]) for k in keys]
    return rng.choices(keys, weights=vals, k=1)[0]


def _normalize_sink_result(raw: Any, sent_count: int) -> dict[str, int]:
    if isinstance(raw, IngestResult):
        return {
            "accepted": raw.accepted,
            "deduped": raw.deduped,
            "watermark_seq_id": raw.watermark_seq_id,
        }
    if isinstance(raw, Mapping):
        return {
            "accepted": int(raw.get("accepted", sent_count)),
            "deduped": int(raw.get("deduped", 0)),
            "watermark_seq_id": int(raw.get("watermark_seq_id", 0)),
        }
    return {"accepted": sent_count, "deduped": 0, "watermark_seq_id": 0}


def _parse_synth_ts_ms(date_str: str, time_str: str) -> int:
    day_s, mon_s, yr_s = date_str.strip().split("-")
    year = 2000 + int(yr_s)
    month = _MONTH_INDEX[mon_s.upper()]
    day = int(day_s)
    hour, minute, second = 12, 0, 0
    ts = time_str.strip()
    if ts:
        parts = ts.split(".")
        if len(parts) == 3:
            hour, minute, second = int(parts[0]), int(parts[1]), int(parts[2])
    parsed = dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.UTC)
    return int(parsed.timestamp() * 1000)


@runtime_checkable
class EventSink(Protocol):
    """Transport-agnostic sink for emitting batched TxnEvent payloads."""

    def send(self, events: Sequence[TxnEvent], *, broadcast: bool = True) -> dict[str, int]: ...


class CallableSink:
    """In-process callback sink for embedded demo and test runs."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        self._fn = fn

    def send(self, events: Sequence[TxnEvent], *, broadcast: bool = True) -> dict[str, int]:
        batch = list(events)
        if not batch:
            return {"accepted": 0, "deduped": 0, "watermark_seq_id": 0}
        res = self._fn(batch, broadcast=broadcast)
        return _normalize_sink_result(res, len(batch))


class HttpIngestSink:
    """HTTP JSON batch sink using stdlib urllib.request with bounded retry/backoff."""

    def __init__(
        self,
        base_url: str,
        token: str,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
        backoff_s: float = DEFAULT_HTTP_BACKOFF_S,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(token, str):
            raise TypeError("token must be a string")
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValueError(f"timeout_s must be finite > 0, got {timeout_s!r}")
        _require_nonneg_int(max_retries, "max_retries")
        if isinstance(backoff_s, bool) or not math.isfinite(float(backoff_s)) or float(backoff_s) < 0:
            raise ValueError(f"backoff_s must be finite >= 0, got {backoff_s!r}")

        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = float(timeout_s)
        self.max_retries = max_retries
        self.backoff_s = float(backoff_s)

    def send(self, events: Sequence[TxnEvent], *, broadcast: bool = True) -> dict[str, int]:
        batch = list(events)
        if not batch:
            return {"accepted": 0, "deduped": 0, "watermark_seq_id": 0}

        bflag = "true" if broadcast else "false"
        url = f"{self.base_url}/api/ingest/events?broadcast={bflag}"
        payload = json.dumps({"events": [ev.to_dict() for ev in batch]}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Ingest-Token": self.token,
        }

        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return {
                    "accepted": int(body["accepted"]),
                    "deduped": int(body["deduped"]),
                    "watermark_seq_id": int(body["watermark_seq_id"]),
                }
            except urllib.error.HTTPError as exc:
                if 500 <= exc.code < 600 and attempt < self.max_retries:
                    if self.backoff_s > 0:
                        time.sleep(self.backoff_s * (2**attempt))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < self.max_retries:
                    if self.backoff_s > 0:
                        time.sleep(self.backoff_s * (2**attempt))
                    continue
                raise

        raise RuntimeError("unreachable retry loop termination")  # pragma: no cover


@dataclass(slots=True)
class _LiveAccount:
    account_id: str
    credit_limit_chf: float
    fixed_payment_code: str
    payment_class: str
    spend_persona: str
    trajectory_class: str
    acct_amt_mult: float
    home_city: str


@dataclass(slots=True)
class _PlannedEvent:
    due_ts_ms: int
    order_seq: int
    source_tag: str  # "wave" | "scenario_wave" | "endemic" | "hard_negative"
    account: _LiveAccount
    code: str
    dc_code: str
    mcc: str
    amt_chf: float
    txn_currency: str
    merchant_country: str
    merchant_city: str
    merchant_name: str
    merchant_id: str
    terminal_id: str
    card_present: bool
    dcc_flag: bool
    is_stress: bool
    is_fraud_truth: bool
    fraud_signature_truth: str
    episode_id: str
    hard_negative_type: str = ""


def _live_merchant_id(rng: random.Random) -> str:
    return str(rng.randint(100000000000000, 999999999999999))


def _live_terminal_id(rng: random.Random) -> str:
    return "".join(rng.choices("0123456789ABCDEFGHJKLMNPQRSTUVWX", k=8))


class LiveEventGenerator:
    """Deterministic historical backfill & live streaming Swiss card event producer."""

    # ponytail: single process-local RLock guards live state across scenario switches.
    def __init__(
        self,
        seed: int = 2026,
        scenario: str = "baseline",
        rate_per_sec: float = DEFAULT_RATE_PER_SEC,
        accounts: int = DEFAULT_BACKFILL_ACCOUNTS,
        start_ts_ms: int | None = None,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an integer, got {seed!r}")
        _validate_scenario(scenario)
        _require_pos_int(accounts, "accounts")
        clamped_rate = validate_rate(rate_per_sec)
        resolved_start = (
            _require_nonneg_int(start_ts_ms, "start_ts_ms")
            if start_ts_ms is not None
            else int(time.time() * 1000)
        )

        self._lock = threading.RLock()
        self._seed = seed
        self._scenario = scenario
        self._rate_per_sec = clamped_rate
        self._accounts_n = accounts
        self._start_ts_ms = resolved_start
        self._last_ts_ms = resolved_start - 1
        self._seq = 0
        self._switch_count = 0
        self._rng = random.Random(self._seed)
        self._noise_rng = random.Random(self._seed ^ 0x5F3759DF)
        self._fraud_rng = random.Random(self._seed ^ 0xF4A0D137)
        self._pool: list[_LiveAccount] = self._init_account_pool(scenario)
        self._pool_weights: list[float] = self._compute_pool_weights()

        # Coherent multi-event fraud/hard-negative queue & isolated offline truth labels
        self._pending_heap: list[tuple[int, int, _PlannedEvent]] = []
        self._plan_seq = 0
        self._episode_seq = 0
        self._wave_seq = 0
        self._wave_active_until_ms: int | None = None
        self._wave_signature_mix: str = "mixed"
        self._wave_intensity: float = 1.0
        self._scenario_wave_until_ms: int | None = None
        self._truth_labels: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._acct_organic_amts: dict[str, list[float]] = {}
        self._last_cp_by_acct: dict[str, tuple[int, str, str]] = {}
        self._parking_emitted = 0

        if scenario == "fraud-wave":
            self._schedule_wave_episodes_locked(
                start_ms=resolved_start,
                duration_s=60,
                intensity=5.0,
                signature_mix="mixed",
                source_tag="scenario_wave",
            )
            self._scenario_wave_until_ms = resolved_start + 60_000

    @property
    def scenario(self) -> str:
        with self._lock:
            return self._scenario

    @property
    def rate_per_sec(self) -> float:
        with self._lock:
            return self._rate_per_sec

    def set_rate(self, rate_per_sec: float) -> float:
        clamped = validate_rate(rate_per_sec)
        with self._lock:
            self._rate_per_sec = clamped
            return self._rate_per_sec

    def seed_canonical_accounts(self, accounts: Sequence[Mapping[str, Any]]) -> int:
        """Replace synthetic account roster with real accounts loaded from the 7-table schema."""
        if not accounts:
            return 0
        with self._lock:
            cfg = SCENARIOS[self._scenario]
            pay_w: Mapping[str, float] = cfg["payment_weights"]  # type: ignore[assignment]
            per_w: Mapping[str, float] = cfg["persona_weights"]  # type: ignore[assignment]
            trj_w: Mapping[str, float] = cfg["trajectory_weights"]  # type: ignore[assignment]
            pool_rng = random.Random(self._seed ^ 0xA5A5A5A5)
            seeded: list[_LiveAccount] = []
            for row in accounts:
                acct_id = str(row.get("account_id", "")).strip()
                if not acct_id:
                    continue
                pay = _weighted_choice(pool_rng, pay_w)
                per = _weighted_choice(pool_rng, per_w)
                trj = _weighted_choice(pool_rng, trj_w)
                if per == "LOW_ACTIVITY_DORMANT" and trj == "SILENT_ATTRITION":
                    trj = "STABLE"
                limit_raw = float(row.get("credit_limit_chf") or 0.0)
                credit_limit = limit_raw if limit_raw > 0.0 else 5000.0
                fixed_pay = str(row.get("fixed_payment_code") or "FULL").strip().upper()
                if fixed_pay not in {"FULL", "MINP"}:
                    fixed_pay = "FULL"
                branch = str(row.get("branch_code") or "").strip().upper()
                home_city = BRANCH_TO_CITY.get(branch) or pool_rng.choice(SWISS_CITIES)
                seeded.append(
                    _LiveAccount(
                        account_id=acct_id,
                        credit_limit_chf=credit_limit,
                        fixed_payment_code=fixed_pay,
                        payment_class=pay,
                        spend_persona=per,
                        trajectory_class=trj,
                        acct_amt_mult=pool_rng.uniform(0.75, 1.35),
                        home_city=home_city,
                    )
                )
            if not seeded:
                return 0
            self._pool = seeded
            self._accounts_n = len(seeded)
            self._pool_weights = self._compute_pool_weights()
            return len(seeded)

    def switch_scenario(self, name: str) -> str:
        _validate_scenario(name)
        with self._lock:
            prev = self._scenario
            self._scenario = name
            self._switch_count += 1
            self._apply_scenario_regime(name)
            if prev == "fraud-wave" and name != "fraud-wave":
                self._purge_queue_by_tag_locked("scenario_wave")
                self._scenario_wave_until_ms = None
            elif name == "fraud-wave":
                start_ms = (
                    self._start_ts_ms
                    if self._seq == 0
                    else self._last_ts_ms + max(1, round(1000.0 / self._rate_per_sec))
                )
                self._schedule_wave_episodes_locked(
                    start_ms=start_ms,
                    duration_s=60,
                    intensity=5.0,
                    signature_mix="mixed",
                    source_tag="scenario_wave",
                )
                self._scenario_wave_until_ms = start_ms + 60_000
            return self._scenario

    def last_truth_labels(self) -> dict[str, dict[str, Any]]:
        """Return isolated copy of recent ground-truth labels for blind offline evaluation only."""
        with self._lock:
            return {eid: dict(meta) for eid, meta in self._truth_labels.items()}

    def inject_fraud_wave(
        self,
        *,
        signature_mix: str = "mixed",
        duration_s: int = 90,
        intensity: float = 5.0,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Thread-safely queue coherent multi-event fraud episodes over ``duration_s``."""
        cmd = FraudWaveCommand(
            signature_mix=signature_mix, duration_s=duration_s, intensity=intensity
        )
        if now_ms is not None:
            _require_nonneg_int(now_ms, "now_ms")

        with self._lock:
            if now_ms is not None:
                start_ms = max(now_ms, self._last_ts_ms + 1)
            elif self._seq == 0:
                start_ms = self._start_ts_ms
            else:
                start_ms = self._last_ts_ms + max(1, round(1000.0 / self._rate_per_sec))

            end_ms = start_ms + cmd.duration_s * 1000
            self._wave_seq += 1
            self._wave_active_until_ms = end_ms
            self._wave_signature_mix = cmd.signature_mix
            self._wave_intensity = cmd.intensity
            # Replace any prior wave's leftover events so overlapping injections stay bounded
            self._purge_queue_by_tag_locked("wave")
            n_episodes, n_events = self._schedule_wave_episodes_locked(
                start_ms=start_ms,
                duration_s=cmd.duration_s,
                intensity=cmd.intensity,
                signature_mix=cmd.signature_mix,
                source_tag="wave",
            )
            return {
                "wave_id": f"wave-{self._seed}-{self._wave_seq:04d}",
                "signature_mix": cmd.signature_mix,
                "duration_s": cmd.duration_s,
                "intensity": cmd.intensity,
                "start_ts_ms": start_ms,
                "end_ts_ms": end_ms,
                "episodes_queued": n_episodes,
                "events_queued": n_events,
                "rate_per_sec": self._rate_per_sec,
            }

    @property
    def active_wave_until_ms(self) -> int | None:
        with self._lock:
            return self._wave_active_until_ms

    def stop_fraud_wave(self) -> dict[str, Any]:
        """Thread-safely cancel any active injected or scenario fraud wave and return to baseline."""
        with self._lock:
            was_active = (self._wave_active_until_ms is not None) or (self._scenario == "fraud-wave")
            cancelled = self._purge_queue_by_tag_locked("wave")
            cancelled += self._purge_queue_by_tag_locked("scenario_wave")
            self._wave_active_until_ms = None
            self._wave_signature_mix = "mixed"
            self._wave_intensity = 1.0
            self._scenario_wave_until_ms = None
            if self._scenario == "fraud-wave":
                self._scenario = "baseline"
                self._switch_count += 1
                self._apply_scenario_regime("baseline")
            return {
                "was_active": was_active,
                "events_cancelled": cancelled,
                "scenario": self._scenario,
            }

    def _record_truth_locked(
        self,
        event_id: str,
        *,
        is_fraud_truth: bool = False,
        fraud_signature_truth: str = "",
        episode_id: str = "",
        hard_negative_type: str = "",
    ) -> None:
        self._truth_labels[event_id] = {
            "is_fraud_truth": is_fraud_truth,
            "fraud_signature_truth": fraud_signature_truth,
            "episode_id": episode_id,
            "hard_negative_type": hard_negative_type,
        }
        while len(self._truth_labels) > _MAX_TRUTH_RING:
            self._truth_labels.popitem(last=False)

    def _purge_queue_by_tag_locked(self, tag: str) -> int:
        if not self._pending_heap:
            return 0
        before = len(self._pending_heap)
        kept = [item for item in self._pending_heap if item[2].source_tag != tag]
        heapq.heapify(kept)
        self._pending_heap = kept
        return before - len(kept)

    def _push_planned_locked(self, ev: _PlannedEvent) -> None:
        heapq.heappush(self._pending_heap, (ev.due_ts_ms, ev.order_seq, ev))

    def _pick_account_for_sig_locked(self, sig: str) -> _LiveAccount:
        rng = self._fraud_rng
        if sig == "DORMANT_ATO":
            cands = [
                a for a in self._pool
                if a.spend_persona == "LOW_ACTIVITY_DORMANT" or a.trajectory_class == "SILENT_ATTRITION"
            ]
            if cands:
                return rng.choice(cands)
        elif sig in {"PEER_CHANNEL_BREAK", "BENIGN_PARKING_MICRO"}:
            cands = [a for a in self._pool if a.spend_persona == "EVERYDAY_DOMESTIC"]
            if cands:
                return rng.choice(cands)
        elif sig in {"BENIGN_TRAVEL_GAP", "BENIGN_WHALE_SINGLE"}:
            cands = [
                a for a in self._pool
                if a.spend_persona in {"AFFLUENT_TRAVEL_FX", "COMMERCIAL_BUSINESS"}
            ]
            if cands:
                return rng.choice(cands)
        elif sig == "BENIGN_RECURRING_SUB":
            cands = [
                a for a in self._pool
                if a.spend_persona in {"DIGITAL_ECOM", "EVERYDAY_DOMESTIC"}
            ]
            if cands:
                return rng.choice(cands)
        return rng.choice(self._pool)

    def _enqueue_episode_locked(
        self,
        *,
        sig: str,
        is_fraud: bool,
        anchor_ms: int,
        source_tag: str,
    ) -> int:
        rng = self._fraud_rng
        self._episode_seq += 1
        ep_prefix = "ep" if is_fraud else "hn"
        ep_id = f"{ep_prefix}-{sig.lower()[:4]}-{self._episode_seq:05d}"
        spend_scale = float(SCENARIOS[self._scenario]["spend_scale"])  # type: ignore[arg-type]
        planned: list[_PlannedEvent] = []

        def _add(
            due_ms: int,
            acct: _LiveAccount,
            code: str,
            mcc: str,
            amt_chf: float,
            *,
            txn_currency: str = "756",
            merchant_country: str = "CHE",
            merchant_city: str = "ZURICH",
            merchant_name: str = "",
            merchant_id: str = "",
            terminal_id: str = "",
            card_present: bool = True,
            is_stress: bool = False,
        ) -> None:
            self._plan_seq += 1
            m_name = merchant_name or rng.choice(MERCHANTS_BY_MCC.get(mcc, ("MERCHANT EXAMPLE",)))
            m_id = merchant_id or _live_merchant_id(rng)
            planned.append(
                _PlannedEvent(
                    due_ts_ms=due_ms,
                    order_seq=self._plan_seq,
                    source_tag=source_tag,
                    account=acct,
                    code=code,
                    dc_code="DEBT",
                    mcc=mcc,
                    amt_chf=round(max(1.0, amt_chf), 2),
                    txn_currency=txn_currency,
                    merchant_country=merchant_country,
                    merchant_city=merchant_city,
                    merchant_name=m_name,
                    merchant_id=m_id,
                    terminal_id=terminal_id,
                    card_present=card_present,
                    dcc_flag=False,
                    is_stress=is_stress or (code in STRESS_TXN_CODES) or (mcc in STRESS_MCCS),
                    is_fraud_truth=is_fraud,
                    fraud_signature_truth=sig if is_fraud else "",
                    episode_id=ep_id,
                    hard_negative_type="" if is_fraud else sig,
                )
            )

        if is_fraud and sig == "CARD_TESTING_LADDER":
            acct = self._pick_account_for_sig_locked(sig)
            n_probes = rng.choice((3, 4))
            probe_cap = max(1.0, round(acct.credit_limit_chf * 0.0035, 2))
            probes: list[float] = []
            t = anchor_ms
            for _ in range(n_probes):
                amt = round(
                    max(1.0, min(probe_cap, acct.credit_limit_chf * rng.uniform(0.0012, 0.0032))),
                    2,
                )
                probes.append(amt)
                _add(t, acct, "1030", rng.choice(("5999", "5964")), amt, card_present=False)
                t += rng.randint(600, 1400)
            cashout = round(
                min(acct.credit_limit_chf * 0.65, max(probes) * rng.uniform(15.0, 24.0)), 2
            )
            _add(
                t + rng.randint(800, 1600),
                acct,
                "1030",
                rng.choice(("5732", "5944")),
                cashout,
                terminal_id=_live_terminal_id(rng),
                card_present=True,
            )

        elif is_fraud and sig == "VELOCITY_BURST":
            acct = self._pick_account_for_sig_locked(sig)
            n_swipes = rng.choice((5, 6))
            ticket = round(max(35.0, min(220.0, acct.credit_limit_chf * 0.02)), 2)
            t = anchor_ms
            mccs = ("5999", "5732", "5311", "5651", "5964")
            for idx in range(n_swipes):
                mcc = mccs[idx % len(mccs)]
                cp = mcc not in ECOM_MCCS
                _add(
                    t,
                    acct,
                    "1030",
                    mcc,
                    ticket,
                    terminal_id=_live_terminal_id(rng) if cp else "",
                    card_present=cp,
                )
                t += rng.randint(400, 1200)

        elif is_fraud and sig == "IMPOSSIBLE_TRAVEL":
            acct = self._pick_account_for_sig_locked(sig)
            t_curr, m_country, m_city, _fx = rng.choice(LONG_HAUL_DESTS)
            mcc1 = rng.choice(("5812", "5411", "5311"))
            mcc2 = rng.choice(("5812", "5311", "7011"))
            _add(
                anchor_ms,
                acct,
                "1030",
                mcc1,
                round(max(25.0, min(180.0, acct.credit_limit_chf * 0.015)), 2),
                merchant_city="ZURICH",
                terminal_id=_live_terminal_id(rng),
                card_present=True,
            )
            _add(
                anchor_ms + rng.randint(2_000, 5_000),
                acct,
                "1030",
                mcc2,
                round(max(65.0, min(420.0, acct.credit_limit_chf * 0.04)) * 1.0175, 2),
                txn_currency=t_curr,
                merchant_country=m_country,
                merchant_city=m_city,
                terminal_id=_live_terminal_id(rng),
                card_present=True,
            )

        elif is_fraud and sig == "DORMANT_ATO":
            acct = self._pick_account_for_sig_locked(sig)
            n_hits = rng.choice((2, 3))
            per_hit = round((acct.credit_limit_chf * rng.uniform(0.38, 0.48)) / n_hits, 2)
            t_curr, m_country, m_city, _fx = rng.choice(LONG_HAUL_DESTS)
            t = anchor_ms
            for idx in range(n_hits):
                mcc = ("5094", "5944", "7995")[idx % 3]
                code = "1040" if mcc == "7995" else "1030"
                _add(
                    t,
                    acct,
                    code,
                    mcc,
                    round(per_hit * 1.0175, 2),
                    txn_currency=t_curr,
                    merchant_country=m_country,
                    merchant_city=m_city,
                    terminal_id=_live_terminal_id(rng),
                    card_present=True,
                )
                t += rng.randint(800, 1800)

        elif is_fraud and sig == "PEER_CHANNEL_BREAK":
            acct = self._pick_account_for_sig_locked(sig)
            hist = sorted(self._acct_organic_amts.get(acct.account_id, ()))
            med = hist[len(hist) // 2] if hist else 45.0
            t_curr, m_country, m_city, _fx = rng.choice(LONG_HAUL_DESTS)
            t = anchor_ms
            pairs = (("1040", "7995"), ("1140", "6011"), ("1030", "5094"))
            for idx in range(rng.choice((2, 3))):
                code, mcc = pairs[idx % len(pairs)]
                amt = round(
                    min(acct.credit_limit_chf * 0.45, max(med * rng.uniform(4.2, 5.8), 220.0))
                    * 1.0175,
                    2,
                )
                _add(
                    t,
                    acct,
                    code,
                    mcc,
                    amt,
                    txn_currency=t_curr,
                    merchant_country=m_country,
                    merchant_city=m_city,
                    terminal_id=_live_terminal_id(rng),
                    card_present=True,
                )
                t += rng.randint(800, 1800)

        elif is_fraud and sig == "BIN_MERCHANT_WAVE":
            k_victims = min(len(self._pool), max(4, min(6, len(self._pool) // 8)))
            victims = rng.sample(self._pool, k=k_victims)
            shared_mid = f"99000{self._episode_seq:010d}"
            shared_tid = f"CMP{self._episode_seq % 100000:05d}"
            t = anchor_ms
            for acct in victims:
                for _ in range(2):
                    amt = round(max(12.0, min(95.0, acct.credit_limit_chf * 0.008)), 2)
                    _add(
                        t,
                        acct,
                        "1030",
                        "5732",
                        amt,
                        merchant_name="COMPROMISED POS EXAMPLE",
                        merchant_id=shared_mid,
                        terminal_id=shared_tid,
                        card_present=True,
                    )
                    t += rng.randint(300, 700)

        elif is_fraud and sig == "SPLIT_TICKET_STRUCTURING":
            acct = self._pick_account_for_sig_locked(sig)
            profile = PERSONA_PROFILES[acct.spend_persona]
            t_mu = float(profile["ticket_log_mu"])  # type: ignore[arg-type]
            t_sig = float(profile["ticket_log_sigma"])  # type: ignore[arg-type]
            hist = sorted(self._acct_organic_amts.get(acct.account_id, ()))
            emp_q90 = hist[int(0.9 * (len(hist) - 1))] if hist else 0.0
            theo_q90 = math.exp(t_mu + 1.2816 * t_sig) * acct.acct_amt_mult * spend_scale
            base_q90 = max(emp_q90, theo_q90, 90.0)
            n_splits = rng.choice((4, 5))
            split_base = round(min(acct.credit_limit_chf * 0.16, (base_q90 * 1.48) / n_splits), 2)
            mcc = rng.choice(("5311", "5732"))
            m_name = rng.choice(MERCHANTS_BY_MCC[mcc])
            m_id = _live_merchant_id(rng)
            term_id = _live_terminal_id(rng)
            t = anchor_ms
            for _ in range(n_splits):
                amt = round(max(10.0, split_base * (1.0 + rng.uniform(-0.02, 0.02))), 2)
                _add(
                    t,
                    acct,
                    "1030",
                    mcc,
                    amt,
                    merchant_name=m_name,
                    merchant_id=m_id,
                    terminal_id=term_id,
                    card_present=True,
                )
                t += rng.randint(500, 1200)

        elif (not is_fraud) and sig == "BENIGN_PARKING_MICRO":
            acct = self._pick_account_for_sig_locked(sig)
            t = anchor_ms
            for _ in range(3):
                amt = round(min(acct.credit_limit_chf * 0.003, rng.uniform(2.4, 4.6)), 2)
                _add(
                    t,
                    acct,
                    "1030",
                    "4111",
                    max(1.0, amt),
                    merchant_city=acct.home_city,
                    terminal_id=_live_terminal_id(rng),
                    card_present=True,
                )
                t += rng.randint(5000, 9000)

        elif (not is_fraud) and sig == "BENIGN_RECURRING_SUB":
            acct = self._pick_account_for_sig_locked(sig)
            _add(
                anchor_ms,
                acct,
                "1030",
                "4899",
                rng.choice((19.90, 29.90)),
                merchant_city=acct.home_city,
                merchant_name="STREAMFLIX.EXAMPLE",
                merchant_id="880000000004899",
                terminal_id="",
                card_present=False,
            )

        elif (not is_fraud) and sig == "BENIGN_WHALE_SINGLE":
            acct = self._pick_account_for_sig_locked(sig)
            amt = round(min(acct.credit_limit_chf * 0.22, max(1200.0, acct.credit_limit_chf * 0.18)), 2)
            _add(
                anchor_ms,
                acct,
                "1030",
                "8099",
                amt,
                merchant_city=acct.home_city,
                merchant_name="MED PRAXIS",
                terminal_id=_live_terminal_id(rng),
                card_present=True,
            )

        for ev in planned:
            self._push_planned_locked(ev)
        return len(planned)

    def _schedule_wave_episodes_locked(
        self,
        *,
        start_ms: int,
        duration_s: int,
        intensity: float,
        signature_mix: str,
        source_tag: str,
    ) -> tuple[int, int]:
        est_total = max(20, round(self._rate_per_sec * duration_s))
        target_share = min(0.32, 0.03 * intensity)
        target_events = max(24 if signature_mix == "mixed" else 8, round(est_total * target_share))
        n_episodes = max(
            len(ALLOWED_FRAUD_SIGNATURES) if signature_mix == "mixed" else 2,
            round(target_events / 4.2),
        )
        # Keep wave events bounded so organic traffic still flows cleanly
        max_episodes = max(len(ALLOWED_FRAUD_SIGNATURES), int(est_total * 0.45 / 4.0) + 1)
        n_episodes = min(n_episodes, max_episodes)

        if signature_mix == "mixed":
            sigs = list(ALLOWED_FRAUD_SIGNATURES)
            self._fraud_rng.shuffle(sigs)
            while len(sigs) < n_episodes:
                sigs.append(self._fraud_rng.choice(ALLOWED_FRAUD_SIGNATURES))
            sigs = sigs[:n_episodes]
        else:
            sigs = [signature_mix] * n_episodes

        span_ms = max(1_000, duration_s * 1000 - 5_500)
        total_queued = 0
        for idx, sig in enumerate(sigs):
            offset_ms = int((idx * span_ms) / max(1, len(sigs)))
            total_queued += self._enqueue_episode_locked(
                sig=sig,
                is_fraud=True,
                anchor_ms=start_ms + offset_ms,
                source_tag=source_tag,
            )
        return len(sigs), total_queued

    def _init_account_pool(self, scenario: str) -> list[_LiveAccount]:
        cfg = SCENARIOS[scenario]
        pay_w: Mapping[str, float] = cfg["payment_weights"]  # type: ignore[assignment]
        per_w: Mapping[str, float] = cfg["persona_weights"]  # type: ignore[assignment]
        trj_w: Mapping[str, float] = cfg["trajectory_weights"]  # type: ignore[assignment]
        pool_rng = random.Random(self._seed ^ 0xA5A5A5A5)

        pool: list[_LiveAccount] = []
        for idx in range(1, self._accounts_n + 1):
            pay = _weighted_choice(pool_rng, pay_w)
            per = _weighted_choice(pool_rng, per_w)
            trj = _weighted_choice(pool_rng, trj_w)
            if per == "LOW_ACTIVITY_DORMANT" and trj == "SILENT_ATTRITION":
                trj = "STABLE"
            profile = PERSONA_PROFILES[per]
            limits: tuple[int, ...] = profile["limit_choices"]  # type: ignore[assignment]
            credit_limit = float(pool_rng.choice(limits))
            if pay in {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}:
                fixed_pay = "MINP" if pool_rng.random() < 0.72 else "FULL"
            else:
                fixed_pay = "FULL" if pool_rng.random() < 0.78 else "MINP"
            pool.append(
                _LiveAccount(
                    account_id=f"ACC-{idx:06d}",
                    credit_limit_chf=credit_limit,
                    fixed_payment_code=fixed_pay,
                    payment_class=pay,
                    spend_persona=per,
                    trajectory_class=trj,
                    acct_amt_mult=pool_rng.uniform(0.75, 1.35),
                    home_city=pool_rng.choice(SWISS_CITIES),
                )
            )
        return pool

    def _apply_scenario_regime(self, scenario: str) -> None:
        """Re-map effective behavioral classes on scenario switch while preserving account IDs."""
        cfg = SCENARIOS[scenario]
        pay_w: Mapping[str, float] = cfg["payment_weights"]  # type: ignore[assignment]
        per_w: Mapping[str, float] = cfg["persona_weights"]  # type: ignore[assignment]
        trj_w: Mapping[str, float] = cfg["trajectory_weights"]  # type: ignore[assignment]
        sc_crc = zlib.crc32(scenario.encode("utf-8")) & 0xFFFFFFFF
        regime_rng = random.Random(self._seed ^ (self._switch_count * 0x9E3779B9) ^ sc_crc)

        for acct in self._pool:
            acct.payment_class = _weighted_choice(regime_rng, pay_w)
            acct.spend_persona = _weighted_choice(regime_rng, per_w)
            trj = _weighted_choice(regime_rng, trj_w)
            if acct.spend_persona == "LOW_ACTIVITY_DORMANT" and trj == "SILENT_ATTRITION":
                trj = "STABLE"
            acct.trajectory_class = trj
        self._pool_weights = self._compute_pool_weights()

    def _compute_pool_weights(self) -> list[float]:
        weights: list[float] = []
        for acct in self._pool:
            tx_min, tx_max = PERSONA_PROFILES[acct.spend_persona]["txns_per_month"]  # type: ignore[misc]
            w = 0.5 * (float(tx_min) + float(tx_max))
            if acct.trajectory_class == "SILENT_ATTRITION":
                w *= 0.45
            elif acct.trajectory_class == "GROWING":
                w *= 1.25
            weights.append(max(0.5, w))
        return weights

    def _emit_planned_event_locked(self, plan: _PlannedEvent, ts_ms: int) -> TxnEvent:
        scenario = self._scenario
        txn_role = TXN_ROLE_MAP.get(plan.code, "unknown")
        txn_semantic = TXN_SEMANTIC_MAP.get(plan.code, "unknown")
        mcc_group = MCC_TO_GROUP.get(plan.mcc, "UNKNOWN") if plan.mcc else "UNKNOWN"
        is_fx = plan.txn_currency != "756"
        signed_chf = plan.amt_chf if plan.dc_code == "DEBT" else -plan.amt_chf
        event_id = f"live-{self._seed}-{scenario}-{self._start_ts_ms}-{self._seq:08d}"

        card_present = plan.card_present
        terminal_id = plan.terminal_id
        if (not plan.is_fraud_truth) and card_present:
            prev_cp = self._last_cp_by_acct.get(plan.account.account_id)
            if (
                prev_cp is not None
                and prev_cp[1] != plan.merchant_city
                and (ts_ms - prev_cp[0]) <= _BENIGN_TRAVEL_MIN_GAP_MS
            ):
                card_present = False
                terminal_id = ""
        if card_present:
            self._last_cp_by_acct[plan.account.account_id] = (
                ts_ms,
                plan.merchant_city,
                plan.merchant_country,
            )

        payload: dict[str, Any] = {
            "txn_type_code": plan.code,
            "txn_semantic": txn_semantic,
            "mcc": plan.mcc,
            "txn_currency": plan.txn_currency,
            "posting_currency": "756",
            "merchant_id": plan.merchant_id,
            "merchant_name": plan.merchant_name,
            "merchant_city": plan.merchant_city,
            "merchant_country": plan.merchant_country,
            "terminal_id": terminal_id,
            "card_present": card_present,
            "debit_credit_code": plan.dc_code,
            "dcc_flag": plan.dcc_flag,
            "credit_limit_chf": plan.account.credit_limit_chf,
            "fixed_payment_code": plan.account.fixed_payment_code,
            "source": "live",
        }
        self._record_truth_locked(
            event_id,
            is_fraud_truth=plan.is_fraud_truth,
            fraud_signature_truth=plan.fraud_signature_truth,
            episode_id=plan.episode_id,
            hard_negative_type=plan.hard_negative_type,
        )
        return TxnEvent(
            event_id=event_id,
            ts_ms=ts_ms,
            event_type="cleared_txn",
            scenario=scenario,
            account_id=plan.account.account_id,
            txn_role=txn_role,
            mcc_group=mcc_group,
            amount_chf=plan.amt_chf,
            signed_chf=signed_chf,
            is_fx=is_fx,
            is_stress=plan.is_stress,
            payload=payload,
        )

    def _next_event_locked(self, now_ms: int | None) -> TxnEvent:
        if now_ms is not None:
            ts_ms = max(now_ms, self._last_ts_ms + 1)
        else:
            step_ms = max(1, round(1000.0 / self._rate_per_sec))
            ts_ms = self._start_ts_ms if self._seq == 0 else self._last_ts_ms + step_ms
        self._last_ts_ms = ts_ms
        self._seq += 1

        # Expire active injected fraud wave cleanly once duration_s elapses
        if self._wave_active_until_ms is not None and ts_ms >= self._wave_active_until_ms:
            self._wave_active_until_ms = None
            self._purge_queue_by_tag_locked("wave")

        # Keep continuous fraud-wave scenario replenished with mixed episodes
        if self._scenario == "fraud-wave" and (
            self._scenario_wave_until_ms is None or ts_ms >= self._scenario_wave_until_ms
        ):
            self._schedule_wave_episodes_locked(
                start_ms=ts_ms,
                duration_s=60,
                intensity=5.0,
                signature_mix="mixed",
                source_tag="scenario_wave",
            )
            self._scenario_wave_until_ms = ts_ms + 60_000

        # Emit due planned fraud or hard-negative event
        if self._pending_heap and self._pending_heap[0][0] <= ts_ms:
            _due, _ord, planned = heapq.heappop(self._pending_heap)
            return self._emit_planned_event_locked(planned, ts_ms)

        # Deterministic endemic baseline fraud (~0.2%) & hard-negative benign look-alikes
        in_wave = (self._wave_active_until_ms is not None) or (self._scenario == "fraud-wave")
        if not in_wave and self._fraud_rng.random() < 0.0005:
            sig = self._fraud_rng.choice(ALLOWED_FRAUD_SIGNATURES)
            self._enqueue_episode_locked(
                sig=sig, is_fraud=True, anchor_ms=ts_ms, source_tag="endemic"
            )
            if self._pending_heap and self._pending_heap[0][0] <= ts_ms:
                _due, _ord, planned = heapq.heappop(self._pending_heap)
                return self._emit_planned_event_locked(planned, ts_ms)

        # Benign travel landing after >8h gap since prior Swiss card-present swipe
        for acct in self._pool:
            if acct.spend_persona in {"AFFLUENT_TRAVEL_FX", "COMMERCIAL_BUSINESS"}:
                prev_cp = self._last_cp_by_acct.get(acct.account_id)
                if (
                    prev_cp is not None
                    and prev_cp[2] == "CHE"
                    and (ts_ms - prev_cp[0]) > _BENIGN_TRAVEL_MIN_GAP_MS
                ):
                    self._episode_seq += 1
                    self._plan_seq += 1
                    ep_id = f"hn-trav-{self._episode_seq:05d}"
                    plan = _PlannedEvent(
                        due_ts_ms=ts_ms,
                        order_seq=self._plan_seq,
                        source_tag="hard_negative",
                        account=acct,
                        code="1030",
                        dc_code="DEBT",
                        mcc="7011",
                        amt_chf=round(self._fraud_rng.uniform(180.0, 420.0) * 1.0175, 2),
                        txn_currency="840",
                        merchant_country="USA",
                        merchant_city="NEW YORK",
                        merchant_name=self._fraud_rng.choice(MERCHANTS_BY_MCC["7011"]),
                        merchant_id=_live_merchant_id(self._fraud_rng),
                        terminal_id=_live_terminal_id(self._fraud_rng),
                        card_present=True,
                        dcc_flag=False,
                        is_stress=False,
                        is_fraud_truth=False,
                        fraud_signature_truth="",
                        episode_id=ep_id,
                        hard_negative_type="BENIGN_TRAVEL_GAP",
                    )
                    return self._emit_planned_event_locked(plan, ts_ms)

        if self._fraud_rng.random() < 0.012:
            hn_roll = self._fraud_rng.random()
            if self._parking_emitted == 0 or hn_roll < 0.65:
                hn_kind = "BENIGN_PARKING_MICRO"
            elif hn_roll < 0.90:
                hn_kind = "BENIGN_RECURRING_SUB"
            else:
                hn_kind = "BENIGN_WHALE_SINGLE"
            if hn_kind == "BENIGN_PARKING_MICRO":
                self._parking_emitted += 1
            self._enqueue_episode_locked(
                sig=hn_kind, is_fraud=False, anchor_ms=ts_ms, source_tag="hard_negative"
            )
            if self._pending_heap and self._pending_heap[0][0] <= ts_ms:
                _due, _ord, planned = heapq.heappop(self._pending_heap)
                return self._emit_planned_event_locked(planned, ts_ms)

        scenario = self._scenario
        cfg = SCENARIOS[scenario]
        spend_scale = float(cfg["spend_scale"])  # type: ignore[arg-type]
        fx_boost = float(cfg["fx_boost"])  # type: ignore[arg-type]
        is_dirty = bool(cfg["dirty"])

        rng = self._rng
        noise_rng = self._noise_rng
        acct = rng.choices(self._pool, weights=self._pool_weights, k=1)[0]
        profile = PERSONA_PROFILES[acct.spend_persona]

        ticket_mu = float(profile["ticket_log_mu"])  # type: ignore[arg-type]
        ticket_sigma = float(profile["ticket_log_sigma"])  # type: ignore[arg-type]
        base_fx_prob = max(0.01, min(0.85, float(profile["fx_prob"]) + fx_boost))  # type: ignore[arg-type]
        twint_prob = float(profile["twint_prob"])  # type: ignore[arg-type]
        persona_mccs: tuple[str, ...] = profile["mccs"]  # type: ignore[assignment]

        code = "1030"
        dc_code = "DEBT"
        mcc = ""
        amt_chf = 0.0
        pay_ratio: float | None = None
        is_stress = False

        # Payment / stress / organic event selection driven by latent account regime
        roll = rng.random()
        if acct.payment_class == "DELINQUENT_DISTRESSED" and roll < 0.45:
            sub = rng.random()
            if sub < 0.35:
                code, amt_chf = "1060", 30.0  # Late / reminder fee
            elif sub < 0.65:
                code = "1090"  # Account payment reversal
                amt_chf = round(rng.uniform(120.0, 900.0) * spend_scale, 2)
            else:
                code = "1010"  # Debit interest
                amt_chf = round(rng.uniform(15.0, 120.0) * spend_scale, 2)
            is_stress = True
        elif acct.payment_class == "CHRONIC_REVOLVER" and roll < 0.34:
            if rng.random() < 0.65:
                code = "1010"
                amt_chf = round(rng.uniform(12.0, 95.0) * spend_scale, 2)
            else:
                code, dc_code = "1080", "CRED"
                pay_ratio = round(rng.uniform(0.08, 0.22), 3)
                amt_chf = round(acct.credit_limit_chf * rng.uniform(0.04, 0.14) * spend_scale, 2)
            is_stress = True
        elif acct.payment_class == "CASH_GAMBLING_STRESS" and roll < 0.35:
            if rng.random() < 0.50:
                code, mcc = "1140", "6011"
                amt_chf = round(rng.choice((100.0, 200.0, 300.0, 400.0)) * spend_scale, 2)
            else:
                code, mcc = "1040", "7995"
                amt_chf = round(math.exp(rng.gauss(4.4, 0.6)) * spend_scale, 2)
            is_stress = True
        elif acct.trajectory_class == "EMERGING_STRESS" and roll < 0.15:
            if rng.random() < 0.55:
                code, mcc = "1140", "6011"
                amt_chf = round(rng.choice((100.0, 200.0)) * spend_scale, 2)
            else:
                code = "1010"
                amt_chf = round(rng.uniform(10.0, 70.0) * spend_scale, 2)
            is_stress = True
        elif acct.payment_class == "CONVENIENCE_REVOLVER" and roll < 0.13:
            if rng.random() < 0.40:
                code = "1010"
                amt_chf = round(rng.uniform(8.0, 45.0) * spend_scale, 2)
                is_stress = True
            else:
                code, dc_code = "1080", "CRED"
                pay_ratio = round(rng.uniform(0.35, 0.75), 3)
                amt_chf = round(acct.credit_limit_chf * rng.uniform(0.08, 0.20) * spend_scale, 2)
                is_stress = pay_ratio < _FULL_PAY_RATIO_FLOOR
        elif acct.payment_class == "TRANSACTOR" and roll < 0.08:
            code, dc_code = "1080", "CRED"
            pay_ratio = 1.0
            amt_chf = round(acct.credit_limit_chf * rng.uniform(0.06, 0.25) * spend_scale, 2)
        else:
            # Organic spend (retail / TWINT / occasional reversal)
            rev_prob = 0.035 if is_dirty else 0.012
            if rng.random() < twint_prob:
                code, mcc = "1160", ""
                amt_chf = round(max(5.0, math.exp(rng.gauss(3.2, 0.55)) * spend_scale), 2)
            else:
                mcc = rng.choice(persona_mccs)
                raw_amt = math.exp(rng.gauss(ticket_mu, ticket_sigma)) * acct.acct_amt_mult * spend_scale
                amt_chf = round(max(4.5, min(raw_amt, acct.credit_limit_chf * 0.35)), 2)
                if rng.random() < rev_prob:
                    code = "1130" if mcc in {"5999", "5964"} else "1120"
                    dc_code = "CRED"
                else:
                    code = "1030"

        # FX & merchant metadata (use stable home Swiss city for domestic CP consistency)
        txn_currency = "756"
        merchant_country = "CHE"
        merchant_city = acct.home_city
        dcc_flag = False
        if code == "1030" and rng.random() < base_fx_prob:
            txn_currency, merchant_country, merchant_city, _fx_rate = rng.choice(FOREIGN_DESTS)
            amt_chf = round(amt_chf * 1.0175, 2)
            dcc_flag = rng.random() < 0.16

        if code in _NON_MERCHANT_CODES:
            merchant_name = ""
            merchant_id = ""
            terminal_id = ""
            card_present = False
            merchant_city = "" if code == "1160" else merchant_city
            merchant_country = "" if code == "1160" else "CHE"
        else:
            merchant_name = rng.choice(MERCHANTS_BY_MCC.get(mcc, ("MERCHANT EXAMPLE",)))
            merchant_id = _live_merchant_id(rng)
            # Keep organic foreign FX & e-com card-not-present; avoid CP collisions within 8h
            # of a prior card-present swipe in a different city (e.g. BENIGN_TRAVEL_GAP in NYC).
            prev_cp = self._last_cp_by_acct.get(acct.account_id)
            in_other_city_window = (
                prev_cp is not None
                and prev_cp[1] != merchant_city
                and (ts_ms - prev_cp[0]) <= _BENIGN_TRAVEL_MIN_GAP_MS
            )
            if mcc in ECOM_MCCS or txn_currency != "756" or in_other_city_window:
                terminal_id = ""
                card_present = False
            else:
                terminal_id = _live_terminal_id(rng)
                card_present = True
                self._last_cp_by_acct[acct.account_id] = (
                    ts_ms,
                    merchant_city,
                    merchant_country,
                )

        if code == "1030":
            hist = self._acct_organic_amts.setdefault(acct.account_id, [])
            hist.append(amt_chf)
            if len(hist) > 120:
                del hist[:-120]

        # Dirty-noise mutations isolated to noise_rng
        out_code = code
        out_mcc = mcc
        if is_dirty:
            if code in {"1030", "1040", "1140"} and noise_rng.random() < 0.07:
                out_mcc = ""
            if noise_rng.random() < 0.015:
                out_code = "9999"
            if code == "1030" and noise_rng.random() < 0.01:
                amt_chf = round(noise_rng.uniform(12000.0, 28000.0), 2)

        txn_role = TXN_ROLE_MAP.get(out_code, "unknown")
        txn_semantic = TXN_SEMANTIC_MAP.get(out_code, "unknown")
        mcc_group = MCC_TO_GROUP.get(out_mcc, "UNKNOWN") if out_mcc else "UNKNOWN"
        is_fx = txn_currency != "756"
        is_stress = is_stress or (out_code in STRESS_TXN_CODES) or (out_mcc in STRESS_MCCS)
        signed_chf = amt_chf if dc_code == "DEBT" else -amt_chf

        payload: dict[str, Any] = {
            "txn_type_code": out_code,
            "txn_semantic": txn_semantic,
            "mcc": out_mcc,
            "txn_currency": txn_currency,
            "posting_currency": "756",
            "merchant_id": merchant_id,
            "merchant_name": merchant_name,
            "merchant_city": merchant_city,
            "merchant_country": merchant_country,
            "terminal_id": terminal_id,
            "card_present": card_present,
            "debit_credit_code": dc_code,
            "dcc_flag": dcc_flag,
            "credit_limit_chf": acct.credit_limit_chf,
            "fixed_payment_code": acct.fixed_payment_code,
            "source": "live",
        }
        if pay_ratio is not None:
            payload["pay_ratio"] = pay_ratio

        event_id = f"live-{self._seed}-{scenario}-{self._start_ts_ms}-{self._seq:08d}"
        self._record_truth_locked(event_id, is_fraud_truth=False)
        return TxnEvent(
            event_id=event_id,
            ts_ms=ts_ms,
            event_type="cleared_txn",
            scenario=scenario,
            account_id=acct.account_id,
            txn_role=txn_role,
            mcc_group=mcc_group,
            amount_chf=amt_chf,
            signed_chf=signed_chf,
            is_fx=is_fx,
            is_stress=is_stress,
            payload=payload,
        )

    def next_batch(self, count: int = 1, now_ms: int | None = None) -> list[TxnEvent]:
        """Generate the next ``count`` deterministic live TxnEvents."""
        n = _require_nonneg_int(count, "count")
        if now_ms is not None:
            _require_nonneg_int(now_ms, "now_ms")
        if n == 0:
            return []
        with self._lock:
            return [self._next_event_locked(now_ms) for _ in range(n)]

    def generate_backfill(
        self,
        months: int = DEFAULT_BACKFILL_MONTHS,
        accounts: int = DEFAULT_BACKFILL_ACCOUNTS,
        end_ts_ms: int | None = None,
        batch_size: int = DEFAULT_BACKFILL_BATCH_SIZE,
        scenario: str | None = None,
    ) -> Iterator[list[TxnEvent]]:
        """Generate multi-month canonical history via generate_dataset in chronological batches."""
        _require_pos_int(months, "months")
        _require_pos_int(accounts, "accounts")
        _require_pos_int(batch_size, "batch_size")
        eff_scenario = _validate_scenario(scenario) if scenario is not None else self.scenario
        eff_end_ms = (
            _require_nonneg_int(end_ts_ms, "end_ts_ms")
            if end_ts_ms is not None
            else self._start_ts_ms
        )

        end_dt = dt.datetime.fromtimestamp(eff_end_ms / 1000.0, tz=dt.UTC)
        end_ym = f"{end_dt.year:04d}-{end_dt.month:02d}"

        raw_records: list[tuple[int, str, dict[str, str]]] = []
        acct_meta: dict[str, tuple[float, str]] = {}

        with tempfile.TemporaryDirectory(prefix="hackathon_bf_") as tmp:
            out_dir = Path(tmp)
            generate_dataset(
                customers_n=accounts,
                months=months,
                end_ym=end_ym,
                seed=self._seed,
                out_dir=out_dir,
                scenario=eff_scenario,
            )
            with (out_dir / "accounts.csv").open("r", encoding="utf-8", newline="") as af:
                for row in csv.DictReader(af):
                    acct_meta[row["account_id"]] = (
                        float(row["credit_limit_amt"]),
                        row["fixed_payment_code"],
                    )
            with (out_dir / "cleared_transactions.csv").open("r", encoding="utf-8", newline="") as tf:
                for row in csv.DictReader(tf):
                    ts_ms = _parse_synth_ts_ms(row["txn_date"], row.get("txn_time", ""))
                    raw_records.append((ts_ms, row["transaction_id"], row))

        if not raw_records:
            return

        max_raw_ts = max(r[0] for r in raw_records)
        shift_ms = (eff_end_ms - max_raw_ts) if max_raw_ts > eff_end_ms else 0

        events: list[TxnEvent] = []
        for raw_ts, txn_id, row in raw_records:
            ts_ms = max(0, raw_ts + shift_ms)
            code = row["txn_type_code"].strip()
            mcc = row.get("mcc", "").strip()
            dc_code = row.get("debit_credit_code", "DEBT").strip().upper()
            amount_chf = abs(float(row["posting_amount"]))
            signed_chf = amount_chf if dc_code == "DEBT" else -amount_chf
            txn_currency = row.get("txn_currency", "756").strip()
            posting_currency = row.get("posting_currency", "756").strip()
            is_fx = bool(txn_currency and posting_currency and txn_currency != posting_currency)
            is_stress = (code in STRESS_TXN_CODES) or (mcc in STRESS_MCCS)
            acct_id = row["account_id"]
            credit_limit, fixed_pay = acct_meta.get(acct_id, (0.0, "FULL"))
            merchant_id = row.get("merchant_id", "").strip()
            terminal_id = row.get("terminal_id", "").strip()
            card_present = (
                bool(terminal_id)
                and (mcc not in ECOM_MCCS)
                and (code not in _NON_MERCHANT_CODES)
            )

            events.append(
                TxnEvent(
                    event_id=f"bf-{eff_scenario}-{self._seed}-{txn_id}",
                    ts_ms=ts_ms,
                    event_type="cleared_txn",
                    scenario=eff_scenario,
                    account_id=acct_id,
                    txn_role=TXN_ROLE_MAP.get(code, "unknown"),
                    mcc_group=MCC_TO_GROUP.get(mcc, "UNKNOWN") if mcc else "UNKNOWN",
                    amount_chf=amount_chf,
                    signed_chf=signed_chf,
                    is_fx=is_fx,
                    is_stress=is_stress,
                    payload={
                        "txn_type_code": code,
                        "txn_semantic": TXN_SEMANTIC_MAP.get(code, "unknown"),
                        "mcc": mcc,
                        "txn_currency": txn_currency,
                        "posting_currency": posting_currency,
                        "merchant_id": merchant_id,
                        "merchant_name": row.get("merchant_name", ""),
                        "merchant_city": row.get("merchant_city", ""),
                        "merchant_country": row.get("merchant_country", ""),
                        "terminal_id": terminal_id,
                        "card_present": card_present,
                        "debit_credit_code": dc_code,
                        "dcc_flag": row.get("dcc_flag", "0") == "1",
                        "credit_limit_chf": credit_limit,
                        "fixed_payment_code": fixed_pay,
                        "source": "backfill",
                    },
                )
            )

        events.sort(key=lambda ev: (ev.ts_ms, ev.event_id))
        for idx in range(0, len(events), batch_size):
            yield events[idx : idx + batch_size]

    def run_backfill(
        self,
        sink: EventSink,
        *,
        months: int = DEFAULT_BACKFILL_MONTHS,
        accounts: int = DEFAULT_BACKFILL_ACCOUNTS,
        end_ts_ms: int | None = None,
        batch_size: int = DEFAULT_BACKFILL_BATCH_SIZE,
        scenario: str | None = None,
    ) -> dict[str, int]:
        """Push multi-month historical backfill batches to ``sink`` with ``broadcast=False``."""
        batches = 0
        total_events = 0
        accepted = 0
        deduped = 0
        watermark = 0

        for batch in self.generate_backfill(
            months=months,
            accounts=accounts,
            end_ts_ms=end_ts_ms,
            batch_size=batch_size,
            scenario=scenario,
        ):
            res = sink.send(batch, broadcast=False)
            batches += 1
            total_events += len(batch)
            accepted += int(res.get("accepted", 0))
            deduped += int(res.get("deduped", 0))
            watermark = max(watermark, int(res.get("watermark_seq_id", 0)))

        return {
            "batches": batches,
            "events": total_events,
            "accepted": accepted,
            "deduped": deduped,
            "watermark_seq_id": watermark,
        }

    def run_live(
        self,
        sink: EventSink,
        *,
        batch_size: int = 1,
        max_batches: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, int]:
        """Emit live TxnEvent ticks to ``sink`` at the configured bounded rate."""
        _require_pos_int(batch_size, "batch_size")
        if max_batches is not None:
            _require_nonneg_int(max_batches, "max_batches")

        batches = 0
        total_events = 0
        accepted = 0
        deduped = 0
        watermark = 0

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_batches is not None and batches >= max_batches:
                break

            now_ms = int(time.time() * 1000)
            events = self.next_batch(count=batch_size, now_ms=now_ms)
            res = sink.send(events, broadcast=True)

            batches += 1
            total_events += len(events)
            accepted += int(res.get("accepted", 0))
            deduped += int(res.get("deduped", 0))
            watermark = max(watermark, int(res.get("watermark_seq_id", 0)))

            if max_batches is not None and batches >= max_batches:
                break

            sleep_s = batch_size / self.rate_per_sec
            if stop_event is not None:
                if stop_event.wait(sleep_s):
                    break
            else:
                time.sleep(sleep_s)

        return {
            "batches": batches,
            "events": total_events,
            "accepted": accepted,
            "deduped": deduped,
            "watermark_seq_id": watermark,
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Live synthetic event generator & historical backfill pusher."
    )
    p.add_argument("--mode", choices=("backfill", "live"), default="live")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--token", default=os.environ.get("HACKATHON_INGEST_TOKEN", ""))
    p.add_argument("--scenario", choices=ALLOWED_SCENARIOS, default="baseline")
    p.add_argument("--rate", type=float, default=DEFAULT_RATE_PER_SEC)
    p.add_argument("--months", type=int, default=DEFAULT_BACKFILL_MONTHS)
    p.add_argument("--accounts", type=int, default=DEFAULT_BACKFILL_ACCOUNTS)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--end-ts-ms", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gen = LiveEventGenerator(
        seed=args.seed,
        scenario=args.scenario,
        rate_per_sec=args.rate,
        accounts=args.accounts,
        start_ts_ms=args.end_ts_ms,
    )
    sink = HttpIngestSink(base_url=args.base_url, token=args.token)
    if args.mode == "backfill":
        bsize = args.batch_size if args.batch_size is not None else DEFAULT_BACKFILL_BATCH_SIZE
        summary = gen.run_backfill(
            sink,
            months=args.months,
            accounts=args.accounts,
            end_ts_ms=args.end_ts_ms,
            batch_size=bsize,
            scenario=args.scenario,
        )
    else:
        bsize = args.batch_size if args.batch_size is not None else 1
        summary = gen.run_live(sink, batch_size=bsize, max_batches=args.max_batches)
    print(json.dumps({"mode": args.mode, "scenario": gen.scenario, **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
