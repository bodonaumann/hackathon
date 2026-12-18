"""Real-time 7-signature behavioral fraud detector and EWMA+CUSUM macro surge SPC monitor.

All monetary cutoffs are strictly scale-invariant (dimensionless ratios, account/portfolio
quantiles, robust MAD dispersion) or physical laws (900 km/h commercial flight speed) in
compliance with `.claude/skills/numeric-config-derivation/SKILL.md`.
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hackathon.contract.schema import mcc_label
from hackathon.live_contracts import (
    ALLOWED_FRAUD_SIGNATURES,
    FraudSurgeEvent,
    SeriesBucket,
    TxnEvent,
)

# Physical flight-speed limit (operational physics constant, SPEC.md [FRAUD-1]).
MAX_PLAUSIBLE_TRAVEL_KMH: float = 900.0
_EARTH_RADIUS_KM: float = 6371.0

# Operational time windows (milliseconds) & probability boundary documented in SPEC.md [FRAUD-1].
_TEN_MIN_MS: int = 600_000
_TWENTY_MIN_MS: int = 1_200_000
_THIRTY_MIN_MS: int = 1_800_000
_ONE_HOUR_MS: int = 3_600_000
_ONE_DAY_MS: int = 86_400_000
_RAPID_SWIPE_MS: int = 45_000

DEFAULT_FRAUD_THRESHOLD: float = 0.50

# Operational Noisy-OR per-monitor weights in (0, 1] (SPEC.md [FRAUD-1]).
# ponytail: hand-calibrated Noisy-OR weights; upgrade path: LightGBM meta-scorer trained on
# e_1..e_7 + peer/contextual features once real issuer chargeback labels exist.
DEFAULT_SIGNATURE_WEIGHTS: dict[str, float] = {
    "CARD_TESTING_LADDER": 0.92,
    "VELOCITY_BURST": 0.85,
    "IMPOSSIBLE_TRAVEL": 0.95,
    "DORMANT_ATO": 0.90,
    "PEER_CHANNEL_BREAK": 0.88,
    "BIN_MERCHANT_WAVE": 0.90,
    "SPLIT_TICKET_STRUCTURING": 0.86,
}

_NON_SPEND_ROLES: frozenset[str] = frozenset(
    {"payment", "payment_reversal", "fee_interest", "spend_reversal", "gaming_credit", "reversal"}
)
_HIGH_RISK_MCCS: frozenset[str] = frozenset({"6011", "7995", "5944", "5094", "6051", "4829"})
_HIGH_RISK_MCC_GROUPS: frozenset[str] = frozenset({"70", "96", "31"})
_HIGH_RISK_TXN_CODES: frozenset[str] = frozenset({"1040", "1140"})
_HIGH_RISK_SEMANTICS: frozenset[str] = frozenset({"gambling", "cash_advance"})
_EVERYDAY_MCC_GROUPS: frozenset[str] = frozenset({"10", "20", "30", "60", "80", "90", "95"})
_DORMANT_PERSONAS: frozenset[str] = frozenset({"LOW_ACTIVITY_DORMANT"})
_DORMANT_TRAJECTORIES: frozenset[str] = frozenset({"SILENT_ATTRITION"})
_DORMANT_SEGMENTS: frozenset[str] = frozenset({"DECLINING_ACTIVITY"})

# Built-in zero-dependency Swiss + international city coordinates (WGS84 lat, lon).
CITY_COORDS: dict[str, tuple[float, float]] = {
    # Swiss cities (SWISS_CITIES + major hubs)
    "ZURICH": (47.3769, 8.5417),
    "BASEL": (47.5596, 7.5886),
    "BERN": (46.9480, 7.4474),
    "GENEVA": (46.2044, 6.1432),
    "LAUSANNE": (46.5197, 6.6323),
    "ST. GALLEN": (47.4245, 9.3767),
    "ZUG": (47.1662, 8.5155),
    "LUGANO": (46.0037, 8.9511),
    "LUCERNE": (47.0502, 8.3093),
    "WINTERTHUR": (47.4988, 8.7237),
    # Foreign destinations (FOREIGN_DESTS + global hubs)
    "MUNICH": (48.1351, 11.5820),
    "VIENNA": (48.2082, 16.3738),
    "PARIS": (48.8566, 2.3522),
    "MILAN": (45.4642, 9.1900),
    "BARCELONA": (41.3874, 2.1686),
    "LONDON": (51.5072, -0.1276),
    "NEW YORK": (40.7128, -74.0060),
    "BANGKOK": (13.7563, 100.5018),
    "TOKYO": (35.6762, 139.6503),
    "SINGAPORE": (1.3521, 103.8198),
    "DUBAI": (25.2048, 55.2708),
    "HONG KONG": (22.3193, 114.1694),
    "SYDNEY": (-33.8688, 151.2093),
    "LOS ANGELES": (34.0522, -118.2437),
    "SAN FRANCISCO": (37.7749, -122.4194),
    "FRANKFURT": (50.1109, 8.6821),
    "AMSTERDAM": (52.3676, 4.9041),
    "ROME": (41.9028, 12.4964),
    "MADRID": (40.4168, -3.7038),
    "BERLIN": (52.5200, 13.4050),
    "ISTANBUL": (41.0082, 28.9784),
    "TORONTO": (43.6532, -79.3832),
    "MIAMI": (25.7617, -80.1918),
    "LAGOS": (6.5244, 3.3792),
    "SAO PAULO": (-23.5505, -46.6333),
    "SEOUL": (37.5665, 126.9780),
    "MOSCOW": (55.7558, 37.6173),
}

_CITY_ALIASES: dict[str, str] = {
    "ZÜRICH": "ZURICH",
    "ZUERICH": "ZURICH",
    "GENÈVE": "GENEVA",
    "GENEVE": "GENEVA",
    "GENF": "GENEVA",
    "LUZERN": "LUCERNE",
    "ST GALLEN": "ST. GALLEN",
    "SANKT GALLEN": "ST. GALLEN",
    "MÜNCHEN": "MUNICH",
    "MUENCHEN": "MUNICH",
    "WIEN": "VIENNA",
    "MILANO": "MILAN",
    "ROMA": "ROME",
    "NYC": "NEW YORK",
}

_SIG_ORDER: dict[str, int] = {sig: idx for idx, sig in enumerate(ALLOWED_FRAUD_SIGNATURES)}


def _normalize_city(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    city = raw.strip().upper()
    return _CITY_ALIASES.get(city, city)


def _parse_bool_flag(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes"}
    return False


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _median_and_mad(vals: Sequence[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    med = float(statistics.median(vals))
    mad = float(statistics.median(abs(v - med) for v in vals))
    return med, mad


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass(slots=True)
class _TxnPoint:
    """Compact bounded sliding-history record per account."""

    ts_ms: int
    amount_chf: float
    mcc: str
    mcc_group: str
    merchant_city: str
    merchant_country: str
    card_present: bool
    is_fx: bool
    is_high_risk: bool
    is_probe: bool
    is_unseen: bool
    merchant_id: str = ""
    terminal_id: str = ""


@dataclass(slots=True)
class _AccountFraudState:
    """Bounded per-account behavioral state for O(1)/O(maxlen) fast-path fraud scoring."""

    history: deque[_TxnPoint]
    recent_amounts: deque[float]
    recent_gaps_ms: deque[float]
    seen_mccs: set[str] = field(default_factory=set)
    seen_countries: set[str] = field(default_factory=set)
    ewma_amount: float = 0.0
    ewma_gap_ms: float = 0.0
    pre_risk_ewma: float = 0.0
    pre_risk_everyday_only: bool = False
    first_risk_ts_ms: int | None = None
    wakeup_ts_ms: int | None = None
    credit_limit_chf: float = 0.0
    first_ts_ms: int | None = None
    last_ts_ms: int | None = None
    win10m_start_ts_ms: int | None = None
    win10m_count: int = 0
    win10m_had_fraud: bool = False
    txn_count: int = 0
    everyday_only: bool = True


@dataclass(frozen=True, slots=True)
class FraudDetection:
    """Explainable per-event fraud detection summary."""

    event_id: str
    account_id: str
    ts_ms: int
    fraud_score: float
    signatures: tuple[str, ...]
    primary_signature: str
    drivers: tuple[str, ...]
    amount_chf: float


@dataclass(frozen=True, slots=True)
class FraudBatchResult:
    """Fast-path batch fraud scoring output."""

    events: tuple[TxnEvent, ...]
    flagged_events: tuple[TxnEvent, ...]
    detections: tuple[FraudDetection, ...]
    signature_counts: dict[str, int] = field(default_factory=dict)
    total_txns: int = 0
    fraud_txns: int = 0
    fraud_chf: float = 0.0
    elapsed_ms: float = 0.0


class FraudSignatureDetector:
    """Thread-safe 7-signature fast-path behavioral fraud detector (< 5 ms/batch).

    # ponytail: bounded in-memory sliding state assumes <= ~50k active cards per worker;
    # upgrade path: Redis/Valkey sliding window or Flink stateful operator for multi-worker scale.
    # ponytail: Noisy-OR weights are hand-calibrated; upgrade path: LightGBM meta-scorer trained
    # on (e_1..e_7 + peer context) once real issuer chargeback labels exist.
    """

    def __init__(
        self,
        *,
        fraud_threshold: float = DEFAULT_FRAUD_THRESHOLD,
        history_maxlen: int = 32,
        merchant_ttl_s: int = 600,
        portfolio_window_size: int = 2048,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        if (
            isinstance(fraud_threshold, bool)
            or not math.isfinite(fraud_threshold)
            or not (0.0 < float(fraud_threshold) <= 1.0)
        ):
            raise ValueError(f"fraud_threshold must be in (0, 1], got {fraud_threshold!r}")
        if isinstance(history_maxlen, bool) or not isinstance(history_maxlen, int) or history_maxlen < 4:
            raise ValueError(f"history_maxlen must be int >= 4, got {history_maxlen!r}")
        if isinstance(merchant_ttl_s, bool) or not isinstance(merchant_ttl_s, int) or merchant_ttl_s < 1:
            raise ValueError(f"merchant_ttl_s must be int >= 1, got {merchant_ttl_s!r}")

        resolved_weights = dict(DEFAULT_SIGNATURE_WEIGHTS)
        if weights is not None:
            for sig, w in weights.items():
                if sig not in DEFAULT_SIGNATURE_WEIGHTS:
                    raise ValueError(f"Unknown fraud signature weight key: {sig!r}")
                if isinstance(w, bool) or not math.isfinite(w) or not (0.0 < float(w) <= 1.0):
                    raise ValueError(f"Weight for {sig} must be in (0, 1], got {w!r}")
                resolved_weights[sig] = float(w)

        self._lock = threading.RLock()
        self._fraud_threshold = float(fraud_threshold)
        self._history_maxlen = history_maxlen
        self._merchant_ttl_ms = merchant_ttl_s * 1000
        self._weights = resolved_weights

        self._accounts: dict[str, _AccountFraudState] = {}
        self._peer_context: dict[str, dict[str, Any]] = {}
        self._portfolio_amounts: deque[float] = deque(maxlen=max(64, portfolio_window_size))
        self._q05_cache: float = 0.0
        self._q50_cache: float = 0.0
        self._q90_cache: float = 0.0
        self._portfolio_dirty_count: int = 0

        # Rolling per-peer-group 10m velocity counts for robust fence max(4, median + 4*1.4826*MAD).
        self._peer_vel_samples: dict[str, deque[int]] = {}
        self._peer_vel_fence_cache: dict[str, float] = {}
        self._peer_vel_dirty: dict[str, int] = {}
        # Cold-start 10m portfolio spend tracker + inter-arrival gaps for adaptive velocity/rapid bounds.
        self._portfolio_spend_10m: deque[tuple[int, str]] = deque()
        self._portfolio_gaps_ms: deque[float] = deque(maxlen=512)

        # TTL-bounded per-merchant / terminal recent-account collision window (10m).
        self._merchant_hits: dict[str, deque[tuple[int, str]]] = {}

    def reset_transient_windows(self) -> None:
        """Clear transient per-account sliding history and merchant collision windows while keeping learned baselines."""
        with self._lock:
            for st in self._accounts.values():
                st.history.clear()
                st.wakeup_ts_ms = None
                st.first_risk_ts_ms = None
                st.win10m_start_ts_ms = None
                st.win10m_count = 0
                st.win10m_had_fraud = False
            self._merchant_hits.clear()
            self._portfolio_spend_10m.clear()

    def update_peer_context(self, account_states: Mapping[str, Mapping[str, Any]]) -> None:
        """Merge latest peer-group context (segment/persona/trajectory) from TwoSpeedScorer."""
        with self._lock:
            for aid, st in account_states.items():
                self._peer_context[aid] = dict(st)

    def seed_portfolio_amounts(self, amounts: Sequence[float]) -> None:
        """Seed rolling portfolio spend quantile estimator (Q05/Q50/Q90) from historical amounts."""
        clean = [
            float(a)
            for a in amounts
            if not isinstance(a, bool) and isinstance(a, (int, float)) and math.isfinite(a) and float(a) > 0.0
        ]
        if not clean:
            return
        with self._lock:
            self._portfolio_amounts.extend(clean)
            self._refresh_portfolio_quantiles_locked()

    def _refresh_portfolio_quantiles_locked(self) -> None:
        if not self._portfolio_amounts:
            self._q05_cache = self._q50_cache = self._q90_cache = 0.0
            self._portfolio_dirty_count = 0
            return
        sorted_amts = sorted(self._portfolio_amounts)
        self._q05_cache = _quantile_sorted(sorted_amts, 0.05)
        self._q50_cache = _quantile_sorted(sorted_amts, 0.50)
        self._q90_cache = _quantile_sorted(sorted_amts, 0.90)
        self._portfolio_dirty_count = 0

    def _get_velocity_fence_locked(self, peer_key: str, ts_ms: int) -> float:
        samples = self._peer_vel_samples.get(peer_key)
        if not samples or len(samples) < 5:
            samples = self._peer_vel_samples.get("_GLOBAL")
            cache_key = "_GLOBAL"
        else:
            cache_key = peer_key
        if not samples or len(samples) < 5:
            completed_fence = 4.0
        else:
            if self._peer_vel_dirty.get(cache_key, 0) > 0 or cache_key not in self._peer_vel_fence_cache:
                med, mad = _median_and_mad(list(samples))
                self._peer_vel_fence_cache[cache_key] = max(4.0, med + 4.0 * 1.4826 * mad)
                self._peer_vel_dirty[cache_key] = 0
            completed_fence = self._peer_vel_fence_cache[cache_key]

        # Zero-lag Poisson cold-start fence during first 10m across active portfolio (>= 5 accounts).
        cutoff = ts_ms - _TEN_MIN_MS
        while self._portfolio_spend_10m and self._portfolio_spend_10m[0][0] < cutoff:
            self._portfolio_spend_10m.popleft()
        if len(self._portfolio_spend_10m) >= 20:
            active_accts = len({aid for _, aid in self._portfolio_spend_10m})
            if active_accts >= 5:
                # Account for heterogeneous customer activity (~1.65x upper-tier mean) during cold start.
                lam = (len(self._portfolio_spend_10m) / float(active_accts)) * 1.65
                cold_fence = max(4.0, lam + 4.5 * math.sqrt(lam))
                return max(completed_fence, cold_fence)
        return completed_fence

    def _effective_rapid_swipe_ms_locked(self) -> float:
        if len(self._portfolio_gaps_ms) >= 12:
            med_gap = float(statistics.median(self._portfolio_gaps_ms))
            if med_gap > 0.0:
                return max(2_000.0, min(float(_RAPID_SWIPE_MS), 0.10 * med_gap))
        return float(_RAPID_SWIPE_MS)

    def _record_velocity_sample_locked(self, peer_key: str, completed_window_count: int) -> None:
        for key in (peer_key, "_GLOBAL"):
            dq = self._peer_vel_samples.get(key)
            if dq is None:
                dq = deque(maxlen=512)
                self._peer_vel_samples[key] = dq
            dq.append(completed_window_count)
            dirty = self._peer_vel_dirty.get(key, 0) + 1
            if dirty >= 16 or len(dq) <= 16:
                med, mad = _median_and_mad(list(dq))
                self._peer_vel_fence_cache[key] = max(4.0, med + 4.0 * 1.4826 * mad)
                self._peer_vel_dirty[key] = 0
            else:
                self._peer_vel_dirty[key] = dirty

    def _resolve_peer_info_locked(
        self,
        account_id: str,
        payload: Mapping[str, Any],
        batch_peer_ctx: Mapping[str, Mapping[str, Any]] | None,
    ) -> tuple[str | None, str | None, str | None]:
        src: Mapping[str, Any] = {}
        if batch_peer_ctx is not None and account_id in batch_peer_ctx:
            src = batch_peer_ctx[account_id]
        elif account_id in self._peer_context:
            src = self._peer_context[account_id]

        seg = src.get("customer_segment") or src.get("current_segment") or payload.get("customer_segment")
        persona = src.get("spend_persona") or payload.get("spend_persona")
        traj = src.get("trajectory_class") or payload.get("trajectory_class")
        return (
            str(seg) if seg else None,
            str(persona) if persona else None,
            str(traj) if traj else None,
        )

    def _record_merchant_hit_locked(self, keys: Sequence[str], ts_ms: int, account_id: str) -> tuple[int, str]:
        cutoff = ts_ms - self._merchant_ttl_ms
        best_count = 0
        best_key = ""
        for key in keys:
            dq = self._merchant_hits.get(key)
            if dq is None:
                dq = deque()
                self._merchant_hits[key] = dq
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            dq.append((ts_ms, account_id))
            distinct = len({aid for _, aid in dq})
            if distinct > best_count:
                best_count = distinct
                best_key = key

        # Bound total tracked merchant/terminal keys under high cardinality.
        if len(self._merchant_hits) > 4096:
            stale = [k for k, dq in self._merchant_hits.items() if not dq or dq[-1][0] < cutoff]
            for k in stale:
                del self._merchant_hits[k]
        return best_count, best_key

    def _score_event_locked(
        self,
        ev: TxnEvent,
        batch_peer_ctx: Mapping[str, Mapping[str, Any]] | None,
    ) -> tuple[TxnEvent, FraudDetection | None]:
        # Non-spend bookkeeping (payments, interest, fees, reversals) is never card fraud.
        if ev.txn_role in _NON_SPEND_ROLES or ev.signed_chf < 0.0 or ev.amount_chf <= 0.0:
            return ev, None

        payload = ev.payload
        ts_ms = ev.ts_ms
        amt = ev.amount_chf

        st = self._accounts.get(ev.account_id)
        if st is None:
            st = _AccountFraudState(
                history=deque(maxlen=self._history_maxlen),
                recent_amounts=deque(maxlen=self._history_maxlen),
                recent_gaps_ms=deque(maxlen=self._history_maxlen),
            )
            self._accounts[ev.account_id] = st

        # Update credit limit when provided in payload.
        raw_limit = payload.get("credit_limit_chf", payload.get("credit_limit_amt", 0.0))
        if not isinstance(raw_limit, bool) and isinstance(raw_limit, (int, float)) and raw_limit > 0.0:
            st.credit_limit_chf = float(raw_limit)

        mcc = str(payload.get("mcc", "")).strip()
        txn_code = str(payload.get("txn_type_code", "")).strip()
        txn_sem = str(payload.get("txn_semantic", "")).strip().lower()
        merchant_id = str(payload.get("merchant_id", "")).strip()
        terminal_id = str(payload.get("terminal_id", "")).strip()
        city = _normalize_city(payload.get("merchant_city", ""))
        country = str(payload.get("merchant_country", "")).strip().upper()
        card_present = _parse_bool_flag(payload.get("card_present", False))

        is_high_risk = (
            (ev.is_fx and country not in {"DEU", "FRA", "ITA", "AUT"})
            or mcc in _HIGH_RISK_MCCS
            or ev.mcc_group in _HIGH_RISK_MCC_GROUPS
            or txn_code in _HIGH_RISK_TXN_CODES
            or txn_sem in _HIGH_RISK_SEMANTICS
        )

        # Ensure portfolio quantiles are fresh enough for this event.
        if self._portfolio_dirty_count >= 32 or (
            self._portfolio_dirty_count > 0 and len(self._portfolio_amounts) <= 64
        ):
            self._refresh_portfolio_quantiles_locked()

        q05_port = self._q05_cache if len(self._portfolio_amounts) >= 10 else 0.0
        q90_port = self._q90_cache if len(self._portfolio_amounts) >= 10 else 0.0
        # Restrict credit-limit probe cap to card-not-present (online) probes so affluent CHF 200 POS meals
        # are never misclassified as micro-probes; card-present probes still qualify via portfolio Q05.
        limit_probe_cap = (
            0.004 * st.credit_limit_chf if (not card_present and st.credit_limit_chf > 0.0) else 0.0
        )
        probe_cap = max(q05_port, limit_probe_cap)
        is_probe = probe_cap > 0.0 and amt <= probe_cap

        seg, persona, traj = self._resolve_peer_info_locked(ev.account_id, payload, batch_peer_ctx)
        peer_key = persona or "_GLOBAL"

        # Precompute inter-arrival gap vs established median before mutating state.
        gap_ms = float(ts_ms - st.last_ts_ms) if (st.last_ts_ms is not None and ts_ms >= st.last_ts_ms) else None
        median_gap_ms = float(statistics.median(st.recent_gaps_ms)) if len(st.recent_gaps_ms) >= 3 else 0.0
        is_gap_wakeup = (
            gap_ms is not None
            and median_gap_ms > 0.0
            and gap_ms >= _ONE_DAY_MS
            and gap_ms > 3.0 * median_gap_ms
        )
        if is_gap_wakeup:
            st.wakeup_ts_ms = ts_ms

        is_unseen_mcc = bool(mcc) and (mcc not in st.seen_mccs)
        is_unseen_country = bool(country) and (country not in st.seen_countries)
        is_unseen_curr = is_unseen_mcc or is_unseen_country

        evidence: dict[str, float] = {}
        drivers: dict[str, str] = {}

        # --- Monitor 1: CARD_TESTING_LADDER ---
        if not is_probe and st.history:
            probes_30m = sorted(
                (
                    p
                    for p in st.history
                    if 0 <= (ts_ms - p.ts_ms) <= _THIRTY_MIN_MS
                    and p.is_probe
                    and bool(p.mcc)
                    and not (p.card_present and p.mcc == "4111")
                ),
                key=lambda p: p.ts_ms,
            )
            best_cluster: list[_TxnPoint] = []
            for i in range(len(probes_30m)):
                cluster = [
                    p for p in probes_30m[i:] if 0 <= (p.ts_ms - probes_30m[i].ts_ms) <= _TEN_MIN_MS
                ]
                if len(cluster) >= 3 and len(cluster) > len(best_cluster):
                    best_cluster = cluster
            if len(best_cluster) >= 3:
                probe_ref = float(max(p.amount_chf for p in best_cluster))
                if probe_ref > 0.0:
                    jump = amt / probe_ref
                    elevated_cashout = (
                        st.txn_count < 5 or st.ewma_amount <= 0.0 or amt >= 2.5 * st.ewma_amount
                    )
                    if jump >= 10.0 and elevated_cashout:
                        e1 = min(
                            1.0,
                            0.78 + 0.05 * min(4.4, math.log2(jump / 10.0) + (len(best_cluster) - 3)),
                        )
                        evidence["CARD_TESTING_LADDER"] = e1
                        drivers["CARD_TESTING_LADDER"] = (
                            f"CARD_TESTING_LADDER: {len(best_cluster)} micro-probes <= CHF {probe_ref:.2f} "
                            f"in 10m followed by {jump:.1f}x jump to CHF {amt:.2f}"
                        )

        # --- Monitor 2: VELOCITY_BURST ---
        win_10m = [p for p in st.history if 0 <= (ts_ms - p.ts_ms) <= _TEN_MIN_MS]
        count_10m = len(win_10m) + 1
        vel_fence = self._get_velocity_fence_locked(peer_key, ts_ms)
        eff_rapid_ms = self._effective_rapid_swipe_ms_locked()

        # Count trailing rapid swipe streak (< eff_rapid_ms between consecutive swipes).
        rapid_streak = 1
        prev_t = ts_ms
        for p in reversed(st.history):
            dt_ms = prev_t - p.ts_ms
            if 0 <= dt_ms < eff_rapid_ms:
                rapid_streak += 1
                prev_t = p.ts_ms
            else:
                break

        if rapid_streak >= 4 or count_10m > vel_fence:
            ratio = max(count_10m / max(vel_fence, 1.0), rapid_streak / 4.0)
            e2 = min(1.0, 0.72 + 0.14 * max(0.0, ratio - 1.0) + (0.14 if rapid_streak >= 4 else 0.0))
            evidence["VELOCITY_BURST"] = e2
            if rapid_streak >= 4:
                drivers["VELOCITY_BURST"] = (
                    f"VELOCITY_BURST: {rapid_streak} rapid swipes <{eff_rapid_ms / 1000.0:.0f}s apart "
                    f"({count_10m} in 10m, peer ceiling {vel_fence:.1f})"
                )
            else:
                drivers["VELOCITY_BURST"] = (
                    f"VELOCITY_BURST: {count_10m} swipes in 10m > peer ceiling {vel_fence:.1f}"
                )

        # --- Monitor 3: IMPOSSIBLE_TRAVEL ---
        if card_present and city in CITY_COORDS:
            c_lat, c_lon = CITY_COORDS[city]
            worst_speed = 0.0
            worst_info: tuple[str, str, float, float] | None = None
            for p in reversed(st.history):
                dt_ms = abs(ts_ms - p.ts_ms)
                if dt_ms > _ONE_DAY_MS:
                    continue
                if not p.card_present or not p.merchant_city or p.merchant_city == city:
                    continue
                if p.merchant_city not in CITY_COORDS:
                    continue
                p_lat, p_lon = CITY_COORDS[p.merchant_city]
                dist_km = haversine_km(p_lat, p_lon, c_lat, c_lon)
                if dist_km < 250.0:
                    continue
                delta_h = max(dt_ms / 3_600_000.0, 1e-6)
                speed_kmh = dist_km / delta_h
                if speed_kmh > MAX_PLAUSIBLE_TRAVEL_KMH and speed_kmh > worst_speed:
                    worst_speed = speed_kmh
                    src_city, dst_city = (city, p.merchant_city) if ts_ms < p.ts_ms else (p.merchant_city, city)
                    worst_info = (src_city, dst_city, dist_km, delta_h)
            if worst_info is not None:
                src_city, dst_city, dist_km, delta_h = worst_info
                e3 = min(1.0, 0.85 + 0.15 * min(1.0, (worst_speed - MAX_PLAUSIBLE_TRAVEL_KMH) / 1800.0))
                evidence["IMPOSSIBLE_TRAVEL"] = e3
                drivers["IMPOSSIBLE_TRAVEL"] = (
                    f"IMPOSSIBLE_TRAVEL: {src_city}->{dst_city} "
                    f"({dist_km:.0f}km in {delta_h:.2f}h = {worst_speed:.0f}km/h > {MAX_PLAUSIBLE_TRAVEL_KMH:.0f}km/h)"
                )

        # --- Monitor 4: DORMANT_ATO ---
        peer_dormant = (
            (persona in _DORMANT_PERSONAS)
            or (traj in _DORMANT_TRAJECTORIES)
            or (seg in _DORMANT_SEGMENTS)
        )
        recent_wakeup = st.wakeup_ts_ms is not None and 0 <= (ts_ms - st.wakeup_ts_ms) < _ONE_HOUR_MS
        if (peer_dormant or recent_wakeup) and st.credit_limit_chf > 0.0:
            win_1h = [p for p in st.history if 0 <= (ts_ms - p.ts_ms) < _ONE_HOUR_MS]
            burn_1h = amt + sum(p.amount_chf for p in win_1h)
            burn_ratio = burn_1h / st.credit_limit_chf
            unseen_in_burst = is_unseen_curr or any(p.is_unseen for p in win_1h)
            if burn_ratio >= 0.25 and unseen_in_burst:
                e4 = min(1.0, 0.80 + 0.40 * min(0.5, burn_ratio - 0.25))
                reason = "dormant/attriting account" if peer_dormant else "dormancy wakeup (>1d & >3x median gap)"
                unseen_tag = f"unseen {mcc_label(mcc) if mcc else 'category'}/{country or 'N/A'}"
                evidence["DORMANT_ATO"] = e4
                drivers["DORMANT_ATO"] = (
                    f"DORMANT_ATO: {reason}, CHF {burn_1h:.0f} ({burn_ratio * 100.0:.0f}% of limit) in <1h ({unseen_tag})"
                )

        # --- Monitor 5: PEER_CHANNEL_BREAK ---
        everyday_prior = (
            st.pre_risk_everyday_only if st.first_risk_ts_ms is not None else st.everyday_only
        )
        acct_span_ms = (
            (st.last_ts_ms - st.first_ts_ms)
            if (st.first_ts_ms is not None and st.last_ts_ms is not None)
            else 0
        )
        is_domestic_peer = (
            persona == "EVERYDAY_DOMESTIC"
            or (persona is None and seg == "DINING_EVERYDAY")
            or (
                persona is None
                and seg is None
                and everyday_prior
                and st.txn_count >= 6
                and acct_span_ms >= _ONE_DAY_MS
            )
        )
        if is_domestic_peer and is_high_risk and st.txn_count >= 5 and st.ewma_amount > 0.0:
            # Verify account had zero prior high-risk txns before the current 20m break window.
            had_prior_baseline_risk = (
                st.first_risk_ts_ms is not None and (ts_ms - st.first_risk_ts_ms) > _TWENTY_MIN_MS
            )
            if not had_prior_baseline_risk:
                ref_ewma = st.pre_risk_ewma if st.pre_risk_ewma > 0.0 else st.ewma_amount
                if ref_ewma > 0.0 and amt >= 3.0 * ref_ewma:
                    prior_liq_high = sum(
                        1
                        for p in st.history
                        if 0 <= (ts_ms - p.ts_ms) <= _TWENTY_MIN_MS
                        and p.is_high_risk
                        and p.amount_chf >= 3.0 * ref_ewma
                    )
                    liq_count = prior_liq_high + 1
                    if liq_count >= 2:
                        ratio = amt / ref_ewma
                        e5 = min(1.0, 0.78 + 0.06 * min(3.6, ratio - 3.0))
                        evidence["PEER_CHANNEL_BREAK"] = e5
                        drivers["PEER_CHANNEL_BREAK"] = (
                            f"PEER_CHANNEL_BREAK: domestic everyday card (0 prior high-risk) fired "
                            f"{liq_count} high-risk txns (CHF {amt:.0f}, {ratio:.1f}x usual ticket)"
                        )

        # --- Monitor 6: BIN_MERCHANT_WAVE ---
        same_merch_small_rapid = (
            st.credit_limit_chf > 0.0
            and amt <= 0.01 * st.credit_limit_chf
            and any(
                0 <= (ts_ms - p.ts_ms) < _RAPID_SWIPE_MS
                and ((merchant_id and p.merchant_id == merchant_id) or (terminal_id and p.terminal_id == terminal_id))
                for p in st.history
            )
        )
        is_vel_hit = ("VELOCITY_BURST" in evidence) or same_merch_small_rapid
        if (is_probe and mcc != "4899") or is_vel_hit:
            m_keys: list[str] = []
            if merchant_id:
                m_keys.append(f"merchant:{merchant_id}")
            if terminal_id:
                m_keys.append(f"terminal:{terminal_id}")
            if m_keys:
                distinct_accts, hit_key = self._record_merchant_hit_locked(m_keys, ts_ms, ev.account_id)
                if distinct_accts >= 3:
                    e6 = min(1.0, 0.80 + 0.05 * (distinct_accts - 3))
                    evidence["BIN_MERCHANT_WAVE"] = e6
                    drivers["BIN_MERCHANT_WAVE"] = (
                        f"BIN_MERCHANT_WAVE: {distinct_accts} distinct cards probing/bursting "
                        f"at {hit_key} within 10m"
                    )

        # --- Monitor 7: SPLIT_TICKET_STRUCTURING ---
        win_20m_amts = (
            [
                p.amount_chf
                for p in st.history
                if 0 <= (ts_ms - p.ts_ms) <= _TWENTY_MIN_MS and p.merchant_id == merchant_id
            ]
            if merchant_id
            else []
        )
        if merchant_id:
            win_20m_amts.append(amt)
        if len(win_20m_amts) >= 3:
            best_split: tuple[int, float, float, float] | None = None
            all_prior = list(st.recent_amounts)
            for k in range(len(win_20m_amts), 2, -1):
                sub = win_20m_amts[-k:]
                mean_a = sum(sub) / k
                if mean_a <= 0.0:
                    continue
                var_a = sum((x - mean_a) ** 2 for x in sub) / k
                cv = math.sqrt(var_a) / mean_a
                if cv >= 0.08:
                    continue
                # Account's own Q90 single-txn baseline from history prior to this split cluster.
                pre_burst_len = len(all_prior) - (k - 1)
                if pre_burst_len >= 3:
                    acct_q90 = _quantile_sorted(sorted(all_prior[:pre_burst_len]), 0.90)
                elif len(all_prior) >= 3:
                    acct_q90 = _quantile_sorted(sorted(all_prior), 0.90)
                else:
                    acct_q90 = q90_port
                cum_sum = sum(sub)
                if acct_q90 > 0.0 and cum_sum > acct_q90:
                    best_split = (k, cv, cum_sum, acct_q90)
                    break
            if best_split is not None:
                k_cnt, cv_val, cum_sum, acct_q90 = best_split
                ratio = cum_sum / acct_q90
                e7 = min(1.0, 0.78 + 0.10 * min(2.2, ratio - 1.0))
                evidence["SPLIT_TICKET_STRUCTURING"] = e7
                drivers["SPLIT_TICKET_STRUCTURING"] = (
                    f"SPLIT_TICKET_STRUCTURING: {k_cnt} near-identical swipes at {merchant_id} in 20m "
                    f"(total CHF {cum_sum:.2f} > Q90 CHF {acct_q90:.2f}, CV={cv_val:.3f})"
                )

        # --- Noisy-OR Combination: P_fraud = 1 - prod(1 - w_i * e_i) ---
        survival = 1.0
        contribs: list[tuple[float, str]] = []
        for sig, e_val in evidence.items():
            if e_val <= 0.0:
                continue
            c = min(1.0, max(0.0, self._weights[sig] * e_val))
            survival *= 1.0 - c
            contribs.append((c, sig))

        p_fraud = min(1.0, max(0.0, 1.0 - survival))
        contribs.sort(key=lambda item: (-item[0], _SIG_ORDER[item[1]]))
        fired_sigs = tuple(sig for _, sig in contribs)
        is_suspect = bool(fired_sigs) and p_fraud >= self._fraud_threshold

        # --- Update bounded per-account & portfolio state AFTER scoring ---
        if is_high_risk and st.first_risk_ts_ms is None:
            st.first_risk_ts_ms = ts_ms
            st.pre_risk_everyday_only = st.everyday_only
            if st.ewma_amount > 0.0:
                st.pre_risk_ewma = st.ewma_amount

        if st.txn_count == 0:
            st.ewma_amount = amt
        elif not is_high_risk:
            st.ewma_amount = 0.2 * amt + 0.8 * st.ewma_amount

        if gap_ms is not None:
            st.recent_gaps_ms.append(gap_ms)
            st.ewma_gap_ms = gap_ms if st.ewma_gap_ms == 0.0 else (0.2 * gap_ms + 0.8 * st.ewma_gap_ms)
            if gap_ms > 0.0 and not is_suspect:
                self._portfolio_gaps_ms.append(gap_ms)

        if st.first_ts_ms is None:
            st.first_ts_ms = ts_ms
        st.last_ts_ms = ts_ms if st.last_ts_ms is None else max(st.last_ts_ms, ts_ms)
        st.txn_count += 1
        if is_high_risk or (country not in {"", "CHE"}) or (ev.mcc_group not in _EVERYDAY_MCC_GROUPS):
            st.everyday_only = False

        if mcc and len(st.seen_mccs) < 128:
            st.seen_mccs.add(mcc)
        if country and len(st.seen_countries) < 128:
            st.seen_countries.add(country)

        st.recent_amounts.append(amt)
        st.history.append(
            _TxnPoint(
                ts_ms=ts_ms,
                amount_chf=amt,
                mcc=mcc,
                mcc_group=ev.mcc_group,
                merchant_city=city,
                merchant_country=country,
                card_present=card_present,
                is_fx=ev.is_fx,
                is_high_risk=is_high_risk,
                is_probe=is_probe,
                is_unseen=is_unseen_curr,
                merchant_id=merchant_id,
                terminal_id=terminal_id,
            )
        )

        self._portfolio_amounts.append(amt)
        self._portfolio_dirty_count += 1
        self._portfolio_spend_10m.append((ts_ms, ev.account_id))

        # Record completed 10m window counts into peer velocity fence; never censor count-fence-only
        # velocity flags (avoids right-truncation death spiral while MAD resists fraud wave outliers).
        non_vel_or_rapid_fraud = bool(
            (set(fired_sigs) - {"VELOCITY_BURST"}) or rapid_streak >= 4
        )
        if st.win10m_start_ts_ms is None:
            st.win10m_start_ts_ms = ts_ms
            st.win10m_count = 1
            st.win10m_had_fraud = non_vel_or_rapid_fraud
        elif (ts_ms - st.win10m_start_ts_ms) > _TEN_MIN_MS:
            if not st.win10m_had_fraud and st.win10m_count > 0:
                self._record_velocity_sample_locked(peer_key, st.win10m_count)
            st.win10m_start_ts_ms = ts_ms
            st.win10m_count = 1
            st.win10m_had_fraud = non_vel_or_rapid_fraud
        else:
            st.win10m_count += 1
            if non_vel_or_rapid_fraud:
                st.win10m_had_fraud = True

        if not is_suspect:
            if ev.is_fraud_suspect or ev.fraud_score != 0.0 or ev.fraud_signatures:
                clean_ev = TxnEvent(
                    event_id=ev.event_id,
                    ts_ms=ev.ts_ms,
                    event_type=ev.event_type,
                    scenario=ev.scenario,
                    account_id=ev.account_id,
                    txn_role=ev.txn_role,
                    mcc_group=ev.mcc_group,
                    amount_chf=ev.amount_chf,
                    signed_chf=ev.signed_chf,
                    is_fx=ev.is_fx,
                    is_stress=ev.is_stress,
                    payload=ev.payload,
                    is_fraud_suspect=False,
                    fraud_score=round(p_fraud, 6),
                    fraud_signatures=(),
                )
                return clean_ev, None
            return ev, None

        enriched = TxnEvent(
            event_id=ev.event_id,
            ts_ms=ev.ts_ms,
            event_type=ev.event_type,
            scenario=ev.scenario,
            account_id=ev.account_id,
            txn_role=ev.txn_role,
            mcc_group=ev.mcc_group,
            amount_chf=ev.amount_chf,
            signed_chf=ev.signed_chf,
            is_fx=ev.is_fx,
            is_stress=ev.is_stress,
            payload={**ev.payload, "fraud_drivers": [drivers[sig] for sig in fired_sigs]},
            is_fraud_suspect=True,
            fraud_score=round(p_fraud, 6),
            fraud_signatures=fired_sigs,
        )
        detection = FraudDetection(
            event_id=ev.event_id,
            account_id=ev.account_id,
            ts_ms=ev.ts_ms,
            fraud_score=round(p_fraud, 6),
            signatures=fired_sigs,
            primary_signature=fired_sigs[0],
            drivers=tuple(drivers[sig] for sig in fired_sigs),
            amount_chf=ev.amount_chf,
        )
        return enriched, detection

    def score_batch(
        self,
        events: Sequence[TxnEvent],
        *,
        peer_context: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> FraudBatchResult:
        """Score a batch of TxnEvents on the sub-5ms fast path with zero sklearn refits."""
        t0 = time.perf_counter()
        if not events:
            return FraudBatchResult(
                events=(),
                flagged_events=(),
                detections=(),
                signature_counts={},
                total_txns=0,
                fraud_txns=0,
                fraud_chf=0.0,
                elapsed_ms=0.0,
            )

        out_events: list[TxnEvent] = []
        flagged: list[TxnEvent] = []
        detections: list[FraudDetection] = []
        sig_counts: dict[str, int] = {}
        fraud_chf = 0.0

        with self._lock:
            for ev in events:
                scored_ev, det = self._score_event_locked(ev, peer_context)
                out_events.append(scored_ev)
                if det is not None:
                    flagged.append(scored_ev)
                    detections.append(det)
                    fraud_chf += scored_ev.amount_chf
                    for sig in det.signatures:
                        sig_counts[sig] = sig_counts.get(sig, 0) + 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FraudBatchResult(
            events=tuple(out_events),
            flagged_events=tuple(flagged),
            detections=tuple(detections),
            signature_counts=sig_counts,
            total_txns=len(out_events),
            fraud_txns=len(flagged),
            fraud_chf=round(fraud_chf, 2),
            elapsed_ms=elapsed_ms,
        )


@dataclass(slots=True)
class _RollingFraudEntry:
    ts_ms: int
    is_fraud: bool
    fraud_chf: float
    signatures: tuple[str, ...]


class FraudSurgeMonitor:
    """Macro fraud surge SPC monitor using One-Sided EWMA + Page's One-Sided CUSUM.

    Answers "Is more fraud happening than usual?" against historical SeriesBucket baseline
    dispersion (`median + 1.4826 * MAD`, floored by binomial std `sqrt(mu_0*(1-mu_0)/n_win)`).
    """

    def __init__(
        self,
        *,
        window_s: int = 300,
        ewma_lambda: float = 0.25,
        ucl_warn_k: float = 2.5,
        ucl_crit_k: float = 4.0,
        cusum_slack_k: float = 0.5,
        cusum_h_k: float = 4.5,
        recovery_windows: int = 3,
        periodic_emit_s: float = 30.0,
        default_baseline_rate: float = 0.002,
        default_window_txns: int = 200,
        min_window_txns: int = 6,
        min_surge_fraud_txns: int = 2,
        step_interval_s: float = 5.0,
    ) -> None:
        if isinstance(window_s, bool) or not isinstance(window_s, int) or window_s < 1:
            raise ValueError(f"window_s must be int >= 1, got {window_s!r}")
        if isinstance(ewma_lambda, bool) or not math.isfinite(ewma_lambda) or not (0.0 < ewma_lambda <= 1.0):
            raise ValueError(f"ewma_lambda must be in (0, 1], got {ewma_lambda!r}")
        if ucl_warn_k <= 0.0 or ucl_crit_k < ucl_warn_k:
            raise ValueError(f"Invalid UCL multipliers: warn={ucl_warn_k}, crit={ucl_crit_k}")
        if cusum_slack_k < 0.0 or cusum_h_k <= 0.0:
            raise ValueError(f"Invalid CUSUM parameters: slack={cusum_slack_k}, h={cusum_h_k}")
        if isinstance(recovery_windows, bool) or not isinstance(recovery_windows, int) or recovery_windows < 1:
            raise ValueError(f"recovery_windows must be int >= 1, got {recovery_windows!r}")
        if not math.isfinite(periodic_emit_s) or periodic_emit_s < 0.0:
            raise ValueError(f"periodic_emit_s must be finite >= 0, got {periodic_emit_s!r}")

        self._lock = threading.RLock()
        self._window_s = window_s
        self._window_ms = window_s * 1000
        self._lambda = float(ewma_lambda)
        self._ucl_warn_k = float(ucl_warn_k)
        self._ucl_crit_k = float(ucl_crit_k)
        self._cusum_slack_k = float(cusum_slack_k)
        self._cusum_h_k = float(cusum_h_k)
        self._recovery_windows = recovery_windows
        self._periodic_emit_ms = int(periodic_emit_s * 1000)
        self._min_window_txns = max(1, int(min_window_txns))
        self._min_surge_fraud_txns = max(1, int(min_surge_fraud_txns))
        self._step_interval_ms = max(0, int(step_interval_s * 1000))
        self._last_step_ts_ms: int | None = None

        self._default_baseline_rate = max(1e-4, min(1.0, float(default_baseline_rate)))
        self._mu0 = max(0.0, min(1.0, float(default_baseline_rate)))
        eff_mu = self._mu0 if self._mu0 > 0.0 else self._default_baseline_rate
        self._sigma0 = math.sqrt(eff_mu * (1.0 - eff_mu) / max(1, default_window_txns))
        self._sigma_z = self._compute_sigma_z(self._sigma0)
        self._ucl_warn = self._mu0 + self._ucl_warn_k * self._sigma_z
        self._ucl_crit = self._mu0 + self._ucl_crit_k * self._sigma_z
        self._cusum_h = self._cusum_h_k * self._sigma0

        self._ewma_rate = self._mu0
        self._cusum_stat = 0.0
        self._state = "NORMAL"
        self._calm_streak = 0
        self._last_emit_ts_ms: int | None = None
        self._surge_seq = 0

        # Rolling event buffer for record_batch() mode.
        self._rolling: deque[_RollingFraudEntry] = deque()
        self._rolling_txns = 0
        self._rolling_fraud_txns = 0
        self._rolling_fraud_chf = 0.0
        self._rolling_sig_counts: dict[str, int] = {}

        # Last observed snapshot values for current_status().
        self._last_rate = 0.0
        self._last_window_txns = 0
        self._last_window_fraud_txns = 0
        self._last_window_fraud_chf = 0.0
        self._last_sig_counts: dict[str, int] = {}

    def _compute_sigma_z(self, sigma0: float) -> float:
        return sigma0 * math.sqrt(self._lambda / (2.0 - self._lambda))

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def seed_baseline(self, buckets: Sequence[SeriesBucket]) -> tuple[float, float]:
        """Seed baseline fraud rate mu_0 & robust dispersion sigma_0 from historical SeriesBuckets."""
        valid = [b for b in buckets if b.n > 0]
        if not valid:
            with self._lock:
                return self._mu0, self._sigma0

        rates = [min(1.0, max(0.0, b.fraud_count / b.n)) for b in valid]
        ns = [b.n for b in valid]
        mu0, mad = _median_and_mad(rates)
        robust_sd = 1.4826 * mad
        n_win = max(1.0, float(statistics.median(ns)))
        eff_mu = mu0 if mu0 > 0.0 else self._default_baseline_rate
        binom_sd = math.sqrt(eff_mu * (1.0 - eff_mu) / n_win)
        sigma0 = max(robust_sd, binom_sd, 1e-6)

        with self._lock:
            self._mu0 = min(1.0, max(0.0, mu0))
            self._sigma0 = sigma0
            self._sigma_z = self._compute_sigma_z(sigma0)
            self._ucl_warn = self._mu0 + self._ucl_warn_k * self._sigma_z
            self._ucl_crit = self._mu0 + self._ucl_crit_k * self._sigma_z
            self._cusum_h = self._cusum_h_k * self._sigma0
            self._ewma_rate = self._mu0
            self._cusum_stat = 0.0
            self._state = "NORMAL"
            self._calm_streak = 0
            self._last_step_ts_ms = None
            return self._mu0, self._sigma0

    def spc_params(self) -> dict[str, float | str]:
        """Return current SPC control-chart parameters for API/UI overlays."""
        with self._lock:
            return {
                "baseline_fraud_rate": self._mu0,
                "sigma_0": self._sigma0,
                "ucl_warn": self._ucl_warn,
                "ucl_crit": self._ucl_crit,
                "cusum_threshold": self._cusum_h,
                "state": self._state,
            }

    def _dominant_signature(self, sig_counts: Mapping[str, int]) -> str:
        clean = {k: v for k, v in sig_counts.items() if k in _SIG_ORDER and v > 0}
        if not clean:
            return ""
        return min(clean.keys(), key=lambda sig: (-clean[sig], _SIG_ORDER[sig]))

    def _step_spc_locked(
        self,
        *,
        ts_ms: int,
        window_txns: int,
        window_fraud_txns: int,
        window_fraud_chf: float,
        signature_counts: Mapping[str, int] | None,
        force_emit: bool,
        cusum_weight: float = 1.0,
    ) -> FraudSurgeEvent | None:
        w_txns = max(0, int(window_txns))
        w_fraud = min(w_txns, max(0, int(window_fraud_txns)))
        w_chf = max(0.0, float(window_fraud_chf))
        r_t = (w_fraud / w_txns) if w_txns > 0 else 0.0
        # Prevent a single stray flagged txn during small-sample warmup from poisoning EWMA/CUSUM.
        r_spc = r_t if (w_fraud >= self._min_surge_fraud_txns or r_t <= self._ucl_warn) else self._mu0

        # One-sided upper EWMA (reflected at baseline mu_0 to avoid downward inertia).
        raw_ewma = self._lambda * r_spc + (1.0 - self._lambda) * self._ewma_rate
        self._ewma_rate = min(1.0, max(self._mu0, raw_ewma))

        # Page's One-Sided CUSUM scaled by effective independent-step weight (prevents overlap inflation).
        self._cusum_stat = max(
            0.0,
            self._cusum_stat + cusum_weight * (r_spc - self._mu0 - self._cusum_slack_k * self._sigma0),
        )

        prev_state = self._state
        ewma_warn = self._ewma_rate > self._ucl_warn
        ewma_crit = self._ewma_rate > self._ucl_crit
        cusum_warn = self._cusum_stat >= 0.5 * self._cusum_h
        cusum_crit = self._cusum_stat >= self._cusum_h
        is_calm_window = r_spc <= self._ucl_warn

        if self._state == "NORMAL":
            self._calm_streak = 0
            if ewma_warn or ewma_crit or cusum_warn or cusum_crit:
                # Step through ELEVATED first so a single transient window never pages SURGE.
                self._state = "ELEVATED"
        elif self._state == "ELEVATED":
            if (ewma_crit or cusum_crit) and r_spc > (self._mu0 + self._cusum_slack_k * self._sigma0):
                self._state = "SURGE"
                self._calm_streak = 0
            elif is_calm_window:
                self._calm_streak += 1
                if self._calm_streak >= self._recovery_windows:
                    self._state = "NORMAL"
                    self._calm_streak = 0
                    self._cusum_stat = 0.0
                    self._ewma_rate = self._mu0
            else:
                self._calm_streak = 0
        else:  # SURGE
            if is_calm_window:
                self._calm_streak += 1
                if self._calm_streak >= self._recovery_windows:
                    self._state = "NORMAL"
                    self._calm_streak = 0
                    self._cusum_stat = 0.0
                    self._ewma_rate = self._mu0
            else:
                self._calm_streak = 0

        clean_sigs = {
            k: int(v)
            for k, v in (signature_counts or {}).items()
            if k in _SIG_ORDER and int(v) > 0
        }
        self._last_rate = r_t
        self._last_window_txns = w_txns
        self._last_window_fraud_txns = w_fraud
        self._last_window_fraud_chf = round(w_chf, 2)
        self._last_sig_counts = clean_sigs

        transitioned = self._state != prev_state
        periodic_due = (
            self._state != "NORMAL"
            and (
                self._last_emit_ts_ms is None
                or (ts_ms - self._last_emit_ts_ms) >= self._periodic_emit_ms
            )
        )
        if not (transitioned or periodic_due or force_emit):
            return None

        self._last_emit_ts_ms = ts_ms
        return self._build_event_locked(ts_ms)

    def _build_event_locked(self, ts_ms: int) -> FraudSurgeEvent:
        self._surge_seq += 1
        denom = self._mu0 if self._mu0 > 0.0 else self._default_baseline_rate
        rate_ratio = self._last_rate / max(denom, 1e-4)
        dom_sig = self._dominant_signature(self._last_sig_counts)
        return FraudSurgeEvent(
            surge_id=f"surge-{ts_ms}-{self._surge_seq:04d}",
            ts_ms=ts_ms,
            state=self._state,
            current_fraud_rate=round(self._last_rate, 6),
            baseline_fraud_rate=round(self._mu0, 6),
            rate_ratio=round(rate_ratio, 4),
            ewma_rate=round(min(1.0, max(0.0, self._ewma_rate)), 6),
            ucl_warn=round(self._ucl_warn, 6),
            ucl_crit=round(self._ucl_crit, 6),
            cusum_stat=round(self._cusum_stat, 6),
            cusum_threshold=round(self._cusum_h, 6),
            window_txns=self._last_window_txns,
            window_fraud_txns=self._last_window_fraud_txns,
            window_fraud_chf=self._last_window_fraud_chf,
            signature_counts=dict(self._last_sig_counts),
            dominant_signature=dom_sig,
        )

    def evaluate_window(
        self,
        *,
        ts_ms: int,
        window_txns: int,
        window_fraud_txns: int,
        window_fraud_chf: float = 0.0,
        signature_counts: Mapping[str, int] | None = None,
        force_emit: bool = False,
    ) -> FraudSurgeEvent | None:
        """Advance SPC state machine using aggregated window totals; emits on transition/periodic."""
        with self._lock:
            return self._step_spc_locked(
                ts_ms=ts_ms,
                window_txns=window_txns,
                window_fraud_txns=window_fraud_txns,
                window_fraud_chf=window_fraud_chf,
                signature_counts=signature_counts,
                force_emit=force_emit,
            )

    def record_batch(
        self,
        batch: FraudBatchResult | Sequence[TxnEvent],
        *,
        now_ms: int | None = None,
        force_emit: bool = False,
    ) -> FraudSurgeEvent | None:
        """Ingest scored events into rolling `window_s` buffer and evaluate macro fraud surge."""
        events = batch.events if isinstance(batch, FraudBatchResult) else tuple(batch)
        if now_ms is None:
            eff_now = max((ev.ts_ms for ev in events), default=int(time.time() * 1000))
        else:
            eff_now = int(now_ms)

        cutoff = eff_now - self._window_ms
        with self._lock:
            for ev in events:
                if ev.ts_ms < cutoff:
                    continue
                entry = _RollingFraudEntry(
                    ts_ms=ev.ts_ms,
                    is_fraud=ev.is_fraud_suspect,
                    fraud_chf=ev.amount_chf if ev.is_fraud_suspect else 0.0,
                    signatures=ev.fraud_signatures if ev.is_fraud_suspect else (),
                )
                self._rolling.append(entry)
                self._rolling_txns += 1
                if entry.is_fraud:
                    self._rolling_fraud_txns += 1
                    self._rolling_fraud_chf += entry.fraud_chf
                    for sig in entry.signatures:
                        self._rolling_sig_counts[sig] = self._rolling_sig_counts.get(sig, 0) + 1

            while self._rolling and self._rolling[0].ts_ms < cutoff:
                old = self._rolling.popleft()
                self._rolling_txns = max(0, self._rolling_txns - 1)
                if old.is_fraud:
                    self._rolling_fraud_txns = max(0, self._rolling_fraud_txns - 1)
                    self._rolling_fraud_chf = max(0.0, self._rolling_fraud_chf - old.fraud_chf)
                    for sig in old.signatures:
                        rem = self._rolling_sig_counts.get(sig, 0) - 1
                        if rem <= 0:
                            self._rolling_sig_counts.pop(sig, None)
                        else:
                            self._rolling_sig_counts[sig] = rem

            self._last_window_txns = self._rolling_txns
            self._last_window_fraud_txns = self._rolling_fraud_txns
            self._last_window_fraud_chf = round(self._rolling_fraud_chf, 2)
            self._last_rate = (
                self._rolling_fraud_txns / self._rolling_txns if self._rolling_txns > 0 else 0.0
            )
            self._last_sig_counts = dict(self._rolling_sig_counts)

            # Bulk batches (>= 4 events) step immediately; single-event live ticks gate on
            # min_window_txns + step_interval_ms so post-reset warmup noise never false-surges.
            step_clock = max((ev.ts_ms for ev in events), default=eff_now)
            is_bulk = len(events) >= 4
            step_due = is_bulk or (
                self._rolling_txns >= self._min_window_txns
                and (
                    self._last_step_ts_ms is None
                    or (step_clock - self._last_step_ts_ms) >= self._step_interval_ms
                )
            )
            if not (force_emit or step_due):
                return None

            prev_step = self._last_step_ts_ms
            self._last_step_ts_ms = step_clock
            if is_bulk:
                cusum_w = 1.0
            else:
                dt_ms = (step_clock - prev_step) if prev_step is not None else self._step_interval_ms
                cusum_w = min(1.0, max(0.0, dt_ms / 30_000.0))
            return self._step_spc_locked(
                ts_ms=eff_now,
                window_txns=self._rolling_txns,
                window_fraud_txns=self._rolling_fraud_txns,
                window_fraud_chf=self._rolling_fraud_chf,
                signature_counts=self._rolling_sig_counts,
                force_emit=force_emit,
                cusum_weight=cusum_w,
            )

    def current_status(self, ts_ms: int | None = None) -> FraudSurgeEvent:
        """Return a snapshot FraudSurgeEvent reflecting current SPC state without stepping."""
        eff_ts = int(time.time() * 1000) if ts_ms is None else int(ts_ms)
        with self._lock:
            return self._build_event_locked(eff_ts)

    def reset_to_normal(self, ts_ms: int | None = None) -> FraudSurgeEvent:
        """Clear active surge rolling window and EWMA/CUSUM state back to NORMAL."""
        eff_ts = int(time.time() * 1000) if ts_ms is None else int(ts_ms)
        with self._lock:
            self._rolling.clear()
            self._rolling_txns = 0
            self._rolling_fraud_txns = 0
            self._rolling_fraud_chf = 0.0
            self._rolling_sig_counts.clear()
            self._ewma_rate = self._mu0
            self._cusum_stat = 0.0
            self._state = "NORMAL"
            self._calm_streak = 0
            self._last_rate = 0.0
            self._last_window_txns = 0
            self._last_window_fraud_txns = 0
            self._last_window_fraud_chf = 0.0
            self._last_sig_counts = {}
            self._last_emit_ts_ms = eff_ts
            self._last_step_ts_ms = None
            return self._build_event_locked(eff_ts)


__all__ = [
    "ALLOWED_FRAUD_SIGNATURES",
    "CITY_COORDS",
    "DEFAULT_FRAUD_THRESHOLD",
    "DEFAULT_SIGNATURE_WEIGHTS",
    "MAX_PLAUSIBLE_TRAVEL_KMH",
    "FraudBatchResult",
    "FraudDetection",
    "FraudSignatureDetector",
    "FraudSurgeMonitor",
    "haversine_km",
]
