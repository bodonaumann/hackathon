"""Two-speed incremental live scorer (fast per-batch counters + slow portfolio refit)."""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from hackathon.contract.loader import DatasetBundle, DatasetDiagnostics, _compute_whale_fence
from hackathon.contract.schema import TXN_SEMANTIC_MAP
from hackathon.live_contracts import PortfolioSnapshotEvent, TxnEvent
from hackathon.model.classifier import (
    CUSTOMER_SEGMENTS,
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    CustomerClassifier,
)
from hackathon.store.protocol import REVERSAL_ROLES, SPEND_ROLES, EventStore, ts_to_cycle_ym

STRESS_PAYMENT_CLASSES: frozenset[str] = frozenset(
    {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}
)

# Canonical representative MCC per MCC group when TxnEvent.payload omits raw `mcc`.
_GROUP_DEFAULT_MCC: dict[str, str] = {
    "10": "5411",
    "20": "5812",
    "30": "5311",
    "31": "5944",
    "40": "5999",
    "50": "4511",
    "51": "7512",
    "60": "4111",
    "70": "6011",
    "80": "4814",
    "90": "5912",
    "95": "7832",
    "96": "7995",
}


@dataclass(slots=True)
class AccountLiveCounters:
    """Per-account live counters updated on fast path and enriched by slow portfolio refit."""

    account_id: str
    scenario: str = "baseline"
    current_cycle_ym: str = ""
    cycle_spend_chf: float = 0.0
    cycle_txn_count: int = 0
    stress_txn_count: int = 0
    fx_txn_count: int = 0
    reversal_chf: float = 0.0
    last_ts_ms: int = 0
    acute_stress_flag: bool = False
    current_segment: str | None = None
    payment_class: str | None = None
    spend_persona: str | None = None
    trajectory_class: str | None = None
    fixed_payment_code: str = "FULL"
    credit_limit_amt: float = 0.0
    had_low_risk_prior: bool = False
    hidden_risk_flag: bool = False
    top_drivers: str = ""
    active_risk_states: frozenset[str] = frozenset()

    def to_store_dict(self) -> dict[str, Any]:
        """Serialize to EventStore.upsert_account_states compatible dictionary."""
        return {
            "account_id": self.account_id,
            "updated_ts_ms": self.last_ts_ms,
            "scenario": self.scenario,
            "customer_segment": self.current_segment,
            "current_segment": self.current_segment,
            "payment_class": self.payment_class,
            "spend_persona": self.spend_persona,
            "trajectory_class": self.trajectory_class,
            "cycle_spend_chf": round(self.cycle_spend_chf, 2),
            "cycle_txn_count": self.cycle_txn_count,
            "stress_txn_count": self.stress_txn_count,
            "fx_txn_count": self.fx_txn_count,
            "reversal_chf": round(self.reversal_chf, 2),
            "last_ts_ms": self.last_ts_ms,
            "acute_stress_flag": self.acute_stress_flag,
            "fixed_payment_code": self.fixed_payment_code,
            "had_low_risk_prior": self.had_low_risk_prior,
            "hidden_risk_flag": self.hidden_risk_flag,
            "top_drivers": self.top_drivers,
        }


@dataclass(frozen=True, slots=True)
class FastScoreResult:
    """Result of sub-5ms fast-path batch scoring."""

    processed_events: int
    updated_accounts: tuple[str, ...]
    acute_stress_accounts: tuple[str, ...]
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class AccountTransition:
    """Per-account state transition detected during slow-path portfolio refit."""

    account_id: str
    ts_ms: int
    transition_type: str
    prev_segment: str | None
    curr_segment: str
    prev_payment_class: str | None
    curr_payment_class: str
    prev_trajectory_class: str | None
    curr_trajectory_class: str
    fixed_payment_code: str = "FULL"
    drivers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SlowRefitResult:
    """Result of debounced slow-path portfolio refit."""

    snapshot: PortfolioSnapshotEvent
    transitions: list[AccountTransition]
    refitted: bool = True
    account_states: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PortfolioStats:
    """Cached scale-invariant portfolio dispersion statistics for fast-path flagging."""

    account_count: int = 0
    median_stress_rate: float = 0.0
    robust_sd_stress_rate: float = 0.0
    median_reversal_ratio: float = 0.0
    robust_sd_reversal_ratio: float = 0.0


def compute_jsd(
    p_counts: Mapping[str, int | float],
    q_counts: Mapping[str, int | float],
    keys: Sequence[str] = CUSTOMER_SEGMENTS,
) -> float:
    """Compute base-2 Jensen-Shannon Divergence bounded in [0.0, 1.0]."""
    p_vals = [max(0.0, float(p_counts.get(k, 0.0))) for k in keys]
    q_vals = [max(0.0, float(q_counts.get(k, 0.0))) for k in keys]
    p_tot = sum(p_vals)
    q_tot = sum(q_vals)
    if p_tot <= 0.0 or q_tot <= 0.0:
        return 0.0

    jsd = 0.0
    for pv, qv in zip(p_vals, q_vals, strict=True):
        p = pv / p_tot
        q = qv / q_tot
        m = 0.5 * (p + q)
        if p > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            jsd += 0.5 * q * math.log2(q / m)
    return max(0.0, min(1.0, jsd))


def _normalize_dist(counts: Mapping[str, int | float], keys: Sequence[str]) -> dict[str, float]:
    vals = {k: max(0.0, float(counts.get(k, 0.0))) for k in keys}
    tot = sum(vals.values())
    if tot <= 0.0:
        return {k: 0.0 for k in keys}
    return {k: v / tot for k, v in vals.items()}


def _robust_median_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    med = float(statistics.median(values))
    devs = [abs(v - med) for v in values]
    mad = float(statistics.median(devs))
    return med, 1.4826 * mad


def _compute_portfolio_stats(accounts: Mapping[str, AccountLiveCounters]) -> _PortfolioStats:
    n = len(accounts)
    if n == 0:
        return _PortfolioStats()
    stress_rates: list[float] = []
    rev_ratios: list[float] = []
    for st in accounts.values():
        stress_rates.append(st.stress_txn_count / max(1, st.cycle_txn_count))
        denom = max(st.cycle_spend_chf, st.reversal_chf, 1e-9)
        rev_ratios.append(st.reversal_chf / denom if st.reversal_chf > 0.0 else 0.0)
    med_s, rsd_s = _robust_median_sd(stress_rates)
    med_r, rsd_r = _robust_median_sd(rev_ratios)
    return _PortfolioStats(
        account_count=n,
        median_stress_rate=med_s,
        robust_sd_stress_rate=rsd_s,
        median_reversal_ratio=med_r,
        robust_sd_reversal_ratio=rsd_r,
    )


def _is_acute_stress(st: AccountLiveCounters, stats: _PortfolioStats) -> bool:
    """Scale-invariant acute stress check against cached portfolio dispersion."""
    stress_rate = st.stress_txn_count / max(1, st.cycle_txn_count)
    rev_denom = max(st.cycle_spend_chf, st.reversal_chf, 1e-9)
    rev_ratio = st.reversal_chf / rev_denom if st.reversal_chf > 0.0 else 0.0
    util_ratio = st.cycle_spend_chf / st.credit_limit_amt if st.credit_limit_amt > 0.0 else 0.0

    if stats.account_count >= 5:
        if stats.robust_sd_stress_rate > 1e-6:
            stress_cutoff = stats.median_stress_rate + 3.0 * stats.robust_sd_stress_rate
            stress_hit = st.stress_txn_count >= 1 and stress_rate > stress_cutoff
        else:
            stress_hit = st.stress_txn_count >= 1 and stress_rate > (
                stats.median_stress_rate + 1e-9
            )
        rev_cutoff = max(0.25, stats.median_reversal_ratio + 3.0 * stats.robust_sd_reversal_ratio)
        rev_hit = st.reversal_chf > 0.0 and rev_ratio > rev_cutoff
        util_hit = util_ratio >= 0.90 and st.stress_txn_count >= 1
        return stress_hit or rev_hit or util_hit

    return (
        (st.stress_txn_count >= 1 and stress_rate >= 0.20)
        or st.stress_txn_count >= 2
        or (util_ratio >= 0.90 and st.stress_txn_count >= 1)
    )


def _resolve_event_semantic(ev: TxnEvent, mcc_clean: str) -> tuple[str, str]:
    """Normalize TxnEvent role and semantic to canonical hackathon.contract conventions."""
    role = "organic_spend" if ev.txn_role == "spend" else ev.txn_role
    payload_sem = str(ev.payload.get("txn_semantic", "")).strip()
    if payload_sem:
        return role, payload_sem

    code = str(ev.payload.get("txn_type_code", "")).strip()
    if code in TXN_SEMANTIC_MAP:
        return role, TXN_SEMANTIC_MAP[code]

    if role == "payment":
        return role, "payment"
    if role == "payment_reversal":
        return role, "payment_reversal"
    if role == "spend_reversal":
        return role, "spend_reversal"
    if role == "gaming_credit":
        return role, "gaming_credit"
    if role == "fee_interest":
        if "fee" in ev.event_type.lower():
            return role, "late_fee"
        return role, "debit_interest"
    if role == "organic_spend":
        if mcc_clean == "6011" or ev.mcc_group == "70":
            return role, "cash_advance"
        if mcc_clean == "7995" or ev.mcc_group == "96":
            return role, "gambling"
        return role, "retail"
    return role, "unknown"


def _build_bundle_from_events(events: Sequence[TxnEvent]) -> DatasetBundle:
    """Materialize a canonical in-memory DatasetBundle from a rolling TxnEvent window.

    Delegates all feature extraction & clustering to `hackathon.features.extract_features`
    and `hackathon.model.CustomerClassifier.fit_predict` with zero duplicated math.
    """
    acct_ids = sorted({ev.account_id for ev in events})
    mcc_pairs: dict[str, str] = {v: k for k, v in _GROUP_DEFAULT_MCC.items()}

    acct_meta: dict[str, dict[str, Any]] = {}
    txn_rows: list[dict[str, Any]] = []
    cycle_agg: dict[tuple[str, str], dict[str, Any]] = {}
    has_payment_txns = False

    for ev in events:
        aid = ev.account_id
        payload = ev.payload
        dt_utc = datetime.fromtimestamp(ev.ts_ms / 1000.0, tz=UTC)
        ts_naive = pd.Timestamp(dt_utc.replace(tzinfo=None))

        cycle_ym = str(payload.get("cycle_ym", "")).strip() or dt_utc.strftime("%Y-%m")
        stmt_id = f"{aid}:{cycle_ym}"

        raw_mcc = str(payload.get("mcc", "")).strip()
        if raw_mcc and raw_mcc != "UNKNOWN":
            mcc_clean = raw_mcc
        elif ev.mcc_group in _GROUP_DEFAULT_MCC:
            mcc_clean = _GROUP_DEFAULT_MCC[ev.mcc_group]
        elif ev.mcc_group and ev.mcc_group != "UNKNOWN":
            mcc_clean = f"MCC_{ev.mcc_group}"
        else:
            mcc_clean = "UNKNOWN"

        if mcc_clean != "UNKNOWN":
            mcc_pairs[mcc_clean] = ev.mcc_group

        role, sem = _resolve_event_semantic(ev, mcc_clean)
        if sem == "payment":
            has_payment_txns = True

        dc_raw = str(payload.get("debit_credit_code", "")).strip().upper()
        if dc_raw not in {"DEBT", "CRED"}:
            dc_raw = "CRED" if ev.signed_chf < 0.0 else "DEBT"

        post_curr = str(payload.get("posting_currency", "CHF")).strip().upper() or "CHF"
        txn_curr = str(payload.get("txn_currency", "")).strip().upper()
        if not txn_curr:
            txn_curr = "USD" if (ev.is_fx and ev.mcc_group in {"50", "51", "31"}) else (
                "EUR" if ev.is_fx else post_curr
            )
        m_ctry = str(payload.get("merchant_country", "")).strip().upper()
        if not m_ctry:
            m_ctry = "USA" if (ev.is_fx and ev.mcc_group in {"50", "51", "31"}) else (
                "DEU" if ev.is_fx else "CHE"
            )
        txn_time = str(payload.get("txn_time", "")).strip() or dt_utc.strftime("%H.%M.%S")

        txn_rows.append(
            {
                "transaction_id": ev.event_id,
                "account_id": aid,
                "statement_id": stmt_id,
                "txn_type_code": str(payload.get("txn_type_code", "")),
                "txn_role": role,
                "txn_semantic": sem,
                "mcc": "" if mcc_clean == "UNKNOWN" else mcc_clean,
                "mcc_clean": mcc_clean,
                "posting_amount": float(ev.amount_chf),
                "posting_amount_signed": float(ev.signed_chf),
                "debit_credit_code": dc_raw,
                "txn_currency": txn_curr,
                "posting_currency": post_curr,
                "merchant_country": m_ctry,
                "merchant_name": str(payload.get("merchant_name", "")),
                "merchant_id": str(payload.get("merchant_id", "")),
                "dcc_flag": str(payload.get("dcc_flag", "0")),
                "txn_time": txn_time,
                "txn_date_dt": ts_naive,
                "posting_date_dt": ts_naive,
            }
        )

        # Accumulate double-entry debits/credits per (account_id, cycle_ym)
        ckey = (aid, cycle_ym)
        crec = cycle_agg.get(ckey)
        if crec is None:
            crec = {
                "debits": 0.0,
                "credits": 0.0,
                "org_spend": 0.0,
                "max_dt": ts_naive,
                "has_stress": False,
                "has_late": False,
            }
            cycle_agg[ckey] = crec
        if dc_raw == "DEBT":
            crec["debits"] += float(ev.amount_chf)
        else:
            crec["credits"] += float(ev.amount_chf)
        if role == "organic_spend":
            crec["org_spend"] += float(ev.amount_chf)
        crec["max_dt"] = max(crec["max_dt"], ts_naive)
        if ev.is_stress or sem in {"debit_interest", "late_fee", "payment_reversal"}:
            crec["has_stress"] = True
        if sem in {"late_fee", "payment_reversal"}:
            crec["has_late"] = True

        # Track latest per-account metadata from payload
        meta = acct_meta.get(aid)
        if meta is None:
            meta = {
                "fixed_payment_code": "FULL",
                "credit_limit_amt": 0.0,
                "payment_history": "",
                "auto_status_code": "NORM",
                "segment_code": "PRIVATE",
                "card_status": "READY",
                "is_virtual": "0",
                "product": "CLASSIC",
                "last_ts": -1,
            }
            acct_meta[aid] = meta

        if ev.ts_ms >= meta["last_ts"]:
            meta["last_ts"] = ev.ts_ms
            for k in (
                "fixed_payment_code",
                "payment_history",
                "auto_status_code",
                "segment_code",
                "card_status",
                "is_virtual",
                "product",
            ):
                val = payload.get(k)
                if isinstance(val, str) and val.strip():
                    meta[k] = val.strip()
            lim = payload.get("credit_limit_amt")
            if isinstance(lim, (int, float)) and not isinstance(lim, bool) and math.isfinite(lim) and lim > 0:
                meta["credit_limit_amt"] = float(lim)

    txns_df = pd.DataFrame(txn_rows)
    org_mask = txns_df["txn_role"] == "organic_spend"
    fence = _compute_whale_fence(txns_df.loc[org_mask, "posting_amount"])
    is_whale = org_mask & (txns_df["posting_amount"] > fence) & (fence > 0.0)
    txns_df["is_whale_spike"] = is_whale
    txns_df["posting_amount_clean"] = txns_df["posting_amount"].where(~is_whale, fence)

    # Derive fallback scale-invariant credit limits for accounts without explicit limit metadata
    peak_spend_by_acct: dict[str, float] = {}
    for (aid, _ym), crec in cycle_agg.items():
        peak_spend_by_acct[aid] = max(peak_spend_by_acct.get(aid, 0.0), float(crec["org_spend"]))
    pos_peaks = [v for v in peak_spend_by_acct.values() if v > 0.0]
    med_peak = float(statistics.median(pos_peaks)) if pos_peaks else 1.0

    # Build chronological statements per account with exact accounting conservation
    stmt_rows: list[dict[str, Any]] = []
    acct_rows: list[dict[str, Any]] = []
    card_rows: list[dict[str, Any]] = []

    by_acct_cycles: dict[str, list[str]] = {}
    for aid, ym in cycle_agg:
        by_acct_cycles.setdefault(aid, []).append(ym)

    for aid in acct_ids:
        meta = acct_meta[aid]
        limit_chf = (
            float(meta["credit_limit_amt"])
            if meta["credit_limit_amt"] > 0.0
            else max(3.0 * peak_spend_by_acct.get(aid, 0.0), 3.0 * med_peak, 1.0)
        )
        cycles = sorted(by_acct_cycles.get(aid, []))
        open_bal = 0.0
        synth_hist: list[str] = []
        consec_late = 0

        for ym in cycles:
            crec = cycle_agg[(aid, ym)]
            debits = float(crec["debits"])
            credits = float(crec["credits"])
            if not has_payment_txns and open_bal > 0.0:
                implied_pay = (0.25 * open_bal) if crec["has_stress"] else open_bal
                credits += implied_pay
            close_bal = open_bal + debits - credits
            min_pay = max(0.0, 0.05 * max(0.0, close_bal))
            stmt_rows.append(
                {
                    "statement_id": f"{aid}:{ym}",
                    "account_id": aid,
                    "period_end_date_dt": crec["max_dt"],
                    "opening_balance_chf": open_bal,
                    "total_debits_chf": debits,
                    "total_credits_chf": credits,
                    "closing_balance_chf": close_bal,
                    "closing_min_payment_chf": min_pay,
                    "credit_limit_chf": limit_chf,
                }
            )
            if crec["has_late"]:
                consec_late = min(9, consec_late + 1)
                synth_hist.append(str(consec_late))
            else:
                consec_late = 0
                if open_bal <= 1e-6:
                    synth_hist.append("Z")
                elif credits >= 0.99 * open_bal:
                    synth_hist.append("B")
                elif credits > 0.0:
                    synth_hist.append("M")
                else:
                    synth_hist.append("N")
            open_bal = close_bal

        ph = meta["payment_history"] or "".join(reversed(synth_hist))
        acct_rows.append(
            {
                "account_id": aid,
                "credit_limit_amt": limit_chf,
                "current_balance_amt": max(0.0, open_bal),
                "current_balance_chf": max(0.0, open_bal),
                "auto_status_code": meta["auto_status_code"],
                "payment_history": ph,
                "fixed_payment_code": meta["fixed_payment_code"],
                "segment_code": meta["segment_code"],
            }
        )
        card_rows.append(
            {
                "account_id": aid,
                "card_status": meta["card_status"],
                "is_virtual": meta["is_virtual"],
                "product": meta["product"],
            }
        )

    stmts_df = pd.DataFrame(stmt_rows)
    if not stmts_df.empty:
        diff = (
            stmts_df["opening_balance_chf"]
            + stmts_df["total_debits_chf"]
            - stmts_df["total_credits_chf"]
            - stmts_df["closing_balance_chf"]
        ).abs()
        stmt_math_ok = float((diff <= 0.02).mean())
    else:
        stmt_math_ok = 1.0

    accounts_df = pd.DataFrame(acct_rows)
    cards_df = pd.DataFrame(card_rows)
    mc_df = pd.DataFrame(
        [{"mcc": m, "mcc_group": g} for m, g in sorted(mcc_pairs.items())]
    )

    n_txns = len(txns_df)
    n_org = int(org_mask.sum())
    fx_share = (
        float(
            (
                txns_df.loc[org_mask, "txn_currency"] != txns_df.loc[org_mask, "posting_currency"]
            ).mean()
        )
        if n_org > 0
        else 0.0
    )
    rev_rate = (
        float(txns_df["txn_role"].isin({"spend_reversal", "payment_reversal"}).mean())
        if n_txns > 0
        else 0.0
    )
    missing_mcc_rate = (
        float((txns_df.loc[org_mask, "mcc_clean"] == "UNKNOWN").mean()) if n_org > 0 else 0.0
    )
    unk_rate = float((txns_df["txn_role"] == "unknown").mean()) if n_txns > 0 else 0.0

    diagnostics = DatasetDiagnostics(
        row_counts={
            "accounts.csv": len(accounts_df),
            "cards.csv": len(cards_df),
            "account_statements.csv": len(stmts_df),
            "cleared_transactions.csv": n_txns,
        },
        statement_scale=1.0,
        balance_scale=1.0,
        statement_math_ok_rate=stmt_math_ok,
        missing_mcc_rate_organic=missing_mcc_rate,
        unknown_txn_type_rate=unk_rate,
        reversal_rate=rev_rate,
        whale_spike_count=int(is_whale.sum()),
        whale_fence_chf=round(fence, 2),
        out_of_cycle_txn_rate=0.0,
        fx_share_organic=fx_share,
    )

    return DatasetBundle(
        customers=pd.DataFrame(columns=["customer_id"]),
        accounts=accounts_df,
        cards=cards_df,
        statements=stmts_df,
        transactions=txns_df,
        merchant_categories=mc_df,
        txn_type_codes=pd.DataFrame(columns=["txn_type_code", "description", "type_group", "debit_credit_code"]),
        diagnostics=diagnostics,
    )


class TwoSpeedScorer:
    """Two-speed incremental scorer: sub-5ms fast counters + debounced slow CustomerClassifier refit.

    # ponytail: in-process rolling-window refit ceiling is ~25k accounts per node
    # (in-memory pandas + GMM BIC). Upgrade path above 25k accounts: move `refit_portfolio`
    # to a dedicated `classifier-worker` container querying a PostgreSQL read replica.
    """

    def __init__(
        self,
        *,
        debounce_s: float = 30.0,
        default_window_ms: int = 86_400_000,
        classifier: CustomerClassifier | None = None,
        baseline_segment_dist: Mapping[str, float] | None = None,
        seed: int = 2026,
    ) -> None:
        if debounce_s < 0.0 or not math.isfinite(debounce_s):
            raise ValueError(f"debounce_s must be finite and >= 0, got {debounce_s!r}")
        if default_window_ms <= 0:
            raise ValueError(f"default_window_ms must be > 0, got {default_window_ms!r}")
        self._debounce_s = float(debounce_s)
        self._default_window_ms = int(default_window_ms)
        self._classifier = classifier if classifier is not None else CustomerClassifier(seed=seed)

        self._state_lock = threading.RLock()
        self._refit_lock = threading.Lock()
        self._accounts: dict[str, AccountLiveCounters] = {}
        self._portfolio_stats = _PortfolioStats()
        self._stats_from_refit = False
        self._baseline_segment_dist: dict[str, float] | None = (
            _normalize_dist(baseline_segment_dist, CUSTOMER_SEGMENTS)
            if baseline_segment_dist is not None
            else None
        )
        self._last_refit_ts_ms: int | None = None
        self._snapshot_seq: int = 0
        self.baseline_jsd_samples: list[float] = []

    def set_baseline_distribution(self, counts_or_probs: Mapping[str, int | float]) -> None:
        """Set or replace the cached baseline reference segment distribution for JSD."""
        with self._state_lock:
            self._baseline_segment_dist = _normalize_dist(counts_or_probs, CUSTOMER_SEGMENTS)

    def score_batch(self, events: Sequence[TxnEvent]) -> FastScoreResult:
        """Fast path (< 5 ms): update live counters and flag acute stress without sklearn/refit."""
        t0 = time.perf_counter()
        if not events:
            return FastScoreResult(
                processed_events=0,
                updated_accounts=(),
                acute_stress_accounts=(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        touched: list[str] = []
        touched_seen: set[str] = set()

        with self._state_lock:
            for ev in events:
                aid = ev.account_id
                st = self._accounts.get(aid)
                if st is None:
                    st = AccountLiveCounters(account_id=aid, scenario=ev.scenario)
                    self._accounts[aid] = st

                ev_ym = ts_to_cycle_ym(ev.ts_ms)
                if st.current_cycle_ym and ev_ym > st.current_cycle_ym:
                    st.cycle_spend_chf = 0.0
                    st.cycle_txn_count = 0
                    st.stress_txn_count = 0
                    st.fx_txn_count = 0
                    st.reversal_chf = 0.0
                    st.current_cycle_ym = ev_ym
                elif not st.current_cycle_ym:
                    st.current_cycle_ym = ev_ym

                st.scenario = ev.scenario
                st.last_ts_ms = max(st.last_ts_ms, ev.ts_ms)
                st.cycle_txn_count += 1
                if ev.txn_role in SPEND_ROLES:
                    st.cycle_spend_chf += ev.amount_chf
                if ev.txn_role in REVERSAL_ROLES:
                    st.reversal_chf += ev.amount_chf
                if ev.is_fx:
                    st.fx_txn_count += 1
                if ev.is_stress:
                    st.stress_txn_count += 1

                fp = ev.payload.get("fixed_payment_code")
                if isinstance(fp, str) and fp.strip():
                    st.fixed_payment_code = fp.strip().upper()
                lim = ev.payload.get("credit_limit_amt")
                if (
                    isinstance(lim, (int, float))
                    and not isinstance(lim, bool)
                    and math.isfinite(lim)
                    and lim > 0
                ):
                    st.credit_limit_amt = float(lim)

                if aid not in touched_seen:
                    touched_seen.add(aid)
                    touched.append(aid)

            # Before the first slow refit, refresh lightweight stats from live counters
            if not self._stats_from_refit and (
                self._portfolio_stats.account_count == 0 or len(self._accounts) <= 2000
            ):
                self._portfolio_stats = _compute_portfolio_stats(self._accounts)

            stats = self._portfolio_stats
            acute_ids: list[str] = []
            for aid in touched:
                st = self._accounts[aid]
                st.acute_stress_flag = _is_acute_stress(st, stats)
                if st.acute_stress_flag:
                    acute_ids.append(aid)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FastScoreResult(
            processed_events=len(events),
            updated_accounts=tuple(touched),
            acute_stress_accounts=tuple(acute_ids),
            elapsed_ms=elapsed_ms,
        )

    def get_account_state(self, account_id: str) -> AccountLiveCounters | None:
        with self._state_lock:
            st = self._accounts.get(account_id)
            if st is None:
                return None
            return AccountLiveCounters(
                account_id=st.account_id,
                scenario=st.scenario,
                current_cycle_ym=st.current_cycle_ym,
                cycle_spend_chf=st.cycle_spend_chf,
                cycle_txn_count=st.cycle_txn_count,
                stress_txn_count=st.stress_txn_count,
                fx_txn_count=st.fx_txn_count,
                reversal_chf=st.reversal_chf,
                last_ts_ms=st.last_ts_ms,
                acute_stress_flag=st.acute_stress_flag,
                current_segment=st.current_segment,
                payment_class=st.payment_class,
                spend_persona=st.spend_persona,
                trajectory_class=st.trajectory_class,
                fixed_payment_code=st.fixed_payment_code,
                credit_limit_amt=st.credit_limit_amt,
                had_low_risk_prior=st.had_low_risk_prior,
                hidden_risk_flag=st.hidden_risk_flag,
                top_drivers=st.top_drivers,
                active_risk_states=st.active_risk_states,
            )

    def account_state_dicts(self) -> list[dict[str, Any]]:
        """Return EventStore-ready dicts for all tracked accounts."""
        with self._state_lock:
            return [st.to_store_dict() for st in self._accounts.values()]

    def sync_account_states(self, store: EventStore) -> int:
        """Persist current live account states to EventStore.upsert_account_states."""
        states = self.account_state_dicts()
        if states:
            store.upsert_account_states(states)
        return len(states)

    def refit_portfolio(
        self,
        store: EventStore,
        *,
        scenario: str,
        now_ms: int | None = None,
        window_ms: int | None = None,
        force: bool = False,
        persist: bool = True,
    ) -> SlowRefitResult | None:
        """Slow path: debounced rolling-window refit delegating to CustomerClassifier."""
        ts_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        win_ms = self._default_window_ms if window_ms is None else int(window_ms)
        if win_ms < 0:
            raise ValueError(f"window_ms must be >= 0, got {win_ms}")

        with self._refit_lock:
            if (
                not force
                and self._last_refit_ts_ms is not None
                and (ts_ms - self._last_refit_ts_ms) < int(self._debounce_s * 1000)
            ):
                return None

            from_ms = max(0, ts_ms - win_ms)
            watermark = store.current_watermark()
            events = store.fetch_events_window(from_ms, ts_ms)

            if not events:
                self._snapshot_seq += 1
                empty_seg = {seg: 0 for seg in CUSTOMER_SEGMENTS}
                empty_axes = {
                    "payment_class": {lbl: 0 for lbl in PAYMENT_CLASSES},
                    "spend_persona": {lbl: 0 for lbl in SPEND_PERSONAS},
                    "trajectory_class": {lbl: 0 for lbl in TRAJECTORY_CLASSES},
                }
                snap = PortfolioSnapshotEvent(
                    snapshot_id=f"snap-{ts_ms}-{watermark}-{self._snapshot_seq}",
                    seq_id=watermark,
                    ts_ms=ts_ms,
                    scenario=scenario,
                    window_txns=0,
                    segment_counts=empty_seg,
                    axis_counts=empty_axes,
                    jsd_vs_baseline=0.0,
                    statement_math_ok_rate=1.0,
                    hidden_risk_count=0,
                    emerging_stress_count=0,
                )
                self._last_refit_ts_ms = ts_ms
                if persist:
                    store.save_snapshot(snap)
                return SlowRefitResult(
                    snapshot=snap,
                    transitions=[],
                    refitted=True,
                    account_states={},
                )

            # Build canonical DatasetBundle and delegate 100% of ML/feature math to CustomerClassifier
            bundle = _build_bundle_from_events(events)
            cls_res = self._classifier.fit_predict(bundle)
            preds = cls_res.predictions
            ctx = cls_res.profile_context

            seg_vc = preds["customer_segment"].value_counts().to_dict()
            segment_counts = {seg: int(seg_vc.get(seg, 0)) for seg in CUSTOMER_SEGMENTS}

            pay_vc = preds["payment_class"].value_counts().to_dict()
            spend_vc = preds["spend_persona"].value_counts().to_dict()
            traj_vc = preds["trajectory_class"].value_counts().to_dict()
            axis_counts = {
                "payment_class": {lbl: int(pay_vc.get(lbl, 0)) for lbl in PAYMENT_CLASSES},
                "spend_persona": {lbl: int(spend_vc.get(lbl, 0)) for lbl in SPEND_PERSONAS},
                "trajectory_class": {lbl: int(traj_vc.get(lbl, 0)) for lbl in TRAJECTORY_CLASSES},
            }

            fp_series = (
                ctx["fixed_payment_code"].astype(str).str.strip().str.upper()
                if ctx is not None and "fixed_payment_code" in ctx.columns
                else pd.Series("FULL", index=preds.index)
            )
            fp_norm = fp_series.where(fp_series.isin({"FULL", "MINP"}), "FULL")
            hidden_risk_count = int(
                ((fp_norm == "FULL") & preds["payment_class"].isin(STRESS_PAYMENT_CLASSES)).sum()
            )
            emerging_stress_count = int((preds["trajectory_class"] == "EMERGING_STRESS").sum())

            transitions: list[AccountTransition] = []
            state_snapshots: dict[str, dict[str, Any]] = {}

            with self._state_lock:
                if self._baseline_segment_dist is None:
                    self._baseline_segment_dist = _normalize_dist(
                        segment_counts, CUSTOMER_SEGMENTS
                    )
                    jsd_val = 0.0
                else:
                    jsd_val = compute_jsd(
                        segment_counts, self._baseline_segment_dist, CUSTOMER_SEGMENTS
                    )

                if scenario == "baseline":
                    self.baseline_jsd_samples.append(jsd_val)
                    if len(self.baseline_jsd_samples) > 500:
                        self.baseline_jsd_samples = self.baseline_jsd_samples[-500:]

                for aid_raw, row in preds.iterrows():
                    aid = str(aid_raw)
                    st = self._accounts.get(aid)
                    if st is None:
                        st = AccountLiveCounters(
                            account_id=aid, scenario=scenario, last_ts_ms=ts_ms
                        )
                        self._accounts[aid] = st

                    prev_seg = st.current_segment
                    prev_pay = st.payment_class
                    prev_traj = st.trajectory_class
                    prev_risks = st.active_risk_states

                    curr_seg = str(row["customer_segment"])
                    curr_pay = str(row["payment_class"])
                    curr_spend = str(row["spend_persona"])
                    curr_traj = str(row["trajectory_class"])
                    top_drv_str = str(row["top_drivers"])
                    fp_code = str(fp_norm.loc[aid_raw])

                    if prev_pay == "TRANSACTOR" or (prev_pay is None and curr_pay == "TRANSACTOR"):
                        st.had_low_risk_prior = True

                    is_stressed_pay = curr_pay in STRESS_PAYMENT_CLASSES
                    curr_risks_set: set[str] = set()
                    if is_stressed_pay and (fp_code == "FULL" or st.had_low_risk_prior):
                        curr_risks_set.add("HIDDEN_RISK")
                    if curr_seg == "REVOLVER":
                        curr_risks_set.add("REVOLVER")
                    if curr_traj == "EMERGING_STRESS":
                        curr_risks_set.add("EMERGING_STRESS")
                    if curr_traj == "SILENT_ATTRITION":
                        curr_risks_set.add("SILENT_ATTRITION")

                    curr_risks = frozenset(curr_risks_set)
                    entered_risks = sorted(curr_risks - prev_risks)
                    drv_tuple = tuple(
                        p.strip() for p in top_drv_str.split("·") if p.strip()
                    ) or (f"payment={curr_pay}", f"trajectory={curr_traj}")

                    for t_type in entered_risks:
                        transitions.append(
                            AccountTransition(
                                account_id=aid,
                                ts_ms=ts_ms,
                                transition_type=t_type,
                                prev_segment=prev_seg,
                                curr_segment=curr_seg,
                                prev_payment_class=prev_pay,
                                curr_payment_class=curr_pay,
                                prev_trajectory_class=prev_traj,
                                curr_trajectory_class=curr_traj,
                                fixed_payment_code=fp_code,
                                drivers=drv_tuple,
                            )
                        )

                    st.scenario = scenario
                    st.last_ts_ms = max(st.last_ts_ms, ts_ms)
                    st.current_segment = curr_seg
                    st.payment_class = curr_pay
                    st.spend_persona = curr_spend
                    st.trajectory_class = curr_traj
                    st.fixed_payment_code = fp_code
                    st.hidden_risk_flag = "HIDDEN_RISK" in curr_risks
                    st.top_drivers = top_drv_str
                    st.active_risk_states = curr_risks
                    state_snapshots[aid] = st.to_store_dict()

                self._portfolio_stats = _compute_portfolio_stats(self._accounts)
                self._stats_from_refit = True

            self._snapshot_seq += 1
            snap = PortfolioSnapshotEvent(
                snapshot_id=f"snap-{ts_ms}-{watermark}-{self._snapshot_seq}",
                seq_id=watermark,
                ts_ms=ts_ms,
                scenario=scenario,
                window_txns=len(events),
                segment_counts=segment_counts,
                axis_counts=axis_counts,
                jsd_vs_baseline=float(np.clip(jsd_val, 0.0, 1.0)),
                statement_math_ok_rate=float(
                    np.clip(bundle.diagnostics.statement_math_ok_rate, 0.0, 1.0)
                ),
                hidden_risk_count=hidden_risk_count,
                emerging_stress_count=emerging_stress_count,
            )
            self._last_refit_ts_ms = ts_ms

            if persist:
                store.save_snapshot(snap)
                if state_snapshots:
                    store.upsert_account_states(list(state_snapshots.values()))

            return SlowRefitResult(
                snapshot=snap,
                transitions=transitions,
                refitted=True,
                account_states=state_snapshots,
            )
