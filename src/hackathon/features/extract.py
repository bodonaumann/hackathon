"""Shift-invariant behavioral, payment, channel/FX, and trajectory feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hackathon.contract.loader import DatasetBundle

FEATURE_BLOCKS: dict[str, tuple[str, ...]] = {
    "payment_discipline": (
        "full_pay_rate",
        "median_pay_ratio",
        "revolving_cycle_rate",
        "ph_min_pay_rate",
        "pay_to_min_pay_ratio",
        "missed_or_late_rate",
        "interest_cycle_rate",
        "late_fee_cycle_rate",
    ),
    "credit_stress": (
        "median_utilization",
        "max_utilization",
        "cash_advance_share",
        "gambling_share",
        "cash_or_gambling_cycle_rate",
        "dpd_max_depth",
        "delinq_status_flag",
        "blocked_card_rate",
    ),
    "spend_mix": (
        "spend_rank_pct",
        "spend_rel_log",
        "spend_to_limit_ratio",
        "ticket_rank_pct",
        "txn_freq_rank_pct",
        "active_cycle_rate",
        "mcc_groceries_dining_share",
        "mcc_travel_luxury_share",
        "mcc_ecom_subs_share",
        "mcc_business_share",
        "mcc_retail_ecom_share",
        "mcc_dining_grocery_share",
        "mcc_travel_only_share",
        "spend_stability",
        "mcc_entropy",
        "recurring_merchant_share",
        "business_hours_share",
    ),
    "channel_fx": (
        "fx_txn_share",
        "fx_travel_longhaul_share",
        "fx_neighbor_everyday_share",
        "dcc_txn_share",
        "twint_txn_share",
        "virtual_card_flag",
        "reversal_rate",
        "whale_spike_flag",
    ),
    "trajectory": (
        "spend_velocity_ratio",
        "freq_velocity_ratio",
        "spend_slope_norm",
        "pay_ratio_delta",
        "util_slope",
        "late_stress_onset",
    ),
}

# Strictly disjoint core MCC group buckets
GROCERIES_DINING_GROUPS: frozenset[str] = frozenset({"10", "20", "60"})
TRAVEL_LUXURY_GROUPS: frozenset[str] = frozenset({"50", "51", "31"})
ECOM_SUBS_GROUPS: frozenset[str] = frozenset({"40", "80"})
# Granular transaction-type MCC group buckets (Issue #2 customer segmentation)
RETAIL_ECOM_GROUPS: frozenset[str] = frozenset({"30", "40"})
DINING_GROCERY_GROUPS: frozenset[str] = frozenset({"10", "20"})
TRAVEL_ONLY_GROUPS: frozenset[str] = frozenset({"50", "51"})
# Business-oriented MCCs (strictly excludes groceries/dining groups 10 & 20)
BUSINESS_MCCS: frozenset[str] = frozenset({"4511", "7011", "7512", "5732", "4121", "4814"})
NEIGHBOR_COUNTRIES: frozenset[str] = frozenset({"DEU", "FRA", "ITA", "AUT"})

# Delinquency token -> billing-cycle delinquency depth (1..9; fallback bureau D/C);
# left-most token in payment_history = newest completed cycle:
#   B = opening balance paid in full
#   M = minimum (not full) balance paid
#   N = no payment required (other reason) -> NOT delinquent (depth 0)
#   Z = no payment required (account has zero balance) -> NOT delinquent (depth 0)
#   1..9 = delinquency level in number of billing cycles
_DPD_DEPTH: dict[str, int] = {
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "D": 4,
    "C": 5,
}
_PH_CANON_REQ: frozenset[str] = frozenset(_DPD_DEPTH) | {"B", "M"}

_PROFILE_CTX_COLS: tuple[str, ...] = (
    "fixed_payment_code",
    "segment_code",
    "product",
    "credit_limit_amt",
    "mean_cycle_spend_chf",
    "mean_cycle_txns",
)


@dataclass(frozen=True)
class FeatureFrame:
    features: pd.DataFrame
    blocks: dict[str, tuple[str, ...]]
    profile_context: pd.DataFrame


def _theil_sen_slope(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    i, j = np.triu_indices(n, k=1)
    slopes = (values[j] - values[i]) / (j - i)
    return float(np.median(slopes))


@dataclass(frozen=True, slots=True)
class _ParsedPaymentHistory:
    late_rate: float
    max_depth: float
    recent_6_max: int
    has_canon_req: bool
    has_legacy_zero: bool
    ph_full_rate: float
    ph_min_rate: float
    ph_med_pay: float
    n_req_cycles: int
    ph_pay_delta: float
    ph_stress_onset: float


def _parse_payment_history(ph_raw: str) -> _ParsedPaymentHistory:
    """Parse 24-month payment_history tokens (B, M, N, Z, 1..9; newest on left)."""
    s = "".join(ch for ch in str(ph_raw or "").strip().upper() if ch != " ")
    window = s.rstrip("Z")
    if window:
        weights = np.power(0.90, np.arange(len(window), dtype=float))
        depths = np.array([_DPD_DEPTH.get(ch, 0) for ch in window], dtype=int)
        late_rate = float(np.dot(weights, (depths > 0).astype(float)) / weights.sum())
        max_depth = float(depths.max())
    else:
        late_rate = 0.0
        max_depth = 0.0
    recent_6_max = int(max((_DPD_DEPTH.get(ch, 0) for ch in s[:6]), default=0))

    req = [ch for ch in s if ch in _PH_CANON_REQ]
    has_legacy_zero = ("0" in s) and not req
    if not req:
        return _ParsedPaymentHistory(
            late_rate=late_rate,
            max_depth=max_depth,
            recent_6_max=recent_6_max,
            has_canon_req=False,
            has_legacy_zero=has_legacy_zero,
            ph_full_rate=1.0,
            ph_min_rate=0.0,
            ph_med_pay=1.0,
            n_req_cycles=0,
            ph_pay_delta=0.0,
            ph_stress_onset=0.0,
        )

    n_req = len(req)
    ph_full_rate = sum(ch == "B" for ch in req) / n_req
    ph_min_rate = sum(ch == "M" for ch in req) / n_req
    chrono = list(reversed(req))
    pay_proxy = np.array(
        [1.0 if ch == "B" else (0.25 if ch == "M" else 0.0) for ch in chrono], dtype=float
    )
    stress_proxy = np.array(
        [
            0.0
            if ch == "B"
            else (0.40 if ch == "M" else min(1.5, 0.65 + 0.20 * (_DPD_DEPTH[ch] - 1)))
            for ch in chrono
        ],
        dtype=float,
    )
    ph_med_pay = float(np.median(pay_proxy))
    if n_req >= 2:
        half = n_req // 2
        ph_pay_delta = float(pay_proxy[half:].mean() - pay_proxy[:half].mean())
        ph_stress_onset = float(stress_proxy[half:].mean() - stress_proxy[:half].mean())
    else:
        ph_pay_delta = 0.0
        ph_stress_onset = 0.0

    return _ParsedPaymentHistory(
        late_rate=late_rate,
        max_depth=max_depth,
        recent_6_max=recent_6_max,
        has_canon_req=True,
        has_legacy_zero=False,
        ph_full_rate=float(ph_full_rate),
        ph_min_rate=float(ph_min_rate),
        ph_med_pay=ph_med_pay,
        n_req_cycles=n_req,
        ph_pay_delta=ph_pay_delta,
        ph_stress_onset=ph_stress_onset,
    )


def _vectorized_mcc_entropy(net_grp: pd.Series, acct_index: pd.Index) -> pd.Series:
    """Compute normalized Shannon entropy across known MCC groups per account."""
    if net_grp.empty:
        return pd.Series(0.0, index=acct_index, dtype=float)
    mg = net_grp.index.get_level_values(1)
    pos = net_grp[(mg != "UNKNOWN") & (net_grp > 0.0)]
    if pos.empty:
        return pd.Series(0.0, index=acct_index, dtype=float)
    tot = pos.groupby(level=0).transform("sum")
    cnt = pos.groupby(level=0).transform("count")
    p = pos / tot
    ent_sum = (-(p * np.log(p))).groupby(level=0).sum()
    k_per_acct = cnt.groupby(level=0).first()
    denom = np.log(k_per_acct.clip(lower=2).astype(float))
    norm_ent = (ent_sum / denom).where(k_per_acct > 1, 0.0)
    return norm_ent.reindex(acct_index, fill_value=0.0).astype(float)


def extract_features(bundle: DatasetBundle) -> FeatureFrame:
    """Extract strictly behavioral, scale-invariant per-account features (zero static leakage)."""
    ordered_cols = [c for cols in FEATURE_BLOCKS.values() for c in cols]
    accounts = bundle.accounts
    if accounts.empty:
        empty_idx = pd.Index([], name="account_id")
        return FeatureFrame(
            features=pd.DataFrame(columns=ordered_cols, index=empty_idx, dtype=float),
            blocks=FEATURE_BLOCKS,
            profile_context=pd.DataFrame(columns=list(_PROFILE_CTX_COLS), index=empty_idx),
        )

    acct_ids = list(accounts["account_id"])
    acct_idx = pd.Index(acct_ids, name="account_id")
    acct_lookup = accounts.set_index("account_id").reindex(acct_idx)

    stmts = bundle.statements.copy()
    txns = bundle.transactions.copy()
    cards = bundle.cards

    mcc_map = dict(
        zip(
            bundle.merchant_categories["mcc"],
            bundle.merchant_categories["mcc_group"],
            strict=False,
        )
    )
    txns["mcc_group"] = txns["mcc_clean"].map(mcc_map).fillna("UNKNOWN")

    # --- 1. Flat vectorized transaction & card pre-aggregations ---
    sem = txns["txn_semantic"].astype(str)
    role = txns["txn_role"].astype(str)

    # True payment amount per statement (net of payment_reversal); fallback only if payments absent globally
    has_payment_txns = bool((sem == "payment").any())
    if not stmts.empty:
        stmts = stmts.sort_values(
            ["account_id", "period_end_date_dt", "statement_id"], kind="mergesort"
        )
        if has_payment_txns:
            pay_by_stmt = (
                txns.loc[sem == "payment"].groupby("statement_id")["posting_amount"].sum()
            )
            pay_rev_by_stmt = (
                txns.loc[sem == "payment_reversal"].groupby("statement_id")["posting_amount"].sum()
            )
            stmts["net_pay_chf"] = np.maximum(
                0.0,
                stmts["statement_id"].map(pay_by_stmt).fillna(0.0).to_numpy(dtype=float)
                - stmts["statement_id"].map(pay_rev_by_stmt).fillna(0.0).to_numpy(dtype=float),
            )
        else:
            dc_u = txns["debit_credit_code"].astype(str).str.strip().str.upper()
            non_pay_cred = (dc_u == "CRED") & (sem != "payment")
            npc_by_stmt = (
                txns.loc[non_pay_cred].groupby("statement_id")["posting_amount"].sum()
            )
            stmts["net_pay_chf"] = np.maximum(
                0.0,
                stmts["total_credits_chf"].to_numpy(dtype=float)
                - stmts["statement_id"].map(npc_by_stmt).fillna(0.0).to_numpy(dtype=float),
            )

    org = txns[role == "organic_spend"]
    srev = txns[role == "spend_reversal"].copy()
    fence = float(bundle.diagnostics.whale_fence_chf)
    if fence > 0.0 and not srev.empty:
        srev["posting_amount_clean"] = np.minimum(
            srev["posting_amount_clean"].to_numpy(dtype=float), fence
        )

    # Cycle-level spend reversal netting (floored at 0 per cycle)
    if not stmts.empty:
        org_stmt = org.dropna(subset=["statement_id"])
        srev_stmt = srev.dropna(subset=["statement_id"])
        gross_cyc_amt = org_stmt.groupby("statement_id")["posting_amount_clean"].sum()
        gross_cyc_cnt = org_stmt.groupby("statement_id")["posting_amount_clean"].count()
        rev_cyc_amt = srev_stmt.groupby("statement_id")["posting_amount_clean"].sum()
        rev_cyc_cnt = srev_stmt.groupby("statement_id")["posting_amount_clean"].count()

        stmts["net_spend_chf"] = np.maximum(
            0.0,
            stmts["statement_id"].map(gross_cyc_amt).fillna(0.0).to_numpy(dtype=float)
            - stmts["statement_id"].map(rev_cyc_amt).fillna(0.0).to_numpy(dtype=float),
        )
        stmts["net_txn_cnt"] = np.maximum(
            0.0,
            stmts["statement_id"].map(gross_cyc_cnt).fillna(0.0).to_numpy(dtype=float)
            - stmts["statement_id"].map(rev_cyc_cnt).fillna(0.0).to_numpy(dtype=float),
        )
        # Per-cycle stress intensity so escalating from revolving -> late_fee/cash in H2 is captured
        int_stmts = set(txns.loc[sem == "debit_interest", "statement_id"].dropna())
        fee_stmts = set(txns.loc[sem == "late_fee", "statement_id"].dropna())
        cg_stmts = set(
            txns.loc[
                sem.isin({"cash_advance", "gambling"}) | txns["mcc_clean"].isin({"6011", "7995"}),
                "statement_id",
            ].dropna()
        )
        prev_stmts = set(txns.loc[sem == "payment_reversal", "statement_id"].dropna())
        stmts["is_stress_cycle"] = np.minimum(
            1.5,
            0.40 * stmts["statement_id"].isin(int_stmts).astype(float)
            + 0.65 * stmts["statement_id"].isin(fee_stmts).astype(float)
            + 0.55 * stmts["statement_id"].isin(cg_stmts).astype(float)
            + 0.65 * stmts["statement_id"].isin(prev_stmts).astype(float),
        )

    # Unaligned organic spend netted against unaligned spend reversals (floored at 0)
    un_org = org[org["statement_id"].isna()]
    un_rev = srev[srev["statement_id"].isna()]
    unaligned_net_amt = (
        un_org.groupby("account_id")["posting_amount_clean"]
        .sum()
        .sub(un_rev.groupby("account_id")["posting_amount_clean"].sum(), fill_value=0.0)
        .clip(lower=0.0)
        .reindex(acct_idx, fill_value=0.0)
    )
    unaligned_net_cnt = (
        un_org.groupby("account_id")["posting_amount_clean"]
        .count()
        .sub(un_rev.groupby("account_id")["posting_amount_clean"].count(), fill_value=0.0)
        .clip(lower=0.0)
        .reindex(acct_idx, fill_value=0.0)
    )

    # MCC-group spend reversal netting (floored at 0 per (account_id, mcc_group))
    gross_grp = org.groupby(["account_id", "mcc_group"])["posting_amount_clean"].sum()
    rev_grp = srev.groupby(["account_id", "mcc_group"])["posting_amount_clean"].sum()
    net_grp = gross_grp.sub(rev_grp, fill_value=0.0).clip(lower=0.0)
    tot_net_grp_amt = net_grp.groupby(level=0).sum().reindex(acct_idx, fill_value=0.0)
    denom_grp = tot_net_grp_amt.clip(lower=1e-6)

    def _grp_share(groups: frozenset[str]) -> pd.Series:
        if net_grp.empty:
            return pd.Series(0.0, index=acct_idx, dtype=float)
        sub = net_grp[net_grp.index.get_level_values(1).isin(groups)]
        return (sub.groupby(level=0).sum().reindex(acct_idx, fill_value=0.0) / denom_grp).clip(
            0.0, 1.0
        )

    groc_din_s = _grp_share(GROCERIES_DINING_GROUPS)
    trav_lux_s = _grp_share(TRAVEL_LUXURY_GROUPS)
    ecom_sub_s = _grp_share(ECOM_SUBS_GROUPS)
    retail_ecom_s = _grp_share(RETAIL_ECOM_GROUPS)
    dining_groc_s = _grp_share(DINING_GROCERY_GROUPS)
    travel_only_s = _grp_share(TRAVEL_ONLY_GROUPS)
    mcc_ent_s = _vectorized_mcc_entropy(net_grp, acct_idx)

    # Cash, gambling, and business shares (reversal-netted & bounded in [0, 1])
    org_sem = org["txn_semantic"].astype(str)
    cash_mask_org = (org_sem == "cash_advance") | (org["mcc_clean"] == "6011")
    gamb_mask_org = (org_sem == "gambling") | (org["mcc_clean"] == "7995")
    biz_mask_org = org["mcc_clean"].isin(BUSINESS_MCCS)

    cash_net = (
        org.loc[cash_mask_org]
        .groupby("account_id")["posting_amount_clean"]
        .sum()
        .sub(
            srev.loc[srev["mcc_clean"] == "6011"]
            .groupby("account_id")["posting_amount_clean"]
            .sum(),
            fill_value=0.0,
        )
        .clip(lower=0.0)
        .reindex(acct_idx, fill_value=0.0)
    )
    gamb_net = (
        org.loc[gamb_mask_org]
        .groupby("account_id")["posting_amount_clean"]
        .sum()
        .sub(
            srev.loc[srev["mcc_clean"] == "7995"]
            .groupby("account_id")["posting_amount_clean"]
            .sum(),
            fill_value=0.0,
        )
        .clip(lower=0.0)
        .reindex(acct_idx, fill_value=0.0)
    )
    biz_net = (
        org.loc[biz_mask_org]
        .groupby("account_id")["posting_amount_clean"]
        .sum()
        .sub(
            srev.loc[srev["mcc_clean"].isin(BUSINESS_MCCS)]
            .groupby("account_id")["posting_amount_clean"]
            .sum(),
            fill_value=0.0,
        )
        .clip(lower=0.0)
        .reindex(acct_idx, fill_value=0.0)
    )
    cash_share_s = (cash_net / denom_grp).clip(0.0, 1.0)
    gamb_share_s = (gamb_net / denom_grp).clip(0.0, 1.0)
    biz_share_s = (biz_net / denom_grp).clip(0.0, 1.0)

    # Cycle counts for interest, late fees, cash/gambling, and reversal counts
    int_cyc_s = (
        txns.loc[sem == "debit_interest"]
        .dropna(subset=["statement_id"])
        .groupby("account_id")["statement_id"]
        .nunique()
        .reindex(acct_idx, fill_value=0)
    )
    fee_cyc_s = (
        txns.loc[sem == "late_fee"]
        .dropna(subset=["statement_id"])
        .groupby("account_id")["statement_id"]
        .nunique()
        .reindex(acct_idx, fill_value=0)
    )
    cg_cyc_s = (
        org.loc[cash_mask_org | gamb_mask_org]
        .dropna(subset=["statement_id"])
        .groupby("account_id")["statement_id"]
        .nunique()
        .reindex(acct_idx, fill_value=0)
    )
    pay_rev_cnt_s = (
        txns.loc[sem == "payment_reversal"].groupby("account_id").size().reindex(acct_idx, fill_value=0)
    )
    spend_rev_cnt_s = srev.groupby("account_id").size().reindex(acct_idx, fill_value=0)

    # Channel, FX split, timestamps, recurring merchants, ticket median (flat vectorized on org)
    org_cnt_s = org.groupby("account_id").size().reindex(acct_idx, fill_value=0)
    org_denom_cnt = org_cnt_s.clip(lower=1).astype(float)

    if not org.empty:
        txn_curr_u = org["txn_currency"].astype(str).str.strip().str.upper()
        post_curr_u = org["posting_currency"].astype(str).str.strip().str.upper()
        is_fx = (txn_curr_u != "") & (post_curr_u != "") & (txn_curr_u != post_curr_u)
        m_ctry = org["merchant_country"].astype(str).str.strip().str.upper()
        is_trav_lux = org["mcc_group"].isin(TRAVEL_LUXURY_GROUPS)
        is_neigh = m_ctry.isin(NEIGHBOR_COUNTRIES)
        is_fx_longhaul = is_fx & ((~m_ctry.isin(NEIGHBOR_COUNTRIES | {"CHE", ""})) | is_trav_lux)
        is_fx_neighbor = is_fx & is_neigh & (~is_trav_lux)
        is_dcc = org["dcc_flag"].astype(str).str.strip() == "1"
        is_twint = org_sem == "twint"
        is_whale = org["is_whale_spike"].astype(bool)

        fx_share_s = (
            is_fx.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0) / org_denom_cnt
        ).where(org_cnt_s > 0, 0.0)
        fx_long_s = (
            is_fx_longhaul.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0)
            / org_denom_cnt
        ).where(org_cnt_s > 0, 0.0)
        fx_neigh_s = (
            is_fx_neighbor.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0)
            / org_denom_cnt
        ).where(org_cnt_s > 0, 0.0)
        dcc_share_s = (
            is_dcc.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0) / org_denom_cnt
        ).where(org_cnt_s > 0, 0.0)
        twint_share_s = (
            is_twint.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0)
            / org_denom_cnt
        ).where(org_cnt_s > 0, 0.0)
        whale_flag_s = (
            is_whale.groupby(org["account_id"]).any().reindex(acct_idx, fill_value=False).astype(float)
        )

        # Business-hours share (Mon-Fri 08:00-18:00 when txn_time valid & non-midnight)
        t_str = org["txn_time"].astype(str).str.strip()
        valid_t = (t_str != "") & (t_str != "00.00.00") & org["txn_date_dt"].notna()
        hrs = pd.to_numeric(t_str.where(valid_t, "").str.slice(0, 2), errors="coerce")
        is_biz_hr = valid_t & (org["txn_date_dt"].dt.day_of_week < 5) & (hrs >= 8) & (hrs < 18)
        bh_num = is_biz_hr.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0)
        bh_den = valid_t.groupby(org["account_id"]).sum().reindex(acct_idx, fill_value=0.0)
        biz_hours_s = (bh_num / bh_den.replace(0.0, np.nan)).fillna(0.0)

        # Recurring merchant share (organic spend at merchants seen in >=2 distinct billing cycles)
        m_name = org["merchant_name"].astype(str).str.strip()
        m_id = org["merchant_id"].astype(str).str.strip()
        m_key = m_name.where(m_name != "", m_id)
        has_mk = (m_key != "") & org["statement_id"].notna()
        if has_mk.any():
            org_mk = org.loc[has_mk, ["account_id", "statement_id", "posting_amount_clean"]].assign(
                _mk=m_key[has_mk]
            )
            mk_cyc_cnt = org_mk.groupby(["account_id", "_mk"])["statement_id"].transform("nunique")
            rec_amt = (
                org_mk.loc[mk_cyc_cnt >= 2]
                .groupby("account_id")["posting_amount_clean"]
                .sum()
                .reindex(acct_idx, fill_value=0.0)
            )
            gross_org_tot = (
                org.groupby("account_id")["posting_amount_clean"]
                .sum()
                .reindex(acct_idx, fill_value=0.0)
                .clip(lower=1e-6)
            )
            recurring_s = (rec_amt / gross_org_tot).clip(0.0, 1.0)
        else:
            recurring_s = pd.Series(0.0, index=acct_idx, dtype=float)

        raw_ticket_s = (
            org.groupby("account_id")["posting_amount_clean"]
            .median()
            .reindex(acct_idx, fill_value=0.0)
        )
    else:
        fx_share_s = pd.Series(0.0, index=acct_idx, dtype=float)
        fx_long_s = pd.Series(0.0, index=acct_idx, dtype=float)
        fx_neigh_s = pd.Series(0.0, index=acct_idx, dtype=float)
        dcc_share_s = pd.Series(0.0, index=acct_idx, dtype=float)
        twint_share_s = pd.Series(0.0, index=acct_idx, dtype=float)
        whale_flag_s = pd.Series(0.0, index=acct_idx, dtype=float)
        biz_hours_s = pd.Series(0.0, index=acct_idx, dtype=float)
        recurring_s = pd.Series(0.0, index=acct_idx, dtype=float)
        raw_ticket_s = pd.Series(0.0, index=acct_idx, dtype=float)

    reversal_rate_s = (
        (spend_rev_cnt_s / org_denom_cnt).clip(0.0, 1.0).where(org_cnt_s > 0, 0.0)
    )

    # Card behavioral flags (pure channel/status, zero static product/segment leakage)
    if not cards.empty:
        card_status_u = cards["card_status"].astype(str).str.strip().str.upper()
        active_cards = cards[card_status_u == "READY"]
        virtual_s = (
            (active_cards["is_virtual"].astype(str).str.strip() == "1")
            .groupby(active_cards["account_id"])
            .any()
            .astype(float)
            .reindex(acct_idx, fill_value=0.0)
            if not active_cards.empty
            else pd.Series(0.0, index=acct_idx, dtype=float)
        )
        blocked_s = (
            (card_status_u == "BLOCKED")
            .astype(float)
            .groupby(cards["account_id"])
            .mean()
            .reindex(acct_idx, fill_value=0.0)
        )
    else:
        virtual_s = pd.Series(0.0, index=acct_idx, dtype=float)
        blocked_s = pd.Series(0.0, index=acct_idx, dtype=float)

    # --- 2. Compact numpy slice pass over sorted statements per account ---
    n_accts = len(acct_ids)
    stmt_slices: dict[str, tuple[int, int]] = {}
    if not stmts.empty:
        s_aids = stmts["account_id"].to_numpy()
        s_ob = stmts["opening_balance_chf"].to_numpy(dtype=float)
        s_cb = stmts["closing_balance_chf"].to_numpy(dtype=float)
        s_lim = np.maximum(stmts["credit_limit_chf"].to_numpy(dtype=float), 1e-6)
        s_minp = stmts["closing_min_payment_chf"].to_numpy(dtype=float)
        s_pay = stmts["net_pay_chf"].to_numpy(dtype=float)
        s_sp = stmts["net_spend_chf"].to_numpy(dtype=float)
        s_cnt = stmts["net_txn_cnt"].to_numpy(dtype=float)
        s_str = stmts["is_stress_cycle"].to_numpy(dtype=float)

        change_pts = np.flatnonzero(s_aids[1:] != s_aids[:-1]) + 1
        starts = np.concatenate(([0], change_pts))
        ends = np.concatenate((change_pts, [len(s_aids)]))
        for st_i, en_i in zip(starts, ends, strict=True):
            stmt_slices[str(s_aids[st_i])] = (int(st_i), int(en_i))
    else:
        s_ob = s_cb = s_lim = s_minp = s_pay = s_sp = s_cnt = s_str = np.empty(0, dtype=float)

    full_pay_arr = np.ones(n_accts, dtype=float)
    med_pay_arr = np.ones(n_accts, dtype=float)
    revolve_arr = np.zeros(n_accts, dtype=float)
    has_billed_arr = np.zeros(n_accts, dtype=bool)
    has_multi_stmt_arr = np.zeros(n_accts, dtype=bool)
    pay_minp_arr = np.ones(n_accts, dtype=float)
    med_util_arr = np.zeros(n_accts, dtype=float)
    max_util_arr = np.zeros(n_accts, dtype=float)
    act_cyc_arr = np.zeros(n_accts, dtype=float)
    sp_vel_arr = np.zeros(n_accts, dtype=float)
    fr_vel_arr = np.zeros(n_accts, dtype=float)
    sp_slp_arr = np.zeros(n_accts, dtype=float)
    pay_del_arr = np.zeros(n_accts, dtype=float)
    util_slp_arr = np.zeros(n_accts, dtype=float)
    stress_on_arr = np.zeros(n_accts, dtype=float)
    n_cycles_arr = np.ones(n_accts, dtype=float)
    cyc_spend_arr = np.zeros(n_accts, dtype=float)
    cyc_freq_arr = np.zeros(n_accts, dtype=float)
    spend_stab_arr = np.zeros(n_accts, dtype=float)

    un_amt_arr = unaligned_net_amt.to_numpy(dtype=float)
    un_cnt_arr = unaligned_net_cnt.to_numpy(dtype=float)

    for idx_i, aid in enumerate(acct_ids):
        sl = stmt_slices.get(aid)
        if sl is None:
            cyc_spend_arr[idx_i] = un_amt_arr[idx_i]
            cyc_freq_arr[idx_i] = un_cnt_arr[idx_i]
            continue

        lo, hi = sl
        n_cycles = hi - lo
        n_cycles_arr[idx_i] = float(max(1, n_cycles))

        ob = s_ob[lo:hi]
        cb = s_cb[lo:hi]
        lim = s_lim[lo:hi]
        minp = s_minp[lo:hi]
        net_pay = s_pay[lo:hi]
        cyc_sp = s_sp[lo:hi]
        cyc_cnt = s_cnt[lo:hi]
        cyc_str = s_str[lo:hi]

        billed_mask = ob > (0.001 * lim)
        pay_ratios = np.where(billed_mask, np.clip(net_pay / np.maximum(ob, 1e-6), 0.0, 1.2), 1.0)
        billed_ratios = pay_ratios[billed_mask]

        if len(billed_ratios) > 0:
            has_billed_arr[idx_i] = True
            full_pay_arr[idx_i] = float((billed_ratios >= 0.99).mean())
            med_pay_arr[idx_i] = float(np.median(billed_ratios))
            revolve_arr[idx_i] = float((billed_ratios < 0.95).mean())

        # Pay-to-minimum-payment coverage ratio (clipped to [0, 1] -> zero FULL/MINP contract leak)
        if n_cycles >= 2:
            prev_minp = minp[:-1]
            curr_pay = net_pay[1:]
            pm_mask = billed_mask[1:] & (prev_minp > (0.001 * lim[1:]))
            if pm_mask.any():
                pay_minp_arr[idx_i] = float(
                    np.median(np.clip(curr_pay[pm_mask] / prev_minp[pm_mask], 0.0, 1.0))
                )

        utils = np.clip(cb / lim, 0.0, 2.0)
        med_util_arr[idx_i] = float(np.median(utils))
        max_util_arr[idx_i] = float(np.quantile(utils, 0.95))

        tot_net_spend = float(cyc_sp.sum()) + un_amt_arr[idx_i]
        tot_net_cnt = float(cyc_cnt.sum()) + un_cnt_arr[idx_i]
        cyc_spend_arr[idx_i] = tot_net_spend / n_cycles
        cyc_freq_arr[idx_i] = tot_net_cnt / n_cycles
        act_cyc_arr[idx_i] = float((cyc_cnt > 0).mean())

        # Guard n_cycles < 2: all trajectory deltas stay 0.0 (no empty-slice NaN)
        if n_cycles >= 2:
            has_multi_stmt_arr[idx_i] = True
            half = n_cycles // 2
            shrink = min(1.0, max(0.0, float(n_cycles - 2)) / 8.0)

            h1_b = billed_mask[:half]
            h2_b = billed_mask[half:]
            if h1_b.any() and h2_b.any():
                pay_del_arr[idx_i] = float(pay_ratios[half:][h2_b].mean() - pay_ratios[:half][h1_b].mean())
            else:
                pay_del_arr[idx_i] = 0.0

            util_slp_arr[idx_i] = float(utils[half:].mean() - utils[:half].mean())
            stress_on_arr[idx_i] = float(cyc_str[half:].mean() - cyc_str[:half].mean())

            h1_sp = float(cyc_sp[:half].mean())
            h2_sp = float(cyc_sp[half:].mean())
            if (h1_sp + h2_sp) > 1e-9:
                eps_sp = max(1e-6, 0.05 * (h1_sp + h2_sp))
                sp_vel_arr[idx_i] = float(np.log((h2_sp + eps_sp) / (h1_sp + eps_sp))) * shrink

            h1_cnt = float(cyc_cnt[:half].mean())
            h2_cnt = float(cyc_cnt[half:].mean())
            if (h1_cnt + h2_cnt) > 1e-9:
                eps_cnt = max(0.5, 0.05 * (h1_cnt + h2_cnt))
                fr_vel_arr[idx_i] = float(np.log((h2_cnt + eps_cnt) / (h1_cnt + eps_cnt))) * shrink

            mean_sp = float(cyc_sp.mean())
            if mean_sp > 1e-6:
                sp_slp_arr[idx_i] = _theil_sen_slope(cyc_sp / mean_sp) * float(n_cycles - 1) * shrink
                cv_sp = float(np.std(cyc_sp)) / mean_sp
                spend_stab_arr[idx_i] = 1.0 / (1.0 + cv_sp)

    # --- 3. Payment history (B/M/N/Z/1..9) discipline, DPD severity & fallback ---
    late_rate_arr = np.zeros(n_accts, dtype=float)
    dpd_depth_arr = np.zeros(n_accts, dtype=float)
    delinq_flag_arr = np.zeros(n_accts, dtype=float)
    ph_min_pay_arr = np.zeros(n_accts, dtype=float)
    pay_rev_arr = pay_rev_cnt_s.to_numpy(dtype=float)
    auto_status_vals = acct_lookup["auto_status_code"].astype(str).str.strip().str.upper().to_numpy()
    ph_vals = acct_lookup["payment_history"].to_numpy()

    for idx_i in range(n_accts):
        ph_info = _parse_payment_history(ph_vals[idx_i])
        lr = ph_info.late_rate
        if pay_rev_arr[idx_i] > 0:
            denom_cyc = max(n_cycles_arr[idx_i], float(max(1, ph_info.n_req_cycles)))
            lr = min(1.0, lr + pay_rev_arr[idx_i] / denom_cyc)
        late_rate_arr[idx_i] = lr
        dpd_depth_arr[idx_i] = ph_info.max_depth
        delinq_flag_arr[idx_i] = (
            1.0
            if (auto_status_vals[idx_i] == "DQPD" or lr >= 0.35 or ph_info.recent_6_max >= 2)
            else 0.0
        )

        if ph_info.has_canon_req:
            ph_min_pay_arr[idx_i] = ph_info.ph_min_rate
            if not has_billed_arr[idx_i]:
                full_pay_arr[idx_i] = ph_info.ph_full_rate
                med_pay_arr[idx_i] = ph_info.ph_med_pay
                revolve_arr[idx_i] = 1.0 - ph_info.ph_full_rate
                pay_minp_arr[idx_i] = 1.0 if ph_info.max_depth == 0.0 else max(0.0, 1.0 - lr)
            if not has_multi_stmt_arr[idx_i] and ph_info.n_req_cycles >= 2:
                pay_del_arr[idx_i] = ph_info.ph_pay_delta
                stress_on_arr[idx_i] = ph_info.ph_stress_onset
        elif ph_info.has_legacy_zero:
            ph_min_pay_arr[idx_i] = max(0.0, revolve_arr[idx_i] - lr)
        else:
            ph_min_pay_arr[idx_i] = 0.0

    # --- 4. Scale-invariant relative spend & rank features ---
    raw_cycle_spend_s = pd.Series(cyc_spend_arr, index=acct_idx, dtype=float)
    raw_txn_freq_s = pd.Series(cyc_freq_arr, index=acct_idx, dtype=float)
    raw_ticket_clean_s = raw_ticket_s.where(raw_cycle_spend_s > 1e-9, 0.0)

    pos_spend = cyc_spend_arr[cyc_spend_arr > 1e-6]
    med_active_spend = float(np.median(pos_spend)) if len(pos_spend) > 0 else 1.0
    eps_rel = 0.05 * med_active_spend
    spend_rel_log_arr = np.log((cyc_spend_arr + eps_rel) / med_active_spend)

    credit_limits = np.maximum(
        acct_lookup["credit_limit_amt"].fillna(0.0).to_numpy(dtype=float), 1e-6
    )
    spend_to_limit_arr = np.clip(cyc_spend_arr / credit_limits, 0.0, 2.0)

    interest_rate_arr = np.minimum(1.0, int_cyc_s.to_numpy(dtype=float) / n_cycles_arr)
    late_fee_rate_arr = np.minimum(1.0, fee_cyc_s.to_numpy(dtype=float) / n_cycles_arr)
    cg_rate_arr = np.minimum(1.0, cg_cyc_s.to_numpy(dtype=float) / n_cycles_arr)

    feat_df = pd.DataFrame(
        {
            "full_pay_rate": full_pay_arr,
            "median_pay_ratio": med_pay_arr,
            "revolving_cycle_rate": revolve_arr,
            "ph_min_pay_rate": ph_min_pay_arr,
            "pay_to_min_pay_ratio": pay_minp_arr,
            "missed_or_late_rate": late_rate_arr,
            "interest_cycle_rate": interest_rate_arr,
            "late_fee_cycle_rate": late_fee_rate_arr,
            "median_utilization": med_util_arr,
            "max_utilization": max_util_arr,
            "cash_advance_share": cash_share_s.to_numpy(dtype=float),
            "gambling_share": gamb_share_s.to_numpy(dtype=float),
            "cash_or_gambling_cycle_rate": cg_rate_arr,
            "dpd_max_depth": dpd_depth_arr,
            "delinq_status_flag": delinq_flag_arr,
            "blocked_card_rate": blocked_s.to_numpy(dtype=float),
            "spend_rank_pct": raw_cycle_spend_s.rank(pct=True).to_numpy(dtype=float),
            "spend_rel_log": spend_rel_log_arr,
            "spend_to_limit_ratio": spend_to_limit_arr,
            "ticket_rank_pct": raw_ticket_clean_s.rank(pct=True).to_numpy(dtype=float),
            "txn_freq_rank_pct": raw_txn_freq_s.rank(pct=True).to_numpy(dtype=float),
            "active_cycle_rate": act_cyc_arr,
            "mcc_groceries_dining_share": groc_din_s.to_numpy(dtype=float),
            "mcc_travel_luxury_share": trav_lux_s.to_numpy(dtype=float),
            "mcc_ecom_subs_share": ecom_sub_s.to_numpy(dtype=float),
            "mcc_business_share": biz_share_s.to_numpy(dtype=float),
            "mcc_retail_ecom_share": retail_ecom_s.to_numpy(dtype=float),
            "mcc_dining_grocery_share": dining_groc_s.to_numpy(dtype=float),
            "mcc_travel_only_share": travel_only_s.to_numpy(dtype=float),
            "spend_stability": spend_stab_arr,
            "mcc_entropy": mcc_ent_s.to_numpy(dtype=float),
            "recurring_merchant_share": recurring_s.to_numpy(dtype=float),
            "business_hours_share": biz_hours_s.to_numpy(dtype=float),
            "fx_txn_share": fx_share_s.to_numpy(dtype=float),
            "fx_travel_longhaul_share": fx_long_s.to_numpy(dtype=float),
            "fx_neighbor_everyday_share": fx_neigh_s.to_numpy(dtype=float),
            "dcc_txn_share": dcc_share_s.to_numpy(dtype=float),
            "twint_txn_share": twint_share_s.to_numpy(dtype=float),
            "virtual_card_flag": virtual_s.to_numpy(dtype=float),
            "reversal_rate": reversal_rate_s.to_numpy(dtype=float),
            "whale_spike_flag": whale_flag_s.to_numpy(dtype=float),
            "spend_velocity_ratio": sp_vel_arr,
            "freq_velocity_ratio": fr_vel_arr,
            "spend_slope_norm": sp_slp_arr,
            "pay_ratio_delta": pay_del_arr,
            "util_slope": util_slp_arr,
            "late_stress_onset": stress_on_arr,
        },
        index=acct_idx,
    )
    feat_df = feat_df[ordered_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Static context kept strictly separate for post-hoc validation & profiling ONLY
    main_product = (
        cards.drop_duplicates(subset=["account_id"]).set_index("account_id")["product"]
        if not cards.empty
        else pd.Series(dtype=str)
    )
    profile_ctx = pd.DataFrame(
        {
            "fixed_payment_code": acct_lookup["fixed_payment_code"],
            "segment_code": acct_lookup["segment_code"],
            "product": main_product.reindex(acct_idx).fillna(""),
            "credit_limit_amt": acct_lookup["credit_limit_amt"],
            "mean_cycle_spend_chf": raw_cycle_spend_s,
            "mean_cycle_txns": raw_txn_freq_s,
        },
        index=acct_idx,
    )

    return FeatureFrame(features=feat_df, blocks=FEATURE_BLOCKS, profile_context=profile_ctx)
