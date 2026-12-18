"""Self-contained interactive HTML/SVG/Canvas dashboard & printable visual report renderer."""

from __future__ import annotations

import html as html_lib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hackathon.contract.loader import DatasetBundle, load_dataset, resolve_wallet_ids
from hackathon.eval.benchmark import BenchmarkReport, run_multiworld_benchmark
from hackathon.features.extract import FEATURE_BLOCKS, extract_features
from hackathon.model.classifier import (
    CUSTOMER_SEGMENTS,
    PAYMENT_CLASSES,
    SPEND_PERSONAS,
    TRAJECTORY_CLASSES,
    ClassificationResult,
    CustomerClassifier,
)
from hackathon.report.live_ui import (
    render_live_css,
    render_live_js,
    render_live_panel_html,
    render_live_tab_button,
)
from hackathon.store.protocol import (
    CARD_PRODUCT_PRIORITY,
    CARD_USED_LABEL,
    TOKEN_USED_LABEL,
    derive_card_product_strategy,
    normalize_card_product,
    pool_spend_preferences,
    resolve_primary_card_product,
    summarize_organic_spend_preferences,
)

SEGMENT_DESCRIPTIONS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "High net spend, frequent activity, and a stable multi-category relationship.",
    "FREQUENT_SHOPPERS": "High share of retail and e-commerce spend with frequent card purchases.",
    "TRAVEL_ORIENTED": "Airline, hotel, and travel merchant activity with cross-border FX spend.",
    "DINING_EVERYDAY": "Restaurant, grocery, and everyday domestic food & daily-life spend mix.",
    "DECLINING_ACTIVITY": "Meaningful spend or frequency drop versus own historical baseline.",
    "REVOLVER": "Customer makes partial or no payments, carries balances, or shows payment stress.",
    "OTHERS": "Customers who do not match any of the five primary business segmentation rules.",
    "TRANSACTOR": "Always pays the full statement on time with no interest charges.",
    "CONVENIENCE_REVOLVER": "Usually pays in full, with an occasional partial-payment month.",
    "CHRONIC_REVOLVER": "Carries an unpaid balance most months and pays ongoing debit interest.",
    "CASH_GAMBLING_STRESS": "Frequent ATM cash advances or gambling spend combined with credit stress.",
    "DELINQUENT_DISTRESSED": "Repeated late or missed payments, reminder fees, or delinquency flag.",
    "EVERYDAY_DOMESTIC": "Regular Swiss daily life — groceries, dining, transport, and TWINT.",
    "AFFLUENT_TRAVEL_FX": "High spending on airlines, hotels, luxury goods, and foreign currencies.",
    "DIGITAL_ECOM": "Mostly online shopping, digital subscriptions, and virtual cards.",
    "COMMERCIAL_BUSINESS": "Business-hours spending pattern with corporate-style ticket sizes.",
    "LOW_ACTIVITY_DORMANT": "Rarely uses the card — very few transactions across billing cycles.",
    "STABLE": "Consistent monthly spending and steady payment habits.",
    "GROWING": "Spending and card activity are rising steadily in recent months.",
    "SILENT_ATTRITION": "Spending is steadily dropping — early sign of customer churn.",
    "EMERGING_STRESS": "Payment discipline is slipping or new interest/cash stress appeared recently.",
}

SEGMENT_ACTIONS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "Offer Platinum card upgrade and partner perks",
    "FREQUENT_SHOPPERS": "Offer Gold card with shopping cashback",
    "TRAVEL_ORIENTED": "Offer travel card perks and no foreign fees",
    "DINING_EVERYDAY": "Encourage mobile wallet payments and card rewards",
    "DECLINING_ACTIVITY": "Send win-back bonus or waive annual fee",
    "REVOLVER": "Set up automatic payments and review credit limit",
    "OTHERS": "Encourage regular monthly card use",
    "TRANSACTOR": "Retain & reward loyalty",
    "CONVENIENCE_REVOLVER": "Monitor balance trend",
    "CHRONIC_REVOLVER": "Offer structured repayment plan",
    "CASH_GAMBLING_STRESS": "Proactive credit-risk review",
    "DELINQUENT_DISTRESSED": "Immediate collections / support outreach",
    "EVERYDAY_DOMESTIC": "Cross-sell cashback / TWINT perks",
    "AFFLUENT_TRAVEL_FX": "Offer travel lounge & FX perks",
    "DIGITAL_ECOM": "Promote virtual card & e-com protection",
    "COMMERCIAL_BUSINESS": "Offer corporate expense card tier",
    "LOW_ACTIVITY_DORMANT": "Run reactivation campaign",
    "STABLE": "Maintain standard engagement",
    "GROWING": "Evaluate proactive limit increase",
    "SILENT_ATTRITION": "Trigger retention offer before churn",
    "EMERGING_STRESS": "Early intervention before delinquency",
}

HUMAN_LABELS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "High-Value / High-Engagement",
    "FREQUENT_SHOPPERS": "Frequent Shoppers",
    "TRAVEL_ORIENTED": "Travel-Oriented",
    "DINING_EVERYDAY": "Everyday Spend",
    "DECLINING_ACTIVITY": "Declining Activity",
    "REVOLVER": "Revolver",
    "OTHERS": "Others",
    "TRANSACTOR": "Full Payer",
    "CONVENIENCE_REVOLVER": "Occasional Partial Payer",
    "CHRONIC_REVOLVER": "Chronic Revolver",
    "CASH_GAMBLING_STRESS": "Cash & Gambling Stress",
    "DELINQUENT_DISTRESSED": "Late / Delinquent",
    "EVERYDAY_DOMESTIC": "Everyday Swiss",
    "AFFLUENT_TRAVEL_FX": "Travel & Affluent",
    "DIGITAL_ECOM": "Online & Digital",
    "COMMERCIAL_BUSINESS": "Business Spend",
    "LOW_ACTIVITY_DORMANT": "Low Activity",
    "STABLE": "Steady",
    "GROWING": "Growing",
    "SILENT_ATTRITION": "Spending Dropping",
    "EMERGING_STRESS": "Early Stress Warning",
}

FOCUS_SEGMENTS: tuple[str, ...] = (
    "HIGH_VALUE_HIGH_ENGAGEMENT",
    "FREQUENT_SHOPPERS",
    "TRAVEL_ORIENTED",
    "DECLINING_ACTIVITY",
)

SEGMENT_SIGNAL_SUMMARY: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "Top-tier monthly spend, steady purchase frequency, and broad merchant category variety.",
    "FREQUENT_SHOPPERS": "High monthly transaction count concentrated in retail stores and online e-commerce.",
    "TRAVEL_ORIENTED": "Elevated airline, hotel, and cross-border foreign-currency card activity.",
    "DINING_EVERYDAY": "Consistent domestic supermarket, restaurant, transport, and mobile wallet purchases.",
    "DECLINING_ACTIVITY": "Noticeable drop in recent monthly spend or purchase frequency compared to earlier months.",
    "REVOLVER": "Carries unpaid statement balances across billing cycles or incurs interest and late fees.",
    "OTHERS": "Moderate active cardholders who sit outside the five primary rule thresholds.",
}

# Issues #21 & #27: Explicit business rule-based segmentation definitions & priority waterfall
RULE_SEGMENTS: tuple[str, ...] = (
    "HIGH_VALUE_HIGH_ENGAGEMENT",
    "TRAVEL_ORIENTED",
    "REVOLVER",
    "FREQUENT_SHOPPERS",
    "DECLINING_ACTIVITY",
    "OTHERS",
)

RULE_FOCUS_SEGMENTS: tuple[str, ...] = (
    "HIGH_VALUE_HIGH_ENGAGEMENT",
    "TRAVEL_ORIENTED",
    "REVOLVER",
    "FREQUENT_SHOPPERS",
    "DECLINING_ACTIVITY",
)

RULE_HIGH_VALUE_SPEND_12M_CHF: float = 1000.0
RULE_FREQUENT_TXN_COUNT_6M: int = 6
RULE_ACTIVE_RECENCY_DAYS: float = 30.0
RULE_TRAVEL_SPEND_SHARE: float = 0.5
RULE_TRAVEL_MIN_TXN_COUNT_6M: int = 2
RULE_SHOPPER_RECENCY_DAYS: float = 60.0
RULE_DECLINING_SPEND_TREND: float = -0.3
RULE_INACTIVE_RECENCY_DAYS: float = 90.0
RULE_PAYMENT_HISTORY_BYTES: int = 24
RULE_REVOLVER_PH_FLAGS: frozenset[str] = frozenset(
    {"M", "1", "2", "3", "4", "5", "6", "7", "8", "9"}
)

RULE_SEGMENT_DEFINITIONS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "Customers who spend a lot, buy frequently, and are recently active.",
    "TRAVEL_ORIENTED": "Customers whose spending is strongly focused on travel-related products and services.",
    "REVOLVER": "Revolving customers carrying unpaid balances or failing minimum monthly payments in 24-month payment_history (M = minimum balance paid, 1–9 = delinquency; Z/B/N = non-revolving).",
    "FREQUENT_SHOPPERS": "Customers who buy often, but are not necessarily high value overall.",
    "DECLINING_ACTIVITY": "Customers whose activity or spend dropped significantly versus the previous period or who have been inactive for over 3 months.",
    "OTHERS": "Customers who do not clearly fit any of the above five rule-based segments.",
}

RULE_SEGMENT_FORMULAS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "Priority 1: total_spend_12m >= 1,000 CHF AND txn_count_6m >= 6 AND days_since_last_txn <= 30",
    "TRAVEL_ORIENTED": "Priority 2: travel_spend_share >= 0.5 (>= 50% travel spend) AND txn_count_6m >= 2 (if not Priority 1)",
    "REVOLVER": "Priority 3: accounts.payment_history (24-byte 24m flags, byte 1 = last statement month) has >= 1 month in {M (minimum balance paid), 1..9 (delinquency: failed minimum)} vs {Z (no activity), B (paid in full), N (no payment required)} (if not Priority 1–2)",
    "FREQUENT_SHOPPERS": "Priority 4: txn_count_6m >= 6 AND total_spend_12m < 1,000 CHF AND days_since_last_txn <= 60 (if not Priority 1–3)",
    "DECLINING_ACTIVITY": "Priority 5: spend_trend <= -0.3 (>= 30% spend drop) OR days_since_last_txn > 90 (if not Priority 1–4)",
    "OTHERS": "Priority 6: Fallback when none of Priority 1–5 rules match",
}

_ISO_TRAVEL_MCCS: frozenset[str] = frozenset({
    "4411",
    "4511",
    "4582",
    "4722",
    "4723",
    "7011",
    "7012",
    "7512",
})


def _count_revolver_months_24m(payment_history: Any) -> int:
    """Count revolving/delinquent months (M or 1..9) in the 24-byte payment_history field."""
    if payment_history is None:
        return 0
    try:
        if bool(pd.isna(payment_history)):
            return 0
    except (TypeError, ValueError):
        pass
    s = str(payment_history).strip().upper()
    if s in {"", "NAN", "NONE", "NULL", "<NA>"}:
        return 0
    window_24 = s[:RULE_PAYMENT_HISTORY_BYTES]
    return sum(1 for ch in window_24 if ch in RULE_REVOLVER_PH_FLAGS)


def is_revolver_payment_history(payment_history: Any) -> bool:
    """Return True if 24-byte payment_history contains >= 1 month of M (minimum paid) or 1..9 (delinquent)."""
    return _count_revolver_months_24m(payment_history) > 0


def evaluate_rule_segment(
    *,
    total_spend_12m: float,
    txn_count_6m: int,
    days_since_last_txn: float,
    travel_spend_share: float,
    spend_trend: float,
    payment_history: str | Iterable[str] | None = None,
    is_revolver: bool = False,
) -> str:
    """Assign exactly one primary business rule segment using the Issues #21 & #27 priority waterfall."""
    if (
        total_spend_12m >= RULE_HIGH_VALUE_SPEND_12M_CHF
        and txn_count_6m >= RULE_FREQUENT_TXN_COUNT_6M
        and days_since_last_txn <= RULE_ACTIVE_RECENCY_DAYS
    ):
        return "HIGH_VALUE_HIGH_ENGAGEMENT"
    if (
        travel_spend_share >= RULE_TRAVEL_SPEND_SHARE
        and txn_count_6m >= RULE_TRAVEL_MIN_TXN_COUNT_6M
    ):
        return "TRAVEL_ORIENTED"
    revolver_match = bool(is_revolver)
    if not revolver_match and payment_history is not None:
        if isinstance(payment_history, str):
            revolver_match = is_revolver_payment_history(payment_history)
        else:
            revolver_match = any(is_revolver_payment_history(ph) for ph in payment_history)
    if revolver_match:
        return "REVOLVER"
    if (
        txn_count_6m >= RULE_FREQUENT_TXN_COUNT_6M
        and total_spend_12m < RULE_HIGH_VALUE_SPEND_12M_CHF
        and days_since_last_txn <= RULE_SHOPPER_RECENCY_DAYS
    ):
        return "FREQUENT_SHOPPERS"
    if (
        spend_trend <= RULE_DECLINING_SPEND_TREND
        or days_since_last_txn > RULE_INACTIVE_RECENCY_DAYS
    ):
        return "DECLINING_ACTIVITY"
    return "OTHERS"


def _extract_account_rule_blocks(
    bundle: DatasetBundle, acct_index: pd.Index
) -> dict[str, dict[str, float]]:
    """Compute additive per-account building blocks for the 5 Issue #21 rule variables."""
    txns = bundle.transactions
    stmts = bundle.statements
    amt_col = "posting_amount_clean" if "posting_amount_clean" in txns.columns else "posting_amount"

    travel_mccs: set[str] = set(_ISO_TRAVEL_MCCS)
    if not bundle.merchant_categories.empty:
        for row in bundle.merchant_categories.itertuples(index=False):
            m_code = str(getattr(row, "mcc", "") or "").strip()
            g_code = str(getattr(row, "mcc_group", "") or "").strip()
            text = (
                f"{getattr(row, 'group_name', '')} {getattr(row, 'category_name', '')}".lower()
            )
            if not m_code:
                continue
            if g_code in {"50", "51"} or any(
                kw in text for kw in ("travel", "airline", "hotel", "lodging", "rental car", "cruise")
            ):
                travel_mccs.add(m_code)

    max_dts: list[pd.Timestamp] = []
    min_dts: list[pd.Timestamp] = []
    if not txns.empty and "txn_date_dt" in txns.columns and txns["txn_date_dt"].notna().any():
        max_dts.append(pd.Timestamp(txns["txn_date_dt"].max()))
        min_dts.append(pd.Timestamp(txns["txn_date_dt"].min()))
    if not stmts.empty and "period_end_date_dt" in stmts.columns and stmts["period_end_date_dt"].notna().any():
        max_dts.append(pd.Timestamp(stmts["period_end_date_dt"].max()))
        min_dts.append(pd.Timestamp(stmts["period_end_date_dt"].min()))
    if not stmts.empty and "period_start_date_dt" in stmts.columns and stmts["period_start_date_dt"].notna().any():
        min_dts.append(pd.Timestamp(stmts["period_start_date_dt"].min()))

    ref_dt = max(max_dts) if max_dts else pd.Timestamp("2026-11-30")
    min_dt = min(min_dts) if min_dts else (ref_dt - pd.Timedelta(days=180))
    span_days = max(1, int((ref_dt - min_dt).days))
    inactive_fallback_days = float(max(365, span_days + 1))

    n_ym = (
        int(stmts["period_end_date_dt"].dropna().dt.strftime("%Y-%m").nunique())
        if not stmts.empty and "period_end_date_dt" in stmts.columns
        else 0
    )
    cut_12m = ref_dt - pd.Timedelta(days=365)
    cut_6m = ref_dt - pd.Timedelta(days=183)
    # ponytail: on <=6-cycle extracts lacking months 7-12, compare H2 vs H1 of available horizon
    if n_ym > 6 or span_days > 215:
        trend_rec_cut = cut_6m
        trend_prev_cut = cut_12m
    else:
        trend_rec_cut = ref_dt - pd.Timedelta(days=span_days / 2.0)
        trend_prev_cut = min_dt - pd.Timedelta(days=1)

    role_s = (
        txns["txn_role"].astype(str)
        if not txns.empty and "txn_role" in txns.columns
        else pd.Series(dtype=str)
    )
    org = txns[role_s == "organic_spend"].copy() if not txns.empty else pd.DataFrame()
    srev = txns[role_s == "spend_reversal"].copy() if not txns.empty else pd.DataFrame()

    def _is_travel_series(df: pd.DataFrame) -> pd.Series:
        mcc_col = "mcc_clean" if "mcc_clean" in df.columns else "mcc"
        m_str = df[mcc_col].astype(str).str.strip()
        m_num = pd.to_numeric(m_str, errors="coerce").fillna(-1).astype(int)
        return m_str.isin(travel_mccs) | ((m_num >= 3000) & (m_num <= 3999))

    if not org.empty and "txn_date_dt" in org.columns and org["txn_date_dt"].notna().any():
        org = org.dropna(subset=["txn_date_dt"]).copy()
        org["_amt"] = org[amt_col].astype(float)
        org["_trav"] = _is_travel_series(org)
        o12 = org[org["txn_date_dt"] >= cut_12m]
        o6 = org[org["txn_date_dt"] >= cut_6m]
        g12 = o12.groupby("account_id")["_amt"].sum()
        tg12 = o12[o12["_trav"]].groupby("account_id")["_amt"].sum()
        cnt6 = o6.groupby("account_id")["_amt"].count()
        last_dt = org.groupby("account_id")["txn_date_dt"].max()
        rec_g = org[org["txn_date_dt"] > trend_rec_cut].groupby("account_id")["_amt"].sum()
        prv_g = org[
            (org["txn_date_dt"] >= trend_prev_cut) & (org["txn_date_dt"] <= trend_rec_cut)
        ].groupby("account_id")["_amt"].sum()
    else:
        g12 = pd.Series(dtype=float)
        tg12 = pd.Series(dtype=float)
        cnt6 = pd.Series(dtype=int)
        last_dt = pd.Series(dtype="datetime64[ns]")
        rec_g = pd.Series(dtype=float)
        prv_g = pd.Series(dtype=float)

    if not srev.empty and "txn_date_dt" in srev.columns and srev["txn_date_dt"].notna().any():
        srev = srev.dropna(subset=["txn_date_dt"]).copy()
        srev["_amt"] = srev[amt_col].astype(float)
        srev["_trav"] = _is_travel_series(srev)
        r12 = srev[srev["txn_date_dt"] >= cut_12m]
        rev12 = r12.groupby("account_id")["_amt"].sum()
        trev12 = r12[r12["_trav"]].groupby("account_id")["_amt"].sum()
        rec_r = srev[srev["txn_date_dt"] > trend_rec_cut].groupby("account_id")["_amt"].sum()
        prv_r = srev[
            (srev["txn_date_dt"] >= trend_prev_cut) & (srev["txn_date_dt"] <= trend_rec_cut)
        ].groupby("account_id")["_amt"].sum()
    else:
        rev12 = pd.Series(dtype=float)
        trev12 = pd.Series(dtype=float)
        rec_r = pd.Series(dtype=float)
        prv_r = pd.Series(dtype=float)

    ph_by_aid: dict[str, str] = {}
    if not bundle.accounts.empty and "account_id" in bundle.accounts.columns:
        has_ph_col = "payment_history" in bundle.accounts.columns
        for row_a in bundle.accounts.itertuples(index=False):
            aid_k = str(getattr(row_a, "account_id", "") or "").strip()
            if aid_k:
                ph_by_aid[aid_k] = (
                    str(getattr(row_a, "payment_history", "") or "") if has_ph_col else ""
                )

    blocks: dict[str, dict[str, float]] = {}
    all_aids = {str(a) for a in acct_index} | set(ph_by_aid)
    for aid_s in all_aids:
        rec_days = (
            max(0.0, float((ref_dt - last_dt[aid_s]).total_seconds() / 86400.0))
            if aid_s in last_dt.index
            else inactive_fallback_days
        )
        rev_months = _count_revolver_months_24m(ph_by_aid.get(aid_s, ""))
        blocks[aid_s] = {
            "gross_12m": float(g12.get(aid_s, 0.0)),
            "rev_12m": float(rev12.get(aid_s, 0.0)),
            "trav_gross_12m": float(tg12.get(aid_s, 0.0)),
            "trav_rev_12m": float(trev12.get(aid_s, 0.0)),
            "txn_count_6m": float(int(cnt6.get(aid_s, 0))),
            "days_since_last_txn": rec_days,
            "rec_gross": float(rec_g.get(aid_s, 0.0)),
            "rec_rev": float(rec_r.get(aid_s, 0.0)),
            "prv_gross": float(prv_g.get(aid_s, 0.0)),
            "prv_rev": float(prv_r.get(aid_s, 0.0)),
            "is_revolver": 1.0 if rev_months > 0 else 0.0,
            "revolver_months_24m": float(rev_months),
        }
    return blocks


def _summarize_rule_pool(
    pool_aids: list[str], rule_blocks: dict[str, dict[str, float]]
) -> tuple[str, dict[str, Any]]:
    """Aggregate rule variables across a customer's account pool and evaluate their primary rule segment."""
    if not pool_aids:
        metrics = {
            "total_spend_12m": 0.0,
            "txn_count_6m": 0,
            "days_since_last_txn": 365.0,
            "travel_spend_share": 0.0,
            "spend_trend": 0.0,
            "is_revolver": False,
            "revolver_months_24m": 0,
        }
        return "DECLINING_ACTIVITY", metrics

    blks = [rule_blocks.get(str(a), {}) for a in pool_aids]
    gross_12m = sum(float(b.get("gross_12m", 0.0)) for b in blks)
    rev_12m = sum(float(b.get("rev_12m", 0.0)) for b in blks)
    total_spend_12m = max(0.0, gross_12m - rev_12m)
    trav_net_12m = max(
        0.0,
        sum(float(b.get("trav_gross_12m", 0.0)) for b in blks)
        - sum(float(b.get("trav_rev_12m", 0.0)) for b in blks),
    )
    txn_count_6m = round(sum(float(b.get("txn_count_6m", 0.0)) for b in blks))
    days_since_last_txn = min(float(b.get("days_since_last_txn", 365.0)) for b in blks)
    travel_spend_share = (
        min(1.0, max(0.0, trav_net_12m / total_spend_12m)) if total_spend_12m > 0.0 else 0.0
    )
    rec_sp = max(
        0.0,
        sum(float(b.get("rec_gross", 0.0)) for b in blks)
        - sum(float(b.get("rec_rev", 0.0)) for b in blks),
    )
    prv_sp = max(
        0.0,
        sum(float(b.get("prv_gross", 0.0)) for b in blks)
        - sum(float(b.get("prv_rev", 0.0)) for b in blks),
    )
    if prv_sp > 0.0:
        spend_trend = (rec_sp - prv_sp) / prv_sp
    else:
        spend_trend = 1.0 if rec_sp > 0.0 else 0.0
    is_revolver = any(float(b.get("is_revolver", 0.0)) > 0.5 for b in blks)
    revolver_months_24m = int(
        max((round(float(b.get("revolver_months_24m", 0.0))) for b in blks), default=0)
    )

    seg = evaluate_rule_segment(
        total_spend_12m=total_spend_12m,
        txn_count_6m=txn_count_6m,
        days_since_last_txn=days_since_last_txn,
        travel_spend_share=travel_spend_share,
        spend_trend=spend_trend,
        is_revolver=is_revolver,
    )
    return seg, {
        "total_spend_12m": round(total_spend_12m, 2),
        "txn_count_6m": txn_count_6m,
        "days_since_last_txn": round(days_since_last_txn, 1),
        "travel_spend_share": round(travel_spend_share, 4),
        "spend_trend": round(spend_trend, 4),
        "is_revolver": is_revolver,
        "revolver_months_24m": revolver_months_24m,
    }

DATASET_DESCRIPTIONS: dict[str, str] = {
    "Seed Swiss (500)": "Provided Swiss card issuer test dataset (500 accounts, 12 billing cycles).",
    "Synth · Last 6 Months": "Synthetic Swiss card portfolio over the last 6 months (250 customers, 6 billing cycles).",
    "IBM Credit Card": "IBM Synthetic Credit Card Transactions — real multi-card users (Credit/Debit/Prepaid), ISO MCCs, card plastics & commercial/private hierarchies.",
    "IBM AML Banking": "IBM Anti-Money Laundering Banking (HI-Small) — multi-account corporations & individuals across international banks with 4-level KOST hierarchies & multi-currency FX.",
    "Real UCI + Sparkov (500)": "500 real human credit-card payment histories paired with realistic Sparkov merchant swipes (0% FX).",
    "Real UCI (500)": "500 real credit-card accounts from the public UCI default benchmark (6 months, 0% FX).",
    "Synth · Baseline": "Simulated balanced Swiss card portfolio matching the seed issuer structure.",
    "Synth · Recession": "Stress test: economic downturn with 2× more revolvers & delinquencies.",
    "Synth · Affluent FX": "Stress test: wealthier portfolio with 1.65× spend and heavy foreign travel.",
    "Synth · Dirty Noise": "Stress test: same customers as Baseline plus missing MCCs, unknown codes, and whale spikes.",
    "Synth · Abrupt Drift": "Stress test: sharp mid-year customer shifts into churn and payment stress.",
}


def _plain_why(row: pd.Series, f_row: pd.Series) -> str:
    """Build a short, jargon-free explanation of why an account received its classifications."""
    reasons: list[str] = []
    pay = str(row["payment_class"])
    sp = str(row["spend_persona"])
    tr = str(row["trajectory_class"])
    seg6 = str(row.get("customer_segment", ""))

    late = float(f_row.get("missed_or_late_rate", 0.0))
    fpr = float(f_row.get("full_pay_rate", 1.0))
    util = float(f_row.get("median_utilization", 0.0))
    cg = float(f_row.get("cash_advance_share", 0.0)) + float(f_row.get("gambling_share", 0.0))
    fx = float(f_row.get("fx_txn_share", 0.0))
    ret_ecom = float(f_row.get("mcc_retail_ecom_share", 0.0))
    trav_only = float(f_row.get("mcc_travel_only_share", 0.0))
    din_groc = float(f_row.get("mcc_dining_grocery_share", 0.0))
    pdel = float(f_row.get("pay_ratio_delta", 0.0))
    svel = float(f_row.get("spend_velocity_ratio", 0.0))

    if pay == "DELINQUENT_DISTRESSED":
        reasons.append(f"Late/missed {late * 100:.0f}% of cycles")
    elif pay == "CASH_GAMBLING_STRESS":
        reasons.append(f"{cg * 100:.0f}% spend in ATM cash/gambling")
    elif pay == "CHRONIC_REVOLVER":
        reasons.append(f"Pays full only {fpr * 100:.0f}% of months ({util * 100:.0f}% limit used)")
    elif pay == "CONVENIENCE_REVOLVER":
        reasons.append(f"Partial payments in {(1.0 - fpr) * 100:.0f}% of months")
    else:
        reasons.append("Pays full balance consistently")

    if tr == "EMERGING_STRESS":
        if pdel < -0.10:
            reasons.append(f"Payment ratio dropped {abs(pdel) * 100:.0f}pp recently")
        else:
            reasons.append("New interest/fee stress in recent months")
    elif tr == "SILENT_ATTRITION":
        drop_pct = max(10.0, min(95.0, (1.0 - float(np.exp(min(0.0, svel)))) * 100.0))
        reasons.append(f"Spend fell ~{drop_pct:.0f}% vs earlier months")
    elif tr == "GROWING":
        reasons.append("Spending rising steadily")

    if seg6 == "TRAVEL_ORIENTED" or (sp == "AFFLUENT_TRAVEL_FX" and fx >= 0.15):
        reasons.append(f"{trav_only * 100:.0f}% travel MCC · {fx * 100:.0f}% FX")
    elif seg6 == "FREQUENT_SHOPPERS":
        reasons.append(f"{ret_ecom * 100:.0f}% retail & e-commerce spend")
    elif seg6 == "HIGH_VALUE_HIGH_ENGAGEMENT":
        reasons.append("High stable multi-category spend")
    elif seg6 == "DINING_EVERYDAY" and din_groc >= 0.30:
        reasons.append(f"{din_groc * 100:.0f}% dining & grocery mix")
    elif sp == "DIGITAL_ECOM":
        reasons.append("Mostly online & subscription spend")
    elif sp == "LOW_ACTIVITY_DORMANT":
        reasons.append("Minimal card usage")

    return " · ".join(reasons[:3])


def _compute_pca_poles(
    feat: pd.DataFrame, preds: pd.DataFrame, active_weights: dict[str, float]
) -> dict[str, dict[str, list[str]]]:
    """Compute top positive/negative correlated features for PC1 and PC2 for biplot pole labels."""
    poles: dict[str, dict[str, list[str]]] = {
        "pc1": {"pos": [], "neg": []},
        "pc2": {"pos": [], "neg": []},
    }
    active = [c for c in feat.columns if active_weights.get(c, 0.0) > 0.0]
    if not active or len(feat) < 5:
        return poles
    for pc in ("pc1", "pc2"):
        pc_s = preds[pc]
        if float(np.std(pc_s.to_numpy(dtype=float))) < 1e-8:
            continue
        corrs = feat[active].corrwith(pc_s, method="spearman").dropna()
        pos = [str(k) for k, v in corrs.sort_values(ascending=False).items() if v > 0.15][:2]
        neg = [str(k) for k, v in corrs.sort_values(ascending=True).items() if v < -0.15][:2]
        poles[pc] = {"pos": pos, "neg": neg}
    return poles


def _select_sample_index(
    preds: pd.DataFrame, spend_s: pd.Series, max_accounts: int
) -> pd.Index:
    """Select up to max_accounts keeping priority watchlist+outliers first, then stratified sample."""
    if max_accounts <= 0 or len(preds) <= max_accounts:
        return preds.index

    priority_mask = (
        preds["trajectory_class"].isin({"EMERGING_STRESS", "SILENT_ATTRITION"})
        | (preds["payment_class"] == "DELINQUENT_DISTRESSED")
        | preds["is_outlier"].astype(bool)
    )
    priority_idx = preds.index[priority_mask]
    if len(priority_idx) >= max_accounts:
        severity = np.where(
            preds.loc[priority_idx, "payment_class"] == "DELINQUENT_DISTRESSED",
            3,
            np.where(
                preds.loc[priority_idx, "trajectory_class"] == "EMERGING_STRESS",
                2,
                np.where(preds.loc[priority_idx, "trajectory_class"] == "SILENT_ATTRITION", 1, 0),
            ),
        )
        order_df = pd.DataFrame(
            {"sev": severity, "spend": spend_s.reindex(priority_idx).to_numpy(dtype=float)},
            index=priority_idx,
        ).sort_values(["sev", "spend"], ascending=[False, False], kind="mergesort")
        selected = set(order_df.index[:max_accounts])
        return preds.index[preds.index.isin(selected)]

    need = max_accounts - len(priority_idx)
    rem_idx = preds.index[~priority_mask]
    strata = (
        preds.loc[rem_idx, "payment_class"].astype(str)
        + "|"
        + preds.loc[rem_idx, "spend_persona"].astype(str)
    )
    grouped = {str(k): grp.index for k, grp in strata.groupby(strata, sort=True)}
    n_rem = len(rem_idx)
    quotas: dict[str, int] = {}
    fracs: list[tuple[float, str]] = []
    for k, idx in grouped.items():
        exact = need * len(idx) / n_rem
        q = min(len(idx), int(exact))
        quotas[k] = q
        fracs.append((exact - q, k))

    leftover = need - sum(quotas.values())
    fracs.sort(key=lambda t: (-t[0], t[1]))
    for _, k in fracs:
        if leftover <= 0:
            break
        if quotas[k] < len(grouped[k]):
            quotas[k] += 1
            leftover -= 1

    rng = np.random.default_rng(2026)
    sampled_rem: list[Any] = []
    for k in sorted(grouped):
        q = quotas[k]
        if q <= 0:
            continue
        arr = grouped[k].to_numpy()
        if q >= len(arr):
            sampled_rem.extend(arr.tolist())
        else:
            chosen = rng.choice(len(arr), size=q, replace=False)
            sampled_rem.extend(arr[np.sort(chosen)].tolist())

    selected = set(priority_idx.tolist()) | set(sampled_rem)
    return preds.index[preds.index.isin(selected)]


_PAY_SEVERITY: dict[str, int] = {
    "DELINQUENT_DISTRESSED": 4,
    "CASH_GAMBLING_STRESS": 3,
    "CHRONIC_REVOLVER": 2,
    "CONVENIENCE_REVOLVER": 1,
    "TRANSACTOR": 0,
}

_TRAJ_SEVERITY: dict[str, int] = {
    "EMERGING_STRESS": 3,
    "SILENT_ATTRITION": 2,
    "STABLE": 1,
    "GROWING": 0,
}


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"1", "true", "yes", "y", "t"}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if np.isnan(v) or np.isinf(v) else v
    except (TypeError, ValueError):
        return default


def _fmt_dt(dt_val: Any, raw_val: Any) -> str:
    if dt_val is not None and pd.notna(dt_val):
        try:
            return pd.Timestamp(dt_val).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
    s = str(raw_val or "").strip()
    return "" if s.lower() in {"nan", "nat", "none"} else s


_CARD_STATUS_RANK: dict[str, int] = {"READY": 0, "CLOSED": 1, "BLOCKED": 2}
_VALID_CARD_TYPES: frozenset[str] = frozenset({"HAKA", "2.KA", "ZUKA"})
_ACCOUNT_TYPE_TO_CARD_TYPE: dict[str, str] = {
    "0001": "HAKA",
    "1": "HAKA",
    "HAKA": "HAKA",
    "0002": "2.KA",
    "2": "2.KA",
    "2.KA": "2.KA",
    "2KA": "2.KA",
    "0003": "ZUKA",
    "3": "ZUKA",
    "ZUKA": "ZUKA",
}


def resolve_account_type_card_role(account_type_code: str, struct_type: str = "PRIVATE") -> str:
    """Resolve accounts.account_type_code to Swiss card role (HAKA, 2.KA, ZUKA).

    Commercial accounts only have HAKA cards (nested under KOST), never 2.KA or ZUKA.
    Private accounts map 0001/HAKA -> HAKA, 0002/2.KA -> 2.KA, 0003/ZUKA -> ZUKA
    (returning '' when account_type_code is blank or unmapped).
    """
    if str(struct_type or "").strip().upper() == "COMMERCIAL":
        return "HAKA"
    raw = str(account_type_code or "").strip().upper()
    if not raw:
        return ""
    return _ACCOUNT_TYPE_TO_CARD_TYPE.get(raw) or _ACCOUNT_TYPE_TO_CARD_TYPE.get(raw.lstrip("0"), "")


def _extract_kost_levels(row: Any, fallback_row: Any | None = None) -> list[str]:
    """Extract up to 3 explicit KOST sub-levels (L2..L4 under L1 TLA) if optional columns exist."""
    for src in (row, fallback_row):
        if src is None:
            continue
        raw_path = str(getattr(src, "kost_path", "") or "").strip()
        if raw_path:
            parts = [p.strip() for p in raw_path.replace(">", "/").replace("|", "/").split("/") if p.strip()]
            if parts:
                return parts[:3]
        lvls = [
            str(getattr(src, col, "") or "").strip()
            for col in ("kost_l2", "kost_l3", "kost_l4")
        ]
        lvls = [x for x in lvls if x]
        if lvls:
            return lvls[:3]
        for col in ("cost_center_code", "cost_center", "kost_code"):
            single = str(getattr(src, col, "") or "").strip()
            if single:
                return [single]
    return []


def _resolve_kost_adjacency(acards: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Resolve optional kost_id -> parent_kost_id adjacency into ancestor chains (max 3 KOST levels)."""
    parent_map: dict[str, str] = {}
    for card in acards:
        kid = card.get("_kost_id", "")
        pkid = card.get("_parent_kost_id", "")
        if kid:
            parent_map.setdefault(kid, pkid)
            if pkid and not parent_map[kid]:
                parent_map[kid] = pkid
    resolved: dict[str, list[str]] = {}
    for kid in parent_map:
        chain: list[str] = []
        seen: set[str] = set()
        cur = kid
        while cur and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = parent_map.get(cur, "")
        chain.reverse()
        resolved[kid] = chain[:3]
    return resolved


def _build_kost_tree(
    cards: list[dict[str, Any]],
    source: str,
    root_parent_code: str = "",
) -> tuple[list[dict[str, Any]], int, int]:
    """Build nested Commercial KOST tree (L2..L4 under L1 TLA) -> (nodes, max_depth, total_kost_nodes).

    Any KOST node at L2, L3, or L4 can simultaneously have a parent (TLA or parent KOST),
    child KOST nodes, and directly attached HAKA cards.
    """
    root: dict[str, Any] = {"children": {}, "cards": []}
    for card in cards:
        lvls: list[str] = card.get("_kost_lvls") or [card.get("branch") or "MAIN"]
        node = root
        for code in lvls[:3]:
            node = node["children"].setdefault(code, {"code": code, "children": {}, "cards": []})
        node["cards"].append(card)

    total_nodes = 0
    max_level = 1

    def _convert(
        children_map: dict[str, Any], level: int, parent_code: str
    ) -> list[dict[str, Any]]:
        nonlocal total_nodes, max_level
        out: list[dict[str, Any]] = []
        for code in sorted(children_map):
            raw = children_map[code]
            total_nodes += 1
            max_level = max(max_level, level)
            sub_children = _convert(raw["children"], level + 1, code)
            leaf_cards = raw["cards"]
            card_ids = [c["id"] for c in leaf_cards]
            direct_cnt = len(leaf_cards)
            sub_cnt = sum(ch["card_count"] for ch in sub_children) + direct_cnt
            sub_spend = round(
                sum(ch["spend"] for ch in sub_children) + sum(float(c["spend"]) for c in leaf_cards),
                2,
            )
            out.append({
                "level": level,
                "code": code,
                "parent_code": parent_code,
                "source": source,
                "direct_haka_count": direct_cnt,
                "child_kost_count": len(sub_children),
                "card_count": sub_cnt,
                "spend": sub_spend,
                "children": sub_children,
                "cards": card_ids,
            })
        return out

    tree = _convert(root["children"], 2, root_parent_code)
    return tree, max_level, total_nodes


def _build_customer_structures(
    bundle: DatasetBundle,
    preds: pd.DataFrame,
    ctx: pd.DataFrame,
    feat: pd.DataFrame,
    sample_idx: pd.Index,
) -> tuple[dict[str, int], dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Build full-dataset customer/structure KPIs, per-account link metadata, customer graph, and primary segment map."""
    # 1. Customer lookup table
    cust_info: dict[str, dict[str, str]] = {}
    if not bundle.customers.empty:
        has_dob_dt = "birth_date_dt" in bundle.customers.columns
        for row in bundle.customers.itertuples(index=False):
            cid = str(getattr(row, "customer_id", "")).strip()
            if not cid:
                continue
            fn = str(getattr(row, "first_name", "") or "").strip()
            ln = str(getattr(row, "family_name", "") or "").strip()
            full_name = f"{fn} {ln}".strip() or cid
            dob = _fmt_dt(
                getattr(row, "birth_date_dt", None) if has_dob_dt else None,
                getattr(row, "birth_date", ""),
            )
            cust_info[cid] = {
                "name": full_name,
                "first_name": fn,
                "last_name": ln,
                "contact_id": str(getattr(row, "main_contact_id", "") or "").strip(),
                "branch": str(getattr(row, "branch_code", "") or "").strip(),
                "lang": str(getattr(row, "language_code", "") or "").strip(),
                "gender": str(getattr(row, "gender_code", "") or "").strip(),
                "dob": dob,
            }

    # 2. Per-plastic spend & cleared transaction stats via card_number_hash + account-level non-plastic txns
    card_spend_map: dict[str, tuple[float, int]] = {}
    plastic_all_txns_map: dict[str, tuple[int, str]] = {}
    acct_non_plastic_txns: dict[str, int] = {}
    acct_tok_stats: dict[str, tuple[int, int, float, float]] = {}
    plastic_tok_stats: dict[str, tuple[int, int, float, float]] = {}
    mcc_group_name_map: dict[str, str] = {}
    if not bundle.merchant_categories.empty and "mcc" in bundle.merchant_categories.columns:
        for mrow in bundle.merchant_categories.itertuples(index=False):
            mk = str(getattr(mrow, "mcc", "") or "").strip()
            if mk:
                mcc_group_name_map[mk] = str(
                    getattr(mrow, "group_name", "") or getattr(mrow, "category_name", "") or ""
                ).strip()
    acct_spend_prefs: dict[str, dict[str, Any]] = {}
    if not bundle.transactions.empty and "account_id" in bundle.transactions.columns:
        tx_all = bundle.transactions
        org_all = (
            tx_all[tx_all["txn_role"].astype(str) == "organic_spend"]
            if "txn_role" in tx_all.columns
            else pd.DataFrame()
        )
        if not org_all.empty:
            amt_c = "posting_amount_clean" if "posting_amount_clean" in org_all.columns else "posting_amount"
            o_amt = pd.to_numeric(org_all[amt_c], errors="coerce").fillna(0.0).astype(float)
            o_tok = resolve_wallet_ids(org_all) != ""
            o_aid = org_all["account_id"].astype(str).str.strip()
            if "mcc" in org_all.columns:
                o_mcc = org_all["mcc"].astype(str).str.strip()
                pref_grp = (
                    pd.DataFrame({"aid": o_aid, "mcc": o_mcc, "amt": o_amt})
                    .groupby(["aid", "mcc"], as_index=False, sort=False)["amt"]
                    .sum()
                )
                acct_spend_prefs = summarize_organic_spend_preferences(
                    [
                        {
                            "account_id": str(r.aid),
                            "txn_role": "organic_spend",
                            "mcc": str(r.mcc),
                            "posting_amount": float(r.amt),
                        }
                        for r in pref_grp.itertuples(index=False)
                    ],
                    mcc_group_name_map,
                )
            tok_df = pd.DataFrame({"aid": o_aid, "tok": o_tok, "amt": o_amt})
            for (aid_k, is_t), grp_t in tok_df.groupby(["aid", "tok"], sort=False):
                if not aid_k:
                    continue
                tc, cc, ts, cs = acct_tok_stats.get(str(aid_k), (0, 0, 0.0, 0.0))
                cnt_v = len(grp_t)
                sum_v = float(grp_t["amt"].sum())
                if bool(is_t):
                    acct_tok_stats[str(aid_k)] = (tc + cnt_v, cc, ts + sum_v, cs)
                else:
                    acct_tok_stats[str(aid_k)] = (tc, cc + cnt_v, ts, cs + sum_v)
            if "card_number_hash" in org_all.columns:
                o_hash = org_all["card_number_hash"].astype(str).str.strip()
                ptok_df = pd.DataFrame({"chash": o_hash, "tok": o_tok, "amt": o_amt})
                ptok_df = ptok_df[ptok_df["chash"] != ""]
                for (ch_k, is_t), grp_p in ptok_df.groupby(["chash", "tok"], sort=False):
                    tc, cc, ts, cs = plastic_tok_stats.get(str(ch_k), (0, 0, 0.0, 0.0))
                    cnt_v = len(grp_p)
                    sum_v = float(grp_p["amt"].sum())
                    if bool(is_t):
                        plastic_tok_stats[str(ch_k)] = (tc + cnt_v, cc, ts + sum_v, cs)
                    else:
                        plastic_tok_stats[str(ch_k)] = (tc, cc + cnt_v, ts, cs + sum_v)
    if not bundle.transactions.empty and "card_number_hash" in bundle.transactions.columns:
        h_all = bundle.transactions["card_number_hash"].astype(str).str.strip()
        has_hash = h_all != ""
        # Account-level transactions without a plastic hash (payments, interest, fees)
        if "account_id" in bundle.transactions.columns:
            no_hash_df = bundle.transactions[~has_hash]
            if not no_hash_df.empty:
                acct_non_plastic_txns = {
                    str(aid): int(cnt)
                    for aid, cnt in no_hash_df["account_id"].astype(str).str.strip().value_counts().items()
                }
        # All cleared transactions executed by each plastic (count + last txn date)
        with_hash = bundle.transactions[has_hash]
        if not with_hash.empty:
            wh_hash = h_all[has_hash]
            if "txn_date_dt" in with_hash.columns:
                grp_all = with_hash.groupby(wh_hash).agg(
                    cnt=("posting_amount", "count"),
                    last_dt=("txn_date_dt", "max"),
                )
                plastic_all_txns_map = {
                    str(h): (int(r["cnt"]), _fmt_dt(r["last_dt"], ""))
                    for h, r in grp_all.iterrows()
                }
            else:
                grp_cnt = with_hash.groupby(wh_hash)["posting_amount"].count()
                plastic_all_txns_map = {str(h): (int(cnt), "") for h, cnt in grp_cnt.items()}
            # Organic spend per plastic
            if "txn_role" in with_hash.columns:
                org_txns = with_hash[with_hash["txn_role"] == "organic_spend"]
                if not org_txns.empty:
                    grp_org = org_txns.groupby(org_txns["card_number_hash"].astype(str).str.strip())[
                        "posting_amount"
                    ].agg(["sum", "count"])
                    card_spend_map = {
                        str(h): (round(_safe_float(r["sum"]), 2), int(r["count"]))
                        for h, r in grp_org.iterrows()
                    }

    # 3. Account structural metadata & owner mapping
    acct_meta: dict[str, dict[str, Any]] = {}
    owned_by_cust: dict[str, list[str]] = {}
    if not bundle.accounts.empty:
        has_open_dt = "open_date_dt" in bundle.accounts.columns
        has_bal_chf = "current_balance_chf" in bundle.accounts.columns
        for row in bundle.accounts.itertuples(index=False):
            aid = str(getattr(row, "account_id", "")).strip()
            if not aid:
                continue
            cid = str(getattr(row, "customer_id", "") or "").strip()
            bal = _safe_float(
                getattr(row, "current_balance_chf", 0.0)
                if has_bal_chf
                else getattr(row, "current_balance_amt", 0.0)
            )
            tla_id = (
                str(getattr(row, "tla_id", "") or "").strip()
                or str(getattr(row, "parent_account_id", "") or "").strip()
                or aid
            )
            seg_raw = str(getattr(row, "segment_code", "") or "").strip()
            struct_type = "COMMERCIAL" if seg_raw.upper() == "COMMERCIAL" else "PRIVATE"
            acct_meta[aid] = {
                "aid": aid,
                "tla_id": tla_id,
                "struct_type": struct_type,
                "cid": cid,
                "atype": str(getattr(row, "account_type_code", "") or "").strip(),
                "seg": seg_raw,
                "fp": str(getattr(row, "fixed_payment_code", "") or "").strip(),
                "inst": str(getattr(row, "institution_code", "") or "").strip(),
                "dd": _is_truthy(getattr(row, "direct_debit_flag", False)),
                "ti": _is_truthy(getattr(row, "travel_insurance_flag", False)),
                "open_date": _fmt_dt(
                    getattr(row, "open_date_dt", None) if has_open_dt else None,
                    getattr(row, "open_date", ""),
                ),
                "auto_st": str(getattr(row, "auto_status_code", "") or "").strip(),
                "man_st": str(getattr(row, "manual_status_code", "") or "").strip(),
                "ph": str(getattr(row, "payment_history", "") or "").strip().upper()[:24],
                "bal": round(bal, 2),
                "limit": round(_safe_float(getattr(row, "credit_limit_amt", 0.0)), 0),
                "cash_limit": round(_safe_float(getattr(row, "cash_limit_amt", 0.0)), 0),
                "_acct_kost_lvls": _extract_kost_levels(row),
            }
            if cid:
                owned_by_cust.setdefault(cid, []).append(aid)
                if cid not in cust_info:
                    cust_info[cid] = {
                        "name": cid,
                        "first_name": "",
                        "last_name": "",
                        "contact_id": "",
                        "branch": "",
                        "lang": "",
                        "gender": "",
                        "dob": "",
                    }

    # 4. Cards grouped by account & customer
    cards_by_acct: dict[str, list[dict[str, Any]]] = {}
    cards_by_cust: dict[str, list[dict[str, Any]]] = {}
    holders_by_acct: dict[str, set[str]] = {
        aid: ({m["cid"]} if m["cid"] else set()) for aid, m in acct_meta.items()
    }
    cohold_accts_by_cust: dict[str, list[str]] = {}
    cohold_seen: dict[str, set[str]] = {}

    if not bundle.cards.empty:
        for row in bundle.cards.itertuples(index=False):
            aid = str(getattr(row, "account_id", "") or "").strip()
            cid = str(getattr(row, "customer_id", "") or "").strip()
            owner_cid = acct_meta.get(aid, {}).get("cid", "")
            role = "OWNER" if (cid and cid == owner_cid) else "CO_HOLDER"
            h_fn = str(getattr(row, "holder_first_name", "") or "").strip()
            h_ln = str(getattr(row, "holder_family_name", "") or "").strip()
            holder_name = f"{h_fn} {h_ln}".strip() or cust_info.get(cid, {}).get("name", cid)
            if cid and cid not in cust_info:
                cust_info[cid] = {
                    "name": holder_name or cid,
                    "first_name": h_fn,
                    "last_name": h_ln,
                    "contact_id": "",
                    "branch": str(getattr(row, "branch_code", "") or "").strip(),
                    "lang": "",
                    "gender": "",
                    "dob": "",
                }
            chash = str(getattr(row, "card_number_hash", "") or "").strip()
            c_spend, c_txns = card_spend_map.get(chash, (0.0, 0))
            p_total_txns, p_last_txn = plastic_all_txns_map.get(chash, (c_txns, ""))
            explicit_ct = (
                str(getattr(row, "card_type_code", "") or "").strip().upper()
                or str(getattr(row, "card_hierarchy_type", "") or "").strip().upper()
            )
            explicit_kost = _extract_kost_levels(row)
            c_kost_id = str(getattr(row, "kost_id", "") or "").strip()
            c_parent_kost_id = str(getattr(row, "parent_kost_id", "") or "").strip()
            c_branch = str(getattr(row, "branch_code", "") or "").strip()
            c_issue = _fmt_dt(
                getattr(row, "issue_date_dt", None) if hasattr(row, "issue_date_dt") else None,
                getattr(row, "issue_date", ""),
            )
            p_valid_from = _fmt_dt(
                getattr(row, "valid_from_date_dt", None) if hasattr(row, "valid_from_date_dt") else None,
                getattr(row, "valid_from_date", ""),
            )
            p_valid_to = _fmt_dt(
                getattr(row, "valid_to_date_dt", None) if hasattr(row, "valid_to_date_dt") else None,
                getattr(row, "valid_to_date", ""),
            )
            p_id = str(getattr(row, "plastic_id", "") or "").strip()
            p_issue_nbr = str(getattr(row, "plastic_issue_nbr", "") or "").strip()
            p_style = str(getattr(row, "plastic_style_code", "") or "").strip()
            p_st = str(getattr(row, "plastic_status_code", "") or "").strip()
            p_prod_st = str(getattr(row, "production_status_code", "") or "").strip()
            p_virt = _is_truthy(getattr(row, "is_virtual", False))
            p_embosser = str(getattr(row, "embosser_name", "") or "").strip()
            plastic_obj = {
                "plastic_id": p_id,
                "issue_nbr": p_issue_nbr,
                "style": p_style,
                "prod_status": p_prod_st,
                "plastic_st": p_st,
                "virt": p_virt,
                "issue_date": c_issue,
                "valid_from": p_valid_from,
                "valid_to": p_valid_to,
                "embosser": p_embosser,
                "txns": p_total_txns,
                "org_txns": c_txns,
                "spend": c_spend,
                "last_txn": p_last_txn,
            }
            card_rec = {
                "id": str(getattr(row, "card_id", "") or "").strip(),
                "aid": aid,
                "cid": cid,
                "holder": holder_name or cid,
                "holder_first": h_fn or cust_info.get(cid, {}).get("first_name", ""),
                "holder_last": h_ln or cust_info.get(cid, {}).get("last_name", ""),
                "role": role,
                "card_type": explicit_ct if explicit_ct in _VALID_CARD_TYPES else "",
                "prod": str(getattr(row, "product", "") or "").strip(),
                "org": str(getattr(row, "card_organization_code", "") or "").strip(),
                "style": p_style,
                "plastic_id": p_id,
                "issue_nbr": p_issue_nbr,
                "prod_status": p_prod_st,
                "plastic_st": p_st,
                "valid_from": p_valid_from,
                "valid_to": p_valid_to,
                "branch": c_branch,
                "status": str(getattr(row, "card_status", "") or "").strip(),
                "virt": p_virt,
                "limit": round(_safe_float(getattr(row, "spending_limit_amt", 0.0)), 0),
                "avail": round(_safe_float(getattr(row, "available_amt", 0.0)), 0),
                "spend": c_spend,
                "txns": c_txns,
                "total_txns": p_total_txns,
                "last_txn": p_last_txn,
                "plastics": [plastic_obj],
                "_hash": chash,
                "_issue": c_issue,
                "_explicit_kost": explicit_kost,
                "_kost_id": c_kost_id,
                "_parent_kost_id": c_parent_kost_id,
            }
            if aid:
                cards_by_acct.setdefault(aid, []).append(card_rec)
                if cid:
                    holders_by_acct.setdefault(aid, set()).add(cid)
            if cid:
                cards_by_cust.setdefault(cid, []).append(card_rec)
                if aid and owner_cid and cid != owner_cid:
                    seen = cohold_seen.setdefault(cid, set())
                    if aid not in seen:
                        seen.add(aid)
                        cohold_accts_by_cust.setdefault(cid, []).append(aid)

    # 4b. Derive Swiss hierarchy per account:
    #     PRIVATE:    TLA -> Account (account_type_code: 0001=HAKA, 0002=2.KA, 0003=ZUKA; no KOST) -> Plastic
    #     COMMERCIAL: TLA -> KOST (up to 4 levels; explicit KOST cols or branch_code proxy) -> HAKA only (no 2.KA/ZUKA)
    acct_hier: dict[str, dict[str, Any]] = {}
    tot_haka = 0
    tot_2ka = 0
    tot_zuka = 0
    tot_kost = 0
    kost_explicit_accts = 0
    priv_tla_cnt = 0
    com_tla_cnt = 0

    for aid, m in acct_meta.items():
        stype = m["struct_type"]
        acct_role = resolve_account_type_card_role(m["atype"], stype)
        acards = cards_by_acct.get(aid, [])
        if stype == "COMMERCIAL":
            com_tla_cnt += 1
            acct_exp_kost = m.get("_acct_kost_lvls") or []
            adj_map = _resolve_kost_adjacency(acards)
            has_explicit_kost = (
                bool(acct_exp_kost)
                or bool(adj_map)
                or any(bool(c.get("_explicit_kost")) for c in acards)
            )
            kost_source = "explicit" if has_explicit_kost else "branch_proxy"
            if has_explicit_kost:
                kost_explicit_accts += 1
            owner_branch = cust_info.get(m["cid"], {}).get("branch", "") or next(
                (c["branch"] for c in acards if c["role"] == "OWNER" and c.get("branch")),
                next((c["branch"] for c in acards if c.get("branch")), "MAIN"),
            )
            for card in acards:
                card["card_type"] = "HAKA"
                if has_explicit_kost:
                    kid = card.get("_kost_id", "")
                    lvls = (
                        adj_map.get(kid)
                        or card.get("_explicit_kost")
                        or acct_exp_kost
                        or [card.get("branch") or owner_branch or "MAIN"]
                    )
                else:
                    cb = card.get("branch") or owner_branch or "MAIN"
                    # Nest non-owner regional branches as L3 Child KOST under L2 Owner HQ KOST
                    lvls = [owner_branch] if cb == owner_branch else [owner_branch, cb]
                card["_kost_lvls"] = lvls[:3]
                card["kost_path"] = " / ".join(lvls[:3])
            kost_tree, h_depth, kost_n = (
                _build_kost_tree(acards, kost_source, root_parent_code=m["tla_id"])
                if acards
                else ([], 1, 0)
            )
            max_levels = 4
            tot_kost += kost_n
        else:
            priv_tla_cnt += 1
            kost_source = "none"
            kost_tree = []
            kost_n = 0
            h_depth = 2 if acards else 1
            max_levels = 2
            owner_cards = [c for c in acards if c["role"] == "OWNER"]
            # Fallback main card (HAKA) only when account_type_code is blank/unmapped
            owner_sorted = sorted(
                owner_cards,
                key=lambda c: (
                    1 if c["virt"] else 0,
                    _CARD_STATUS_RANK.get(c["status"], 3),
                    c.get("_issue") or "9999-99-99",
                    c["id"],
                ),
            )
            haka_id = owner_sorted[0]["id"] if owner_sorted else ""
            for card in acards:
                card["kost_path"] = ""
                if card["card_type"] in _VALID_CARD_TYPES:
                    continue
                if acct_role in _VALID_CARD_TYPES:
                    card["card_type"] = acct_role
                elif card["role"] != "OWNER":
                    card["card_type"] = "ZUKA"
                elif card["id"] == haka_id:
                    card["card_type"] = "HAKA"
                else:
                    card["card_type"] = "2.KA"

        c_counts = {
            "HAKA": sum(1 for c in acards if c["card_type"] == "HAKA"),
            "2.KA": sum(1 for c in acards if c["card_type"] == "2.KA"),
            "ZUKA": sum(1 for c in acards if c["card_type"] == "ZUKA"),
        }
        tot_haka += c_counts["HAKA"]
        tot_2ka += c_counts["2.KA"]
        tot_zuka += c_counts["ZUKA"]
        acct_hier[aid] = {
            "struct_type": stype,
            "atype_role": acct_role,
            "tla_id": m["tla_id"],
            "hierarchy_depth": h_depth,
            "max_levels": max_levels,
            "kost_source": kost_source,
            "kost_n": kost_n,
            "kost_tree": kost_tree,
            "card_counts": c_counts,
        }

    # 5. Exact portfolio-wide customer & structure metrics (never distorted by sampling)
    all_cids = set(cust_info.keys()) | set(owned_by_cust.keys()) | set(cards_by_cust.keys())
    owner_cids = {cid for cid, aids in owned_by_cust.items() if aids}
    coholder_only_cids = {cid for cid in all_cids if cid not in owner_cids and cohold_accts_by_cust.get(cid)}
    multi_acct_cids: set[str] = set()
    multi_struct_cids: set[str] = set()

    for cid in all_cids:
        o_aids = owned_by_cust.get(cid, [])
        c_aids = cohold_accts_by_cust.get(cid, [])
        linked_aids = list(dict.fromkeys(o_aids + c_aids))
        acct_n = len(linked_aids)
        struct_cards_n = sum(len(cards_by_acct.get(aid, [])) for aid in linked_aids)
        own_cards_n = len(cards_by_cust.get(cid, []))
        other_holders = {
            h for aid in linked_aids for h in holders_by_acct.get(aid, set()) if h != cid
        }
        if acct_n > 1:
            multi_acct_cids.add(cid)
        if acct_n > 1 or struct_cards_n > 1 or own_cards_n > 1 or len(other_holders) > 0 or len(c_aids) > 0:
            multi_struct_cids.add(cid)

    # Full-dataset 1:1 primary customer -> primary segment & customer-level metrics (never distorted by sampling)
    rule_blocks = _extract_account_rule_blocks(bundle, preds.index)
    primary_seg_by_cid: dict[str, str] = {}
    primary_rule_seg_by_cid: dict[str, str] = {}
    rule_metrics_by_cid: dict[str, dict[str, Any]] = {}
    cust_summary_by_cid: dict[str, dict[str, Any]] = {}
    stress_pay_full = {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}
    for cid in sorted(all_cids):
        o_aids = owned_by_cust.get(cid, [])
        c_aids = cohold_accts_by_cust.get(cid, [])
        pool_aids = o_aids if o_aids else c_aids
        if not pool_aids:
            continue

        def _aid_rank(aid_key: str) -> tuple[int, float]:
            if aid_key not in preds.index:
                return (0, 0.0)
            p_r = preds.loc[aid_key]
            sev = _PAY_SEVERITY.get(str(p_r["payment_class"]), 0) * 10 + _TRAJ_SEVERITY.get(
                str(p_r["trajectory_class"]), 0
            )
            sp_v = float(ctx.loc[aid_key, "mean_cycle_spend_chf"]) if aid_key in ctx.index else 0.0
            return (sev, sp_v)

        lead_aid = max(pool_aids, key=_aid_rank)
        primary_seg_by_cid[cid] = (
            str(preds.loc[lead_aid, "customer_segment"])
            if lead_aid in preds.index
            else "DINING_EVERYDAY"
        )
        r_seg, r_met = _summarize_rule_pool(pool_aids, rule_blocks)
        primary_rule_seg_by_cid[cid] = r_seg
        rule_metrics_by_cid[cid] = r_met

        valid_pool = [a for a in pool_aids if a in preds.index]
        c_pay = (
            max((str(preds.loc[a, "payment_class"]) for a in valid_pool), key=lambda x: _PAY_SEVERITY.get(x, 0))
            if valid_pool
            else "TRANSACTOR"
        )
        c_tr = (
            max((str(preds.loc[a, "trajectory_class"]) for a in valid_pool), key=lambda x: _TRAJ_SEVERITY.get(x, 0))
            if valid_pool
            else "STABLE"
        )
        c_sp = str(preds.loc[lead_aid, "spend_persona"]) if lead_aid in preds.index else "EVERYDAY_DOMESTIC"
        raw_fp = str(ctx.loc[lead_aid, "fixed_payment_code"]) if lead_aid in ctx.index else acct_meta.get(lead_aid, {}).get("fp", "FULL")
        c_fp = raw_fp if raw_fp in {"FULL", "MINP"} else "FULL"
        c_spend = round(
            sum(float(ctx.loc[a, "mean_cycle_spend_chf"]) for a in pool_aids if a in ctx.index), 1
        )
        c_limit = round(
            sum(float(ctx.loc[a, "credit_limit_amt"]) for a in pool_aids if a in ctx.index), 0
        )
        at_churn = bool(
            any(
                str(preds.loc[a, "trajectory_class"]) == "SILENT_ATTRITION"
                or str(preds.loc[a, "customer_segment"]) == "DECLINING_ACTIVITY"
                for a in valid_pool
            )
            or float(r_met.get("spend_trend", 0.0)) <= RULE_DECLINING_SPEND_TREND
            or float(r_met.get("days_since_last_txn", 0.0)) > RULE_INACTIVE_RECENCY_DAYS
        )
        is_cust_watch = bool(
            at_churn
            or c_tr == "EMERGING_STRESS"
            or c_pay == "DELINQUENT_DISTRESSED"
        )
        if o_aids:
            c_tok_cnt = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[0] for a in o_aids)
            c_card_cnt = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[1] for a in o_aids)
            c_tok_spend = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[2] for a in o_aids)
            c_card_spend = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[3] for a in o_aids)
        else:
            own_hashes = [
                h
                for h in dict.fromkeys(c_rec.get("_hash", "") for c_rec in cards_by_cust.get(cid, []))
                if h
            ]
            p_tok_cnt = sum(plastic_tok_stats.get(h, (0, 0, 0.0, 0.0))[0] for h in own_hashes)
            p_card_cnt = sum(plastic_tok_stats.get(h, (0, 0, 0.0, 0.0))[1] for h in own_hashes)
            if (p_tok_cnt + p_card_cnt) > 0:
                c_tok_cnt = p_tok_cnt
                c_card_cnt = p_card_cnt
                c_tok_spend = sum(plastic_tok_stats.get(h, (0, 0, 0.0, 0.0))[2] for h in own_hashes)
                c_card_spend = sum(plastic_tok_stats.get(h, (0, 0, 0.0, 0.0))[3] for h in own_hashes)
            else:
                c_tok_cnt = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[0] for a in c_aids)
                c_card_cnt = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[1] for a in c_aids)
                c_tok_spend = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[2] for a in c_aids)
                c_card_spend = sum(acct_tok_stats.get(a, (0, 0, 0.0, 0.0))[3] for a in c_aids)
        c_tok_used = bool(c_tok_cnt > 0)
        c_tok_status = TOKEN_USED_LABEL if c_tok_used else CARD_USED_LABEL
        all_linked_aids = o_aids + c_aids
        valid_linked = [a for a in all_linked_aids if a in preds.index]
        worst_pay_all = (
            max(
                (str(preds.loc[a, "payment_class"]) for a in valid_linked),
                key=lambda x: _PAY_SEVERITY.get(x, 0),
            )
            if valid_linked
            else "TRANSACTOR"
        )
        worst_tr_all = (
            max(
                (str(preds.loc[a, "trajectory_class"]) for a in valid_linked),
                key=lambda x: _TRAJ_SEVERITY.get(x, 0),
            )
            if valid_linked
            else "STABLE"
        )
        all_closed_all = all(
            acct_meta.get(a, {}).get("man_st", "").upper() == "CLOS" for a in all_linked_aids
        )
        util_peak_all = round(
            max(
                (float(feat.loc[a, "median_utilization"]) for a in valid_linked if a in feat.index),
                default=0.0,
            ),
            3,
        )
        late_max_all = round(
            max(
                (float(feat.loc[a, "missed_or_late_rate"]) for a in valid_linked if a in feat.index),
                default=0.0,
            ),
            3,
        )
        is_hidden_all = any(
            (
                str(ctx.loc[a, "fixed_payment_code"])
                if a in ctx.index
                else acct_meta.get(a, {}).get("fp", "FULL")
            )
            == "FULL"
            and (str(preds.loc[a, "payment_class"]) if a in preds.index else "TRANSACTOR")
            in stress_pay_full
            for a in all_linked_aids
        )
        pool_cards_all = [c_it for a in pool_aids for c_it in cards_by_acct.get(a, [])]
        all_cards_all = [c_it for a in all_linked_aids for c_it in cards_by_acct.get(a, [])]
        fb_lead_prod = str(ctx.loc[lead_aid, "product"]) if lead_aid in ctx.index else "Classic"
        lead_prod_fb, _ = resolve_primary_card_product(
            cards_by_acct.get(lead_aid, []), fallback=fb_lead_prod
        )
        c_prod_sum, _ = resolve_primary_card_product(
            pool_cards_all if pool_cards_all else all_cards_all, fallback=lead_prod_fb
        )
        c_top_cat_sum, c_hotel_share_sum = pool_spend_preferences(
            pool_aids if pool_aids else all_linked_aids,
            acct_spend_prefs,
        )
        c_fx_sum = max(
            (float(feat.loc[a, "fx_txn_share"]) for a in valid_linked if a in feat.index),
            default=0.0,
        )
        c_payr_sum = (
            min(float(feat.loc[a, "median_pay_ratio"]) for a in valid_linked if a in feat.index)
            if any(a in feat.index for a in valid_linked)
            else None
        )
        c_ti_sum = any(bool(acct_meta.get(a, {}).get("ti", False)) for a in all_linked_aids)
        c_ph_sum = "".join(acct_meta.get(a, {}).get("ph", "") for a in all_linked_aids)[:24]
        c_fam_sum = any(
            acct_meta.get(a, {}).get("struct_type") != "COMMERCIAL" for a in all_linked_aids
        ) and (
            len(all_cards_all) > 1
            or len(all_linked_aids) > 1
            or any(len(holders_by_acct.get(a, set())) > 1 for a in all_linked_aids)
        )
        c_strat_sum = derive_card_product_strategy(
            product=c_prod_sum,
            customer_segment=primary_seg_by_cid[cid],
            payment_class=worst_pay_all,
            spend_persona=c_sp,
            trajectory_class=worst_tr_all,
            utilization=util_peak_all,
            missed_or_late_rate=late_max_all,
            fixed_payment_code="FULL" if is_hidden_all else c_fp,
            is_closed=all_closed_all,
            fx_txn_share=c_fx_sum,
            hotel_spend_share=c_hotel_share_sum,
            has_travel_insurance=c_ti_sum,
            has_family_cards=c_fam_sum,
            top_spend_category=c_top_cat_sum,
            payment_ratio=c_payr_sum,
            payment_history=c_ph_sum,
        )
        cust_summary_by_cid[cid] = {
            "name": cust_info.get(cid, {}).get("name", cid),
            "fp": c_fp,
            "pay": c_pay,
            "sp": c_sp,
            "tr": c_tr,
            "spend": c_spend,
            "limit": c_limit,
            "churn_risk": at_churn,
            "watch": is_cust_watch,
            "hidden_risk": bool(c_fp == "FULL" and c_pay in stress_pay_full),
            "silent_good": bool(c_fp == "MINP" and c_pay == "TRANSACTOR"),
            "risk_level": c_strat_sum["risk_level"],
            "upgrade_target_product": c_strat_sum["upgrade_target_product"],
            "token_used": c_tok_used,
            "token_status": c_tok_status,
            "token_used_txns": int(c_tok_cnt),
            "card_used_txns": int(c_card_cnt),
            "token_used_spend_chf": round(float(c_tok_spend), 1),
            "card_used_spend_chf": round(float(c_card_spend), 1),
        }

    acct_rule_seg_map: dict[str, str] = {}
    rule_metrics_by_aid: dict[str, dict[str, Any]] = {}
    for aid_raw in preds.index:
        aid_s = str(aid_raw)
        a_seg, a_met = _summarize_rule_pool([aid_s], rule_blocks)
        owner_cid = acct_meta.get(aid_s, {}).get("cid", "")
        acct_rule_seg_map[aid_s] = primary_rule_seg_by_cid.get(owner_cid, a_seg)
        rule_metrics_by_aid[aid_s] = a_met

    closed_accts_cnt = sum(1 for m in acct_meta.values() if m.get("man_st", "").upper() == "CLOS")
    active_accts_cnt = len(acct_meta) - closed_accts_cnt
    all_card_recs = [c for lst in cards_by_acct.values() for c in lst]
    active_plastics_cnt = sum(1 for c in all_card_recs if c.get("prod_status", "").upper() == "PROD")
    destroyed_plastics_cnt = sum(
        1 for c in all_card_recs if c.get("prod_status", "").upper() == "DEST" or c.get("plastic_st", "").upper() == "CANI"
    )
    plastics_with_txns_cnt = sum(1 for c in all_card_recs if int(c.get("total_txns", 0)) > 0)

    portfolio_struct_kpis = {
        "total_customers": len(all_cids),
        "segmented_customers": len(primary_seg_by_cid),
        "owner_customers": len(owner_cids),
        "coholder_only_customers": len(coholder_only_cids),
        "multi_account_customers": len(multi_acct_cids),
        "multi_structure_customers": len(multi_struct_cids),
        "multi_card_accounts": sum(1 for aids in cards_by_acct.values() if len(aids) > 1),
        "shared_accounts": sum(1 for hs in holders_by_acct.values() if len(hs) > 1),
        "total_cards": len(bundle.cards),
        "total_plastics": len(bundle.cards),
        "active_plastics_count": active_plastics_cnt,
        "destroyed_plastics_count": destroyed_plastics_cnt,
        "plastics_with_txns_count": plastics_with_txns_cnt,
        "active_accounts_count": active_accts_cnt,
        "closed_accounts_count": closed_accts_cnt,
        "private_tla_count": priv_tla_cnt,
        "commercial_tla_count": com_tla_cnt,
        "haka_count": tot_haka,
        "second_card_count": tot_2ka,
        "zuka_count": tot_zuka,
        "kost_count": tot_kost,
        "kost_explicit_accounts": kost_explicit_accts,
    }

    # 6. Per-account enrichment map for accounts_list
    acct_link_meta: dict[str, dict[str, Any]] = {}
    for aid, m in acct_meta.items():
        cid = m["cid"]
        c_linked = len(owned_by_cust.get(cid, [])) + len(cohold_accts_by_cust.get(cid, [])) if cid else 0
        acards_for_meta = cards_by_acct.get(aid, [])
        c_cards = len(acards_for_meta)
        c_holders = len(holders_by_acct.get(aid, set()))
        ah = acct_hier[aid]
        owner_ci = cust_info.get(cid, {})
        a_tok_cnt, a_card_cnt, _, _ = acct_tok_stats.get(aid, (0, 0, 0.0, 0.0))
        a_tok_used = bool(a_tok_cnt > 0)
        fb_acct_prod = str(ctx.loc[aid, "product"]) if aid in ctx.index else "Classic"
        a_card_prod, a_card_prods = resolve_primary_card_product(acards_for_meta, fallback=fb_acct_prod)
        acct_link_meta[aid] = {
            "cid": cid,
            "cname": owner_ci.get("name", cid),
            "first_name": owner_ci.get("first_name", ""),
            "last_name": owner_ci.get("last_name", ""),
            "contact_id": owner_ci.get("contact_id", ""),
            "card_ids": [c["id"] for c in acards_for_meta if c.get("id")],
            "plastic_ids": [c["plastic_id"] for c in acards_for_meta if c.get("plastic_id")],
            "holder_pairs": [
                [c.get("holder_first", ""), c.get("holder_last", "")]
                for c in acards_for_meta
                if c.get("holder_first") or c.get("holder_last")
            ],
            "card_product": a_card_prod,
            "card_products": a_card_prods,
            "atype": m["atype"],
            "atype_role": ah["atype_role"],
            "bal": m["bal"],
            "is_closed": m.get("man_st", "").upper() == "CLOS",
            "cards_n": c_cards,
            "holders_n": c_holders,
            "cust_accts_n": c_linked,
            "multi_struct": bool(c_linked > 1 or c_cards > 1 or c_holders > 1),
            "struct_type": ah["struct_type"],
            "tla_id": ah["tla_id"],
            "hierarchy_depth": ah["hierarchy_depth"],
            "card_counts": ah["card_counts"],
            "kost_n": ah["kost_n"],
            "kost_source": ah["kost_source"],
            "ph": m.get("ph", ""),
            "token_used": a_tok_used,
            "token_status": TOKEN_USED_LABEL if a_tok_used else CARD_USED_LABEL,
            "token_used_txns": int(a_tok_cnt),
            "card_used_txns": int(a_card_cnt),
            "ti": bool(m.get("ti", False)),
            "top_spend_category": str(acct_spend_prefs.get(aid, {}).get("top_spend_category") or ""),
            "hotel_spend_share": float(acct_spend_prefs.get(aid, {}).get("hotel_spend_share") or 0.0),
        }

    # 7. Customer drill-down records for all customers linked to sampled accounts
    sample_aids = {str(aid) for aid in sample_idx}
    selected_cids: set[str] = set()
    for aid in sample_aids:
        m = acct_meta.get(aid)
        if m and m["cid"]:
            selected_cids.add(m["cid"])
        for h in holders_by_acct.get(aid, set()):
            selected_cids.add(h)

    stress_pay = {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}
    customers_list: list[dict[str, Any]] = []

    def _acct_pred_summary(aid: str) -> dict[str, Any]:
        if aid not in preds.index:
            m = acct_meta.get(aid, {})
            return {
                "seg6": "DINING_EVERYDAY",
                "seg6_c": 0.0,
                "sec6": "",
                "pay": "TRANSACTOR",
                "pay_c": 0.0,
                "sp": "EVERYDAY_DOMESTIC",
                "sp_c": 0.0,
                "tr": "STABLE",
                "tr_c": 0.0,
                "out": False,
                "spend": 0.0,
                "limit": m.get("limit", 0.0),
                "util": 0.0,
                "payr": 1.0,
                "late": 0.0,
                "fx": 0.0,
                "fp": m.get("fp", "FULL"),
                "why": "",
            }
        p_row = preds.loc[aid]
        c_row = ctx.loc[aid]
        f_row = feat.loc[aid]
        return {
            "seg6": str(p_row["customer_segment"]),
            "seg6_c": round(float(p_row["segment_conf"]), 3),
            "sec6": str(p_row["secondary_segments"]),
            "pay": str(p_row["payment_class"]),
            "pay_c": round(float(p_row["payment_conf"]), 3),
            "sp": str(p_row["spend_persona"]),
            "sp_c": round(float(p_row["spend_conf"]), 3),
            "tr": str(p_row["trajectory_class"]),
            "tr_c": round(float(p_row["trajectory_conf"]), 3),
            "out": bool(p_row["is_outlier"]),
            "spend": round(float(c_row["mean_cycle_spend_chf"]), 1),
            "limit": round(float(c_row["credit_limit_amt"]), 0),
            "util": round(float(f_row["median_utilization"]), 3),
            "payr": round(float(f_row["median_pay_ratio"]), 3),
            "late": round(float(f_row["missed_or_late_rate"]), 3),
            "fx": round(float(f_row["fx_txn_share"]), 3),
            "fp": str(c_row["fixed_payment_code"]),
            "why": _plain_why(p_row, f_row),
        }

    for cid in sorted(selected_cids):
        ci = cust_info.get(
            cid,
            {
                "name": cid,
                "first_name": "",
                "last_name": "",
                "contact_id": "",
                "branch": "",
                "lang": "",
                "gender": "",
                "dob": "",
            },
        )
        o_aids = owned_by_cust.get(cid, [])
        c_aids = cohold_accts_by_cust.get(cid, [])
        linked_pairs: list[tuple[str, str]] = [(aid, "OWNER") for aid in o_aids] + [
            (aid, "CO_HOLDER") for aid in c_aids
        ]
        if not linked_pairs:
            continue

        structures: list[dict[str, Any]] = []
        acct_summaries: list[tuple[str, str, dict[str, Any]]] = []
        all_cards_in_structs: list[dict[str, Any]] = []
        other_holders: set[str] = set()
        seg_codes: set[str] = set()
        fp_codes_set: set[str] = set()

        for aid, rel in linked_pairs:
            m = acct_meta.get(aid, {})
            ah = acct_hier.get(aid, {})
            ps = _acct_pred_summary(aid)
            acards = [
                {k: v for k, v in card.items() if k != "aid" and not k.startswith("_")}
                for card in cards_by_acct.get(aid, [])
            ]
            all_cards_in_structs.extend(acards)
            for h in holders_by_acct.get(aid, set()):
                if h != cid:
                    other_holders.add(h)
            if m.get("seg"):
                seg_codes.add(m["seg"])
            fp_v = ps["fp"] or m.get("fp", "")
            if fp_v:
                fp_codes_set.add(fp_v)
            owner_cid = m.get("cid", "")
            acct_is_closed = m.get("man_st", "").upper() == "CLOS"
            acct_plastic_txns = sum(int(card.get("total_txns", 0)) for card in acards)
            fb_s_prod = str(ctx.loc[aid, "product"]) if aid in ctx.index else "Classic"
            s_card_prod, s_card_prods = resolve_primary_card_product(acards, fallback=fb_s_prod)
            s_pref = acct_spend_prefs.get(aid, {})
            s_cc = ah.get("card_counts", {"HAKA": 0, "2.KA": 0, "ZUKA": 0})
            s_has_fam = ah.get("struct_type", "PRIVATE") != "COMMERCIAL" and (
                len(acards) > 1
                or len(holders_by_acct.get(aid, set())) > 1
                or int(s_cc.get("2.KA", 0)) > 0
                or int(s_cc.get("ZUKA", 0)) > 0
            )
            s_strat = derive_card_product_strategy(
                product=s_card_prod,
                customer_segment=ps["seg6"],
                payment_class=ps["pay"],
                spend_persona=ps["sp"],
                trajectory_class=ps["tr"],
                utilization=ps["util"],
                missed_or_late_rate=ps["late"],
                fixed_payment_code=fp_v or "FULL",
                is_closed=acct_is_closed,
                fx_txn_share=ps["fx"],
                hotel_spend_share=float(s_pref.get("hotel_spend_share") or 0.0),
                has_travel_insurance=bool(m.get("ti", False)),
                has_family_cards=s_has_fam,
                top_spend_category=str(s_pref.get("top_spend_category") or ""),
                payment_ratio=ps["payr"],
                payment_history=m.get("ph", ""),
            )
            structures.append({
                "aid": aid,
                "tla_id": ah.get("tla_id", aid),
                "struct_type": ah.get("struct_type", "PRIVATE"),
                "hierarchy_depth": ah.get("hierarchy_depth", 2),
                "max_levels": ah.get("max_levels", 2),
                "kost_source": ah.get("kost_source", "none"),
                "kost_n": ah.get("kost_n", 0),
                "kost_tree": ah.get("kost_tree", []),
                "card_counts": ah.get("card_counts", {"HAKA": 0, "2.KA": 0, "ZUKA": 0}),
                "rel": rel,
                "owner_cid": owner_cid,
                "owner_name": cust_info.get(owner_cid, {}).get("name", owner_cid),
                "atype": m.get("atype", ""),
                "atype_role": ah.get("atype_role", ""),
                "seg": m.get("seg", ""),
                "fp": fp_v,
                "inst": m.get("inst", ""),
                "dd": bool(m.get("dd", False)),
                "ti": bool(m.get("ti", False)),
                "open_date": m.get("open_date", ""),
                "auto_st": m.get("auto_st", ""),
                "man_st": m.get("man_st", ""),
                "ph": m.get("ph", ""),
                "is_closed": acct_is_closed,
                "plastic_txns": acct_plastic_txns,
                "acct_level_txns": acct_non_plastic_txns.get(aid, 0),
                "bal": m.get("bal", 0.0),
                "limit": ps["limit"],
                "cash_limit": m.get("cash_limit", 0.0),
                "spend": ps["spend"],
                "util": ps["util"],
                "payr": ps["payr"],
                "late": ps["late"],
                "seg6": ps["seg6"],
                "seg6_c": ps["seg6_c"],
                "sec6": ps["sec6"],
                "pay": ps["pay"],
                "pay_c": ps["pay_c"],
                "sp": ps["sp"],
                "sp_c": ps["sp_c"],
                "tr": ps["tr"],
                "tr_c": ps["tr_c"],
                "out": ps["out"],
                "why": ps["why"],
                "card_product": s_strat["current_product"],
                "card_products": s_card_prods,
                "upgrade_target_product": s_strat["upgrade_target_product"],
                "risk_level": s_strat["risk_level"],
                "risk": s_strat["risk"],
                "opportunity": s_strat["opportunity"],
                "risk_or_opportunity": s_strat["risk_or_opportunity"],
                "suggested_offers": list(s_strat["suggested_offers"]),
                "campaign_offer": s_strat["campaign_offer"],
                "retention_upsell_strategy": s_strat["retention_upsell_strategy"],
                "cards": acards,
            })
            acct_summaries.append((aid, rel, ps))

        owned_structs = [s for s in structures if s["rel"] == "OWNER"]
        primary_pool = owned_structs if owned_structs else structures
        # Sort primary pool by risk severity then monthly spend descending
        primary_sorted = sorted(
            primary_pool,
            key=lambda s: (
                _PAY_SEVERITY.get(s["pay"], 0) * 10 + _TRAJ_SEVERITY.get(s["tr"], 0),
                s["spend"],
            ),
            reverse=True,
        )
        lead = primary_sorted[0]

        worst_pay = max(
            (s["pay"] for s in structures),
            key=lambda x: _PAY_SEVERITY.get(x, 0),
        )
        worst_tr = max(
            (s["tr"] for s in structures),
            key=lambda x: _TRAJ_SEVERITY.get(x, 0),
        )
        all_seg6: list[str] = []
        for s in sorted(
            structures,
            key=lambda x: (
                _PAY_SEVERITY.get(x["pay"], 0) * 10 + _TRAJ_SEVERITY.get(x["tr"], 0),
                x["spend"],
            ),
            reverse=True,
        ):
            if s["seg6"] not in all_seg6:
                all_seg6.append(s["seg6"])

        own_cards = cards_by_cust.get(cid, [])
        if owned_structs:
            tot_spend = round(sum(s["spend"] for s in owned_structs), 1)
            tot_limit = round(sum(s["limit"] for s in owned_structs), 0)
            tot_bal = round(sum(s["bal"] for s in owned_structs), 2)
        else:
            tot_spend = round(sum(s["spend"] for s in structures), 1)
            own_card_lim = sum(c["limit"] for c in own_cards)
            tot_limit = round(own_card_lim if own_card_lim > 0 else sum(s["limit"] for s in structures), 0)
            tot_bal = round(sum(s["bal"] for s in structures), 2)

        acct_n = len(structures)
        owned_n = len(o_aids)
        cohold_n = len(c_aids)
        own_cards_n = len(own_cards)
        struct_cards_n = len(all_cards_in_structs)
        coholders_n = len(other_holders)
        has_virt = any(c["virt"] for c in all_cards_in_structs)
        has_phys = any(not c["virt"] for c in all_cards_in_structs)
        multi_acct = acct_n > 1
        multi_card = struct_cards_n > 1 or own_cards_n > 1
        has_coholders = coholders_n > 0 or cohold_n > 0
        multi_struct = multi_acct or multi_card or has_coholders

        cust_card_counts = {
            "HAKA": sum(s["card_counts"]["HAKA"] for s in structures),
            "2.KA": sum(s["card_counts"]["2.KA"] for s in structures),
            "ZUKA": sum(s["card_counts"]["ZUKA"] for s in structures),
        }
        cust_kost_n = sum(s["kost_n"] for s in structures)
        cust_struct_types = sorted({s["struct_type"] for s in structures})

        struct_tags: list[str] = []
        if acct_n > 1:
            struct_tags.append(f"{acct_n} Accounts")
        if "COMMERCIAL" in cust_struct_types:
            struct_tags.append(f"Commercial TLA · {cust_kost_n} KOST" if cust_kost_n > 0 else "Commercial TLA")
        if owned_n > 0 and cohold_n > 0:
            struct_tags.append("Owner + Co-Holder")
        elif owned_n == 0 and cohold_n > 0:
            struct_tags.append("Co-Holder Only")
        if cust_card_counts["2.KA"] > 0:
            struct_tags.append(f"{cust_card_counts['2.KA']}× 2.KA")
        if cust_card_counts["ZUKA"] > 0:
            struct_tags.append(f"{cust_card_counts['ZUKA']}× ZUKA")
        if struct_cards_n > 1:
            struct_tags.append(f"{struct_cards_n} Cards")
        if has_phys and has_virt:
            struct_tags.append("Physical + Virtual")
        elif has_virt:
            struct_tags.append("Virtual Card")
        if coholders_n > 0:
            struct_tags.append(f"{coholders_n + 1} Holders")
        if "PRIVATE" in seg_codes and "COMMERCIAL" in seg_codes:
            struct_tags.append("Private + Commercial")
        if "FULL" in fp_codes_set and "MINP" in fp_codes_set:
            struct_tags.append("Mixed Contracts")
        if len(all_seg6) > 1:
            struct_tags.append(f"{len(all_seg6)} Segments")

        is_watch = any(
            s["tr"] in {"EMERGING_STRESS", "SILENT_ATTRITION"} or s["pay"] == "DELINQUENT_DISTRESSED"
            for s in structures
        )
        is_hidden = any(s["fp"] == "FULL" and s["pay"] in stress_pay for s in structures)
        is_out = any(s["out"] for s in structures)
        all_closed_flag = all(s["is_closed"] for s in structures)
        cust_util_peak = round(max(s["util"] for s in structures), 3)
        cust_late_max = round(max(s["late"] for s in structures), 3)
        pool_cards = [c_item for s in primary_pool for c_item in s["cards"]]
        c_primary_prod, _ = resolve_primary_card_product(
            pool_cards if pool_cards else all_cards_in_structs,
            fallback=lead.get("card_product", "Classic"),
        )
        _, c_all_prods = resolve_primary_card_product(
            all_cards_in_structs
            if all_cards_in_structs
            else [{"product": s.get("card_product", "Classic")} for s in structures],
            fallback=c_primary_prod,
        )
        c_top_cat, c_hotel_share = pool_spend_preferences(
            [s["aid"] for s in primary_pool],
            acct_spend_prefs,
        )
        c_fx_peak = round(max((float(ps["fx"]) for _, _, ps in acct_summaries), default=0.0), 3)
        c_payr_min = round(min(s["payr"] for s in structures), 3)
        c_has_ti = any(bool(s["ti"]) for s in structures)
        c_ph_all = "".join(str(s.get("ph") or "") for s in structures)[:24]
        c_has_fam = any(s["struct_type"] != "COMMERCIAL" for s in structures) and (
            multi_card
            or has_coholders
            or cust_card_counts["2.KA"] > 0
            or cust_card_counts["ZUKA"] > 0
        )
        c_strat = derive_card_product_strategy(
            product=c_primary_prod,
            customer_segment=lead["seg6"],
            payment_class=worst_pay,
            spend_persona=lead["sp"],
            trajectory_class=worst_tr,
            utilization=cust_util_peak,
            missed_or_late_rate=cust_late_max,
            fixed_payment_code="FULL" if is_hidden else (lead["fp"] or "FULL"),
            is_closed=all_closed_flag,
            fx_txn_share=c_fx_peak,
            hotel_spend_share=c_hotel_share,
            has_travel_insurance=c_has_ti,
            has_family_cards=c_has_fam,
            top_spend_category=c_top_cat,
            payment_ratio=c_payr_min,
            payment_history=c_ph_all,
        )

        cs_tok = cust_summary_by_cid.get(cid, {})
        c_tok_flag = bool(cs_tok.get("token_used", False))
        c_hidden_flag = bool(cs_tok.get("hidden_risk", is_hidden))
        c_silent_flag = bool(cs_tok.get("silent_good", False))
        customers_list.append({
            "cid": cid,
            "name": ci["name"],
            "first_name": ci.get("first_name", ""),
            "last_name": ci.get("last_name", ""),
            "contact_id": ci.get("contact_id", ""),
            "branch": ci["branch"],
            "lang": ci["lang"],
            "gender": ci["gender"],
            "dob": ci["dob"],
            "owned_n": owned_n,
            "cohold_n": cohold_n,
            "acct_n": acct_n,
            "own_cards_n": own_cards_n,
            "struct_cards_n": struct_cards_n,
            "coholders_n": coholders_n,
            "has_virtual": has_virt,
            "multi_acct": multi_acct,
            "multi_card": multi_card,
            "has_coholders": has_coholders,
            "multi_struct": multi_struct,
            "struct_types": cust_struct_types,
            "card_counts": cust_card_counts,
            "kost_n": cust_kost_n,
            "struct_tags": struct_tags,
            "spend": tot_spend,
            "limit": tot_limit,
            "bal": tot_bal,
            "util": cust_util_peak,
            "payr": round(min(s["payr"] for s in structures), 3),
            "late": cust_late_max,
            "seg6": lead["seg6"],
            "seg6_c": lead["seg6_c"],
            "all_seg6": all_seg6,
            "rule_seg": primary_rule_seg_by_cid.get(cid, "OTHERS"),
            "rule_metrics": rule_metrics_by_cid.get(cid, {}),
            "pay": worst_pay,
            "pay_c": lead["pay_c"],
            "sp": lead["sp"],
            "sp_c": lead["sp_c"],
            "tr": worst_tr,
            "tr_c": lead["tr_c"],
            "fp_codes": sorted(fp_codes_set),
            "watch": is_watch,
            "hidden": c_hidden_flag,
            "silent": c_silent_flag,
            "out": is_out,
            "all_closed": all_closed_flag,
            "has_closed": any(s["is_closed"] for s in structures),
            "token_used": c_tok_flag,
            "token_status": str(cs_tok.get("token_status", TOKEN_USED_LABEL if c_tok_flag else CARD_USED_LABEL)),
            "token_used_txns": int(cs_tok.get("token_used_txns", 0)),
            "card_used_txns": int(cs_tok.get("card_used_txns", 0)),
            "token_used_spend_chf": float(cs_tok.get("token_used_spend_chf", 0.0)),
            "card_used_spend_chf": float(cs_tok.get("card_used_spend_chf", 0.0)),
            "card_product": c_strat["current_product"],
            "card_products": c_all_prods,
            "upgrade_target_product": c_strat["upgrade_target_product"],
            "risk_level": c_strat["risk_level"],
            "risk": c_strat["risk"],
            "opportunity": c_strat["opportunity"],
            "risk_or_opportunity": c_strat["risk_or_opportunity"],
            "suggested_offers": list(c_strat["suggested_offers"]),
            "campaign_offer": c_strat["campaign_offer"],
            "retention_upsell_strategy": c_strat["retention_upsell_strategy"],
            "why": lead["why"],
            "structures": structures,
        })

    return (
        portfolio_struct_kpis,
        acct_link_meta,
        customers_list,
        primary_seg_by_cid,
        primary_rule_seg_by_cid,
        acct_rule_seg_map,
        rule_metrics_by_cid,
        rule_metrics_by_aid,
        cust_summary_by_cid,
    )


_CHANNEL_ORDER: tuple[str, ...] = (
    "In-Store POS",
    "Online & E-Commerce",
    "TWINT & Mobile",
    "Cross-Border & FX",
)

CARD_TIER_ORDER: tuple[str, ...] = ("Classic", "Gold", "Platinum")

CHURN_RISK_DEFINITION: str = (
    "Sustained spend/frequency drop (Silent Attrition or >=30% spend decline) or >90 days inactive"
)

REVENUE_FORMULA_NOTE: str = (
    "Segment Revenue ÷ Distinct Customers in Segment "
    "(Billed Interest 1010 + Card/General Fees 1060/1070 − Fee Reversals 1180 + FX Markup)"
)


def normalize_card_tier(raw_product: Any) -> str:
    """Map raw card product codes (CLASSIC/SILVER/GOLD/DIAMOND/PLATINUM) to the 3 canonical tiers."""
    tok = str(raw_product or "").strip().upper()
    if "PLATINUM" in tok or "DIAMOND" in tok:
        return "Platinum"
    if "GOLD" in tok:
        return "Gold"
    return "Classic"


def _compute_reporting_period_and_revenue(
    bundle: DatasetBundle, acct_index: pd.Index
) -> tuple[str, pd.Series]:
    """Derive human-readable reporting period label and per-account CHF revenue (interest + fees + FX markup)."""
    txns = bundle.transactions
    stmts = bundle.statements

    min_dts: list[pd.Timestamp] = []
    max_dts: list[pd.Timestamp] = []
    n_cycles = 0
    if not stmts.empty and "period_end_date_dt" in stmts.columns and stmts["period_end_date_dt"].notna().any():
        max_dts.append(pd.Timestamp(stmts["period_end_date_dt"].max()))
        n_cycles = int(stmts["period_end_date_dt"].dropna().dt.strftime("%Y-%m").nunique())
        if "period_start_date_dt" in stmts.columns and stmts["period_start_date_dt"].notna().any():
            min_dts.append(pd.Timestamp(stmts["period_start_date_dt"].min()))
        else:
            min_dts.append(pd.Timestamp(stmts["period_end_date_dt"].min()))
    elif not txns.empty and "txn_date_dt" in txns.columns and txns["txn_date_dt"].notna().any():
        min_dts.append(pd.Timestamp(txns["txn_date_dt"].min()))
        max_dts.append(pd.Timestamp(txns["txn_date_dt"].max()))
        n_cycles = int(txns["txn_date_dt"].dropna().dt.strftime("%Y-%m").nunique())

    if min_dts and max_dts:
        start_dt, end_dt = min(min_dts), max(max_dts)
        span_lbl = f"{n_cycles}m" if n_cycles > 0 else f"{max(1, round((end_dt - start_dt).days / 30))}m"
        reporting_period = f"{start_dt.strftime('%b %Y')} – {end_dt.strftime('%b %Y')} ({span_lbl})"
    else:
        reporting_period = "Reporting Period (12m)"

    if txns.empty or "account_id" not in txns.columns:
        return reporting_period, pd.Series(0.0, index=acct_index, dtype=float)

    amt_col = "posting_amount_clean" if "posting_amount_clean" in txns.columns else "posting_amount"
    amts = pd.to_numeric(txns[amt_col], errors="coerce").fillna(0.0).abs()
    codes = txns["txn_type_code"].astype(str).str.strip() if "txn_type_code" in txns.columns else pd.Series("", index=txns.index)
    pos_rev = amts.where(codes.isin({"1010", "1060", "1070"}), 0.0)
    neg_rev = amts.where(codes.isin({"1020", "1180"}), 0.0)
    if "markup_amt" in txns.columns:
        mk_s = pd.to_numeric(txns["markup_amt"], errors="coerce").fillna(0.0).clip(lower=0.0)
        if "debit_credit_code" in txns.columns:
            is_cred = txns["debit_credit_code"].astype(str).str.strip().str.upper() == "CRED"
            mk_s = mk_s.where(~is_cred, -mk_s)
    else:
        mk_s = pd.Series(0.0, index=txns.index, dtype=float)

    net_txn_rev = pos_rev - neg_rev + mk_s
    rev_by_acct = (
        net_txn_rev.groupby(txns["account_id"].astype(str).str.strip())
        .sum()
        .reindex(acct_index.astype(str), fill_value=0.0)
        .clip(lower=0.0)
    )
    rev_by_acct.index = acct_index
    return reporting_period, rev_by_acct


def _clean_sentence_token(val: str) -> str:
    """Strip internal periods so sentence counting stays unambiguous."""
    return str(val or "").replace(".", "").strip()


def _compose_segment_narrative_and_insights(
    *,
    seg: str,
    cust_count: int,
    cust_share_pct: float,
    acct_count: int,
    total_spend_chf: float,
    portfolio_total_spend_chf: float,
    avg_monthly_spend_chf: float,
    portfolio_avg_monthly_spend_chf: float,
    avg_monthly_txns: float,
    total_txns: int,
    active_cycle_pct: float,
    median_recency_days: float,
    preferred_channel: str,
    preferred_channel_pct: float,
    fx_channel_pct: float,
    digital_engagement_pct: float,
    top_category: str,
    top_card_product: str,
    full_pay_pct: float,
    avg_utilization_pct: float,
    declining_pct: float,
    stress_pct: float,
) -> tuple[str, dict[str, str]]:
    """Build a 3-sentence plain-English AI narrative summary and structured AI recommendations."""
    seg_lbl = _clean_sentence_token(HUMAN_LABELS.get(seg, seg))
    seg_def_clean = _clean_sentence_token(SEGMENT_DESCRIPTIONS.get(seg, "")).lower()
    cat_lbl = _clean_sentence_token(top_category if top_category != "None" else "everyday merchants")
    chan_lbl = _clean_sentence_token(
        preferred_channel if preferred_channel != "No Card Activity" else "card channels"
    )
    prod_lbl = _clean_sentence_token(top_card_product or "standard card")

    if acct_count <= 0:
        narrative = (
            f"{seg_lbl} has no matched customers in the current period. "
            f"Automated scoring remains active to surface incoming cardholders matching {seg_def_clean or 'this behavior'}."
        )
    else:
        if total_txns > 0:
            s1 = (
                f"Activity centers on {cat_lbl} via {chan_lbl} ({round(preferred_channel_pct)}% of purchases) "
                f"with {round(median_recency_days)} days median recency and {prod_lbl} as the dominant card tier."
            )
        else:
            s1 = (
                f"Cardholders show minimal recent swipe activity ({round(median_recency_days)} days median recency) "
                f"with {prod_lbl} as the primary held card tier."
            )

        if seg == "HIGH_VALUE_HIGH_ENGAGEMENT":
            s2 = (
                f"Strong repayment discipline ({round(full_pay_pct)}% full-pay) supports Platinum upgrades "
                f"and premium multi-product cross-sell."
            )
        elif seg == "FREQUENT_SHOPPERS":
            s2 = (
                f"High digital adoption ({round(digital_engagement_pct)}% online or mobile) and {round(full_pay_pct)}% full-pay "
                f"create clear Gold tier and retail cashback upsell capacity."
            )
        elif seg == "TRAVEL_ORIENTED":
            s2 = (
                f"Cross-border demand and {round(full_pay_pct)}% full-pay discipline make zero-FX perks, "
                f"travel insurance, and Gold/Platinum upgrades high-conversion offers."
            )
        elif seg == "DINING_EVERYDAY":
            s2 = (
                f"Steady habit usage ({round(full_pay_pct)}% full-pay and {round(avg_utilization_pct)}% limit used) "
                f"supports Classic-to-Gold tier upgrades and mobile-wallet rewards."
            )
        elif seg == "DECLINING_ACTIVITY":
            s2 = (
                f"Sustained velocity decay ({round(declining_pct)}% dropping spend) signals elevated churn risk "
                f"requiring immediate win-back incentives before dormancy."
            )
        elif seg == "OTHERS":
            s2 = (
                f"Balanced everyday activity ({round(full_pay_pct)}% full-pay and {round(digital_engagement_pct)}% digital) "
                f"offers steady nurturing headroom toward Frequent Shoppers and Gold tier."
            )
        else:
            s2 = (
                f"Carried balances ({round(avg_utilization_pct)}% limit used and {round(full_pay_pct)}% full-pay) "
                f"call for structured installment offers and proactive credit-limit care."
            )
        narrative = f"{s1} {s2}"

    spend_share_pct = round(100.0 * total_spend_chf / max(1.0, portfolio_total_spend_chf))
    if seg == "HIGH_VALUE_HIGH_ENGAGEMENT":
        opp_txt = f"High Premium Potential — drives {spend_share_pct}% of portfolio spend"
        insights = {
            "campaign_offer": f"VIP Platinum Concierge & 2x Points on {cat_lbl}",
            "retention_upsell_strategy": "Offer Platinum card upgrade and partner perks",
            "risk": "Low credit risk; premium competitor poaching or annual-fee sensitivity if VIP perks underdeliver",
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "risk_level": "opportunity",
        }
    elif seg == "FREQUENT_SHOPPERS":
        opp_txt = "Strong Shopping Habit — frequent repeat purchases ready for card tier upgrade"
        insights = {
            "campaign_offer": f"3% Retail & E-Commerce Cashback Booster on {cat_lbl}",
            "retention_upsell_strategy": (
                "Offer Gold card with shopping cashback and purchase protection"
            ),
            "risk": "Low credit risk; wallet fragmentation across rival retail cashback or BNPL cards",
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "risk_level": "opportunity",
        }
    elif seg == "TRAVEL_ORIENTED":
        opp_txt = "Strong Travel Spend — grow international card use before peak travel"
        insights = {
            "campaign_offer": "Zero-FX Travel Pass, Airport Lounge & Bonus Miles Bundle",
            "retention_upsell_strategy": (
                "Offer Gold or Platinum travel card with travel insurance and no foreign fees"
            ),
            "risk": "Low credit risk; FX-fee leakage to multi-currency fintech cards during abroad trips",
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "risk_level": "opportunity",
        }
    elif seg == "DINING_EVERYDAY":
        opp_txt = "Steady Daily Spend — expand daily cardholders into wider retail purchases"
        insights = {
            "campaign_offer": "Everyday Spend & TWINT 2x Points Booster",
            "retention_upsell_strategy": (
                "Encourage mobile wallet payments and offer card rewards"
            ),
            "risk": "Low credit risk; debit or cash substitution on small everyday domestic tickets",
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "risk_level": "opportunity",
        }
    elif seg == "DECLINING_ACTIVITY":
        risk_txt = f"Elevated Churn Risk — {round(declining_pct)}% show sustained spend or activity drop"
        insights = {
            "campaign_offer": f"60-Day Win-Back Offer — CHF 25 Credit After 5 Purchases in {cat_lbl}",
            "retention_upsell_strategy": (
                "Reach out early with a win-back bonus or annual fee waiver"
            ),
            "risk": risk_txt,
            "opportunity": f"Win-Back & Wallet Reactivation — recover dormant cardholders via targeted {cat_lbl} incentives",
            "risk_or_opportunity": risk_txt,
            "risk_level": "watch",
        }
    elif seg == "OTHERS":
        opp_txt = "Steady Mid-Tier Base — grow regular monthly spend into Frequent Shoppers"
        insights = {
            "campaign_offer": f"Habit Builder Bonus — CHF 20 Cashback After 6 Purchases in {cat_lbl}",
            "retention_upsell_strategy": (
                "Encourage regular monthly card use and mobile wallet setup"
            ),
            "risk": "Moderate dormancy drift if occasional cardholders lack recurring monthly billing habits",
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "risk_level": "opportunity",
        }
    else:
        risk_txt = f"Elevated Credit & Repayment Risk — {round(stress_pct)}% show revolving or delinquency stress"
        insights = {
            "campaign_offer": "Flexible Fixed-Installment Plan — Lower-Rate Monthly Balance Conversion",
            "retention_upsell_strategy": (
                "Set up automatic payments, review credit limit, and offer an installment plan"
            ),
            "risk": risk_txt,
            "opportunity": "Repayment Stabilization — convert high-interest revolving balances into predictable installments",
            "risk_or_opportunity": risk_txt,
            "risk_level": "high_risk",
        }
    insights["insight_type"] = (
        "risk" if insights["risk_level"] in {"high_risk", "watch"} else "opportunity"
    )
    return narrative, insights


def _build_segment_analytics(
    bundle: DatasetBundle,
    preds: pd.DataFrame,
    ctx: pd.DataFrame,
    feat: pd.DataFrame,
    primary_seg_by_cid: dict[str, str],
    *,
    segment_order: tuple[str, ...] = CUSTOMER_SEGMENTS,
    focus_segments: tuple[str, ...] = FOCUS_SEGMENTS,
    acct_seg_override: pd.Series | None = None,
    descriptions_map: dict[str, str] | None = None,
    rule_formulas_map: dict[str, str] | None = None,
    rule_metrics_by_cid: dict[str, dict[str, Any]] | None = None,
    rule_metrics_by_aid: dict[str, dict[str, Any]] | None = None,
    cust_summary_by_cid: dict[str, dict[str, Any]] | None = None,
    reporting_period: str = "Reporting Period (12m)",
    acct_revenue_s: pd.Series | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Aggregate per-segment customer size, value, engagement, recency, channels, categories, trends, and AI insights."""
    acct_seg = (
        acct_seg_override.reindex(preds.index).fillna("OTHERS").astype(str)
        if acct_seg_override is not None
        else preds["customer_segment"].astype(str)
    )
    desc_lookup = descriptions_map if descriptions_map is not None else SEGMENT_DESCRIPTIONS
    cust_counts: dict[str, int] = {seg: 0 for seg in segment_order}
    for seg_val in primary_seg_by_cid.values():
        if seg_val in cust_counts:
            cust_counts[seg_val] += 1
    total_seg_custs = max(1, sum(cust_counts.values()))
    total_accts = max(1, len(preds))

    txns = bundle.transactions
    stmts = bundle.statements
    cards = bundle.cards
    amt_col = "posting_amount_clean" if "posting_amount_clean" in txns.columns else "posting_amount"

    # Map MCC -> plain-English category group name from merchant_categories.csv
    mcc_to_cat: dict[str, str] = {}
    mcc_to_grp: dict[str, str] = {}
    if not bundle.merchant_categories.empty:
        for row in bundle.merchant_categories.itertuples(index=False):
            m_code = str(getattr(row, "mcc", "") or "").strip()
            g_code = str(getattr(row, "mcc_group", "") or "").strip()
            g_name = str(getattr(row, "group_name", "") or "").strip()
            c_name = str(getattr(row, "category_name", "") or "").strip()
            if m_code:
                mcc_to_grp[m_code] = g_code
                mcc_to_cat[m_code] = g_name or c_name or "Other & Services"

    virt_hashes: set[str] = set()
    if not cards.empty and "card_number_hash" in cards.columns and "is_virtual" in cards.columns:
        v_mask = cards["is_virtual"].astype(str).str.strip().str.lower().isin({"1", "true", "yes", "t"})
        virt_hashes = set(cards.loc[v_mask, "card_number_hash"].astype(str).str.strip()) - {""}

    role_s = txns["txn_role"].astype(str) if not txns.empty and "txn_role" in txns.columns else pd.Series(dtype=str)
    org = txns[role_s == "organic_spend"].copy() if not txns.empty else pd.DataFrame()
    srev = txns[role_s == "spend_reversal"].copy() if not txns.empty else pd.DataFrame()

    # Reference date for recency (latest date in dataset transactions or statements)
    candidate_max_dts: list[pd.Timestamp] = []
    candidate_min_dts: list[pd.Timestamp] = []
    if not txns.empty and "txn_date_dt" in txns.columns and txns["txn_date_dt"].notna().any():
        candidate_max_dts.append(pd.Timestamp(txns["txn_date_dt"].max()))
        candidate_min_dts.append(pd.Timestamp(txns["txn_date_dt"].min()))
    if not stmts.empty and "period_end_date_dt" in stmts.columns and stmts["period_end_date_dt"].notna().any():
        candidate_max_dts.append(pd.Timestamp(stmts["period_end_date_dt"].max()))
        candidate_min_dts.append(pd.Timestamp(stmts["period_end_date_dt"].min()))
    ref_dt = max(candidate_max_dts) if candidate_max_dts else pd.Timestamp("2026-11-30")
    min_dt = min(candidate_min_dts) if candidate_min_dts else (ref_dt - pd.Timedelta(days=180))
    fallback_recency_days = float(max(30, int((ref_dt - min_dt).days)))

    # Per-account net total organic spend, organic txn count, and recency days
    if not org.empty:
        mcc_col = "mcc_clean" if "mcc_clean" in org.columns else "mcc"
        org["_seg"] = org["account_id"].map(acct_seg)
        org = org[org["_seg"].notna()].copy()
        org["_amt"] = org[amt_col].astype(float)
        org["_cat"] = org[mcc_col].astype(str).map(mcc_to_cat).fillna("Other & Services")
        org["_grp"] = org[mcc_col].astype(str).map(mcc_to_grp).fillna("")

        sem_o = org["txn_semantic"].astype(str) if "txn_semantic" in org.columns else pd.Series("", index=org.index)
        is_twint = sem_o == "twint"
        term_o = org["terminal_id"].astype(str).str.strip() if "terminal_id" in org.columns else pd.Series("POS", index=org.index)
        chash_o = org["card_number_hash"].astype(str).str.strip() if "card_number_hash" in org.columns else pd.Series("", index=org.index)
        is_online = (~is_twint) & (org["_grp"].isin({"40", "80"}) | (term_o == "") | chash_o.isin(virt_hashes))
        tc_o = org["txn_currency"].astype(str).str.strip().str.upper() if "txn_currency" in org.columns else pd.Series("CHF", index=org.index)
        pc_o = org["posting_currency"].astype(str).str.strip().str.upper() if "posting_currency" in org.columns else pd.Series("CHF", index=org.index)
        ctry_o = org["merchant_country"].astype(str).str.strip().str.upper() if "merchant_country" in org.columns else pd.Series("CHE", index=org.index)
        is_fx = (~is_twint) & (~is_online) & (((tc_o != "") & (pc_o != "") & (tc_o != pc_o)) | (~ctry_o.isin({"CHE", ""})))

        org["_chan"] = np.select(
            [is_twint, is_online, is_fx],
            ["TWINT & Mobile", "Online & E-Commerce", "Cross-Border & FX"],
            default="In-Store POS",
        )
        org["_wid"] = resolve_wallet_ids(org)
        org["_tok"] = org["_wid"] != ""
        gross_by_acct = org.groupby("account_id")["_amt"].sum()
        cnt_by_acct = org.groupby("account_id")["_amt"].count()
        if "txn_date_dt" in org.columns and org["txn_date_dt"].notna().any():
            last_dt_by_acct = org.dropna(subset=["txn_date_dt"]).groupby("account_id")["txn_date_dt"].max()
            rec_s = ((ref_dt - last_dt_by_acct).dt.total_seconds() / 86400.0).clip(lower=0.0)
            acct_recency = rec_s.reindex(preds.index, fill_value=fallback_recency_days)
        else:
            acct_recency = pd.Series(fallback_recency_days, index=preds.index, dtype=float)
    else:
        gross_by_acct = pd.Series(0.0, index=preds.index, dtype=float)
        cnt_by_acct = pd.Series(0, index=preds.index, dtype=int)
        acct_recency = pd.Series(fallback_recency_days, index=preds.index, dtype=float)

    if not srev.empty:
        mcc_col_r = "mcc_clean" if "mcc_clean" in srev.columns else "mcc"
        srev["_seg"] = srev["account_id"].map(acct_seg)
        srev = srev[srev["_seg"].notna()].copy()
        srev["_amt"] = srev[amt_col].astype(float)
        srev["_cat"] = srev[mcc_col_r].astype(str).map(mcc_to_cat).fillna("Other & Services")
        rev_by_acct = srev.groupby("account_id")["_amt"].sum()
    else:
        rev_by_acct = pd.Series(0.0, index=preds.index, dtype=float)

    acct_net_spend = (
        gross_by_acct.reindex(preds.index, fill_value=0.0)
        - rev_by_acct.reindex(preds.index, fill_value=0.0)
    ).clip(lower=0.0)
    acct_org_cnt = cnt_by_acct.reindex(preds.index, fill_value=0).astype(int)

    # Monthly trend across billing statement cycles (fallback to txn month when statements absent)
    trend_months: list[str] = []
    stmt_seg_month_spend: dict[tuple[str, str], float] = {}
    stmt_seg_month_txns: dict[tuple[str, str], float] = {}
    stmt_seg_month_accts: dict[tuple[str, str], int] = {}
    port_month_avg_spend: dict[str, float] = {}

    if not stmts.empty and "period_end_date_dt" in stmts.columns and stmts["period_end_date_dt"].notna().any():
        st_valid = stmts.dropna(subset=["period_end_date_dt"]).copy()
        st_valid["_ym"] = st_valid["period_end_date_dt"].dt.strftime("%Y-%m")
        st_valid["_seg"] = st_valid["account_id"].map(acct_seg)
        st_valid = st_valid[st_valid["_seg"].notna()].copy()

        if not org.empty and "statement_id" in org.columns:
            o_st_sum = org.dropna(subset=["statement_id"]).groupby("statement_id")["_amt"].sum()
            o_st_cnt = org.dropna(subset=["statement_id"]).groupby("statement_id")["_amt"].count()
        else:
            o_st_sum = pd.Series(dtype=float)
            o_st_cnt = pd.Series(dtype=float)
        if not srev.empty and "statement_id" in srev.columns:
            r_st_sum = srev.dropna(subset=["statement_id"]).groupby("statement_id")["_amt"].sum()
        else:
            r_st_sum = pd.Series(dtype=float)

        if not o_st_sum.empty:
            st_valid["_net_sp"] = (
                st_valid["statement_id"].map(o_st_sum).fillna(0.0)
                - st_valid["statement_id"].map(r_st_sum).fillna(0.0)
            ).clip(lower=0.0)
            st_valid["_tx_cnt"] = st_valid["statement_id"].map(o_st_cnt).fillna(0.0)
        else:
            deb_col = "total_debits_chf" if "total_debits_chf" in st_valid.columns else "total_debits_amt"
            st_valid["_net_sp"] = st_valid[deb_col].astype(float).clip(lower=0.0)
            st_valid["_tx_cnt"] = 0.0

        trend_months = sorted(st_valid["_ym"].unique().tolist())[-12:]
        st_valid = st_valid[st_valid["_ym"].isin(trend_months)]
        port_grp = st_valid.groupby("_ym").agg(sp=("_net_sp", "sum"), n=("account_id", "nunique"))
        for ym, r in port_grp.iterrows():
            port_month_avg_spend[str(ym)] = round(float(r["sp"]) / max(1, int(r["n"])), 1)

        seg_m_grp = st_valid.groupby(["_seg", "_ym"]).agg(
            sp=("_net_sp", "sum"),
            tx=("_tx_cnt", "sum"),
            n=("account_id", "nunique"),
        )
        for (sg, ym), r in seg_m_grp.iterrows():
            key = (str(sg), str(ym))
            stmt_seg_month_spend[key] = float(r["sp"])
            stmt_seg_month_txns[key] = float(r["tx"])
            stmt_seg_month_accts[key] = int(r["n"])
    elif not org.empty and "txn_date_dt" in org.columns and org["txn_date_dt"].notna().any():
        org_dt = org.dropna(subset=["txn_date_dt"]).copy()
        org_dt["_ym"] = org_dt["txn_date_dt"].dt.strftime("%Y-%m")
        trend_months = sorted(org_dt["_ym"].unique().tolist())[-12:]
        org_dt = org_dt[org_dt["_ym"].isin(trend_months)]
        for ym, grp in org_dt.groupby("_ym"):
            port_month_avg_spend[str(ym)] = round(float(grp["_amt"].sum()) / total_accts, 1)
        for (sg, ym), grp in org_dt.groupby(["_seg", "_ym"]):
            key = (str(sg), str(ym))
            stmt_seg_month_spend[key] = float(grp["_amt"].sum())
            stmt_seg_month_txns[key] = float(len(grp))
            stmt_seg_month_accts[key] = max(1, int((acct_seg == sg).sum()))

    # Portfolio category shares for bar-chart benchmark comparison
    if not org.empty:
        gross_cat_port = org.groupby("_cat")["_amt"].sum()
        net_cat_port = (
            gross_cat_port.sub(srev.groupby("_cat")["_amt"].sum(), fill_value=0.0).clip(lower=0.0)
            if not srev.empty
            else gross_cat_port.clip(lower=0.0)
        )
        tot_cat_port = max(1e-6, float(net_cat_port.sum()))
        port_cat_share = {str(k): round(100.0 * float(v) / tot_cat_port, 1) for k, v in net_cat_port.items()}

        gross_seg_cat = org.groupby(["_seg", "_cat"])["_amt"].sum()
        cnt_seg_cat = org.groupby(["_seg", "_cat"])["_amt"].count()
        net_seg_cat = (
            gross_seg_cat.sub(srev.groupby(["_seg", "_cat"])["_amt"].sum(), fill_value=0.0).clip(
                lower=0.0
            )
            if not srev.empty
            else gross_seg_cat.clip(lower=0.0)
        )

        chan_seg_grp = org.groupby(["_seg", "_chan"])["_amt"].agg(["count", "sum"])
        chan_tok_seg_grp = org.groupby(["_seg", "_chan", "_tok"])["_amt"].agg(["count", "sum"])
    else:
        port_cat_share = {}
        net_seg_cat = pd.Series(dtype=float)
        cnt_seg_cat = pd.Series(dtype=int)
        chan_seg_grp = pd.DataFrame()
        chan_tok_seg_grp = pd.DataFrame()

    # Card products per segment (prefer cards.csv product, fallback to profile_context.product)
    cards_with_seg = pd.DataFrame()
    if not cards.empty and "account_id" in cards.columns and "product" in cards.columns:
        cards_with_seg = cards[["account_id", "product"]].copy()
        cards_with_seg["_seg"] = cards_with_seg["account_id"].map(acct_seg)
        cards_with_seg["product"] = cards_with_seg["product"].astype(str).str.strip().replace("", "Standard")
        cards_with_seg = cards_with_seg[cards_with_seg["_seg"].notna()]

    portfolio_total_spend = float(acct_net_spend.sum())
    portfolio_avg_monthly_spend = float(ctx["mean_cycle_spend_chf"].astype(float).mean()) if len(ctx) > 0 else 0.0
    mean_txns_col = (
        ctx["mean_cycle_txns"].astype(float)
        if "mean_cycle_txns" in ctx.columns
        else pd.Series(0.0, index=preds.index, dtype=float)
    )
    stress_pay_set = {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}

    segment_details: dict[str, dict[str, Any]] = {}
    for seg_idx, seg in enumerate(segment_order, start=1):
        seg_mask = acct_seg == seg
        seg_aids = preds.index[seg_mask]
        acct_cnt = int(seg_mask.sum())
        cust_cnt = int(cust_counts.get(seg, 0))
        cust_share = round(100.0 * cust_cnt / total_seg_custs, 1)
        acct_share = round(100.0 * acct_cnt / total_accts, 1)

        if acct_cnt > 0:
            seg_tot_spend = round(float(acct_net_spend.loc[seg_aids].sum()), 1)
            seg_m_spends = ctx.loc[seg_aids, "mean_cycle_spend_chf"].astype(float)
            tot_m_spend = round(float(seg_m_spends.sum()), 1)
            avg_m_spend = round(float(seg_m_spends.mean()), 1)
            med_m_spend = round(float(seg_m_spends.median()), 1)
            avg_tot_spend = round(seg_tot_spend / max(1, cust_cnt if cust_cnt > 0 else acct_cnt), 1)
            tot_txns = int(acct_org_cnt.loc[seg_aids].sum())
            avg_m_txns = round(float(mean_txns_col.loc[seg_aids].mean()), 1)
            if avg_m_txns <= 0.0 and tot_txns > 0:
                avg_m_txns = round(tot_txns / max(1, acct_cnt * max(1, len(trend_months))), 1)
            avg_ticket = round(seg_tot_spend / max(1, tot_txns), 1) if tot_txns > 0 else 0.0
            act_pct = round(float(feat.loc[seg_aids, "active_cycle_rate"].mean()) * 100.0, 1)
            rec_vals = acct_recency.loc[seg_aids]
            avg_rec = round(float(rec_vals.mean()), 1)
            med_rec = round(float(rec_vals.median()), 1)
            fp_pct = round(float(feat.loc[seg_aids, "full_pay_rate"].mean()) * 100.0, 1)
            util_pct = round(float(feat.loc[seg_aids, "median_utilization"].mean()) * 100.0, 1)
            dec_pct = round(
                100.0
                * float(
                    (
                        (preds.loc[seg_aids, "trajectory_class"] == "SILENT_ATTRITION")
                        | (feat.loc[seg_aids, "spend_velocity_ratio"] < -0.15)
                    ).mean()
                ),
                1,
            )
            str_pct = round(
                100.0
                * float(
                    (
                        preds.loc[seg_aids, "payment_class"].isin(stress_pay_set)
                        | (preds.loc[seg_aids, "trajectory_class"] == "EMERGING_STRESS")
                    ).mean()
                ),
                1,
            )
        else:
            seg_tot_spend = 0.0
            tot_m_spend = 0.0
            avg_m_spend = 0.0
            med_m_spend = 0.0
            avg_tot_spend = 0.0
            tot_txns = 0
            avg_m_txns = 0.0
            avg_ticket = 0.0
            act_pct = 0.0
            avg_rec = 0.0
            med_rec = 0.0
            fp_pct = 0.0
            util_pct = 0.0
            dec_pct = 0.0
            str_pct = 0.0

        # Channels (4 mutually exclusive channels summing to 100.0% when tot_txns > 0) + Token_used / Card_used (Issue #26)
        channels_out: list[dict[str, Any]] = []
        raw_ch_cnts: dict[str, int] = {}
        raw_ch_spends: dict[str, float] = {}
        raw_ch_tok_cnts: dict[str, int] = {}
        raw_ch_tok_spends: dict[str, float] = {}
        raw_ch_card_cnts: dict[str, int] = {}
        raw_ch_card_spends: dict[str, float] = {}
        for ch_name in _CHANNEL_ORDER:
            if not chan_seg_grp.empty and (seg, ch_name) in chan_seg_grp.index:
                r_ch = chan_seg_grp.loc[(seg, ch_name)]
                raw_ch_cnts[ch_name] = int(r_ch["count"])
                raw_ch_spends[ch_name] = round(float(r_ch["sum"]), 1)
            else:
                raw_ch_cnts[ch_name] = 0
                raw_ch_spends[ch_name] = 0.0
            if not chan_tok_seg_grp.empty and (seg, ch_name, True) in chan_tok_seg_grp.index:
                r_tk = chan_tok_seg_grp.loc[(seg, ch_name, True)]
                raw_ch_tok_cnts[ch_name] = int(r_tk["count"])
                raw_ch_tok_spends[ch_name] = round(float(r_tk["sum"]), 1)
            else:
                raw_ch_tok_cnts[ch_name] = 0
                raw_ch_tok_spends[ch_name] = 0.0
            if not chan_tok_seg_grp.empty and (seg, ch_name, False) in chan_tok_seg_grp.index:
                r_cd = chan_tok_seg_grp.loc[(seg, ch_name, False)]
                raw_ch_card_cnts[ch_name] = int(r_cd["count"])
                raw_ch_card_spends[ch_name] = round(float(r_cd["sum"]), 1)
            else:
                raw_ch_card_cnts[ch_name] = max(0, raw_ch_cnts[ch_name] - raw_ch_tok_cnts[ch_name])
                raw_ch_card_spends[ch_name] = round(
                    max(0.0, raw_ch_spends[ch_name] - raw_ch_tok_spends[ch_name]), 1
                )

        ch_tot_cnt = sum(raw_ch_cnts.values())
        ch_shares: dict[str, float] = {
            ch_name: (round(100.0 * raw_ch_cnts[ch_name] / ch_tot_cnt, 1) if ch_tot_cnt > 0 else 0.0)
            for ch_name in _CHANNEL_ORDER
        }
        if ch_tot_cnt > 0:
            top_ch = max(_CHANNEL_ORDER, key=lambda k: (raw_ch_cnts[k], raw_ch_spends[k]))
            other_sum = sum(v for k, v in ch_shares.items() if k != top_ch)
            ch_shares[top_ch] = round(max(0.0, 100.0 - other_sum), 1)
            pref_channel = top_ch
            pref_channel_pct = ch_shares[top_ch]
        else:
            pref_channel = "No Card Activity"
            pref_channel_pct = 0.0

        for ch_name in _CHANNEL_ORDER:
            c_cnt = raw_ch_cnts[ch_name]
            t_cnt = raw_ch_tok_cnts[ch_name]
            cd_cnt = raw_ch_card_cnts[ch_name]
            t_pct = round(100.0 * t_cnt / c_cnt, 1) if c_cnt > 0 else 0.0
            cd_pct = round(max(0.0, 100.0 - t_pct), 1) if c_cnt > 0 else 0.0
            channels_out.append({
                "channel": ch_name,
                "txn_count": c_cnt,
                "spend_chf": raw_ch_spends[ch_name],
                "share_pct": ch_shares[ch_name],
                "token_used_count": t_cnt,
                "token_used_spend_chf": raw_ch_tok_spends[ch_name],
                "token_used_pct": t_pct,
                "card_used_count": cd_cnt,
                "card_used_spend_chf": raw_ch_card_spends[ch_name],
                "card_used_pct": cd_pct,
            })

        seg_cids = sorted(cid_k for cid_k, s_val in primary_seg_by_cid.items() if s_val == seg)
        tok_cust_cnt = 0
        non_token_customers_all: list[dict[str, Any]] = []
        for cid_k in seg_cids:
            cs_item = (cust_summary_by_cid or {}).get(cid_k, {})
            if bool(cs_item.get("token_used", False)):
                tok_cust_cnt += 1
            else:
                non_token_customers_all.append({
                    "cid": cid_k,
                    "name": str(cs_item.get("name", cid_k)),
                    "token_used": False,
                    "token_status": CARD_USED_LABEL,
                    "card_used_txns": int(cs_item.get("card_used_txns", 0)),
                    "token_used_txns": 0,
                    "card_used_spend_chf": round(float(cs_item.get("card_used_spend_chf", 0.0)), 1),
                    "monthly_spend_chf": round(float(cs_item.get("spend", 0.0)), 1),
                })
        non_token_customers_all.sort(
            key=lambda x: (
                -int(x["card_used_txns"] > 0),
                -x["card_used_spend_chf"],
                -x["card_used_txns"],
                -x["monthly_spend_chf"],
                x["cid"],
            )
        )
        non_tok_cust_cnt = len(non_token_customers_all)
        card_only_active_cust_cnt = sum(
            1 for x in non_token_customers_all if x["card_used_txns"] > 0
        )
        no_txn_cust_cnt = non_tok_cust_cnt - card_only_active_cust_cnt
        if cust_cnt <= 0:
            tok_cust_pct = 0.0
            non_tok_cust_pct = 0.0
        elif non_tok_cust_cnt == 0:
            tok_cust_pct = 100.0
            non_tok_cust_pct = 0.0
        elif tok_cust_cnt == 0:
            tok_cust_pct = 0.0
            non_tok_cust_pct = 100.0
        else:
            tok_cust_pct = round(100.0 * tok_cust_cnt / cust_cnt, 1)
            non_tok_cust_pct = round(max(0.0, 100.0 - tok_cust_pct), 1)

        seg_tok_cnt = sum(raw_ch_tok_cnts.values())
        seg_card_cnt = sum(raw_ch_card_cnts.values())
        seg_tok_spend = round(sum(raw_ch_tok_spends.values()), 1)
        seg_card_spend = round(sum(raw_ch_card_spends.values()), 1)
        seg_tok_pct = round(100.0 * seg_tok_cnt / ch_tot_cnt, 1) if ch_tot_cnt > 0 else 0.0
        seg_card_pct = round(max(0.0, 100.0 - seg_tok_pct), 1) if ch_tot_cnt > 0 else 0.0
        tokens_used_out: dict[str, Any] = {
            "total_txns": ch_tot_cnt,
            "token_used_count": seg_tok_cnt,
            "token_used_spend_chf": seg_tok_spend,
            "token_used_pct": seg_tok_pct,
            "card_used_count": seg_card_cnt,
            "card_used_spend_chf": seg_card_spend,
            "card_used_pct": seg_card_pct,
            "customer_count": cust_cnt,
            "token_customer_count": tok_cust_cnt,
            "token_customer_pct": tok_cust_pct,
            "non_token_customer_count": non_tok_cust_cnt,
            "non_token_customer_pct": non_tok_cust_pct,
            "card_only_active_customer_count": card_only_active_cust_cnt,
            "no_txn_customer_count": no_txn_cust_cnt,
            # ponytail: cap inline serialized non-token customer list at 250 per segment; full filter lives in Customer Lookup
            "non_token_customers": non_token_customers_all[:250],
            "breakdown": [
                {
                    "field": TOKEN_USED_LABEL,
                    "label": f"{TOKEN_USED_LABEL} (Wallet Token)",
                    "token_used": True,
                    "txn_count": seg_tok_cnt,
                    "spend_chf": seg_tok_spend,
                    "share_pct": seg_tok_pct,
                },
                {
                    "field": CARD_USED_LABEL,
                    "label": f"{CARD_USED_LABEL} (Card / Non-Token)",
                    "token_used": False,
                    "txn_count": seg_card_cnt,
                    "spend_chf": seg_card_spend,
                    "share_pct": seg_card_pct,
                },
            ],
            "by_channel": [
                {
                    "channel": ch["channel"],
                    "txn_count": ch["txn_count"],
                    "token_used_count": ch["token_used_count"],
                    "card_used_count": ch["card_used_count"],
                    "token_used_pct": ch["token_used_pct"],
                    "card_used_pct": ch["card_used_pct"],
                }
                for ch in channels_out
            ],
        }

        digital_pct = round(
            ch_shares.get("Online & E-Commerce", 0.0) + ch_shares.get("TWINT & Mobile", 0.0), 1
        )
        fx_ch_pct = ch_shares.get("Cross-Border & FX", 0.0)

        # Product & Merchant Spend Categories (top 6 + Other rollup if >6)
        categories_out: list[dict[str, Any]] = []
        if not net_seg_cat.empty and seg in net_seg_cat.index.get_level_values(0):
            sub_cat = net_seg_cat.loc[seg]
            sub_cnt = cnt_seg_cat.loc[seg] if seg in cnt_seg_cat.index.get_level_values(0) else pd.Series(dtype=int)
            cat_tot = max(1e-6, float(sub_cat.sum()))
            sorted_cats = sub_cat[sub_cat > 0].sort_values(ascending=False)
            for cat_name, val in sorted_cats.head(6).items():
                c_str = str(cat_name)
                categories_out.append({
                    "category": c_str,
                    "spend_chf": round(float(val), 1),
                    "txn_count": int(sub_cnt.get(cat_name, 0)),
                    "share_pct": round(100.0 * float(val) / cat_tot, 1),
                    "portfolio_share_pct": port_cat_share.get(c_str, 0.0),
                })
            if len(sorted_cats) > 6:
                rem_val = float(sorted_cats.iloc[6:].sum())
                rem_cnt = int(sum(int(sub_cnt.get(k, 0)) for k in sorted_cats.iloc[6:].index))
                if rem_val > 0:
                    categories_out.append({
                        "category": "Other Categories",
                        "spend_chf": round(rem_val, 1),
                        "txn_count": rem_cnt,
                        "share_pct": round(100.0 * rem_val / cat_tot, 1),
                        "portfolio_share_pct": 0.0,
                    })
        top_category = categories_out[0]["category"] if categories_out else "None"

        # Card products held by segment + canonical 3-tier breakdown (Classic [incl. Silver], Gold, Platinum)
        card_products_out: list[dict[str, Any]] = []
        if not cards_with_seg.empty:
            raw_prods_s = cards_with_seg[cards_with_seg["_seg"] == seg]["product"].map(normalize_card_tier)
            c_sub = raw_prods_s.value_counts()
        elif acct_cnt > 0 and "product" in ctx.columns:
            raw_prods_s = ctx.loc[seg_aids, "product"].map(normalize_card_tier)
            c_sub = raw_prods_s.value_counts()
        else:
            raw_prods_s = pd.Series(dtype=str)
            c_sub = pd.Series(dtype=int)
        c_prod_tot = max(1, int(c_sub.sum()))
        for prod_name, p_cnt in c_sub.head(4).items():
            card_products_out.append({
                "product": str(prod_name),
                "count": int(p_cnt),
                "share_pct": round(100.0 * int(p_cnt) / c_prod_tot, 1),
            })

        tier_counts: dict[str, int] = {t: 0 for t in CARD_TIER_ORDER}
        if not raw_prods_s.empty:
            for p_val in raw_prods_s:
                tier_counts[normalize_card_tier(p_val)] += 1
        tier_tot = sum(tier_counts.values())
        tier_shares: dict[str, float] = {
            t: (round(100.0 * tier_counts[t] / tier_tot, 1) if tier_tot > 0 else 0.0)
            for t in CARD_TIER_ORDER
        }
        if tier_tot > 0:
            top_tier_key = max(CARD_TIER_ORDER, key=lambda t: tier_counts[t])
            other_tier_sum = sum(v for k, v in tier_shares.items() if k != top_tier_key)
            tier_shares[top_tier_key] = round(max(0.0, 100.0 - other_tier_sum), 1)
            top_card_prod = top_tier_key
        else:
            top_card_prod = "Classic"
        card_tier_breakdown: list[dict[str, Any]] = [
            {"tier": t, "count": tier_counts[t], "share_pct": tier_shares[t]}
            for t in CARD_TIER_ORDER
        ]

        # Segment CHF revenue & revenue ÷ distinct customers in segment + customer churn risk %
        seg_rev_chf = (
            round(float(acct_revenue_s.reindex(seg_aids, fill_value=0.0).sum()), 2)
            if acct_revenue_s is not None and acct_cnt > 0
            else 0.0
        )
        rev_per_cust_chf = round(seg_rev_chf / cust_cnt, 2) if cust_cnt > 0 else 0.0
        seg_churn_custs = (
            sum(
                1
                for cid_k in seg_cids
                if cust_summary_by_cid and cust_summary_by_cid.get(cid_k, {}).get("churn_risk", False)
            )
            if cust_summary_by_cid is not None
            else round(cust_cnt * dec_pct / 100.0)
        )
        seg_churn_pct = round(100.0 * seg_churn_custs / cust_cnt, 1) if cust_cnt > 0 else 0.0

        # Monthly trend points aligned to trend_months
        monthly_trend: list[dict[str, Any]] = []
        for ym in trend_months:
            m_sp = stmt_seg_month_spend.get((seg, ym), 0.0)
            m_tx = stmt_seg_month_txns.get((seg, ym), 0.0)
            m_n = stmt_seg_month_accts.get((seg, ym), acct_cnt)
            denom_n = max(1, m_n if m_n > 0 else acct_cnt)
            monthly_trend.append({
                "month": ym,
                "total_spend_chf": round(m_sp, 1),
                "avg_spend_chf": round(m_sp / denom_n, 1) if acct_cnt > 0 else 0.0,
                "avg_txns": round(m_tx / denom_n, 1) if acct_cnt > 0 else 0.0,
                "portfolio_avg_spend_chf": port_month_avg_spend.get(ym, 0.0),
            })

        narrative, ai_insights = _compose_segment_narrative_and_insights(
            seg=seg,
            cust_count=cust_cnt,
            cust_share_pct=cust_share,
            acct_count=acct_cnt,
            total_spend_chf=seg_tot_spend,
            portfolio_total_spend_chf=portfolio_total_spend,
            avg_monthly_spend_chf=avg_m_spend,
            portfolio_avg_monthly_spend_chf=portfolio_avg_monthly_spend,
            avg_monthly_txns=avg_m_txns,
            total_txns=tot_txns,
            active_cycle_pct=act_pct,
            median_recency_days=med_rec,
            preferred_channel=pref_channel,
            preferred_channel_pct=pref_channel_pct,
            fx_channel_pct=fx_ch_pct,
            digital_engagement_pct=digital_pct,
            top_category=top_category,
            top_card_product=top_card_prod,
            full_pay_pct=fp_pct,
            avg_utilization_pct=util_pct,
            declining_pct=dec_pct,
            stress_pct=str_pct,
        )

        detail_entry: dict[str, Any] = {
            "segment": seg,
            "label": HUMAN_LABELS.get(seg, seg),
            "definition": desc_lookup.get(seg, SEGMENT_DESCRIPTIONS.get(seg, "")),
            "signals": SEGMENT_SIGNAL_SUMMARY.get(seg, ""),
            "is_focus": seg in focus_segments,
            "customer_count": cust_cnt,
            "customer_share_pct": cust_share,
            "account_count": acct_cnt,
            "account_share_pct": acct_share,
            "total_spend_chf": seg_tot_spend,
            "total_monthly_spend_chf": tot_m_spend,
            "avg_total_spend_chf": avg_tot_spend,
            "avg_monthly_spend_chf": avg_m_spend,
            "median_monthly_spend_chf": med_m_spend,
            "avg_ticket_chf": avg_ticket,
            "total_txns": tot_txns,
            "avg_monthly_txns": avg_m_txns,
            "active_cycle_pct": act_pct,
            "avg_recency_days": avg_rec,
            "median_recency_days": med_rec,
            "digital_engagement_pct": digital_pct,
            "full_pay_pct": fp_pct,
            "avg_utilization_pct": util_pct,
            "preferred_channel": pref_channel,
            "top_category": top_category,
            "top_card_product": top_card_prod,
            "channels": channels_out,
            "token_used_count": seg_tok_cnt,
            "card_used_count": seg_card_cnt,
            "token_used_pct": seg_tok_pct,
            "card_used_pct": seg_card_pct,
            "token_customer_count": tok_cust_cnt,
            "token_customer_pct": tok_cust_pct,
            "non_token_customer_count": non_tok_cust_cnt,
            "non_token_customer_pct": non_tok_cust_pct,
            "tokens_used": tokens_used_out,
            "categories": categories_out,
            "card_products": card_products_out,
            "card_tier_breakdown": card_tier_breakdown,
            "currency": "CHF",
            "reporting_period": reporting_period,
            "segment_revenue_chf": seg_rev_chf,
            "revenue_per_customer_chf": rev_per_cust_chf,
            "revenue_formula": REVENUE_FORMULA_NOTE,
            "churn_risk_customers": seg_churn_custs,
            "churn_risk_pct": seg_churn_pct,
            "churn_risk_definition": CHURN_RISK_DEFINITION,
            "monthly_trend": monthly_trend,
            "narrative_summary": narrative,
            "ai_insights": ai_insights,
        }
        if rule_formulas_map is not None:
            c_mets = [
                rule_metrics_by_cid[cid_k]
                for cid_k, c_seg in primary_seg_by_cid.items()
                if c_seg == seg and rule_metrics_by_cid and cid_k in rule_metrics_by_cid
            ]
            if not c_mets and rule_metrics_by_aid:
                c_mets = [
                    rule_metrics_by_aid[str(a_k)]
                    for a_k in seg_aids
                    if str(a_k) in rule_metrics_by_aid
                ]
            if c_mets:
                s12_arr = np.array([float(m["total_spend_12m"]) for m in c_mets], dtype=float)
                t6_arr = np.array([float(m["txn_count_6m"]) for m in c_mets], dtype=float)
                trv_arr = np.array([float(m["travel_spend_share"]) * 100.0 for m in c_mets], dtype=float)
                trd_arr = np.array([float(m["spend_trend"]) * 100.0 for m in c_mets], dtype=float)
                rec_m_arr = np.array([float(m["days_since_last_txn"]) for m in c_mets], dtype=float)
                rev_flag_arr = np.array([1.0 if m.get("is_revolver") else 0.0 for m in c_mets], dtype=float)
                rev_mo_arr = np.array([float(m.get("revolver_months_24m", 0.0)) for m in c_mets], dtype=float)
                detail_entry.update({
                    "priority_rank": seg_idx,
                    "rule_formula": rule_formulas_map.get(seg, ""),
                    "avg_spend_12m_chf": round(float(s12_arr.mean()), 1),
                    "median_spend_12m_chf": round(float(np.median(s12_arr)), 1),
                    "avg_txn_count_6m": round(float(t6_arr.mean()), 1),
                    "median_txn_count_6m": round(float(np.median(t6_arr)), 1),
                    "avg_travel_spend_share_pct": round(float(trv_arr.mean()), 1),
                    "avg_spend_trend_pct": round(float(trd_arr.mean()), 1),
                    "median_spend_trend_pct": round(float(np.median(trd_arr)), 1),
                    "avg_recency_days": round(float(rec_m_arr.mean()), 1),
                    "median_recency_days": round(float(np.median(rec_m_arr)), 1),
                    "revolver_customer_pct": round(float(rev_flag_arr.mean()) * 100.0, 1),
                    "avg_revolver_months_24m": round(float(rev_mo_arr.mean()), 1),
                })
            else:
                detail_entry.update({
                    "priority_rank": seg_idx,
                    "rule_formula": rule_formulas_map.get(seg, ""),
                    "avg_spend_12m_chf": 0.0,
                    "median_spend_12m_chf": 0.0,
                    "avg_txn_count_6m": 0.0,
                    "median_txn_count_6m": 0.0,
                    "avg_travel_spend_share_pct": 0.0,
                    "avg_spend_trend_pct": 0.0,
                    "median_spend_trend_pct": 0.0,
                    "revolver_customer_pct": 0.0,
                    "avg_revolver_months_24m": 0.0,
                })
        segment_details[seg] = detail_entry

    return trend_months, segment_details


def _serialize_dataset(
    name: str,
    bundle: DatasetBundle,
    result: ClassificationResult,
    max_accounts: int = 2500,
) -> dict[str, Any]:
    preds = result.predictions
    ctx_raw = getattr(result, "profile_context", None)
    if ctx_raw is None:
        ctx_raw = extract_features(bundle).profile_context
    ctx = ctx_raw.reindex(preds.index)
    feat = result.feature_matrix.reindex(preds.index)

    pca_poles = _compute_pca_poles(feat, preds, result.adaptive_weights.feature_weights)

    fp_cols = [
        "full_pay_rate",
        "median_utilization",
        "fx_txn_share",
        "twint_txn_share",
        "spend_rank_pct",
        "spend_velocity_ratio",
    ]
    fingerprints: dict[str, dict[str, float]] = {}
    joined_fp = preds[
        ["customer_segment", "payment_class", "spend_persona", "trajectory_class"]
    ].join(feat[fp_cols])
    for axis in ("customer_segment", "payment_class", "spend_persona", "trajectory_class"):
        for seg, grp in joined_fp.groupby(axis):
            fingerprints[str(seg)] = {c: round(float(grp[c].median()), 3) for c in fp_cols}

    spend_s = ctx["mean_cycle_spend_chf"].astype(float)
    limit_s = ctx["credit_limit_amt"].astype(float)
    fp_raw = ctx["fixed_payment_code"].astype(str)
    fp_norm = fp_raw.where(fp_raw.isin({"FULL", "MINP"}), "FULL")
    stress_pay = {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}
    watch_mask = (
        preds["trajectory_class"].isin({"EMERGING_STRESS", "SILENT_ATTRITION"})
        | (preds["payment_class"] == "DELINQUENT_DISTRESSED")
    )
    outlier_mask = preds["is_outlier"].astype(bool)
    hidden_mask = (fp_norm == "FULL") & preds["payment_class"].isin(stress_pay)
    silent_good_mask = (fp_norm == "MINP") & (preds["payment_class"] == "TRANSACTOR")
    full_payer_mask = preds["payment_class"] == "TRANSACTOR"

    sample_idx = _select_sample_index(preds, spend_s, max_accounts)
    reporting_period, acct_revenue_s = _compute_reporting_period_and_revenue(bundle, preds.index)
    (
        struct_kpis,
        acct_link_meta,
        customers_list,
        primary_seg_by_cid,
        primary_rule_seg_by_cid,
        acct_rule_seg_map,
        rule_metrics_by_cid,
        rule_metrics_by_aid,
        cust_summary_by_cid,
    ) = _build_customer_structures(bundle, preds, ctx, feat, sample_idx)
    segment_trend_months, segment_details = _build_segment_analytics(
        bundle,
        preds,
        ctx,
        feat,
        primary_seg_by_cid,
        cust_summary_by_cid=cust_summary_by_cid,
        reporting_period=reporting_period,
        acct_revenue_s=acct_revenue_s,
    )
    acct_rule_series = pd.Series(
        [acct_rule_seg_map.get(str(a), "OTHERS") for a in preds.index],
        index=preds.index,
        dtype=str,
    )
    rule_segment_trend_months, rule_segment_details = _build_segment_analytics(
        bundle,
        preds,
        ctx,
        feat,
        primary_rule_seg_by_cid,
        segment_order=RULE_SEGMENTS,
        focus_segments=RULE_FOCUS_SEGMENTS,
        acct_seg_override=acct_rule_series,
        descriptions_map=RULE_SEGMENT_DEFINITIONS,
        rule_formulas_map=RULE_SEGMENT_FORMULAS,
        rule_metrics_by_cid=rule_metrics_by_cid,
        rule_metrics_by_aid=rule_metrics_by_aid,
        cust_summary_by_cid=cust_summary_by_cid,
        reporting_period=reporting_period,
        acct_revenue_s=acct_revenue_s,
    )

    seg_cust_n = max(1, len(cust_summary_by_cid))
    tot_revenue_chf = round(float(acct_revenue_s.sum()), 2)
    churn_cust_n = sum(1 for cs in cust_summary_by_cid.values() if cs["churn_risk"])
    full_pay_cust_n = sum(1 for cs in cust_summary_by_cid.values() if cs["pay"] == "TRANSACTOR")
    watch_cust_n = sum(1 for cs in cust_summary_by_cid.values() if cs["watch"])
    watch_cust_spend = round(
        sum(float(cs["spend"]) for cs in cust_summary_by_cid.values() if cs["watch"]), 1
    )
    hidden_cust_n = sum(1 for cs in cust_summary_by_cid.values() if cs["hidden_risk"])
    hidden_cust_lim = round(
        sum(float(cs["limit"]) for cs in cust_summary_by_cid.values() if cs["hidden_risk"]), 0
    )
    silent_cust_n = sum(1 for cs in cust_summary_by_cid.values() if cs["silent_good"])
    silent_cust_sp = round(
        sum(float(cs["spend"]) for cs in cust_summary_by_cid.values() if cs["silent_good"]), 1
    )
    high_risk_cust_n = sum(
        1 for cs in cust_summary_by_cid.values() if cs["risk_level"] == "high_risk"
    )
    watch_risk_cust_n = sum(
        1 for cs in cust_summary_by_cid.values() if cs["risk_level"] == "watch"
    )
    risk_cust_n = high_risk_cust_n + watch_risk_cust_n
    opp_cust_n = sum(
        1 for cs in cust_summary_by_cid.values() if cs["risk_level"] == "opportunity"
    )
    upgrade_opp_cust_n = sum(
        1
        for cs in cust_summary_by_cid.values()
        if cs["risk_level"] == "opportunity" and bool(cs["upgrade_target_product"])
    )
    loyalty_opp_cust_n = opp_cust_n - upgrade_opp_cust_n

    cust_alluv_counts: dict[str, int] = {}
    cust_alluv_spend: dict[str, float] = {}
    for cs in cust_summary_by_cid.values():
        k_flow = f"{cs['fp']}|{cs['pay']}"
        cust_alluv_counts[k_flow] = cust_alluv_counts.get(k_flow, 0) + 1
        cust_alluv_spend[k_flow] = round(cust_alluv_spend.get(k_flow, 0.0) + float(cs["spend"]), 1)
    customer_alluvial = {
        "counts": cust_alluv_counts,
        "spend": cust_alluv_spend,
        "hidden_risk_customers": hidden_cust_n,
        "hidden_risk_limit": hidden_cust_lim,
        "silent_good_customers": silent_cust_n,
        "silent_good_spend": silent_cust_sp,
    }

    customer_axis_profiles: list[dict[str, Any]] = []
    for ax_name, cs_key, ax_order in (
        ("payment_class", "pay", PAYMENT_CLASSES),
        ("spend_persona", "sp", SPEND_PERSONAS),
        ("trajectory_class", "tr", TRAJECTORY_CLASSES),
    ):
        for code in ax_order:
            cnt_c = sum(1 for cs in cust_summary_by_cid.values() if cs[cs_key] == code)
            customer_axis_profiles.append({
                "axis": ax_name,
                "segment": code,
                "count": cnt_c,
                "share_pct": round(100.0 * cnt_c / seg_cust_n, 1),
            })

    portfolio = {
        "currency": "CHF",
        "reporting_period": reporting_period,
        "total_spend": round(float(spend_s.sum()), 1),
        "total_revenue_chf": tot_revenue_chf,
        "revenue_per_customer_chf": round(tot_revenue_chf / seg_cust_n, 2),
        "revenue_formula": REVENUE_FORMULA_NOTE,
        "risk_spend": round(float(spend_s[watch_mask].sum()), 1),
        "customer_risk_spend": watch_cust_spend,
        "full_payer_count": int(full_payer_mask.sum()),
        "full_payer_customers": full_pay_cust_n,
        "full_payer_customer_pct": round(100.0 * full_pay_cust_n / seg_cust_n, 1),
        "watch_count": int(watch_mask.sum()),
        "watch_customers": watch_cust_n,
        "churn_risk_customers": churn_cust_n,
        "churn_risk_pct": round(100.0 * churn_cust_n / seg_cust_n, 1),
        "churn_risk_definition": CHURN_RISK_DEFINITION,
        "outlier_count": int(outlier_mask.sum()),
        "hidden_risk_count": int(hidden_mask.sum()),
        "hidden_risk_customers": hidden_cust_n,
        "hidden_risk_limit": round(float(limit_s[hidden_mask].sum()), 0),
        "hidden_risk_customer_limit": hidden_cust_lim,
        "silent_good_count": int(silent_good_mask.sum()),
        "silent_good_customers": silent_cust_n,
        "silent_good_spend": round(float(spend_s[silent_good_mask].sum()), 1),
        "silent_good_customer_spend": silent_cust_sp,
        "risk_customers": risk_cust_n,
        "risk_customer_pct": round(100.0 * risk_cust_n / seg_cust_n, 1),
        "high_risk_customers": high_risk_cust_n,
        "watch_risk_customers": watch_risk_cust_n,
        "opportunity_customers": opp_cust_n,
        "opportunity_customer_pct": round(100.0 * opp_cust_n / seg_cust_n, 1),
        "upgrade_opportunity_customers": upgrade_opp_cust_n,
        "loyalty_opportunity_customers": loyalty_opp_cust_n,
        **struct_kpis,
    }

    alluv_df = pd.DataFrame({
        "fp": fp_norm,
        "pay": preds["payment_class"].astype(str),
        "spend": spend_s,
    })
    alluv_grp = alluv_df.groupby(["fp", "pay"], sort=False)["spend"].agg(["count", "sum"])
    alluvial = {
        "counts": {f"{fp}|{pay}": int(r["count"]) for (fp, pay), r in alluv_grp.iterrows()},
        "spend": {f"{fp}|{pay}": round(float(r["sum"]), 1) for (fp, pay), r in alluv_grp.iterrows()},
    }

    hm_df = pd.DataFrame({
        "pay": preds["payment_class"].astype(str),
        "sp": preds["spend_persona"].astype(str),
        "spend": spend_s,
    })
    hm_grp = hm_df.groupby(["pay", "sp"], sort=False)["spend"].agg(["count", "sum"])
    heatmap = {
        "counts": {f"{pay}|{sp}": int(r["count"]) for (pay, sp), r in hm_grp.iterrows()},
        "spend": {f"{pay}|{sp}": round(float(r["sum"]), 1) for (pay, sp), r in hm_grp.iterrows()},
    }

    accounts_list: list[dict[str, Any]] = []
    for aid, row in preds.loc[sample_idx].iterrows():
        c_row = ctx.loc[aid]
        f_row = feat.loc[aid]
        aid_s = str(aid)
        lm = acct_link_meta.get(aid_s, {})
        a_prod_curr = str(lm.get("card_product") or normalize_card_product(c_row["product"]))
        a_prods_held = list(lm.get("card_products") or [a_prod_curr])
        a_util = round(float(f_row["median_utilization"]), 3)
        a_late = round(float(f_row["missed_or_late_rate"]), 3)
        a_payr = round(float(f_row["median_pay_ratio"]), 3)
        a_fx = round(float(f_row["fx_txn_share"]), 3)
        a_fp = str(c_row["fixed_payment_code"])
        a_closed = bool(lm.get("is_closed", False))
        a_cc = lm.get("card_counts", {"HAKA": 0, "2.KA": 0, "ZUKA": 0})
        a_has_fam = lm.get("struct_type", "PRIVATE") != "COMMERCIAL" and (
            int(lm.get("cards_n", 0)) > 1
            or int(lm.get("holders_n", 0)) > 1
            or int(a_cc.get("2.KA", 0)) > 0
            or int(a_cc.get("ZUKA", 0)) > 0
        )
        a_strat = derive_card_product_strategy(
            product=a_prod_curr,
            customer_segment=str(row["customer_segment"]),
            payment_class=str(row["payment_class"]),
            spend_persona=str(row["spend_persona"]),
            trajectory_class=str(row["trajectory_class"]),
            utilization=a_util,
            missed_or_late_rate=a_late,
            fixed_payment_code=a_fp,
            is_closed=a_closed,
            fx_txn_share=a_fx,
            hotel_spend_share=float(lm.get("hotel_spend_share", 0.0)),
            has_travel_insurance=bool(lm.get("ti", False)),
            has_family_cards=a_has_fam,
            top_spend_category=str(lm.get("top_spend_category", "")),
            payment_ratio=a_payr,
            payment_history=str(lm.get("ph", "")),
        )
        accounts_list.append({
            "id": aid_s,
            "cid": lm.get("cid", ""),
            "cname": lm.get("cname", ""),
            "first_name": lm.get("first_name", ""),
            "last_name": lm.get("last_name", ""),
            "contact_id": lm.get("contact_id", ""),
            "card_ids": lm.get("card_ids", []),
            "plastic_ids": lm.get("plastic_ids", []),
            "holder_pairs": lm.get("holder_pairs", []),
            "atype": lm.get("atype", ""),
            "atype_role": lm.get("atype_role", ""),
            "bal": lm.get("bal", 0.0),
            "is_closed": a_closed,
            "cards_n": lm.get("cards_n", 0),
            "holders_n": lm.get("holders_n", 0),
            "cust_accts_n": lm.get("cust_accts_n", 1),
            "multi_struct": lm.get("multi_struct", False),
            "struct_type": lm.get("struct_type", "PRIVATE"),
            "tla_id": lm.get("tla_id", aid_s),
            "hierarchy_depth": lm.get("hierarchy_depth", 2),
            "card_counts": lm.get("card_counts", {"HAKA": 0, "2.KA": 0, "ZUKA": 0}),
            "kost_n": lm.get("kost_n", 0),
            "kost_source": lm.get("kost_source", "none"),
            "ph": lm.get("ph", ""),
            "token_used": bool(lm.get("token_used", False)),
            "token_status": str(lm.get("token_status", CARD_USED_LABEL)),
            "token_used_txns": int(lm.get("token_used_txns", 0)),
            "card_used_txns": int(lm.get("card_used_txns", 0)),
            "seg6": str(row["customer_segment"]),
            "seg6_c": round(float(row["segment_conf"]), 3),
            "profiles_h1": row.get("profiles_h1", ""),
            "profiles_h2": row.get("profiles_h2", ""),
            "profile_change": row.get("profile_change", ""),
            "sec6": str(row["secondary_segments"]),
            "rule_seg": acct_rule_seg_map.get(aid_s, "OTHERS"),
            "rule_metrics": rule_metrics_by_aid.get(aid_s, {}),
            "pay": str(row["payment_class"]),
            "pay_c": round(float(row["payment_conf"]), 3),
            "sp": str(row["spend_persona"]),
            "sp_c": round(float(row["spend_conf"]), 3),
            "tr": str(row["trajectory_class"]),
            "tr_c": round(float(row["trajectory_conf"]), 3),
            "out": bool(row["is_outlier"]),
            "pc1": round(float(row["pc1"]), 3),
            "pc2": round(float(row["pc2"]), 3),
            "spend": round(float(c_row["mean_cycle_spend_chf"]), 1),
            "limit": round(float(c_row["credit_limit_amt"]), 0),
            "util": a_util,
            "payr": round(float(f_row["median_pay_ratio"]), 3),
            "fpr": round(float(f_row["full_pay_rate"]), 3),
            "late": a_late,
            "pdel": round(float(f_row["pay_ratio_delta"]), 3),
            "svel": round(float(f_row["spend_velocity_ratio"]), 3),
            "fp": a_fp,
            "seg": str(c_row["segment_code"]),
            "prod": str(c_row["product"]),
            "card_product": a_strat["current_product"],
            "card_products": a_prods_held,
            "upgrade_target_product": a_strat["upgrade_target_product"],
            "risk_level": a_strat["risk_level"],
            "risk": a_strat["risk"],
            "opportunity": a_strat["opportunity"],
            "risk_or_opportunity": a_strat["risk_or_opportunity"],
            "suggested_offers": list(a_strat["suggested_offers"]),
            "campaign_offer": a_strat["campaign_offer"],
            "retention_upsell_strategy": a_strat["retention_upsell_strategy"],
            "why": _plain_why(row, f_row),
            "drv": str(row["top_drivers"]),
        })

    return {
        "name": name,
        "description": DATASET_DESCRIPTIONS.get(
            name, f"Analyzed credit-card dataset ({len(preds)} accounts)."
        ),
        "total_accounts": len(preds),
        "total_customers": struct_kpis["total_customers"],
        "sampled": len(accounts_list) < len(preds),
        "portfolio": portfolio,
        "alluvial": alluvial,
        "customer_alluvial": customer_alluvial,
        "customer_axis_profiles": customer_axis_profiles,
        "heatmap": heatmap,
        "diagnostics": bundle.diagnostics.to_dict(),
        "cluster_quality": result.cluster_quality.to_dict(),
        "adaptive_weights": result.adaptive_weights.to_dict(),
        "pca_poles": pca_poles,
        "profiles": result.segment_profiles.to_dict(orient="records"),
        "segment_trend_months": segment_trend_months,
        "segment_details": segment_details,
        "rule_segment_trend_months": rule_segment_trend_months,
        "rule_segment_details": rule_segment_details,
        "fingerprints": fingerprints,
        "accounts": accounts_list,
        "customers": customers_list,
    }


def render_dashboard_html(
    *,
    datasets: dict[str, tuple[DatasetBundle, ClassificationResult]],
    benchmark: BenchmarkReport | None = None,
    title: str = "Segment X Behavioral & Payment Intelligence",
    max_accounts: int = 2500,
) -> str:
    """Render a zero-dependency, self-explanatory single-file HTML dashboard & printable report."""
    if not datasets:
        raise ValueError("datasets must contain at least one dataset entry")

    payload = {
        "title": title,
        "datasetOrder": list(datasets.keys()),
        "datasets": {
            name: _serialize_dataset(name, b, r, max_accounts=max_accounts)
            for name, (b, r) in datasets.items()
        },
        "benchmark": benchmark.to_dict() if benchmark is not None else None,
        "featureBlocks": {k: list(v) for k, v in FEATURE_BLOCKS.items()},
        "descriptions": SEGMENT_DESCRIPTIONS,
        "segmentSignals": SEGMENT_SIGNAL_SUMMARY,
        "focusSegments": list(FOCUS_SEGMENTS),
        "ruleSegments": list(RULE_SEGMENTS),
        "ruleFocusSegments": list(RULE_FOCUS_SEGMENTS),
        "ruleDefinitions": RULE_SEGMENT_DEFINITIONS,
        "ruleFormulas": RULE_SEGMENT_FORMULAS,
        "cardProductPriority": list(CARD_PRODUCT_PRIORITY),
        "actions": SEGMENT_ACTIONS,
        "labels": HUMAN_LABELS,
        "axes": {
            "customer_segment": list(CUSTOMER_SEGMENTS),
            "rule_segment": list(RULE_SEGMENTS),
            "payment_class": list(PAYMENT_CLASSES),
            "spend_persona": list(SPEND_PERSONAS),
            "trajectory_class": list(TRAJECTORY_CLASSES),
        },
    }
    json_blob = (
        json.dumps(payload, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
    )
    safe_title = html_lib.escape(title)
    gmm_panel = ""
    if len(datasets) == 1:
        _, result = next(iter(datasets.values()))
        if "gmm_cluster" in result.predictions:
            groups = result.feature_matrix.groupby(result.predictions["gmm_cluster"])
            profiles = groups[["revolving_cycle_rate", "mcc_retail_ecom_share",
                               "mcc_dining_grocery_share", "mcc_travel_only_share",
                               "fx_txn_share"]].mean()
            profiles.columns = ["Revolving cycles", "Retail & online", "Everyday", "Travel", "FX"]
            profiles = profiles.map(lambda x: f"{x:.1%}")
            profiles.insert(0, "Accounts", groups.size())
            profiles.index.name = "Cluster"
            gmm_panel = (
                '<section class="card"><div class="card-head"><div>'
                '<h2>Account segmentation · GMM</h2>'
                '<div class="hint">Gaussian mixture · Full portfolio, all periods. '
                'Mean shares by cluster. Cluster numbers are independent of the business '
                'segments below. Account probabilities are in classifications.csv.</div>'
                '</div></div><div class="table-scroll">'
                + profiles.reset_index().to_html(index=False, border=0)
                + '</div></section>'
            )

            if "profile_change" in result.predictions:
                rows = result.predictions
                changed = rows["profile_change"].eq("Changed")
                missing = rows["profile_change"].eq("Insufficient data")
                mixed = rows["profiles_h2"].str.contains(" + ", regex=False)
                paths = rows.loc[changed].groupby(["profiles_h1", "profiles_h2"]).size()
                table = paths.sort_values(ascending=False).rename("Accounts").reset_index()
                table.columns = ["Statements 1–6", "Statements 7–12", "Accounts"]
                details = (
                    '<details><summary>View confirmed transitions</summary><div class="table-scroll">'
                    + table.to_html(index=False, border=0)
                    + '</div></details>'
                    if not table.empty else ""
                )
                gmm_panel += (
                    '<section class="card"><h2>Mixed profiles and migration</h2>'
                    '<p class="hint">Latest 12 statements · Shopping (e-commerce), travel and '
                    'everyday purchases (groceries). A profile requires purchases in at least '
                    'two cycles per half. Changes require a different profile set and a '
                    'permutation test at the 5% level. These signals are separate from GMM clusters.</p>'
                    f'<p><strong>{mixed.sum():,}</strong> mixed in the second half · '
                    f'<strong>{changed.sum():,}</strong> changed profiles · '
                    f'<strong>{missing.sum():,}</strong> insufficient data</p>'
                    + details + '</section>'
                )

    return (
        _HTML_TEMPLATE.replace("__TITLE__", safe_title)
        .replace("__GMM_PANEL__", gmm_panel)
        .replace("__PAYLOAD_JSON__", json_blob)
        .replace("__LIVE_CSS__", render_live_css())
        .replace("__LIVE_TAB_BTN__", render_live_tab_button())
        .replace("__LIVE_PANEL_HTML__", render_live_panel_html())
        .replace("__LIVE_JS__", render_live_js())
    )


def build_multi_dataset_dashboard(
    *,
    sources: dict[str, Path],
    out_html: Path,
    include_benchmark: bool = True,
    seed: int = 2026,
    max_accounts: int = 2500,
) -> dict[str, Any]:
    """Load multiple datasets, classify blind, optionally run 5-world benchmark, write HTML."""
    clf = CustomerClassifier(seed=seed)
    classified: dict[str, tuple[DatasetBundle, ClassificationResult]] = {}
    for label, path in sources.items():
        b = load_dataset(path)
        classified[label] = (b, clf.fit_predict(b))

    bench = (
        run_multiworld_benchmark(customers=200, months=12, seed=seed)
        if include_benchmark
        else None
    )
    html = render_dashboard_html(
        datasets=classified, benchmark=bench, max_accounts=max_accounts
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return {
        "datasets": list(classified.keys()),
        "out_html": str(out_html),
        "bytes": len(html.encode("utf-8")),
        "has_benchmark": bench is not None,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
:root {
  color-scheme: only dark;
  --bg: #0b1120;
  --surface: #111827;
  --surface2: #1e293b;
  --stat-bg: #0d1526;
  --canvas-bg: #070d19;
  --grid-line: #1e293b;
  --border: #263248;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-ink: #06131f;
  --ok: #34d399;
  --ok-bg: rgba(16,185,129,.14);
  --ok-border: rgba(52,211,153,.45);
  --warn: #fbbf24;
  --danger: #f87171;
  --radius: 14px;
}
[data-theme="light"] {
  color-scheme: only light;
  --brand-red: #E60000;
  --control-height: 32px;
  --radius: 2px;
  --bg: #FFFFFF;
  --surface: #FFFFFF;
  --surface2: #F5F5F3;
  --stat-bg: #F5F5F3;
  --canvas-bg: #FFFFFF;
  --grid-line: #D5D5D2;
  --border: #D5D5D2;
  --text: #222222;
  --muted: #595959;
  --accent: #41669A;
  --accent-ink: #FFFFFF;
  --ok: #00746F;
  --ok-bg: #F0F7F6;
  --ok-border: #00746F;
  --warn: #995000;
  --danger: #B00000;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

header {
  position: sticky; top: 0; z-index: 30;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 14px 24px;
  display: flex; flex-wrap: wrap; align-items: center; gap: 14px; justify-content: space-between;
}
.brand { display: flex; align-items: center; gap: 12px; }
.badge-ch {
  background: #dc2626; color: #fff; font-weight: 800; font-size: 13px;
  width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center; flex-shrink: 0;
}
.brand h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
.brand small { color: var(--muted); font-size: 12.5px; display: block; }
.header-right { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }

.global-search-wrap {
  position: relative; flex: 1 1 290px; max-width: 430px; min-width: 220px;
}
.global-search-input {
  width: 100%; background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 7px 12px; border-radius: 999px; font-size: 12.5px; font-family: inherit;
}
.global-search-input:focus { border-color: var(--accent); outline: none; box-shadow: 0 0 0 2px rgba(56,189,248,.22); }
.global-search-dropdown {
  position: absolute; top: calc(100% + 6px); left: 0; right: 0; z-index: 60;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  box-shadow: 0 14px 32px rgba(0,0,0,.42); max-height: 410px; overflow-y: auto; padding: 6px;
}
.global-search-dropdown[hidden] { display: none !important; }
.gsearch-item {
  width: 100%; text-align: left; background: transparent; color: var(--text);
  border: 1px solid transparent; border-radius: 8px; padding: 8px 10px; cursor: pointer;
  display: flex; flex-direction: column; gap: 3px; font-family: inherit;
}
.gsearch-item:hover, .gsearch-item.is-active {
  background: var(--surface2); border-color: var(--accent);
}
.gsearch-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 700; }
.gsearch-sub { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 11px; color: var(--muted); }
.gsearch-match-tag {
  font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
  background: rgba(56,189,248,.16); color: var(--accent); border: 1px solid rgba(56,189,248,.4);
}
.gsearch-empty { padding: 10px 12px; font-size: 12px; color: var(--muted); }
.gsearch-footer {
  width: 100%; margin-top: 4px; padding: 7px 10px; border-radius: 8px;
  border: 1px dashed var(--border); background: var(--stat-bg); color: var(--accent);
  font-size: 11.5px; font-weight: 700; cursor: pointer; text-align: center; font-family: inherit;
}
.gsearch-footer:hover { border-color: var(--accent); }

.customer-search-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(210px, 100%), 1fr));
  gap: 8px; margin-bottom: 10px; padding: 10px 12px;
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 10px;
}
.csearch-field { display: flex; flex-direction: column; gap: 3px; }
.csearch-field span {
  font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--muted);
}
.csearch-field input {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 10px; border-radius: 8px; font-size: 12px; font-family: inherit; width: 100%;
}
.csearch-field input:focus { border-color: var(--accent); outline: none; }

.subbar {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 10px 24px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
}
.ds-selector { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.ds-selector label { font-size: 12px; font-weight: 600; color: var(--muted); }
.ds-selector select, .btn-outline {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 11px; border-radius: 9px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.btn-outline:hover, .ds-selector select:hover { border-color: var(--accent); }
.tabs { display: flex; gap: 6px; flex-wrap: wrap; }
.tab-btn {
  background: var(--surface2); color: var(--muted); border: 1px solid var(--border);
  padding: 7px 14px; border-radius: 999px; font-size: 12.5px; font-weight: 700; cursor: pointer;
  transition: all .15s;
}
.tab-btn:hover { color: var(--text); border-color: var(--accent); }
.tab-btn.active { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.print-meta { display: none; font-size: 12px; color: var(--muted); padding: 6px 24px; border-bottom: 1px solid var(--border); }

main { max-width: 1360px; margin: 0 auto; padding: 20px 24px 64px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

.hero-card {
  background: linear-gradient(135deg, rgba(56,189,248,.12), rgba(16,185,129,.06));
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: var(--radius); padding: 18px 22px; margin-bottom: 18px;
}
.hero-eyebrow { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--accent); margin-bottom: 6px; }
.hero-facts {
  margin: 0; padding-left: 19px; list-style: disc; display: grid; gap: 6px;
  font-size: 14.5px; line-height: 1.5; color: var(--text);
}
.hero-facts li::marker { color: var(--accent); }
.hero-sub { font-size: 12.5px; color: var(--muted); margin-top: 8px; }
.seg-tier-wrap {
  margin: 8px 0; padding: 7px 9px; border-radius: 8px; background: var(--stat-bg); border: 1px solid var(--border);
}
.seg-tier-head {
  display: flex; justify-content: space-between; align-items: center; gap: 6px;
  font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-bottom: 5px;
}
.seg-tier-bar { display: flex; height: 7px; border-radius: 999px; overflow: hidden; background: var(--surface2); margin-bottom: 5px; }
.seg-tier-pills { display: flex; flex-wrap: wrap; gap: 6px 10px; font-size: 11px; font-variant-numeric: tabular-nums; }
.seg-tier-pill { display: inline-flex; align-items: center; gap: 4px; color: var(--text); }
.seg-rev-box {
  margin: 7px 0; padding: 7px 9px; border-radius: 8px; background: var(--stat-bg); border: 1px solid var(--border);
  font-size: 11.5px; line-height: 1.4; font-variant-numeric: tabular-nums;
}
.seg-rev-note { font-size: 10.5px; color: var(--muted); margin-top: 2px; }
.seg-narrative-mini { margin: 6px 0; font-size: 11.8px; line-height: 1.45; color: var(--text); }
.seg-campaign-callout {
  margin: 8px 0 6px; padding: 9px 11px; border-radius: 9px;
  background: linear-gradient(135deg, rgba(251,191,36,.16), rgba(56,189,248,.13));
  border: 1px solid rgba(251,191,36,.52); border-left: 4px solid var(--warn);
  display: flex; flex-direction: column; gap: 3px;
}
.seg-campaign-badge {
  display: inline-flex; align-items: center; gap: 5px; align-self: flex-start;
  font-size: 10px; font-weight: 800; text-transform: uppercase; letter-spacing: .06em;
  padding: 1px 7px; border-radius: 999px; background: rgba(251,191,36,.22); color: var(--warn);
}
[data-theme="light"] .seg-campaign-callout {
  background: linear-gradient(135deg, rgba(245,158,11,.13), rgba(2,132,199,.09));
  border-color: rgba(217,119,6,.45);
}
[data-theme="light"] .seg-campaign-badge { background: rgba(217,119,6,.16); color: #b45309; }
.seg-campaign-title { font-size: 12.5px; font-weight: 800; color: var(--text); line-height: 1.35; }

.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
  gap: 14px; margin-bottom: 20px;
}
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; border-top: 3px solid var(--accent);
}
.kpi.clickable { cursor: pointer; transition: transform .12s, border-color .15s; }
.kpi.clickable:hover { transform: translateY(-2px); border-color: var(--accent); }
.kpi.ok { border-top-color: var(--ok); }
.kpi.warn { border-top-color: var(--warn); }
.kpi.danger { border-top-color: var(--danger); }
.kpi .label { font-size: 12px; font-weight: 600; color: var(--muted); }
.kpi .val { font-size: 26px; font-weight: 800; margin-top: 4px; font-variant-numeric: tabular-nums; display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.kpi .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
.delta-pill { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; font-variant-numeric: tabular-nums; }

.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr)); gap: 16px; margin-bottom: 20px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 16px; margin-bottom: 20px; }
.ov-pie-row { display: flex; flex-wrap: wrap; align-items: center; gap: 20px; }
.ov-pie-legend {
  flex: 1; min-width: 240px; display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr)); gap: 8px;
}
.ov-pie-item {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  padding: 8px 10px; border-radius: 9px; background: var(--surface2);
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  cursor: pointer; font-size: 12.5px; font-variant-numeric: tabular-nums;
  transition: border-color .15s, transform .12s, background .15s; text-align: left; color: var(--text);
}
.ov-pie-item:hover { transform: translateY(-1px); border-color: var(--accent); }
.ov-pie-item.active { background: var(--surface); border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56,189,248,.22); }
.ov-seg-filters { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }
.ov-seg-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
  border-radius: 999px; background: var(--surface2); border: 1px solid var(--border);
  color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
  font-variant-numeric: tabular-nums; transition: border-color .15s, color .15s, background .15s;
}
.ov-seg-chip:hover { color: var(--text); border-color: var(--accent); }
.ov-seg-chip.active { color: var(--text); background: var(--surface); border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56,189,248,.20); }
.seg6-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(360px, 100%), 1fr)); gap: 12px; }
.seg6-tile {
  background: var(--surface2); border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 10px; padding: 12px 14px; cursor: pointer; transition: transform .12s, border-color .15s;
}
.seg6-tile:hover { transform: translateY(-1px); border-color: var(--accent); }
.seg6-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 5px; font-variant-numeric: tabular-nums; }
.seg6-title { font-weight: 700; font-size: 13.5px; display: flex; align-items: center; gap: 8px; }
.seg6-desc { font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }
.seg6-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-top: 7px; font-size: 11px; color: var(--muted); }
.sec-tag {
  display: inline-block; margin-top: 3px; font-size: 10px; color: var(--muted);
  background: var(--stat-bg); border: 1px solid var(--border); padding: 1px 6px; border-radius: 999px;
}
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 18px 20px; margin-bottom: 20px;
}
.grid-3 .card, .grid-2 .card { margin-bottom: 0; }
.card-head {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
  margin-bottom: 14px; flex-wrap: wrap;
}
.card h2 { margin: 0; font-size: 16px; font-weight: 700; }
.card .hint { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
.shift-tag {
  font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
  background: var(--surface2); border: 1px solid var(--border); color: var(--accent);
}

.bar-row {
  margin-bottom: 12px; padding: 6px 8px; border-radius: 8px; cursor: pointer;
  transition: background .12s;
}
.bar-row:hover { background: var(--surface2); }
.bar-meta {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 13px; margin-bottom: 3px; font-variant-numeric: tabular-nums;
}
.bar-meta .seg-name { font-weight: 600; display: flex; align-items: center; gap: 7px; }
.bar-desc { font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.seg-icon { display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; line-height: 0; }
.seg-icon-badge { width: 28px; height: 28px; border-radius: 6px; border: 1px solid; display: inline-grid; place-items: center; flex-shrink: 0; }
.bar-track { position: relative; height: 10px; background: var(--surface2); border-radius: 999px; overflow: visible; }
.bar-fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
.bar-ref-tick { position: absolute; top: -3px; width: 2px; height: 16px; background: var(--text); border-radius: 1px; pointer-events: none; }

.strip-row {
  display: grid; grid-template-columns: 205px 1fr 110px; gap: 12px; align-items: center;
  padding: 6px 10px; border-radius: 9px; cursor: pointer; border: 1px solid transparent;
  margin-bottom: 5px; font-size: 12.5px;
}
.strip-row:hover { background: var(--surface2); }
.strip-row.active { border-color: var(--accent); background: var(--surface2); font-weight: 700; }
.strip-row .sname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.strip-bar { display: flex; height: 20px; border-radius: 6px; overflow: hidden; background: var(--stat-bg); }
.strip-seg { height: 100%; transition: width .25s; }
.strip-jsd { text-align: right; font-size: 11.5px; color: var(--muted); white-space: nowrap; }

.alluvial-kpis { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }
.akpi {
  flex: 1; min-width: 240px; background: var(--stat-bg); border: 1px solid var(--border);
  border-radius: 10px; padding: 12px 14px; font-size: 12.5px; cursor: pointer;
}
.akpi:hover { border-color: var(--accent); }
.akpi strong { display: block; font-size: 15.5px; margin-top: 3px; font-variant-numeric: tabular-nums; }
.alluvial-svg { width: 100%; max-width: 680px; height: auto; display: block; margin: 0 auto; }
.alluvial-ribbon { cursor: pointer; transition: opacity .15s; }
.alluvial-ribbon:hover { opacity: 0.95 !important; }

.preset-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.preset-btn {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
}
.preset-btn:hover { border-color: var(--accent); }
.preset-btn.active { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }

.profile-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 14px; }
.pcard {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 11px;
  padding: 15px 16px; border-top: 3px solid var(--accent); cursor: pointer;
  transition: transform .12s, border-color .15s;
}
.pcard:hover { transform: translateY(-2px); border-color: var(--accent); }
.pcard h3 { margin: 0 0 5px; font-size: 14px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.pcard p { margin: 0 0 10px; font-size: 12px; color: var(--muted); min-height: 36px; }
.action-pill {
  display: inline-block; font-size: 11.5px; font-weight: 600; padding: 3px 9px; border-radius: 6px;
  background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); margin-bottom: 10px;
}
.pstats { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; font-size: 11.5px; }
.pstats div { background: var(--stat-bg); padding: 6px 8px; border-radius: 7px; }
.pstats span { display: block; color: var(--muted); font-size: 11px; }
.pstats strong { font-size: 13px; font-variant-numeric: tabular-nums; }

.trust-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 18px; font-size: 12px; }
.trust-chip {
  background: var(--surface); border: 1px solid var(--border); border-radius: 999px;
  padding: 5px 12px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px;
  font-variant-numeric: tabular-nums;
}
.trust-chip strong { color: var(--text); }
.trust-chip.verified { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); font-weight: 600; }

.pca-wrap { position: relative; width: 100%; }
#pcaCanvas {
  width: 100%; height: 420px; background: var(--canvas-bg); border: 1px solid var(--border);
  border-radius: 10px; display: block; cursor: crosshair;
}
.tooltip {
  position: absolute; pointer-events: none; display: none; z-index: 20;
  background: var(--surface); border: 1px solid var(--accent); border-radius: 8px;
  padding: 10px 12px; font-size: 12px; max-width: 330px; box-shadow: 0 10px 25px rgba(0,0,0,.35);
}
.legend { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.leg-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; font-size: 11.5px;
  border-radius: 999px; background: var(--surface2); border: 1px solid var(--border);
  cursor: pointer; user-select: none;
}
.leg-chip.dim { opacity: 0.35; }
.toggle-group { display: inline-flex; gap: 3px; background: var(--surface2); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }
.tbtn {
  background: transparent; border: none; color: var(--muted); padding: 5px 10px;
  border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.tbtn.active { background: var(--accent); color: var(--accent-ink); }

.hm-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { padding: 7px 8px; text-align: left; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; background: var(--surface2); }
th.sortable { cursor: pointer; user-select: none; }
th.sortable:hover { color: var(--accent); }
tr:hover td { background: rgba(56,189,248,.06); }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.hm-cell { text-align: center; font-weight: 700; border-radius: 5px; font-variant-numeric: tabular-nums; cursor: pointer; min-width: 68px; }
.hm-cell:hover { outline: 2px solid var(--accent); outline-offset: -2px; }

.audit-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 11.5px; margin-top: 8px; }
.audit-grid div { background: var(--stat-bg); padding: 7px 9px; border-radius: 7px; border: 1px solid var(--border); }
.audit-grid span { display: block; color: var(--muted); font-size: 11px; }
.audit-grid strong { font-size: 13px; font-variant-numeric: tabular-nums; }

.weights-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 12px; }
.wblock { background: var(--surface2); border-radius: 10px; padding: 12px; border: 1px solid var(--border); }
.wblock-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.wblock h4 { margin: 0; font-size: 11.5px; text-transform: uppercase; letter-spacing: .05em; color: var(--accent); }
.wcos { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
.wrow { display: flex; align-items: center; gap: 7px; font-size: 11px; margin-bottom: 5px; }
.wrow .wname { width: 125px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.wrow .wtrack { position: relative; flex: 1; height: 7px; background: var(--stat-bg); border-radius: 4px; overflow: visible; }
.wrow .wfill { height: 100%; border-radius: 4px; }
.wrow .wref { position: absolute; top: -2px; width: 2px; height: 11px; background: var(--text); }
.wrow .wval { width: auto; min-width: 78px; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 11px; white-space: nowrap; }

.pill { display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
.filter-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; align-items: center; }
.filter-bar input, .filter-bar select {
  background: var(--surface2); color: var(--text); border: 1px solid var(--border);
  padding: 6px 10px; border-radius: 8px; font-size: 12px;
}
.active-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; align-items: center; min-height: 24px; }
.fchip {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  background: rgba(56,189,248,.16); color: var(--accent); border: 1px solid var(--accent);
  font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.sampled-banner {
  display: none; margin-bottom: 10px; padding: 8px 12px; border-radius: 8px;
  background: rgba(245,158,11,.14); border: 1px solid rgba(245,158,11,.45);
  color: var(--warn); font-size: 12px; font-weight: 600;
}
.pager { display: flex; justify-content: center; align-items: center; gap: 10px; margin-top: 10px; font-size: 12px; color: var(--muted); }
.table-scroll { max-height: 520px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; }
.dropped-box { margin-top: 10px; font-size: 12px; color: var(--muted); }
.dropped-box code { background: var(--stat-bg); padding: 2px 6px; border-radius: 5px; color: var(--warn); border: 1px solid var(--border); }

/* ==================== CUSTOMER VIEW & MULTI-STRUCTURE DRILL-DOWN ==================== */
.explorer-head-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
tr.drill-row { cursor: pointer; }
tr.drill-row.is-active td { background: rgba(56,189,248,.12); }
.cust-cell-name { font-weight: 700; font-size: 12.5px; color: var(--text); }
.cust-cell-sub { font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 5px; align-items: center; margin-top: 2px; }
.struct-tags { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.struct-tag {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
  background: var(--stat-bg); color: var(--muted); border: 1px solid var(--border); white-space: nowrap;
}
.struct-tag.multi { background: rgba(56,189,248,.14); color: var(--accent); border-color: rgba(56,189,248,.45); }
.struct-tag.owner { background: var(--ok-bg); color: var(--ok); border-color: var(--ok-border); }
.struct-tag.coholder { background: rgba(196,181,253,.14); color: #c4b5fd; border-color: rgba(196,181,253,.45); }
[data-theme="light"] .struct-tag.coholder { color: #6d28d9; background: rgba(124,58,237,.10); border-color: rgba(124,58,237,.35); }
.struct-tag.virt { background: rgba(45,212,191,.14); color: #2dd4bf; border-color: rgba(45,212,191,.4); }
[data-theme="light"] .struct-tag.virt { color: #0f766e; background: rgba(13,148,136,.10); }
.struct-tag.warn { background: rgba(251,191,36,.14); color: var(--warn); border-color: rgba(251,191,36,.45); }
.struct-tag.danger { background: rgba(248,113,113,.15); color: var(--danger); border-color: rgba(248,113,113,.45); }
.drill-link {
  background: none; border: none; padding: 0; color: var(--accent); font: inherit; font-weight: 700;
  cursor: pointer; text-decoration: underline; text-underline-offset: 2px;
}
.drill-link:hover { opacity: 0.82; }

#customerDetailView {
  border-left: 4px solid var(--accent);
  background: linear-gradient(180deg, rgba(56,189,248,.06), transparent 160px), var(--surface);
  scroll-margin-top: 84px;
}
#customerDetailView[hidden] { display: none !important; }
.cd-top {
  display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between;
  gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
}
.cd-title { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 0 0 4px; font-size: 18px; font-weight: 800; }
.cd-meta { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 12px; color: var(--muted); }
.cd-kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 10px; margin-bottom: 16px;
}
.cd-kpi {
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 10px;
  padding: 10px 12px;
}
.cd-kpi span { display: block; font-size: 11px; font-weight: 600; color: var(--muted); }
.cd-kpi strong { display: block; font-size: 16px; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
.cd-kpi small { display: block; font-size: 11px; color: var(--muted); margin-top: 2px; }

.struct-tree-wrap {
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; margin-bottom: 16px; overflow-x: auto;
}
.struct-tree-title {
  font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
  color: var(--accent); margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
}
.st-root {
  display: inline-flex; flex-wrap: wrap; align-items: center; gap: 8px;
  background: var(--surface); border: 2px solid var(--accent); border-radius: 10px;
  padding: 8px 12px; font-size: 12.5px; font-weight: 700;
}
.st-branches {
  margin-left: 18px; padding-left: 18px; border-left: 2px solid var(--border);
  margin-top: 10px; display: flex; flex-direction: column; gap: 10px;
}
.st-branch { position: relative; }
.st-branch::before {
  content: ""; position: absolute; left: -18px; top: 16px; width: 16px; height: 2px;
  background: var(--border);
}
.st-acct-node {
  background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
  border-radius: 9px; padding: 9px 12px;
}
.st-acct-node.is-highlight { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56,189,248,.22); }
.st-acct-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 10px;
  font-size: 12px; margin-bottom: 6px;
}
.st-cards-row {
  margin-left: 12px; padding-left: 12px; border-left: 2px dashed var(--border);
  display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;
}
.st-card-leaf {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 8px;
  padding: 5px 9px; font-size: 11px; display: inline-flex; flex-wrap: wrap; align-items: center; gap: 5px;
}
.st-card-leaf.is-self { border-color: rgba(56,189,248,.45); }

.struct-cards-list { display: flex; flex-direction: column; gap: 14px; }
.struct-card {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 11px;
  padding: 14px 16px; border-left: 4px solid var(--accent);
}
.struct-card.is-highlight { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56,189,248,.22); }
.struct-card-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  margin-bottom: 10px;
}
.struct-card-metrics {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
  gap: 8px; margin: 10px 0;
}
.struct-card-metrics div {
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 8px; padding: 6px 9px;
}
.struct-card-metrics span { display: block; font-size: 10.5px; color: var(--muted); }
.struct-card-metrics strong { font-size: 13px; font-variant-numeric: tabular-nums; }
.struct-card-why {
  font-size: 12px; color: var(--muted); margin: 8px 0 10px; padding: 7px 10px;
  background: var(--stat-bg); border-radius: 7px; border: 1px solid var(--border);
}
.ph-strip-wrap {
  margin: 8px 0 10px; padding: 8px 10px; background: var(--stat-bg);
  border: 1px solid var(--border); border-radius: 8px; font-size: 11.5px;
}
.ph-strip-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 6px; margin-bottom: 6px; color: var(--muted);
}
.ph-cells { display: flex; flex-wrap: wrap; gap: 3px; }
.ph-cell {
  display: inline-flex; align-items: center; justify-content: center;
  width: 20px; height: 21px; border-radius: 5px; font-size: 11px; font-weight: 700;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; border: 1px solid var(--border);
}
.ph-b { background: var(--ok-bg); color: var(--ok); border-color: var(--ok-border); }
.ph-m { background: rgba(251,191,36,.16); color: var(--warn); border-color: rgba(251,191,36,.48); }
.ph-n { background: rgba(56,189,248,.14); color: var(--accent); border-color: rgba(56,189,248,.42); }
.ph-z { background: var(--surface); color: var(--muted); opacity: .72; }
.ph-dq { background: rgba(244,63,94,.18); color: var(--danger); border-color: rgba(244,63,94,.52); }
.struct-cards-table { margin-top: 8px; overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; }
.struct-cards-table table { font-size: 11.5px; }
.struct-cards-table th, .struct-cards-table td { padding: 5px 8px; }

.hier-summary-bar {
  display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; justify-content: space-between;
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 9px;
  padding: 8px 12px; margin-bottom: 12px; font-size: 11.5px; color: var(--muted);
}
.hier-summary-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.htag {
  display: inline-flex; align-items: center; gap: 4px; padding: 2px 7px; border-radius: 999px;
  font-size: 10.5px; font-weight: 800; letter-spacing: .02em; white-space: nowrap;
}
.htag-tla { background: rgba(56,189,248,.18); color: var(--accent); border: 1px solid rgba(56,189,248,.5); }
.htag-kost { background: rgba(251,191,36,.16); color: var(--warn); border: 1px solid rgba(251,191,36,.5); }
.htag-haka { background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); }
.htag-2ka { background: rgba(45,212,191,.16); color: #2dd4bf; border: 1px solid rgba(45,212,191,.48); }
[data-theme="light"] .htag-2ka { color: #0f766e; background: rgba(13,148,136,.12); }
.htag-zuka { background: rgba(196,181,253,.16); color: #c4b5fd; border: 1px solid rgba(196,181,253,.5); }
[data-theme="light"] .htag-zuka { color: #6d28d9; background: rgba(124,58,237,.11); border-color: rgba(124,58,237,.4); }

.st-kost-wrap {
  margin-left: 16px; padding-left: 14px; border-left: 2px solid rgba(251,191,36,.45);
  margin-top: 8px; display: flex; flex-direction: column; gap: 8px;
}
.st-kost-node {
  position: relative; background: var(--surface2); border: 1px solid var(--border);
  border-left: 3px solid var(--warn); border-radius: 8px; padding: 7px 10px;
}
.st-kost-node::before {
  content: ""; position: absolute; left: -14px; top: 14px; width: 12px; height: 2px;
  background: rgba(251,191,36,.5);
}
.st-kost-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 6px; font-size: 11.5px; margin-bottom: 4px;
}
.st-priv-groups {
  margin-left: 14px; padding-left: 14px; border-left: 2px solid var(--border);
  margin-top: 8px; display: flex; flex-direction: column; gap: 7px;
}
.st-priv-group { position: relative; }
.st-priv-group::before {
  content: ""; position: absolute; left: -14px; top: 12px; width: 12px; height: 2px;
  background: var(--border);
}
.st-priv-group-head { display: flex; align-items: center; gap: 6px; margin-bottom: 5px; font-size: 11px; color: var(--muted); }
.st-level-note { font-size: 11px; color: var(--muted); font-style: italic; }
.st-kost-section-lbl {
  font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;
  color: var(--muted); margin: 6px 0 3px 12px;
}
.hier-svg-wrap {
  margin: 8px 0 10px; padding: 10px; background: var(--canvas-bg);
  border: 1px solid var(--border); border-radius: 9px; overflow-x: auto;
}
.hier-svg { display: block; height: auto; }
.hier-svg-legend {
  display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 10.5px; color: var(--muted);
  margin-bottom: 6px; align-items: center;
}
.hier-svg-swatch {
  display: inline-block; width: 10px; height: 10px; border-radius: 3px; vertical-align: middle; margin-right: 4px;
}

/* ==================== SEGMENT PROFILES, CHARTS, AI INSIGHTS & SIDE-BY-SIDE COMPARE ==================== */
.seg6-kpis {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 8px 0;
  font-size: 11px; font-variant-numeric: tabular-nums;
}
.seg6-kpi-box {
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 7px; padding: 5px 7px;
}
.seg6-kpi-box span { display: block; color: var(--muted); font-size: 10px; }
.seg6-kpi-box strong { font-size: 12px; color: var(--text); }
.focus-pill {
  font-size: 9.5px; font-weight: 800; text-transform: uppercase; letter-spacing: .04em;
  padding: 1px 6px; border-radius: 999px; background: rgba(56,189,248,.16);
  color: var(--accent); border: 1px solid rgba(56,189,248,.45);
}
.seg-picker-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(210px, 100%), 1fr));
  gap: 10px; margin-bottom: 16px;
}
.seg-pick-btn {
  text-align: left; background: var(--surface2); color: var(--text);
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 10px; padding: 10px 12px; cursor: pointer; transition: transform .12s, border-color .15s, box-shadow .15s;
}
.seg-pick-btn:hover { transform: translateY(-1px); border-color: var(--accent); }
.seg-pick-btn.active {
  background: var(--surface); border-color: var(--accent);
  box-shadow: 0 0 0 2px rgba(56,189,248,.22);
}
.seg-detail-head {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
  gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
}
.seg-metrics-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(185px, 100%), 1fr));
  gap: 10px; margin-bottom: 16px;
}
.seg-metric-card {
  background: var(--stat-bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
}
.seg-metric-card span { display: block; font-size: 11px; font-weight: 600; color: var(--muted); }
.seg-metric-card strong { display: block; font-size: 17px; font-weight: 800; margin-top: 3px; font-variant-numeric: tabular-nums; }
.seg-metric-card small { display: block; font-size: 11px; color: var(--muted); margin-top: 2px; }
.seg-ai-box {
  background: linear-gradient(135deg, rgba(56,189,248,.10), rgba(16,185,129,.06));
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 11px; padding: 14px 16px; margin-bottom: 16px;
}
.seg-ai-eyebrow {
  font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: .06em;
  color: var(--accent); margin-bottom: 5px;
}
.seg-ai-narrative { margin: 0 0 12px; font-size: 13.5px; line-height: 1.55; color: var(--text); }
.seg-ai-cards {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(250px, 100%), 1fr)); gap: 10px;
}
.seg-ai-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
}
.seg-ai-card .ai-lbl {
  font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: .05em;
  color: var(--muted); margin-bottom: 4px;
}
.seg-ai-card .ai-txt { font-size: 12.5px; font-weight: 600; line-height: 1.45; }
.seg-charts-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr)); gap: 14px;
}
.seg-chart-card {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 11px; padding: 13px 15px;
}
.seg-chart-card h3 { margin: 0 0 3px; font-size: 13.5px; font-weight: 700; }
.seg-chart-card .hint { font-size: 11.5px; color: var(--muted); margin-bottom: 10px; }
.seg-svg { width: 100%; height: auto; display: block; }
.pie-layout { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }
.pie-legend { flex: 1; min-width: 165px; font-size: 12px; }
.pie-leg-row {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  padding: 4px 0; border-bottom: 1px dashed var(--border); font-variant-numeric: tabular-nums;
}
.pie-leg-row:last-child { border-bottom: none; }
.tokens-used-section {
  margin-top: 12px; padding-top: 11px; border-top: 1px solid var(--border);
}
.tokens-used-head {
  display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
  flex-wrap: wrap; margin-bottom: 7px;
}
.tokens-used-title {
  font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: .05em;
  color: var(--text);
}
.tokens-used-rule { font-size: 10.5px; color: var(--muted); }
.tokens-used-bar {
  display: flex; width: 100%; height: 9px; border-radius: 999px; overflow: hidden;
  background: var(--stat-bg); margin-bottom: 7px;
}
.tokens-used-bar > span { display: block; height: 100%; }
.tokens-used-channels {
  display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px;
}
.tokens-used-chip {
  font-size: 10.5px; padding: 2px 7px; border-radius: 999px; background: var(--stat-bg);
  border: 1px solid var(--border); color: var(--muted); font-variant-numeric: tabular-nums;
}
.tokens-used-chip strong { color: var(--text); font-weight: 700; }
.non-token-customers-section {
  margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border);
}
.non-token-cust-list {
  display: flex; flex-direction: column; gap: 5px; margin-top: 6px; max-height: 220px; overflow-y: auto;
}
.non-token-cust-item {
  width: 100%; display: flex; justify-content: space-between; align-items: center; gap: 8px;
  flex-wrap: wrap; text-align: left; padding: 5px 8px; border-radius: 8px;
  background: var(--stat-bg); border: 1px solid var(--border); color: var(--text);
  font-size: 11px; font-family: inherit; cursor: pointer; font-variant-numeric: tabular-nums;
}
.non-token-cust-item:hover { border-color: var(--accent); background: var(--surface2); }
.non-token-actions {
  display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 7px;
}
.cmp-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; align-items: center; }
.cmp-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 999px;
  font-size: 11.5px; font-weight: 700; background: var(--surface2); color: var(--muted);
  border: 1px solid var(--border); cursor: pointer;
}
.cmp-chip.on { color: var(--text); border-color: var(--accent); background: rgba(56,189,248,.12); }
.def-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 10px;
}
.def-item {
  background: var(--surface2); border: 1px solid var(--border); border-left: 3px solid var(--accent);
  border-radius: 9px; padding: 10px 12px; font-size: 12px;
}
.def-item strong { font-size: 13px; display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }

@media (max-width: 768px) {
  header { position: static; padding: 12px 14px; }
  .subbar { padding: 10px 14px; }
  main { padding: 14px 12px 44px; }
  .strip-row { grid-template-columns: 1fr auto; grid-template-rows: auto auto; gap: 5px 8px; }
  .strip-row .sname { grid-column: 1; grid-row: 1; white-space: normal; }
  .strip-row .strip-jsd { grid-column: 2; grid-row: 1; }
  .strip-row .strip-bar { grid-column: 1 / -1; grid-row: 2; }
  .audit-grid { grid-template-columns: repeat(2, 1fr); }
}

.risk-opp-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 18px;
}
@media (max-width: 960px) { .risk-opp-grid { grid-template-columns: 1fr; } }
.risk-opp-panel { border-top: 3px solid var(--border); }
.risk-opp-panel.is-risk { border-top-color: var(--danger); }
.risk-opp-panel.is-opportunity { border-top-color: var(--ok); }
.ro-summary-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }
.ro-chip-btn {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 999px;
  font-size: 11.5px; font-weight: 600; font-family: inherit; cursor: pointer;
  background: var(--stat-bg); border: 1px solid var(--border); color: var(--text);
  font-variant-numeric: tabular-nums;
}
.ro-chip-btn:hover { border-color: var(--accent); background: var(--surface2); }
.ro-list { display: flex; flex-direction: column; gap: 10px; }
.ro-item {
  background: var(--stat-bg); border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 10px; padding: 11px 13px; cursor: pointer; transition: border-color .15s, background .15s;
}
.ro-item:hover { border-color: var(--accent); background: var(--surface2); }
.ro-item-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 5px; }
.ro-item-title { display: inline-flex; align-items: center; gap: 7px; font-size: 13.5px; font-weight: 700; }
.ro-type-badge {
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 800;
  letter-spacing: .02em; text-transform: uppercase;
}
.ro-type-badge.high_risk { background: rgba(239,68,68,.16); color: var(--danger); border: 1px solid rgba(239,68,68,.4); }
.ro-type-badge.watch { background: rgba(245,158,11,.16); color: var(--warn); border: 1px solid rgba(245,158,11,.4); }
.ro-type-badge.opportunity { background: rgba(16,185,129,.16); color: var(--ok); border: 1px solid rgba(16,185,129,.4); }
.ro-insight { font-size: 12.5px; font-weight: 700; line-height: 1.35; margin-bottom: 4px; }
.ro-action { font-size: 11.5px; color: var(--muted); line-height: 1.35; margin-bottom: 7px; }
.ro-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 11.5px; }

  @media print {
  header { position: static; }
  .subbar, .header-right, #globalCustomerSearchWrap, .customer-search-grid, .toggle-group, .filter-bar, .preset-row, .active-chips, .pager, #cdBackBtn, .explorer-head-actions, .cmp-chips, #segProfileJumpBtn, #ruleSegProfileJumpBtn { display: none !important; }
  .print-meta { display: block !important; }
  .tab-panel { display: block !important; }
  .card { break-inside: avoid; box-shadow: none; }
  #explorerCard { break-inside: auto; }
  .table-scroll { max-height: none; overflow: visible; }
  thead { display: table-header-group; }
  tr { break-inside: avoid; }
}
__LIVE_CSS__

/* UCC light theme, scoped to the dashboard. */
[data-theme="light"] body {
  font-family: "Helvetica Neue", Arial, sans-serif;
  font-variant-numeric: tabular-nums;
}
[data-theme="light"] :is(button, select, input) { font-family: inherit; }
[data-theme="light"] .badge-ch {
  background: transparent; color: var(--brand-red); border-left: 4px solid;
  border-radius: 0; padding-left: 12px; width: auto; height: 24px; font-size: 18px;
}
[data-theme="light"] .brand h1 { font-size: 19px; font-weight: 500; }
[data-theme="light"] .header-right { gap: 12px; max-width: 100%; }
[data-theme="light"] :is(.global-search-input, .ds-selector select, .csearch-field input, .btn-outline, .preset-btn, .tbtn) {
  min-height: var(--control-height);
  padding: 6px 12px;
  font-size: 13px; line-height: 18px; font-weight: 400;
  border-radius: 1px;
}
[data-theme="light"] :is(.btn-outline, .preset-btn, .tbtn):not([hidden]) {
  display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  text-align: center; max-width: 100%; overflow-wrap: anywhere;
}
[data-theme="light"] :is(.global-search-input, .ds-selector select, .csearch-field input, .header-right .btn-outline) {
  background: var(--surface); border: 1px solid var(--text);
}
[data-theme="light"] .header-right #authUserBtn {
  color: white; background: var(--brand-red); border-color: var(--brand-red);
  border-radius: 2px; font-weight: 700;
}
[data-theme="light"] .header-right #authUserBtn:hover { background: #B00000; border-color: #B00000; }
[data-theme="light"] .toggle-group {
  padding: 0; gap: 0; border: 0; border-radius: 1px; background: transparent; flex-wrap: wrap;
}
[data-theme="light"] .tbtn { border: 1px solid var(--border); }
[data-theme="light"] :is(.tbtn, .preset-btn).active { border-color: var(--accent); font-weight: 600; }
@media (max-width: 768px) {
  [data-theme="light"] .header-right { gap: 8px; }
  [data-theme="light"] .header-right .btn-outline { padding-inline: 9px; }
}
[data-theme="light"] .tab-btn {
  background: transparent; border: 0; border-bottom: 3px solid transparent;
  border-radius: 0; padding: 10px 8px; font-size: 14px; font-weight: 400;
}
[data-theme="light"] .tab-btn.active {
  border-bottom-color: var(--brand-red); color: var(--text); font-weight: 600;
}
[data-theme="light"] :is(.tab-btn, .btn-outline):hover { color: #B00000; }
[data-theme="light"] .hero-card {
  background: var(--surface); border: 0; border-bottom: 1px solid var(--border);
  padding: 8px 0 24px; margin-bottom: 24px;
}
[data-theme="light"] .hero-eyebrow {
  color: var(--text); font-size: clamp(20px, 2vw, 30px); font-weight: 400;
  text-transform: none; letter-spacing: -.025em; line-height: 1.2; margin-bottom: 16px;
}
[data-theme="light"] .hero-facts li::marker { color: var(--brand-red); }
[data-theme="light"] .kpi { border-top-width: 2px; padding: 16px; }
[data-theme="light"] .kpi .val { font-size: 32px; font-weight: 400; letter-spacing: -.035em; }
[data-theme="light"] .card h2 { font-size: 22px; font-weight: 400; letter-spacing: -.02em; }
[data-theme="light"] :is(.card .hint, .kpi .label, .kpi .sub) { font-size: 13px; }
[data-theme="light"] th {
  text-transform: none; letter-spacing: normal; font-weight: 500;
  font-size: 13px; border-bottom-color: var(--muted);
}
[data-theme="light"] .table-scroll :is(th, td) { height: 44px; }
[data-theme="light"] tr:hover td { background: #F0F7F6; }
@media (min-width: 769px) {
  [data-theme="light"] :is(header, .subbar) { padding-inline: max(24px, (100% - 1312px) / 2); }
}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="badge-ch">CH</div>
    <div>
      <h1>__TITLE__</h1>
      <small>6 Customer Segments · Payment Health, Spending Habits &amp; Early Risk Warnings</small>
    </div>
  </div>
  <div class="global-search-wrap" id="globalCustomerSearchWrap" role="search">
    <input
      id="globalCustomerSearchInput"
      class="global-search-input"
      type="search"
      autocomplete="off"
      placeholder="Search customer by ID, name, first or last name... (/)"
      aria-label="Search customer by ID, name, first name, or last name"
      aria-expanded="false"
      aria-controls="globalCustomerSearchResults"
    />
    <div class="global-search-dropdown" id="globalCustomerSearchResults" role="listbox" hidden></div>
  </div>
  <div class="header-right">
    <button class="btn-outline" id="themeBtn" title="Switch light / dark theme">Dark Mode</button>
    <button class="btn-outline" id="printBtn">Print / PDF Report</button>
    <button class="btn-outline" id="authUserBtn" type="button" hidden>Sign In</button>
  </div>
</header>

<div class="subbar">
  <div class="tabs" role="tablist">
    __LIVE_TAB_BTN__
    <button class="tab-btn active" id="tab-overview" data-tab="overview">Overview</button>
    <button class="tab-btn" id="tab-segments" data-tab="segments">Segment Profiles</button>
    <button class="tab-btn" id="tab-rules" data-tab="rules">Rule-Based Segments</button>
    <button class="tab-btn" id="tab-customers" data-tab="customers">Customer Lookup</button>
    <button class="tab-btn" id="tab-technical" data-tab="technical">Technical Proof</button>
  </div>
  <div class="ds-selector">
    <label for="dsSelect">Dataset:</label>
    <select id="dsSelect"></select>
    <span id="compareWrap" style="display:none;align-items:center;gap:6px">
      <label for="refSelect">Compare vs:</label>
      <select id="refSelect"></select>
    </span>
  </div>
</div>
<div class="print-meta" id="printMeta"></div>

<main>
  <!-- ==================== TAB 1: PLAIN-ENGLISH OVERVIEW ==================== -->
  <div class="tab-panel active" id="panel-overview">
    <section class="hero-card" id="heroTakeaway"></section>

    __GMM_PANEL__
    <section class="kpi-grid" id="kpiGrid"></section>

    <section class="card" id="overviewSegPieCard">
      <div class="card-head">
        <div>
          <h2>Customer Segments</h2>
          <div class="hint" id="overviewPieHint">Click any slice or segment to view its details below</div>
        </div>
      </div>
      <div id="overviewSegPieChart"></div>
    </section>

    <section class="card" id="customerSegmentsCard">
      <div class="card-head">
        <div>
          <h2>Customer Segmentation (Core &amp; Rule-Based Segments)</h2>
          <div class="hint" id="overviewSegHint">Select a segment from the pie chart or filters to inspect spend, revenue, churn risk, card type, and actions</div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <div class="toggle-group" id="overviewSegModeToggle" role="group" aria-label="Segmentation method">
            <button class="tbtn active" data-mode="clustering" type="button">AI Clustering (6)</button>
            <button class="tbtn" data-mode="rules" type="button">Rule-Based (6)</button>
          </div>
          <span class="shift-tag" id="seg6ShiftTag" style="display:none"></span>
          <button class="btn-outline" id="openCompareSegmentsBtn" type="button">Compare Side by Side &rarr;</button>
        </div>
      </div>
      <div class="ov-seg-filters" id="overviewSegFilterBar" role="group" aria-label="Select customer segment"></div>
      <div class="seg6-grid" id="seg6Grid"></div>
    </section>

    <section class="risk-opp-grid" id="overviewRiskOpportunityGrid" aria-label="Separate Risk and Opportunity panels">
      <div class="card risk-opp-panel is-risk" id="overviewRiskPanel">
        <div class="card-head">
          <div>
            <h2>Risks</h2>
            <div class="hint" id="overviewRiskHint">Credit, repayment, and churn risks across segments and active cardholders</div>
          </div>
          <div id="overviewRiskHeadMeta" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"></div>
        </div>
        <div class="ro-summary-chips" id="overviewRiskBreakdown"></div>
        <div class="ro-list" id="overviewRiskSegments"></div>
      </div>

      <div class="card risk-opp-panel is-opportunity" id="overviewOpportunityPanel">
        <div class="card-head">
          <div>
            <h2>Opportunities</h2>
            <div class="hint" id="overviewOpportunityHint">Card tier upgrades, limit headroom, and loyalty growth opportunities</div>
          </div>
          <div id="overviewOpportunityHeadMeta" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"></div>
        </div>
        <div class="ro-summary-chips" id="overviewOpportunityBreakdown"></div>
        <div class="ro-list" id="overviewOpportunitySegments"></div>
      </div>
    </section>

    <section class="grid-3" id="axesGrid"></section>

    <section class="card" id="shiftStripSection" style="display:none">
      <div class="card-head">
        <div>
          <h2>How Customer Groups Change Across Datasets</h2>
          <div class="hint">Click any row to switch datasets and see how customer segments, payment risk, spending habits, and trends shift</div>
        </div>
        <div class="toggle-group" id="stripAxisToggle">
          <button class="tbtn active" data-axis="customer_segment">Customer Segment</button>
          <button class="tbtn" data-axis="payment_class">How They Pay</button>
          <button class="tbtn" data-axis="spend_persona">How They Spend</button>
          <button class="tbtn" data-axis="trajectory_class">Trend</button>
        </div>
      </div>
      <div id="shiftStripBox"></div>
      <div class="legend" id="stripLegend"></div>
    </section>

    <section class="card" id="overviewContractBehaviorCard">
      <div class="card-head">
        <div>
          <h2>Contract vs Real Payment Behavior</h2>
          <div class="hint">A customer's contract (Full Pay vs Minimum Pay) often differs from how they actually pay — click either filter or any flow ribbon to inspect those customers</div>
        </div>
        <div class="toggle-group" id="alluvialModeToggle">
          <button class="tbtn active" data-mode="count" type="button">By Customers</button>
          <button class="tbtn" data-mode="spend" type="button">By Monthly Spend</button>
        </div>
      </div>
      <div class="alluvial-kpis" id="alluvialKpis"></div>
      <div id="alluvialBox"></div>
    </section>
  </div>

  <!-- ==================== TAB 1B: AI CUSTOMER SEGMENT PROFILES & COMPARISON ==================== -->
  <div class="tab-panel" id="panel-segments">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Customer Segments — Select a Segment Profile</h2>
          <div class="hint">Each customer is assigned to one primary segment from clustering &amp; behavioral signals · Click any segment below to view its charts, metrics, and AI recommendations</div>
        </div>
      </div>
      <div class="seg-picker-grid" id="segProfilePicker"></div>

      <div id="segmentProfileDetail">
        <div class="seg-detail-head" id="segDetailHeader"></div>
        <div class="seg-metrics-grid" id="segDetailMetrics"></div>
        <div class="seg-ai-box" id="segmentAiPanel"></div>
        <div class="seg-charts-grid" id="segmentChartsGrid">
          <div class="seg-chart-card">
            <h3>Product &amp; Merchant Spend Categories (Bar)</h3>
            <div class="hint">Share of segment spend by category · White tick marks portfolio average</div>
            <div id="segCategoryBarChart"></div>
          </div>
          <div class="seg-chart-card">
            <h3>Preferred Purchase Channels (Pie)</h3>
            <div class="hint">Breakdown across In-Store POS, Online, TWINT Mobile &amp; Cross-Border · incl. Tokens Used &amp; Non-Wallet/Token Customers</div>
            <div id="segChannelPieChart"></div>
          </div>
          <div class="seg-chart-card">
            <h3>Monthly Spend &amp; Activity Trend (Line)</h3>
            <div class="hint">Average monthly spend per customer vs portfolio average (dashed)</div>
            <div id="segTrendLineChart"></div>
          </div>
        </div>
      </div>
    </section>

    <section class="card" id="segmentCompareCard">
      <div class="card-head">
        <div>
          <h2>Side-by-Side Segment Comparison</h2>
          <div class="hint">Compare customer size, spend value, frequency, recency, channels, categories, and AI strategies side by side</div>
        </div>
        <div class="toggle-group" id="segCompareModeToggle">
          <button class="tbtn" data-mode="focus" type="button">Focus 4 Segments</button>
          <button class="tbtn active" data-mode="all" type="button">All Segments</button>
        </div>
      </div>
      <div class="cmp-chips" id="segCompareChips"></div>
      <div class="hm-wrap"><table id="segmentCompareTable"></table></div>
    </section>

    <section class="card" id="segmentDefinitionsPanel">
      <div class="card-head">
        <div>
          <h2>Segment Names, Definitions &amp; Behavioral Signals</h2>
          <div class="hint">Plain-English reference guide to every customer segment and how customers are grouped</div>
        </div>
      </div>
      <div class="def-grid" id="segmentDefinitionsGrid"></div>
    </section>
  </div>

  <!-- ==================== TAB 1C: RULE-BASED CUSTOMER SEGMENTATION (ISSUES #21 & #27) ==================== -->
  <div class="tab-panel" id="panel-rules">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Rule-Based Customer Segmentation — Select a Segment Profile</h2>
          <div class="hint">Priority order: 1. High-Value / High-Engagement &gt; 2. Travel-Oriented &gt; 3. Revolver &gt; 4. Frequent Shoppers &gt; 5. Declining Activity &gt; 6. Others · Each customer belongs to one primary segment</div>
        </div>
      </div>
      <div class="seg-picker-grid" id="ruleSegProfilePicker"></div>

      <div id="ruleSegmentProfileDetail">
        <div class="seg-detail-head" id="ruleSegDetailHeader"></div>
        <div class="seg-metrics-grid" id="ruleSegDetailMetrics"></div>
        <div class="seg-ai-box" id="ruleSegmentAiPanel"></div>
        <div class="seg-charts-grid" id="ruleSegmentChartsGrid">
          <div class="seg-chart-card">
            <h3>Product &amp; Merchant Spend Categories (Bar)</h3>
            <div class="hint">Share of segment spend by category · White tick marks portfolio average</div>
            <div id="ruleCategoryBarChart"></div>
          </div>
          <div class="seg-chart-card">
            <h3>Preferred Purchase Channels (Pie)</h3>
            <div class="hint">Breakdown across In-Store POS, Online, TWINT Mobile &amp; Cross-Border · incl. Tokens Used &amp; Non-Wallet/Token Customers</div>
            <div id="ruleChannelPieChart"></div>
          </div>
          <div class="seg-chart-card">
            <h3>Monthly Spend &amp; Activity Trend (Line)</h3>
            <div class="hint">Average monthly spend per customer vs portfolio average (dashed)</div>
            <div id="ruleTrendLineChart"></div>
          </div>
        </div>
      </div>
    </section>

    <section class="card" id="ruleSegmentCompareCard">
      <div class="card-head">
        <div>
          <h2>Side-by-Side Rule Segment Comparison</h2>
          <div class="hint">Compare customer size, 12m &amp; monthly spend, 6m purchase frequency, recency, travel share, spend trend, channels, categories, and AI actions</div>
        </div>
        <div class="toggle-group" id="ruleSegCompareModeToggle">
          <button class="tbtn" data-mode="focus" type="button">Focus 5 Segments</button>
          <button class="tbtn active" data-mode="all" type="button">All 6 Segments</button>
        </div>
      </div>
      <div class="cmp-chips" id="ruleSegCompareChips"></div>
      <div class="hm-wrap"><table id="ruleSegmentCompareTable"></table></div>
    </section>

    <section class="card" id="ruleDefinitionsPanel">
      <div class="card-head">
        <div>
          <h2>Rule-Based Segment Names, Priority Order &amp; Business Definitions</h2>
          <div class="hint">Plain-English definitions and deterministic threshold rules evaluated in priority order (1 &rarr; 6) so every customer receives one primary segment</div>
        </div>
      </div>
      <div class="def-grid" id="ruleDefinitionsGrid"></div>
    </section>
  </div>

  <!-- ==================== TAB 2: CUSTOMER LOOKUP & ACTIONS ==================== -->
  <div class="tab-panel" id="panel-customers">
    <section class="card" id="customerDetailView" hidden aria-live="polite">
      <div class="cd-top">
        <div>
          <h2 class="cd-title" id="cdTitle">Customer Detail</h2>
          <div class="cd-meta" id="cdMeta"></div>
          <div class="struct-tags" id="cdTags" style="margin-top:8px"></div>
        </div>
        <button class="btn-outline" id="cdBackBtn" type="button">&larr; Back to Customer Lookup</button>
      </div>
      <div class="cd-kpis" id="cdKpis"></div>
      <div class="seg-ai-box" id="cdAiStrategyPanel" style="margin-bottom:14px"></div>
      <div class="struct-tree-wrap">
        <div class="struct-tree-title">
          <span>Swiss Card Hierarchy: TLA &rarr; KOST (Commercial, up to 4 levels) &rarr; HAKA / 2.KA / ZUKA</span>
          <span id="cdTreeNote" style="font-weight:500;text-transform:none;letter-spacing:0;color:var(--muted)"></span>
        </div>
        <div id="customerStructTree"></div>
      </div>
      <div>
        <h3 style="margin:0 0 10px;font-size:14.5px">Linked Account Structures &amp; Cards</h3>
        <div class="struct-cards-list" id="customerStructuresList"></div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Customer Groups &amp; Recommended Actions</h2>
          <div class="hint">Click any group card to filter the customer list below</div>
        </div>
        <div class="toggle-group" id="profileAxisToggle">
          <button class="tbtn active" data-axis="customer_segment">Customer Segment</button>
          <button class="tbtn" data-axis="payment_class">How They Pay</button>
          <button class="tbtn" data-axis="spend_persona">How They Spend</button>
          <button class="tbtn" data-axis="trajectory_class">Trend</button>
        </div>
      </div>
      <div class="profile-grid" id="profileCards"></div>
    </section>

    <section class="card" id="explorerCard">
      <div class="card-head">
        <div>
          <h2>Customer Watchlist &amp; Lookup</h2>
          <div class="hint" id="explorerCount"></div>
        </div>
        <div class="explorer-head-actions">
          <div class="toggle-group" id="explorerViewToggle" role="group" aria-label="Explorer view level">
            <button class="tbtn active" data-view="customers" type="button">Customer View</button>
            <button class="tbtn" data-view="accounts" type="button">Account View</button>
          </div>
          <button class="btn-outline" id="exportCsvBtn">Download CSV</button>
        </div>
      </div>
      <div class="preset-row" id="presetRow">
        <button class="preset-btn active" data-preset="all">All Customers</button>
        <button class="preset-btn" data-preset="multi">Multi-Structure</button>
        <button class="preset-btn" data-preset="watch">Needs Attention</button>
        <button class="preset-btn" data-preset="hidden">Full-Pay Struggling</button>
        <button class="preset-btn" data-preset="upgrade">Min-Pay Paying Full</button>
        <button class="preset-btn" data-preset="outlier">Unusual Activity</button>
      </div>
      <div class="hier-summary-bar" id="hierarchySummaryBar"></div>
      <div class="customer-search-grid" role="search" aria-label="Customer search by IDs, name, first name, and last name">
        <label class="csearch-field" for="searchInput">
          <span>Name / Keyword</span>
          <input id="searchInput" type="search" autocomplete="off" placeholder="Full name, ID, KOST, HAKA/2.KA/ZUKA..." />
        </label>
        <label class="csearch-field" for="fSearchId">
          <span>ID (Customer / Account / Card / Plastic)</span>
          <input id="fSearchId" type="search" autocomplete="off" placeholder="Customer, contact, account, card or plastic ID..." />
        </label>
        <label class="csearch-field" for="fFirstName">
          <span>First Name</span>
          <input id="fFirstName" type="search" autocomplete="off" placeholder="First name..." />
        </label>
        <label class="csearch-field" for="fLastName">
          <span>Last Name</span>
          <input id="fLastName" type="search" autocomplete="off" placeholder="Last / family name..." />
        </label>
      </div>
      <div class="filter-bar">
        <select id="fAcctStatus">
          <option value="">All Accounts (Open &amp; Closed)</option>
          <option value="OPEN">Active / Open Only</option>
          <option value="CLOSED">Closed (CLOS) Only</option>
        </select>
        <select id="fStructType">
          <option value="">All Hierarchies (Private &amp; Commercial)</option>
          <option value="PRIVATE">Private (TLA &rarr; HAKA / 2.KA / ZUKA)</option>
          <option value="COMMERCIAL">Commercial (TLA &rarr; KOST &rarr; HAKA)</option>
          <option value="HAS_2KA">Has 2.KA (Secondary Cards)</option>
          <option value="HAS_ZUKA">Has ZUKA (Partner Cards)</option>
          <option value="MULTI_KOST">Multi-KOST Commercial (&ge;2 KOST)</option>
        </select>
        <select id="fCardProd">
          <option value="">All Card Products (1. Diamond &rarr; 4. Classic)</option>
          <option value="Diamond">1. Diamond</option>
          <option value="Gold">2. Gold</option>
          <option value="Silver">3. Silver</option>
          <option value="Classic">4. Classic</option>
        </select>
        <select id="fRiskType">
          <option value="">All Types (Risk &amp; Opportunity)</option>
          <option value="risk">Risks Only (High Risk &amp; Watch)</option>
          <option value="high_risk">High Credit / Repayment Risk</option>
          <option value="watch">Churn &amp; Balance Watch Risk</option>
          <option value="opportunity">Opportunities Only</option>
          <option value="upgrade">Card Tier Upgrade Opportunities</option>
          <option value="loyalty">Loyalty &amp; Wallet-Share Opportunities</option>
        </select>
        <select id="fSeg6"><option value="">All Customer Segments</option></select>
        <select id="fRuleSeg"><option value="">All Rule-Based Segments</option></select>
        <select id="fPay"><option value="">All Payment Types</option></select>
        <select id="fSp"><option value="">All Spending Habits</option></select>
        <select id="fTr"><option value="">All Trends</option></select>
        <select id="fFp"><option value="">All Contracts</option><option value="FULL">Full-Pay Contract</option><option value="MINP">Min-Pay Contract</option></select>
        <select id="fTokenFlag"><option value="">All Wallet / Token Usage</option><option value="CARD_ONLY">Not Using Wallet / Token (Card_used)</option><option value="TOKEN_USED">Using Wallet / Token (Token_used)</option></select>
        <input type="checkbox" id="fOut" style="display:none" />
        <input type="checkbox" id="fWatch" style="display:none" />
        <input type="checkbox" id="fHidden" style="display:none" />
        <input type="checkbox" id="fSilent" style="display:none" />
        <input type="checkbox" id="fMulti" style="display:none" />
      </div>
      <div class="active-chips" id="activeChips"></div>
      <div class="sampled-banner" id="sampledBanner"></div>
      <div class="table-scroll">
        <table>
          <thead id="explorerHead">
            <tr>
              <th>Customer</th>
              <th>Structures</th>
              <th>Customer Segment</th>
              <th>How They Pay</th>
              <th>Trend</th>
              <th class="num sortable" data-sort="spend">Spend/mo &#8597;</th>
              <th class="num sortable" data-sort="limit">Limit &#8597;</th>
              <th class="num sortable" data-sort="util">Used / Paid / Late &#8597;</th>
              <th>Drill-Down</th>
            </tr>
          </thead>
          <tbody id="explorerBody"></tbody>
        </table>
      </div>
      <div class="pager" id="explorerPager">
        <button class="btn-outline" id="prevPageBtn" type="button">&larr; Prev</button>
        <span id="pageInfo">Page 1 of 1</span>
        <button class="btn-outline" id="nextPageBtn" type="button">Next &rarr;</button>
      </div>
    </section>
  </div>

  <!-- ==================== TAB 3: TECHNICAL PROOF & MODEL DETAILS ==================== -->
  <div class="tab-panel" id="panel-technical">
    <div class="trust-strip" id="trustStrip"></div>

    <section class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2>2D Behavioral Cluster Map (PCA + 68% Ellipses)</h2>
            <div class="hint" id="pcaHint">Each dot is one account · Closer dots behave more alike · Click a dot to inspect it</div>
          </div>
          <div class="toggle-group" id="pcaColorToggle">
            <button class="tbtn active" data-axis="seg6">6 Segments</button>
            <button class="tbtn" data-axis="sp">Spend</button>
            <button class="tbtn" data-axis="pay">Payment</button>
            <button class="tbtn" data-axis="tr">Trend</button>
            <button class="tbtn" data-axis="out">Outliers</button>
          </div>
        </div>
        <div class="pca-wrap">
          <canvas id="pcaCanvas"></canvas>
          <div class="tooltip" id="pcaTip"></div>
        </div>
        <div class="legend" id="pcaLegend"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Payment &times; Spend Overlap Matrix</h2>
            <div class="hint">Click any cell to view those exact customers</div>
          </div>
          <div class="toggle-group" id="hmModeToggle">
            <button class="tbtn active" data-mode="count">Count</button>
            <button class="tbtn" data-mode="lift">Risk Lift</button>
            <button class="tbtn" data-mode="spend">CHF/mo</button>
          </div>
        </div>
        <div class="hm-wrap" id="heatmapBox"></div>
        <div style="margin-top:14px">
          <h2 style="font-size:14px;margin-bottom:6px">Automatic Data Health &amp; Unit Audit</h2>
          <div class="audit-grid" id="auditBox"></div>
          <div class="dropped-box" id="droppedBox"></div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Self-Adapting Feature Weights (Per-Dataset L2 Balance)</h2>
          <div class="hint">Weights automatically adapt to each dataset: constant/missing columns drop to zero and remaining signals rebalance (L2 unit norm per block)</div>
        </div>
      </div>
      <div class="weights-grid" id="weightsGrid"></div>
      <div class="hm-wrap" id="weightMatrixBox" style="margin-top:14px"></div>
    </section>

    <section class="card" id="benchmarkSection" style="display:none">
      <div class="card-head">
        <div>
          <h2>Blind 5-World Stress-Test &amp; Robustness Guarantees</h2>
          <div class="hint">Tested blind across 5 unseen synthetic shift regimes (recession, FX inflation, dirty noise, abrupt drift)</div>
        </div>
      </div>
      <div id="invarianceGauges" style="margin-bottom:14px"></div>
      <div id="benchmarkDotPlot" style="margin-bottom:14px"></div>
      <div class="hm-wrap"><table id="benchmarkTable"></table></div>
    </section>
  </div>
__LIVE_PANEL_HTML__
</main>

<script>
const DATA = __PAYLOAD_JSON__;

const DARK_COLORS = {
  HIGH_VALUE_HIGH_ENGAGEMENT: "#34d399",
  FREQUENT_SHOPPERS: "#2dd4bf",
  TRAVEL_ORIENTED: "#c4b5fd",
  DINING_EVERYDAY: "#38bdf8",
  DECLINING_ACTIVITY: "#fbbf24",
  REVOLVER: "#f87171",
  OTHERS: "#94a3b8",
  TRANSACTOR: "#34d399",
  CONVENIENCE_REVOLVER: "#38bdf8",
  CHRONIC_REVOLVER: "#fbbf24",
  CASH_GAMBLING_STRESS: "#fb923c",
  DELINQUENT_DISTRESSED: "#f87171",
  EVERYDAY_DOMESTIC: "#38bdf8",
  AFFLUENT_TRAVEL_FX: "#c4b5fd",
  DIGITAL_ECOM: "#2dd4bf",
  COMMERCIAL_BUSINESS: "#fbbf24",
  LOW_ACTIVITY_DORMANT: "#94a3b8",
  STABLE: "#34d399",
  GROWING: "#38bdf8",
  SILENT_ATTRITION: "#fbbf24",
  EMERGING_STRESS: "#f87171",
  OUTLIER: "#fb7185",
  INLIER: "#475569"
};
const LIGHT_COLORS = {
  HIGH_VALUE_HIGH_ENGAGEMENT: "#059669",
  FREQUENT_SHOPPERS: "#0d9488",
  TRAVEL_ORIENTED: "#7c3aed",
  DINING_EVERYDAY: "#0284c7",
  DECLINING_ACTIVITY: "#d97706",
  REVOLVER: "#dc2626",
  OTHERS: "#475569",
  TRANSACTOR: "#059669",
  CONVENIENCE_REVOLVER: "#0284c7",
  CHRONIC_REVOLVER: "#d97706",
  CASH_GAMBLING_STRESS: "#ea580c",
  DELINQUENT_DISTRESSED: "#dc2626",
  EVERYDAY_DOMESTIC: "#0284c7",
  AFFLUENT_TRAVEL_FX: "#7c3aed",
  DIGITAL_ECOM: "#0d9488",
  COMMERCIAL_BUSINESS: "#b45309",
  LOW_ACTIVITY_DORMANT: "#475569",
  STABLE: "#059669",
  GROWING: "#0284c7",
  SILENT_ATTRITION: "#d97706",
  EMERGING_STRESS: "#dc2626",
  OUTLIER: "#e11d48",
  INLIER: "#94a3b8"
};

let activeTab = "overview";
let currentDs = DATA.datasetOrder[0];
let refDs = DATA.datasetOrder.length > 1 ? DATA.datasetOrder[0] : "";
let stripAxis = "customer_segment";
let pcaAxis = "seg6";
let pcaHighlight = null;
let selectedAccountId = null;
let alluvialMode = "count";
let hmMode = "count";
let profileAxis = "customer_segment";
let explorerView = "customers";
let activeCustomerId = null;
let highlightAccountId = null;
let activeSegmentProfile = (DATA.focusSegments && DATA.focusSegments[0]) || "HIGH_VALUE_HIGH_ENGAGEMENT";
let comparedSegments = new Set(DATA.axes.customer_segment || []);
let activeRuleSegmentProfile = (DATA.ruleSegments && DATA.ruleSegments[0]) || "HIGH_VALUE_HIGH_ENGAGEMENT";
let comparedRuleSegments = new Set(DATA.ruleSegments || []);
let overviewSegMode = "clustering";
let selectedOverviewSeg = (DATA.axes.customer_segment && DATA.axes.customer_segment[0]) || "HIGH_VALUE_HIGH_ENGAGEMENT";
let sortCol = "risk";
let sortDir = -1;
const PAGE_SIZE = 100;
let currentPage = 1;
let plottedPoints = [];
let lastFiltered = [];

/* === CUSTOMER SEARCH ENGINE START === */
function foldAscii(v) {
  return String(v || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").trim();
}

function foldSwiss(v) {
  return String(v || "")
    .toLowerCase()
    .replace(/ä/g, "ae")
    .replace(/ö/g, "oe")
    .replace(/ü/g, "ue")
    .replace(/ß/g, "ss")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .trim();
}

function textHasToken(hay, tok) {
  if (!hay || !tok) return false;
  if (tok.asc && foldAscii(hay).includes(tok.asc)) return true;
  if (tok.sw && foldSwiss(hay).includes(tok.sw)) return true;
  return false;
}

function textExactOrPrefix(hay, tok) {
  if (!hay || !tok) return 0;
  const ha = foldAscii(hay), hs = foldSwiss(hay);
  if ((tok.asc && ha === tok.asc) || (tok.sw && hs === tok.sw)) return 2;
  if ((tok.asc && ha.startsWith(tok.asc)) || (tok.sw && hs.startsWith(tok.sw))) return 1;
  return 0;
}

function tokenizeQuery(raw) {
  return String(raw || "")
    .trim()
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map(t => ({ raw: t.toLowerCase(), asc: foldAscii(t), sw: foldSwiss(t) }));
}

function fieldsMatchAllTokens(fields, tokens) {
  if (!tokens || !tokens.length) return true;
  return tokens.every(tok => fields.some(f => textHasToken(f, tok)));
}

function getCustomerSearchMeta(c) {
  // ponytail: cached per-customer search index; datasets are immutable after page load
  if (!c._searchMeta) {
    const ids = [{ val: c.cid || "", kind: "Customer ID", aid: null, primary: true }];
    if (c.contact_id) ids.push({ val: c.contact_id, kind: "Contact ID", aid: null, primary: true });
    const people = [{
      first: c.first_name || "",
      last: c.last_name || "",
      full: c.name || "",
      isSelf: true,
      aid: null,
    }];
    const extra = [
      c.name || "",
      c.first_name || "",
      c.last_name || "",
      c.branch || "",
      lbl(c.seg6),
      lbl(c.rule_seg || ""),
      c.why || "",
      ...(c.struct_tags || []),
    ];
    (c.structures || []).forEach(s => {
      const isOwner = s.rel === "OWNER";
      if (s.aid) ids.push({ val: s.aid, kind: "Account ID", aid: s.aid, primary: isOwner });
      if (s.tla_id && s.tla_id !== s.aid) ids.push({ val: s.tla_id, kind: "TLA ID", aid: s.aid, primary: isOwner });
      extra.push(s.atype || "", s.atype_role || "", s.ph || "", s.struct_type || "");
      (s.cards || []).forEach(card => {
        const isSelfCard = card.cid === c.cid;
        if (card.id) ids.push({ val: card.id, kind: "Card ID", aid: s.aid, primary: isSelfCard });
        if (card.plastic_id) ids.push({ val: card.plastic_id, kind: "Plastic ID", aid: s.aid, primary: isSelfCard });
        if ((!card.cid || isSelfCard) && (card.holder_first || card.holder_last || card.holder)) {
          people.push({
            first: card.holder_first || "",
            last: card.holder_last || "",
            full: card.holder || "",
            isSelf: true,
            aid: s.aid,
          });
        }
        extra.push(
          card.card_type || "",
          card.kost_path || "",
          (!card.cid || isSelfCard) ? (card.holder || "") : "",
          (!card.cid || isSelfCard) ? (card.holder_first || "") : "",
          (!card.cid || isSelfCard) ? (card.holder_last || "") : "",
          card.prod || ""
        );
      });
    });
    const idVals = ids.map(x => x.val).filter(Boolean);
    c._searchMeta = { ids, idVals, people, allFields: [...idVals, ...extra].filter(Boolean) };
  }
  return c._searchMeta;
}

function evaluateCustomerSearch(c, opts = {}) {
  const qToks = tokenizeQuery(opts.q);
  const idToks = tokenizeQuery(opts.idQ);
  const firstToks = tokenizeQuery(opts.firstQ);
  const lastToks = tokenizeQuery(opts.lastQ);
  if (!qToks.length && !idToks.length && !firstToks.length && !lastToks.length) {
    return { customer: c, score: 0, matchLabel: "", focusAid: null };
  }
  const meta = getCustomerSearchMeta(c);
  if (idToks.length && !fieldsMatchAllTokens(meta.idVals, idToks)) return null;
  if (firstToks.length || lastToks.length) {
    const pairHit = meta.people.some(p =>
      fieldsMatchAllTokens([p.first], firstToks) && fieldsMatchAllTokens([p.last], lastToks)
    );
    if (!pairHit) return null;
  }
  if (qToks.length && !fieldsMatchAllTokens(meta.allFields, qToks)) return null;

  let score = 30;
  let matchLabel = "Match";
  let focusAid = null;
  const primaryToks = idToks.length ? idToks : qToks;

  if (primaryToks.length === 1) {
    const tok = primaryToks[0];
    for (const idObj of meta.ids) {
      const ep = textExactOrPrefix(idObj.val, tok);
      const pBonus = idObj.primary ? 2 : 0;
      if (ep === 2) {
        const base = idObj.kind === "Customer ID" ? 100 : (idObj.kind === "Contact ID" ? 98 : 94);
        const s = base + pBonus;
        if (s > score) { score = s; matchLabel = idObj.kind; focusAid = idObj.aid; }
      } else if (ep === 1 && (83 + pBonus) > score) {
        score = 83 + pBonus; matchLabel = idObj.kind; focusAid = idObj.aid;
      } else if (textHasToken(idObj.val, tok) && (67 + pBonus) > score) {
        score = 67 + pBonus; matchLabel = idObj.kind; focusAid = idObj.aid;
      }
    }
  } else if (idToks.length > 1) {
    const hitId = meta.ids.find(idObj => idToks.some(t => textHasToken(idObj.val, t)));
    score = 82 + (hitId && hitId.primary ? 2 : 0);
    matchLabel = hitId ? hitId.kind : "ID";
    focusAid = hitId ? hitId.aid : null;
  }

  for (const p of meta.people) {
    const bonus = p.isSelf ? 4 : 0;
    if (firstToks.length || lastToks.length) {
      if (fieldsMatchAllTokens([p.first], firstToks) && fieldsMatchAllTokens([p.last], lastToks)) {
        const s = 88 + bonus;
        if (s > score) {
          score = s;
          matchLabel = firstToks.length && lastToks.length
            ? (p.isSelf ? "First & Last Name" : "Cardholder Name")
            : (firstToks.length ? (p.isSelf ? "First Name" : "Cardholder First Name") : (p.isSelf ? "Last Name" : "Cardholder Last Name"));
          if (!p.isSelf && p.aid) focusAid = p.aid;
        }
      }
    }
    if (qToks.length) {
      const allNameHit = fieldsMatchAllTokens([p.first, p.last, p.full], qToks);
      if (allNameHit) {
        const single = qToks.length === 1 ? qToks[0] : null;
        const lastEp = single ? textExactOrPrefix(p.last, single) : 0;
        const firstEp = single ? textExactOrPrefix(p.first, single) : 0;
        let s = 72 + bonus;
        let lblTxt = p.isSelf ? "Full Name" : "Cardholder";
        if (lastEp === 2) { s = 90 + bonus; lblTxt = p.isSelf ? "Last Name" : "Cardholder Last Name"; }
        else if (firstEp === 2) { s = 89 + bonus; lblTxt = p.isSelf ? "First Name" : "Cardholder First Name"; }
        else if (lastEp === 1) { s = 80 + bonus; lblTxt = p.isSelf ? "Last Name" : "Cardholder Last Name"; }
        else if (firstEp === 1) { s = 79 + bonus; lblTxt = p.isSelf ? "First Name" : "Cardholder First Name"; }
        else if (single && textHasToken(p.last, single)) { lblTxt = p.isSelf ? "Last Name" : "Cardholder Last Name"; }
        else if (single && textHasToken(p.first, single)) { lblTxt = p.isSelf ? "First Name" : "Cardholder First Name"; }
        if (s > score) {
          score = s;
          matchLabel = lblTxt;
          if (!p.isSelf && p.aid) focusAid = p.aid;
        }
      }
    }
  }
  return { customer: c, score, matchLabel, focusAid };
}

function matchCustomerSearch(c, opts = {}) {
  return evaluateCustomerSearch(c, opts) !== null;
}

function searchCustomers(opts = {}, dsObj = null) {
  const ds = dsObj || DATA.datasets[currentDs];
  if (!ds || !Array.isArray(ds.customers)) return [];
  const results = [];
  for (const c of ds.customers) {
    const hit = evaluateCustomerSearch(c, opts);
    if (hit) results.push(hit);
  }
  results.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    const ca = a.customer.all_closed ? 1 : 0;
    const cb = b.customer.all_closed ? 1 : 0;
    if (ca !== cb) return ca - cb;
    return (b.customer.spend || 0) - (a.customer.spend || 0);
  });
  return results;
}
if (typeof window !== "undefined") window.searchCustomers = searchCustomers;

function matchAccountSearch(a, opts = {}) {
  const qToks = tokenizeQuery(opts.q);
  const idToks = tokenizeQuery(opts.idQ);
  const firstToks = tokenizeQuery(opts.firstQ);
  const lastToks = tokenizeQuery(opts.lastQ);
  if (!qToks.length && !idToks.length && !firstToks.length && !lastToks.length) return true;

  const idVals = [
    a.id || "",
    a.tla_id || "",
    a.cid || "",
    a.contact_id || "",
    ...(a.card_ids || []),
    ...(a.plastic_ids || []),
  ].filter(Boolean);
  if (idToks.length && !fieldsMatchAllTokens(idVals, idToks)) return false;

  const people = [[a.first_name || "", a.last_name || ""], ...(a.holder_pairs || [])];
  if (firstToks.length || lastToks.length) {
    const pairOk = people.some(pair =>
      fieldsMatchAllTokens([pair[0]], firstToks) && fieldsMatchAllTokens([pair[1]], lastToks)
    );
    if (!pairOk) return false;
  }

  if (qToks.length) {
    const flatPeople = [];
    people.forEach(pair => { if (pair[0]) flatPeople.push(pair[0]); if (pair[1]) flatPeople.push(pair[1]); });
    const allFields = [
      ...idVals,
      a.cname || "",
      ...flatPeople,
      a.atype || "",
      a.atype_role || "",
      a.ph || "",
      a.struct_type || "",
      lbl(a.seg6),
      lbl(a.rule_seg || ""),
      a.why || "",
      a.drv || "",
    ].filter(Boolean);
    if (!fieldsMatchAllTokens(allFields, qToks)) return false;
  }
  return true;
}
/* === CUSTOMER SEARCH ENGINE END === */

function getCustomerIndex(ds) {
  if (!ds._custMap) {
    const cm = new Map();
    const a2c = new Map();
    (ds.customers || []).forEach(c => {
      cm.set(c.cid, c);
      (c.structures || []).forEach(s => {
        if (s.rel === "OWNER" || !a2c.has(s.aid)) a2c.set(s.aid, c.cid);
      });
    });
    (ds.accounts || []).forEach(a => {
      if (a.cid && !a2c.has(a.id)) a2c.set(a.id, a.cid);
    });
    ds._custMap = cm;
    ds._acctToCid = a2c;
  }
  return { custMap: ds._custMap, acctToCid: ds._acctToCid };
}

function structTagClass(tag) {
  const t = String(tag || "").toLowerCase();
  if (t.includes("account") || t.includes("private +") || t.includes("mixed") || t.includes("segment")) return "struct-tag multi";
  if (t.includes("co-holder") || t.includes("holder")) return "struct-tag coholder";
  if (t.includes("virtual")) return "struct-tag virt";
  if (t.includes("card")) return "struct-tag multi";
  return "struct-tag";
}

const isLight = () => document.documentElement.getAttribute("data-theme") === "light";
const themeKey = "segment-x.theme";
let manualTheme = null;
let printing = false;
try {
  const saved = sessionStorage.getItem(themeKey);
  if (saved === "light" || saved === "dark") manualTheme = saved;
} catch (_) { /* Storage may be disabled for local files. */ }
let selectedTheme = manualTheme || "light";

function paintTheme(redraw = true) {
  const theme = printing ? "light" : selectedTheme;
  const changed = document.documentElement.getAttribute("data-theme") !== theme;
  if (changed) document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("themeBtn").textContent = theme === "light" ? "Dark Mode" : "Light Mode";
  if (changed && redraw) renderAll();
}

function chooseTheme(theme) {
  selectedTheme = manualTheme = theme === "dark" ? "dark" : "light";
  try { sessionStorage.setItem(themeKey, manualTheme); } catch (_) {}
  paintTheme();
}

function applyProfileTheme(theme) {
  if (manualTheme || (theme !== "dark" && theme !== "light")) return;
  selectedTheme = theme;
  paintTheme();
}

function resetSessionTheme() {
  manualTheme = null;
  try { sessionStorage.removeItem(themeKey); } catch (_) {}
  selectedTheme = "light";
  paintTheme();
}

const colOf = k => (isLight() ? LIGHT_COLORS[k] : DARK_COLORS[k]) || "#94a3b8";
const lbl = k => (DATA.labels && DATA.labels[k]) || k;
const fmtPct = x => (x * 100).toFixed(1) + "%";
const fmtChf = x => "CHF " + Number(x).toLocaleString("en-CH", {maximumFractionDigits: 0});
const esc = s => String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const isWatch = a => a.tr === "EMERGING_STRESS" || a.tr === "SILENT_ATTRITION" || a.pay === "DELINQUENT_DISTRESSED";
const STRESS_PAY = new Set(["CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"]);
const isHiddenRisk = a => a.fp === "FULL" && STRESS_PAY.has(a.pay);
const isSilentGood = a => a.fp === "MINP" && a.pay === "TRANSACTOR";
const niceFeat = f => String(f).replace(/_/g, " ").replace(/\bmcc\b/g, "MCC").replace(/\bfx\b/g, "FX").replace(/\bdcc\b/g, "DCC").replace(/\btxn\b/g, "").replace(/\s+/g, " ").trim();

function shiftWord(jsd) {
  if (jsd < 0.03) return "Very similar";
  if (jsd < 0.14) return "Small shift";
  if (jsd < 0.28) return "Moderate shift";
  return "Major shift";
}

const SEGMENT_ICON_PATHS = {
  HIGH_VALUE_HIGH_ENGAGEMENT: '<path d="M6 3h12l4 6-10 12L2 9Z"/><path d="M2 9h20"/><path d="M12 21 8 9l4-6 4 6Z"/>',
  FREQUENT_SHOPPERS: '<path d="M6 7h12l1 13H5Z"/><path d="M9 7V5a3 3 0 0 1 6 0v2"/>',
  TRAVEL_ORIENTED: '<path d="M17.8 19.2 16 11l3.5-3.5C21 6 21.5 4 21 3c-1-.5-3 0-4.5 1.5L13 8 4.8 6.2c-.5-.1-.9.1-1.1.5l-.3.5c-.2.5-.1 1 .3 1.3L9 12l-2 3H4l-1 1 3 2 2 3 1-1v-3l3-2 3.5 5.3c.3.4.8.5 1.3.3l.5-.2c.4-.3.6-.7.5-1.2Z"/>',
  DINING_EVERYDAY: '<path d="M17 8h1a3 3 0 0 1 0 6h-1"/><path d="M5 8h12v5a5 5 0 0 1-5 5h-2a5 5 0 0 1-5-5Z"/><path d="M4 21h14"/><path d="M8 3v2M11 3v2M14 3v2"/>',
  DECLINING_ACTIVITY: '<path d="m3 7 6 6 4-4 8 8"/><path d="M15 17h6v-6"/>',
  REVOLVER: '<path d="M21 12a9 9 0 0 0-15.4-6.4L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 15.4 6.4L21 16"/><path d="M21 21v-5h-5"/>',
  OTHERS: '<circle cx="9" cy="8" r="3.3"/><path d="M3 19c0-3 2.7-5 6-5s6 2 6 5"/><path d="M15.8 5.2a3.3 3.3 0 0 1 0 5.6"/><path d="M21 19c0-2.5-1.8-4.3-4.5-4.8"/>',
};

function segIcon(code, size = 15, color = "", boxed = false) {
  const paths = SEGMENT_ICON_PATHS[code];
  const c = color || colOf(code);
  if (!paths) return `<span class="dot" style="background:${c}"></span>`;
  const cls = boxed ? "seg-icon seg-icon-badge" : "seg-icon";
  const st = boxed ? `color:${c};background:${c}1a;border-color:${c}45` : `color:${c}`;
  return `<span class="${cls}" data-seg-icon="${esc(code)}" style="${st}" aria-hidden="true"><svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${paths}</svg></span>`;
}

function badge(code, conf) {
  const c = colOf(code);
  const pct = conf !== undefined ? ` · ${(conf*100).toFixed(0)}%` : "";
  const ic = SEGMENT_ICON_PATHS[code] ? segIcon(code, 12.5, c) : "";
  return `<span class="pill" title="${esc(code)} (${esc(DATA.descriptions[code] || "")})" style="background:${c}22;color:${c};border:1px solid ${c}55">${ic}${esc(lbl(code))}${pct}</span>`;
}

function dsTotalAccounts(ds) { return ds.total_accounts || ds.accounts.length; }

function shareMap(ds, axis) {
  const m = {};
  const n = Math.max(1, dsTotalAccounts(ds));
  (DATA.axes[axis] || []).forEach(k => { m[k] = 0; });
  ds.profiles.filter(p => p.axis === axis).forEach(p => { m[p.segment] = p.count / n; });
  return m;
}

function calcJSD(pMap, qMap, keys) {
  let jsd = 0;
  for (const k of keys) {
    const p = pMap[k] || 0, q = qMap[k] || 0, m = 0.5 * (p + q);
    if (p > 0) jsd += 0.5 * p * Math.log2(p / m);
    if (q > 0) jsd += 0.5 * q * Math.log2(q / m);
  }
  return Math.max(0, Math.min(1, jsd));
}

const VALID_TABS = ["live", "tasks", "vlm", "overview", "segments", "rules", "customers", "technical"];

function readTabFromUrl() {
  try {
    const hash = (location.hash || "").replace(/^#\/?/, "").trim().toLowerCase();
    if (VALID_TABS.includes(hash)) return hash;
    const qp = new URLSearchParams(location.search).get("tab");
    const qNorm = qp ? qp.trim().toLowerCase() : "";
    if (VALID_TABS.includes(qNorm)) return qNorm;
  } catch (_) {}
  return null;
}

function syncTabUrl(name, replace = false) {
  try {
    const targetHash = "#" + name;
    const params = new URLSearchParams(location.search);
    const hadTabParam = params.has("tab");
    if (hadTabParam) params.delete("tab");
    const qs = params.toString();
    const nextUrl = location.pathname + (qs ? "?" + qs : "") + targetHash;
    if (location.hash !== targetHash || hadTabParam) {
      if (replace && history.replaceState) history.replaceState(null, "", nextUrl);
      else if (history.pushState) history.pushState(null, "", nextUrl);
      else location.hash = targetHash;
    }
  } catch (_) {}
}

function setTab(name, { updateUrl = true, replaceUrl = false, fromUser = false } = {}) {
  let target = VALID_TABS.includes(name) ? name : "overview";
  const targetBtn = document.getElementById("tab-" + target);
  if (["live", "tasks", "vlm"].includes(target) && (!targetBtn || targetBtn.hidden)) {
    target = "overview";
  }
  if (fromUser) window.__userPickedTab = true;
  activeTab = target;
  document.querySelectorAll(".tab-btn[data-tab]").forEach(b => {
    const on = b.dataset.tab === target;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + target));
  const dsSelWrap = document.querySelector(".ds-selector");
  if (dsSelWrap) {
    dsSelWrap.style.display = ["live", "tasks", "vlm"].includes(target) ? "none" : "";
  }
  if (updateUrl) syncTabUrl(target, replaceUrl);
  if (target === "technical") requestAnimationFrame(renderPCA);
  if (typeof window.__onLiveTabToggle === "function") window.__onLiveTabToggle(target === "live", target);
}
window.setTab = setTab;

function switchDataset(name) {
  currentDs = name;
  document.getElementById("dsSelect").value = name;
  pcaHighlight = null;
  selectedAccountId = null;
  activeCustomerId = null;
  highlightAccountId = null;
  document.getElementById("searchInput").value = "";
  document.getElementById("fSearchId").value = "";
  document.getElementById("fFirstName").value = "";
  document.getElementById("fLastName").value = "";
  const gInp = document.getElementById("globalCustomerSearchInput");
  if (gInp) gInp.value = "";
  closeGlobalSearchDropdown();
  currentPage = 1;
  renderAll();
}

function setExplorerView(view) {
  explorerView = view === "accounts" ? "accounts" : "customers";
  document.querySelectorAll("#explorerViewToggle .tbtn").forEach(b => {
    b.classList.toggle("active", b.dataset.view === explorerView);
  });
  currentPage = 1;
  renderExplorer();
}

function applyFilter(patch, {jumpToCustomers = true} = {}) {
  if ("seg6" in patch) document.getElementById("fSeg6").value = patch.seg6 || "";
  if ("ruleSeg" in patch) document.getElementById("fRuleSeg").value = patch.ruleSeg || "";
  if ("pay" in patch) document.getElementById("fPay").value = patch.pay || "";
  if ("sp" in patch) document.getElementById("fSp").value = patch.sp || "";
  if ("tr" in patch) document.getElementById("fTr").value = patch.tr || "";
  if ("fp" in patch) document.getElementById("fFp").value = patch.fp || "";
  if ("tokenFlag" in patch) {
    const tfEl = document.getElementById("fTokenFlag");
    if (tfEl) tfEl.value = patch.tokenFlag || "";
  }
  if ("cardProd" in patch) {
    const cpEl = document.getElementById("fCardProd");
    if (cpEl) cpEl.value = patch.cardProd || "";
  }
  if ("riskType" in patch) {
    const rtEl = document.getElementById("fRiskType");
    if (rtEl) rtEl.value = patch.riskType || "";
  }
  if ("st" in patch) document.getElementById("fStructType").value = patch.st || "";
  if ("ast" in patch) document.getElementById("fAcctStatus").value = patch.ast || "";
  if ("out" in patch) document.getElementById("fOut").checked = !!patch.out;
  if ("watch" in patch) document.getElementById("fWatch").checked = !!patch.watch;
  if ("hidden" in patch) document.getElementById("fHidden").checked = !!patch.hidden;
  const fsEl = document.getElementById("fSilent");
  if ("silent" in patch) {
    if (fsEl) fsEl.checked = !!patch.silent;
  } else if ("hidden" in patch && Object.keys(patch).length > 1) {
    if (fsEl) fsEl.checked = false;
  }
  if ("multi" in patch) document.getElementById("fMulti").checked = !!patch.multi;
  if ("q" in patch) document.getElementById("searchInput").value = patch.q || "";
  if ("idQ" in patch) document.getElementById("fSearchId").value = patch.idQ || "";
  if ("firstQ" in patch) document.getElementById("fFirstName").value = patch.firstQ || "";
  if ("lastQ" in patch) document.getElementById("fLastName").value = patch.lastQ || "";
  if ("view" in patch) {
    explorerView = patch.view === "accounts" ? "accounts" : "customers";
    document.querySelectorAll("#explorerViewToggle .tbtn").forEach(b => {
      b.classList.toggle("active", b.dataset.view === explorerView);
    });
  }
  currentPage = 1;
  syncPresetButtons();
  renderExplorer();
  if (jumpToCustomers) {
    if (activeCustomerId) {
      activeCustomerId = null;
      highlightAccountId = null;
      renderCustomerDetail();
    }
    setTab("customers");
    document.getElementById("explorerCard").scrollIntoView({behavior: "smooth", block: "start"});
  }
}
window.applyFilter = applyFilter;

function clearFilters() {
  selectedAccountId = null;
  const gInp = document.getElementById("globalCustomerSearchInput");
  if (gInp) gInp.value = "";
  closeGlobalSearchDropdown();
  applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", ast:"", out:false, watch:false, hidden:false, silent:false, multi:false, q:"", idQ:"", firstQ:"", lastQ:""}, {jumpToCustomers:false});
  if (activeTab === "technical") renderPCA();
}

function syncPresetButtons() {
  const f6 = document.getElementById("fSeg6").value;
  const fr = document.getElementById("fRuleSeg").value;
  const fp = document.getElementById("fPay").value;
  const fs = document.getElementById("fSp").value;
  const ft = document.getElementById("fTr").value;
  const fc = document.getElementById("fFp").value;
  const ftokEl = document.getElementById("fTokenFlag");
  const ftok = ftokEl ? ftokEl.value : "";
  const fcpEl = document.getElementById("fCardProd");
  const fcp = fcpEl ? fcpEl.value : "";
  const frtEl = document.getElementById("fRiskType");
  const frt = frtEl ? frtEl.value : "";
  const fst = document.getElementById("fStructType").value;
  const fast = document.getElementById("fAcctStatus").value;
  const fo = document.getElementById("fOut").checked;
  const fw = document.getElementById("fWatch").checked;
  const fh = document.getElementById("fHidden").checked;
  const fsilEl = document.getElementById("fSilent");
  const fsil = fsilEl ? fsilEl.checked : false;
  const fm = document.getElementById("fMulti").checked;
  let active = "";
  if (!f6 && !fr && !fp && !fs && !ft && !fc && !ftok && !fcp && !frt && !fst && !fast && !fo && !fw && !fh && !fsil && !fm) active = "all";
  else if (!frt && fm && !f6 && !fr && !fp && !fs && !ft && !fc && !ftok && !fcp && !fst && !fast && !fo && !fw && !fh && !fsil) active = "multi";
  else if (!frt && fw && !f6 && !fr && !fp && !fs && !ft && !fc && !ftok && !fcp && !fst && !fast && !fo && !fh && !fsil && !fm) active = "watch";
  else if (!frt && fh && !fsil && !f6 && !fr && !fp && !fs && !ft && !fc && !ftok && !fcp && !fst && !fast && !fo && !fw && !fm) active = "hidden";
  else if (!frt && ((fsil && !fc && !fp) || (!fsil && fc === "MINP" && fp === "TRANSACTOR")) && !f6 && !fr && !fs && !ft && !ftok && !fcp && !fst && !fast && !fo && !fw && !fh && !fm) active = "upgrade";
  else if (!frt && fo && !f6 && !fr && !fp && !fs && !ft && !fc && !ftok && !fcp && !fst && !fast && !fw && !fh && !fsil && !fm) active = "outlier";
  document.querySelectorAll("#presetRow .preset-btn").forEach(b => b.classList.toggle("active", b.dataset.preset === active));
}

function initControls() {
  window.__userPickedTab = false;
  window.__requestedInitialTab = readTabFromUrl();
  document.querySelectorAll(".tab-btn[data-tab]").forEach(b => {
    b.onclick = () => setTab(b.dataset.tab, { updateUrl: true, fromUser: true });
  });
  const onUrlNav = () => {
    const liveBtn = document.getElementById("tab-live");
    const fallback = (liveBtn && !liveBtn.hidden) ? "live" : "overview";
    setTab(readTabFromUrl() || fallback, { updateUrl: false });
  };
  window.addEventListener("hashchange", onUrlNav);
  window.addEventListener("popstate", onUrlNav);
  if (window.__requestedInitialTab && window.__requestedInitialTab !== "live") {
    setTab(window.__requestedInitialTab, { updateUrl: true, replaceUrl: true });
  }

  const dsSel = document.getElementById("dsSelect");
  dsSel.innerHTML = DATA.datasetOrder.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  dsSel.value = currentDs;
  dsSel.onchange = () => switchDataset(dsSel.value);

  if (DATA.datasetOrder.length > 1) {
    document.getElementById("compareWrap").style.display = "inline-flex";
    const rs = document.getElementById("refSelect");
    rs.innerHTML = `<option value="">None</option>` + DATA.datasetOrder.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
    rs.value = refDs;
    rs.onchange = () => { refDs = rs.value; renderAll(); };
  }

  document.getElementById("themeBtn").onclick = () => chooseTheme(isLight() ? "dark" : "light");
  paintTheme(false);
  document.getElementById("printBtn").onclick = () => window.print();

  window.addEventListener("beforeprint", () => {
    printing = true;
    paintTheme(false);
    renderAll();
  });
  window.addEventListener("afterprint", () => {
    if (!printing) return;
    printing = false;
    paintTheme(false);
    renderAll();
  });

  document.addEventListener("keydown", e => {
    const gDrop = document.getElementById("globalCustomerSearchResults");
    if (e.key === "Escape" && gDrop && !gDrop.hidden) {
      closeGlobalSearchDropdown();
      return;
    }
    if (e.key === "Escape" && activeCustomerId) {
      closeCustomerDrilldown();
      return;
    }
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA" || e.target.isContentEditable) return;
    if (e.key === "/") {
      const gInp = document.getElementById("globalCustomerSearchInput");
      if (gInp) { e.preventDefault(); gInp.focus(); gInp.select(); return; }
    }
    if ((e.key === "Enter" || e.key === " ") && e.target.getAttribute("role") === "button") {
      e.preventDefault(); e.target.click(); return;
    }
    const n = parseInt(e.key, 10);
    if (n >= 1 && n <= DATA.datasetOrder.length) switchDataset(DATA.datasetOrder[n - 1]);
  });

  initGlobalCustomerSearch();

  document.getElementById("cdBackBtn").onclick = closeCustomerDrilldown;

  document.querySelectorAll("#presetRow .preset-btn").forEach(btn => {
    btn.onclick = () => {
      const p = btn.dataset.preset;
      if (p === "all") applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", ast:"", out:false, watch:false, hidden:false, silent:false, multi:false, q:"", idQ:"", firstQ:"", lastQ:""}, {jumpToCustomers:false});
      else if (p === "multi") applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", out:false, watch:false, hidden:false, silent:false, multi:true}, {jumpToCustomers:false});
      else if (p === "watch") applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", out:false, watch:true, hidden:false, silent:false, multi:false}, {jumpToCustomers:false});
      else if (p === "hidden") applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", out:false, watch:false, hidden:true, silent:false, multi:false}, {jumpToCustomers:false});
      else if (p === "upgrade") applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", out:false, watch:false, hidden:false, silent:true, multi:false}, {jumpToCustomers:false});
      else if (p === "outlier") applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", st:"", out:true, watch:false, hidden:false, silent:false, multi:false}, {jumpToCustomers:false});
    };
  });

  const fillSel = (id, vals) => {
    const s = document.getElementById(id);
    vals.forEach(v => { const o = document.createElement("option"); o.value = v; o.textContent = lbl(v); s.appendChild(o); });
    s.onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  };
  fillSel("fSeg6", DATA.axes.customer_segment);
  fillSel("fRuleSeg", DATA.ruleSegments || []);
  fillSel("fPay", DATA.axes.payment_class);
  fillSel("fSp", DATA.axes.spend_persona);
  fillSel("fTr", DATA.axes.trajectory_class);
  document.getElementById("fFp").onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  const fTokEl = document.getElementById("fTokenFlag");
  if (fTokEl) fTokEl.onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  const fCardProdEl = document.getElementById("fCardProd");
  if (fCardProdEl) fCardProdEl.onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  const fRiskTypeEl = document.getElementById("fRiskType");
  if (fRiskTypeEl) fRiskTypeEl.onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  document.getElementById("fStructType").onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  document.getElementById("fAcctStatus").onchange = () => { currentPage = 1; syncPresetButtons(); renderExplorer(); };
  document.getElementById("searchInput").oninput = () => { currentPage = 1; renderExplorer(); };
  document.getElementById("fSearchId").oninput = () => { currentPage = 1; renderExplorer(); };
  document.getElementById("fFirstName").oninput = () => { currentPage = 1; renderExplorer(); };
  document.getElementById("fLastName").oninput = () => { currentPage = 1; renderExplorer(); };

  document.getElementById("exportCsvBtn").onclick = exportFilteredCsv;
  document.getElementById("prevPageBtn").onclick = () => { if (currentPage > 1) { currentPage--; renderExplorer(); } };
  document.getElementById("nextPageBtn").onclick = () => {
    const totalPages = Math.max(1, Math.ceil(lastFiltered.length / PAGE_SIZE));
    if (currentPage < totalPages) { currentPage++; renderExplorer(); }
  };

  const bindToggle = (id, cb) => {
    document.querySelectorAll(`#${id} .tbtn`).forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll(`#${id} .tbtn`).forEach(x => x.classList.remove("active"));
        btn.classList.add("active");
        cb(btn);
      };
    });
  };
  bindToggle("stripAxisToggle", b => { stripAxis = b.dataset.axis; renderShiftStrip(); });
  bindToggle("pcaColorToggle", b => { pcaAxis = b.dataset.axis; pcaHighlight = null; renderPCA(); });
  bindToggle("alluvialModeToggle", b => { alluvialMode = b.dataset.mode; renderAlluvial(DATA.datasets[currentDs]); });
  bindToggle("hmModeToggle", b => { hmMode = b.dataset.mode; renderHeatmap(DATA.datasets[currentDs]); });
  bindToggle("profileAxisToggle", b => { profileAxis = b.dataset.axis; renderProfiles(); });
  bindToggle("explorerViewToggle", b => { setExplorerView(b.dataset.view); });
  bindToggle("overviewSegModeToggle", b => {
    overviewSegMode = b.dataset.mode === "rules" ? "rules" : "clustering";
    const curDsObj = DATA.datasets[currentDs];
    renderHeroAndKPIs(curDsObj);
    renderCustomerSegments(curDsObj);
    renderRiskAndOpportunityPanels(curDsObj);
  });
  bindToggle("segCompareModeToggle", b => {
    const list = b.dataset.mode === "focus" ? (DATA.focusSegments || []) : (DATA.axes.customer_segment || []);
    comparedSegments = new Set(list);
    renderSegmentComparison(DATA.datasets[currentDs]);
  });
  bindToggle("ruleSegCompareModeToggle", b => {
    const list = b.dataset.mode === "focus" ? (DATA.ruleFocusSegments || []) : (DATA.ruleSegments || []);
    comparedRuleSegments = new Set(list);
    renderRuleSegmentComparison(DATA.datasets[currentDs]);
  });
  const cmpJumpBtn = document.getElementById("openCompareSegmentsBtn");
  if (cmpJumpBtn) {
    cmpJumpBtn.onclick = () => {
      const targetTab = overviewSegMode === "rules" ? "rules" : "segments";
      const targetCardId = overviewSegMode === "rules" ? "ruleSegmentCompareCard" : "segmentCompareCard";
      setTab(targetTab, { updateUrl: true, fromUser: true });
      const card = document.getElementById(targetCardId);
      if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
    };
  }

  let rTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(rTimer);
    rTimer = setTimeout(() => { if (activeTab === "technical") renderPCA(); }, 120);
  });

  renderBenchmark();
}

const CARD_TIER_COLORS = {
  Classic: "#94a3b8",
  Silver: "#38bdf8",
  Gold: "#fbbf24",
  Platinum: "#c084fc",
  Diamond: "#c084fc"
};
const CARD_PRODUCT_RANKS = { Diamond: 1, Gold: 2, Silver: 3, Classic: 4 };

function renderProductPill(prod, upgTarget = "") {
  const p = String(prod || "Classic");
  const col = CARD_TIER_COLORS[p] || "#94a3b8";
  const rk = CARD_PRODUCT_RANKS[p] || 4;
  let html = `<span class="pill" style="background:${col}22;color:${col};border:1px solid ${col}55" title="Card product from cards.product (Upgrade priority #${rk} of 4)">#${rk} ${esc(p)}</span>`;
  if (upgTarget) {
    const uCol = CARD_TIER_COLORS[upgTarget] || "var(--ok)";
    const uRk = CARD_PRODUCT_RANKS[upgTarget] || "";
    html += ` <span class="pill" style="background:${uCol}22;color:${uCol};border:1px dashed ${uCol}88" title="AI Upgrade Offer along 1. Diamond > 2. Gold > 3. Silver > 4. Classic">&uarr; #${uRk} ${esc(upgTarget)}</span>`;
  }
  return html;
}

function riskColorForLevel(lvl) {
  if (lvl === "high_risk") return "var(--danger)";
  if (lvl === "watch") return "var(--warn)";
  return "var(--ok)";
}

function renderCardTierBreakdownHtml(tiers) {
  const list = (tiers && tiers.length) ? tiers : [
    { tier: "Classic", count: 0, share_pct: 0 },
    { tier: "Gold", count: 0, share_pct: 0 },
    { tier: "Platinum", count: 0, share_pct: 0 }
  ];
  const barSegs = list.map(t => {
    const w = Math.max(0, Number(t.share_pct || 0));
    if (w <= 0) return "";
    const col = CARD_TIER_COLORS[t.tier] || "#94a3b8";
    return `<div style="width:${w.toFixed(1)}%;background:${col}" title="${esc(t.tier)}: ${t.count} cards (${w.toFixed(1)}%)"></div>`;
  }).join("");
  const pills = list.map(t => {
    const col = CARD_TIER_COLORS[t.tier] || "#94a3b8";
    return `<span class="seg-tier-pill" title="${esc(t.tier)}: ${t.count || 0} cards"><span class="dot" style="width:7px;height:7px;background:${col}"></span>${esc(t.tier)} <strong>${Number(t.share_pct || 0).toFixed(0)}%</strong></span>`;
  }).join("");
  return `<div class="seg-tier-wrap">
    <div class="seg-tier-head"><span>Card Type</span></div>
    <div class="seg-tier-bar">${barSegs}</div>
    <div class="seg-tier-pills">${pills}</div>
  </div>`;
}

function fmtChfPrecise(x) {
  const num = Number(x || 0);
  const digits = Math.abs(num) >= 100 ? 0 : 2;
  return "CHF " + num.toLocaleString("en-CH", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function renderHeroAndKPIs(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const n = Math.max(1, dsTotalAccounts(ds));
  const p = ds.portfolio;
  const isRuleMode = overviewSegMode === "rules";
  const totCust = Math.max(1, p.segmented_customers || p.total_customers || n);
  const periodLbl = p.reporting_period || "Reporting Period";
  const currLbl = p.currency || "CHF";
  const totRev = Number(p.total_revenue_chf || 0);
  const revPerCust = Number(p.revenue_per_customer_chf ?? (totRev / totCust));
  const meanCustSpend = p.total_spend / totCust;

  const fullCustCnt = p.full_payer_customers ?? p.full_payer_count ?? 0;
  const fullCustPct = (p.full_payer_customer_pct ?? ((fullCustCnt / totCust) * 100)).toFixed(1);
  const churnCustCnt = p.churn_risk_customers ?? 0;
  const churnCustPct = (p.churn_risk_pct ?? ((churnCustCnt / totCust) * 100)).toFixed(1);
  const churnDef = p.churn_risk_definition || "Sustained spend/frequency drop or >90 days inactive";

  const custAlluv = ds.customer_alluvial || {};
  const hiddenCustCnt = Number(custAlluv.hidden_risk_customers ?? p.hidden_risk_customers ?? p.hidden_risk_count ?? 0);
  const hiddenCustPct = ((hiddenCustCnt / totCust) * 100).toFixed(1);
  const hiddenCustLim = Number(custAlluv.hidden_risk_limit ?? p.hidden_risk_customer_limit ?? p.hidden_risk_limit ?? 0);
  const silentCustCnt = Number(custAlluv.silent_good_customers ?? p.silent_good_customers ?? p.silent_good_count ?? 0);
  const silentCustPct = ((silentCustCnt / totCust) * 100).toFixed(1);
  const silentCustSp = Number(custAlluv.silent_good_spend ?? p.silent_good_customer_spend ?? p.silent_good_spend ?? 0);

  // Segment summary bullet synced with #overviewSegModeToggle (AI Clustering 6 vs Rule-Based 6)
  const segOrder = isRuleMode ? (DATA.ruleSegments || []) : (DATA.axes.customer_segment || []);
  const segDetails = isRuleMode ? (ds.rule_segment_details || {}) : (ds.segment_details || {});
  const sortedSegs = segOrder
    .map(k => ({ key: k, count: Number(segDetails[k]?.customer_count || 0), share: Number(segDetails[k]?.customer_share_pct || 0) }))
    .sort((a, b) => b.count - a.count);
  const topSegObj = sortedSegs[0] || { key: "", count: 0, share: 0 };
  const topSegTxt = topSegObj.key ? `${lbl(topSegObj.key)} (${topSegObj.count.toLocaleString()} customers, ${topSegObj.share.toFixed(1)}%)` : "—";
  const decObj = segDetails["DECLINING_ACTIVITY"];
  const revObj = segDetails["REVOLVER"];
  const hvObj = segDetails["HIGH_VALUE_HIGH_ENGAGEMENT"];
  const modeTag = isRuleMode ? "Rule-Based (6)" : "AI Clustering (6)";
  let segWatchExtras = "";
  if (isRuleMode) {
    const hvTxt = hvObj ? `, <strong>${Number(hvObj.customer_count || 0).toLocaleString()} High-Value (${Number(hvObj.customer_share_pct || 0).toFixed(1)}%)</strong>` : "";
    const rvTxt = revObj ? `, <strong>${Number(revObj.customer_count || 0).toLocaleString()} Revolvers (${Number(revObj.customer_share_pct || 0).toFixed(1)}%)</strong>` : "";
    const dcTxt = decObj ? ` and <strong>${Number(decObj.customer_count || 0).toLocaleString()} Declining Activity (${Number(decObj.customer_share_pct || 0).toFixed(1)}%)</strong>` : "";
    segWatchExtras = `${hvTxt}${rvTxt}${dcTxt}`;
  } else {
    const rvTxt = revObj ? `, with <strong>${Number(revObj.customer_count || 0).toLocaleString()} Revolvers (${Number(revObj.customer_share_pct || 0).toFixed(1)}%)</strong>` : "";
    const dcTxt = decObj ? ` and <strong>${Number(decObj.customer_count || 0).toLocaleString()} Declining Activity (${Number(decObj.customer_share_pct || 0).toFixed(1)}%)</strong>` : "";
    segWatchExtras = `${rvTxt}${dcTxt}`;
  }

  let compareLiHtml = "";
  if (ref) {
    const refDetails = isRuleMode ? (ref.rule_segment_details || {}) : (ref.segment_details || {});
    const curSegMap = {}, refSegMap = {};
    segOrder.forEach(k => {
      curSegMap[k] = Number(segDetails[k]?.customer_share_pct || 0) / 100;
      refSegMap[k] = Number(refDetails[k]?.customer_share_pct || 0) / 100;
    });
    let bigSeg = "", bigDelta = 0;
    segOrder.forEach(k => {
      const d = ((curSegMap[k] || 0) - (refSegMap[k] || 0)) * 100;
      if (Math.abs(d) > Math.abs(bigDelta)) { bigDelta = d; bigSeg = k; }
    });
    const jsd = calcJSD(curSegMap, refSegMap, segOrder);
    const deltaTail = bigSeg ? ` — biggest segment change: <strong>${esc(lbl(bigSeg))} (${bigDelta >= 0 ? "+" : ""}${bigDelta.toFixed(1)}pp)</strong>` : "";
    compareLiHtml = `<li><strong>Dataset Comparison vs ${esc(refDs)}:</strong> ${esc(modeTag)} segments show a <strong>${esc(shiftWord(jsd).toLowerCase())}</strong> (JSD ${jsd.toFixed(3)})${deltaTail}.</li>`;
  }

  document.getElementById("heroTakeaway").innerHTML = `
    <div class="hero-eyebrow">${esc(ds.name)} · Key Facts · ${esc(currLbl)} · ${esc(periodLbl)}</div>
    <ul class="hero-facts">
      <li><strong>Customers, Spend &amp; Revenue (${esc(periodLbl)}):</strong> <strong>${totCust.toLocaleString()} distinct customers</strong> generating <strong>${fmtChf(p.total_spend)}/mo</strong> spend and <strong>${fmtChf(totRev)}</strong> segment revenue (<strong>${fmtChfPrecise(revPerCust)}/customer</strong>; total revenue ÷ distinct customers in ${esc(currLbl)}).</li>
      <li><strong>Segment Mix (${esc(modeTag)}):</strong> Largest customer segment is <strong>${esc(topSegTxt)}</strong>${segWatchExtras}.</li>
      <li><strong>Payment Health &amp; Churn Risk (${esc(periodLbl)}):</strong> <strong>${fullCustPct}%</strong> of customers (${fullCustCnt.toLocaleString()}) pay in full, while <strong>${churnCustPct}%</strong> (<strong>${churnCustCnt.toLocaleString()} customers</strong>) are at risk of churn (<em>${esc(churnDef)}</em>).</li>
      <li><strong>Contract vs. Behavior (${esc(currLbl)}):</strong> <strong>${hiddenCustCnt.toLocaleString()} Full-Pay customers</strong> show payment stress (<strong>${fmtChf(hiddenCustLim)}</strong> credit limit), while <strong>${silentCustCnt.toLocaleString()} Min-Pay customers</strong> consistently pay in full (<strong>${fmtChf(silentCustSp)}/mo</strong> upsell base).</li>
      ${compareLiHtml}
    </ul>
    <div class="hero-sub">${esc(ds.description || "")}</div>`;

  let revDelta = "", fullDelta = "", churnDelta = "", hiddenDelta = "", silentDelta = "";
  if (ref) {
    const rp = ref.portfolio;
    const rCust = Math.max(1, rp.segmented_customers || rp.total_customers || dsTotalAccounts(ref));
    const rRevPerCust = Number(rp.revenue_per_customer_chf ?? (Number(rp.total_revenue_chf || 0) / rCust));
    const dRev = ((revPerCust - rRevPerCust) / Math.max(1, rRevPerCust)) * 100;
    revDelta = `<span class="delta-pill" style="background:var(--surface2);color:var(--accent)">${dRev >= 0 ? "+" : ""}${dRev.toFixed(0)}%</span>`;
    const rFullPct = Number(rp.full_payer_customer_pct ?? (((rp.full_payer_customers ?? rp.full_payer_count ?? 0) / rCust) * 100));
    const dFull = Number(fullCustPct) - rFullPct;
    fullDelta = `<span class="delta-pill" style="background:${dFull < -2 ? "#ef444422" : "#10b98122"};color:${dFull < -2 ? "var(--danger)" : "var(--ok)"}">${dFull >= 0 ? "+" : ""}${dFull.toFixed(1)}pp</span>`;
    const rChurnPct = Number(rp.churn_risk_pct ?? (((rp.churn_risk_customers ?? 0) / rCust) * 100));
    const dChurn = Number(churnCustPct) - rChurnPct;
    churnDelta = `<span class="delta-pill" style="background:${dChurn > 2 ? "#ef444422" : "#10b98122"};color:${dChurn > 2 ? "var(--danger)" : "var(--ok)"}">${dChurn >= 0 ? "+" : ""}${dChurn.toFixed(1)}pp</span>`;
    const rAlluv = ref.customer_alluvial || {};
    const rHidPct = ((Number(rAlluv.hidden_risk_customers ?? rp.hidden_risk_customers ?? rp.hidden_risk_count ?? 0)) / rCust) * 100;
    const dHid = Number(hiddenCustPct) - rHidPct;
    hiddenDelta = `<span class="delta-pill" style="background:${dHid > 1 ? "#ef444422" : "#10b98122"};color:${dHid > 1 ? "var(--danger)" : "var(--ok)"}">${dHid >= 0 ? "+" : ""}${dHid.toFixed(1)}pp</span>`;
    const rSilPct = ((Number(rAlluv.silent_good_customers ?? rp.silent_good_customers ?? rp.silent_good_count ?? 0)) / rCust) * 100;
    const dSil = Number(silentCustPct) - rSilPct;
    silentDelta = `<span class="delta-pill" style="background:${dSil < -1 ? "#f59e0b22" : "#10b98122"};color:${dSil < -1 ? "var(--warn)" : "var(--ok)"}">${dSil >= 0 ? "+" : ""}${dSil.toFixed(1)}pp</span>`;
  }

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi clickable" id="kpiCustomers" role="button" tabindex="0">
      <div class="label">Distinct Customers &amp; Revenue (${esc(currLbl)})</div>
      <div class="val">${totCust.toLocaleString()} <span class="delta-pill" style="background:rgba(56,189,248,.14);color:var(--accent)">${fmtChfPrecise(revPerCust)}/cust</span> ${revDelta}</div>
      <div class="sub">${fmtChf(totRev)} revenue (${esc(periodLbl)}) · ${fmtChf(meanCustSpend)}/mo spend/cust · Revenue ÷ distinct customers</div>
    </div>
    <div class="kpi ok clickable" id="kpiHealthy" role="button" tabindex="0">
      <div class="label">Customers Paying in Full</div>
      <div class="val">${fullCustPct}% ${fullDelta}</div>
      <div class="sub">${fullCustCnt.toLocaleString()} of ${totCust.toLocaleString()} customers (${esc(periodLbl)}) · Click to view</div>
    </div>
    <div class="kpi danger clickable" id="kpiWatch" role="button" tabindex="0" title="${esc(churnDef)} (${esc(periodLbl)})">
      <div class="label">Customers at Risk of Churn (${esc(periodLbl)})</div>
      <div class="val">${churnCustPct}% ${churnDelta}</div>
      <div class="sub">${churnCustCnt.toLocaleString()} customers · ${esc(churnDef)}</div>
    </div>
    <div class="kpi warn clickable" id="kpiHiddenRisk" role="button" tabindex="0" title="Full-Pay contract customers exhibiting revolving, cash/gambling, or delinquency stress">
      <div class="label">Contract vs Behavior · Hidden Risk</div>
      <div class="val">${hiddenCustCnt.toLocaleString()} <span class="delta-pill" style="background:rgba(245,158,11,.15);color:var(--warn)">${hiddenCustPct}%</span> ${hiddenDelta}</div>
      <div class="sub">Full-Pay contract, stressed behavior · ${fmtChf(hiddenCustLim)} limit · Click to filter</div>
    </div>
    <div class="kpi ok clickable" id="kpiSilentUpgrade" role="button" tabindex="0" title="Min-Pay contract customers consistently paying 100% of statement balance in full">
      <div class="label">Contract vs Behavior · Upgrade Pool</div>
      <div class="val">${silentCustCnt.toLocaleString()} <span class="delta-pill" style="background:rgba(16,185,129,.15);color:var(--ok)">${silentCustPct}%</span> ${silentDelta}</div>
      <div class="sub">Min-Pay contract, pays 100% full · ${fmtChf(silentCustSp)}/mo spend · Click to filter</div>
    </div>`;

  document.getElementById("kpiCustomers").onclick = () => applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:false, silent:false, multi:false, view:"customers"});
  document.getElementById("kpiHealthy").onclick = () => applyFilter({seg6:"", ruleSeg:"", pay:"TRANSACTOR", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:false, silent:false, multi:false, view:"customers"});
  document.getElementById("kpiWatch").onclick = () => applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"SILENT_ATTRITION", fp:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:false, silent:false, multi:false, view:"customers"});
  document.getElementById("kpiHiddenRisk").onclick = () => applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:true, silent:false, multi:false, view:"customers"});
  document.getElementById("kpiSilentUpgrade").onclick = () => applyFilter({seg6:"", ruleSeg:"", pay:"", sp:"", tr:"", fp:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:false, silent:true, multi:false, view:"customers"});

  // Technical tab trust strip
  const d = ds.diagnostics, q = ds.cluster_quality;
  const minScaleInv = DATA.benchmark
    ? Math.min(DATA.benchmark.scale_invariance_pay, DATA.benchmark.scale_invariance_spend, DATA.benchmark.scale_invariance_traj, DATA.benchmark.scale_invariance_segment ?? 1)
    : 1;
  const invChip = DATA.benchmark
    ? `<span class="trust-chip verified">&#10003; Verified: ${fmtPct(minScaleInv)} Inflation-Invariant · 0% Contract Leakage</span>`
    : "";
  document.getElementById("trustStrip").innerHTML = `
    <span class="trust-chip">Detected Currency Units: <strong>${d.statement_scale === 100 ? "100× Rappen → CHF" : "1× CHF"}</strong></span>
    <span class="trust-chip">Statement Math Exact: <strong>${(d.statement_math_ok_rate*100).toFixed(1)}%</strong></span>
    <span class="trust-chip">6-Seg Silhouette: <strong>${(q.segment_silhouette ?? 0).toFixed(3)}</strong></span>
    <span class="trust-chip">Spend Silhouette: <strong>${q.spend_silhouette.toFixed(3)}</strong></span>
    <span class="trust-chip">2D Map Variance: <strong>${fmtPct(q.pca_explained_variance[0] + q.pca_explained_variance[1])}</strong></span>
    <span class="trust-chip">Unusual Accounts: <strong>${p.outlier_count}</strong></span>
    ${invChip}`;
}

function openSegmentProfile(seg, { jumpToTab = true } = {}) {
  const valid = DATA.axes.customer_segment || [];
  activeSegmentProfile = valid.includes(seg) ? seg : (valid[0] || "HIGH_VALUE_HIGH_ENGAGEMENT");
  renderSegmentProfilesTab(DATA.datasets[currentDs]);
  if (jumpToTab) {
    setTab("segments", { updateUrl: true, fromUser: true });
    const detail = document.getElementById("segmentProfileDetail");
    if (detail) detail.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}
window.openSegmentProfile = openSegmentProfile;

function openRuleSegmentProfile(seg, { jumpToTab = true } = {}) {
  const valid = DATA.ruleSegments || [];
  activeRuleSegmentProfile = valid.includes(seg) ? seg : (valid[0] || "HIGH_VALUE_HIGH_ENGAGEMENT");
  renderRuleSegmentsTab(DATA.datasets[currentDs]);
  if (jumpToTab) {
    setTab("rules", { updateUrl: true, fromUser: true });
    const detail = document.getElementById("ruleSegmentProfileDetail");
    if (detail) detail.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}
window.openRuleSegmentProfile = openRuleSegmentProfile;

function selectOverviewSegment(seg) {
  selectedOverviewSeg = seg;
  renderCustomerSegments(DATA.datasets[currentDs]);
}
window.selectOverviewSegment = selectOverviewSegment;

function renderOverviewSegPieHtml(items, selectedSeg, totalCust) {
  const sumCnt = items.reduce((acc, it) => acc + Math.max(0, Number(it.count || 0)), 0);
  const cx = 86, cy = 86, r = 68, innerR = 32;
  let slices = "";
  const active = items.filter(it => Number(it.count || 0) > 0);
  if (!active.length || sumCnt <= 0) {
    slices += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="var(--surface2)"/>`;
  } else if (active.length === 1) {
    const only = active[0];
    const isSel = only.seg === selectedSeg;
    slices += `<circle cx="${cx}" cy="${cy}" r="${isSel ? r + 4 : r}" fill="${only.color}" stroke="${isSel ? "var(--text)" : "var(--surface)"}" stroke-width="${isSel ? 2 : 1.5}" data-select-seg="${esc(only.seg)}" style="cursor:pointer"><title>${esc(only.label)}: ${only.count.toLocaleString()} customers (${Number(only.share || 0).toFixed(1)}%)</title></circle>`;
  } else {
    let angle = -Math.PI / 2;
    active.forEach(it => {
      const frac = Math.max(0, Math.min(1, Number(it.count || 0) / sumCnt));
      const sweep = frac * Math.PI * 2;
      const isSel = it.seg === selectedSeg;
      const rad = isSel ? r + 4 : r;
      const x1 = cx + rad * Math.cos(angle);
      const y1 = cy + rad * Math.sin(angle);
      const nextAngle = angle + sweep;
      const x2 = cx + rad * Math.cos(nextAngle);
      const y2 = cy + rad * Math.sin(nextAngle);
      const largeArc = sweep > Math.PI ? 1 : 0;
      slices += `<path d="M${cx},${cy} L${x1.toFixed(2)},${y1.toFixed(2)} A${rad},${rad} 0 ${largeArc},1 ${x2.toFixed(2)},${y2.toFixed(2)} Z" fill="${it.color}" stroke="${isSel ? "var(--text)" : "var(--surface)"}" stroke-width="${isSel ? 2 : 1.5}" data-select-seg="${esc(it.seg)}" style="cursor:pointer"><title>${esc(it.label)}: ${it.count.toLocaleString()} customers (${Number(it.share || 0).toFixed(1)}%)</title></path>`;
      angle = nextAngle;
    });
  }
  slices += `<circle cx="${cx}" cy="${cy}" r="${innerR}" fill="var(--surface)"/>`;
  slices += `<text x="${cx}" y="${cy - 4}" text-anchor="middle" dominant-baseline="middle" fill="var(--text)" font-size="13" font-weight="800">${totalCust.toLocaleString()}</text>`;
  slices += `<text x="${cx}" y="${cy + 10}" text-anchor="middle" dominant-baseline="middle" fill="var(--muted)" font-size="9.5">customers</text>`;
  const svg = `<svg width="172" height="172" viewBox="0 0 172 172" role="img" aria-label="Customer segments pie chart" style="flex-shrink:0">${slices}</svg>`;
  const legend = `<div class="ov-pie-legend">${items.map(it => {
    const isSel = it.seg === selectedSeg;
    return `<button type="button" class="ov-pie-item${isSel ? " active" : ""}" data-select-seg="${esc(it.seg)}" style="border-left-color:${it.color}">
      <span style="display:inline-flex;align-items:center;gap:6px;font-weight:700">${segIcon(it.seg, 16, it.color)}${esc(it.label)}</span>
      <span><strong>${it.count.toLocaleString()}</strong> (${Number(it.share || 0).toFixed(1)}%)${it.deltaBadge}</span>
    </button>`;
  }).join("")}</div>`;
  return `<div class="ov-pie-row">${svg}${legend}</div>`;
}

function renderCustomerSegments(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const isRuleMode = overviewSegMode === "rules";
  const order = isRuleMode ? (DATA.ruleSegments || []) : (DATA.axes.customer_segment || []);
  if (!order.includes(selectedOverviewSeg)) {
    selectedOverviewSeg = order[0] || "";
  }
  const details = isRuleMode ? (ds.rule_segment_details || {}) : (ds.segment_details || {});
  const refDetails = isRuleMode ? ((ref && ref.rule_segment_details) || {}) : ((ref && ref.segment_details) || {});
  const curM = {};
  if (!isRuleMode) ds.profiles.filter(p => p.axis === "customer_segment").forEach(p => { curM[p.segment] = p; });
  const refM = {};
  if (ref && !isRuleMode) ref.profiles.filter(p => p.axis === "customer_segment").forEach(p => { refM[p.segment] = p; });

  const periodLbl = (ds.portfolio && ds.portfolio.reporting_period) || "Reporting Period";
  const currLbl = (ds.portfolio && ds.portfolio.currency) || "CHF";
  const totCust = Math.max(1, (ds.portfolio && (ds.portfolio.segmented_customers || ds.portfolio.total_customers)) || dsTotalAccounts(ds));
  const modeLbl = isRuleMode ? "Rule-Based (6)" : "AI Clustering (6)";
  const pieHintEl = document.getElementById("overviewPieHint");
  if (pieHintEl) {
    pieHintEl.textContent = `${modeLbl} · ${currLbl} · ${periodLbl} — click any slice or segment to inspect its details below`;
  }
  const hintEl = document.getElementById("overviewSegHint");
  if (hintEl) {
    hintEl.textContent = isRuleMode
      ? `Selected segment (${currLbl} · ${periodLbl}) · Rule priority: 1. High-Value > 2. Travel > 3. Revolver > 4. Frequent Shoppers > 5. Declining > 6. Others`
      : `Selected segment (${currLbl} · ${periodLbl}) · Monthly spend, revenue, churn risk, card type, and suggested action`;
  }

  const shiftEl = document.getElementById("seg6ShiftTag");
  if (ref) {
    let jsd = 0;
    if (isRuleMode) {
      const pMap = {}, qMap = {};
      order.forEach(k => {
        pMap[k] = ((details[k] && details[k].customer_share_pct) || 0) / 100;
        qMap[k] = ((refDetails[k] && refDetails[k].customer_share_pct) || 0) / 100;
      });
      jsd = calcJSD(pMap, qMap, order);
    } else {
      jsd = calcJSD(shareMap(ds, "customer_segment"), shareMap(ref, "customer_segment"), order);
    }
    shiftEl.style.display = "inline-block";
    shiftEl.title = `Jensen-Shannon Divergence = ${jsd.toFixed(3)} vs ${refDs}`;
    shiftEl.textContent = shiftWord(jsd);
  } else {
    shiftEl.style.display = "none";
  }

  const segItems = order.map(seg => {
    const p = curM[seg] || { count: 0, share_pct: 0, median_cycle_spend_chf: 0 };
    const d = details[seg] || {};
    const custCnt = Number(d.customer_count ?? p.count ?? 0);
    const custShare = Number(d.customer_share_pct ?? p.share_pct ?? 0);
    const rp = ref ? (refDetails[seg] ? { share_pct: refDetails[seg].customer_share_pct } : (refM[seg] || { share_pct: 0 })) : null;
    let deltaBadge = "";
    if (rp) {
      const dpp = custShare - rp.share_pct;
      const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
      deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp>=0?"+":""}${dpp.toFixed(0)}pp)</span>`;
    }
    return { seg, label: lbl(seg), count: custCnt, share: custShare, color: colOf(seg), deltaBadge, rp };
  });

  const pieEl = document.getElementById("overviewSegPieChart");
  if (pieEl) {
    pieEl.innerHTML = renderOverviewSegPieHtml(segItems, selectedOverviewSeg, totCust);
    pieEl.querySelectorAll("[data-select-seg]").forEach(el => {
      el.onclick = () => selectOverviewSegment(el.dataset.selectSeg);
    });
  }

  const filterBarEl = document.getElementById("overviewSegFilterBar");
  if (filterBarEl) {
    filterBarEl.innerHTML = segItems.map(it => {
      const isSel = it.seg === selectedOverviewSeg;
      return `<button type="button" class="ov-seg-chip${isSel ? " active" : ""}" data-select-seg="${esc(it.seg)}">
        ${segIcon(it.seg, 15, it.color)}${esc(it.label)} <span>(${it.count.toLocaleString()})</span>
      </button>`;
    }).join("");
    filterBarEl.querySelectorAll("[data-select-seg]").forEach(el => {
      el.onclick = () => selectOverviewSegment(el.dataset.selectSeg);
    });
  }

  const visibleOrder = selectedOverviewSeg ? [selectedOverviewSeg] : [];
  document.getElementById("seg6Grid").innerHTML = visibleOrder.map(seg => {
    const p = curM[seg] || { count: 0, share_pct: 0, median_cycle_spend_chf: 0 };
    const d = details[seg] || {};
    const custCnt = d.customer_count ?? p.count;
    const custShare = d.customer_share_pct ?? p.share_pct;
    const rp = ref ? (refDetails[seg] ? { share_pct: refDetails[seg].customer_share_pct } : (refM[seg] || { share_pct: 0 })) : null;
    const c = colOf(seg);
    let deltaBadge = "", refTick = "";
    if (rp) {
      const dpp = custShare - rp.share_pct;
      const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
      deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp>=0?"+":""}${dpp.toFixed(0)}pp)</span>`;
      refTick = `<div class="bar-ref-tick" style="left:${Math.min(99, rp.share_pct).toFixed(1)}%" title="${esc(refDs)}: ${rp.share_pct}%"></div>`;
    }
    const act = (DATA.actions && DATA.actions[seg]) || "";
    const defTxt = d.definition || DATA.descriptions[seg] || "";
    const ruleTip = d.rule_formula ? ` · ${d.rule_formula}` : "";
    const focusBadge = isRuleMode
      ? `<span class="focus-pill" title="${esc(d.rule_formula || "")}">P${d.priority_rank || ""}</span>`
      : (d.is_focus ? `<span class="focus-pill" title="Initial business focus segment">Focus</span>` : "");
    const avgSpTxt = (d.account_count ?? p.count) > 0 ? `${fmtChf(d.avg_monthly_spend_chf || p.median_cycle_spend_chf)}/mo` : "CHF 0/mo";
    const segRev = Number(d.segment_revenue_chf || 0);
    const revPerCust = Number(d.revenue_per_customer_chf || 0);
    const segPeriod = d.reporting_period || periodLbl;
    const segCurr = d.currency || currLbl;
    const churnPct = Number(d.churn_risk_pct || 0);
    const churnCnt = Number(d.churn_risk_customers || 0);
    const churnDef = d.churn_risk_definition || "Sustained spend/frequency drop or >90 days inactive";
    const churnCol = churnPct >= 25 ? "var(--danger)" : (churnPct >= 10 ? "var(--warn)" : "var(--ok)");
    const ins = d.ai_insights || {};
    const actionTxt = ins.retention_upsell_strategy || act;
    const tierHtml = renderCardTierBreakdownHtml(d.card_tier_breakdown);
    return `<div class="seg6-tile" data-seg6="${seg}" title="${esc(lbl(seg))}: ${esc(defTxt + ruleTip)} (Click to open segment profile)" style="border-left-color:${c}" role="button" tabindex="0">
      <div class="seg6-meta">
        <span class="seg6-title">${segIcon(seg, 18, c, true)}${esc(lbl(seg))} ${focusBadge}</span>
        <span><strong>${custCnt.toLocaleString()}</strong> customers (${custShare}%)${deltaBadge}</span>
      </div>
      <div class="seg6-desc">${esc(defTxt)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${custShare}%;background:${c}"></div>${refTick}</div>
      <div class="seg6-kpis">
        <div class="seg6-kpi-box"><span>Monthly Spend</span><strong>${avgSpTxt}</strong></div>
        <div class="seg6-kpi-box" title="${esc(d.revenue_formula || "")}"><span>Revenue (${esc(segCurr)})</span><strong>${fmtChf(segRev)}</strong></div>
        <div class="seg6-kpi-box" title="${esc(churnDef)} (${esc(segPeriod)})"><span>Churn Risk (${esc(segPeriod)})</span><strong style="color:${churnCol}">${churnPct.toFixed(1)}% (${churnCnt})</strong></div>
      </div>
      <div class="seg-rev-box" title="${esc(d.revenue_formula || "")}">
        <span>Revenue per Customer:</span> <strong>${fmtChfPrecise(revPerCust)} / customer</strong>
      </div>
      ${tierHtml}
      <div class="seg-campaign-callout">
        <span class="seg-campaign-badge">&#9733; Suggested Action</span>
        <div class="seg-campaign-title">${esc(actionTxt)}</div>
      </div>
      <div class="seg6-foot" style="justify-content:flex-end">
        <span style="display:inline-flex;gap:10px;align-items:center;flex-shrink:0">
          <span style="color:var(--accent);font-weight:700">Profile &rarr;</span>
          <button type="button" class="drill-link" data-lookup-seg="${seg}" title="Filter individual customers in Customer Lookup">Customers (${custCnt})</button>
        </span>
      </div>
    </div>`;
  }).join("");

  document.querySelectorAll("#seg6Grid .seg6-tile").forEach(tile => {
    const openProf = () => isRuleMode
      ? openRuleSegmentProfile(tile.dataset.seg6, { jumpToTab: true })
      : openSegmentProfile(tile.dataset.seg6, { jumpToTab: true });
    tile.onclick = openProf;
    tile.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openProf(); } };
  });
  document.querySelectorAll("#seg6Grid [data-lookup-seg]").forEach(btn => {
    btn.onclick = ev => {
      ev.stopPropagation();
      if (isRuleMode) {
        applyFilter({seg6:"", ruleSeg: btn.dataset.lookupSeg, pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false});
      } else {
        applyFilter({seg6: btn.dataset.lookupSeg, ruleSeg:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false});
      }
    };
  });
}

const CHANNEL_COLORS = {
  "In-Store POS": "#38bdf8",
  "Online & E-Commerce": "#2dd4bf",
  "TWINT & Mobile": "#c4b5fd",
  "Cross-Border & FX": "#fbbf24"
};

function renderSegmentBarChartSvg(categories, segColor) {
  if (!categories || !categories.length) {
    return `<div class="hint" style="padding:18px 0">No purchase category activity recorded for this segment.</div>`;
  }
  const rows = categories.slice(0, 6);
  const maxPct = Math.max(25, ...rows.map(r => Math.max(r.share_pct || 0, r.portfolio_share_pct || 0))) * 1.08;
  const W = 440, rowH = 34, padL = 148, padR = 68, padT = 8;
  const H = padT + rows.length * rowH + 8;
  const barMaxW = W - padL - padR;
  let svg = `<svg class="seg-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Spend by category bar chart">`;
  rows.forEach((r, idx) => {
    const y = padT + idx * rowH;
    const bw = Math.max(2, ((r.share_pct || 0) / maxPct) * barMaxW);
    const pw = ((r.portfolio_share_pct || 0) / maxPct) * barMaxW;
    const catTxt = r.category.length > 21 ? r.category.slice(0, 20) + "…" : r.category;
    svg += `<text x="${padL - 8}" y="${y + 15}" text-anchor="end" dominant-baseline="middle" fill="var(--text)" font-size="11.5" font-weight="600">${esc(catTxt)}</text>`;
    svg += `<rect x="${padL}" y="${y + 6}" width="${barMaxW}" height="16" rx="5" fill="var(--stat-bg)"/>`;
    svg += `<rect x="${padL}" y="${y + 6}" width="${bw.toFixed(1)}" height="16" rx="5" fill="${segColor}">
      <title>${esc(r.category)}: ${r.share_pct}% (${fmtChf(r.spend_chf)} · ${r.txn_count} txns · Portfolio avg ${r.portfolio_share_pct}%)</title>
    </rect>`;
    if (r.portfolio_share_pct > 0) {
      svg += `<line x1="${(padL + pw).toFixed(1)}" y1="${y + 3}" x2="${(padL + pw).toFixed(1)}" y2="${y + 25}" stroke="var(--text)" stroke-width="2">
        <title>Portfolio average: ${r.portfolio_share_pct}%</title>
      </line>`;
    }
    svg += `<text x="${padL + barMaxW + 6}" y="${y + 15}" text-anchor="start" dominant-baseline="middle" fill="var(--muted)" font-size="11" font-weight="700">${r.share_pct.toFixed(1)}%</text>`;
  });
  svg += `</svg>`;
  return svg;
}

function renderTokensUsedSectionHtml(list, totalTxns, tokensUsed) {
  let tokCnt = 0, cardCnt = 0, tokSpend = 0, cardSpend = 0, tokPct = 0, cardPct = 0;
  if (tokensUsed && typeof tokensUsed === "object") {
    tokCnt = Number(tokensUsed.token_used_count || 0);
    cardCnt = Number(tokensUsed.card_used_count || 0);
    tokSpend = Number(tokensUsed.token_used_spend_chf || 0);
    cardSpend = Number(tokensUsed.card_used_spend_chf || 0);
    tokPct = Number(tokensUsed.token_used_pct || 0);
    cardPct = Number(tokensUsed.card_used_pct || 0);
  } else {
    list.forEach(ch => {
      tokCnt += Number(ch.token_used_count || 0);
      cardCnt += Number(ch.card_used_count || 0);
      tokSpend += Number(ch.token_used_spend_chf || 0);
      cardSpend += Number(ch.card_used_spend_chf || 0);
    });
    const denom = tokCnt + cardCnt || Number(totalTxns || 0);
    tokPct = denom > 0 ? Number(((100 * tokCnt) / denom).toFixed(1)) : 0;
    cardPct = denom > 0 ? Number(Math.max(0, 100 - tokPct).toFixed(1)) : 0;
  }
  const tokCol = "#10b981";
  const cardCol = "#64748b";
  const channelChips = list
    .filter(ch => ch.channel === "In-Store POS" || ch.channel === "Online & E-Commerce" || Number(ch.token_used_count || 0) > 0)
    .map(ch => {
      const cTot = Number(ch.txn_count || 0);
      const cTok = Number(ch.token_used_count || 0);
      const cPct = Number(ch.token_used_pct || 0);
      return `<span class="tokens-used-chip" title="${esc(ch.channel)}: ${cTok.toLocaleString()} Token_used / ${(cTot - cTok).toLocaleString()} Card_used (${cTot.toLocaleString()} txns)">` +
        `${esc(ch.channel)}: <strong>${cPct.toFixed(1)}%</strong> Token_used (${cTok.toLocaleString()}/${cTot.toLocaleString()})` +
        `</span>`;
    })
    .join("");
  return `<div class="tokens-used-section" data-section="tokens-used">
    <div class="tokens-used-head">
      <span class="tokens-used-title">Tokens Used</span>
      <span class="tokens-used-rule" title="When wallet_id is present for a transaction then Token_used is true (Token_used); else Card_used">wallet_id &rarr; Token_used &middot; else Card_used</span>
    </div>
    <div class="tokens-used-bar" role="img" aria-label="Tokens Used: Token_used ${tokPct.toFixed(1)}%, Card_used ${cardPct.toFixed(1)}%">
      <span style="width:${tokPct.toFixed(1)}%;background:${tokCol}" title="Token_used: ${tokPct.toFixed(1)}% (${tokCnt.toLocaleString()} txns · ${fmtChf(tokSpend)})"></span>
      <span style="width:${cardPct.toFixed(1)}%;background:${cardCol}" title="Card_used: ${cardPct.toFixed(1)}% (${cardCnt.toLocaleString()} txns · ${fmtChf(cardSpend)})"></span>
    </div>
    <div style="font-size:11.5px">
      <div class="pie-leg-row" title="wallet_id present (${fmtChf(tokSpend)})">
        <span style="display:inline-flex;align-items:center;gap:6px"><span class="dot" style="background:${tokCol}"></span><strong>Token_used</strong> <span style="color:var(--muted)">(Wallet Token)</span></span>
        <span><span style="color:var(--muted)">${tokCnt.toLocaleString()} txns &middot;</span> <strong>${tokPct.toFixed(1)}%</strong></span>
      </div>
      <div class="pie-leg-row" title="wallet_id absent (${fmtChf(cardSpend)})">
        <span style="display:inline-flex;align-items:center;gap:6px"><span class="dot" style="background:${cardCol}"></span><strong>Card_used</strong> <span style="color:var(--muted)">(Card / Direct)</span></span>
        <span><span style="color:var(--muted)">${cardCnt.toLocaleString()} txns &middot;</span> <strong>${cardPct.toFixed(1)}%</strong></span>
      </div>
    </div>
    ${channelChips ? `<div class="tokens-used-channels">${channelChips}</div>` : ""}
  </div>`;
}

function renderNonTokenCustomersSectionHtml(tokensUsed) {
  const tu = (tokensUsed && typeof tokensUsed === "object") ? tokensUsed : {};
  const custTot = Number(tu.customer_count || 0);
  const nonTokCnt = Number(tu.non_token_customer_count || 0);
  const nonTokPct = Number(tu.non_token_customer_pct || 0);
  const tokCustCnt = Number(tu.token_customer_count || Math.max(0, custTot - nonTokCnt));
  const tokCustPct = Number(tu.token_customer_pct || (custTot > 0 ? Math.max(0, 100 - nonTokPct) : 0));
  const activeCardCnt = Number(tu.card_only_active_customer_count || 0);
  const noTxnCnt = Number(tu.no_txn_customer_count || 0);
  const list = Array.isArray(tu.non_token_customers) ? tu.non_token_customers : [];

  const renderCustRow = c => {
    const cTx = Number(c.card_used_txns || 0);
    const cSp = Number(c.card_used_spend_chf || 0);
    const statTxt = cTx > 0
      ? `${cTx.toLocaleString()} ${cTx === 1 ? "txn" : "txns"} &middot; ${fmtChf(cSp)}`
      : `0 purchase txns`;
    return `<button type="button" class="non-token-cust-item" data-non-token-cid="${esc(c.cid)}" title="Click to open Customer 360° drill-down for ${esc(c.name)} (${esc(c.cid)})">
      <span style="display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap">
        <strong>${esc(c.name || c.cid)}</strong>
        <span class="mono" style="color:var(--accent);font-size:10.5px">${esc(c.cid)}</span>
      </span>
      <span class="tokens-used-chip"><strong>Card_used</strong> &middot; ${statTxt}</span>
    </button>`;
  };

  let bodyHtml = "";
  if (custTot <= 0) {
    bodyHtml = `<div class="hint" style="font-size:11px">No customers assigned to this segment.</div>`;
  } else if (nonTokCnt <= 0) {
    bodyHtml = `<div class="hint" style="font-size:11px">0 of ${custTot.toLocaleString()} customers (0.0%) &mdash; every customer in this segment uses wallet/token (<strong>Token_used</strong>).</div>`;
  } else {
    const previewLimit = 6;
    const headItems = list.slice(0, previewLimit).map(renderCustRow).join("");
    const restItems = list.length > previewLimit ? list.slice(previewLimit).map(renderCustRow).join("") : "";
    const splitNote = (noTxnCnt > 0 && activeCardCnt > 0)
      ? `<div class="hint" style="font-size:10.5px;margin-bottom:4px">${activeCardCnt.toLocaleString()} w/ Card_used purchases &middot; ${noTxnCnt.toLocaleString()} w/ 0 purchase txns &middot; ${tokCustCnt.toLocaleString()} (${tokCustPct.toFixed(1)}%) use Wallet/Token</div>`
      : `<div class="hint" style="font-size:10.5px;margin-bottom:4px">Token flag: <strong>Card_used</strong> (0 Token_used txns) &middot; ${tokCustCnt.toLocaleString()} (${tokCustPct.toFixed(1)}%) use Wallet/Token</div>`;
    const moreBtn = restItems
      ? `<button type="button" class="btn-outline" data-toggle-non-token-more="1" style="padding:2px 8px;font-size:10.5px">Show all ${list.length.toLocaleString()} customers</button>`
      : `<span></span>`;
    bodyHtml = `${splitNote}
      <div class="non-token-cust-list">${headItems}</div>
      ${restItems ? `<div class="non-token-cust-list" data-non-token-more-list="1" hidden style="margin-top:5px">${restItems}</div>` : ""}
      <div class="non-token-actions">
        ${moreBtn}
        <button type="button" class="drill-link" data-filter-non-token="1" style="font-size:11px">Filter ${nonTokCnt.toLocaleString()} non-token ${nonTokCnt === 1 ? "customer" : "customers"} in Lookup &rarr;</button>
      </div>`;
  }

  return `<div class="non-token-customers-section" data-section="non-token-customers">
    <div class="tokens-used-head" style="margin-bottom:4px">
      <span class="tokens-used-title">Customers Not Using Wallet / Token</span>
      <span class="tokens-used-rule"><strong>${nonTokCnt.toLocaleString()}</strong> / ${custTot.toLocaleString()} customers (<strong>${nonTokPct.toFixed(1)}%</strong>)</span>
    </div>
    ${bodyHtml}
  </div>`;
}

function bindPieNonTokenHandlers(pieEl, segOpts = {}) {
  if (!pieEl) return;
  pieEl.querySelectorAll("[data-non-token-cid]").forEach(btn => {
    btn.onclick = () => {
      const cid = btn.dataset.nonTokenCid;
      if (cid) openCustomerDrilldown(cid, null, { jumpToCustomers: true });
    };
  });
  const moreBtn = pieEl.querySelector("[data-toggle-non-token-more]");
  const moreList = pieEl.querySelector("[data-non-token-more-list]");
  if (moreBtn && moreList) {
    const totalShown = pieEl.querySelectorAll("[data-non-token-cid]").length;
    moreBtn.onclick = () => {
      moreList.hidden = !moreList.hidden;
      moreBtn.textContent = moreList.hidden
        ? `Show all ${totalShown.toLocaleString()} customers`
        : "Show top 6";
    };
  }
  const filtBtn = pieEl.querySelector("[data-filter-non-token]");
  if (filtBtn) {
    filtBtn.onclick = () => applyFilter({
      seg6: segOpts.seg6 || "",
      ruleSeg: segOpts.ruleSeg || "",
      tokenFlag: "CARD_ONLY",
      pay: "",
      sp: "",
      tr: "",
      fp: "",
      out: false,
      watch: false,
      hidden: false,
    });
  }
}

function renderSegmentPieChartHtml(channels, totalTxns, tokensUsed) {
  const list = channels || [];
  if (!totalTxns || !list.some(c => c.share_pct > 0)) {
    return `<div class="hint" style="padding:18px 0">No channel transactions recorded for this segment.</div>` +
      renderTokensUsedSectionHtml(list, 0, tokensUsed) +
      renderNonTokenCustomersSectionHtml(tokensUsed);
  }
  const cx = 74, cy = 74, r = 60, innerR = 28;
  let angle = -Math.PI / 2;
  let slices = "";
  const active = list.filter(c => c.share_pct > 0);
  if (active.length === 1) {
    const only = active[0];
    const col = CHANNEL_COLORS[only.channel] || "#38bdf8";
    const tInfo = typeof only.token_used_count === "number" ? ` · Token_used ${only.token_used_count} / Card_used ${only.card_used_count || 0}` : "";
    slices += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}"><title>${esc(only.channel)}: ${only.share_pct}% (${only.txn_count} txns${tInfo})</title></circle>`;
  } else {
    active.forEach(ch => {
      const frac = Math.max(0, Math.min(1, ch.share_pct / 100));
      const sweep = frac * Math.PI * 2;
      const x1 = cx + r * Math.cos(angle);
      const y1 = cy + r * Math.sin(angle);
      const nextAngle = angle + sweep;
      const x2 = cx + r * Math.cos(nextAngle);
      const y2 = cy + r * Math.sin(nextAngle);
      const largeArc = sweep > Math.PI ? 1 : 0;
      const col = CHANNEL_COLORS[ch.channel] || "#94a3b8";
      const tInfo = typeof ch.token_used_count === "number"
        ? ` · Token_used ${ch.token_used_count.toLocaleString()} (${(ch.token_used_pct || 0).toFixed(1)}%) / Card_used ${(ch.card_used_count || 0).toLocaleString()}`
        : "";
      slices += `<path d="M${cx},${cy} L${x1.toFixed(2)},${y1.toFixed(2)} A${r},${r} 0 ${largeArc},1 ${x2.toFixed(2)},${y2.toFixed(2)} Z" fill="${col}" stroke="var(--surface2)" stroke-width="1.5">
        <title>${esc(ch.channel)}: ${ch.share_pct}% (${ch.txn_count.toLocaleString()} txns · ${fmtChf(ch.spend_chf)}${tInfo})</title>
      </path>`;
      angle = nextAngle;
    });
  }
  slices += `<circle cx="${cx}" cy="${cy}" r="${innerR}" fill="var(--surface2)"/>`;
  slices += `<text x="${cx}" y="${cy - 3}" text-anchor="middle" dominant-baseline="middle" fill="var(--text)" font-size="11" font-weight="800">${totalTxns.toLocaleString()}</text>`;
  slices += `<text x="${cx}" y="${cy + 10}" text-anchor="middle" dominant-baseline="middle" fill="var(--muted)" font-size="9">txns</text>`;
  const svg = `<svg width="148" height="148" viewBox="0 0 148 148" role="img" aria-label="Preferred channels pie chart" style="flex-shrink:0">${slices}</svg>`;
  const legend = `<div class="pie-legend">${list.map(ch => {
    const col = CHANNEL_COLORS[ch.channel] || "#94a3b8";
    return `<div class="pie-leg-row">
      <span style="display:inline-flex;align-items:center;gap:6px"><span class="dot" style="background:${col}"></span>${esc(ch.channel)}</span>
      <strong>${ch.share_pct.toFixed(1)}%</strong>
    </div>`;
  }).join("")}</div>`;
  return `<div class="pie-layout">${svg}${legend}</div>` +
    renderTokensUsedSectionHtml(list, totalTxns, tokensUsed) +
    renderNonTokenCustomersSectionHtml(tokensUsed);
}

function renderSegmentLineChartSvg(trend, segColor) {
  const pts = trend || [];
  if (!pts.length) {
    return `<div class="hint" style="padding:18px 0">No monthly timeline available for this dataset.</div>`;
  }
  const W = 440, H = 168, padL = 52, padR = 16, padT = 16, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxY = Math.max(10, ...pts.map(p => Math.max(p.avg_spend_chf || 0, p.portfolio_avg_spend_chf || 0))) * 1.14;
  const xAt = i => padL + (pts.length <= 1 ? plotW / 2 : (i / (pts.length - 1)) * plotW);
  const yAt = v => padT + plotH - (Math.max(0, v) / maxY) * plotH;

  let svg = `<svg class="seg-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Monthly spend trend line chart">`;
  [0, 0.5, 1].forEach(f => {
    const y = padT + plotH * (1 - f);
    const val = Math.round(maxY * f);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--grid-line)" stroke-dasharray="${f === 0 ? "" : "3,3"}"/>`;
    svg += `<text x="${padL - 6}" y="${y.toFixed(1)}" text-anchor="end" dominant-baseline="middle" fill="var(--muted)" font-size="10">${val.toLocaleString("en-CH")}</text>`;
  });

  const portPts = pts.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.portfolio_avg_spend_chf || 0).toFixed(1)}`).join(" ");
  const segCoords = pts.map((p, i) => [xAt(i), yAt(p.avg_spend_chf || 0)]);
  const segPts = segCoords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  if (segCoords.length >= 2) {
    const areaD = `M${segCoords[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} ` +
      segCoords.map(([x, y]) => `L${x.toFixed(1)},${y.toFixed(1)}`).join(" ") +
      ` L${segCoords[segCoords.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
    svg += `<path d="${areaD}" fill="${segColor}" opacity="0.14"/>`;
  }
  svg += `<polyline fill="none" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="4,3" points="${portPts}"/>`;
  svg += `<polyline fill="none" stroke="${segColor}" stroke-width="2.5" points="${segPts}"/>`;

  const stepLbl = Math.max(1, Math.ceil(pts.length / 6));
  pts.forEach((p, i) => {
    const [x, y] = segCoords[i];
    svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.8" fill="${segColor}" stroke="var(--surface2)" stroke-width="1.3">
      <title>${esc(p.month)}: Avg ${fmtChf(p.avg_spend_chf)}/mo · ${(p.avg_txns || 0).toFixed(1)} txns/mo · Portfolio avg ${fmtChf(p.portfolio_avg_spend_chf)}/mo</title>
    </circle>`;
    if (i % stepLbl === 0 || i === pts.length - 1) {
      svg += `<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10">${esc(p.month.slice(2))}</text>`;
    }
  });
  svg += `</svg>`;
  return svg;
}

function renderSegmentComparison(ds) {
  const order = DATA.axes.customer_segment || [];
  const details = ds.segment_details || {};
  if (comparedSegments.size === 0) {
    order.forEach(s => comparedSegments.add(s));
  }
  const chipsEl = document.getElementById("segCompareChips");
  if (chipsEl) {
    chipsEl.innerHTML = `<span style="font-size:11.5px;color:var(--muted);font-weight:600">Segments shown:</span>` +
      order.map(seg => {
        const on = comparedSegments.has(seg);
        return `<button type="button" class="cmp-chip ${on ? "on" : ""}" data-cmp-seg="${seg}">
          ${segIcon(seg, 14, colOf(seg))}${esc(lbl(seg))}
        </button>`;
      }).join("");
    chipsEl.querySelectorAll("[data-cmp-seg]").forEach(btn => {
      btn.onclick = () => {
        const s = btn.dataset.cmpSeg;
        if (comparedSegments.has(s)) {
          if (comparedSegments.size > 1) comparedSegments.delete(s);
        } else {
          comparedSegments.add(s);
        }
        renderSegmentComparison(ds);
      };
    });
  }

  const cols = order.filter(s => comparedSegments.has(s));
  const tbl = document.getElementById("segmentCompareTable");
  if (!tbl) return;

  const metricRows = [
    ["Customers (Primary Segment)", s => `<strong>${(details[s]?.customer_count || 0).toLocaleString()}</strong> <span style="color:var(--muted)">(${(details[s]?.customer_share_pct || 0).toFixed(1)}%)</span>`],
    ["Segment Revenue & Rev / Customer", s => `<strong>${fmtChf(details[s]?.segment_revenue_chf || 0)}</strong> · <strong>${fmtChfPrecise(details[s]?.revenue_per_customer_chf || 0)}/cust</strong> <span style="color:var(--muted)">(${esc(details[s]?.currency || "CHF")} · ${esc(details[s]?.reporting_period || "")})</span>`],
    ["Churn Risk (% of Customers)", s => `<strong>${(details[s]?.churn_risk_pct || 0).toFixed(1)}%</strong> <span style="color:var(--muted)">(${(details[s]?.churn_risk_customers || 0).toLocaleString()} customers)</span>`],
    ["Total Spend (Period)", s => `<strong>${fmtChf(details[s]?.total_spend_chf || 0)}</strong>`],
    ["Avg Monthly Spend / Customer", s => `<strong>${fmtChf(details[s]?.avg_monthly_spend_chf || 0)}/mo</strong>`],
    ["Purchase Frequency", s => `${(details[s]?.avg_monthly_txns || 0).toFixed(1)} txns/mo <span style="color:var(--muted)">(${(details[s]?.total_txns || 0).toLocaleString()} total)</span>`],
    ["Recency (Median Days)", s => `${(details[s]?.median_recency_days || 0).toFixed(0)} days`],
    ["Active Months & Digital Share", s => `${(details[s]?.active_cycle_pct || 0).toFixed(0)}% active · ${(details[s]?.digital_engagement_pct || 0).toFixed(0)}% digital`],
    ["Preferred Channel", s => esc(details[s]?.preferred_channel || "—")],
    ["Tokens Used (Token_used / Card_used)", s => `<strong>${Number(details[s]?.token_used_pct || 0).toFixed(1)}%</strong> Token_used · <span style="color:var(--muted)">${Number(details[s]?.card_used_pct || 0).toFixed(1)}% Card_used</span>`],
    ["Customers Not Using Wallet / Token", s => `<strong>${Number(details[s]?.non_token_customer_count || 0).toLocaleString()}</strong> / ${Number(details[s]?.customer_count || 0).toLocaleString()} <span style="color:var(--muted)">(${Number(details[s]?.non_token_customer_pct || 0).toFixed(1)}% Card_used only)</span>`],
    ["Top Spend Category", s => esc(details[s]?.top_category || "—")],
    ["Card Mix (Classic/Gold/Platinum)", s => (details[s]?.card_tier_breakdown || []).map(t => `${esc(t.tier)} ${Number(t.share_pct || 0).toFixed(0)}%`).join(" · ") || "—"],
    ["Repayment & Limit Used", s => `${(details[s]?.full_pay_pct || 0).toFixed(0)}% full-pay · ${(details[s]?.avg_utilization_pct || 0).toFixed(0)}% used`],
    ["Risk", s => {
      const ins = details[s]?.ai_insights || {};
      const col = ins.risk_level === "high_risk" ? "var(--danger)" : (ins.risk_level === "watch" ? "var(--warn)" : "var(--muted)");
      const wt = ins.risk_level === "opportunity" ? "500" : "700";
      return `<span style="color:${col};font-weight:${wt}">${esc(ins.risk || ins.risk_or_opportunity || "—")}</span>`;
    }],
    ["Opportunity", s => {
      const ins = details[s]?.ai_insights || {};
      const col = ins.risk_level === "opportunity" ? "var(--ok)" : "var(--text)";
      const wt = ins.risk_level === "opportunity" ? "700" : "500";
      return `<span style="color:${col};font-weight:${wt}">${esc(ins.opportunity || "—")}</span>`;
    }],
    ["Suggested Campaign / Offer", s => esc(details[s]?.ai_insights?.campaign_offer || "—")],
    ["Retention / Upsell Strategy", s => esc(details[s]?.ai_insights?.retention_upsell_strategy || "—")]
  ];

  let html = `<thead><tr><th style="min-width:190px">Metric</th>` +
    cols.map(s => `<th style="min-width:175px">
      <button type="button" class="drill-link" data-open-seg-prof="${s}" style="text-decoration:none;display:inline-flex;align-items:center;gap:6px">
        ${segIcon(s, 15, colOf(s))}${esc(lbl(s))}
      </button>
    </th>`).join("") + `</tr></thead><tbody>`;
  metricRows.forEach(([rName, fn]) => {
    html += `<tr><td style="font-weight:700;color:var(--muted)">${rName}</td>` +
      cols.map(s => `<td style="vertical-align:top;line-height:1.4">${fn(s)}</td>`).join("") +
      `</tr>`;
  });
  html += `</tbody>`;
  tbl.innerHTML = html;
  tbl.querySelectorAll("[data-open-seg-prof]").forEach(btn => {
    btn.onclick = () => openSegmentProfile(btn.dataset.openSegProf, { jumpToTab: true });
  });
}

function renderSegmentProfilesTab(ds) {
  const order = DATA.axes.customer_segment || [];
  const details = ds.segment_details || {};
  if (!order.includes(activeSegmentProfile)) {
    activeSegmentProfile = order[0] || "HIGH_VALUE_HIGH_ENGAGEMENT";
  }

  const pickerEl = document.getElementById("segProfilePicker");
  if (pickerEl) {
    pickerEl.innerHTML = order.map(seg => {
      const d = details[seg] || {};
      const c = colOf(seg);
      const isAct = seg === activeSegmentProfile;
      return `<button type="button" class="seg-pick-btn ${isAct ? "active" : ""}" data-pick-seg="${seg}" style="border-left-color:${c}" title="${esc(d.definition || DATA.descriptions[seg] || "")}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px">
          <strong style="font-size:12.5px;display:inline-flex;align-items:center;gap:6px">${segIcon(seg, 16, c)}${esc(lbl(seg))}</strong>
          ${d.is_focus ? '<span class="focus-pill">Focus</span>' : ""}
        </div>
        <div style="font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums">
          <strong>${(d.customer_count || 0).toLocaleString()}</strong> customers (${(d.customer_share_pct || 0).toFixed(1)}%) · ${fmtChf(d.avg_monthly_spend_chf || 0)}/mo · ${(d.avg_monthly_txns || 0).toFixed(1)} txns/mo
        </div>
      </button>`;
    }).join("");
    pickerEl.querySelectorAll("[data-pick-seg]").forEach(btn => {
      btn.onclick = () => openSegmentProfile(btn.dataset.pickSeg, { jumpToTab: false });
    });
  }

  const d = details[activeSegmentProfile] || {};
  const segCol = colOf(activeSegmentProfile);
  const ins = d.ai_insights || {};
  const riskCol = ins.risk_level === "high_risk" ? "var(--danger)" : (ins.risk_level === "watch" ? "var(--warn)" : "var(--ok)");

  const headEl = document.getElementById("segDetailHeader");
  if (headEl) {
    headEl.innerHTML = `
      <div>
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:4px">
          ${segIcon(activeSegmentProfile, 19, segCol, true)}
          <h2 style="margin:0;font-size:19px">${esc(d.label || lbl(activeSegmentProfile))}</h2>
          ${d.is_focus ? '<span class="focus-pill">Initial Focus Segment</span>' : ""}
          <span class="pill" style="background:${segCol}22;color:${segCol};border:1px solid ${segCol}55">${(d.customer_count || 0).toLocaleString()} Customers (${(d.customer_share_pct || 0).toFixed(1)}%)</span>
        </div>
        <div class="hint" style="font-size:13px">${esc(d.definition || DATA.descriptions[activeSegmentProfile] || "")}</div>
      </div>
      <button class="btn-outline" id="segProfileJumpBtn" type="button">Inspect ${(d.customer_count || 0).toLocaleString()} Customers in Lookup &rarr;</button>`;
    const jb = document.getElementById("segProfileJumpBtn");
    if (jb) {
      jb.onclick = () => applyFilter({seg6: activeSegmentProfile, pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false});
    }
  }

  const metricsEl = document.getElementById("segDetailMetrics");
  if (metricsEl) {
    const tierMixTxt = (d.card_tier_breakdown || []).map(t => `${t.tier} ${Number(t.share_pct || 0).toFixed(0)}%`).join(" · ") || "Classic 100%";
    metricsEl.innerHTML = `
      <div class="seg-metric-card">
        <span>Customers &amp; Churn Risk (${esc(d.reporting_period || "")})</span>
        <strong>${(d.customer_count || 0).toLocaleString()} (${(d.customer_share_pct || 0).toFixed(1)}%)</strong>
        <small>Churn risk: <strong>${(d.churn_risk_pct || 0).toFixed(1)}%</strong> (${(d.churn_risk_customers || 0)} cust) · ${esc(d.churn_risk_definition || "")}</small>
      </div>
      <div class="seg-metric-card" title="${esc(d.revenue_formula || "")}">
        <span>Segment Revenue (${esc(d.currency || "CHF")} · ${esc(d.reporting_period || "")})</span>
        <strong>${fmtChf(d.segment_revenue_chf || 0)}</strong>
        <small>${fmtChfPrecise(d.revenue_per_customer_chf || 0)}/customer (segment revenue ÷ ${(d.customer_count || 0).toLocaleString()} customers)</small>
      </div>
      <div class="seg-metric-card">
        <span>Total &amp; Average Spend</span>
        <strong>${fmtChf(d.avg_monthly_spend_chf || 0)}/mo</strong>
        <small>Total: ${fmtChf(d.total_spend_chf || 0)} · Avg ticket ${fmtChf(d.avg_ticket_chf || 0)}</small>
      </div>
      <div class="seg-metric-card">
        <span>Frequency &amp; Recency</span>
        <strong>${(d.avg_monthly_txns || 0).toFixed(1)} txns/mo</strong>
        <small>Median recency ${(d.median_recency_days || 0).toFixed(0)}d · ${(d.active_cycle_pct || 0).toFixed(0)}% active months</small>
      </div>
      <div class="seg-metric-card">
        <span>Preferred Channel &amp; Category</span>
        <strong style="font-size:15px">${esc(d.preferred_channel || "—")}</strong>
        <small>${esc(d.top_category || "—")} · ${(d.digital_engagement_pct || 0).toFixed(0)}% digital</small>
      </div>
      <div class="seg-metric-card">
        <span>Card Breakdown (Cross-Sell / Upsell)</span>
        <strong style="font-size:13.5px">${esc(tierMixTxt)}</strong>
        <small>3-tier card mix across segment customers</small>
      </div>`;
  }

  const aiEl = document.getElementById("segmentAiPanel");
  if (aiEl) {
    aiEl.style.borderLeftColor = segCol;
    aiEl.innerHTML = `
      <div class="seg-ai-eyebrow">Concise AI Behavioral Insight &amp; Recommended Actions</div>
      <p class="seg-ai-narrative">${esc(d.narrative_summary || "")}</p>
      <div class="seg-campaign-callout" style="margin-bottom:10px">
        <span class="seg-campaign-badge">&#9733; Suggested Campaign or Offer</span>
        <div class="seg-campaign-title">${esc(ins.campaign_offer || "")}</div>
      </div>
      <div class="seg-ai-cards">
        <div class="seg-ai-card">
          <div class="ai-lbl">Risk</div>
          <div class="ai-txt" style="color:${ins.risk_level === "opportunity" ? "var(--muted)" : riskCol}">${esc(ins.risk || ins.risk_or_opportunity || "")}</div>
        </div>
        <div class="seg-ai-card">
          <div class="ai-lbl">Opportunity</div>
          <div class="ai-txt" style="color:${ins.risk_level === "opportunity" ? "var(--ok)" : "var(--text)"}">${esc(ins.opportunity || "")}</div>
        </div>
        <div class="seg-ai-card">
          <div class="ai-lbl">Retention / Upsell Strategy</div>
          <div class="ai-txt">${esc(ins.retention_upsell_strategy || "")}</div>
        </div>
      </div>`;
  }

  const barEl = document.getElementById("segCategoryBarChart");
  if (barEl) barEl.innerHTML = renderSegmentBarChartSvg(d.categories || [], segCol);
  const pieEl = document.getElementById("segChannelPieChart");
  if (pieEl) {
    pieEl.innerHTML = renderSegmentPieChartHtml(d.channels || [], d.total_txns || 0, d.tokens_used);
    bindPieNonTokenHandlers(pieEl, { seg6: activeSegmentProfile, ruleSeg: "" });
  }
  const lineEl = document.getElementById("segTrendLineChart");
  if (lineEl) lineEl.innerHTML = renderSegmentLineChartSvg(d.monthly_trend || [], segCol);

  renderSegmentComparison(ds);

  const defEl = document.getElementById("segmentDefinitionsGrid");
  if (defEl) {
    defEl.innerHTML = order.map(seg => {
      const sd = details[seg] || {};
      const c = colOf(seg);
      return `<div class="def-item" style="border-left-color:${c}">
        <strong>${segIcon(seg, 16, c)}${esc(lbl(seg))} ${sd.is_focus ? '<span class="focus-pill">Focus</span>' : ""}</strong>
        <div style="margin-bottom:4px">${esc(DATA.descriptions[seg] || "")}</div>
        <div style="color:var(--muted);font-size:11px"><strong>Signals:</strong> ${esc((DATA.segmentSignals && DATA.segmentSignals[seg]) || sd.signals || "")}</div>
      </div>`;
    }).join("");
  }
}

function renderRuleSegmentComparison(ds) {
  const order = DATA.ruleSegments || [];
  const details = ds.rule_segment_details || {};
  if (comparedRuleSegments.size === 0) {
    order.forEach(s => comparedRuleSegments.add(s));
  }
  const chipsEl = document.getElementById("ruleSegCompareChips");
  if (chipsEl) {
    chipsEl.innerHTML = `<span style="font-size:11.5px;color:var(--muted);font-weight:600">Rule segments shown:</span>` +
      order.map(seg => {
        const on = comparedRuleSegments.has(seg);
        return `<button type="button" class="cmp-chip ${on ? "on" : ""}" data-cmp-rseg="${seg}">
          ${segIcon(seg, 14, colOf(seg))}${esc(lbl(seg))}
        </button>`;
      }).join("");
    chipsEl.querySelectorAll("[data-cmp-rseg]").forEach(btn => {
      btn.onclick = () => {
        const s = btn.dataset.cmpRseg;
        if (comparedRuleSegments.has(s)) {
          if (comparedRuleSegments.size > 1) comparedRuleSegments.delete(s);
        } else {
          comparedRuleSegments.add(s);
        }
        renderRuleSegmentComparison(ds);
      };
    });
  }

  const cols = order.filter(s => comparedRuleSegments.has(s));
  const tbl = document.getElementById("ruleSegmentCompareTable");
  if (!tbl) return;

  const fmtTrend = v => `${v >= 0 ? "+" : ""}${Number(v || 0).toFixed(1)}%`;
  const metricRows = [
    ["Priority & Rule Order", s => `<span class="focus-pill">Priority #${details[s]?.priority_rank || "—"}</span>`],
    ["Customers (Primary Segment)", s => `<strong>${(details[s]?.customer_count || 0).toLocaleString()}</strong> <span style="color:var(--muted)">(${(details[s]?.customer_share_pct || 0).toFixed(1)}%)</span>`],
    ["Total Spend (Period)", s => `<strong>${fmtChf(details[s]?.total_spend_chf || 0)}</strong>`],
    ["Avg 12m Spend (total_spend_12m)", s => `<strong>${fmtChf(details[s]?.avg_spend_12m_chf || 0)}</strong> <span style="color:var(--muted)">(med ${fmtChf(details[s]?.median_spend_12m_chf || 0)})</span>`],
    ["Avg Monthly Spend / Customer", s => `<strong>${fmtChf(details[s]?.avg_monthly_spend_chf || 0)}/mo</strong>`],
    ["6m Txns (txn_count_6m)", s => `<strong>${(details[s]?.avg_txn_count_6m || 0).toFixed(1)}</strong> txns <span style="color:var(--muted)">(${(details[s]?.avg_monthly_txns || 0).toFixed(1)}/mo)</span>`],
    ["Recency (days_since_last_txn)", s => `${(details[s]?.median_recency_days || 0).toFixed(0)} days <span style="color:var(--muted)">(avg ${(details[s]?.avg_recency_days || 0).toFixed(1)}d)</span>`],
    ["Travel Share (travel_spend_share)", s => `${(details[s]?.avg_travel_spend_share_pct || 0).toFixed(1)}%`],
    ["Revolving History (payment_history)", s => `${(details[s]?.avg_revolver_months_24m || 0).toFixed(1)} / 24m <span style="color:var(--muted)">(${(details[s]?.revolver_customer_pct || 0).toFixed(0)}% M / 1–9)</span>`],
    ["Spend Trend vs Prior (spend_trend)", s => fmtTrend(details[s]?.median_spend_trend_pct || 0)],
    ["Active Months & Digital Share", s => `${(details[s]?.active_cycle_pct || 0).toFixed(0)}% active · ${(details[s]?.digital_engagement_pct || 0).toFixed(0)}% digital`],
    ["Preferred Channel", s => esc(details[s]?.preferred_channel || "—")],
    ["Tokens Used (Token_used / Card_used)", s => `<strong>${Number(details[s]?.token_used_pct || 0).toFixed(1)}%</strong> Token_used · <span style="color:var(--muted)">${Number(details[s]?.card_used_pct || 0).toFixed(1)}% Card_used</span>`],
    ["Customers Not Using Wallet / Token", s => `<strong>${Number(details[s]?.non_token_customer_count || 0).toLocaleString()}</strong> / ${Number(details[s]?.customer_count || 0).toLocaleString()} <span style="color:var(--muted)">(${Number(details[s]?.non_token_customer_pct || 0).toFixed(1)}% Card_used only)</span>`],
    ["Top Product / Spend Category", s => esc(details[s]?.top_category || "—")],
    ["Risk", s => {
      const ins = details[s]?.ai_insights || {};
      const col = ins.risk_level === "high_risk" ? "var(--danger)" : (ins.risk_level === "watch" ? "var(--warn)" : "var(--muted)");
      const wt = ins.risk_level === "opportunity" ? "500" : "700";
      return `<span style="color:${col};font-weight:${wt}">${esc(ins.risk || ins.risk_or_opportunity || "—")}</span>`;
    }],
    ["Opportunity", s => {
      const ins = details[s]?.ai_insights || {};
      const col = ins.risk_level === "opportunity" ? "var(--ok)" : "var(--text)";
      const wt = ins.risk_level === "opportunity" ? "700" : "500";
      return `<span style="color:${col};font-weight:${wt}">${esc(ins.opportunity || "—")}</span>`;
    }],
    ["Suggested Campaign / Offer", s => esc(details[s]?.ai_insights?.campaign_offer || "—")],
    ["Retention / Upsell Strategy", s => esc(details[s]?.ai_insights?.retention_upsell_strategy || "—")]
  ];

  let html = `<thead><tr><th style="min-width:210px">Metric / Rule Variable</th>` +
    cols.map(s => `<th style="min-width:175px">
      <button type="button" class="drill-link" data-open-rseg-prof="${s}" style="text-decoration:none;display:inline-flex;align-items:center;gap:6px">
        ${segIcon(s, 15, colOf(s))}${esc(lbl(s))}
      </button>
    </th>`).join("") + `</tr></thead><tbody>`;
  metricRows.forEach(([rName, fn]) => {
    html += `<tr><td style="font-weight:700;color:var(--muted)">${rName}</td>` +
      cols.map(s => `<td style="vertical-align:top;line-height:1.4">${fn(s)}</td>`).join("") +
      `</tr>`;
  });
  html += `</tbody>`;
  tbl.innerHTML = html;
  tbl.querySelectorAll("[data-open-rseg-prof]").forEach(btn => {
    btn.onclick = () => openRuleSegmentProfile(btn.dataset.openRsegProf, { jumpToTab: true });
  });
}

function renderRuleSegmentsTab(ds) {
  const order = DATA.ruleSegments || [];
  const details = ds.rule_segment_details || {};
  if (!order.includes(activeRuleSegmentProfile)) {
    activeRuleSegmentProfile = order[0] || "HIGH_VALUE_HIGH_ENGAGEMENT";
  }

  const pickerEl = document.getElementById("ruleSegProfilePicker");
  if (pickerEl) {
    pickerEl.innerHTML = order.map(seg => {
      const d = details[seg] || {};
      const c = colOf(seg);
      const isAct = seg === activeRuleSegmentProfile;
      const tip = `${d.definition || ""} · ${d.rule_formula || ""}`;
      return `<button type="button" class="seg-pick-btn ${isAct ? "active" : ""}" data-pick-rseg="${seg}" style="border-left-color:${c}" title="${esc(tip)}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px">
          <strong style="font-size:12.5px;display:inline-flex;align-items:center;gap:6px">${segIcon(seg, 16, c)}${esc(lbl(seg))}</strong>
          <span class="focus-pill">P${d.priority_rank || ""}</span>
        </div>
        <div style="font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums">
          <strong>${(d.customer_count || 0).toLocaleString()}</strong> customers (${(d.customer_share_pct || 0).toFixed(1)}%) · Total ${fmtChf(d.total_spend_chf || 0)}
        </div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;font-variant-numeric:tabular-nums">
          Avg ${fmtChf(d.avg_monthly_spend_chf || 0)}/mo · ${(d.avg_txn_count_6m || 0).toFixed(1)} txns (6m) · ${(d.active_cycle_pct || 0).toFixed(0)}% active
        </div>
      </button>`;
    }).join("");
    pickerEl.querySelectorAll("[data-pick-rseg]").forEach(btn => {
      btn.onclick = () => openRuleSegmentProfile(btn.dataset.pickRseg, { jumpToTab: false });
    });
  }

  const d = details[activeRuleSegmentProfile] || {};
  const segCol = colOf(activeRuleSegmentProfile);
  const ins = d.ai_insights || {};
  const riskCol = ins.risk_level === "high_risk" ? "var(--danger)" : (ins.risk_level === "watch" ? "var(--warn)" : "var(--ok)");

  const headEl = document.getElementById("ruleSegDetailHeader");
  if (headEl) {
    headEl.innerHTML = `
      <div>
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:4px">
          ${segIcon(activeRuleSegmentProfile, 19, segCol, true)}
          <h2 style="margin:0;font-size:19px">${esc(d.label || lbl(activeRuleSegmentProfile))}</h2>
          <span class="focus-pill">Priority #${d.priority_rank || 1}</span>
          ${d.is_focus ? '<span class="focus-pill">Focus Segment</span>' : ""}
          <span class="pill" style="background:${segCol}22;color:${segCol};border:1px solid ${segCol}55">${(d.customer_count || 0).toLocaleString()} Customers (${(d.customer_share_pct || 0).toFixed(1)}%)</span>
        </div>
        <div class="hint" style="font-size:13px;margin-bottom:4px">${esc(d.definition || "")}</div>
        <div style="font-size:11.5px;color:var(--accent);font-weight:700"><code>${esc(d.rule_formula || "")}</code></div>
      </div>
      <button class="btn-outline" id="ruleSegProfileJumpBtn" type="button">Inspect ${(d.customer_count || 0).toLocaleString()} Customers in Lookup &rarr;</button>`;
    const jb = document.getElementById("ruleSegProfileJumpBtn");
    if (jb) {
      jb.onclick = () => applyFilter({seg6:"", ruleSeg: activeRuleSegmentProfile, pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false});
    }
  }

  const metricsEl = document.getElementById("ruleSegDetailMetrics");
  if (metricsEl) {
    const prodListTxt = (d.card_products || []).slice(0, 2).map(p => `${p.product} (${p.share_pct.toFixed(0)}%)`).join(", ") || "Classic";
    const trPct = Number(d.median_spend_trend_pct || 0);
    const trStr = `${trPct >= 0 ? "+" : ""}${trPct.toFixed(1)}%`;
    metricsEl.innerHTML = `
      <div class="seg-metric-card">
        <span>Customers &amp; Total Spend</span>
        <strong>${(d.customer_count || 0).toLocaleString()} (${(d.customer_share_pct || 0).toFixed(1)}%)</strong>
        <small>Total: ${fmtChf(d.total_spend_chf || 0)} · Avg ${fmtChf(d.avg_monthly_spend_chf || 0)}/mo</small>
      </div>
      <div class="seg-metric-card">
        <span>12m Spend (total_spend_12m)</span>
        <strong>${fmtChf(d.avg_spend_12m_chf || 0)}</strong>
        <small>Median 12m: ${fmtChf(d.median_spend_12m_chf || 0)} · Ticket ${fmtChf(d.avg_ticket_chf || 0)}</small>
      </div>
      <div class="seg-metric-card">
        <span>6m Frequency (txn_count_6m)</span>
        <strong>${(d.avg_txn_count_6m || 0).toFixed(1)} txns</strong>
        <small>${(d.avg_monthly_txns || 0).toFixed(1)} txns/mo · ${(d.active_cycle_pct || 0).toFixed(0)}% active months</small>
      </div>
      <div class="seg-metric-card">
        <span>Recency (days_since_last_txn)</span>
        <strong>${(d.median_recency_days || 0).toFixed(0)} days</strong>
        <small>Mean recency: ${(d.avg_recency_days || 0).toFixed(1)} days since last swipe</small>
      </div>
      <div class="seg-metric-card">
        <span>Travel Share &amp; Spend Trend</span>
        <strong>${(d.avg_travel_spend_share_pct || 0).toFixed(1)}% travel</strong>
        <small>Spend trend vs prior: ${trStr}</small>
      </div>
      <div class="seg-metric-card">
        <span>Channel &amp; Top Category</span>
        <strong style="font-size:15px">${esc(d.preferred_channel || "—")}</strong>
        <small>${esc(d.top_category || "—")} · ${esc(prodListTxt)}</small>
      </div>`;
  }

  const aiEl = document.getElementById("ruleSegmentAiPanel");
  if (aiEl) {
    aiEl.style.borderLeftColor = segCol;
    aiEl.innerHTML = `
      <div class="seg-ai-eyebrow">Concise AI Behavioral Insight &amp; Recommended Actions</div>
      <p class="seg-ai-narrative">${esc(d.narrative_summary || "")}</p>
      <div class="seg-campaign-callout" style="margin-bottom:10px">
        <span class="seg-campaign-badge">&#9733; Suggested Campaign or Offer</span>
        <div class="seg-campaign-title">${esc(ins.campaign_offer || "")}</div>
      </div>
      <div class="seg-ai-cards">
        <div class="seg-ai-card">
          <div class="ai-lbl">Risk</div>
          <div class="ai-txt" style="color:${ins.risk_level === "opportunity" ? "var(--muted)" : riskCol}">${esc(ins.risk || ins.risk_or_opportunity || "")}</div>
        </div>
        <div class="seg-ai-card">
          <div class="ai-lbl">Opportunity</div>
          <div class="ai-txt" style="color:${ins.risk_level === "opportunity" ? "var(--ok)" : "var(--text)"}">${esc(ins.opportunity || "")}</div>
        </div>
        <div class="seg-ai-card">
          <div class="ai-lbl">Retention / Upsell Strategy</div>
          <div class="ai-txt">${esc(ins.retention_upsell_strategy || "")}</div>
        </div>
      </div>`;
  }

  const barEl = document.getElementById("ruleCategoryBarChart");
  if (barEl) barEl.innerHTML = renderSegmentBarChartSvg(d.categories || [], segCol);
  const pieEl = document.getElementById("ruleChannelPieChart");
  if (pieEl) {
    pieEl.innerHTML = renderSegmentPieChartHtml(d.channels || [], d.total_txns || 0, d.tokens_used);
    bindPieNonTokenHandlers(pieEl, { seg6: "", ruleSeg: activeRuleSegmentProfile });
  }
  const lineEl = document.getElementById("ruleTrendLineChart");
  if (lineEl) lineEl.innerHTML = renderSegmentLineChartSvg(d.monthly_trend || [], segCol);

  renderRuleSegmentComparison(ds);

  const defEl = document.getElementById("ruleDefinitionsGrid");
  if (defEl) {
    defEl.innerHTML = order.map(seg => {
      const sd = details[seg] || {};
      const c = colOf(seg);
      const defTxt = (DATA.ruleDefinitions && DATA.ruleDefinitions[seg]) || sd.definition || "";
      const formTxt = (DATA.ruleFormulas && DATA.ruleFormulas[seg]) || sd.rule_formula || "";
      return `<div class="def-item" style="border-left-color:${c}">
        <strong>${segIcon(seg, 16, c)}${esc(lbl(seg))} <span class="focus-pill">Priority #${sd.priority_rank || ""}</span></strong>
        <div style="margin-bottom:5px">${esc(defTxt)}</div>
        <div style="color:var(--muted);font-size:11px"><strong>Rule:</strong> <code>${esc(formTxt)}</code></div>
      </div>`;
    }).join("");
  }
}

function renderRiskAndOpportunityPanels(ds) {
  const riskSegsEl = document.getElementById("overviewRiskSegments");
  const oppSegsEl = document.getElementById("overviewOpportunitySegments");
  if (!riskSegsEl || !oppSegsEl) return;

  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const isRuleMode = overviewSegMode === "rules";
  const order = isRuleMode ? (DATA.ruleSegments || []) : (DATA.axes.customer_segment || []);
  const details = isRuleMode ? (ds.rule_segment_details || {}) : (ds.segment_details || {});
  const refDetails = isRuleMode ? ((ref && ref.rule_segment_details) || {}) : ((ref && ref.segment_details) || {});
  const p = ds.portfolio || {};
  const modeLbl = isRuleMode ? "Rule-Based (6)" : "AI Clustering (6)";
  const periodLbl = p.reporting_period || "Reporting Period";

  const riskCust = Number(p.risk_customers || 0);
  const riskPct = Number(p.risk_customer_pct || 0).toFixed(1);
  const highRiskCust = Number(p.high_risk_customers || 0);
  const watchRiskCust = Number(p.watch_risk_customers || 0);

  const oppCust = Number(p.opportunity_customers || 0);
  const oppPct = Number(p.opportunity_customer_pct || 0).toFixed(1);
  const upgOppCust = Number(p.upgrade_opportunity_customers || 0);
  const loyOppCust = Number(p.loyalty_opportunity_customers || 0);

  const riskHintEl = document.getElementById("overviewRiskHint");
  if (riskHintEl) {
    riskHintEl.textContent = `${modeLbl} · ${periodLbl} — credit, repayment, and churn risks separated from growth opportunities`;
  }
  const oppHintEl = document.getElementById("overviewOpportunityHint");
  if (oppHintEl) {
    oppHintEl.textContent = `${modeLbl} · ${periodLbl} — card tier upgrades, limit headroom, and loyalty growth opportunities`;
  }

  const riskHeadEl = document.getElementById("overviewRiskHeadMeta");
  if (riskHeadEl) {
    riskHeadEl.innerHTML = `<span class="ro-type-badge high_risk">${riskCust.toLocaleString()} Risk Customers (${riskPct}%)</span>
      <button type="button" class="btn-outline" data-ro-filter="risk">View Risks &rarr;</button>`;
  }
  const oppHeadEl = document.getElementById("overviewOpportunityHeadMeta");
  if (oppHeadEl) {
    oppHeadEl.innerHTML = `<span class="ro-type-badge opportunity">${oppCust.toLocaleString()} Opportunity Customers (${oppPct}%)</span>
      <button type="button" class="btn-outline" data-ro-filter="opportunity">View Opportunities &rarr;</button>`;
  }

  const riskBreakEl = document.getElementById("overviewRiskBreakdown");
  if (riskBreakEl) {
    riskBreakEl.innerHTML = `
      <button type="button" class="ro-chip-btn" data-ro-filter="high_risk" title="Filter high credit & repayment risk customers in Customer Lookup">
        <span class="dot" style="background:var(--danger)"></span>High Credit / Repayment Risk: <strong>${highRiskCust.toLocaleString()}</strong>
      </button>
      <button type="button" class="ro-chip-btn" data-ro-filter="watch" title="Filter churn & balance watch customers in Customer Lookup">
        <span class="dot" style="background:var(--warn)"></span>Churn &amp; Balance Watch: <strong>${watchRiskCust.toLocaleString()}</strong>
      </button>`;
  }

  const oppBreakEl = document.getElementById("overviewOpportunityBreakdown");
  if (oppBreakEl) {
    oppBreakEl.innerHTML = `
      <button type="button" class="ro-chip-btn" data-ro-filter="upgrade" title="Filter card tier upgrade-eligible customers in Customer Lookup">
        <span class="dot" style="background:var(--ok)"></span>Card Tier Upgrades: <strong>${upgOppCust.toLocaleString()}</strong>
      </button>
      <button type="button" class="ro-chip-btn" data-ro-filter="loyalty" title="Filter top-tier headroom & loyalty growth customers in Customer Lookup">
        <span class="dot" style="background:var(--accent)"></span>Loyalty &amp; Spend Growth: <strong>${loyOppCust.toLocaleString()}</strong>
      </button>`;
  }

  const classifySegType = seg => {
    const ins = (details[seg] && details[seg].ai_insights) || {};
    if (ins.insight_type === "risk" || ins.insight_type === "opportunity") return ins.insight_type;
    if (ins.risk_level === "high_risk" || ins.risk_level === "watch") return "risk";
    if (ins.risk_level === "opportunity") return "opportunity";
    return (seg === "REVOLVER" || seg === "DECLINING_ACTIVITY") ? "risk" : "opportunity";
  };

  const renderRoSegCard = (seg, bucketType) => {
    const d = details[seg] || {};
    const ins = d.ai_insights || {};
    const custCnt = Number(d.customer_count || 0);
    const custShare = Number(d.customer_share_pct || 0);
    const c = colOf(seg);
    let deltaBadge = "";
    if (ref && refDetails[seg]) {
      const dpp = custShare - Number(refDetails[seg].customer_share_pct || 0);
      const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
      deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp >= 0 ? "+" : ""}${dpp.toFixed(0)}pp)</span>`;
    }
    const rLvl = ins.risk_level || (bucketType === "risk" ? "watch" : "opportunity");
    const badgeCls = rLvl === "high_risk" ? "high_risk" : (rLvl === "watch" ? "watch" : "opportunity");
    const badgeLbl = rLvl === "high_risk" ? "High Risk" : (rLvl === "watch" ? "Churn / Watch" : "Opportunity");
    const txtCol = riskColorForLevel(rLvl);
    const insightTxt = ins.risk_or_opportunity || (bucketType === "risk" ? "Elevated segment risk" : "Segment growth opportunity");
    const actionTxt = ins.retention_upsell_strategy || ins.campaign_offer || (DATA.actions && DATA.actions[seg]) || "";
    return `<div class="ro-item" data-ro-seg="${esc(seg)}" style="border-left-color:${c}" role="button" tabindex="0">
      <div class="ro-item-head">
        <span class="ro-item-title">${segIcon(seg, 16, c)}${esc(lbl(seg))} <span class="ro-type-badge ${badgeCls}">${badgeLbl}</span></span>
        <span style="font-size:12px;font-variant-numeric:tabular-nums"><strong>${custCnt.toLocaleString()}</strong> customers (${custShare.toFixed(1)}%)${deltaBadge}</span>
      </div>
      <div class="ro-insight" style="color:${txtCol}">${esc(insightTxt)}</div>
      ${actionTxt ? `<div class="ro-action">${esc(actionTxt)}</div>` : ""}
      <div class="ro-foot">
        <span style="color:var(--muted)">Avg ${fmtChf(d.avg_monthly_spend_chf || 0)}/mo · Churn ${Number(d.churn_risk_pct || 0).toFixed(1)}%</span>
        <span style="display:inline-flex;gap:10px;align-items:center">
          <span style="color:var(--accent);font-weight:700">Profile &rarr;</span>
          <button type="button" class="drill-link" data-ro-lookup="${esc(seg)}">Customers (${custCnt.toLocaleString()})</button>
        </span>
      </div>
    </div>`;
  };

  const riskSegs = order.filter(s => classifySegType(s) === "risk");
  const oppSegs = order.filter(s => classifySegType(s) === "opportunity");

  riskSegsEl.innerHTML = riskSegs.length
    ? riskSegs.map(s => renderRoSegCard(s, "risk")).join("")
    : `<div class="hint" style="padding:8px 0">No active risk segments in current dataset.</div>`;
  oppSegsEl.innerHTML = oppSegs.length
    ? oppSegs.map(s => renderRoSegCard(s, "opportunity")).join("")
    : `<div class="hint" style="padding:8px 0">No active opportunity segments in current dataset.</div>`;

  const bindRoContainer = rootEl => {
    if (!rootEl) return;
    rootEl.querySelectorAll("[data-ro-filter]").forEach(btn => {
      btn.onclick = ev => {
        ev.stopPropagation();
        applyFilter({
          seg6: "", ruleSeg: "", pay: "", sp: "", tr: "", fp: "",
          riskType: btn.dataset.roFilter || "", out: false, watch: false, hidden: false, multi: false, view: "customers"
        });
      };
    });
    rootEl.querySelectorAll("[data-ro-seg]").forEach(item => {
      const openProf = () => isRuleMode
        ? openRuleSegmentProfile(item.dataset.roSeg, { jumpToTab: true })
        : openSegmentProfile(item.dataset.roSeg, { jumpToTab: true });
      item.onclick = openProf;
      item.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openProf(); } };
    });
    rootEl.querySelectorAll("[data-ro-lookup]").forEach(btn => {
      btn.onclick = ev => {
        ev.stopPropagation();
        if (isRuleMode) {
          applyFilter({ seg6: "", ruleSeg: btn.dataset.roLookup, riskType: "", pay: "", sp: "", tr: "", fp: "", out: false, watch: false, hidden: false });
        } else {
          applyFilter({ seg6: btn.dataset.roLookup, ruleSeg: "", riskType: "", pay: "", sp: "", tr: "", fp: "", out: false, watch: false, hidden: false });
        }
      };
    });
  };
  bindRoContainer(document.getElementById("overviewRiskPanel"));
  bindRoContainer(document.getElementById("overviewOpportunityPanel"));
}

function renderAxes(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const specs = [
    { key: "payment_class", fkey: "pay", title: "How Customers Pay", sub: "Customer-level repayment discipline from statements & history", order: DATA.axes.payment_class },
    { key: "spend_persona", fkey: "sp", title: "How Customers Spend", sub: "Customer-level spending habits across categories & channels", order: DATA.axes.spend_persona },
    { key: "trajectory_class", fkey: "tr", title: "Customer Trajectory", sub: "Recent months compared against earlier months", order: DATA.axes.trajectory_class }
  ];
  const mapProf = dObj => {
    const out = {};
    const src = (dObj.customer_axis_profiles && dObj.customer_axis_profiles.length) ? dObj.customer_axis_profiles : dObj.profiles;
    src.forEach(p => { out[p.axis] = out[p.axis] || {}; out[p.axis][p.segment] = p; });
    return out;
  };
  const curM = mapProf(ds);
  const refM = ref ? mapProf(ref) : null;

  document.getElementById("axesGrid").innerHTML = specs.map(sp => {
    let shiftHtml = "";
    if (ref) {
      const pMap = {}, qMap = {};
      sp.order.forEach(k => {
        pMap[k] = ((curM[sp.key] && curM[sp.key][k] && curM[sp.key][k].share_pct) || 0) / 100;
        qMap[k] = ((refM && refM[sp.key] && refM[sp.key][k] && refM[sp.key][k].share_pct) || 0) / 100;
      });
      const jsd = calcJSD(pMap, qMap, sp.order);
      shiftHtml = `<span class="shift-tag" title="Jensen-Shannon Divergence = ${jsd.toFixed(3)} vs ${esc(refDs)}">${shiftWord(jsd)}</span>`;
    }
    const rows = sp.order.map(seg => {
      const p = (curM[sp.key] && curM[sp.key][seg]) || { count: 0, share_pct: 0 };
      const rp = refM ? ((refM[sp.key] && refM[sp.key][seg]) || { share_pct: 0 }) : null;
      const c = colOf(seg);
      let deltaBadge = "";
      let refTick = "";
      if (rp) {
        const dpp = p.share_pct - rp.share_pct;
        const dc = Math.abs(dpp) < 1.0 ? "var(--muted)" : (dpp > 0 ? "var(--accent)" : "var(--warn)");
        deltaBadge = `<span style="color:${dc};font-weight:700;margin-left:4px">(${dpp>=0?"+":""}${dpp.toFixed(0)}pp)</span>`;
        refTick = `<div class="bar-ref-tick" style="left:${Math.min(99, rp.share_pct).toFixed(1)}%" title="${esc(refDs)}: ${rp.share_pct}%"></div>`;
      }
      return `<div class="bar-row" data-fkey="${sp.fkey}" data-seg="${seg}" role="button" tabindex="0">
        <div class="bar-meta">
          <span class="seg-name"><span class="dot" style="background:${c}"></span>${esc(lbl(seg))}</span>
          <span><strong>${p.count.toLocaleString()}</strong> customers (${p.share_pct}%)${deltaBadge}</span>
        </div>
        <div class="bar-desc">${esc(DATA.descriptions[seg] || "")}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${p.share_pct}%;background:${c}"></div>${refTick}</div>
      </div>`;
    }).join("");
    return `<div class="card"><div class="card-head"><div><h2>${sp.title}</h2><div class="hint">${sp.sub}</div></div>${shiftHtml}</div>${rows}</div>`;
  }).join("");

  document.querySelectorAll("#axesGrid .bar-row").forEach(r => {
    r.onclick = () => applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, multi:false, view:"customers", [r.dataset.fkey]: r.dataset.seg});
  });
}

function renderShiftStrip() {
  if (DATA.datasetOrder.length <= 1) return;
  document.getElementById("shiftStripSection").style.display = "block";
  const keys = DATA.axes[stripAxis];
  const refName = refDs || DATA.datasetOrder[0];
  const refShares = shareMap(DATA.datasets[refName], stripAxis);

  document.getElementById("shiftStripBox").innerHTML = DATA.datasetOrder.map(name => {
    const ds = DATA.datasets[name];
    const sm = shareMap(ds, stripAxis);
    const jsd = calcJSD(sm, refShares, keys);
    const segs = keys.map(k => {
      const pct = (sm[k] || 0) * 100;
      if (pct <= 0.1) return "";
      return `<div class="strip-seg" style="width:${pct.toFixed(2)}%;background:${colOf(k)}" title="${esc(lbl(k))}: ${pct.toFixed(1)}%"></div>`;
    }).join("");
    const refTag = name === refName ? " (baseline)" : "";
    return `<div class="strip-row ${name === currentDs ? 'active' : ''}" data-ds="${esc(name)}" role="button" tabindex="0">
      <span class="sname" title="${esc(ds.description || name)}">${esc(name)}${refTag}</span>
      <div class="strip-bar">${segs}</div>
      <span class="strip-jsd" title="JSD = ${jsd.toFixed(3)}">${name === refName ? "Baseline" : shiftWord(jsd)}</span>
    </div>`;
  }).join("");

  document.querySelectorAll("#shiftStripBox .strip-row").forEach(row => {
    row.onclick = () => switchDataset(row.dataset.ds);
  });

  document.getElementById("stripLegend").innerHTML = keys.map(k =>
    `<span class="leg-chip" style="cursor:default">${segIcon(k, 14, colOf(k))}${esc(lbl(k))}</span>`
  ).join("");
}

function renderAlluvial(ds) {
  const kpiEl = document.getElementById("alluvialKpis");
  const boxEl = document.getElementById("alluvialBox");
  if (!kpiEl || !boxEl) return;
  const contracts = ["FULL", "MINP"];
  const pays = DATA.axes.payment_class || [];
  const pInfo = ds.portfolio || {};
  const srcAlluv = ds.customer_alluvial || ds.alluvial || { counts: {}, spend: {} };
  const flows = (alluvialMode === "spend" ? srcAlluv.spend : srcAlluv.counts) || {};
  const flowCounts = srcAlluv.counts || {};
  const totalW = Object.values(flows).reduce((s, v) => s + v, 0);
  const hidCnt = Number(srcAlluv.hidden_risk_customers ?? pInfo.hidden_risk_customers ?? pInfo.hidden_risk_count ?? 0);
  const hidLim = Number(srcAlluv.hidden_risk_limit ?? pInfo.hidden_risk_customer_limit ?? pInfo.hidden_risk_limit ?? 0);
  const silCnt = Number(srcAlluv.silent_good_customers ?? pInfo.silent_good_customers ?? pInfo.silent_good_count ?? 0);
  const silSp = Number(srcAlluv.silent_good_spend ?? pInfo.silent_good_customer_spend ?? pInfo.silent_good_spend ?? 0);

  kpiEl.innerHTML = `
    <div class="akpi" id="akHidden" style="border-left:4px solid var(--danger)" role="button" tabindex="0">
      <span style="color:var(--danger);font-weight:700">Hidden Risk · On Full-Pay Contract, But Struggling</span>
      <strong>${hidCnt.toLocaleString()} ${hidCnt===1?"customer":"customers"} · ${fmtChf(hidLim)} credit limit</strong>
      <span style="color:var(--muted);font-size:11.5px">Click to filter these customers in Customer Lookup</span>
    </div>
    <div class="akpi" id="akSilent" style="border-left:4px solid var(--ok)" role="button" tabindex="0">
      <span style="color:var(--ok);font-weight:700">Upgrade Opportunity · On Min-Pay Contract, Always Pays Full</span>
      <strong>${silCnt.toLocaleString()} ${silCnt===1?"customer":"customers"} · ${fmtChf(silSp)}/mo spend</strong>
      <span style="color:var(--muted);font-size:11.5px">Click to filter these customers in Customer Lookup</span>
    </div>`;
  document.getElementById("akHidden").onclick = () => applyFilter({seg6:"", ruleSeg:"", fp:"", pay:"", sp:"", tr:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:true, silent:false, multi:false, view:"customers"});
  document.getElementById("akSilent").onclick = () => applyFilter({seg6:"", ruleSeg:"", fp:"", pay:"", sp:"", tr:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:false, silent:true, multi:false, view:"customers"});

  const W = 640, H = 290, leftX = 128, rightX = 365, barW = 14, padY = 16, gap = 10;
  const leftTot = {}, rightTot = {}, leftCnt = {}, rightCnt = {};
  contracts.forEach(c => { leftTot[c] = 0; leftCnt[c] = 0; });
  pays.forEach(p => { rightTot[p] = 0; rightCnt[p] = 0; });
  Object.entries(flows).forEach(([k, v]) => {
    const [c, p] = k.split("|");
    if (leftTot[c] !== undefined) { leftTot[c] += v; leftCnt[c] += (flowCounts[k] || 0); }
    if (rightTot[p] !== undefined) { rightTot[p] += v; rightCnt[p] += (flowCounts[k] || 0); }
  });

  const usableH = H - 2 * padY;
  const layNodes = (keys, totMap) => {
    const active = keys.filter(k => totMap[k] > 0);
    const minH = 12;
    const rawH = active.map(k => Math.max(minH, (totMap[k] / Math.max(1, totalW)) * (usableH - gap * Math.max(0, active.length - 1))));
    const sumH = rawH.reduce((s, v) => s + v, 0) + gap * Math.max(0, active.length - 1);
    const compress = sumH > usableH ? usableH / sumH : 1;
    let y = padY;
    const pos = {};
    active.forEach((k, i) => {
      const h = rawH[i] * compress;
      pos[k] = { y, h, cur: y };
      y += h + gap * compress;
    });
    return { pos };
  };
  const L = layNodes(contracts, leftTot);
  const R = layNodes(pays, rightTot);

  let svg = `<svg class="alluvial-svg" viewBox="0 0 ${W} ${H}">`;
  contracts.forEach(c => {
    pays.forEach(p => {
      const v = flows[c + "|" + p] || 0;
      if (!v || !L.pos[c] || !R.pos[p]) return;
      const lh = Math.max(2, (v / Math.max(1, leftTot[c])) * L.pos[c].h);
      const rh = Math.max(2, (v / Math.max(1, rightTot[p])) * R.pos[p].h);
      const y1 = L.pos[c].cur, y2 = R.pos[p].cur;
      L.pos[c].cur += lh; R.pos[p].cur += rh;
      const x1 = leftX + barW, x2 = rightX, mx = (x1 + x2) / 2;
      let fill = "#64748b", op = 0.22;
      if (c === "FULL" && STRESS_PAY.has(p)) { fill = colOf(p); op = 0.80; }
      else if (c === "MINP" && p === "TRANSACTOR") { fill = colOf("TRANSACTOR"); op = 0.72; }
      const d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2} L${x2},${y2+rh} C${mx},${y2+rh} ${mx},${y1+lh} ${x1},${y1+lh} Z`;
      const cntVal = flowCounts[c+"|"+p] || 0;
      const valTxt = alluvialMode === "spend" ? fmtChf(v) + "/mo" : `${cntVal} ${cntVal===1?"customer":"customers"}`;
      svg += `<path class="alluvial-ribbon" data-fp="${esc(c)}" data-pay="${esc(p)}" d="${d}" fill="${fill}" opacity="${op}">
        <title>${esc(c)} contract → ${esc(lbl(p))}: ${esc(valTxt)} (click to inspect customers)</title></path>`;
    });
  });

  const textCol = "var(--text)";
  contracts.forEach(c => {
    const n = L.pos[c]; if (!n) return;
    const cLbl = c === "FULL" ? "Full-Pay" : "Min-Pay";
    svg += `<rect x="${leftX}" y="${n.y}" width="${barW}" height="${n.h}" rx="3" fill="${c==='FULL'?'#38bdf8':'#f59e0b'}"/>`;
    svg += `<text x="${leftX-8}" y="${n.y+n.h/2}" text-anchor="end" dominant-baseline="middle" fill="${textCol}" font-size="12" font-weight="700">${cLbl} (${leftCnt[c]})</text>`;
  });

  const rLabels = pays.filter(p => R.pos[p]).map(p => ({ p, y: R.pos[p].y + R.pos[p].h/2, oy: R.pos[p].y + R.pos[p].h/2 }));
  for (let i = 1; i < rLabels.length; i++) {
    if (rLabels[i].y - rLabels[i-1].y < 22) rLabels[i].y = rLabels[i-1].y + 22;
  }
  const over = rLabels.length ? (rLabels[rLabels.length-1].y - (H - 12)) : 0;
  if (over > 0) rLabels.forEach(r => { r.y = Math.max(12, r.y - over); });

  rLabels.forEach(({p, y, oy}) => {
    const n = R.pos[p];
    svg += `<rect x="${rightX}" y="${n.y}" width="${barW}" height="${n.h}" rx="3" fill="${colOf(p)}"/>`;
    if (Math.abs(y - oy) > 2) {
      svg += `<line x1="${rightX+barW+2}" y1="${oy}" x2="${rightX+barW+9}" y2="${y}" stroke="${colOf(p)}" stroke-width="1" opacity="0.7"/>`;
    }
    svg += `<text x="${rightX+barW+11}" y="${y}" text-anchor="start" dominant-baseline="middle" fill="${textCol}" font-size="12" font-weight="600">${esc(lbl(p))} (${rightCnt[p]})</text>`;
  });
  svg += "</svg>";
  boxEl.innerHTML = svg;
  document.querySelectorAll(".alluvial-ribbon").forEach(el => {
    el.onclick = () => applyFilter({seg6:"", ruleSeg:"", fp: el.dataset.fp, pay: el.dataset.pay, sp:"", tr:"", tokenFlag:"", cardProd:"", riskType:"", out:false, watch:false, hidden:false, silent:false, multi:false, view:"customers"});
  });
}

function renderProfiles() {
  const ds = DATA.datasets[currentDs];
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const order = DATA.axes[profileAxis] || [];
  const profs = ds.profiles
    .filter(p => p.axis === profileAxis)
    .slice()
    .sort((a, b) => order.indexOf(a.segment) - order.indexOf(b.segment));
  const refMap = {};
  if (ref) ref.profiles.filter(p => p.axis === profileAxis).forEach(p => { refMap[p.segment] = p; });

  const fkey = profileAxis === "customer_segment" ? "seg6" : (profileAxis === "payment_class" ? "pay" : (profileAxis === "spend_persona" ? "sp" : "tr"));
  document.getElementById("profileCards").innerHTML = profs.map(p => {
    const c = colOf(p.segment);
    const fp = ds.fingerprints[p.segment] || {};
    let spDelta = "";
    if (refMap[p.segment] && refMap[p.segment].median_cycle_spend_chf > 0) {
      const pct = ((p.median_cycle_spend_chf - refMap[p.segment].median_cycle_spend_chf) / refMap[p.segment].median_cycle_spend_chf) * 100;
      spDelta = ` <span style="color:var(--accent);font-size:10.5px">(${pct>=0?"+":""}${pct.toFixed(0)}%)</span>`;
    }
    const act = (DATA.actions && DATA.actions[p.segment]) || "";
    return `<div class="pcard" data-fkey="${fkey}" data-seg="${p.segment}" style="border-top-color:${c}" role="button" tabindex="0">
      <h3><span style="display:inline-flex;align-items:center;gap:6px">${segIcon(p.segment, 16, c)}${esc(lbl(p.segment))}</span><span style="color:${c}">${p.count} (${p.share_pct}%)</span></h3>
      <p>${esc(DATA.descriptions[p.segment] || "")}</p>
      ${act ? `<div class="action-pill">Suggested action: ${esc(act)}</div>` : ""}
      <div class="pstats">
        <div><span>Typical Spend/mo</span><strong>${fmtChf(p.median_cycle_spend_chf)}${spDelta}</strong></div>
        <div><span>Typical Limit</span><strong>${fmtChf(p.median_limit_chf)}</strong></div>
        <div><span>Full-Pay Rate</span><strong>${((fp.full_pay_rate||0)*100).toFixed(0)}%</strong></div>
        <div><span>Limit Used</span><strong>${((fp.median_utilization||0)*100).toFixed(0)}%</strong></div>
      </div>
    </div>`;
  }).join("");
  document.querySelectorAll("#profileCards .pcard").forEach(card => {
    card.onclick = () => applyFilter({seg6:"", pay:"", sp:"", tr:"", fp:"", out:false, watch:false, hidden:false, [card.dataset.fkey]: card.dataset.seg}, {jumpToCustomers:false});
  });
}

function cardTypeBadge(ct) {
  const t = String(ct || "HAKA").toUpperCase();
  if (t === "2.KA") return `<span class="htag htag-2ka" title="2.KA · Zweitkarte (Secondary card for same account owner)">2.KA</span>`;
  if (t === "ZUKA") return `<span class="htag htag-zuka" title="ZUKA · Zusatzkarte (Partner card for co-cardholder)">ZUKA</span>`;
  return `<span class="htag htag-haka" title="HAKA · Hauptkarte (Main card)">HAKA</span>`;
}

const PH_TOKEN_INFO = {
  B: ["ph-b", "B · Opening balance paid in full"],
  M: ["ph-m", "M · Minimum (not full) balance paid"],
  N: ["ph-n", "N · No payment required (other reason)"],
  Z: ["ph-z", "Z · No payment required (account has zero balance)"],
};
function renderPaymentHistoryStrip(phRaw) {
  const ph = String(phRaw || "").trim().toUpperCase();
  if (!ph) return "";
  const cells = Array.from(ph).map((ch, idx) => {
    const mLbl = idx === 0 ? "M-1 (newest)" : `M-${idx + 1}`;
    let cls = "ph-z", desc = `${ch} · Cycle token`;
    if (PH_TOKEN_INFO[ch]) {
      [cls, desc] = PH_TOKEN_INFO[ch];
    } else if (ch >= "1" && ch <= "9") {
      cls = "ph-dq";
      desc = `${ch} · Delinquency level: ${ch} billing ${ch === "1" ? "cycle" : "cycles"} past due`;
    }
    return `<span class="ph-cell ${cls}" title="${esc(mLbl + ": " + desc)}">${esc(ch)}</span>`;
  }).join("");
  return `<div class="ph-strip-wrap">
    <div class="ph-strip-head">
      <span><strong>24-Month Payment History</strong> (newest &rarr; oldest)</span>
      <span><strong style="color:var(--ok)">B</strong> Full &middot; <strong style="color:var(--warn)">M</strong> Min/Partial &middot; <strong style="color:var(--accent)">N</strong> No Pay Req (other) &middot; <strong>Z</strong> Zero Bal &middot; <strong style="color:var(--danger)">1..9</strong> Delinquency Cycles</span>
    </div>
    <div class="ph-cells">${cells}</div>
  </div>`;
}

function renderCardLeafHtml(card, selfCid, aid) {
  const isSelf = card.cid === selfCid;
  const stCls = card.status === "READY" ? "owner" : (card.status === "BLOCKED" ? "danger" : "warn");
  const holderEl = isSelf
    ? `<strong>${esc(card.holder)} (this customer)</strong>`
    : `<button type="button" class="drill-link" data-jump-cid="${esc(card.cid)}" data-jump-aid="${esc(aid)}" title="Open co-holder customer view">${esc(card.holder)}</button>`;
  const styleTag = card.style === "COMG" ? `<span class="htag htag-kost" title="Commercial plastic style COMG">COMG</span>` : "";
  const isDest = card.prod_status === "DEST" || card.plastic_st === "CANI";
  const plasCls = isDest ? "danger" : "multi";
  const totTxns = Number(card.total_txns ?? card.txns ?? 0);
  const plasLabel = card.plastic_id
    ? `Plastic ${esc(card.plastic_id)} #${esc(card.issue_nbr || "1")} · ${esc(card.prod_status || "PROD")}${card.plastic_st ? "/" + esc(card.plastic_st) : ""}`
    : `Plastic #${esc(card.issue_nbr || "1")} · ${esc(card.prod_status || "PROD")}`;
  return `<div class="st-card-leaf ${isSelf ? "is-self" : ""}">
    ${cardTypeBadge(card.card_type)}
    <span class="mono" title="Card ID">${esc(card.id)}</span>
    <span class="struct-tag">${esc(card.prod)}${card.org ? " · " + esc(card.org) : ""}</span>
    ${styleTag}
    <span class="struct-tag ${card.virt ? "virt" : ""}">${card.virt ? "Virtual" : "Physical"}</span>
    <span class="struct-tag ${stCls}">${esc(card.status)}</span>
    <span class="struct-tag ${plasCls}" title="Plastic that executes transactions (${card.valid_from || "?"} → ${card.valid_to || "?"})">&rarr; ${plasLabel}</span>
    <span>${holderEl}</span>
    <span style="color:var(--muted)"><strong>${totTxns} txns</strong> · ${fmtChf(card.spend)}${card.last_txn ? ` · last ${esc(card.last_txn)}` : ""}</span>
  </div>`;
}

function renderHierarchySvg(s, cardById) {
  const isCom = s.struct_type === "COMMERCIAL";
  const nodeW = 186, nodeH = 44, colStep = 222, rowStep = 56, padX = 14, padY = 14;
  const trim = (txt, maxLen) => {
    const str = String(txt || "");
    return str.length > maxLen ? str.slice(0, maxLen - 1) + "…" : str;
  };
  const nodeColors = kind => {
    const light = isLight();
    if (kind === "TLA") return { fill: light ? "#e0f2fe" : "#0c253a", stroke: light ? "#0284c7" : "#38bdf8", tag: light ? "#0369a1" : "#38bdf8" };
    if (kind === "ACCOUNT") return { fill: light ? "#f1f5f9" : "#172033", stroke: light ? "#475569" : "#94a3b8", tag: light ? "#334155" : "#cbd5e1" };
    if (kind === "KOST") return { fill: light ? "#fef3c7" : "#2b2109", stroke: light ? "#d97706" : "#fbbf24", tag: light ? "#b45309" : "#fbbf24" };
    if (kind === "HAKA") return { fill: light ? "#dcfce7" : "#09291e", stroke: light ? "#059669" : "#34d399", tag: light ? "#047857" : "#34d399" };
    if (kind === "2.KA") return { fill: light ? "#ccfbf1" : "#082b2b", stroke: light ? "#0d9488" : "#2dd4bf", tag: light ? "#0f766e" : "#2dd4bf" };
    if (kind === "PLASTIC") return { fill: light ? "#e0e7ff" : "#171c3a", stroke: light ? "#4f46e5" : "#818cf8", tag: light ? "#4338ca" : "#a5b4fc" };
    if (kind === "PLASTIC_DEST") return { fill: light ? "#fee2e2" : "#2c1215", stroke: light ? "#dc2626" : "#f87171", tag: light ? "#b91c1c" : "#fca5a5" };
    return { fill: light ? "#ede9fe" : "#22153a", stroke: light ? "#7c3aed" : "#c4b5fd", tag: light ? "#6d28d9" : "#c4b5fd" };
  };

  // Build generic tree nodes for layout: TLA (0 direct cards) -> Account/KOST -> Card -> Plastic (executes txns)
  const makePlasticNodes = card => {
    const plist = (card.plastics && card.plastics.length)
      ? card.plastics
      : [{
          plastic_id: card.plastic_id || card.id,
          issue_nbr: card.issue_nbr || "1",
          prod_status: card.prod_status || "PROD",
          plastic_st: card.plastic_st || "",
          virt: card.virt,
          txns: Number(card.total_txns ?? card.txns ?? 0),
          spend: card.spend || 0,
        }];
    return plist.map(pl => {
      const isDest = pl.prod_status === "DEST" || pl.plastic_st === "CANI";
      const form = pl.virt ? "Virtual" : "Physical";
      const stTxt = isDest ? `${pl.prod_status || "DEST"}/${pl.plastic_st || "CANI"}` : (pl.prod_status || "PROD");
      return {
        kind: isDest ? "PLASTIC_DEST" : "PLASTIC",
        badge: `PLASTIC #${pl.issue_nbr || "1"} · ${stTxt}`,
        title: trim(pl.plastic_id || "—", 18),
        sub: trim(`${Number(pl.txns || 0)} txns · ${fmtChf(pl.spend || 0)} · ${form}`, 26),
        children: [],
      };
    });
  };

  const makeCardNode = card => {
    const ct = card.card_type || "HAKA";
    return {
      kind: ct,
      badge: `${ct} · ${card.status || "READY"}`,
      title: trim(card.id, 18),
      sub: trim(`${card.holder || card.cid} · ${card.prod || ""}`, 26),
      children: makePlasticNodes(card),
    };
  };

  const makeKostNode = kn => {
    const directCards = (kn.cards || []).map(id => cardById.get(id)).filter(Boolean);
    const childKosts = (kn.children || []).map(makeKostNode);
    const directNodes = directCards.map(makeCardNode);
    const subParts = [];
    if (directCards.length) subParts.push(`${directCards.length} HAKA`);
    if (childKosts.length) subParts.push(`${childKosts.length} child KOST`);
    return {
      kind: "KOST",
      badge: `L${Number(kn.level)} · KOST${kn.source === "branch_proxy" ? " (proxy)" : ""}`,
      title: trim(kn.code, 18),
      sub: trim(subParts.join(" · ") || "0 HAKA", 26),
      children: [...directNodes, ...childKosts],
    };
  };

  const acctStatusLbl = s.is_closed ? "CLOSED (CLOS)" : "OPEN";
  const privRoleLbl = !isCom && s.atype_role ? ` · ${s.atype_role}` : "";
  const privAcctNode = {
    kind: "ACCOUNT",
    badge: `ACCOUNT${privRoleLbl} · ${acctStatusLbl}`,
    title: trim(s.aid, 18),
    sub: trim(`${s.atype ? `Type ${s.atype} · ` : ""}${s.fp === "MINP" ? "Min-Pay" : "Full-Pay"} · ${fmtChf(s.limit)}`, 26),
    children: (s.cards || []).map(makeCardNode),
  };

  const root = {
    kind: "TLA",
    badge: `L1 · TLA (${isCom ? "COMMERCIAL" : "PRIVATE"})`,
    title: trim(s.tla_id || s.aid, 18),
    sub: trim(`0 direct cards · ${acctStatusLbl}`, 26),
    children: isCom
      ? (s.kost_tree || []).map(makeKostNode)
      : [privAcctNode],
  };

  // Assign deterministic (col, row) coordinates with vertical centering of parents over children
  const laidNodes = [];
  const edges = [];
  let nextRow = 0;
  let maxCol = 0;

  const layout = (n, col) => {
    if (col > maxCol) maxCol = col;
    let yCenter;
    if (!n.children.length) {
      yCenter = padY + nextRow * rowStep + nodeH / 2;
      nextRow += 1;
    } else {
      const childYs = n.children.map(ch => layout(ch, col + 1));
      yCenter = (childYs[0] + childYs[childYs.length - 1]) / 2;
      n.children.forEach((ch, i) => {
        edges.push({
          x1: padX + col * colStep + nodeW,
          y1: yCenter,
          x2: padX + (col + 1) * colStep,
          y2: childYs[i],
          kind: ch.kind,
        });
      });
    }
    laidNodes.push({
      x: padX + col * colStep,
      y: yCenter - nodeH / 2,
      kind: n.kind,
      badge: n.badge,
      title: n.title,
      sub: n.sub,
    });
    return yCenter;
  };

  layout(root, 0);
  const W = Math.max(540, padX * 2 + (maxCol + 1) * colStep - (colStep - nodeW));
  const H = Math.max(92, padY * 2 + Math.max(1, nextRow) * rowStep - (rowStep - nodeH));
  const textCol = isLight() ? "#0f172a" : "#f1f5f9";
  const mutedCol = isLight() ? "#475569" : "#94a3b8";

  let svg = `<svg class="hier-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Account structure and plastics hierarchy diagram">`;
  edges.forEach(e => {
    const mx = e.x1 + (e.x2 - e.x1) * 0.48;
    const c = nodeColors(e.kind).stroke;
    const isSolid = e.kind === "KOST" || e.kind === "ACCOUNT" || e.kind === "PLASTIC";
    const dash = isSolid ? "" : ' stroke-dasharray="4,2"';
    svg += `<path d="M${e.x1},${e.y1} L${mx},${e.y1} L${mx},${e.y2} L${e.x2},${e.y2}" fill="none" stroke="${c}" stroke-width="${e.kind === "KOST" || e.kind === "ACCOUNT" ? 2.2 : 1.7}" opacity="0.85"${dash}/>`;
    svg += `<circle cx="${e.x2}" cy="${e.y2}" r="2.8" fill="${c}"/>`;
  });

  laidNodes.forEach(n => {
    const c = nodeColors(n.kind);
    svg += `<g>
      <rect x="${n.x}" y="${n.y}" width="${nodeW}" height="${nodeH}" rx="8" fill="${c.fill}" stroke="${c.stroke}" stroke-width="1.6"/>
      <text x="${n.x + 8}" y="${n.y + 13}" fill="${c.tag}" font-size="9.5" font-weight="800">${esc(n.badge)}</text>
      <text x="${n.x + 8}" y="${n.y + 26}" fill="${textCol}" font-size="11" font-weight="700" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">${esc(n.title)}</text>
      <text x="${n.x + 8}" y="${n.y + 38}" fill="${mutedCol}" font-size="9.5">${esc(n.sub)}</text>
    </g>`;
  });
  svg += "</svg>";

  const legend = isCom
    ? `<div class="hier-svg-legend">
        <span><i class="hier-svg-swatch" style="background:#38bdf8"></i>L1 TLA (0 direct cards)</span>
        <span><i class="hier-svg-swatch" style="background:#fbbf24"></i>KOST Parent &rarr; Child KOST (up to L4)</span>
        <span><i class="hier-svg-swatch" style="background:#34d399"></i>HAKA Card</span>
        <span><i class="hier-svg-swatch" style="background:#818cf8"></i>Active Plastic (executes txns)</span>
        <span><i class="hier-svg-swatch" style="background:#f87171"></i>Destroyed Plastic (DEST/CANI, 0 txns)</span>
      </div>`
    : `<div class="hier-svg-legend">
        <span><i class="hier-svg-swatch" style="background:#38bdf8"></i>L1 TLA (0 direct cards)</span>
        <span><i class="hier-svg-swatch" style="background:#94a3b8"></i>Billing Account</span>
        <span><i class="hier-svg-swatch" style="background:#34d399"></i>HAKA</span>
        <span><i class="hier-svg-swatch" style="background:#2dd4bf"></i>2.KA</span>
        <span><i class="hier-svg-swatch" style="background:#c4b5fd"></i>ZUKA</span>
        <span><i class="hier-svg-swatch" style="background:#818cf8"></i>Active Plastic (executes txns)</span>
        <span><i class="hier-svg-swatch" style="background:#f87171"></i>Destroyed Plastic (DEST/CANI)</span>
      </div>`;
  return `<div class="hier-svg-wrap">${legend}${svg}</div>`;
}

function renderKostNodesHtml(nodes, cardById, selfCid, aid) {
  if (!nodes || !nodes.length) return "";
  return `<div class="st-kost-wrap">${nodes.map(node => {
    const srcLbl = node.source === "explicit" ? "KOST" : "KOST · branch proxy";
    const leafCards = (node.cards || []).map(cid => cardById.get(cid)).filter(Boolean);
    const hasChildren = !!(node.children && node.children.length);
    const parentPill = node.parent_code
      ? `<span class="struct-tag" title="Parent node in hierarchy">Parent: ${esc(node.parent_code)}</span>`
      : "";
    const directPill = `<span class="htag htag-haka">${Number(node.direct_haka_count ?? leafCards.length)} direct HAKA</span>`;
    const childPill = hasChildren
      ? `<span class="htag htag-kost">${Number(node.child_kost_count ?? node.children.length)} child KOST</span>`
      : "";
    const cardsHtml = leafCards.length
      ? `<div class="st-kost-section-lbl">Attached HAKA Cards (${leafCards.length})</div><div class="st-cards-row">${leafCards.map(c => renderCardLeafHtml(c, selfCid, aid)).join("")}</div>`
      : "";
    const childrenHtml = hasChildren
      ? `<div class="st-kost-section-lbl">Child KOSTs under ${esc(node.code)} (${node.children.length})</div>${renderKostNodesHtml(node.children, cardById, selfCid, aid)}`
      : "";
    return `<div class="st-kost-node">
      <div class="st-kost-head">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px">
          <span class="htag htag-kost">L${Number(node.level)} &middot; ${esc(srcLbl)}</span>
          <strong class="mono">${esc(node.code)}</strong>
          ${parentPill}
          ${directPill}
          ${childPill}
        </div>
        <span style="color:var(--muted);font-variant-numeric:tabular-nums">Subtree: ${node.card_count} HAKA &middot; ${fmtChf(node.spend)}</span>
      </div>
      ${cardsHtml}
      ${childrenHtml}
    </div>`;
  }).join("")}</div>`;
}

function renderPrivateCardGroupsHtml(cards, selfCid, aid) {
  if (!cards || !cards.length) return `<div class="st-cards-row"><span class="struct-tag">No cards linked</span></div>`;
  const groups = [
    ["HAKA", "Main Card (Hauptkarte)", cards.filter(x => (x.card_type || "HAKA") === "HAKA")],
    ["2.KA", "Secondary Cards (Zweitkarte)", cards.filter(x => x.card_type === "2.KA")],
    ["ZUKA", "Partner Cards (Zusatzkarte)", cards.filter(x => x.card_type === "ZUKA")],
  ].filter(g => g[2].length > 0);
  return `<div class="st-priv-groups">${groups.map(([code, title, list]) => `
    <div class="st-priv-group">
      <div class="st-priv-group-head">${cardTypeBadge(code)} <span>L2 &middot; ${esc(title)} (${list.length})</span></div>
      <div class="st-cards-row">${list.map(card => renderCardLeafHtml(card, selfCid, aid)).join("")}</div>
    </div>`).join("")}</div>`;
}

function renderHierarchyPills(structType, cardCounts, kostN, depth) {
  const cc = cardCounts || { HAKA: 0, "2.KA": 0, ZUKA: 0 };
  const pills = [];
  if (structType === "COMMERCIAL") {
    pills.push(`<span class="htag htag-tla" title="Commercial Top-Level Account (up to 4 hierarchy levels)">TLA &middot; COM</span>`);
    if ((kostN || 0) > 0) pills.push(`<span class="htag htag-kost" title="Cost centers (L2–L4)">${kostN} KOST${depth > 2 ? ` (L${depth})` : ""}</span>`);
    if ((cc.HAKA || 0) > 0) pills.push(`<span class="htag htag-haka">${cc.HAKA} HAKA</span>`);
  } else {
    pills.push(`<span class="htag htag-tla" title="Private Top-Level Account">TLA &middot; PRIV</span>`);
    if ((cc.HAKA || 0) > 0) pills.push(`<span class="htag htag-haka">${cc.HAKA} HAKA</span>`);
    if ((cc["2.KA"] || 0) > 0) pills.push(`<span class="htag htag-2ka">${cc["2.KA"]} 2.KA</span>`);
    if ((cc.ZUKA || 0) > 0) pills.push(`<span class="htag htag-zuka">${cc.ZUKA} ZUKA</span>`);
  }
  return pills.join("");
}

function closeCustomerDrilldown() {
  activeCustomerId = null;
  highlightAccountId = null;
  const view = document.getElementById("customerDetailView");
  if (view) view.hidden = true;
  renderExplorer();
}

function renderCustomerDetail() {
  const view = document.getElementById("customerDetailView");
  if (!view) return;
  const ds = DATA.datasets[currentDs];
  const { custMap } = getCustomerIndex(ds);
  const c = activeCustomerId ? custMap.get(activeCustomerId) : null;
  if (!c) {
    view.hidden = true;
    return;
  }
  view.hidden = false;

  const roleHtml = [];
  if (c.owned_n > 0) roleHtml.push(`<span class="struct-tag owner">Account Owner (${c.owned_n})</span>`);
  if (c.cohold_n > 0) roleHtml.push(`<span class="struct-tag coholder">Co-Cardholder (${c.cohold_n})</span>`);
  if (c.out) roleHtml.push(`<span class="struct-tag danger">Unusual Activity</span>`);

  document.getElementById("cdTitle").innerHTML = `${esc(c.name)} ${roleHtml.join(" ")}`;
  const metaParts = [
    `<span>Customer ID: <strong class="mono">${esc(c.cid)}</strong></span>`,
    c.contact_id && c.contact_id !== c.cid ? `<span>Contact ID: <strong class="mono">${esc(c.contact_id)}</strong></span>` : "",
    c.first_name ? `<span>First Name: <strong>${esc(c.first_name)}</strong></span>` : "",
    c.last_name ? `<span>Last Name: <strong>${esc(c.last_name)}</strong></span>` : "",
    c.branch ? `<span>Branch: <strong>${esc(c.branch)}</strong></span>` : "",
    c.lang ? `<span>Language: <strong>${esc(c.lang)}</strong></span>` : "",
    c.dob ? `<span>Birth Date: <strong>${esc(c.dob)}</strong></span>` : "",
    c.gender ? `<span>Gender: <strong>${esc(c.gender)}</strong></span>` : "",
  ].filter(Boolean);
  document.getElementById("cdMeta").innerHTML = metaParts.join("");

  const tags = (c.struct_tags && c.struct_tags.length)
    ? c.struct_tags.map(t => `<span class="${structTagClass(t)}">${esc(t)}</span>`).join("")
    : `<span class="struct-tag">Single Account · Single Card</span>`;
  document.getElementById("cdTags").innerHTML = tags;

  const segBadges = (c.all_seg6 && c.all_seg6.length ? c.all_seg6 : [c.seg6]).map(s => badge(s)).join(" ");
  const spendScope = c.owned_n > 0 ? `Across ${c.owned_n} owned ${c.owned_n === 1 ? "account" : "accounts"}` : `Across ${c.cohold_n} shared co-holder ${c.cohold_n === 1 ? "account" : "accounts"}`;
  document.getElementById("cdKpis").innerHTML = `
    <div class="cd-kpi">
      <span>Linked Structures</span>
      <strong>${c.acct_n} ${c.acct_n === 1 ? "Account" : "Accounts"} · ${c.struct_cards_n} ${c.struct_cards_n === 1 ? "Card" : "Cards"}</strong>
      <small>${c.own_cards_n} own ${c.own_cards_n === 1 ? "card" : "cards"}${c.coholders_n > 0 ? ` · ${c.coholders_n} co-${c.coholders_n === 1 ? "holder" : "holders"}` : " · no co-holders"}</small>
    </div>
    <div class="cd-kpi">
      <span>Monthly Spend &amp; Balance</span>
      <strong>${fmtChf(c.spend)}/mo</strong>
      <small>Balance: ${fmtChf(c.bal)} · ${esc(spendScope)}</small>
    </div>
    <div class="cd-kpi">
      <span>Credit Limit &amp; Utilization</span>
      <strong>${fmtChf(c.limit)}</strong>
      <small>Peak used: ${((c.util || 0) * 100).toFixed(0)}% · Min pay ratio: ${((c.payr || 0) * 100).toFixed(0)}% · Late: ${((c.late || 0) * 100).toFixed(0)}%</small>
    </div>
    <div class="cd-kpi">
      <span>Behavioral Profile, Card Product &amp; Wallet Token Flag</span>
      <div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:4px">${renderProductPill(c.card_product, c.upgrade_target_product)} ${segBadges} ${badge(c.pay)} ${badge(c.tr)} <span class="struct-tag ${c.token_used ? "owner" : ""}" title="${c.token_used ? `${(c.token_used_txns || 0).toLocaleString()} Token_used / ${(c.card_used_txns || 0).toLocaleString()} Card_used txns` : `0 Token_used txns · ${(c.card_used_txns || 0).toLocaleString()} Card_used txns`}">${c.token_used ? "Token_used" : "Card_used"}</span></div>
    </div>`;

  const cdAiEl = document.getElementById("cdAiStrategyPanel");
  if (cdAiEl) {
    const rCol = riskColorForLevel(c.risk_level);
    const heldProds = (c.card_products && c.card_products.length)
      ? c.card_products.map(p => renderProductPill(p, p === c.card_product ? c.upgrade_target_product : "")).join(" ")
      : renderProductPill(c.card_product, c.upgrade_target_product);
    cdAiEl.style.borderLeftColor = colOf(c.seg6);
    cdAiEl.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px">
        <div class="seg-ai-eyebrow" style="margin:0">Individual Customer AI Strategy &middot; Based on Active <code>cards.product</code></div>
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:11.5px;color:var(--muted)">
          <span>Held Product(s): ${heldProds}</span>
          <span>&middot; Upgrade Priority: <strong>1. Diamond &gt; 2. Gold &gt; 3. Silver &gt; 4. Classic</strong></span>
        </div>
      </div>
      <div class="seg-campaign-callout" style="margin-bottom:10px">
        <span class="seg-campaign-badge">&#9733; Suggested Campaign / Offer</span>
        <div class="seg-campaign-title">${esc(c.campaign_offer || "")}</div>
      </div>
      <div class="seg-ai-cards">
        <div class="seg-ai-card">
          <div class="ai-lbl">Risk</div>
          <div class="ai-txt" style="color:${c.risk_level === "opportunity" ? "var(--muted)" : rCol}">${esc(c.risk || c.risk_or_opportunity || "")}</div>
        </div>
        <div class="seg-ai-card">
          <div class="ai-lbl">Opportunity</div>
          <div class="ai-txt" style="color:${c.risk_level === "opportunity" ? "var(--ok)" : "var(--text)"}">${esc(c.opportunity || "")}</div>
        </div>
        <div class="seg-ai-card">
          <div class="ai-lbl">Retention / Upsell Strategy</div>
          <div class="ai-txt">${esc(c.retention_upsell_strategy || "")}</div>
        </div>
      </div>`;
  }

  const structs = c.structures || [];
  const hasCom = structs.some(s => s.struct_type === "COMMERCIAL");
  const hasProxyKost = structs.some(s => s.struct_type === "COMMERCIAL" && s.kost_source === "branch_proxy");
  document.getElementById("cdTreeNote").textContent = hasCom
    ? (hasProxyKost
      ? "Commercial supports up to 4 levels (L1 TLA → L2–L4 KOST → HAKA); branch_code used as L2 KOST proxy where explicit KOST columns are absent"
      : "Commercial multi-level hierarchy (L1 TLA → L2–L4 KOST → HAKA) — click any holder to pivot")
    : "Private hierarchy: L1 TLA → HAKA (Main) · 2.KA (Secondary) · ZUKA (Partner) — click any partner to pivot";

  const treeHtml = `
    <div class="st-root">
      <span>Customer: ${esc(c.name)}</span>
      <span class="mono" style="color:var(--accent)">${esc(c.cid)}</span>
      ${c.branch ? `<span class="struct-tag">${esc(c.branch)}</span>` : ""}
    </div>
    <div class="st-branches">
      ${structs.map((s, idx) => {
        const isHi = highlightAccountId && highlightAccountId === s.aid;
        const isCom = s.struct_type === "COMMERCIAL";
        const relTag = s.rel === "OWNER"
          ? `<span class="struct-tag owner">Owner</span>`
          : `<span class="struct-tag coholder">Co-Holder (Owner: <button type="button" class="drill-link" data-jump-cid="${esc(s.owner_cid)}" data-jump-aid="${esc(s.aid)}">${esc(s.owner_name)}</button>)</span>`;
        const cardById = new Map((s.cards || []).map(card => [card.id, card]));
        const diagramSvg = renderHierarchySvg(s, cardById);
        const innerTreeHtml = isCom
          ? renderKostNodesHtml(s.kost_tree || [], cardById, c.cid, s.aid)
          : renderPrivateCardGroupsHtml(s.cards || [], c.cid, s.aid);
        const depthTag = isCom
          ? `<span class="struct-tag warn" title="Commercial hierarchy supports up to 4 levels (L1 TLA -> L2..L4 KOST -> HAKA)">${s.hierarchy_depth}/${s.max_levels || 4} levels${s.kost_source === "branch_proxy" ? " · branch proxy" : ""}</span>`
          : `<span class="struct-tag">2 levels</span>`;
        return `<div class="st-branch">
          <div class="st-acct-node ${isHi ? "is-highlight" : ""}">
            <div class="st-acct-head">
              <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px">
                <span class="htag htag-tla">L1 &middot; TLA #${idx + 1}</span>
                <span class="mono" style="color:var(--accent);font-weight:700">${esc(s.tla_id || s.aid)}</span>
                ${s.tla_id && s.tla_id !== s.aid ? `<span class="mono" style="color:var(--muted)">(acct ${esc(s.aid)})</span>` : ""}
                <span class="struct-tag ${isCom ? "warn" : "multi"}">${isCom ? "COMMERCIAL" : "PRIVATE"}</span>
                ${depthTag}
                ${relTag}
                ${s.fp ? `<span class="struct-tag">${s.fp === "FULL" ? "Full-Pay" : "Min-Pay"}</span>` : ""}
                ${s.atype ? `<span class="struct-tag">Type ${esc(s.atype)}${s.atype_role ? " · " + esc(s.atype_role) : ""}</span>` : ""}
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:4px">${badge(s.seg6, s.seg6_c)} ${badge(s.pay, s.pay_c)} ${badge(s.tr, s.tr_c)}</div>
            </div>
            ${diagramSvg}
            ${innerTreeHtml || `<div class="st-cards-row"><span class="struct-tag">No cards linked</span></div>`}
          </div>
        </div>`;
      }).join("")}
    </div>`;
  const treeEl = document.getElementById("customerStructTree");
  treeEl.innerHTML = treeHtml;

  const listEl = document.getElementById("customerStructuresList");
  listEl.innerHTML = structs.map((s, idx) => {
    const isHi = highlightAccountId && highlightAccountId === s.aid;
    const isCom = s.struct_type === "COMMERCIAL";
    const flags = [];
    flags.push(renderHierarchyPills(s.struct_type, s.card_counts, s.kost_n, s.hierarchy_depth));
    if (s.fp) flags.push(`<span class="struct-tag">${s.fp === "FULL" ? "Full-Pay Contract" : "Min-Pay Contract"}</span>`);
    if (s.atype) flags.push(`<span class="struct-tag">Account Type ${esc(s.atype)}${s.atype_role ? " (" + esc(s.atype_role) + ")" : ""}</span>`);
    if (s.inst) flags.push(`<span class="struct-tag">Inst ${esc(s.inst)}</span>`);
    if (s.dd) flags.push(`<span class="struct-tag owner">Direct Debit</span>`);
    if (s.ti) flags.push(`<span class="struct-tag multi">Travel Insurance</span>`);
    if (s.auto_st) flags.push(`<span class="struct-tag danger">Auto: ${esc(s.auto_st)}</span>`);
    if (s.man_st) flags.push(`<span class="struct-tag warn">Manual: ${esc(s.man_st)}</span>`);
    if (s.open_date) flags.push(`<span class="struct-tag">Opened ${esc(s.open_date)}</span>`);

    const ownerNote = s.rel === "OWNER"
      ? `<span class="struct-tag owner">Owned TLA</span>`
      : `<span class="struct-tag coholder">Co-Cardholder · Owner: <button type="button" class="drill-link" data-jump-cid="${esc(s.owner_cid)}" data-jump-aid="${esc(s.aid)}">${esc(s.owner_name)}</button></span>`;

    const cardRows = (s.cards || []).map(card => {
      const isSelf = card.cid === c.cid;
      const stCls = card.status === "READY" ? "owner" : (card.status === "BLOCKED" ? "danger" : "warn");
      const isDest = card.prod_status === "DEST" || card.plastic_st === "CANI";
      const plasCls = isDest ? "danger" : "owner";
      const holderCell = isSelf
        ? `<strong>${esc(card.holder)}</strong> <span class="struct-tag multi">This Customer</span>`
        : `<button type="button" class="drill-link" data-jump-cid="${esc(card.cid)}" data-jump-aid="${esc(s.aid)}">${esc(card.holder)}</button> <span class="mono" style="color:var(--muted)">${esc(card.cid)}</span>`;
      const kostCell = isCom
        ? `<span class="htag htag-kost">${esc(card.kost_path || card.branch || "MAIN")}</span>${s.kost_source === "branch_proxy" ? ' <span class="st-level-note">(branch)</span>' : ""}`
        : `<span class="mono" style="color:var(--muted)">${esc(card.branch || "—")}</span>`;
      const styleNote = card.style === "COMG" ? ` <span class="htag htag-kost">COMG</span>` : (card.style ? ` <span class="struct-tag">${esc(card.style)}</span>` : "");
      const validTxt = (card.valid_from || card.valid_to) ? `${esc(card.valid_from || "—")} → ${esc(card.valid_to || "—")}` : "—";
      const totTxns = Number(card.total_txns ?? card.txns ?? 0);
      return `<tr>
        <td>${cardTypeBadge(card.card_type)}</td>
        <td class="mono">${esc(card.id)}</td>
        <td>${kostCell}</td>
        <td class="mono">${esc(card.plastic_id || "—")} <span class="struct-tag">#${esc(card.issue_nbr || "1")}</span></td>
        <td>${esc(card.prod)}${card.org ? " · " + esc(card.org) : ""}${styleNote}<div class="st-level-note">${validTxt}</div></td>
        <td><span class="struct-tag ${card.virt ? "virt" : ""}">${card.virt ? "Virtual" : "Physical"}</span> <span class="struct-tag ${plasCls}">${esc(card.prod_status || "PROD")}${card.plastic_st ? "/" + esc(card.plastic_st) : ""}</span> <span class="struct-tag ${stCls}">${esc(card.status)}</span></td>
        <td>${holderCell}</td>
        <td class="num">${fmtChf(card.limit)}</td>
        <td class="num"><strong>${totTxns} txns</strong> · ${fmtChf(card.spend)}${card.last_txn ? `<div class="st-level-note">last ${esc(card.last_txn)}</div>` : ""}</td>
      </tr>`;
    }).join("");

    return `<div class="struct-card ${isHi ? "is-highlight" : ""}" style="border-left-color:${colOf(s.seg6)}">
      <div class="struct-card-head">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px">
          <span class="htag htag-tla">L1 &middot; TLA #${idx + 1}</span>
          <span class="mono" style="color:var(--accent);font-weight:700">${esc(s.aid)}</span>
          <span class="struct-tag ${s.is_closed ? "warn" : "owner"}">${s.is_closed ? "CLOSED (CLOS)" : "OPEN"}</span>
          ${ownerNote}
          ${s.out ? '<span class="pill" style="background:#f43f5e22;color:var(--danger)">Unusual</span>' : ""}
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:5px">${badge(s.seg6, s.seg6_c)} ${badge(s.pay, s.pay_c)} ${badge(s.sp, s.sp_c)} ${badge(s.tr, s.tr_c)}</div>
      </div>
      <div class="struct-tags">${flags.join("")}</div>
      <div class="struct-card-metrics">
        <div><span>Monthly Spend</span><strong>${fmtChf(s.spend)}/mo</strong></div>
        <div><span>Credit Limit</span><strong>${fmtChf(s.limit)}</strong></div>
        <div><span>Current Balance</span><strong>${fmtChf(s.bal)}</strong></div>
        <div><span>Plastic Txns (via hash)</span><strong>${Number(s.plastic_txns || 0).toLocaleString()}</strong></div>
        <div><span>Acct-Level Txns (pay/fee)</span><strong>${Number(s.acct_level_txns || 0).toLocaleString()}</strong></div>
        <div><span>Used / Paid / Late</span><strong class="mono">${((s.util || 0) * 100).toFixed(0)}% · ${((s.payr || 0) * 100).toFixed(0)}% · ${((s.late || 0) * 100).toFixed(0)}%</strong></div>
      </div>
      ${renderPaymentHistoryStrip(s.ph)}
      <div class="acct-ai-strategy" style="margin:10px 0;padding:10px 12px;border-radius:8px;background:var(--surface-2, rgba(148,163,184,0.08));border:1px solid var(--border)">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px">
          <strong style="font-size:12px">Account Card-Product AI Recommendation (<code>cards.product</code>)</strong>
          <div>${renderProductPill(s.card_product, s.upgrade_target_product)}</div>
        </div>
        <div style="font-size:12px;margin-bottom:3px"><strong>Risk:</strong> <span style="color:${s.risk_level === "opportunity" ? "var(--muted)" : riskColorForLevel(s.risk_level)};font-weight:600">${esc(s.risk || s.risk_or_opportunity || "")}</span></div>
        <div style="font-size:12px;margin-bottom:3px"><strong>Opportunity:</strong> <span style="color:${s.risk_level === "opportunity" ? "var(--ok)" : "var(--text)"};font-weight:600">${esc(s.opportunity || "")}</span></div>
        <div style="font-size:12.5px;margin-bottom:3px"><strong>Suggested Campaign / Offer:</strong> <span style="color:var(--accent);font-weight:700">${esc(s.campaign_offer || "")}</span></div>
        <div style="font-size:12px;color:var(--muted)"><strong>Retention / Upsell Strategy:</strong> ${esc(s.retention_upsell_strategy || "")}</div>
      </div>
      ${s.why ? `<div class="struct-card-why"><strong>Classification rationale:</strong> ${esc(s.why)}${s.sec6 ? ` · <em>Secondary affinity: ${esc(s.sec6.split(", ").map(lbl).join(", "))}</em>` : ""}</div>` : ""}
      <div class="struct-cards-table">
        <table>
          <thead>
            <tr>
              <th>Card Type</th>
              <th>Card ID</th>
              <th>${isCom ? "KOST Level" : "Branch"}</th>
              <th>Plastic ID &amp; Issue</th>
              <th>Product / Style / Valid</th>
              <th>Form &amp; Plastic Status</th>
              <th>Cardholder</th>
              <th class="num">Card Limit</th>
              <th class="num">Plastic Txns &amp; Spend</th>
            </tr>
          </thead>
          <tbody>${cardRows || `<tr><td colspan="9" style="color:var(--muted)">No cards/plastics attached to this account.</td></tr>`}</tbody>
        </table>
      </div>
    </div>`;
  }).join("");

  const bindJumps = rootEl => {
    rootEl.querySelectorAll("[data-jump-cid]").forEach(btn => {
      btn.addEventListener("click", ev => {
        ev.stopPropagation();
        const targetCid = btn.dataset.jumpCid;
        const targetAid = btn.dataset.jumpAid || null;
        if (targetCid) openCustomerDrilldown(targetCid, targetAid, { jumpToCustomers: false });
      });
    });
  };
  bindJumps(treeEl);
  bindJumps(listEl);
}

let globalSearchHits = [];
let globalSearchActiveIdx = -1;

function closeGlobalSearchDropdown() {
  const drop = document.getElementById("globalCustomerSearchResults");
  const inp = document.getElementById("globalCustomerSearchInput");
  if (drop) drop.hidden = true;
  if (inp) inp.setAttribute("aria-expanded", "false");
  globalSearchActiveIdx = -1;
}

function selectGlobalSearchHit(hit) {
  if (!hit) return;
  if (hit.dsName && hit.dsName !== currentDs) {
    switchDataset(hit.dsName);
  }
  closeGlobalSearchDropdown();
  openCustomerDrilldown(hit.customer.cid, hit.focusAid || null, { jumpToCustomers: true });
}

function initGlobalCustomerSearch() {
  const wrap = document.getElementById("globalCustomerSearchWrap");
  const inp = document.getElementById("globalCustomerSearchInput");
  const drop = document.getElementById("globalCustomerSearchResults");
  if (!wrap || !inp || !drop) return;

  const renderDropdown = () => {
    const raw = inp.value.trim();
    if (!raw) {
      globalSearchHits = [];
      closeGlobalSearchDropdown();
      return;
    }
    let hits = searchCustomers({ q: raw }, DATA.datasets[currentDs]).map(h => ({ ...h, dsName: currentDs }));
    let totalMatches = hits.length;
    if (!hits.length && DATA.datasetOrder.length > 1) {
      for (const dsName of DATA.datasetOrder) {
        if (dsName === currentDs) continue;
        const other = searchCustomers({ q: raw }, DATA.datasets[dsName]);
        if (other.length) {
          totalMatches += other.length;
          other.slice(0, 4).forEach(h => hits.push({ ...h, dsName }));
        }
      }
    }
    globalSearchHits = hits.slice(0, 8);
    globalSearchActiveIdx = globalSearchHits.length === 1 ? 0 : -1;

    if (!globalSearchHits.length) {
      drop.innerHTML = `<div class="gsearch-empty">No customer matching "<strong>${esc(raw)}</strong>" by ID, name, first or last name.</div>`;
    } else {
      const itemsHtml = globalSearchHits.map((h, idx) => {
        const c = h.customer;
        const nameParts = (c.first_name || c.last_name)
          ? `${esc(c.first_name || "")} <strong>${esc(c.last_name || "")}</strong>`.trim()
          : `<strong>${esc(c.name)}</strong>`;
        const dsPill = h.dsName !== currentDs ? `<span class="struct-tag warn">${esc(h.dsName)}</span>` : "";
        const aidPill = h.focusAid ? `<span class="mono">acct ${esc(h.focusAid)}</span>` : "";
        return `<button type="button" class="gsearch-item ${idx === globalSearchActiveIdx ? "is-active" : ""}" role="option" data-gidx="${idx}">
          <div class="gsearch-top">
            <span>${nameParts}</span>
            <span class="gsearch-match-tag">${esc(h.matchLabel)}</span>
          </div>
          <div class="gsearch-sub">
            <span class="mono">${esc(c.cid)}</span>
            ${aidPill}
            ${dsPill}
            <span>&middot; ${c.acct_n} ${c.acct_n === 1 ? "acct" : "accts"} &middot; ${fmtChf(c.spend)}/mo</span>
            <span>&middot; ${esc(lbl(c.seg6))}</span>
          </div>
        </button>`;
      }).join("");
      const footerHtml = `<button type="button" class="gsearch-footer" id="globalSearchFilterAllBtn">Filter all ${totalMatches.toLocaleString()} matching in Customer Lookup &rarr;</button>`;
      drop.innerHTML = itemsHtml + footerHtml;
      drop.querySelectorAll(".gsearch-item").forEach(btn => {
        btn.onclick = () => selectGlobalSearchHit(globalSearchHits[Number(btn.dataset.gidx)]);
      });
      const allBtn = document.getElementById("globalSearchFilterAllBtn");
      if (allBtn) {
        allBtn.onclick = () => {
          const targetDs = globalSearchHits[0] && globalSearchHits[0].dsName;
          if (targetDs && targetDs !== currentDs) switchDataset(targetDs);
          closeGlobalSearchDropdown();
          applyFilter({ q: raw, idQ: "", firstQ: "", lastQ: "", view: "customers" }, { jumpToCustomers: true });
        };
      }
    }
    drop.hidden = false;
    inp.setAttribute("aria-expanded", "true");
  };

  inp.addEventListener("input", renderDropdown);
  inp.addEventListener("focus", () => { if (inp.value.trim()) renderDropdown(); });
  inp.addEventListener("keydown", e => {
    if (e.key === "ArrowDown" && globalSearchHits.length) {
      e.preventDefault();
      globalSearchActiveIdx = (globalSearchActiveIdx + 1) % globalSearchHits.length;
      drop.querySelectorAll(".gsearch-item").forEach((el, i) => el.classList.toggle("is-active", i === globalSearchActiveIdx));
    } else if (e.key === "ArrowUp" && globalSearchHits.length) {
      e.preventDefault();
      globalSearchActiveIdx = (globalSearchActiveIdx - 1 + globalSearchHits.length) % globalSearchHits.length;
      drop.querySelectorAll(".gsearch-item").forEach((el, i) => el.classList.toggle("is-active", i === globalSearchActiveIdx));
    } else if (e.key === "Enter") {
      const raw = inp.value.trim();
      if (!raw) return;
      e.preventDefault();
      if (globalSearchActiveIdx >= 0 && globalSearchHits[globalSearchActiveIdx]) {
        selectGlobalSearchHit(globalSearchHits[globalSearchActiveIdx]);
      } else if (globalSearchHits.length === 1 || (globalSearchHits[0] && globalSearchHits[0].score >= 95)) {
        selectGlobalSearchHit(globalSearchHits[0]);
      } else {
        const targetDs = globalSearchHits[0] && globalSearchHits[0].dsName;
        if (targetDs && targetDs !== currentDs) switchDataset(targetDs);
        closeGlobalSearchDropdown();
        applyFilter({ q: raw, idQ: "", firstQ: "", lastQ: "", view: "customers" }, { jumpToCustomers: true });
      }
    }
  });
  document.addEventListener("click", e => {
    if (!drop.hidden && !wrap.contains(e.target)) closeGlobalSearchDropdown();
  });
}

function openCustomerDrilldown(cid, focusAid = null, { jumpToCustomers = true } = {}) {
  const ds = DATA.datasets[currentDs];
  const { custMap } = getCustomerIndex(ds);
  if (!custMap.has(cid)) return false;
  activeCustomerId = cid;
  highlightAccountId = focusAid;
  if (jumpToCustomers) setTab("customers", { updateUrl: true, fromUser: true });
  renderCustomerDetail();
  renderExplorer();
  const view = document.getElementById("customerDetailView");
  if (view && !view.hidden) view.scrollIntoView({ behavior: "smooth", block: "start" });
  return true;
}
window.openCustomerDrilldown = openCustomerDrilldown;

function openCustomerByAccount(aid) {
  const target = String(aid || "").trim();
  if (!target) return false;
  const curIdx = getCustomerIndex(DATA.datasets[currentDs]);
  let foundCid = curIdx.acctToCid.get(target);
  if (!foundCid) {
    for (const dsName of DATA.datasetOrder) {
      if (dsName === currentDs) continue;
      const idx = getCustomerIndex(DATA.datasets[dsName]);
      const cid = idx.acctToCid.get(target);
      if (cid) {
        switchDataset(dsName);
        foundCid = cid;
        break;
      }
    }
  }
  if (foundCid) {
    return openCustomerDrilldown(foundCid, target, { jumpToCustomers: true });
  }
  applyFilter({ q: target }, { jumpToCustomers: true });
  return false;
}
window.openCustomerByAccount = openCustomerByAccount;

function renderExplorer() {
  const ds = DATA.datasets[currentDs];
  const p = ds.portfolio || {};
  const hierBar = document.getElementById("hierarchySummaryBar");
  if (hierBar) {
    const privTla = p.private_tla_count || 0;
    const comTla = p.commercial_tla_count || 0;
    const secN = p.second_card_count || 0;
    const zukaN = p.zuka_count || 0;
    const kostN = p.kost_count || 0;
    const openN = p.active_accounts_count ?? dsTotalAccounts(ds);
    const closedN = p.closed_accounts_count || 0;
    const totPlas = p.total_plastics || p.total_cards || 0;
    const prodPlas = p.active_plastics_count || 0;
    const destPlas = p.destroyed_plastics_count || 0;
    const txnPlas = p.plastics_with_txns_count || 0;
    const closedPct = ((closedN / Math.max(1, openN + closedN)) * 100).toFixed(1);
    hierBar.innerHTML = `
      <div class="hier-summary-group">
        <span class="htag htag-tla">TLA (0 direct cards)</span>
        <span><strong>${privTla.toLocaleString()}</strong> Private (&rarr; Acct &rarr; <span class="htag htag-haka">HAKA</span> <span class="htag htag-2ka">${secN} 2.KA</span> <span class="htag htag-zuka">${zukaN} ZUKA</span>)</span>
        <span>&middot;</span>
        <span><strong>${comTla.toLocaleString()}</strong> Commercial (&rarr; <span class="htag htag-kost">${kostN} KOST</span> &rarr; <span class="htag htag-haka">HAKA</span>)</span>
      </div>
      <div class="hier-summary-group">
        <span>Accounts: <strong style="color:var(--ok)">${openN.toLocaleString()} Open</strong> &middot; <strong>${closedN.toLocaleString()} Closed</strong> (${closedPct}%)</span>
        <span>&middot;</span>
        <span>Plastics: <strong>${totPlas.toLocaleString()}</strong> (${prodPlas} PROD / ${destPlas} DEST &middot; ${txnPlas} w/ txns)</span>
      </div>`;
  }

  const qRaw = document.getElementById("searchInput").value.trim();
  const idRaw = document.getElementById("fSearchId").value.trim();
  const firstRaw = document.getElementById("fFirstName").value.trim();
  const lastRaw = document.getElementById("fLastName").value.trim();
  const searchOpts = { q: qRaw, idQ: idRaw, firstQ: firstRaw, lastQ: lastRaw };
  const f6 = document.getElementById("fSeg6").value;
  const fr = document.getElementById("fRuleSeg").value;
  const fp = document.getElementById("fPay").value;
  const fs = document.getElementById("fSp").value;
  const ft = document.getElementById("fTr").value;
  const fcon = document.getElementById("fFp").value;
  const ftokEl = document.getElementById("fTokenFlag");
  const ftok = ftokEl ? ftokEl.value : "";
  const fcpEl = document.getElementById("fCardProd");
  const fcp = fcpEl ? fcpEl.value : "";
  const frtEl = document.getElementById("fRiskType");
  const frt = frtEl ? frtEl.value : "";
  const fst = document.getElementById("fStructType").value;
  const fast = document.getElementById("fAcctStatus").value;
  const fo = document.getElementById("fOut").checked;
  const fw = document.getElementById("fWatch").checked;
  const fh = document.getElementById("fHidden").checked;
  const fsilEl = document.getElementById("fSilent");
  const fsil = fsilEl ? fsilEl.checked : false;
  const fm = document.getElementById("fMulti").checked;
  const isCustView = explorerView === "customers" && Array.isArray(ds.customers) && ds.customers.length > 0;

  const matchRiskTypeFilter = rec => {
    if (!frt) return true;
    const rl = rec.risk_level || "opportunity";
    if (frt === "risk") return rl === "high_risk" || rl === "watch";
    if (frt === "high_risk") return rl === "high_risk";
    if (frt === "watch") return rl === "watch";
    if (frt === "opportunity") return rl === "opportunity";
    if (frt === "upgrade") return rl === "opportunity" && !!rec.upgrade_target_product;
    if (frt === "loyalty") return rl === "opportunity" && !rec.upgrade_target_product;
    return true;
  };

  const matchStructFilter = (stTypes, cardCounts, kostN) => {
    if (!fst) return true;
    const cc = cardCounts || { HAKA: 0, "2.KA": 0, ZUKA: 0 };
    if (fst === "PRIVATE") return stTypes.includes("PRIVATE");
    if (fst === "COMMERCIAL") return stTypes.includes("COMMERCIAL");
    if (fst === "HAS_2KA") return (cc["2.KA"] || 0) > 0;
    if (fst === "HAS_ZUKA") return (cc.ZUKA || 0) > 0;
    if (fst === "MULTI_KOST") return stTypes.includes("COMMERCIAL") && (kostN || 0) >= 2;
    return true;
  };

  let filtered = [];
  if (isCustView) {
    filtered = ds.customers.filter(c => {
      const structs = c.structures || [];
      const matchSeg6 = !f6 || c.seg6 === f6 || (c.all_seg6 || []).includes(f6);
      const matchRuleSeg = !fr || c.rule_seg === fr;
      const matchPay = !fp || c.pay === fp || structs.some(s => s.pay === fp);
      const matchSp = !fs || c.sp === fs || structs.some(s => s.sp === fs);
      const matchTr = !ft || c.tr === ft || structs.some(s => s.tr === ft);
      const matchFp = !fcon || (c.fp_codes || []).includes(fcon);
      const matchTok = !ftok || (ftok === "CARD_ONLY" ? !c.token_used : !!c.token_used);
      const matchProd = !fcp || c.card_product === fcp || (c.card_products || []).includes(fcp);
      const matchRt = matchRiskTypeFilter(c);
      const matchSt = matchStructFilter(c.struct_types || [], c.card_counts, c.kost_n);
      const matchAst = !fast || (fast === "OPEN" ? !c.all_closed : !!c.has_closed);
      const matchOut = !fo || c.out;
      const matchWatch = !fw || c.watch;
      const matchHidden = !fh || c.hidden;
      const matchSilent = !fsil || c.silent;
      const matchMulti = !fm || c.multi_struct;
      const matchQ = matchCustomerSearch(c, searchOpts);
      return matchSeg6 && matchRuleSeg && matchPay && matchSp && matchTr && matchFp && matchTok && matchProd && matchRt && matchSt && matchAst && matchOut && matchWatch && matchHidden && matchSilent && matchMulti && matchQ;
    });
  } else {
    filtered = ds.accounts.filter(a =>
      (!f6 || a.seg6 === f6) &&
      (!fr || a.rule_seg === fr) &&
      (!fp || a.pay === fp) &&
      (!fs || a.sp === fs) &&
      (!ft || a.tr === ft) &&
      (!fcon || a.fp === fcon) &&
      (!ftok || (ftok === "CARD_ONLY" ? !a.token_used : !!a.token_used)) &&
      (!fcp || a.card_product === fcp || (a.card_products || []).includes(fcp)) &&
      matchRiskTypeFilter(a) &&
      matchStructFilter([a.struct_type || "PRIVATE"], a.card_counts, a.kost_n) &&
      (!fast || (fast === "OPEN" ? !a.is_closed : !!a.is_closed)) &&
      (!fo || a.out) &&
      (!fw || isWatch(a)) &&
      (!fh || isHiddenRisk(a)) &&
      (!fsil || isSilentGood(a)) &&
      (!fm || a.multi_struct) &&
      matchAccountSearch(a, searchOpts)
    );
  }
  lastFiltered = filtered;

  const riskScore = x => (x.pay === "DELINQUENT_DISTRESSED" ? 3 : x.tr === "EMERGING_STRESS" ? 2 : x.tr === "SILENT_ATTRITION" ? 1 : 0);
  const isClosedItem = x => (isCustView ? !!x.all_closed : !!x.is_closed);
  filtered.sort((a, b) => {
    if (sortCol === "spend") return sortDir * (a.spend - b.spend);
    if (sortCol === "limit") return sortDir * (a.limit - b.limit);
    if (sortCol === "util") return sortDir * ((a.util || 0) - (b.util || 0));
    if (sortCol === "structs" && isCustView) return sortDir * ((a.acct_n * 10 + a.struct_cards_n) - (b.acct_n * 10 + b.struct_cards_n));
    // Keep active/open accounts ahead of already-closed (CLOS) accounts in default risk triage
    const cDiff = (isClosedItem(a) ? 1 : 0) - (isClosedItem(b) ? 1 : 0);
    if (cDiff !== 0) return cDiff;
    return (riskScore(b) - riskScore(a)) || ((b.acct_n || 1) - (a.acct_n || 1)) || (b.spend - a.spend);
  });

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  if (currentPage > totalPages) currentPage = totalPages;
  const startIdx = (currentPage - 1) * PAGE_SIZE;
  const shown = filtered.slice(startIdx, startIdx + PAGE_SIZE);
  const filtSpend = filtered.reduce((s, x) => s + x.spend, 0);
  const filtLimit = filtered.reduce((s, x) => s + x.limit, 0);
  const rangeTxt = filtered.length ? `${startIdx + 1}–${startIdx + shown.length}` : "0";
  const unitLbl = isCustView ? "customers" : "accounts";
  const multiCnt = filtered.filter(x => x.multi_struct).length;
  document.getElementById("explorerCount").textContent =
    `Showing ${rangeTxt} of ${filtered.length.toLocaleString()} matching ${unitLbl} (${multiCnt.toLocaleString()} multi-structure) · Monthly spend: ${fmtChf(filtSpend)} · Credit limits: ${fmtChf(filtLimit)} · Click any row to drill into Customer View`;

  const sBanner = document.getElementById("sampledBanner");
  if (ds.sampled) {
    sBanner.style.display = "block";
    sBanner.textContent = `Showing stratified sample of ${ds.accounts.length.toLocaleString()} of ${dsTotalAccounts(ds).toLocaleString()} accounts (all priority watchlist & unusual accounts included; portfolio KPIs reflect all ${dsTotalAccounts(ds).toLocaleString()}).`;
  } else {
    sBanner.style.display = "none";
  }

  const stLabels = {
    PRIVATE: "Private (TLA → HAKA/2.KA/ZUKA)",
    COMMERCIAL: "Commercial (TLA → KOST → HAKA)",
    HAS_2KA: "Has 2.KA",
    HAS_ZUKA: "Has ZUKA",
    MULTI_KOST: "Multi-KOST Commercial",
  };
  const chips = [];
  if (fast) chips.push(["Status: " + (fast === "OPEN" ? "Active / Open Only" : "Closed (CLOS) Only"), {ast:""}]);
  if (fst) chips.push(["Hierarchy: " + (stLabels[fst] || fst), {st:""}]);
  if (f6) chips.push(["Segment: " + lbl(f6), {seg6:""}]);
  if (fr) chips.push(["Rule Segment: " + lbl(fr), {ruleSeg:""}]);
  if (fp) chips.push(["Pay: " + lbl(fp), {pay:""}]);
  if (fs) chips.push(["Spend: " + lbl(fs), {sp:""}]);
  if (ft) chips.push(["Trend: " + lbl(ft), {tr:""}]);
  if (fcon) chips.push(["Contract: " + (fcon === "FULL" ? "Full-Pay" : "Min-Pay"), {fp:""}]);
  if (ftok) chips.push(["Token Flag: " + (ftok === "CARD_ONLY" ? "Not Using Wallet/Token (Card_used)" : "Using Wallet/Token (Token_used)"), {tokenFlag:""}]);
  if (fcp) chips.push([`Card Product: #${CARD_PRODUCT_RANKS[fcp] || ""} ${fcp}`, {cardProd:""}]);
  const rtLabels = {
    risk: "Type: Risks Only (High Risk & Watch)",
    high_risk: "Type: High Credit / Repayment Risk",
    watch: "Type: Churn & Balance Watch",
    opportunity: "Type: Opportunities Only",
    upgrade: "Type: Card Tier Upgrade Opportunities",
    loyalty: "Type: Loyalty & Wallet-Share Opportunities",
  };
  if (frt) chips.push([rtLabels[frt] || ("Type: " + frt), {riskType:""}]);
  if (fm) chips.push(["Multi-structure", {multi:false}]);
  if (fo) chips.push(["Unusual activity", {out:false}]);
  if (fw) chips.push(["Needs attention", {watch:false}]);
  if (fh) chips.push(["Full-Pay struggling", {hidden:false}]);
  if (fsil) chips.push(["Min-Pay paying full", {silent:false}]);
  if (qRaw) chips.push([`Search: "${qRaw}"`, {q:""}]);
  if (idRaw) chips.push([`ID: "${idRaw}"`, {idQ:""}]);
  if (firstRaw) chips.push([`First Name: "${firstRaw}"`, {firstQ:""}]);
  if (lastRaw) chips.push([`Last Name: "${lastRaw}"`, {lastQ:""}]);

  const chipBox = document.getElementById("activeChips");
  chipBox.innerHTML = chips.map(([txt], i) => `<span class="fchip" data-idx="${i}">${esc(txt)} &times;</span>`).join("") +
    (chips.length ? `<button class="btn-outline" id="clearFiltersBtn" style="padding:3px 9px;font-size:11px">Reset filters</button>` : "");
  chipBox.querySelectorAll(".fchip").forEach(el => {
    el.onclick = () => applyFilter(chips[Number(el.dataset.idx)][1], {jumpToCustomers:false});
  });
  const cb = document.getElementById("clearFiltersBtn");
  if (cb) cb.onclick = clearFilters;

  const headEl = document.getElementById("explorerHead");
  if (isCustView) {
    headEl.innerHTML = `<tr>
      <th>Customer</th>
      <th class="sortable" data-sort="structs">Hierarchy &amp; Structures &#8597;</th>
      <th>Card Product</th>
      <th>Customer Segment(s)</th>
      <th>How They Pay &amp; Trend</th>
      <th class="num sortable" data-sort="spend">Spend/mo &#8597;</th>
      <th class="num sortable" data-sort="limit">Limit &#8597;</th>
      <th class="num sortable" data-sort="util">Used / Paid / Late &#8597;</th>
      <th>Risk</th>
      <th>Opportunity</th>
      <th>Suggested Campaign / Offer</th>
      <th>Retention / Upsell Strategy</th>
    </tr>`;
  } else {
    headEl.innerHTML = `<tr>
      <th>TLA Account &amp; Owner</th>
      <th>Hierarchy</th>
      <th>Card Product</th>
      <th>Customer Segment</th>
      <th>How They Pay &amp; Trend</th>
      <th class="num sortable" data-sort="spend">Spend/mo &#8597;</th>
      <th class="num sortable" data-sort="limit">Limit &#8597;</th>
      <th class="num sortable" data-sort="util">Used / Paid / Late &#8597;</th>
      <th>Risk</th>
      <th>Opportunity</th>
      <th>Suggested Campaign / Offer</th>
      <th>Retention / Upsell Strategy</th>
    </tr>`;
  }
  headEl.querySelectorAll("th.sortable").forEach(th => {
    th.onclick = () => {
      const col = th.dataset.sort;
      if (sortCol === col) sortDir *= -1; else { sortCol = col; sortDir = -1; }
      currentPage = 1;
      renderExplorer();
    };
  });

  const bodyEl = document.getElementById("explorerBody");
  if (isCustView) {
    bodyEl.innerHTML = shown.map(c => {
      const stTypes = c.struct_types || ["PRIVATE"];
      const primaryType = stTypes.includes("COMMERCIAL") && !stTypes.includes("PRIVATE") ? "COMMERCIAL" : "PRIVATE";
      const hierPills = stTypes.length > 1
        ? `<span class="htag htag-tla">${c.acct_n} TLAs · PRIV+COM</span>` +
          ((c.kost_n || 0) > 0 ? `<span class="htag htag-kost">${c.kost_n} KOST</span>` : "") +
          ((c.card_counts && c.card_counts.HAKA) ? `<span class="htag htag-haka">${c.card_counts.HAKA} HAKA</span>` : "") +
          ((c.card_counts && c.card_counts["2.KA"]) ? `<span class="htag htag-2ka">${c.card_counts["2.KA"]} 2.KA</span>` : "") +
          ((c.card_counts && c.card_counts.ZUKA) ? `<span class="htag htag-zuka">${c.card_counts.ZUKA} ZUKA</span>` : "")
        : renderHierarchyPills(primaryType, c.card_counts, c.kost_n, Math.max(...(c.structures || []).map(s => s.hierarchy_depth || 2), 2));
      const extraTags = [];
      if (c.acct_n > 1 && stTypes.length === 1) extraTags.push(`<span class="struct-tag multi">${c.acct_n} TLAs</span>`);
      if (c.has_virtual) extraTags.push(`<span class="struct-tag virt">Virtual</span>`);
      extraTags.push(`<span class="struct-tag ${c.token_used ? "owner" : ""}" title="${c.token_used ? `${(c.token_used_txns || 0).toLocaleString()} Token_used txns` : `0 Token_used txns · ${(c.card_used_txns || 0).toLocaleString()} Card_used txns`}">${c.token_used ? "Token_used" : "Card_used"}</span>`);
      const extraSegs = (c.all_seg6 || []).slice(1).map(s => `<span class="sec-tag">+ ${esc(lbl(s))}</span>`).join(" ");
      const roleNote = c.owned_n === 0 && c.cohold_n > 0
        ? `<span class="struct-tag coholder">Co-Holder</span>`
        : (c.owned_n > 0 && c.cohold_n > 0 ? `<span class="struct-tag multi">Owner + Co-Holder</span>` : "");
      const extraProds = (c.card_products || []).filter(p => p !== c.card_product).map(p => `<span class="sec-tag">+ ${esc(p)}</span>`).join(" ");
      return `<tr class="drill-row ${activeCustomerId === c.cid ? "is-active" : ""}" data-cid="${esc(c.cid)}" tabindex="0">
        <td>
          <div class="cust-cell-name">${esc(c.name)} ${c.all_closed ? '<span class="struct-tag warn">CLOSED</span>' : ""} ${c.out ? '<span class="pill" style="background:#f43f5e22;color:var(--danger)">Unusual</span>' : ""}</div>
          <div class="cust-cell-sub"><span class="mono">${esc(c.cid)}</span>${c.branch ? `<span>· ${esc(c.branch)}</span>` : ""} ${roleNote}</div>
        </td>
        <td><div class="struct-tags">${hierPills}${extraTags.join("")}</div></td>
        <td><div>${renderProductPill(c.card_product, c.upgrade_target_product)}</div>${extraProds ? `<div style="margin-top:3px">${extraProds}</div>` : ""}</td>
        <td>${badge(c.seg6, c.seg6_c)}${extraSegs ? `<div>${extraSegs}</div>` : ""}</td>
        <td><div style="display:flex;flex-wrap:wrap;gap:4px">${badge(c.pay, c.pay_c)} ${badge(c.tr, c.tr_c)}</div></td>
        <td class="num">${fmtChf(c.spend)}</td>
        <td class="num">${fmtChf(c.limit)}</td>
        <td class="num mono" title="Peak Limit Used / Min Bill Paid / Max Late Cycles">${((c.util||0)*100).toFixed(0)}% · ${((c.payr||0)*100).toFixed(0)}% · ${((c.late||0)*100).toFixed(0)}%</td>
        <td style="white-space:normal;line-height:1.35;min-width:180px;font-size:11.5px;color:${c.risk_level === "opportunity" ? "var(--muted)" : riskColorForLevel(c.risk_level)};font-weight:${c.risk_level === "opportunity" ? "400" : "600"}">${esc(c.risk || "")}</td>
        <td style="white-space:normal;line-height:1.35;min-width:185px;font-size:11.5px;color:${c.risk_level === "opportunity" ? "var(--ok)" : "var(--text)"};font-weight:${c.risk_level === "opportunity" ? "600" : "400"}">${esc(c.opportunity || "")}</td>
        <td style="white-space:normal;line-height:1.35;min-width:195px;font-size:12px;font-weight:700;color:var(--accent)">${esc(c.campaign_offer || "")}</td>
        <td style="white-space:normal;line-height:1.35;min-width:205px;font-size:11.5px;color:var(--muted)">${esc(c.retention_upsell_strategy || "")} &middot; <button type="button" class="drill-link" data-open-cid="${esc(c.cid)}">360&deg; &rarr;</button></td>
      </tr>`;
    }).join("");
    bodyEl.querySelectorAll("tr.drill-row").forEach(tr => {
      const open = () => openCustomerDrilldown(tr.dataset.cid, null, { jumpToCustomers: false });
      tr.onclick = open;
      tr.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } };
    });
  } else {
    bodyEl.innerHTML = shown.map(a => {
      const secHtml = a.sec6
        ? `<div><span class="sec-tag" title="Secondary affinity">+ ${esc(a.sec6.split(", ").map(lbl).join(" · "))}</span></div>`
        : "";
      const hierPills = renderHierarchyPills(a.struct_type || "PRIVATE", a.card_counts, a.kost_n, a.hierarchy_depth || 2);
      const multiAcctPill = (a.cust_accts_n || 1) > 1 ? `<span class="struct-tag multi">${a.cust_accts_n} TLAs</span>` : "";
      return `<tr class="drill-row ${highlightAccountId === a.id ? "is-active" : ""}" data-cid="${esc(a.cid || "")}" data-aid="${esc(a.id)}" tabindex="0">
        <td>
          <div class="mono" style="font-weight:700">${esc(a.id)} ${a.is_closed ? '<span class="struct-tag warn">CLOSED</span>' : ""} ${a.out ? '<span class="pill" style="background:#f43f5e22;color:var(--danger)">Unusual</span>' : ''}</div>
          ${a.cid ? `<div class="cust-cell-sub"><button type="button" class="drill-link" data-open-cid="${esc(a.cid)}" data-open-aid="${esc(a.id)}">${esc(a.cname || a.cid)}</button></div>` : ""}
        </td>
        <td><div class="struct-tags">${hierPills}${multiAcctPill}</div></td>
        <td>${renderProductPill(a.card_product, a.upgrade_target_product)}</td>
        <td>${badge(a.seg6, a.seg6_c)}${secHtml}
          ${a.profile_change ? `<div class="cust-cell-sub">H1: ${esc(a.profiles_h1 || "—")}<br>H2: ${esc(a.profiles_h2 || "—")}<br>${esc(a.profile_change)}</div>` : ""}
        </td>
        <td><div style="display:flex;flex-wrap:wrap;gap:4px">${badge(a.pay, a.pay_c)} ${badge(a.sp, a.sp_c)} ${badge(a.tr, a.tr_c)}</div></td>
        <td class="num">${fmtChf(a.spend)}</td>
        <td class="num">${fmtChf(a.limit)}</td>
        <td class="num mono" title="Limit Used / Bill Paid / Late Cycles">${((a.util||0)*100).toFixed(0)}% · ${((a.payr||0)*100).toFixed(0)}% · ${((a.late||0)*100).toFixed(0)}%</td>
        <td style="white-space:normal;line-height:1.35;min-width:180px;font-size:11.5px;color:${a.risk_level === "opportunity" ? "var(--muted)" : riskColorForLevel(a.risk_level)};font-weight:${a.risk_level === "opportunity" ? "400" : "600"}" title="Behavioral rationale: ${esc(a.why || a.drv)}">${esc(a.risk || "")}</td>
        <td style="white-space:normal;line-height:1.35;min-width:185px;font-size:11.5px;color:${a.risk_level === "opportunity" ? "var(--ok)" : "var(--text)"};font-weight:${a.risk_level === "opportunity" ? "600" : "400"}">${esc(a.opportunity || "")}</td>
        <td style="white-space:normal;line-height:1.35;min-width:195px;font-size:12px;font-weight:700;color:var(--accent)">${esc(a.campaign_offer || "")}</td>
        <td style="white-space:normal;line-height:1.35;min-width:205px;font-size:11.5px;color:var(--muted)">${esc(a.retention_upsell_strategy || "")}</td>
      </tr>`;
    }).join("");
    bodyEl.querySelectorAll("tr.drill-row").forEach(tr => {
      const open = () => {
        if (tr.dataset.cid) openCustomerDrilldown(tr.dataset.cid, tr.dataset.aid || null, { jumpToCustomers: false });
      };
      tr.onclick = open;
      tr.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } };
    });
  }

  document.getElementById("pageInfo").textContent = `Page ${currentPage} of ${totalPages}`;
  document.getElementById("prevPageBtn").disabled = currentPage <= 1;
  document.getElementById("nextPageBtn").disabled = currentPage >= totalPages;
}

function exportFilteredCsv() {
  const ds = DATA.datasets[currentDs];
  const isCustView = explorerView === "customers" && Array.isArray(ds.customers) && ds.customers.length > 0;
  const escCsv = v => {
    let s = String(v ?? "");
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  let lines = [];
  if (isCustView) {
    const cols = ["customer_id","first_name","last_name","customer_name","branch_code","language_code","token_used","token_status","token_used_txns","card_used_txns","card_product","card_products_held","upgrade_target_product","risk","opportunity","risk_or_opportunity","campaign_offer","retention_upsell_strategy","structure_types","owned_accounts","coholder_accounts","total_linked_accounts","kost_count","haka_count","second_card_count","zuka_count","own_cards","total_structure_cards","coholders","multi_structure","structure_tags","primary_segment","all_segments","worst_payment_class","spend_persona","worst_trajectory_class","monthly_spend_chf","credit_limit_chf","current_balance_chf","peak_utilization","min_pay_ratio","max_late_rate","plain_reason"];
    lines = [cols.join(",")];
    lastFiltered.forEach(c => {
      const cc = c.card_counts || {};
      lines.push([c.cid,c.first_name||"",c.last_name||"",c.name,c.branch,c.lang,!!c.token_used,c.token_status||(c.token_used?"Token_used":"Card_used"),c.token_used_txns||0,c.card_used_txns||0,c.card_product||"Classic",(c.card_products||[]).join("; "),c.upgrade_target_product||"",c.risk||"",c.opportunity||"",c.risk_or_opportunity||"",c.campaign_offer||"",c.retention_upsell_strategy||"",(c.struct_types||[]).join("; "),c.owned_n,c.cohold_n,c.acct_n,c.kost_n||0,cc.HAKA||0,cc["2.KA"]||0,cc.ZUKA||0,c.own_cards_n,c.struct_cards_n,c.coholders_n,c.multi_struct,(c.struct_tags||[]).join("; "),c.seg6,(c.all_seg6||[]).join("; "),c.pay,c.sp,c.tr,c.spend,c.limit,c.bal,c.util,c.payr,c.late,c.why||""].map(escCsv).join(","));
    });
  } else {
    const cols = ["account_id","tla_id","structure_type","hierarchy_depth","kost_count","haka_count","second_card_count","zuka_count","customer_id","first_name","last_name","customer_name","account_type_code","token_used","token_status","token_used_txns","card_used_txns","cards_count","holders_count","customer_linked_accounts","multi_structure","customer_segment","segment_conf","secondary_segments","payment_class","payment_conf","spend_persona","spend_conf","trajectory_class","trajectory_conf","is_outlier","mean_cycle_spend_chf","credit_limit_chf","current_balance_chf","median_utilization","median_pay_ratio","full_pay_rate","missed_or_late_rate","pay_ratio_delta","spend_velocity_ratio","payment_history","fixed_payment_code","segment_code","product","card_product","upgrade_target_product","risk","opportunity","risk_or_opportunity","campaign_offer","retention_upsell_strategy","plain_reason","top_drivers"];
    lines = [cols.join(",")];
    lastFiltered.forEach(a => {
      const cc = a.card_counts || {};
      lines.push([a.id,a.tla_id||a.id,a.struct_type||"PRIVATE",a.hierarchy_depth||2,a.kost_n||0,cc.HAKA||0,cc["2.KA"]||0,cc.ZUKA||0,a.cid||"",a.first_name||"",a.last_name||"",a.cname||"",a.atype||"",!!a.token_used,a.token_status||(a.token_used?"Token_used":"Card_used"),a.token_used_txns||0,a.card_used_txns||0,a.cards_n||0,a.holders_n||1,a.cust_accts_n||1,!!a.multi_struct,a.seg6,a.seg6_c,a.sec6||"",a.pay,a.pay_c,a.sp,a.sp_c,a.tr,a.tr_c,a.out,a.spend,a.limit,a.bal||0,a.util,a.payr,a.fpr,a.late,a.pdel,a.svel,a.ph||"",a.fp,a.seg,a.prod,a.card_product||"Classic",a.upgrade_target_product||"",a.risk||"",a.opportunity||"",a.risk_or_opportunity||"",a.campaign_offer||"",a.retention_upsell_strategy||"",a.why||"",a.drv].map(escCsv).join(","));
    });
  }
  const blob = new Blob([lines.join("\n")], {type: "text/csv;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${currentDs.replace(/[^a-z0-9_-]+/gi, "_")}_${isCustView ? "customers" : "accounts"}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* ==================== TECHNICAL TAB RENDERERS ==================== */
function renderPCA() {
  const ds = DATA.datasets[currentDs];
  const canvas = document.getElementById("pcaCanvas");
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(300, Math.round(rect.width || 720));
  const H = 420;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const padL = 44, padR = 24, padT = 26, padB = 34;
  const xs = ds.accounts.map(a => a.pc1).slice().sort((a,b)=>a-b);
  const ys = ds.accounts.map(a => a.pc2).slice().sort((a,b)=>a-b);
  const q = (arr, p) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor(p * (arr.length - 1))))];
  const loX = q(xs, 0.01), hiX = q(xs, 0.99);
  const loY = q(ys, 0.01), hiY = q(ys, 0.99);
  const spanX = Math.max(0.5, hiX - loX), spanY = Math.max(0.5, hiY - loY);
  const minX = loX - 0.14 * spanX, maxX = hiX + 0.14 * spanX;
  const minY = loY - 0.14 * spanY, maxY = hiY + 0.14 * spanY;
  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

  const styles = getComputedStyle(document.documentElement);
  ctx.fillStyle = styles.getPropertyValue("--canvas-bg").trim();
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = styles.getPropertyValue("--grid-line").trim();
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (minY < 0 && maxY > 0) { ctx.moveTo(padL, sy(0)); ctx.lineTo(W - padR, sy(0)); }
  if (minX < 0 && maxX > 0) { ctx.moveTo(sx(0), padT); ctx.lineTo(sx(0), H - padB); }
  ctx.stroke();

  const labelFor = a => pcaAxis === "out" ? (a.out ? "OUTLIER" : "INLIER") : a[pcaAxis];
  const groups = {};
  ds.accounts.forEach(a => { const k = labelFor(a); (groups[k] = groups[k] || []).push(a); });

  Object.entries(groups).forEach(([k, pts]) => {
    if (pts.length < 6 || k === "INLIER" || k === "OUTLIER") return;
    if (pcaHighlight && pcaHighlight !== k) return;
    const pxs = pts.map(p => sx(p.pc1)), pys = pts.map(p => sy(p.pc2));
    const mx = pxs.reduce((s,v)=>s+v,0)/pts.length, my = pys.reduce((s,v)=>s+v,0)/pts.length;
    let a=0, b=0, d=0;
    for (let i=0; i<pts.length; i++) { const dx=pxs[i]-mx, dy=pys[i]-my; a+=dx*dx; b+=dx*dy; d+=dy*dy; }
    a /= pts.length; b /= pts.length; d /= pts.length;
    const disc = Math.sqrt(Math.max(0, (a-d)*(a-d) + 4*b*b));
    const l1 = Math.max(1, 0.5*(a+d+disc)), l2 = Math.max(1, 0.5*(a+d-disc));
    const angle = 0.5 * Math.atan2(2*b, a-d);
    ctx.save(); ctx.translate(mx, my); ctx.rotate(angle);
    ctx.beginPath(); ctx.ellipse(0, 0, Math.min(Math.sqrt(2.279*l1), W*0.42), Math.min(Math.sqrt(2.279*l2), H*0.42), 0, 0, Math.PI*2);
    const col = colOf(k);
    ctx.fillStyle = col + "16"; ctx.fill();
    ctx.strokeStyle = col + "88"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2; ctx.stroke();
    ctx.restore();
  });

  const sorted = ds.accounts.slice().sort((x, y) => (x.out !== y.out ? (x.out ? 1 : -1) : groups[labelFor(y)].length - groups[labelFor(x)].length));
  plottedPoints = [];
  const strokeInk = isLight() ? "#ffffff" : "#070d19";
  const ringInk = isLight() ? "#0f172a" : "#ffffff";

  sorted.forEach(a => {
    const k = labelFor(a);
    const px = sx(Math.max(minX, Math.min(maxX, a.pc1)));
    const py = sy(Math.max(minY, Math.min(maxY, a.pc2)));
    const active = !pcaHighlight || pcaHighlight === k;
    ctx.globalAlpha = active ? (a.out ? 0.98 : 0.68) : 0.10;
    ctx.fillStyle = colOf(k);
    ctx.beginPath(); ctx.arc(px, py, a.out ? 4.6 : 2.9, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = a.out ? ringInk : strokeInk; ctx.lineWidth = a.out ? 1.4 : 0.6; ctx.stroke();
    plottedPoints.push({ px, py, a });
  });
  ctx.globalAlpha = 1;

  ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  const pills = [];
  Object.entries(groups).forEach(([k, pts]) => {
    if (pts.length < 5 || k === "INLIER" || k === "OUTLIER") return;
    if (pcaHighlight && pcaHighlight !== k) return;
    const cx = sx(q(pts.map(p=>p.pc1).sort((u,v)=>u-v), 0.5));
    const cy = sy(q(pts.map(p=>p.pc2).sort((u,v)=>u-v), 0.5));
    const tag = `${lbl(k).split(" ")[0]} ${Math.round(100*pts.length/ds.accounts.length)}%`;
    const tw = ctx.measureText(tag).width + 12;
    pills.push({ k, cx: Math.max(padL + tw/2, Math.min(W - padR - tw/2, cx)), cy, oy: cy, tag, tw });
  });
  pills.sort((u, v) => u.cy - v.cy);
  for (let i = 1; i < pills.length; i++) {
    for (let j = 0; j < i; j++) {
      if (Math.abs(pills[i].cx - pills[j].cx) < (pills[i].tw + pills[j].tw) * 0.52 && (pills[i].cy - pills[j].cy) < 22) {
        pills[i].cy = pills[j].cy + 22;
      }
    }
    pills[i].cy = Math.min(H - padB - 12, pills[i].cy);
  }
  pills.forEach(p => {
    if (Math.abs(p.cy - p.oy) > 4) {
      ctx.strokeStyle = colOf(p.k) + "99"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(p.cx, p.oy); ctx.lineTo(p.cx, p.cy); ctx.stroke();
    }
    ctx.fillStyle = isLight() ? "rgba(255,255,255,0.92)" : "rgba(11,17,32,0.90)";
    ctx.strokeStyle = colOf(p.k); ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.roundRect(p.cx - p.tw/2, p.cy - 9, p.tw, 18, 9); ctx.fill(); ctx.stroke();
    ctx.fillStyle = colOf(p.k); ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(p.tag, p.cx, p.cy);
  });

  const poles = ds.pca_poles || {pc1:{pos:[],neg:[]}, pc2:{pos:[],neg:[]}};
  const ev = ds.cluster_quality.pca_explained_variance;
  const maxP = W < 700 ? 1 : 2;
  const poleTxt = arr => (arr || []).slice(0, maxP).map(niceFeat).join(", ");
  ctx.fillStyle = styles.getPropertyValue("--muted").trim();
  ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
  ctx.fillText(`↑ PC2 (${fmtPct(ev[1])}): ${poleTxt(poles.pc2.pos) || "PC2+"}`, padL, 15);
  ctx.fillText(`← ${poleTxt(poles.pc1.neg) || "PC1-"}`, padL, H - 10);
  ctx.textAlign = "right";
  ctx.fillText(`${poleTxt(poles.pc1.pos) || "PC1+"} → (PC1 ${fmtPct(ev[0])})`, W - padR, H - 10);

  const legend = document.getElementById("pcaLegend");
  const order = pcaAxis === "out" ? ["OUTLIER", "INLIER"] :
    (pcaAxis === "seg6" ? DATA.axes.customer_segment : pcaAxis === "sp" ? DATA.axes.spend_persona : pcaAxis === "pay" ? DATA.axes.payment_class : DATA.axes.trajectory_class);
  legend.innerHTML = order.filter(k => groups[k]).map(k =>
    `<span class="leg-chip ${pcaHighlight && pcaHighlight !== k ? 'dim' : ''}" data-lbl="${k}" role="button" tabindex="0">
      ${segIcon(k, 14, colOf(k))}${esc(lbl(k))} (${groups[k].length})
    </span>`
  ).join("");
  legend.querySelectorAll(".leg-chip").forEach(ch => {
    ch.onclick = () => { pcaHighlight = pcaHighlight === ch.dataset.lbl ? null : ch.dataset.lbl; renderPCA(); };
  });
}

(function bindPcaEvents() {
  const canvas = document.getElementById("pcaCanvas");
  const tip = document.getElementById("pcaTip");
  const findNearest = e => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 121;
    for (const pt of plottedPoints) {
      const d = (pt.px - mx) ** 2 + (pt.py - my) ** 2;
      if (d < bestD) { bestD = d; best = pt; }
    }
    return { best, rect };
  };
  let hoverRaf = 0, lastEvt = null;
  canvas.addEventListener("mousemove", e => {
    lastEvt = e;
    if (hoverRaf) return;
    hoverRaf = requestAnimationFrame(() => {
      hoverRaf = 0;
      if (!lastEvt) return;
      const { best, rect } = findNearest(lastEvt);
      if (!best) { tip.style.display = "none"; return; }
      const a = best.a;
      const custSub = a.cname ? `<div style="font-size:11px;color:var(--muted);margin-bottom:4px">Customer: <strong>${esc(a.cname)}</strong>${a.multi_struct ? ` · ${a.cards_n || 1} cards${a.holders_n > 1 ? ` · ${a.holders_n} holders` : ""}` : ""}</div>` : "";
      tip.innerHTML = `
        <div class="mono" style="color:var(--accent);font-weight:700;margin-bottom:2px">${esc(a.id)}</div>
        ${custSub}
        <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:6px">${badge(a.seg6, a.seg6_c)} ${badge(a.pay, a.pay_c)} ${badge(a.tr, a.tr_c)}</div>
        <div style="margin-bottom:4px">${esc(a.why || "")}</div>
        <div style="color:var(--muted)">Spend: <strong>${fmtChf(a.spend)}/mo</strong> · Limit: <strong>${fmtChf(a.limit)}</strong> · Click to open Customer View</div>`;
      tip.style.display = "block";
      tip.style.left = Math.min(rect.width - 335, Math.max(8, lastEvt.clientX - rect.left + 14)) + "px";
      tip.style.top = Math.max(8, lastEvt.clientY - rect.top - 20) + "px";
    });
  });
  canvas.addEventListener("mouseleave", () => { lastEvt = null; tip.style.display = "none"; });
  canvas.addEventListener("click", e => {
    const { best } = findNearest(e);
    if (!best) return;
    selectedAccountId = best.a.id;
    openCustomerByAccount(best.a.id);
  });
})();

function renderHeatmap(ds) {
  const rows = DATA.axes.payment_class, cols = DATA.axes.spend_persona;
  const cnt = {}, spend = {}, rowTot = {}, colTot = {};
  rows.forEach(r => { rowTot[r] = 0; cols.forEach(c => {
    const k = r + "|" + c;
    const cv = ds.heatmap.counts[k] || 0, sv = ds.heatmap.spend[k] || 0;
    cnt[k] = cv; spend[k] = sv; rowTot[r] += cv;
  }); });
  cols.forEach(c => { colTot[c] = rows.reduce((s, r) => s + cnt[r + "|" + c], 0); });
  const N = Math.max(1, dsTotalAccounts(ds));
  const maxCnt = Math.max(1, ...Object.values(cnt));
  const maxSp = Math.max(1, ...Object.values(spend));

  let html = `<table><thead><tr><th>Payment \\ Spend</th>${cols.map(c => `<th style="font-size:10.5px">${esc(lbl(c).split(" ")[0])}</th>`).join("")}</tr></thead><tbody>`;
  rows.forEach(r => {
    html += `<tr><td style="font-weight:600;white-space:nowrap"><span class="dot" style="background:${colOf(r)};margin-right:6px"></span>${esc(lbl(r))}</td>`;
    cols.forEach(c => {
      const o = cnt[r+"|"+c], sp = spend[r+"|"+c];
      let text = String(o), bg = "transparent", fg = "var(--muted)", tip = `${lbl(r)} × ${lbl(c)}: ${o} accts, ${fmtChf(sp)}/mo`;
      if (hmMode === "count") {
        const alpha = o === 0 ? 0.03 : 0.14 + 0.72 * (o / maxCnt);
        bg = `rgba(56,189,248,${alpha.toFixed(2)})`;
        fg = o === 0 ? "var(--muted)" : (alpha > 0.45 ? "#06131f" : "var(--text)");
      } else if (hmMode === "spend") {
        text = sp === 0 ? "0" : (sp >= 1000 ? Math.round(sp/1000) + "k" : Math.round(sp));
        const alpha = sp === 0 ? 0.03 : 0.14 + 0.72 * (sp / maxSp);
        bg = `rgba(167,139,250,${alpha.toFixed(2)})`;
        fg = sp === 0 ? "var(--muted)" : (alpha > 0.45 ? "#0b0719" : "var(--text)");
      } else {
        const exp = (rowTot[r] * colTot[c]) / N;
        const lift = (o + 0.5) / (exp + 0.5);
        text = o < 3 ? `(${lift.toFixed(1)}×)` : `${lift.toFixed(1)}×`;
        bg = o < 3 ? "rgba(148,163,184,0.08)" : (lift >= 1.4 ? `rgba(245,158,11,${Math.min(0.82, 0.25 + (lift-1.2)*0.25).toFixed(2)})` : "rgba(56,189,248,0.14)");
        fg = o < 3 ? "var(--muted)" : (lift >= 1.8 ? "#111827" : "var(--text)");
      }
      html += `<td class="hm-cell" data-pay="${r}" data-sp="${c}" style="background:${bg};color:${fg}" title="${esc(tip)}">${text}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  document.getElementById("heatmapBox").innerHTML = html;
  document.querySelectorAll("#heatmapBox .hm-cell").forEach(cell => {
    cell.onclick = () => applyFilter({seg6:"", pay: cell.dataset.pay, sp: cell.dataset.sp, tr:"", fp:"", out:false, watch:false, hidden:false});
  });
}

function renderAudit(ds) {
  const d = ds.diagnostics;
  const items = [
    ["Statement Units", d.statement_scale === 100 ? "100× Rappen → CHF" : "1× CHF"],
    ["Balance Units", d.balance_scale === 100 ? "100× Rappen → CHF" : "1× CHF"],
    ["Statement Math", fmtPct(d.statement_math_ok_rate)],
    ["Missing MCC", fmtPct(d.missing_mcc_rate_organic)],
    ["Unknown Txn Code", fmtPct(d.unknown_txn_type_rate)],
    ["Reversal Rate", fmtPct(d.reversal_rate)]
  ];
  document.getElementById("auditBox").innerHTML = items.map(([k,v]) => `<div><span>${k}</span><strong>${v}</strong></div>`).join("");
  const dropped = ds.adaptive_weights.dropped_features;
  const reasons = ds.adaptive_weights.drop_reasons || {};
  document.getElementById("droppedBox").innerHTML = dropped.length
    ? `Auto-dropped constant features (${dropped.length}): ${dropped.map(x => `<code>${esc(x)} (${esc(reasons[x] || "zero-var")})</code>`).join(" ")}`
    : `All behavioral features active (zero constant columns on this dataset).`;
}

function renderWeights(ds) {
  const ref = (refDs && refDs !== currentDs) ? DATA.datasets[refDs] : null;
  const w = ds.adaptive_weights.feature_weights;
  const rw = ref ? ref.adaptive_weights.feature_weights : null;
  const blocks = DATA.featureBlocks;

  document.getElementById("weightsGrid").innerHTML = Object.entries(blocks).map(([bname, cols]) => {
    const maxB = Math.max(0.01, ...cols.map(c => Math.max(w[c]||0, rw ? (rw[c]||0) : 0)));
    let cosTxt = `${cols.filter(c => (w[c]||0) > 0).length}/${cols.length} active`;
    if (rw) {
      let dot = 0, na = 0, nb = 0;
      cols.forEach(c => { const a=w[c]||0, b=rw[c]||0; dot+=a*b; na+=a*a; nb+=b*b; });
      const cos = (na > 0 && nb > 0) ? dot / (Math.sqrt(na)*Math.sqrt(nb)) : 0;
      cosTxt += ` · cos ${cos.toFixed(2)}`;
    }
    const rows = cols.map(c => {
      const val = w[c] || 0, rval = rw ? (rw[c] || 0) : null;
      const pct = (val / maxB) * 100;
      const refTick = rval !== null ? `<div class="wref" style="left:${((rval/maxB)*100).toFixed(1)}%"></div>` : "";
      const valStr = val === 0 ? "DROP" : val.toFixed(2);
      return `<div class="wrow">
        <span class="wname" title="${esc(c)}">${esc(niceFeat(c))}</span>
        <span class="wtrack"><span class="wfill" style="width:${pct.toFixed(1)}%;background:${val===0?'#475569':'var(--accent)'}"></span>${refTick}</span>
        <span class="wval" style="${val===0?'color:var(--warn)':''}">${valStr}</span>
      </div>`;
    }).join("");
    return `<div class="wblock"><div class="wblock-head"><h4>${bname.replace("_"," ")}</h4><span class="wcos">${cosTxt}</span></div>${rows}</div>`;
  }).join("");

  const box = document.getElementById("weightMatrixBox");
  if (DATA.datasetOrder.length <= 1) { box.innerHTML = ""; return; }
  const bNames = Object.keys(blocks);
  const refObj = DATA.datasets[refDs || DATA.datasetOrder[0]];
  let mHtml = `<div class="hint" style="margin-bottom:6px">Cross-Dataset Weight Adaptation (active features &amp; similarity vs <strong>${esc(refObj.name)}</strong>)</div><table><thead><tr><th>Dataset</th>${bNames.map(b=>`<th>${b.replace("_"," ")}</th>`).join("")}</tr></thead><tbody>`;
  DATA.datasetOrder.forEach(name => {
    const dObj = DATA.datasets[name];
    const dw = dObj.adaptive_weights.feature_weights, bw = refObj.adaptive_weights.feature_weights;
    mHtml += `<tr><td style="font-weight:${name===currentDs?700:500}">${esc(name)}</td>`;
    bNames.forEach(b => {
      const cols = blocks[b];
      const act = cols.filter(c => (dw[c]||0) > 0).length;
      let dot=0, na=0, nb=0;
      cols.forEach(c => { const x=dw[c]||0, y=bw[c]||0; dot+=x*y; na+=x*x; nb+=y*y; });
      const cos = (na > 0 && nb > 0) ? dot / (Math.sqrt(na)*Math.sqrt(nb)) : 0;
      const bg = (act / cols.length) < 0.5 ? "rgba(245,158,11,0.22)" : "rgba(16,185,129,0.14)";
      mHtml += `<td class="num" style="background:${bg}">${act}/${cols.length} · ${cos.toFixed(2)}</td>`;
    });
    mHtml += "</tr>";
  });
  mHtml += "</tbody></table>";
  box.innerHTML = mHtml;
}

function renderBenchmark() {
  const b = DATA.benchmark;
  if (!b) return;
  document.getElementById("benchmarkSection").style.display = "block";
  const gauges = [
    ["1.8× Inflation Scale Invariance", Math.min(b.scale_invariance_pay, b.scale_invariance_spend, b.scale_invariance_traj, b.scale_invariance_segment ?? 1)],
    ["Zero Contract Leakage", b.static_leakage_agreement],
    ["Dirty-Noise Invariance (6-Seg)", b.noise_invariance_segment ?? b.noise_invariance_spend],
    ["Dirty-Noise Invariance (Pay)", b.noise_invariance_pay],
    ["Dirty-Noise Invariance (Spend)", b.noise_invariance_spend],
    ["Dirty-Noise Invariance (Trend)", b.noise_invariance_traj]
  ];
  document.getElementById("invarianceGauges").innerHTML = `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px">` +
    gauges.map(([name, val]) => `<div style="background:var(--stat-bg);border:1px solid var(--border);border-radius:8px;padding:9px 12px">
      <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:5px"><span>${name}</span><strong style="color:var(--ok)">${fmtPct(val)}</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${(val*100).toFixed(1)}%;background:var(--ok)"></div></div>
    </div>`).join("") + `</div>`;

  const W = 780, rowH = 34, topPad = 24, leftPad = 145, rightPad = 24;
  const H = topPad + b.worlds.length * rowH + 22;
  const sx = v => leftPad + ((Math.max(0.45, Math.min(1.0, v)) - 0.45) / 0.55) * (W - leftPad - rightPad);
  const metrics = [
    ["segment_macro_f1", "6-Seg F1", "#10b981", -5],
    ["payment_macro_f1", "Pay F1", "#38bdf8", -2],
    ["payment_ari", "Pay ARI", "#0ea5e9", 4],
    ["spend_ari", "Spend ARI", "#a78bfa", -4],
    ["trajectory_macro_f1", "Trend F1", "#34d399", 5],
    ["attrition_recall", "Churn Rec", "#fbbf24", -1],
    ["emerging_stress_recall", "Stress Rec", "#fb7185", 2]
  ];
  let svg = `<svg style="width:100%;max-width:880px;height:auto;display:block" viewBox="0 0 ${W} ${H}">`;
  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(t => {
    const x = sx(t);
    svg += `<line x1="${x}" y1="${topPad-6}" x2="${x}" y2="${H-18}" stroke="var(--grid-line)" stroke-dasharray="${t===0.8?'4,3':''}"/>`;
    svg += `<text x="${x}" y="${H-4}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${(t*100).toFixed(0)}%</text>`;
  });
  b.worlds.forEach((w, i) => {
    const y = topPad + i * rowH + rowH/2;
    const vals = metrics.map(m => w[m[0]]);
    svg += `<text x="${leftPad-10}" y="${y}" text-anchor="end" dominant-baseline="middle" fill="var(--text)" font-size="11.5" font-weight="600">${esc(w.scenario)}</text>`;
    svg += `<line x1="${sx(Math.min(...vals))}" y1="${y}" x2="${sx(Math.max(...vals))}" y2="${y}" stroke="var(--muted)" stroke-width="2" opacity="0.45"/>`;
    metrics.forEach(([key, name, col, dy]) => {
      svg += `<circle cx="${sx(w[key])}" cy="${y + dy}" r="4.5" fill="${col}" stroke="var(--surface)" stroke-width="1.2"><title>${esc(w.scenario)} · ${esc(name)}: ${w[key].toFixed(3)}</title></circle>`;
    });
  });
  svg += "</svg>";
  const leg = metrics.map(([, name, col]) => `<span class="leg-chip" style="cursor:default"><span class="dot" style="background:${col}"></span>${name}</span>`).join("");
  document.getElementById("benchmarkDotPlot").innerHTML = svg + `<div class="legend" style="margin-top:4px">${leg}</div>`;

  let html = `<thead><tr>
    <th>Stress Scenario</th><th class="num">Accounts</th><th class="num">6-Seg F1</th><th class="num">Pay F1</th><th class="num">Pay ARI</th>
    <th class="num">Spend ARI</th><th class="num">Trend F1</th>
    <th class="num">Churn Rec/Prec</th><th class="num">Stress Rec/Prec</th>
  </tr></thead><tbody>`;
  b.worlds.forEach(w => {
    const ap = w.attrition_precision !== undefined ? fmtPct(w.attrition_precision) : "—";
    const sp = w.emerging_stress_precision !== undefined ? fmtPct(w.emerging_stress_precision) : "—";
    html += `<tr>
      <td style="font-weight:700">${esc(w.scenario)}</td>
      <td class="num">${w.n_accounts}</td>
      <td class="num" style="font-weight:700;color:var(--ok)">${(w.segment_macro_f1 ?? 0).toFixed(3)}</td>
      <td class="num">${w.payment_macro_f1.toFixed(3)}</td>
      <td class="num">${w.payment_ari.toFixed(3)}</td>
      <td class="num">${w.spend_ari.toFixed(3)}</td>
      <td class="num">${w.trajectory_macro_f1.toFixed(3)}</td>
      <td class="num">${fmtPct(w.attrition_recall)} / ${ap}</td>
      <td class="num">${fmtPct(w.emerging_stress_recall)} / ${sp}</td>
    </tr>`;
  });
  html += "</tbody>";
  document.getElementById("benchmarkTable").innerHTML = html;
}

function renderAll() {
  const ds = DATA.datasets[currentDs];
  const refTxt = (refDs && refDs !== currentDs) ? ` · Compared vs: ${refDs}` : "";
  document.getElementById("printMeta").textContent = `Dataset: ${currentDs}${refTxt} · Generated: ${new Date().toISOString().slice(0,16)}Z`;
  renderHeroAndKPIs(ds);
  renderCustomerSegments(ds);
  renderRiskAndOpportunityPanels(ds);
  renderSegmentProfilesTab(ds);
  renderRuleSegmentsTab(ds);
  renderAxes(ds);
  renderShiftStrip();
  renderAlluvial(ds);
  renderProfiles();
  renderCustomerDetail();
  renderExplorer();
  renderHeatmap(ds);
  renderAudit(ds);
  renderWeights(ds);
  if (activeTab === "technical") renderPCA();
}

initControls();
renderAll();
__LIVE_JS__
</script>
</body>
</html>
"""
