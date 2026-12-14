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
        "delinq_status_flag",
    ),
    "spend_mix": (
        "spend_rank_pct",
        "ticket_rank_pct",
        "txn_freq_rank_pct",
        "active_cycle_rate",
        "mcc_groceries_dining_share",
        "mcc_travel_luxury_share",
        "mcc_ecom_subs_share",
        "mcc_business_share",
        "mcc_entropy",
    ),
    "channel_fx": (
        "fx_txn_share",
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

GROCERIES_DINING_GROUPS = {"10", "20", "60"}
TRAVEL_LUXURY_GROUPS = {"50", "51", "31"}
ECOM_SUBS_GROUPS = {"40", "80"}
BUSINESS_MCCS = {"4511", "7011", "7512", "5732", "4121", "4814", "5541", "5812"}


@dataclass(frozen=True)
class FeatureFrame:
    features: pd.DataFrame
    blocks: dict[str, tuple[str, ...]]
    profile_context: pd.DataFrame


def _theil_sen_slope(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    slopes: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append(float(values[j] - values[i]) / (j - i))
    return float(np.median(slopes)) if slopes else 0.0


def _normalized_entropy(weights: np.ndarray) -> float:
    pos = weights[weights > 0]
    if len(pos) <= 1:
        return 0.0
    p = pos / pos.sum()
    ent = float(-(p * np.log(p)).sum())
    return ent / float(np.log(len(pos)))


def extract_features(bundle: DatasetBundle) -> FeatureFrame:
    """Extract strictly behavioral, scale-invariant per-account features (zero static leakage)."""
    accounts = bundle.accounts.copy()
    stmts = bundle.statements.copy()
    txns = bundle.transactions.copy()
    cards = bundle.cards.copy()
    mcc_map = dict(
        zip(
            bundle.merchant_categories["mcc"],
            bundle.merchant_categories["mcc_group"],
            strict=False,
        )
    )

    acct_ids = list(accounts["account_id"])
    stmts = stmts.sort_values(["account_id", "period_end_date_dt", "statement_id"])

    # Pre-group statements and transactions by account_id for clean, fast per-account computation
    stmts_by_acct = {aid: grp for aid, grp in stmts.groupby("account_id", sort=False)}
    txns["mcc_group"] = txns["mcc_clean"].map(mcc_map).fillna("UNKNOWN")
    txns_by_acct = {aid: grp for aid, grp in txns.groupby("account_id", sort=False)}

    # Virtual card behavioral flag (pure channel capability, excludes product/segment)
    active_cards = cards[cards["card_status"] == "READY"]
    virtual_by_acct = (
        active_cards.groupby("account_id")["is_virtual"]
        .apply(lambda s: float((s == "1").any()))
        .to_dict()
        if not active_cards.empty
        else {}
    )

    # First pass: collect raw scale-dependent medians for within-dataset rank transforms
    raw_cycle_spend: dict[str, float] = {}
    raw_ticket_med: dict[str, float] = {}
    raw_txn_freq: dict[str, float] = {}
    records: list[dict[str, float]] = []

    acct_lookup = accounts.set_index("account_id")

    for aid in acct_ids:
        arow = acct_lookup.loc[aid]
        s_df = stmts_by_acct.get(aid)
        t_df = txns_by_acct.get(aid)
        n_cycles = len(s_df) if s_df is not None else 0

        # --- Payment discipline & utilization from statements ---
        if s_df is not None and n_cycles > 0:
            ob = s_df["opening_balance_chf"].to_numpy(dtype=float)
            cr = s_df["total_credits_chf"].to_numpy(dtype=float)
            cb = s_df["closing_balance_chf"].to_numpy(dtype=float)
            lim = np.maximum(s_df["credit_limit_chf"].to_numpy(dtype=float), 1e-6)
            stmt_ids = list(s_df["statement_id"])

            billed_mask = ob > (0.001 * lim)
            pay_ratios = np.where(billed_mask, np.clip(cr / np.maximum(ob, 1e-6), 0.0, 1.2), 1.0)
            billed_ratios = pay_ratios[billed_mask]

            full_pay_rate = float((billed_ratios >= 0.99).mean()) if len(billed_ratios) else 1.0
            median_pay_ratio = float(np.median(billed_ratios)) if len(billed_ratios) else 1.0
            revolving_cycle_rate = (
                float((billed_ratios < 0.95).mean()) if len(billed_ratios) else 0.0
            )

            utils = np.clip(cb / lim, 0.0, 2.0)
            median_util = float(np.median(utils))
            max_util = float(np.quantile(utils, 0.95))

            half = max(1, n_cycles // 2)
            # Payment ratio delta (H2 - H1) across billed cycles in each half
            h1_b = billed_mask[:half]
            h2_b = billed_mask[half:]
            h1_pr = float(pay_ratios[:half][h1_b].mean()) if h1_b.any() else 1.0
            h2_pr = float(pay_ratios[half:][h2_b].mean()) if h2_b.any() else 1.0
            pay_ratio_delta = h2_pr - h1_pr
            util_slope = float(utils[half:].mean() - utils[:half].mean())
        else:
            stmt_ids = []
            full_pay_rate = 1.0
            median_pay_ratio = 1.0
            revolving_cycle_rate = 0.0
            median_util = 0.0
            max_util = 0.0
            pay_ratio_delta = 0.0
            util_slope = 0.0

        # Payment history string (active chars excluding trailing Z pad)
        ph_raw = str(arow.get("payment_history", "") or "")
        ph_active = [ch for ch in ph_raw if ch != "Z"]
        n_late_chars = sum(1 for ch in ph_active if ch in {"1", "N"})
        missed_or_late_rate = (n_late_chars / len(ph_active)) if ph_active else 0.0
        delinq_flag = (
            1.0
            if (str(arow.get("auto_status_code", "")) == "DQPD" or missed_or_late_rate >= 0.40)
            else 0.0
        )

        # --- Transactions ---
        if t_df is not None and not t_df.empty:
            org = t_df[t_df["txn_role"] == "organic_spend"]
            n_org = len(org)
            n_cycles_eff = max(1, n_cycles)

            # Interest & late fees per cycle
            int_cycles = (
                t_df.loc[t_df["txn_type_code"] == "1010", "statement_id"].dropna().nunique()
            )
            fee_cycles = (
                t_df.loc[t_df["txn_type_code"] == "1060", "statement_id"].dropna().nunique()
            )
            pay_rev_cnt = int((t_df["txn_role"] == "payment_reversal").sum())
            spend_rev_cnt = int((t_df["txn_role"] == "spend_reversal").sum())

            interest_cycle_rate = min(1.0, int_cycles / n_cycles_eff)
            late_fee_cycle_rate = min(1.0, fee_cycles / n_cycles_eff)
            if pay_rev_cnt > 0:
                missed_or_late_rate = min(1.0, missed_or_late_rate + pay_rev_cnt / n_cycles_eff)

            if n_org > 0:
                org_amt = org["posting_amount_clean"].to_numpy(dtype=float)
                tot_org_amt = float(org_amt.sum())
                denom_amt = max(tot_org_amt, 1e-6)

                cash_mask = (org["txn_type_code"] == "1140") | (org["mcc_clean"] == "6011")
                gamb_mask = (org["txn_type_code"] == "1040") | (org["mcc_clean"] == "7995")
                cash_share = float(org.loc[cash_mask, "posting_amount_clean"].sum()) / denom_amt
                gamb_share = float(org.loc[gamb_mask, "posting_amount_clean"].sum()) / denom_amt
                cg_cycles = org.loc[cash_mask | gamb_mask, "statement_id"].dropna().nunique()
                cg_cycle_rate = min(1.0, cg_cycles / n_cycles_eff)

                # MCC mix shares
                grp_sums = org.groupby("mcc_group")["posting_amount_clean"].sum()
                groc_din_share = (
                    float(grp_sums.reindex(GROCERIES_DINING_GROUPS, fill_value=0.0).sum())
                    / denom_amt
                )
                trav_lux_share = (
                    float(grp_sums.reindex(TRAVEL_LUXURY_GROUPS, fill_value=0.0).sum()) / denom_amt
                )
                ecom_sub_share = (
                    float(grp_sums.reindex(ECOM_SUBS_GROUPS, fill_value=0.0).sum()) / denom_amt
                )
                biz_mask = org["mcc_clean"].isin(BUSINESS_MCCS)
                biz_share = float(org.loc[biz_mask, "posting_amount_clean"].sum()) / denom_amt
                known_grp = grp_sums.drop(labels=["UNKNOWN"], errors="ignore").to_numpy(dtype=float)
                mcc_entropy = _normalized_entropy(known_grp)

                fx_share = float((org["txn_currency"] != "756").mean())
                dcc_share = float((org["dcc_flag"] == "1").mean())
                twint_share = float((org["txn_type_code"] == "1160").mean())
                reversal_rate = min(1.0, spend_rev_cnt / n_org)
                whale_flag = float(org["is_whale_spike"].any())

                # Cycle-aligned organic spend & txn count series for trajectory
                if stmt_ids:
                    cyc_spend_s = (
                        org.groupby("statement_id")["posting_amount_clean"]
                        .sum()
                        .reindex(stmt_ids, fill_value=0.0)
                    )
                    cyc_cnt_s = (
                        org.groupby("statement_id")["posting_amount_clean"]
                        .count()
                        .reindex(stmt_ids, fill_value=0)
                    )
                    cyc_spend = cyc_spend_s.to_numpy(dtype=float)
                    cyc_cnt = cyc_cnt_s.to_numpy(dtype=float)
                    active_cycle_rate = float((cyc_cnt > 0).mean())

                    half = max(1, len(stmt_ids) // 2)
                    h1_sp = float(cyc_spend[:half].mean())
                    h2_sp = float(cyc_spend[half:].mean())
                    eps_sp = max(1e-6, 0.05 * (h1_sp + h2_sp))
                    spend_velocity = float(np.log((h2_sp + eps_sp) / (h1_sp + eps_sp)))

                    h1_cnt = float(cyc_cnt[:half].mean())
                    h2_cnt = float(cyc_cnt[half:].mean())
                    freq_velocity = (h2_cnt - h1_cnt) / max(1.0, h1_cnt)

                    mean_sp = float(cyc_spend.mean())
                    spend_slope_norm = (
                        _theil_sen_slope(cyc_spend / mean_sp) if mean_sp > 1e-6 else 0.0
                    )

                    # Late stress onset (H2 vs H1 increase in interest/late/cash/revolving)
                    h1_ids = set(stmt_ids[:half])
                    h2_ids = set(stmt_ids[half:])
                    stress_ids = set(
                        t_df.loc[
                            t_df["txn_type_code"].isin({"1010", "1060", "1140", "1040"}),
                            "statement_id",
                        ].dropna()
                    )
                    h1_stress = len(h1_ids & stress_ids) / max(1, len(h1_ids))
                    h2_stress = len(h2_ids & stress_ids) / max(1, len(h2_ids))
                    late_stress_onset = h2_stress - h1_stress
                else:
                    active_cycle_rate = 0.0
                    spend_velocity = 0.0
                    freq_velocity = 0.0
                    spend_slope_norm = 0.0
                    late_stress_onset = 0.0

                raw_cycle_spend[aid] = tot_org_amt / n_cycles_eff
                raw_ticket_med[aid] = float(np.median(org_amt))
                raw_txn_freq[aid] = n_org / n_cycles_eff
            else:
                cash_share = gamb_share = cg_cycle_rate = 0.0
                groc_din_share = trav_lux_share = ecom_sub_share = biz_share = mcc_entropy = 0.0
                fx_share = dcc_share = twint_share = reversal_rate = whale_flag = 0.0
                active_cycle_rate = spend_velocity = freq_velocity = spend_slope_norm = 0.0
                late_stress_onset = 0.0
                raw_cycle_spend[aid] = 0.0
                raw_ticket_med[aid] = 0.0
                raw_txn_freq[aid] = 0.0
        else:
            interest_cycle_rate = late_fee_cycle_rate = 0.0
            cash_share = gamb_share = cg_cycle_rate = 0.0
            groc_din_share = trav_lux_share = ecom_sub_share = biz_share = mcc_entropy = 0.0
            fx_share = dcc_share = twint_share = reversal_rate = whale_flag = 0.0
            active_cycle_rate = spend_velocity = freq_velocity = spend_slope_norm = 0.0
            late_stress_onset = 0.0
            raw_cycle_spend[aid] = 0.0
            raw_ticket_med[aid] = 0.0
            raw_txn_freq[aid] = 0.0

        records.append({
            "full_pay_rate": full_pay_rate,
            "median_pay_ratio": median_pay_ratio,
            "revolving_cycle_rate": revolving_cycle_rate,
            "missed_or_late_rate": missed_or_late_rate,
            "interest_cycle_rate": interest_cycle_rate,
            "late_fee_cycle_rate": late_fee_cycle_rate,
            "median_utilization": median_util,
            "max_utilization": max_util,
            "cash_advance_share": cash_share,
            "gambling_share": gamb_share,
            "cash_or_gambling_cycle_rate": cg_cycle_rate,
            "delinq_status_flag": delinq_flag,
            "spend_rank_pct": 0.0,  # filled via within-dataset percentile rank below
            "ticket_rank_pct": 0.0,
            "txn_freq_rank_pct": 0.0,
            "active_cycle_rate": active_cycle_rate,
            "mcc_groceries_dining_share": groc_din_share,
            "mcc_travel_luxury_share": trav_lux_share,
            "mcc_ecom_subs_share": ecom_sub_share,
            "mcc_business_share": biz_share,
            "mcc_entropy": mcc_entropy,
            "fx_txn_share": fx_share,
            "dcc_txn_share": dcc_share,
            "twint_txn_share": twint_share,
            "virtual_card_flag": virtual_by_acct.get(aid, 0.0),
            "reversal_rate": reversal_rate,
            "whale_spike_flag": whale_flag,
            "spend_velocity_ratio": spend_velocity,
            "freq_velocity_ratio": freq_velocity,
            "spend_slope_norm": spend_slope_norm,
            "pay_ratio_delta": pay_ratio_delta,
            "util_slope": util_slope,
            "late_stress_onset": late_stress_onset,
        })

    ordered_cols = [c for cols in FEATURE_BLOCKS.values() for c in cols]
    feat_df = pd.DataFrame(records, index=pd.Index(acct_ids, name="account_id"))

    # Within-dataset empirical percentile ranks (100% invariant to CHF inflation / scale shifts)
    feat_df["spend_rank_pct"] = pd.Series(raw_cycle_spend).reindex(acct_ids).rank(pct=True)
    feat_df["ticket_rank_pct"] = pd.Series(raw_ticket_med).reindex(acct_ids).rank(pct=True)
    feat_df["txn_freq_rank_pct"] = pd.Series(raw_txn_freq).reindex(acct_ids).rank(pct=True)
    feat_df = feat_df[ordered_cols].fillna(0.0)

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
            "product": main_product.reindex(acct_ids).fillna(""),
            "credit_limit_amt": acct_lookup["credit_limit_amt"],
            "mean_cycle_spend_chf": pd.Series(raw_cycle_spend).reindex(acct_ids),
            "mean_cycle_txns": pd.Series(raw_txn_freq).reindex(acct_ids),
        },
        index=pd.Index(acct_ids, name="account_id"),
    )

    return FeatureFrame(features=feat_df, blocks=FEATURE_BLOCKS, profile_context=profile_ctx)
