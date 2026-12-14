"""Loader, monetary unit normalizer, cycle aligner, denoiser, and drift diagnostics."""

from __future__ import annotations

import io
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hackathon.contract.schema import (
    EXPECTED_TABLES,
    STATEMENT_MONEY_COLS,
    TXN_ROLE_MAP,
    DataContractError,
)


@dataclass(frozen=True)
class DatasetDiagnostics:
    row_counts: dict[str, int]
    statement_scale: float
    balance_scale: float
    statement_math_ok_rate: float
    missing_mcc_rate_organic: float
    unknown_txn_type_rate: float
    reversal_rate: float
    whale_spike_count: int
    whale_fence_chf: float
    out_of_cycle_txn_rate: float
    fx_share_organic: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetBundle:
    customers: pd.DataFrame
    accounts: pd.DataFrame
    cards: pd.DataFrame
    statements: pd.DataFrame
    transactions: pd.DataFrame
    merchant_categories: pd.DataFrame
    txn_type_codes: pd.DataFrame
    diagnostics: DatasetDiagnostics


def _read_raw_tables(path: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
            for tbl, req_cols in EXPECTED_TABLES.items():
                if tbl not in names:
                    raise DataContractError(f"Missing required table in archive: {tbl}")
                with zf.open(names[tbl]) as raw:
                    df = pd.read_csv(
                        io.TextIOWrapper(raw, encoding="utf-8"),
                        dtype=str,
                        keep_default_na=False,
                    )
                _validate_columns(tbl, df, req_cols)
                tables[tbl] = df
    elif path.is_dir():
        for tbl, req_cols in EXPECTED_TABLES.items():
            fp = path / tbl
            if not fp.exists():
                raise DataContractError(f"Missing required table in directory: {tbl}")
            df = pd.read_csv(fp, dtype=str, keep_default_na=False)
            _validate_columns(tbl, df, req_cols)
            tables[tbl] = df
    else:
        raise DataContractError(f"Dataset path must be a CSV directory or .zip archive: {path}")
    return tables


def _validate_columns(table_name: str, df: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataContractError(f"Table {table_name} missing required column(s): {missing}")


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace("", np.nan), errors="coerce")


def _parse_dd_mon_yy(
    series: pd.Series, *, past_only: bool = False, ref_year: int = 2026
) -> pd.Series:
    cleaned = series.replace("", np.nan)
    parsed = pd.to_datetime(cleaned, format="%d-%b-%y", errors="coerce")
    if past_only:
        future_mask = parsed.notna() & (parsed.dt.year > ref_year)
        if future_mask.any():
            parsed = parsed.where(
                ~future_mask,
                parsed - pd.DateOffset(years=100),
            )
    return parsed


def _detect_statement_scale(accounts: pd.DataFrame, statements: pd.DataFrame) -> float:
    joined = statements[["account_id", "credit_limit_amt"]].merge(
        accounts[["account_id", "credit_limit_amt"]],
        on="account_id",
        suffixes=("_stmt", "_acct"),
        how="inner",
    )
    valid = joined[(joined["credit_limit_amt_acct"] > 0) & (joined["credit_limit_amt_stmt"] > 0)]
    if valid.empty:
        return 100.0
    med = float((valid["credit_limit_amt_stmt"] / valid["credit_limit_amt_acct"]).median())
    if 90.0 <= med <= 110.0:
        return 100.0
    if 0.9 <= med <= 1.1:
        return 1.0
    raise DataContractError(
        f"Ambiguous statement monetary scale (median stmt/acct credit limit ratio={med:.3f}; "
        "expected ~1.0 for CHF or ~100.0 for Rappen)"
    )


def _detect_balance_scale(
    accounts: pd.DataFrame, cards: pd.DataFrame, fallback_scale: float
) -> float:
    active_cards = cards[cards["card_status"] == "READY"][["account_id", "available_amt"]]
    single = accounts[(accounts["number_active_cards"] == 1) & (accounts["current_balance_amt"] > 0)]
    joined = single[["account_id", "credit_limit_amt", "current_balance_amt"]].merge(
        active_cards, on="account_id", how="inner"
    )
    joined = joined.dropna(subset=["credit_limit_amt", "current_balance_amt", "available_amt"])
    joined = joined[joined["credit_limit_amt"] > 0]
    if joined.empty:
        return fallback_scale

    err_100 = (
        (
            joined["available_amt"]
            + joined["current_balance_amt"] / 100.0
            - joined["credit_limit_amt"]
        ).abs()
        / joined["credit_limit_amt"]
    ).median()
    err_1 = (
        (joined["available_amt"] + joined["current_balance_amt"] - joined["credit_limit_amt"]).abs()
        / joined["credit_limit_amt"]
    ).median()

    if err_100 <= 0.05 and err_100 < err_1:
        return 100.0
    if err_1 <= 0.05 and err_1 < err_100:
        return 1.0
    raise DataContractError(
        f"Ambiguous account current_balance_amt scale (rel err @100={err_100:.3f}, @1={err_1:.3f})"
    )


def _align_transactions_to_cycles(
    transactions: pd.DataFrame, statements: pd.DataFrame
) -> pd.DataFrame:
    txns = transactions.copy()
    if txns.empty or statements.empty:
        txns["statement_id"] = pd.NA
        return txns

    txns["_orig_idx"] = np.arange(len(txns))
    valid_mask = txns["txn_date_dt"].notna()
    valid_txns = txns.loc[valid_mask].sort_values("txn_date_dt")

    stmts = (
        statements[["account_id", "statement_id", "period_start_date_dt", "period_end_date_dt"]]
        .dropna(subset=["period_start_date_dt", "period_end_date_dt"])
        .sort_values("period_start_date_dt")
    )

    aligned = pd.merge_asof(
        valid_txns,
        stmts,
        left_on="txn_date_dt",
        right_on="period_start_date_dt",
        by="account_id",
        direction="backward",
    )
    in_period = aligned["period_end_date_dt"].notna() & (
        aligned["txn_date_dt"] <= aligned["period_end_date_dt"]
    )
    aligned.loc[~in_period, "statement_id"] = pd.NA

    stmt_map = aligned.set_index("_orig_idx")["statement_id"]
    txns["statement_id"] = txns["_orig_idx"].map(stmt_map)
    return txns.drop(columns=["_orig_idx"])


def _compute_whale_fence(organic_amounts: pd.Series) -> float:
    pos = organic_amounts[organic_amounts > 0].dropna()
    if pos.empty:
        return 0.0
    log_vals = np.log1p(pos.to_numpy(dtype=float))
    q1, q3 = np.quantile(log_vals, [0.25, 0.75])
    iqr = q3 - q1
    q995 = float(np.quantile(pos.to_numpy(dtype=float), 0.995))
    if iqr > 0:
        log_fence = float(np.expm1(q3 + 2.5 * iqr))
        return max(q995, log_fence)
    return max(q995, float(pos.median()) * 5.0)


def load_dataset(path: str | Path) -> DatasetBundle:
    """Load, validate, unit-normalize, cycle-align, and denoise a 7-table dataset."""
    src = Path(path)
    raw = _read_raw_tables(src)
    row_counts = {name: len(df) for name, df in raw.items()}

    customers = raw["customers.csv"].copy()
    accounts = raw["accounts.csv"].copy()
    cards = raw["cards.csv"].copy()
    statements = raw["account_statements.csv"].copy()
    transactions = raw["cleared_transactions.csv"].copy()
    merchant_categories = raw["merchant_categories.csv"].copy()
    txn_type_codes = raw["txn_type_codes.csv"].copy()

    # Parse statement dates first to establish reference year cleanly
    for col in ("statement_date", "period_start_date", "period_end_date", "payment_due_date"):
        statements[f"{col}_dt"] = _parse_dd_mon_yy(statements[col], past_only=False)
    ref_year = (
        int(statements["statement_date_dt"].dt.year.max())
        if statements["statement_date_dt"].notna().any()
        else 2026
    )

    customers["birth_date_dt"] = _parse_dd_mon_yy(
        customers["birth_date"], past_only=True, ref_year=ref_year
    )
    accounts["open_date_dt"] = _parse_dd_mon_yy(
        accounts["open_date"], past_only=True, ref_year=ref_year
    )
    accounts["highest_payment_date_dt"] = _parse_dd_mon_yy(
        accounts["highest_payment_date"], past_only=True, ref_year=ref_year
    )
    cards["issue_date_dt"] = _parse_dd_mon_yy(
        cards["issue_date"], past_only=True, ref_year=ref_year
    )
    cards["valid_from_date_dt"] = _parse_dd_mon_yy(
        cards["valid_from_date"], past_only=True, ref_year=ref_year
    )
    cards["valid_to_date_dt"] = _parse_dd_mon_yy(cards["valid_to_date"], past_only=False)
    cards["holder_birth_date_dt"] = _parse_dd_mon_yy(
        cards["holder_birth_date"], past_only=True, ref_year=ref_year
    )
    transactions["txn_date_dt"] = _parse_dd_mon_yy(transactions["txn_date"], past_only=False)
    transactions["posting_date_dt"] = _parse_dd_mon_yy(
        transactions["posting_date"], past_only=False
    )

    # Numeric conversions
    for col in (
        "credit_limit_amt",
        "cash_limit_amt",
        "current_cycle_nbr",
        "preferred_cycle_day",
        "number_active_cards",
        "current_balance_amt",
        "highest_payment_amt",
    ):
        accounts[col] = _to_float(accounts[col])

    for col in ("spending_limit_amt", "cash_limit_amt", "available_amt", "transferable_credit_amt"):
        cards[col] = _to_float(cards[col])

    for col in STATEMENT_MONEY_COLS:
        statements[col] = _to_float(statements[col])

    for col in ("txn_amount", "posting_amount", "markup_pct", "markup_amt", "exchange_rate"):
        transactions[col] = _to_float(transactions[col])

    # Auto-detect & normalize CHF vs Rappen
    stmt_scale = _detect_statement_scale(accounts, statements)
    bal_scale = _detect_balance_scale(accounts, cards, fallback_scale=stmt_scale)

    accounts["current_balance_chf"] = accounts["current_balance_amt"] / bal_scale
    for col in STATEMENT_MONEY_COLS:
        chf_col = col.removesuffix("_amt") + "_chf"
        statements[chf_col] = statements[col] / stmt_scale

    # Statement accounting reconciliation
    if not statements.empty:
        diff = (
            statements["opening_balance_chf"]
            + statements["total_debits_chf"]
            - statements["total_credits_chf"]
            - statements["closing_balance_chf"]
        ).abs()
        stmt_math_ok = float((diff <= 0.02).mean())
    else:
        stmt_math_ok = 1.0

    # Billing-cycle alignment
    transactions = _align_transactions_to_cycles(transactions, statements)

    # Denoising & role classification
    transactions["txn_role"] = transactions["txn_type_code"].map(TXN_ROLE_MAP).fillna("unknown")
    transactions["mcc_clean"] = transactions["mcc"].replace("", "UNKNOWN")

    organic_mask = transactions["txn_role"] == "organic_spend"
    fence = _compute_whale_fence(transactions.loc[organic_mask, "posting_amount"])
    is_whale = organic_mask & (transactions["posting_amount"] > fence) & (fence > 0.0)
    transactions["is_whale_spike"] = is_whale
    transactions["posting_amount_clean"] = transactions["posting_amount"].where(~is_whale, fence)

    # Diagnostics
    n_txns = len(transactions)
    n_organic = int(organic_mask.sum())
    # Organic txns that expect an MCC are retail/gambling/cash (TWINT 1160 legitimately has empty MCC)
    mcc_expected_mask = transactions["txn_type_code"].isin({"1030", "1040", "1140"})
    n_mcc_expected = int(mcc_expected_mask.sum())
    missing_mcc_rate = (
        float((transactions.loc[mcc_expected_mask, "mcc_clean"] == "UNKNOWN").mean())
        if n_mcc_expected > 0
        else 0.0
    )
    unknown_txn_rate = float((transactions["txn_role"] == "unknown").mean()) if n_txns else 0.0
    reversal_rate = (
        float(transactions["txn_role"].isin({"spend_reversal", "payment_reversal"}).mean())
        if n_txns
        else 0.0
    )
    out_of_cycle_rate = float(transactions["statement_id"].isna().mean()) if n_txns else 0.0
    fx_share = (
        float((transactions.loc[organic_mask, "txn_currency"] != "756").mean())
        if n_organic > 0
        else 0.0
    )

    diagnostics = DatasetDiagnostics(
        row_counts=row_counts,
        statement_scale=stmt_scale,
        balance_scale=bal_scale,
        statement_math_ok_rate=stmt_math_ok,
        missing_mcc_rate_organic=missing_mcc_rate,
        unknown_txn_type_rate=unknown_txn_rate,
        reversal_rate=reversal_rate,
        whale_spike_count=int(is_whale.sum()),
        whale_fence_chf=round(fence, 2),
        out_of_cycle_txn_rate=out_of_cycle_rate,
        fx_share_organic=fx_share,
    )

    return DatasetBundle(
        customers=customers,
        accounts=accounts,
        cards=cards,
        statements=statements,
        transactions=transactions,
        merchant_categories=merchant_categories,
        txn_type_codes=txn_type_codes,
        diagnostics=diagnostics,
    )
