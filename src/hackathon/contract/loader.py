"""Loader, monetary unit normalizer, cycle aligner, denoiser, and drift diagnostics."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

from hackathon.contract.schema import (
    EXPECTED_TABLES,
    STATEMENT_MONEY_COLS,
    TXN_ROLE_MAP,
    TXN_SEMANTIC_MAP,
    DataContractError,
    resolve_txn_roles,
)
from hackathon.store.protocol import (
    CARD_USED_LABEL,
    DEFAULT_WALLET_TOKEN_RATE,
    EMPTY_WALLET_TOKENS,
    TOKEN_USED_LABEL,
    WalletIdAssigner,
)

MAX_ZIP_UNCOMPRESSED_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB zip-bomb guard

_LOCALE_MONTH_MAP: dict[str, str] = {
    # German
    "MÄRZ": "MAR",
    "MAERZ": "MAR",
    "MARZ": "MAR",
    "MÄR": "MAR",
    "MAER": "MAR",
    "JÄN": "JAN",
    "MAI": "MAY",
    "OKT": "OCT",
    "DEZ": "DEC",
    # French
    "FÉV": "FEB",
    "FEV": "FEB",
    "AVR": "APR",
    "JUIN": "JUN",
    "JUIL": "JUL",
    "AOÛT": "AUG",
    "AOUT": "AUG",
    # Italian
    "GEN": "JAN",
    "MAG": "MAY",
    "GIU": "JUN",
    "LUG": "JUL",
    "AGO": "AUG",
    "SET": "SEP",
    "OTT": "OCT",
    "DIC": "DEC",
}
_LOCALE_MONTH_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_LOCALE_MONTH_MAP, key=len, reverse=True)) + r")\b"
)
_SWISS_NUM_CHARS_RE = re.compile(r"['\u2019\u202f\u00a0\u2009 ,]")
_THOUSANDS_STRIP_RE = re.compile(r"['\u2019\u202f\u00a0\u2009 ]+")
_DATE_FORMATS: tuple[str, ...] = ("%d-%b-%y", "%Y-%m-%d", "%d.%m.%Y", "%d-%b-%Y")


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
    non_chf_posting_rate: float = 0.0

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


def _sniff_delimiter(header_line: str) -> str:
    """Auto-detect CSV delimiter on header line among `,`, `;`, and `\\t`."""
    counts = {sep: header_line.count(sep) for sep in (",", ";", "\t")}
    best_sep, best_count = max(counts.items(), key=lambda kv: kv[1])
    return best_sep if best_count > 0 else ","


def _resolve_zip_table_members(zf: zipfile.ZipFile) -> dict[str, str]:
    """Select the canonical CSV member for each table, ignoring `__MACOSX/` and `sample/`."""
    total_size = sum(info.file_size for info in zf.infolist())
    if total_size > MAX_ZIP_UNCOMPRESSED_BYTES:
        raise DataContractError(
            f"Archive uncompressed size ({total_size} bytes) exceeds "
            f"safety limit ({MAX_ZIP_UNCOMPRESSED_BYTES} bytes)"
        )

    candidates: dict[str, list[tuple[int, str]]] = {}
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        p = PurePosixPath(name)
        parts_lower = [part.lower() for part in p.parts]
        if "__macosx" in parts_lower:
            continue
        if "sample" in parts_lower[:-1]:
            continue
        if p.name.startswith("."):
            continue
        candidates.setdefault(p.name, []).append((len(p.parts), name))

    return {fname: min(paths)[1] for fname, paths in candidates.items()}


def _read_raw_tables(path: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = _resolve_zip_table_members(zf)
            for tbl, req_cols in EXPECTED_TABLES.items():
                if tbl not in names:
                    raise DataContractError(f"Missing required table in archive: {tbl}")
                member = names[tbl]
                with zf.open(member) as raw:
                    header = io.TextIOWrapper(raw, encoding="utf-8-sig").readline()
                sep = _sniff_delimiter(header)
                with zf.open(member) as raw:
                    df = pd.read_csv(
                        io.TextIOWrapper(raw, encoding="utf-8-sig"),
                        sep=sep,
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
            with fp.open("r", encoding="utf-8-sig") as fh:
                header = fh.readline()
            sep = _sniff_delimiter(header)
            df = pd.read_csv(fp, sep=sep, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            _validate_columns(tbl, df, req_cols)
            tables[tbl] = df
    else:
        raise DataContractError(f"Dataset path must be a CSV directory or .zip archive: {path}")
    return tables


def _validate_columns(table_name: str, df: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataContractError(f"Table {table_name} missing required column(s): {missing}")


def _to_float(
    series: pd.Series, *, col_name: str = "", max_bad_rate: float | None = None
) -> pd.Series:
    """Parse Swiss/ISO numeric strings (apostrophe/thin-space thousands, comma decimal)."""
    s = series.astype(str).str.strip()
    non_empty = s != ""
    if not non_empty.any():
        return pd.Series(np.nan, index=series.index, dtype=float)

    vals = s.where(non_empty, np.nan)
    needs_clean = non_empty & s.str.contains(_SWISS_NUM_CHARS_RE, regex=True)
    if needs_clean.any():
        sub = s.loc[needs_clean].str.replace(_THOUSANDS_STRIP_RE, "", regex=True)
        comma_decimal = sub.str.contains(",", regex=False) & ~sub.str.contains(".", regex=False)
        sub = sub.where(~comma_decimal, sub.str.replace(",", ".", regex=False))
        vals = vals.copy()
        vals.loc[needs_clean] = sub

    parsed = pd.to_numeric(vals, errors="coerce")
    if max_bad_rate is not None:
        n_non_empty = int(non_empty.sum())
        n_bad = int((non_empty & parsed.isna()).sum())
        bad_rate = n_bad / n_non_empty
        if bad_rate > max_bad_rate:
            raise DataContractError(
                f"Numeric parse failure rate {bad_rate:.2%} ({n_bad}/{n_non_empty}) "
                f"exceeds {max_bad_rate:.1%} threshold on column '{col_name}'"
            )
    return parsed


def _parse_dates(
    series: pd.Series,
    *,
    past_only: bool = False,
    ref_year: int = 2026,
    col_name: str = "",
    max_bad_rate: float | None = None,
) -> pd.Series:
    """Parse multi-format, multi-locale (EN/DE/FR/IT) date strings with century guard."""
    s = series.astype(str).str.strip()
    non_empty = s != ""
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if not non_empty.any():
        return parsed

    upper = s.where(non_empty, np.nan).str.upper()
    if upper.str.contains(_LOCALE_MONTH_RE, na=False).any():
        upper = upper.str.replace(
            _LOCALE_MONTH_RE,
            lambda m: _LOCALE_MONTH_MAP[m.group(0)],
            regex=True,
        )

    remaining = non_empty.copy()
    for fmt in _DATE_FORMATS:
        if not remaining.any():
            break
        attempt = pd.to_datetime(upper.loc[remaining], format=fmt, errors="coerce")
        ok = attempt.notna()
        if ok.any():
            ok_idx = attempt.index[ok]
            parsed.loc[ok_idx] = attempt.loc[ok]
            remaining.loc[ok_idx] = False

    if past_only:
        future_mask = parsed.notna() & (parsed.dt.year > ref_year)
        if future_mask.any():
            parsed.loc[future_mask] = parsed.loc[future_mask] - pd.DateOffset(years=100)

    if max_bad_rate is not None:
        n_non_empty = int(non_empty.sum())
        n_bad = int((non_empty & parsed.isna()).sum())
        bad_rate = n_bad / n_non_empty
        if bad_rate > max_bad_rate:
            raise DataContractError(
                f"Date parse failure rate {bad_rate:.2%} ({n_bad}/{n_non_empty}) "
                f"exceeds {max_bad_rate:.1%} threshold on column '{col_name}'"
            )
    return parsed


def _detect_statement_scale(accounts: pd.DataFrame, statements: pd.DataFrame) -> float:
    """Detect statement monetary unit scale (100=Rappen, 1=CHF) using latest statement per account."""
    if statements.empty or accounts.empty:
        return 100.0
    latest_stmts = (
        statements[["account_id", "statement_id", "period_end_date_dt", "statement_date_dt", "credit_limit_amt"]]
        .sort_values(
            ["account_id", "period_end_date_dt", "statement_date_dt", "statement_id"],
            kind="mergesort",
        )
        .drop_duplicates(subset=["account_id"], keep="last")
    )
    joined = latest_stmts[["account_id", "credit_limit_amt"]].merge(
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
    """Detect account balance scale allowing pending auth holds; falls back to statement scale."""
    active_cards = cards[cards["card_status"] == "READY"][["account_id", "available_amt"]]
    single = accounts[(accounts["number_active_cards"] == 1) & (accounts["current_balance_amt"] > 0)]
    joined = single[["account_id", "credit_limit_amt", "current_balance_amt"]].merge(
        active_cards, on="account_id", how="inner"
    )
    joined = joined.dropna(subset=["credit_limit_amt", "current_balance_amt", "available_amt"])
    joined = joined[joined["credit_limit_amt"] > 0]
    if joined.empty:
        return fallback_scale

    r_100 = (joined["available_amt"] + joined["current_balance_amt"] / 100.0) / joined[
        "credit_limit_amt"
    ]
    r_1 = (joined["available_amt"] + joined["current_balance_amt"]) / joined["credit_limit_amt"]

    med_100 = float(r_100.median())
    med_1 = float(r_1.median())
    valid_100 = 0.50 <= med_100 <= 1.02
    valid_1 = 0.50 <= med_1 <= 1.02

    if valid_100 and valid_1:
        res_100 = float((r_100 - 1.0).abs().median())
        res_1 = float((r_1 - 1.0).abs().median())
        if abs(res_100 - res_1) < 1e-6:
            return fallback_scale
        return 100.0 if res_100 < res_1 else 1.0
    if valid_100:
        return 100.0
    if valid_1:
        return 1.0
    return fallback_scale


def _align_transactions_to_cycles(
    transactions: pd.DataFrame, statements: pd.DataFrame
) -> pd.DataFrame:
    """Align transactions to statement billing cycles using `posting_date_dt` (fallback `txn_date_dt`)."""
    txns = transactions.copy()
    if txns.empty or statements.empty:
        txns["statement_id"] = pd.NA
        return txns

    txns["_orig_idx"] = np.arange(len(txns))
    txns["_align_dt"] = txns["posting_date_dt"].fillna(txns["txn_date_dt"])
    valid_mask = txns["_align_dt"].notna()
    valid_txns = txns.loc[valid_mask].sort_values("_align_dt", kind="mergesort")

    stmts = (
        statements[["account_id", "statement_id", "period_start_date_dt", "period_end_date_dt"]]
        .dropna(subset=["period_start_date_dt", "period_end_date_dt"])
        .drop_duplicates(subset=["statement_id"], keep="last")
        .sort_values(["period_start_date_dt", "account_id", "statement_id"], kind="mergesort")
    )

    if valid_txns.empty or stmts.empty:
        txns["statement_id"] = pd.NA
        return txns.drop(columns=["_orig_idx", "_align_dt"])

    aligned = pd.merge_asof(
        valid_txns,
        stmts,
        left_on="_align_dt",
        right_on="period_start_date_dt",
        by="account_id",
        direction="backward",
    )
    in_period = aligned["period_end_date_dt"].notna() & (
        aligned["_align_dt"] <= aligned["period_end_date_dt"]
    )
    aligned.loc[~in_period, "statement_id"] = pd.NA

    stmt_map = aligned.set_index("_orig_idx")["statement_id"]
    txns["statement_id"] = txns["_orig_idx"].map(stmt_map)
    return txns.drop(columns=["_orig_idx", "_align_dt"])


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


def resolve_wallet_ids(
    transactions: pd.DataFrame,
    *,
    token_rate: float = DEFAULT_WALLET_TOKEN_RATE,
    seed: int = 2026,
) -> pd.Series:
    """Resolve normalized `wallet_id` per transaction, backfilling legacy CSVs lacking `wallet_id`."""
    if transactions.empty:
        return pd.Series(dtype=str, index=transactions.index)
    if "wallet_id" in transactions.columns:
        raw_s = transactions["wallet_id"].fillna("").astype(str).str.strip()
        return raw_s.where(~raw_s.str.upper().isin(EMPTY_WALLET_TOKENS), "")

    assigner = WalletIdAssigner(token_rate=token_rate, seed=seed)
    tid_s = (
        transactions["transaction_id"].astype(str)
        if "transaction_id" in transactions.columns
        else pd.Series([str(i) for i in range(len(transactions))], index=transactions.index)
    )
    tcode_s = (
        transactions["txn_type_code"].astype(str).str.strip()
        if "txn_type_code" in transactions.columns
        else pd.Series("", index=transactions.index)
    )
    chash_s = (
        transactions["card_number_hash"].astype(str).str.strip()
        if "card_number_hash" in transactions.columns
        else pd.Series("", index=transactions.index)
    )
    tids = tid_s.to_numpy(dtype=str)
    tcodes = tcode_s.to_numpy(dtype=str)
    chashes = chash_s.to_numpy(dtype=str)
    order = np.argsort(tids, kind="mergesort")
    out = np.full(len(transactions), "", dtype=object)
    for pos in order:
        wid = assigner.assign_transaction(
            transaction_id=tids[pos],
            txn_type_code=tcodes[pos],
            card_number_hash=chashes[pos],
        )
        if wid is not None:
            out[pos] = wid
    return pd.Series(out, index=transactions.index, dtype=str)


def load_dataset(path: str | Path) -> DatasetBundle:
    """Load, validate, unit-normalize, cycle-align, and denoise a 7-table dataset."""
    src = Path(path)
    raw = _read_raw_tables(src)
    row_counts = {name: len(df) for name, df in raw.items()}

    # Pop tables immediately to avoid holding duplicate copies in RAM
    customers = raw.pop("customers.csv")
    accounts = raw.pop("accounts.csv")
    cards = raw.pop("cards.csv")
    statements = raw.pop("account_statements.csv")
    transactions = raw.pop("cleared_transactions.csv")
    merchant_categories = raw.pop("merchant_categories.csv")
    txn_type_codes = raw.pop("txn_type_codes.csv")

    # Enforce unique account_id primary key
    dup_mask = accounts["account_id"].duplicated(keep=False)
    if dup_mask.any():
        sample_dups = sorted(accounts.loc[dup_mask, "account_id"].unique().tolist())[:5]
        raise DataContractError(
            f"Duplicate account_id values detected in accounts.csv: {sample_dups}"
        )

    # Parse statement dates first to establish reference year cleanly
    for col in ("statement_date", "period_start_date", "period_end_date", "payment_due_date"):
        statements[f"{col}_dt"] = _parse_dates(
            statements[col], past_only=False, col_name=col, max_bad_rate=0.02
        )
    ref_year = (
        int(statements["statement_date_dt"].dt.year.max())
        if statements["statement_date_dt"].notna().any()
        else 2026
    )

    # Sort statements deterministically and deduplicate identical statement_ids
    statements = (
        statements.sort_values(
            ["account_id", "period_start_date_dt", "statement_id"], kind="mergesort"
        )
        .drop_duplicates(subset=["statement_id"], keep="last")
        .reset_index(drop=True)
    )

    customers["birth_date_dt"] = _parse_dates(
        customers["birth_date"], past_only=True, ref_year=ref_year, col_name="birth_date"
    )
    accounts["open_date_dt"] = _parse_dates(
        accounts["open_date"], past_only=True, ref_year=ref_year, col_name="open_date"
    )
    accounts["highest_payment_date_dt"] = _parse_dates(
        accounts["highest_payment_date"],
        past_only=True,
        ref_year=ref_year,
        col_name="highest_payment_date",
    )
    cards["issue_date_dt"] = _parse_dates(
        cards["issue_date"], past_only=True, ref_year=ref_year, col_name="issue_date"
    )
    cards["valid_from_date_dt"] = _parse_dates(
        cards["valid_from_date"], past_only=True, ref_year=ref_year, col_name="valid_from_date"
    )
    cards["valid_to_date_dt"] = _parse_dates(
        cards["valid_to_date"], past_only=False, col_name="valid_to_date"
    )
    cards["holder_birth_date_dt"] = _parse_dates(
        cards["holder_birth_date"],
        past_only=True,
        ref_year=ref_year,
        col_name="holder_birth_date",
    )
    transactions["txn_date_dt"] = _parse_dates(
        transactions["txn_date"], past_only=False, col_name="txn_date", max_bad_rate=0.02
    )
    transactions["posting_date_dt"] = _parse_dates(
        transactions["posting_date"], past_only=False, col_name="posting_date", max_bad_rate=0.02
    )

    # Numeric conversions (strict <=1% failure threshold on key money columns)
    for col in ("credit_limit_amt", "current_balance_amt"):
        accounts[col] = _to_float(accounts[col], col_name=col, max_bad_rate=0.01)
    for col in (
        "cash_limit_amt",
        "current_cycle_nbr",
        "preferred_cycle_day",
        "number_active_cards",
        "highest_payment_amt",
    ):
        accounts[col] = _to_float(accounts[col], col_name=col)

    for col in ("spending_limit_amt", "available_amt"):
        cards[col] = _to_float(cards[col], col_name=col, max_bad_rate=0.01)
    for col in ("cash_limit_amt", "transferable_credit_amt"):
        cards[col] = _to_float(cards[col], col_name=col)

    for col in STATEMENT_MONEY_COLS:
        statements[col] = _to_float(statements[col], col_name=col, max_bad_rate=0.01)

    for col in ("txn_amount", "posting_amount"):
        transactions[col] = _to_float(transactions[col], col_name=col, max_bad_rate=0.01)
    for col in ("markup_pct", "markup_amt", "exchange_rate"):
        transactions[col] = _to_float(transactions[col], col_name=col)

    # Canonicalize posting_amount magnitude (>=0) and expose signed amount (+DEBT / -CRED)
    raw_posting = transactions["posting_amount"]
    abs_posting = raw_posting.abs()
    dc_norm = transactions["debit_credit_code"].astype(str).str.strip().str.upper()
    transactions["posting_amount"] = abs_posting
    transactions["posting_amount_signed"] = np.where(
        dc_norm == "CRED",
        -abs_posting,
        np.where(dc_norm == "DEBT", abs_posting, raw_posting),
    )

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

    # Billing-cycle alignment via posting_date_dt (fallback txn_date_dt)
    transactions = _align_transactions_to_cycles(transactions, statements)

    # Dynamic role & semantic classification from txn_type_codes.csv (with TXN_ROLE_MAP fallback)
    role_map, semantic_map = resolve_txn_roles(txn_type_codes)
    full_role_map = {**TXN_ROLE_MAP, **role_map}
    full_semantic_map = {**TXN_SEMANTIC_MAP, **semantic_map}

    txn_codes_clean = transactions["txn_type_code"].astype(str).str.strip()
    transactions["txn_role"] = txn_codes_clean.map(full_role_map).fillna("unknown")
    transactions["txn_semantic"] = txn_codes_clean.map(full_semantic_map).fillna("unknown")
    transactions["mcc_clean"] = transactions["mcc"].astype(str).str.strip().replace("", "UNKNOWN")

    # Unknown DEBT txns with non-empty MCC stay role=="unknown" (accurate diagnostics)
    # while surfacing MCC-derived txn_semantic for downstream extractors.
    unk_debt_mcc = (
        (transactions["txn_role"] == "unknown")
        & (dc_norm == "DEBT")
        & (transactions["mcc_clean"] != "UNKNOWN")
    )
    if unk_debt_mcc.any():
        mcc_sub = transactions.loc[unk_debt_mcc, "mcc_clean"]
        transactions.loc[unk_debt_mcc, "txn_semantic"] = np.where(
            mcc_sub == "7995",
            "gambling",
            np.where(mcc_sub == "6011", "cash_advance", "retail"),
        )

    organic_mask = transactions["txn_role"] == "organic_spend"
    fence = _compute_whale_fence(transactions.loc[organic_mask, "posting_amount"])
    is_whale = organic_mask & (transactions["posting_amount"] > fence) & (fence > 0.0)
    transactions["is_whale_spike"] = is_whale
    transactions["posting_amount_clean"] = transactions["posting_amount"].where(~is_whale, fence)

    # Tokenized wallet_id resolution & Token_used / Card_used rule (Issues #24 & #26)
    transactions["wallet_id"] = resolve_wallet_ids(transactions)
    transactions["Token_used"] = transactions["wallet_id"] != ""
    transactions["token_status"] = np.where(
        transactions["Token_used"], TOKEN_USED_LABEL, CARD_USED_LABEL
    )

    # Diagnostics
    n_txns = len(transactions)
    n_organic = int(organic_mask.sum())
    mcc_expected_mask = organic_mask & transactions["txn_semantic"].isin(
        {"retail", "gambling", "cash_advance"}
    )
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

    txn_curr = transactions["txn_currency"].astype(str).str.strip().str.upper()
    post_curr = transactions["posting_currency"].astype(str).str.strip().str.upper()
    fx_share = (
        float((txn_curr[organic_mask] != post_curr[organic_mask]).mean())
        if n_organic > 0
        else 0.0
    )
    non_empty_post = post_curr != ""
    non_chf_posting_rate = (
        float((~post_curr[non_empty_post].isin({"756", "CHF"})).mean())
        if non_empty_post.any()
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
        non_chf_posting_rate=non_chf_posting_rate,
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
