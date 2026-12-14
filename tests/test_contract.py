from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from hackathon.contract import EXPECTED_TABLES, DataContractError, load_dataset

SEED_ZIP = Path("/home/flapci/dataset/full_dataset.zip")


def _extract_seed(tmp_path: Path) -> Path:
    target = tmp_path / "seed"
    target.mkdir()
    with zipfile.ZipFile(SEED_ZIP) as zf:
        zf.extractall(target)
    return target


@pytest.mark.skipif(not SEED_ZIP.exists(), reason="seed dataset zip not present on host")
def test_load_seed_zip_normalizes_rappen_and_aligns_cycles() -> None:
    bundle = load_dataset(SEED_ZIP)
    d = bundle.diagnostics

    assert d.row_counts["customers.csv"] == 697
    assert d.row_counts["accounts.csv"] == 500
    assert d.row_counts["account_statements.csv"] == 6000
    assert d.row_counts["cleared_transactions.csv"] == 80446

    # Auto-detected Rappen (100x) -> CHF normalization
    assert d.statement_scale == 100.0
    assert d.balance_scale == 100.0
    assert d.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)

    # Check exact normalized CHF values for first account 026500D78F45022B
    acct = bundle.accounts.loc[bundle.accounts["account_id"] == "026500D78F45022B"].iloc[0]
    assert acct["credit_limit_amt"] == pytest.approx(5000.0)
    assert acct["current_balance_chf"] == pytest.approx(361.40)

    stmts = bundle.statements.loc[bundle.statements["account_id"] == "026500D78F45022B"]
    assert stmts["credit_limit_chf"].iloc[0] == pytest.approx(5000.0)

    # Birth dates parse in 1900s/2000s past; card valid_to parses into future
    cust0 = bundle.customers.loc[bundle.customers["customer_id"] == "0D48200E07CEF7B1"].iloc[0]
    assert cust0["birth_date_dt"] == pd.Timestamp("1983-08-01")
    card0 = bundle.cards.loc[bundle.cards["card_id"] == "0C57200BCC941D42"].iloc[0]
    assert card0["valid_to_date_dt"] == pd.Timestamp("2028-03-31")

    # Billing-cycle alignment captures virtually all on-statement transactions
    assert d.out_of_cycle_txn_rate < 0.05
    assert "statement_id" in bundle.transactions.columns
    assert "txn_role" in bundle.transactions.columns
    assert "posting_amount_clean" in bundle.transactions.columns
    assert "is_whale_spike" in bundle.transactions.columns
    assert d.whale_fence_chf > 0.0
    assert d.fx_share_organic > 0.05


@pytest.mark.skipif(not SEED_ZIP.exists(), reason="seed dataset zip not present on host")
def test_load_chf_exported_statements_auto_detects_scale_one(tmp_path: Path) -> None:
    d_dir = _extract_seed(tmp_path)

    # Convert statements and current_balance_amt from Rappen -> CHF (1x)
    stmt_p = d_dir / "account_statements.csv"
    stmt_df = pd.read_csv(stmt_p, dtype=str)
    for col in (
        "opening_balance_amt",
        "total_debits_amt",
        "total_credits_amt",
        "closing_balance_amt",
        "closing_min_payment_amt",
        "credit_limit_amt",
    ):
        stmt_df[col] = (pd.to_numeric(stmt_df[col]) / 100.0).map(lambda x: f"{x:.2f}")
    stmt_df.to_csv(stmt_p, index=False)

    acct_p = d_dir / "accounts.csv"
    acct_df = pd.read_csv(acct_p, dtype=str)
    acct_df["current_balance_amt"] = (
        pd.to_numeric(acct_df["current_balance_amt"]) / 100.0
    ).map(lambda x: f"{x:.2f}")
    acct_df.to_csv(acct_p, index=False)

    bundle = load_dataset(d_dir)
    assert bundle.diagnostics.statement_scale == 1.0
    assert bundle.diagnostics.balance_scale == 1.0
    acct = bundle.accounts.loc[bundle.accounts["account_id"] == "026500D78F45022B"].iloc[0]
    assert acct["current_balance_chf"] == pytest.approx(361.40, abs=0.01)


@pytest.mark.skipif(not SEED_ZIP.exists(), reason="seed dataset zip not present on host")
def test_ambiguous_monetary_scale_raises_contract_error(tmp_path: Path) -> None:
    d_dir = _extract_seed(tmp_path)
    stmt_p = d_dir / "account_statements.csv"
    stmt_df = pd.read_csv(stmt_p, dtype=str)
    # Corrupt statement credit_limit_amt to 7x accounts credit_limit_amt
    stmt_df["credit_limit_amt"] = (pd.to_numeric(stmt_df["credit_limit_amt"]) * 0.07).map(
        lambda x: f"{x:.2f}"
    )
    stmt_df.to_csv(stmt_p, index=False)

    with pytest.raises(DataContractError, match="scale"):
        load_dataset(d_dir)


@pytest.mark.skipif(not SEED_ZIP.exists(), reason="seed dataset zip not present on host")
def test_dirty_unknown_codes_missing_mcc_and_whale_spike_handled_gracefully(
    tmp_path: Path,
) -> None:
    d_dir = _extract_seed(tmp_path)
    txn_p = d_dir / "cleared_transactions.csv"
    txn_df = pd.read_csv(txn_p, dtype=str, keep_default_na=False)

    # Inject unknown txn_type_code, blank MCC on organic spend, and a CHF 50,000 whale spike
    retail_idx = txn_df.index[txn_df["txn_type_code"] == "1030"]
    txn_df.loc[retail_idx[0], "txn_type_code"] = "9999"
    txn_df.loc[retail_idx[1], "mcc"] = ""
    txn_df.loc[retail_idx[2], "posting_amount"] = "50000.00"
    txn_df.loc[retail_idx[2], "txn_amount"] = "50000.00"
    txn_df.to_csv(txn_p, index=False)

    bundle = load_dataset(d_dir)
    txns = bundle.transactions
    assert txns.loc[retail_idx[0], "txn_role"] == "unknown"
    assert txns.loc[retail_idx[1], "mcc_clean"] == "UNKNOWN"
    assert bool(txns.loc[retail_idx[2], "is_whale_spike"]) is True
    assert txns.loc[retail_idx[2], "posting_amount_clean"] < 50000.0
    assert bundle.diagnostics.unknown_txn_type_rate > 0.0
    assert bundle.diagnostics.missing_mcc_rate_organic > 0.0
    assert bundle.diagnostics.whale_spike_count >= 1


def test_missing_table_raises_contract_error(tmp_path: Path) -> None:
    empty_dir = tmp_path / "broken"
    empty_dir.mkdir()
    # Create only one table
    (empty_dir / "customers.csv").write_text(
        ",".join(EXPECTED_TABLES["customers.csv"]) + "\n", encoding="utf-8"
    )
    with pytest.raises(DataContractError, match="Missing required table"):
        load_dataset(empty_dir)


def test_missing_required_column_raises_contract_error(tmp_path: Path) -> None:
    if not SEED_ZIP.exists():
        pytest.skip("seed dataset zip not present on host")
    d_dir = _extract_seed(tmp_path)
    shutil.copyfile(d_dir / "customers.csv", d_dir / "customers.bak")
    cust_df = pd.read_csv(d_dir / "customers.csv", dtype=str)
    cust_df.drop(columns=["branch_code"]).to_csv(d_dir / "customers.csv", index=False)
    with pytest.raises(DataContractError, match="branch_code"):
        load_dataset(d_dir)
