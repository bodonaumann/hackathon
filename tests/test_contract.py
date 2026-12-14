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


# ---------------------------------------------------------------------------
# Wave 1 TDD: self-contained fixture builder & production ingestion tests
# ---------------------------------------------------------------------------


def _write_minimal_dataset(
    root: Path,
    *,
    sep: str = ",",
    bom: bool = False,
    overrides: dict[str, list[dict[str, str]]] | None = None,
) -> Path:
    """Create a minimal valid 7-table dataset in `root` with optional row overrides."""
    root.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, list[dict[str, str]]] = {
        "customers.csv": [
            {
                "customer_id": "C1",
                "first_name": "Anna",
                "family_name": "Meier",
                "birth_date": "01-AUG-68",
                "language_code": "DE",
                "gender_code": "F",
                "branch_code": "ZH",
                "main_contact_id": "M1",
            },
            {
                "customer_id": "C2",
                "first_name": "Luca",
                "family_name": "Rossi",
                "birth_date": "15-MAY-05",
                "language_code": "IT",
                "gender_code": "M",
                "branch_code": "TI",
                "main_contact_id": "M2",
            },
        ],
        "accounts.csv": [
            {
                "institution_code": "ABC",
                "account_type_code": "PRIV",
                "account_id": "A1",
                "customer_id": "C1",
                "credit_limit_amt": "5000.00",
                "cash_limit_amt": "1000.00",
                "current_cycle_nbr": "2",
                "preferred_cycle_day": "25",
                "number_active_cards": "1",
                "current_balance_amt": "100000",
                "auto_status_code": "NORM",
                "manual_status_code": "",
                "direct_debit_flag": "1",
                "open_date": "01-JAN-20",
                "payment_history": "000000",
                "highest_payment_date": "25-NOV-25",
                "highest_payment_amt": "1000.00",
                "guarantee_type_code": "",
                "fixed_payment_code": "FULL",
                "travel_insurance_flag": "0",
                "segment_code": "MASS",
            },
            {
                "institution_code": "ABC",
                "account_type_code": "PRIV",
                "account_id": "A2",
                "customer_id": "C2",
                "credit_limit_amt": "4000.00",
                "cash_limit_amt": "800.00",
                "current_cycle_nbr": "2",
                "preferred_cycle_day": "25",
                "number_active_cards": "1",
                "current_balance_amt": "50000",
                "auto_status_code": "NORM",
                "manual_status_code": "",
                "direct_debit_flag": "1",
                "open_date": "01-FEB-22",
                "payment_history": "000000",
                "highest_payment_date": "25-NOV-25",
                "highest_payment_amt": "500.00",
                "guarantee_type_code": "",
                "fixed_payment_code": "FULL",
                "travel_insurance_flag": "0",
                "segment_code": "MASS",
            },
        ],
        "cards.csv": [
            {
                "card_id": "K1",
                "account_id": "A1",
                "customer_id": "C1",
                "product": "CLASSIC",
                "card_organization_code": "MC",
                "card_number_hash": "H1",
                "pan": "****1111",
                "card_status": "READY",
                "plastic_status_code": "ACT",
                "plastic_id": "P1",
                "plastic_issue_nbr": "1",
                "plastic_style_code": "STD",
                "production_status_code": "OK",
                "issue_date": "01-JAN-23",
                "valid_from_date": "01-JAN-23",
                "valid_to_date": "31-DEC-28",
                "embosser_name": "ANNA MEIER",
                "currency_code": "756",
                "spending_limit_amt": "5000.00",
                "cash_limit_amt": "1000.00",
                "available_amt": "4000.00",
                "transferable_credit_amt": "0.00",
                "holder_first_name": "Anna",
                "holder_family_name": "Meier",
                "holder_birth_date": "01-AUG-68",
                "branch_code": "ZH",
                "secure3d_enrolled": "1",
                "is_virtual": "0",
                "money_send_flag": "0",
            },
            {
                "card_id": "K2",
                "account_id": "A2",
                "customer_id": "C2",
                "product": "CLASSIC",
                "card_organization_code": "MC",
                "card_number_hash": "H2",
                "pan": "****2222",
                "card_status": "READY",
                "plastic_status_code": "ACT",
                "plastic_id": "P2",
                "plastic_issue_nbr": "1",
                "plastic_style_code": "STD",
                "production_status_code": "OK",
                "issue_date": "01-JAN-23",
                "valid_from_date": "01-JAN-23",
                "valid_to_date": "31-DEC-28",
                "embosser_name": "LUCA ROSSI",
                "currency_code": "756",
                "spending_limit_amt": "4000.00",
                "cash_limit_amt": "800.00",
                "available_amt": "3500.00",
                "transferable_credit_amt": "0.00",
                "holder_first_name": "Luca",
                "holder_family_name": "Rossi",
                "holder_birth_date": "15-MAY-05",
                "branch_code": "TI",
                "secure3d_enrolled": "1",
                "is_virtual": "0",
                "money_send_flag": "0",
            },
        ],
        "account_statements.csv": [
            {
                "statement_id": "S1",
                "account_id": "A1",
                "statement_date": "25-NOV-25",
                "period_start_date": "26-OCT-25",
                "period_end_date": "25-NOV-25",
                "payment_due_date": "15-DEC-25",
                "currency_code": "756",
                "opening_balance_amt": "0",
                "total_debits_amt": "100000",
                "total_credits_amt": "0",
                "closing_balance_amt": "100000",
                "closing_min_payment_amt": "5000",
                "credit_limit_amt": "500000",
                "fixed_payment_code": "FULL",
                "statement_type_code": "REG",
            },
            {
                "statement_id": "S2",
                "account_id": "A1",
                "statement_date": "25-DEC-25",
                "period_start_date": "26-NOV-25",
                "period_end_date": "25-DEC-25",
                "payment_due_date": "15-JAN-26",
                "currency_code": "756",
                "opening_balance_amt": "100000",
                "total_debits_amt": "50000",
                "total_credits_amt": "100000",
                "closing_balance_amt": "50000",
                "closing_min_payment_amt": "5000",
                "credit_limit_amt": "500000",
                "fixed_payment_code": "FULL",
                "statement_type_code": "REG",
            },
        ],
        "cleared_transactions.csv": [
            {
                "transaction_id": "T1",
                "account_id": "A1",
                "txn_type_code": "1030",
                "txn_date": "10-NOV-25",
                "txn_currency": "756",
                "txn_amount": "120.50",
                "posting_currency": "756",
                "posting_amount": "120.50",
                "card_number_hash": "H1",
                "debit_credit_code": "DEBT",
                "mcc": "5411",
                "on_statement_flag": "1",
                "txn_time": "12:00:00",
                "txn_description": "MIGROS",
                "posting_date": "11-NOV-25",
                "markup_pct": "0",
                "markup_amt": "0",
                "exchange_rate": "1",
                "authorization_code": "A1",
                "merchant_id": "M1",
                "merchant_name": "Migros",
                "merchant_city": "Zurich",
                "merchant_country": "CH",
                "terminal_id": "TR1",
                "dcc_flag": "0",
            },
            {
                "transaction_id": "T2",
                "account_id": "A1",
                "txn_type_code": "1080",
                "txn_date": "05-DEC-25",
                "txn_currency": "756",
                "txn_amount": "1000.00",
                "posting_currency": "756",
                "posting_amount": "1000.00",
                "card_number_hash": "H1",
                "debit_credit_code": "CRED",
                "mcc": "",
                "on_statement_flag": "1",
                "txn_time": "08:00:00",
                "txn_description": "PAYMENT",
                "posting_date": "05-DEC-25",
                "markup_pct": "0",
                "markup_amt": "0",
                "exchange_rate": "1",
                "authorization_code": "",
                "merchant_id": "",
                "merchant_name": "",
                "merchant_city": "",
                "merchant_country": "",
                "terminal_id": "",
                "dcc_flag": "0",
            },
        ],
        "merchant_categories.csv": [
            {
                "mcc": "5411",
                "category_name": "Groceries",
                "mcc_group": "10",
                "group_name": "Grocery",
            },
            {
                "mcc": "7995",
                "category_name": "Betting",
                "mcc_group": "90",
                "group_name": "Gambling",
            },
            {
                "mcc": "6011",
                "category_name": "ATM",
                "mcc_group": "91",
                "group_name": "Cash",
            },
        ],
        "txn_type_codes.csv": [
            {
                "institution_code": "ABC",
                "txn_type_code": "1010",
                "description": "Debit Interest transaction",
                "type_group": "INTR",
                "debit_credit_code": "DEBT",
            },
            {
                "institution_code": "ABC",
                "txn_type_code": "1030",
                "description": "Retail Purchase Transaction",
                "type_group": "PRES",
                "debit_credit_code": "DEBT",
            },
            {
                "institution_code": "ABC",
                "txn_type_code": "1080",
                "description": "Account Payment",
                "type_group": "PYMT",
                "debit_credit_code": "CRED",
            },
        ],
    }
    if overrides:
        defaults.update(overrides)

    enc = "utf-8-sig" if bom else "utf-8"
    for tbl, cols in EXPECTED_TABLES.items():
        rows = defaults[tbl]
        lines = [sep.join(cols)]
        for r in rows:
            lines.append(sep.join(str(r.get(c, "")) for c in cols))
        (root / tbl).write_text("\n".join(lines) + "\n", encoding=enc)
    return root


def test_bom_semicolon_swiss_numbers_and_multilocale_dates(tmp_path: Path) -> None:
    d_dir = _write_minimal_dataset(
        tmp_path / "swiss_locale",
        sep=";",
        bom=True,
        overrides={
            "customers.csv": [
                {
                    "customer_id": "C1",
                    "first_name": "Anna",
                    "family_name": "Meier",
                    "birth_date": "01-AOÛT-68",
                    "language_code": "FR",
                    "gender_code": "F",
                    "branch_code": "GE",
                    "main_contact_id": "M1",
                },
                {
                    "customer_id": "C2",
                    "first_name": "Luca",
                    "family_name": "Rossi",
                    "birth_date": "1983-08-01",
                    "language_code": "IT",
                    "gender_code": "M",
                    "branch_code": "TI",
                    "main_contact_id": "M2",
                },
            ],
            "account_statements.csv": [
                {
                    "statement_id": "S1",
                    "account_id": "A1",
                    "statement_date": "25.12.2025",
                    "period_start_date": "26-NOV-2025",
                    "period_end_date": "25-DEZ-25",
                    "payment_due_date": "2026-01-15",
                    "currency_code": "756",
                    "opening_balance_amt": "0",
                    "total_debits_amt": "125'050",
                    "total_credits_amt": "0",
                    "closing_balance_amt": "125\u202f050",
                    "closing_min_payment_amt": "5'000",
                    "credit_limit_amt": "500'000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
            ],
            "cleared_transactions.csv": [
                {
                    "transaction_id": "T1",
                    "account_id": "A1",
                    "txn_type_code": "1030",
                    "txn_date": "11-DEZ-25",
                    "txn_currency": "756",
                    "txn_amount": "1'250,50",
                    "posting_currency": "756",
                    "posting_amount": "1'250,50",
                    "card_number_hash": "H1",
                    "debit_credit_code": "DEBT",
                    "mcc": "5411",
                    "on_statement_flag": "1",
                    "txn_time": "12:00:00",
                    "txn_description": "COOP",
                    "posting_date": "12-DEZ-25",
                    "markup_pct": "0",
                    "markup_amt": "0",
                    "exchange_rate": "1",
                    "authorization_code": "A1",
                    "merchant_id": "M1",
                    "merchant_name": "Coop",
                    "merchant_city": "Basel",
                    "merchant_country": "CH",
                    "terminal_id": "TR1",
                    "dcc_flag": "0",
                },
                {
                    "transaction_id": "T2",
                    "account_id": "A1",
                    "txn_type_code": "1030",
                    "txn_date": "15-MÄR-25",
                    "txn_currency": "756",
                    "txn_amount": "1\u202f000,25",
                    "posting_currency": "756",
                    "posting_amount": "1\u202f000,25",
                    "card_number_hash": "H1",
                    "debit_credit_code": "DEBT",
                    "mcc": "5411",
                    "on_statement_flag": "1",
                    "txn_time": "12:00:00",
                    "txn_description": "SBB",
                    "posting_date": "03-JUIN-25",
                    "markup_pct": "0",
                    "markup_amt": "0",
                    "exchange_rate": "1",
                    "authorization_code": "A2",
                    "merchant_id": "M2",
                    "merchant_name": "SBB",
                    "merchant_city": "Bern",
                    "merchant_country": "CH",
                    "terminal_id": "TR2",
                    "dcc_flag": "0",
                },
                {
                    "transaction_id": "T3",
                    "account_id": "A1",
                    "txn_type_code": "1030",
                    "txn_date": "12-OTT-25",
                    "txn_currency": "756",
                    "txn_amount": "45,00",
                    "posting_currency": "756",
                    "posting_amount": "45,00",
                    "card_number_hash": "H1",
                    "debit_credit_code": "DEBT",
                    "mcc": "5411",
                    "on_statement_flag": "1",
                    "txn_time": "12:00:00",
                    "txn_description": "CAFE",
                    "posting_date": "2025-12-10",
                    "markup_pct": "0",
                    "markup_amt": "0",
                    "exchange_rate": "1",
                    "authorization_code": "A3",
                    "merchant_id": "M3",
                    "merchant_name": "Cafe",
                    "merchant_city": "Lugano",
                    "merchant_country": "CH",
                    "terminal_id": "TR3",
                    "dcc_flag": "0",
                },
            ],
        },
    )

    bundle = load_dataset(d_dir)
    # Birth date century guard: 01-AOÛT-68 -> 1968-08-01; ISO 1983-08-01 stays 1983-08-01
    c1 = bundle.customers.loc[bundle.customers["customer_id"] == "C1"].iloc[0]
    c2 = bundle.customers.loc[bundle.customers["customer_id"] == "C2"].iloc[0]
    assert c1["birth_date_dt"] == pd.Timestamp("1968-08-01")
    assert c2["birth_date_dt"] == pd.Timestamp("1983-08-01")

    # Statement dates & Swiss formatted Rappen numbers parsed accurately
    st = bundle.statements.iloc[0]
    assert st["statement_date_dt"] == pd.Timestamp("2025-12-25")
    assert st["period_start_date_dt"] == pd.Timestamp("2025-11-26")
    assert st["period_end_date_dt"] == pd.Timestamp("2025-12-25")
    assert st["payment_due_date_dt"] == pd.Timestamp("2026-01-15")
    assert st["closing_balance_chf"] == pytest.approx(1250.50)

    # Transaction dates & Swiss amounts parsed accurately
    tx = bundle.transactions.set_index("transaction_id")
    assert tx.loc["T1", "txn_date_dt"] == pd.Timestamp("2025-12-11")
    assert tx.loc["T1", "posting_amount"] == pytest.approx(1250.50)
    assert tx.loc["T2", "txn_date_dt"] == pd.Timestamp("2025-03-15")
    assert tx.loc["T2", "posting_date_dt"] == pd.Timestamp("2025-06-03")
    assert tx.loc["T2", "posting_amount"] == pytest.approx(1000.25)
    assert tx.loc["T3", "txn_date_dt"] == pd.Timestamp("2025-10-12")
    assert tx.loc["T3", "posting_date_dt"] == pd.Timestamp("2025-12-10")
    assert tx.loc["T3", "statement_id"] == "S1"


def test_dynamic_custom_issuer_txn_type_codes_and_semantics(tmp_path: Path) -> None:
    from hackathon.contract.schema import TXN_ROLE_MAP, resolve_txn_roles

    assert TXN_ROLE_MAP["1050"] == "gaming_credit"

    custom_codes = [
        {"institution_code": "UBS", "txn_type_code": "P01", "description": "POS Purchase", "type_group": "PRES", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "G01", "description": "Online Casino Gambling", "type_group": "PRES", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "C01", "description": "ATM Cash Advance", "type_group": "PRES", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "T01", "description": "TWINT P2P Transfer", "type_group": "NO", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "Y01", "description": "Customer Payment", "type_group": "PYMT", "debit_credit_code": "CRED"},
        {"institution_code": "UBS", "txn_type_code": "YR1", "description": "Payment Reversal", "type_group": "PYMT", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "I01", "description": "Debit Interest Charge", "type_group": "INTR", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "I02", "description": "Credit Interest", "type_group": "INTR", "debit_credit_code": "CRED"},
        {"institution_code": "UBS", "txn_type_code": "F01", "description": "Late Reminder Fee", "type_group": "INTR", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "F02", "description": "Annual Membership Fee", "type_group": "INTR", "debit_credit_code": "DEBT"},
        {"institution_code": "UBS", "txn_type_code": "R01", "description": "Purchase Refund Reversal", "type_group": "NO", "debit_credit_code": "CRED"},
        {"institution_code": "UBS", "txn_type_code": "W01", "description": "Gaming Payout Credit", "type_group": "PYMT", "debit_credit_code": "CRED"},
    ]
    roles, semantics = resolve_txn_roles(pd.DataFrame(custom_codes))
    assert roles == {
        "P01": "organic_spend",
        "G01": "organic_spend",
        "C01": "organic_spend",
        "T01": "organic_spend",
        "Y01": "payment",
        "YR1": "payment_reversal",
        "I01": "fee_interest",
        "I02": "fee_interest",
        "F01": "fee_interest",
        "F02": "fee_interest",
        "R01": "spend_reversal",
        "W01": "gaming_credit",
    }
    assert semantics == {
        "P01": "retail",
        "G01": "gambling",
        "C01": "cash_advance",
        "T01": "twint",
        "Y01": "payment",
        "YR1": "payment_reversal",
        "I01": "debit_interest",
        "I02": "credit_interest",
        "F01": "late_fee",
        "F02": "membership_fee",
        "R01": "spend_reversal",
        "W01": "gaming_credit",
    }

    # End-to-end loader test with custom issuer codes + unknown DEBT code with MCC
    tx_rows = []
    base = {
        "account_id": "A1",
        "txn_date": "10-NOV-25",
        "txn_currency": "756",
        "txn_amount": "50.00",
        "posting_currency": "756",
        "posting_amount": "50.00",
        "card_number_hash": "H1",
        "on_statement_flag": "1",
        "txn_time": "12:00:00",
        "txn_description": "TEST",
        "posting_date": "11-NOV-25",
        "markup_pct": "0",
        "markup_amt": "0",
        "exchange_rate": "1",
        "authorization_code": "",
        "merchant_id": "",
        "merchant_name": "",
        "merchant_city": "",
        "merchant_country": "CH",
        "terminal_id": "",
        "dcc_flag": "0",
    }
    tx_rows.append({**base, "transaction_id": "T_P", "txn_type_code": "P01", "debit_credit_code": "DEBT", "mcc": "5411"})
    tx_rows.append({**base, "transaction_id": "T_T", "txn_type_code": "T01", "debit_credit_code": "DEBT", "mcc": ""})
    tx_rows.append({**base, "transaction_id": "T_UNK_MCC", "txn_type_code": "Z99", "debit_credit_code": "DEBT", "mcc": "7995"})
    tx_rows.append({**base, "transaction_id": "T_1050_FB", "txn_type_code": "1050", "debit_credit_code": "CRED", "mcc": ""})

    d_dir = _write_minimal_dataset(
        tmp_path / "custom_issuer",
        overrides={"txn_type_codes.csv": custom_codes, "cleared_transactions.csv": tx_rows},
    )
    bundle = load_dataset(d_dir)
    tx = bundle.transactions.set_index("transaction_id")
    assert tx.loc["T_P", "txn_role"] == "organic_spend"
    assert tx.loc["T_P", "txn_semantic"] == "retail"
    assert tx.loc["T_T", "txn_role"] == "organic_spend"
    assert tx.loc["T_T", "txn_semantic"] == "twint"
    # Unknown code keeps role=="unknown" (for diagnostics accuracy) while semantic hints MCC
    assert tx.loc["T_UNK_MCC", "txn_role"] == "unknown"
    assert tx.loc["T_UNK_MCC", "txn_semantic"] == "gambling"
    # Fallback to TXN_ROLE_MAP for 1050 when absent from txn_type_codes.csv
    assert tx.loc["T_1050_FB", "txn_role"] == "gaming_credit"
    assert tx.loc["T_1050_FB", "txn_semantic"] == "gaming_credit"
    assert bundle.diagnostics.unknown_txn_type_rate == pytest.approx(0.25)
    # TWINT has empty MCC legitimately, so missing_mcc_rate_organic should be 0.0
    assert bundle.diagnostics.missing_mcc_rate_organic == pytest.approx(0.0)


def test_posting_date_cycle_alignment_fallback_and_stmt_dedup(tmp_path: Path) -> None:
    d_dir = _write_minimal_dataset(
        tmp_path / "posting_align",
        overrides={
            "account_statements.csv": [
                # Out of order + duplicate statement_id S2
                {
                    "statement_id": "S2",
                    "account_id": "A1",
                    "statement_date": "25-DEC-25",
                    "period_start_date": "26-NOV-25",
                    "period_end_date": "25-DEC-25",
                    "payment_due_date": "15-JAN-26",
                    "currency_code": "756",
                    "opening_balance_amt": "100000",
                    "total_debits_amt": "50000",
                    "total_credits_amt": "100000",
                    "closing_balance_amt": "50000",
                    "closing_min_payment_amt": "5000",
                    "credit_limit_amt": "500000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
                {
                    "statement_id": "S2",
                    "account_id": "A1",
                    "statement_date": "25-DEC-25",
                    "period_start_date": "26-NOV-25",
                    "period_end_date": "25-DEC-25",
                    "payment_due_date": "15-JAN-26",
                    "currency_code": "756",
                    "opening_balance_amt": "100000",
                    "total_debits_amt": "50000",
                    "total_credits_amt": "100000",
                    "closing_balance_amt": "50000",
                    "closing_min_payment_amt": "5000",
                    "credit_limit_amt": "500000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
                {
                    "statement_id": "S1",
                    "account_id": "A1",
                    "statement_date": "25-NOV-25",
                    "period_start_date": "26-OCT-25",
                    "period_end_date": "25-NOV-25",
                    "payment_due_date": "15-DEC-25",
                    "currency_code": "756",
                    "opening_balance_amt": "0",
                    "total_debits_amt": "100000",
                    "total_credits_amt": "0",
                    "closing_balance_amt": "100000",
                    "closing_min_payment_amt": "5000",
                    "credit_limit_amt": "500000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
            ],
            "cleared_transactions.csv": [
                # txn_date in S1 (25-NOV-25) but posting_date in S2 (27-NOV-25) -> MUST align to S2
                {
                    "transaction_id": "T_LAG",
                    "account_id": "A1",
                    "txn_type_code": "1030",
                    "txn_date": "25-NOV-25",
                    "txn_currency": "756",
                    "txn_amount": "80.00",
                    "posting_currency": "756",
                    "posting_amount": "80.00",
                    "card_number_hash": "H1",
                    "debit_credit_code": "DEBT",
                    "mcc": "5411",
                    "on_statement_flag": "1",
                    "txn_time": "23:55:00",
                    "txn_description": "LATE NIGHT",
                    "posting_date": "27-NOV-25",
                    "markup_pct": "0",
                    "markup_amt": "0",
                    "exchange_rate": "1",
                    "authorization_code": "",
                    "merchant_id": "",
                    "merchant_name": "",
                    "merchant_city": "",
                    "merchant_country": "CH",
                    "terminal_id": "",
                    "dcc_flag": "0",
                },
                # Blank posting_date -> falls back to txn_date (10-NOV-25 -> S1)
                {
                    "transaction_id": "T_FALLBACK",
                    "account_id": "A1",
                    "txn_type_code": "1030",
                    "txn_date": "10-NOV-25",
                    "txn_currency": "756",
                    "txn_amount": "40.00",
                    "posting_currency": "756",
                    "posting_amount": "40.00",
                    "card_number_hash": "H1",
                    "debit_credit_code": "DEBT",
                    "mcc": "5411",
                    "on_statement_flag": "1",
                    "txn_time": "10:00:00",
                    "txn_description": "NO POST DATE",
                    "posting_date": "",
                    "markup_pct": "0",
                    "markup_amt": "0",
                    "exchange_rate": "1",
                    "authorization_code": "",
                    "merchant_id": "",
                    "merchant_name": "",
                    "merchant_city": "",
                    "merchant_country": "CH",
                    "terminal_id": "",
                    "dcc_flag": "0",
                },
            ],
        },
    )

    bundle = load_dataset(d_dir)
    assert list(bundle.statements["statement_id"]) == ["S1", "S2"]
    tx = bundle.transactions.set_index("transaction_id")
    assert tx.loc["T_LAG", "statement_id"] == "S2"
    assert tx.loc["T_FALLBACK", "statement_id"] == "S1"


def test_negative_signed_amounts_and_eur_posting_currency(tmp_path: Path) -> None:
    base = {
        "account_id": "A1",
        "txn_date": "10-NOV-25",
        "posting_date": "11-NOV-25",
        "card_number_hash": "H1",
        "on_statement_flag": "1",
        "txn_time": "12:00:00",
        "txn_description": "SHOP",
        "markup_pct": "0",
        "markup_amt": "0",
        "exchange_rate": "1",
        "authorization_code": "",
        "merchant_id": "",
        "merchant_name": "",
        "merchant_city": "",
        "merchant_country": "DE",
        "terminal_id": "",
        "dcc_flag": "0",
    }
    tx_rows = [
        # 20 small negative-signed EUR domestic debits
        *[
            {
                **base,
                "transaction_id": f"T{i}",
                "txn_type_code": "1030",
                "txn_currency": "978",
                "posting_currency": "978",
                "txn_amount": f"-{20 + i}.00",
                "posting_amount": f"-{20 + i}.00",
                "debit_credit_code": "DEBT",
                "mcc": "5411",
            }
            for i in range(20)
        ],
        # 1 FX debit (USD posted in EUR) with huge negative amount -> whale spike!
        {
            **base,
            "transaction_id": "T_WHALE",
            "txn_type_code": "1030",
            "txn_currency": "840",
            "posting_currency": "978",
            "txn_amount": "-50000.00",
            "posting_amount": "-46000.00",
            "debit_credit_code": "DEBT",
            "mcc": "5411",
        },
        # 1 payment credit
        {
            **base,
            "transaction_id": "T_PAY",
            "txn_type_code": "1080",
            "txn_currency": "978",
            "posting_currency": "978",
            "txn_amount": "500.00",
            "posting_amount": "500.00",
            "debit_credit_code": "CRED",
            "mcc": "",
        },
    ]

    d_dir = _write_minimal_dataset(
        tmp_path / "eur_signed",
        overrides={"cleared_transactions.csv": tx_rows},
    )
    bundle = load_dataset(d_dir)
    tx = bundle.transactions.set_index("transaction_id")

    # Magnitudes canonicalized positive; signed column preserves DEBT(+), CRED(-)
    assert (bundle.transactions["posting_amount"] >= 0).all()
    assert tx.loc["T0", "posting_amount"] == pytest.approx(20.0)
    assert tx.loc["T0", "posting_amount_signed"] == pytest.approx(20.0)
    assert tx.loc["T_PAY", "posting_amount"] == pytest.approx(500.0)
    assert tx.loc["T_PAY", "posting_amount_signed"] == pytest.approx(-500.0)
    assert bool(tx.loc["T_WHALE", "is_whale_spike"]) is True
    assert tx.loc["T_WHALE", "posting_amount_clean"] < 46000.0

    # FX share is 1/21 (only USD-on-EUR, NOT the 20 EUR-on-EUR domestic txns)
    assert bundle.diagnostics.fx_share_organic == pytest.approx(1.0 / 21.0, abs=1e-6)
    assert bundle.diagnostics.non_chf_posting_rate == pytest.approx(1.0, abs=1e-6)


def test_balance_scale_auth_holds_and_latest_statement_limit_change(tmp_path: Path) -> None:
    # Account A1 had old limit 2000 (200000 Rappen) in S1, raised to 5000 (500000 Rappen) in S2;
    # cards have 25% pending auth holds (available = 2750, balance = 100000 Rappen, limit = 5000 -> sum=3750=0.75*limit)
    d_dir = _write_minimal_dataset(
        tmp_path / "holds_and_limit_change",
        overrides={
            "cards.csv": [
                {
                    "card_id": "K1",
                    "account_id": "A1",
                    "customer_id": "C1",
                    "product": "CLASSIC",
                    "card_organization_code": "MC",
                    "card_number_hash": "H1",
                    "pan": "****1111",
                    "card_status": "READY",
                    "plastic_status_code": "ACT",
                    "plastic_id": "P1",
                    "plastic_issue_nbr": "1",
                    "plastic_style_code": "STD",
                    "production_status_code": "OK",
                    "issue_date": "01-JAN-23",
                    "valid_from_date": "01-JAN-23",
                    "valid_to_date": "31-DEC-28",
                    "embosser_name": "ANNA MEIER",
                    "currency_code": "756",
                    "spending_limit_amt": "5000.00",
                    "cash_limit_amt": "1000.00",
                    "available_amt": "2750.00",
                    "transferable_credit_amt": "0.00",
                    "holder_first_name": "Anna",
                    "holder_family_name": "Meier",
                    "holder_birth_date": "01-AUG-68",
                    "branch_code": "ZH",
                    "secure3d_enrolled": "1",
                    "is_virtual": "0",
                    "money_send_flag": "0",
                },
            ],
            "account_statements.csv": [
                # Two older statements with old limit 2000 (200000 Rappen)
                {
                    "statement_id": "S0",
                    "account_id": "A1",
                    "statement_date": "25-OCT-25",
                    "period_start_date": "26-SEP-25",
                    "period_end_date": "25-OCT-25",
                    "payment_due_date": "15-NOV-25",
                    "currency_code": "756",
                    "opening_balance_amt": "0",
                    "total_debits_amt": "0",
                    "total_credits_amt": "0",
                    "closing_balance_amt": "0",
                    "closing_min_payment_amt": "0",
                    "credit_limit_amt": "200000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
                {
                    "statement_id": "S1",
                    "account_id": "A1",
                    "statement_date": "25-NOV-25",
                    "period_start_date": "26-OCT-25",
                    "period_end_date": "25-NOV-25",
                    "payment_due_date": "15-DEC-25",
                    "currency_code": "756",
                    "opening_balance_amt": "0",
                    "total_debits_amt": "100000",
                    "total_credits_amt": "0",
                    "closing_balance_amt": "100000",
                    "closing_min_payment_amt": "5000",
                    "credit_limit_amt": "200000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
                # Latest statement matches current limit 5000 (500000 Rappen)
                {
                    "statement_id": "S2",
                    "account_id": "A1",
                    "statement_date": "25-DEC-25",
                    "period_start_date": "26-NOV-25",
                    "period_end_date": "25-DEC-25",
                    "payment_due_date": "15-JAN-26",
                    "currency_code": "756",
                    "opening_balance_amt": "100000",
                    "total_debits_amt": "0",
                    "total_credits_amt": "0",
                    "closing_balance_amt": "100000",
                    "closing_min_payment_amt": "5000",
                    "credit_limit_amt": "500000",
                    "fixed_payment_code": "FULL",
                    "statement_type_code": "REG",
                },
            ],
        },
    )
    bundle = load_dataset(d_dir)
    assert bundle.diagnostics.statement_scale == 100.0
    assert bundle.diagnostics.balance_scale == 100.0

    # Even with extreme 70% holds (available=500, bal/100=1000 -> 1500 = 0.30*limit), falls back cleanly
    cards_p = d_dir / "cards.csv"
    cdf = pd.read_csv(cards_p, dtype=str)
    cdf["available_amt"] = "500.00"
    cdf.to_csv(cards_p, index=False)
    bundle_heavy = load_dataset(d_dir)
    assert bundle_heavy.diagnostics.balance_scale == 100.0


def test_zip_ignores_macosx_and_nested_sample_dir(tmp_path: Path) -> None:
    d_dir = _write_minimal_dataset(tmp_path / "full")
    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for tbl in EXPECTED_TABLES:
            # Write genuine full files at root
            zf.write(d_dir / tbl, arcname=f"export/{tbl}")
            # Write truncated nested sample/ copies AFTER full files (would overwrite naive dict!)
            header_only = (d_dir / tbl).read_text(encoding="utf-8").splitlines()[0] + "\n"
            zf.writestr(f"export/sample/{tbl}", header_only)
            # Write macOS AppleDouble junk
            zf.writestr(f"__MACOSX/export/.__{tbl}", "garbage")
            zf.writestr(f"__MACOSX/export/{tbl}", "not,a,csv")

    bundle = load_dataset(zip_path)
    assert bundle.diagnostics.row_counts["accounts.csv"] == 2
    assert bundle.diagnostics.row_counts["cleared_transactions.csv"] == 2


def test_zip_bomb_size_cap_raises_contract_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hackathon.contract.loader as loader_mod

    d_dir = _write_minimal_dataset(tmp_path / "tiny")
    zip_path = tmp_path / "tiny.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for tbl in EXPECTED_TABLES:
            zf.write(d_dir / tbl, arcname=tbl)

    monkeypatch.setattr(loader_mod, "MAX_ZIP_UNCOMPRESSED_BYTES", 100)
    with pytest.raises(DataContractError, match="(?i)size|uncompressed|limit|bomb"):
        load_dataset(zip_path)


def test_duplicate_account_id_raises_contract_error(tmp_path: Path) -> None:
    d_dir = _write_minimal_dataset(tmp_path / "dup_acct")
    acct_p = d_dir / "accounts.csv"
    df = pd.read_csv(acct_p, dtype=str)
    df.loc[1, "account_id"] = df.loc[0, "account_id"]
    df.to_csv(acct_p, index=False)

    with pytest.raises(DataContractError, match="(?i)duplicate.*account_id|account_id.*duplicate"):
        load_dataset(d_dir)


def test_corrupt_money_and_date_thresholds_raise_contract_error(tmp_path: Path) -> None:
    # Corrupt money column (>1% unparseable)
    d_money = _write_minimal_dataset(tmp_path / "bad_money")
    tx_p = d_money / "cleared_transactions.csv"
    tdf = pd.read_csv(tx_p, dtype=str)
    tdf.loc[0, "posting_amount"] = "NOT_A_NUMBER"
    tdf.to_csv(tx_p, index=False)
    with pytest.raises(DataContractError, match="(?i)numeric|posting_amount"):
        load_dataset(d_money)

    # Corrupt date column (>2% unparseable)
    d_date = _write_minimal_dataset(tmp_path / "bad_date")
    tx_p2 = d_date / "cleared_transactions.csv"
    tdf2 = pd.read_csv(tx_p2, dtype=str)
    tdf2.loc[0, "posting_date"] = "INVALID_DATE"
    tdf2.to_csv(tx_p2, index=False)
    with pytest.raises(DataContractError, match="(?i)date|posting_date"):
        load_dataset(d_date)
