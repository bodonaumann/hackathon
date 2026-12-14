"""Canonical 7-table schema definitions and transaction taxonomy."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


class DataContractError(ValueError):
    """Raised when an input dataset violates required schema or monetary invariants."""


EXPECTED_TABLES: dict[str, tuple[str, ...]] = {
    "customers.csv": (
        "customer_id",
        "first_name",
        "family_name",
        "birth_date",
        "language_code",
        "gender_code",
        "branch_code",
        "main_contact_id",
    ),
    "accounts.csv": (
        "institution_code",
        "account_type_code",
        "account_id",
        "customer_id",
        "credit_limit_amt",
        "cash_limit_amt",
        "current_cycle_nbr",
        "preferred_cycle_day",
        "number_active_cards",
        "current_balance_amt",
        "auto_status_code",
        "manual_status_code",
        "direct_debit_flag",
        "open_date",
        "payment_history",
        "highest_payment_date",
        "highest_payment_amt",
        "guarantee_type_code",
        "fixed_payment_code",
        "travel_insurance_flag",
        "segment_code",
    ),
    "cards.csv": (
        "card_id",
        "account_id",
        "customer_id",
        "product",
        "card_organization_code",
        "card_number_hash",
        "pan",
        "card_status",
        "plastic_status_code",
        "plastic_id",
        "plastic_issue_nbr",
        "plastic_style_code",
        "production_status_code",
        "issue_date",
        "valid_from_date",
        "valid_to_date",
        "embosser_name",
        "currency_code",
        "spending_limit_amt",
        "cash_limit_amt",
        "available_amt",
        "transferable_credit_amt",
        "holder_first_name",
        "holder_family_name",
        "holder_birth_date",
        "branch_code",
        "secure3d_enrolled",
        "is_virtual",
        "money_send_flag",
    ),
    "account_statements.csv": (
        "statement_id",
        "account_id",
        "statement_date",
        "period_start_date",
        "period_end_date",
        "payment_due_date",
        "currency_code",
        "opening_balance_amt",
        "total_debits_amt",
        "total_credits_amt",
        "closing_balance_amt",
        "closing_min_payment_amt",
        "credit_limit_amt",
        "fixed_payment_code",
        "statement_type_code",
    ),
    "cleared_transactions.csv": (
        "transaction_id",
        "account_id",
        "txn_type_code",
        "txn_date",
        "txn_currency",
        "txn_amount",
        "posting_currency",
        "posting_amount",
        "card_number_hash",
        "debit_credit_code",
        "mcc",
        "on_statement_flag",
        "txn_time",
        "txn_description",
        "posting_date",
        "markup_pct",
        "markup_amt",
        "exchange_rate",
        "authorization_code",
        "merchant_id",
        "merchant_name",
        "merchant_city",
        "merchant_country",
        "terminal_id",
        "dcc_flag",
    ),
    "merchant_categories.csv": (
        "mcc",
        "category_name",
        "mcc_group",
        "group_name",
    ),
    "txn_type_codes.csv": (
        "institution_code",
        "txn_type_code",
        "description",
        "type_group",
        "debit_credit_code",
    ),
}

STATEMENT_MONEY_COLS: tuple[str, ...] = (
    "opening_balance_amt",
    "total_debits_amt",
    "total_credits_amt",
    "closing_balance_amt",
    "closing_min_payment_amt",
    "credit_limit_amt",
)

TXN_ROLE_MAP: dict[str, str] = {
    "1030": "organic_spend",
    "1040": "organic_spend",
    "1050": "gaming_credit",
    "1140": "organic_spend",
    "1160": "organic_spend",
    "1080": "payment",
    "1090": "payment_reversal",
    "1010": "fee_interest",
    "1020": "fee_interest",
    "1060": "fee_interest",
    "1070": "fee_interest",
    "1100": "spend_reversal",
    "1110": "spend_reversal",
    "1120": "spend_reversal",
    "1130": "spend_reversal",
    "1150": "spend_reversal",
    "1170": "spend_reversal",
    "1180": "spend_reversal",
}

TXN_SEMANTIC_MAP: dict[str, str] = {
    "1010": "debit_interest",
    "1020": "credit_interest",
    "1030": "retail",
    "1040": "gambling",
    "1050": "gaming_credit",
    "1060": "late_fee",
    "1070": "membership_fee",
    "1080": "payment",
    "1090": "payment_reversal",
    "1100": "spend_reversal",
    "1110": "spend_reversal",
    "1120": "spend_reversal",
    "1130": "spend_reversal",
    "1140": "cash_advance",
    "1150": "spend_reversal",
    "1160": "twint",
    "1170": "spend_reversal",
    "1180": "spend_reversal",
}

_REVERSAL_RE = re.compile(
    r"reversal|storno|chargeback|refund|rückbuch|rueckbuch|annul|contre-passation|\brev\b"
)
_PAYMENT_KW = ("payment", "pymt", "zahlung", "paiement", "pagamento", "repayment", "einzahlung")
_INTEREST_KW = ("interest", "zins", "intérêt", "interet", "interessi")
_FEE_KW = (
    "fee",
    "gebühr",
    "gebuehr",
    "frais",
    "commission",
    "penalty",
    "mahngeb",
    "late",
    "membership",
    "annual",
    "jahresgeb",
    "cotisation",
)
_MEMBERSHIP_KW = ("membership", "annual", "jahres", "cotisation", "card fee")
_GAMBLING_KW = ("gambl", "gaming", "casino", "betting", "lottery", "wette")
_CASH_KW = ("cash", "atm", "bargeld", "bancomat", "withdrawal", "retrait")
_RETAIL_KW = (
    "retail",
    "purchase",
    "pos",
    "ecom",
    "e-com",
    "merch",
    "spend",
    "kauf",
    "einkauf",
    "achat",
    "acquisto",
    "sale",
)


def _classify_txn_code(code: str, description: str, type_group: str, dc: str) -> tuple[str, str]:
    desc = description.strip().lower()
    grp = type_group.strip().upper()
    dc_u = dc.strip().upper()

    # 1. Reversals first (takes precedence over retail/cash/twint/payment/fee keywords)
    if _REVERSAL_RE.search(desc):
        if grp == "PYMT" or any(k in desc for k in _PAYMENT_KW):
            return ("payment_reversal", "payment_reversal")
        return ("spend_reversal", "spend_reversal")

    # 2. Gaming / gambling payout credits (must precede generic PYMT / gambling checks)
    if dc_u == "CRED" and any(k in desc for k in _GAMBLING_KW):
        return ("gaming_credit", "gaming_credit")

    # 3. Payments
    if grp == "PYMT" or any(k in desc for k in _PAYMENT_KW):
        if dc_u == "DEBT":
            return ("payment_reversal", "payment_reversal")
        return ("payment", "payment")

    # 4. Fees & interest
    has_interest = any(k in desc for k in _INTEREST_KW)
    has_fee = any(k in desc for k in _FEE_KW)
    if grp == "INTR" or has_interest or has_fee:
        if has_interest:
            if "credit" in desc or "haben" in desc or dc_u == "CRED":
                return ("fee_interest", "credit_interest")
            return ("fee_interest", "debit_interest")
        if any(k in desc for k in _MEMBERSHIP_KW):
            return ("fee_interest", "membership_fee")
        return ("fee_interest", "late_fee")

    # 5. Organic spend sub-types
    if "twint" in desc:
        return ("organic_spend", "twint")
    if dc_u != "CRED" and any(k in desc for k in _GAMBLING_KW):
        return ("organic_spend", "gambling")
    if dc_u != "CRED" and any(k in desc for k in _CASH_KW):
        return ("organic_spend", "cash_advance")
    if grp == "PRES" or any(k in desc for k in _RETAIL_KW):
        if dc_u == "CRED":
            return ("spend_reversal", "spend_reversal")
        return ("organic_spend", "retail")

    # 6. Canonical fallback by code if description/group uninformative
    if code in TXN_ROLE_MAP:
        return (TXN_ROLE_MAP[code], TXN_SEMANTIC_MAP.get(code, "unknown"))
    return ("unknown", "unknown")


def resolve_txn_roles(txn_type_codes_df: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    """Map every `txn_type_code` in `txn_type_codes.csv` to `(txn_role, txn_semantic)`."""
    role_map: dict[str, str] = {}
    semantic_map: dict[str, str] = {}
    if txn_type_codes_df.empty:
        return role_map, semantic_map

    for row in txn_type_codes_df.itertuples(index=False):
        code = str(getattr(row, "txn_type_code", "")).strip()
        if not code:
            continue
        desc = str(getattr(row, "description", ""))
        grp = str(getattr(row, "type_group", ""))
        dc = str(getattr(row, "debit_credit_code", ""))
        role, sem = _classify_txn_code(code, desc, grp, dc)
        role_map[code] = role
        semantic_map[code] = sem
    return role_map, semantic_map
