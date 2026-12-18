from __future__ import annotations

from pathlib import Path

import pytest

from hackathon.adapters import SPARKOV_TO_MCC, map_uci_credit_card
from hackathon.contract import load_dataset

UCI_FIXTURE = """ID,LIMIT_BAL,SEX,EDUCATION,MARRIAGE,AGE,PAY_0,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6,BILL_AMT1,BILL_AMT2,BILL_AMT3,BILL_AMT4,BILL_AMT5,BILL_AMT6,PAY_AMT1,PAY_AMT2,PAY_AMT3,PAY_AMT4,PAY_AMT5,PAY_AMT6,default.payment.next.month
1,140000,2,2,1,34,-1,-1,-1,-1,-1,-1,25000,22000,20000,18000,19000,21000,22000,20000,18000,19000,21000,20000,0
2,210000,1,1,2,42,0,0,0,0,0,0,160000,155000,150000,145000,140000,135000,8000,7500,7000,6500,6000,6000,0
3,70000,1,3,1,29,2,2,1,2,0,0,62000,60000,58000,55000,50000,45000,0,1500,0,2000,2500,2000,1
"""

SPARKOV_FIXTURE = """trans_date_trans_time,cc_num,merchant,category,amt,city,state
2020-06-21 12:14:25,4001,fraud_Alpen Market,grocery_pos,65.40,Zurich,ZH
2020-06-22 14:10:00,4001,fraud_Helvetia Air,travel,420.00,Geneva,GE
2020-06-23 19:30:00,4001,fraud_WebShop,shopping_net,88.90,Basel,BS
2020-06-24 08:15:00,4001,fraud_FuelStop,gas_transport,72.10,Bern,BE
"""


def test_map_uci_with_sparkov_roundtrips_through_data_contract(tmp_path: Path) -> None:
    uci_p = tmp_path / "uci.csv"
    uci_p.write_text(UCI_FIXTURE, encoding="utf-8")
    sp_p = tmp_path / "sparkov.csv"
    sp_p.write_text(SPARKOV_FIXTURE, encoding="utf-8")
    out_dir = tmp_path / "mapped"

    map_uci_credit_card(uci_p, out_dir, limit=10, seed=7, sparkov_csv=sp_p)
    bundle = load_dataset(out_dir)

    assert bundle.diagnostics.row_counts["accounts.csv"] == 3
    assert bundle.diagnostics.row_counts["account_statements.csv"] == 3 * 6
    assert bundle.diagnostics.statement_scale == 100.0
    assert bundle.diagnostics.balance_scale == 100.0
    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    assert bundle.diagnostics.out_of_cycle_txn_rate < 0.02

    # Account 1 (all PAY_k == -1): full payer -> payment_history starts with 'BBBBBB'
    accts = bundle.accounts.reset_index(drop=True)
    assert accts.loc[0, "payment_history"].startswith("BBBBBB")
    # Account 2 (all PAY_k == 0): chronic revolver -> 'MMMMMM' + debit interest 1010
    assert accts.loc[1, "payment_history"].startswith("MMMMMM")
    aid_rev = accts.loc[1, "account_id"]
    assert (
        (bundle.transactions["account_id"] == aid_rev)
        & (bundle.transactions["txn_type_code"] == "1010")
    ).any()
    # Account 3 (PAY_0..5 = 2,2,1,2,0,0): exact 1..9 billing-cycle delinquency levels, DQPD, and late fee 1060
    assert accts.loc[2, "payment_history"].startswith("2212MM")
    assert accts.loc[2, "auto_status_code"] == "DQPD"
    aid_del = accts.loc[2, "account_id"]
    assert (
        (bundle.transactions["account_id"] == aid_del)
        & (bundle.transactions["txn_type_code"] == "1060")
    ).any()

    # Mapped organic transactions use Sparkov-derived canonical MCCs
    org_mccs = set(bundle.transactions.query("txn_type_code == '1030'")["mcc"])
    assert org_mccs <= set(SPARKOV_TO_MCC.values())


def test_sparkov_preserves_cardholder_personas(tmp_path: Path) -> None:
    uci_header = UCI_FIXTURE.splitlines()[0]
    uci_rows = [
        "1,140000,2,2,1,34,-1,-1,-1,-1,-1,-1,25000,22000,20000,18000,19000,21000,22000,20000,18000,19000,21000,20000,0",
        "2,140000,1,2,1,38,-1,-1,-1,-1,-1,-1,26000,23000,21000,19000,20000,22000,23000,21000,19000,20000,22000,21000,0",
        "3,140000,2,1,2,45,-1,-1,-1,-1,-1,-1,24000,21000,19000,17000,18000,20000,21000,19000,17000,18000,20000,19000,0",
        "4,140000,1,1,2,31,-1,-1,-1,-1,-1,-1,27000,24000,22000,20000,21000,23000,24000,22000,20000,21000,23000,22000,0",
    ]
    uci_p = tmp_path / "uci.csv"
    uci_p.write_text("\n".join([uci_header, *uci_rows]) + "\n", encoding="utf-8")

    # Cardholder 1001 = 100% grocery_pos (5411); Cardholder 2002 = 100% travel (4511)
    sparkov_csv = """trans_date_trans_time,cc_num,merchant,category,amt,city,state
2020-06-21 12:14:25,1001,fraud_Migros A,grocery_pos,45.00,Zurich,ZH
2020-06-22 13:14:25,1001,fraud_Coop B,grocery_pos,62.50,Zurich,ZH
2020-06-23 14:14:25,1001,fraud_Denner C,grocery_pos,38.20,Zurich,ZH
2020-06-21 15:00:00,2002,fraud_Swiss Air,travel,520.00,Geneva,GE
2020-06-22 16:00:00,2002,fraud_Hotel Alps,travel,380.00,Geneva,GE
2020-06-23 17:00:00,2002,fraud_Rail Pass,travel,290.00,Geneva,GE
"""
    sp_p = tmp_path / "sparkov.csv"
    sp_p.write_text(sparkov_csv, encoding="utf-8")

    out_dir = tmp_path / "mapped_personas"
    map_uci_credit_card(uci_p, out_dir, limit=10, seed=11, sparkov_csv=sp_p)
    bundle = load_dataset(out_dir)

    org = bundle.transactions.query("txn_type_code == '1030'")
    per_acct_mccs = [
        frozenset(org.loc[org["account_id"] == aid, "mcc"])
        for aid in bundle.accounts["account_id"]
    ]
    assert all(len(mccs) == 1 for mccs in per_acct_mccs), (
        f"Expected pure per-cardholder MCC personas, got {per_acct_mccs}"
    )
    assert per_acct_mccs.count(frozenset({"5411"})) == 2
    assert per_acct_mccs.count(frozenset({"4511"})) == 2


def test_uci_pay_minus_two_maps_to_inactive_z(tmp_path: Path) -> None:
    uci_header = UCI_FIXTURE.splitlines()[0]
    uci_rows = [
        # Account 0: fully inactive (all PAY_k == -2, zero bills & zero payments)
        "1,105000,2,2,1,30,-2,-2,-2,-2,-2,-2,0,0,0,0,0,0,0,0,0,0,0,0,0",
        # Account 1: mixed PAY_0=-2, PAY_2=0, PAY_3=-1, PAY_4=-1, PAY_5=-2, PAY_6=-2 -> ZMBBZZ
        "2,140000,1,2,1,40,-2,0,-1,-1,-2,-2,0,10000,10000,8000,0,0,0,500,8000,0,0,0,0",
    ]
    uci_p = tmp_path / "uci_inactive.csv"
    uci_p.write_text("\n".join([uci_header, *uci_rows]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "mapped_inactive"
    map_uci_credit_card(uci_p, out_dir, limit=10, seed=13)
    bundle = load_dataset(out_dir)

    accts = bundle.accounts.reset_index(drop=True)
    assert accts.loc[0, "payment_history"] == "Z" * 24
    aid_inactive = accts.loc[0, "account_id"]
    assert (bundle.transactions["account_id"] == aid_inactive).sum() == 0
    stmts_inactive = bundle.statements.loc[bundle.statements["account_id"] == aid_inactive]
    assert (stmts_inactive["total_credits_chf"] == 0.0).all()
    assert (stmts_inactive["total_debits_chf"] == 0.0).all()

    assert accts.loc[1, "payment_history"].startswith("ZMBBZZ")
    stmts_mixed = (
        bundle.statements.loc[bundle.statements["account_id"] == accts.loc[1, "account_id"]]
        .sort_values("period_start_date_dt")
        .reset_index(drop=True)
    )
    # Cycle 2: PAY_4 == -1 with opening == 0 and PAY_AMT4 == 0 -> must not fabricate payment
    assert stmts_mixed.loc[2, "opening_balance_chf"] == pytest.approx(0.0, abs=1e-6)
    assert stmts_mixed.loc[2, "total_credits_chf"] == pytest.approx(0.0, abs=1e-6)
    # Cycle 5: PAY_0 == -2 with PAY_AMT1 == 0 -> must not fabricate full payment
    assert stmts_mixed.loc[5, "total_credits_chf"] == pytest.approx(0.0, abs=1e-6)


def test_exact_statement_transaction_reconciliation_including_sub_chf(tmp_path: Path) -> None:
    uci_header = UCI_FIXTURE.splitlines()[0]
    uci_rows = [
        # Standard accounts
        *UCI_FIXTURE.splitlines()[1:],
        # Sub-1-CHF organic cycles: 10..30 TWD -> 0.29..0.86 CHF (29..86 Rappen)
        "4,70000,2,2,1,28,-1,-1,-1,-1,-1,-1,20,30,5,15,25,10,30,5,15,25,10,10,0",
        # Zero opening balance + zero bill + non-zero PAY_AMT edge case
        "5,70000,1,2,2,33,-1,-1,-1,-1,-1,-1,0,0,0,0,0,0,0,5000,0,0,0,0,0",
    ]
    uci_p = tmp_path / "uci_reconcile.csv"
    uci_p.write_text("\n".join([uci_header, *uci_rows]) + "\n", encoding="utf-8")
    sp_p = tmp_path / "sparkov.csv"
    sp_p.write_text(SPARKOV_FIXTURE, encoding="utf-8")

    out_dir = tmp_path / "mapped_reconcile"
    map_uci_credit_card(uci_p, out_dir, limit=10, seed=19, sparkov_csv=sp_p)
    bundle = load_dataset(out_dir)

    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    assert bundle.diagnostics.out_of_cycle_txn_rate == pytest.approx(0.0, abs=1e-6)

    txns = bundle.transactions
    assert ((txns["txn_type_code"] == "1030") & (txns["posting_amount"] < 1.0)).any()

    for _, stmt in bundle.statements.iterrows():
        mask = (
            (txns["account_id"] == stmt["account_id"])
            & (txns["posting_date_dt"] >= stmt["period_start_date_dt"])
            & (txns["posting_date_dt"] <= stmt["period_end_date_dt"])
        )
        cycle_txns = txns.loc[mask]
        credits_sum = cycle_txns.loc[cycle_txns["txn_type_code"] == "1080", "posting_amount"].sum()
        debits_sum = cycle_txns.loc[
            cycle_txns["debit_credit_code"] == "DEBT", "posting_amount"
        ].sum()
        assert credits_sum == pytest.approx(stmt["total_credits_chf"], abs=1e-6)
        assert debits_sum == pytest.approx(stmt["total_debits_chf"], abs=1e-6)


def test_deterministic_seeded_sampling_when_limit_smaller_than_csv(tmp_path: Path) -> None:
    uci_header = UCI_FIXTURE.splitlines()[0]
    # 20 distinct rows: LIMIT_BAL = 35000 * i -> credit_limit_amt = 1000 * i CHF
    rows = [
        f"{i},{35000 * i},1,2,1,35,-1,-1,-1,-1,-1,-1,20000,20000,20000,20000,20000,20000,20000,20000,20000,20000,20000,20000,0"
        for i in range(1, 21)
    ]
    uci_p = tmp_path / "uci_20.csv"
    uci_p.write_text("\n".join([uci_header, *rows]) + "\n", encoding="utf-8")

    out_a = tmp_path / "sample_a"
    out_b = tmp_path / "sample_b"
    out_c = tmp_path / "sample_c"
    out_all = tmp_path / "sample_all"

    map_uci_credit_card(uci_p, out_a, limit=5, seed=42)
    map_uci_credit_card(uci_p, out_b, limit=5, seed=42)
    map_uci_credit_card(uci_p, out_c, limit=5, seed=99)
    map_uci_credit_card(uci_p, out_all, limit=20, seed=42)

    limits_a = load_dataset(out_a).accounts["credit_limit_amt"].tolist()
    limits_b = load_dataset(out_b).accounts["credit_limit_amt"].tolist()
    limits_c = load_dataset(out_c).accounts["credit_limit_amt"].tolist()
    limits_all = load_dataset(out_all).accounts["credit_limit_amt"].tolist()

    assert limits_a == limits_b
    assert limits_a != [1000.0, 2000.0, 3000.0, 4000.0, 5000.0]
    assert set(limits_a) != set(limits_c)
    # When len(all_uci_rows) <= limit, original order is preserved
    assert limits_all == [float(1000 * i) for i in range(1, 21)]
