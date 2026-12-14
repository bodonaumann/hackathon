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
    # Account 3 (PAY_0..4 delinquent): has 'N' or '1', DQPD, and late fee 1060
    assert any(ch in accts.loc[2, "payment_history"][:6] for ch in ("1", "N"))
    assert accts.loc[2, "auto_status_code"] == "DQPD"
    aid_del = accts.loc[2, "account_id"]
    assert (
        (bundle.transactions["account_id"] == aid_del)
        & (bundle.transactions["txn_type_code"] == "1060")
    ).any()

    # Mapped organic transactions use Sparkov-derived canonical MCCs
    org_mccs = set(bundle.transactions.query("txn_type_code == '1030'")["mcc"])
    assert org_mccs <= set(SPARKOV_TO_MCC.values())
