from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hackathon.adapters import map_ibm_aml, map_ibm_credit_card
from hackathon.contract import load_dataset
from hackathon.model import CustomerClassifier
from hackathon.report import render_dashboard_html

IBM_USERS_FIXTURE = """Person,Current Age,Retirement Age,Birth Year,Birth Month,Gender,Address,Apartment,City,State,Zipcode,Latitude,Longitude,Per Capita Income - Zipcode,Yearly Income - Person,Total Debt,FICO Score,Num Credit Cards
Hazel Robinson,53,66,1966,11,Female,462 Rose Lane,,La Verne,CA,91750,34.15,-117.76,$29278,$125000,$25000,787,3
Sasha Sadr,53,68,1966,12,Female,3606 Federal Boulevard,,Little Neck,NY,11363,40.76,-73.74,$37891,$52000,$110000,590,2
Saanvi Lee,81,67,1938,11,Female,766 Third Drive,,West Covina,CA,91792,34.02,-117.89,$22681,$78000,$4000,740,1
"""

IBM_CARDS_FIXTURE = """User,CARD INDEX,Card Brand,Card Type,Card Number,Expires,CVV,Has Chip,Cards Issued,Credit Limit,Acct Open Date,Year PIN last Changed,Card on Dark Web
0,0,Visa,Credit,4344676511950444,12/2024,623,YES,2,$24000,09/2010,2018,No
0,1,Visa,Credit,4956965974959986,12/2024,393,YES,1,$12000,04/2014,2018,No
0,2,Mastercard,Debit,5722874738736011,03/2024,075,YES,3,$15000,09/2012,2017,No
1,0,Mastercard,Credit,5400112233445566,10/2023,111,NO,2,$6000,05/2015,2016,Yes
1,1,Visa,Debit (Prepaid),4111223344556677,08/2024,222,YES,1,$3500,01/2018,2018,No
2,0,Visa,Credit,4999887766554433,03/2009,333,YES,1,$9000,06/2011,2019,No
"""

IBM_TXNS_FIXTURE = """User,Card,Year,Month,Day,Time,Amount,Use Chip,Merchant Name,Merchant City,Merchant State,Zip,MCC,Errors?,Is Fraud?
0,0,2019,10,5,09:15,$210.50,Chip Transaction,100001,La Verne,CA,91750.0,5411,,No
0,0,2019,11,8,12:30,$480.00,Chip Transaction,100002,Zurich,CH,,4511,,No
0,0,2019,12,12,18:45,$195.00,Online Transaction,100003,ONLINE,,0,5999,,No
0,1,2019,11,15,10:10,$85.25,Online Transaction,100004,ONLINE,,0,5812,,No
0,2,2019,10,20,14:00,$310.00,Swipe Transaction,100005,Pasadena,CA,91101.0,5311,,No
0,2,2019,12,22,16:20,$240.00,Chip Transaction,100006,Pasadena,CA,91101.0,5541,,No
1,0,2019,10,3,22:10,$620.00,Swipe Transaction,200001,Little Neck,NY,11363.0,7995,Insufficient Balance,No
1,0,2019,11,6,23:05,$540.00,Swipe Transaction,200002,Little Neck,NY,11363.0,6011,Insufficient Balance,Yes
1,0,2019,12,9,20:00,$490.00,Swipe Transaction,200003,Little Neck,NY,11363.0,5812,,No
1,1,2019,11,14,11:00,$95.00,Chip Transaction,200004,Queens,NY,11363.0,5411,,No
2,0,2019,10,11,13:00,$120.00,Chip Transaction,300001,West Covina,CA,91792.0,5411,,No
2,0,2019,11,12,13:30,$135.00,Chip Transaction,300002,West Covina,CA,91792.0,5812,,No
2,0,2019,12,18,14:15,$140.00,Chip Transaction,300003,West Covina,CA,91792.0,5912,,No
"""

IBM_AML_ACCOUNTS_FIXTURE = """Bank Name,Bank ID,Account Number,Entity ID,Entity Name
Switzerland Bank #101,101,8000A1111,ENT_CORP_1,Corporation #1001
Germany Bank #202,202,8000A2222,ENT_CORP_1,Corporation #1001
UK Bank #303,303,8000A3333,ENT_PART_2,Partnership #2002
France Bank #404,404,8000A4444,ENT_PART_2,Partnership #2002
Switzerland Bank #101,101,8000A5555,ENT_PRIV_3,Sole Proprietorship #3003
US Bank #505,505,8000A6666,ENT_PRIV_4,Individual #4004
"""

IBM_AML_TRANS_FIXTURE = """Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 09:10,101,8000A1111,202,8000A2222,1250.00,Euro,1200.00,Swiss Franc,Credit Card,0
2022/09/02 10:20,101,8000A1111,303,8000A3333,850.00,US Dollar,810.00,Swiss Franc,Wire,0
2022/09/03 11:30,202,8000A2222,101,8000A1111,640.00,Swiss Franc,620.00,Euro,Credit Card,0
2022/09/04 14:15,303,8000A3333,404,8000A4444,4900.00,Euro,4200.00,UK Pound,Cash,1
2022/09/05 16:40,404,8000A4444,303,8000A3333,980.00,Euro,980.00,Euro,Credit Card,0
2022/09/02 08:05,101,8000A5555,505,8000A6666,310.00,Swiss Franc,310.00,Swiss Franc,Credit Card,0
2022/09/05 19:25,101,8000A5555,101,8000A1111,145.00,Swiss Franc,145.00,Swiss Franc,ACH,0
2022/09/03 12:12,505,8000A6666,101,8000A5555,220.00,US Dollar,220.00,US Dollar,Credit Card,0
"""


def _extract_embedded_data(html: str) -> dict:
    m = re.search(r"const DATA = (\{.*?\});\n", html, flags=re.DOTALL)
    assert m is not None
    return json.loads(m.group(1).replace("<\\/", "</").replace("<\\!--", "<!--"))


def test_map_ibm_credit_card_preserves_multi_account_plastics_and_dashboard(tmp_path: Path) -> None:
    u_p = tmp_path / "sd254_users.csv"
    c_p = tmp_path / "sd254_cards.csv"
    t_p = tmp_path / "txns.csv"
    u_p.write_text(IBM_USERS_FIXTURE, encoding="utf-8")
    c_p.write_text(IBM_CARDS_FIXTURE, encoding="utf-8")
    t_p.write_text(IBM_TXNS_FIXTURE, encoding="utf-8")
    out_dir = tmp_path / "ibm_cc_out"

    meta = map_ibm_credit_card(u_p, c_p, t_p, out_dir, max_users=10, months=6, seed=7)
    assert meta["customers"] == 3
    assert meta["accounts"] >= 5  # Users 0 and 1 each own 2 accounts (by Card Type/Brand)
    assert meta["cards"] == 6

    bundle = load_dataset(out_dir)
    assert bundle.diagnostics.statement_scale == 100.0
    assert bundle.diagnostics.balance_scale == 100.0
    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    assert bundle.diagnostics.out_of_cycle_txn_rate < 0.02

    # User 0 has 2 accounts and 3 cards/plastics with preserved issue numbers
    u0_accts = bundle.accounts[bundle.accounts["customer_id"] == "IBMCC_U0000"]
    assert len(u0_accts) == 2
    u0_cards = bundle.cards[bundle.cards["customer_id"] == "IBMCC_U0000"]
    assert len(u0_cards) == 3
    assert set(u0_cards["plastic_issue_nbr"]) >= {"1", "2", "3"}

    # Ensure valid_from_date <= valid_to_date even for pre-2010 expired cards (PG CHECK constraint)
    assert (bundle.cards["valid_to_date"] >= bundle.cards["valid_from_date"]).all()

    # Dashboard renders multi-account customer & plastics with transactions cleanly
    res = CustomerClassifier(seed=7).fit_predict(bundle)
    html = render_dashboard_html(datasets={"IBM Credit Card": (bundle, res)})
    ds = _extract_embedded_data(html)["datasets"]["IBM Credit Card"]
    assert ds["portfolio"]["multi_account_customers"] >= 2
    assert ds["portfolio"]["plastics_with_txns_count"] >= 5


def test_map_ibm_aml_builds_commercial_kost_hierarchy_and_private_entities(tmp_path: Path) -> None:
    a_p = tmp_path / "HI-Small_accounts.csv"
    t_p = tmp_path / "HI-Small_Trans.csv"
    a_p.write_text(IBM_AML_ACCOUNTS_FIXTURE, encoding="utf-8")
    t_p.write_text(IBM_AML_TRANS_FIXTURE, encoding="utf-8")
    out_dir = tmp_path / "ibm_aml_out"

    meta = map_ibm_aml(a_p, t_p, out_dir, max_entities=10, months=6, seed=9)
    assert meta["customers"] == 4
    assert meta["accounts"] == 6

    bundle = load_dataset(out_dir)
    assert bundle.diagnostics.statement_scale == 100.0
    assert bundle.diagnostics.balance_scale == 100.0
    assert bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    assert bundle.diagnostics.out_of_cycle_txn_rate < 0.02

    # Corporations & Partnerships -> COMMERCIAL with explicit kost_path; Individuals/Sole Prop -> PRIVATE
    segs = set(bundle.accounts["segment_code"])
    assert segs == {"COMMERCIAL", "PRIVATE"}
    assert "kost_path" in bundle.cards.columns
    com_cards = bundle.cards[
        bundle.cards["account_id"].isin(
            bundle.accounts[bundle.accounts["segment_code"] == "COMMERCIAL"]["account_id"]
        )
    ]
    assert (com_cards["kost_path"].str.count("/") >= 1).all()

    res = CustomerClassifier(seed=9).fit_predict(bundle)
    html = render_dashboard_html(datasets={"IBM AML Banking": (bundle, res)})
    ds = _extract_embedded_data(html)["datasets"]["IBM AML Banking"]
    port = ds["portfolio"]
    assert port["commercial_tla_count"] >= 2
    assert port["private_tla_count"] >= 2
    assert port["kost_explicit_accounts"] >= 2
    assert port["multi_account_customers"] >= 2
    assert port["plastics_with_txns_count"] >= 4
