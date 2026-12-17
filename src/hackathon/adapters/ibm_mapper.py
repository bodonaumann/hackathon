"""Adapters mapping IBM Synthetic Credit Card and IBM AML Banking datasets into canonical 7-table schema."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import random
import re
from pathlib import Path
from typing import Any

from hackathon.contract.schema import ISO_MCC_LABELS, MCC_GROUP_LABELS
from hackathon.synth.generate import (
    MERCHANT_CATEGORIES,
    TXN_TYPE_CODES,
    _add_months,
    _fmt_chf,
    _fmt_date,
    _safe_date,
)

USD_TO_CHF: float = 0.90
CURRENCY_TO_ISO: dict[str, tuple[str, float]] = {
    "US Dollar": ("USD", 0.90),
    "Euro": ("EUR", 0.96),
    "Swiss Franc": ("CHF", 1.00),
    "UK Pound": ("GBP", 1.12),
    "Canadian Dollar": ("CAD", 0.66),
    "Australian Dollar": ("AUD", 0.59),
    "Yen": ("JPY", 0.0062),
    "Yuan": ("CNY", 0.125),
    "Rupee": ("INR", 0.011),
    "Shekel": ("ILS", 0.25),
    "Ruble": ("RUB", 0.010),
    "Mexican Peso": ("MXN", 0.050),
    "Brazil Real": ("BRL", 0.17),
    "Saudi Riyal": ("SAR", 0.24),
    "Bitcoin": ("BTC", 18500.0),
}

_MCC_GROUP_BY_PREFIX: tuple[tuple[tuple[str, ...], str], ...] = (
    (("5411", "5422", "5462", "5499", "5300"), "10"),
    (("5811", "5812", "5813", "5814", "5921"), "20"),
    (("5094", "5944"), "31"),
    (("5200", "5211", "5251", "5310", "5311", "5399", "5611", "5621", "5651", "5661", "5691", "5712", "5722", "5732", "5941", "5942", "5943", "5945", "5947", "5970", "5977", "5992", "5995"), "30"),
    (("5734", "5735", "5815", "5816", "5817", "5818", "5964", "5968", "5969", "5999", "7372"), "40"),
    (("3000", "4511", "4722", "7011", "7012"), "50"),
    (("7512",), "51"),
    (("4111", "4112", "4121", "4131", "4215", "4784", "4789", "5511", "5533", "5541", "5542", "7523", "7538"), "60"),
    (("4829", "6010", "6011", "6012", "6051"), "70"),
    (("4812", "4814", "4816", "4899", "4900", "6211", "6300", "6513", "7311", "7399", "8211", "8220", "8299", "8398", "8661", "8999", "9222", "9311", "9399", "9402"), "80"),
    (("0742", "5912", "7210", "7230", "7298", "8011", "8021", "8043", "8062", "8099"), "90"),
    (("7832", "7922", "7991", "7996", "7997"), "95"),
    (("7995",), "96"),
)
_MCC_TO_GROUP: dict[str, str] = {
    code: grp for codes, grp in _MCC_GROUP_BY_PREFIX for code in codes
}

_BANK_COUNTRY_MAP: tuple[tuple[str, str], ...] = (
    ("switzerland", "CH"),
    ("swiss", "CH"),
    ("zurich", "CH"),
    ("germany", "DE"),
    ("france", "FR"),
    ("italy", "IT"),
    ("uk ", "UK"),
    ("britain", "UK"),
    ("spain", "ES"),
    ("portugal", "PT"),
    ("canada", "CA"),
    ("mexico", "MX"),
    ("brazil", "BR"),
    ("japan", "JP"),
    ("china", "CN"),
    ("india", "IN"),
    ("israel", "IL"),
    ("russia", "RU"),
    ("australia", "AU"),
    ("saudi", "SA"),
)


def _hash16(seed_str: str) -> str:
    return hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:16].upper()


def _parse_money(raw: str) -> float:
    cleaned = re.sub(r"[^0-9.\-]", "", str(raw or ""))
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _write_csv(path: Path, header: tuple[str, ...], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _build_merchant_categories_rows(seen_mccs: set[str]) -> list[list[str]]:
    rows_by_mcc: dict[str, list[str]] = {r[0]: list(r) for r in MERCHANT_CATEGORIES}
    for mcc in sorted(seen_mccs):
        code = mcc.strip()
        if not code or code in rows_by_mcc:
            continue
        grp = _MCC_TO_GROUP.get(code, "30")
        cat_name = ISO_MCC_LABELS.get(code, f"Merchant Category {code}")
        grp_name = MCC_GROUP_LABELS.get(grp, "Retail")
        rows_by_mcc[code] = [code, cat_name, grp, grp_name]
    return [rows_by_mcc[k] for k in sorted(rows_by_mcc)]


def _parse_mm_yyyy(raw: str, fallback: dt.date) -> dt.date:
    s = str(raw or "").strip()
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            m, y = int(parts[0]), int(parts[1])
            if 1 <= m <= 12 and 1970 <= y <= 2099:
                return dt.date(y, m, 1)
    return fallback


def _bank_region_code(bank_name: str) -> str:
    low = str(bank_name or "").lower()
    for kw, code in _BANK_COUNTRY_MAP:
        if kw in low:
            return code
    return "US"


def _emit_statement_and_payment_txns(
    *,
    prefix: str,
    aid: str,
    credit_limit_chf: float,
    months: int,
    end_ym: tuple[int, int],
    cycle_spend_txns: dict[int, list[dict[str, Any]]],
    pay_profile: str,
    fixed_pay_code: str,
    rng: random.Random,
    txn_counter: list[int],
    stmt_counter: list[int],
) -> tuple[list[list[str]], list[list[str]], int, str, dt.date, float, str]:
    """Build exact double-entry monthly statements (100x Rappen) and settlement/fee/interest txns."""
    stmt_rows: list[list[str]] = []
    extra_txns: list[list[str]] = []
    limit_r = max(100_00, round(credit_limit_chf * 100))
    opening_r = 0
    if pay_profile in {"chronic_revolver", "delinquent"}:
        opening_r = round(limit_r * rng.uniform(0.30, 0.58))
    elif pay_profile == "conv_revolver":
        opening_r = round(limit_r * rng.uniform(0.05, 0.15))

    hist_tokens: list[str] = []
    highest_pay_chf = 0.0
    highest_pay_date = dt.date(end_ym[0], end_ym[1], 1)
    delinq_cnt = 0
    consec_delinq = 0

    for c_idx in range(months):
        offset = -(months - 1 - c_idx)
        cy, cm = _add_months(end_ym[0], end_ym[1], offset)
        p_start = dt.date(cy, cm, 1)
        p_end = _safe_date(cy, cm, 28)
        due_d = _safe_date(*_add_months(cy, cm, 1), 15)

        cy_txns = cycle_spend_txns.get(c_idx, [])
        debits_r = 0
        credits_r = 0
        for tx in cy_txns:
            amt_r = round(float(tx["posting_amount"]) * 100)
            if tx["dc"] == "DEBT":
                debits_r += amt_r
            else:
                credits_r += amt_r

        # Add debit interest / late fees for revolving / delinquent profiles
        if opening_r > 0 and pay_profile in {"chronic_revolver", "delinquent"}:
            intr_r = max(150, round(opening_r * 0.0115))
            debits_r += intr_r
            txn_counter[0] += 1
            extra_txns.append([
                f"{prefix}_T{txn_counter[0]:08d}", aid, "1010", _fmt_date(p_end),
                "CHF", _fmt_chf(intr_r / 100.0), "CHF", _fmt_chf(intr_r / 100.0),
                "", "DEBT", "", "1", "00.00.01", "Debit Interest", _fmt_date(p_end),
                "", "", "", "", "", "", "", "", "", "0",
            ])

        missed_cycle = (
            pay_profile == "delinquent"
            and (c_idx >= months - 3 or rng.random() < 0.45)
        )
        if missed_cycle and (opening_r + debits_r) > 0:
            fee_r = 2500
            debits_r += fee_r
            delinq_cnt += 1
            txn_counter[0] += 1
            extra_txns.append([
                f"{prefix}_T{txn_counter[0]:08d}", aid, "1060", _fmt_date(p_end),
                "CHF", _fmt_chf(fee_r / 100.0), "CHF", _fmt_chf(fee_r / 100.0),
                "", "DEBT", "", "1", "00.00.02", "Late Reminder Fee", _fmt_date(p_end),
                "", "", "", "", "", "", "", "", "", "0",
            ])

        # Payment toward prior opening balance (or current cycle balance when opening == 0)
        due_base_r = max(0, opening_r if opening_r > 0 else debits_r)
        if due_base_r == 0:
            pay_r = 0
            tok = "Z"
            consec_delinq = 0
        elif missed_cycle:
            pay_r = 0 if rng.random() < 0.7 else round(due_base_r * 0.03)
            consec_delinq = min(9, consec_delinq + 1)
            tok = str(consec_delinq)
        elif pay_profile == "transactor":
            pay_r = opening_r if opening_r > 0 else max(0, debits_r - credits_r)
            tok = "B"
            consec_delinq = 0
        elif pay_profile == "conv_revolver":
            if c_idx % 3 == 1:
                pay_r = round(due_base_r * rng.uniform(0.35, 0.65))
                tok = "M"
            else:
                pay_r = opening_r if opening_r > 0 else max(0, debits_r - credits_r)
                tok = "B"
            consec_delinq = 0
        else:  # chronic_revolver
            pay_r = max(2000, round(due_base_r * rng.uniform(0.08, 0.22)))
            pay_r = min(pay_r, max(0, opening_r + debits_r - credits_r))
            tok = "M"
            consec_delinq = 0

        if pay_r > 0:
            credits_r += pay_r
            pay_d = _safe_date(cy, cm, 15)
            txn_counter[0] += 1
            pay_chf = pay_r / 100.0
            if pay_chf > highest_pay_chf:
                highest_pay_chf = pay_chf
                highest_pay_date = pay_d
            extra_txns.append([
                f"{prefix}_T{txn_counter[0]:08d}", aid, "1080", _fmt_date(pay_d),
                "CHF", _fmt_chf(pay_chf), "CHF", _fmt_chf(pay_chf),
                "", "CRED", "", "1", "08.00.00", "Account Payment", _fmt_date(pay_d),
                "", "", "", "", "", "", "", "", "", "0",
            ])

        closing_r = opening_r + debits_r - credits_r
        min_pay_r = max(0, min(closing_r, max(5000, round(closing_r * 0.05)))) if closing_r > 0 else 0
        stmt_counter[0] += 1
        stmt_rows.append([
            f"{prefix}_S{stmt_counter[0]:07d}",
            aid,
            _fmt_date(p_end),
            _fmt_date(p_start),
            _fmt_date(p_end),
            _fmt_date(due_d),
            "CHF",
            str(opening_r),
            str(debits_r),
            str(credits_r),
            str(closing_r),
            str(min_pay_r),
            str(limit_r),
            fixed_pay_code,
            "REGL",
        ])
        hist_tokens.append(tok)
        opening_r = closing_r

    payment_history = "".join(reversed(hist_tokens)).ljust(24, "Z")[:24]
    auto_status = "DQPD" if delinq_cnt >= 2 else ""
    return stmt_rows, extra_txns, opening_r, payment_history, highest_pay_date, highest_pay_chf, auto_status


def map_ibm_credit_card(
    users_csv: Path,
    cards_csv: Path,
    txns_csv: Path,
    out_dir: Path,
    *,
    max_users: int = 80,
    months: int = 12,
    seed: int = 2026,
) -> dict[str, int]:
    """Map IBM Synthetic Credit Card Transactions (users + cards + txns) into canonical 7-table schema."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load users (indexed 0..N-1)
    users: dict[int, dict[str, str]] = {}
    with users_csv.open(encoding="utf-8-sig") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            users[idx] = row

    # 2. Load cards keyed by (user_idx, card_idx)
    cards_by_user: dict[int, list[dict[str, str]]] = {}
    with cards_csv.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                u_idx = int(row["User"])
            except (KeyError, ValueError):
                continue
            cards_by_user.setdefault(u_idx, []).append(row)

    # 3. Stream transactions for users with txns (up to max_users; drop last user if slice truncated)
    txns_by_user_card: dict[tuple[int, int], list[dict[str, Any]]] = {}
    seen_users_order: list[int] = []
    seen_users_set: set[int] = set()
    max_ym_by_user: dict[int, tuple[int, int]] = {}
    err_cnt_by_user: dict[int, int] = {}
    fraud_cnt_by_user: dict[int, int] = {}

    with txns_csv.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                u_idx = int(row["User"])
                c_idx = int(row["Card"])
                yr = int(row["Year"])
                mo = int(row["Month"])
                dy = int(row["Day"])
            except (KeyError, ValueError):
                continue
            if u_idx not in seen_users_set:
                if len(seen_users_order) >= max_users + 1:
                    break
                seen_users_set.add(u_idx)
                seen_users_order.append(u_idx)
            amt_usd = _parse_money(row.get("Amount", "0"))
            mcc_raw = str(row.get("MCC", "") or "").strip().zfill(4)
            if len(mcc_raw) > 4 or not mcc_raw.isdigit():
                mcc_raw = "5311"
            err_txt = str(row.get("Errors?", "") or "").strip()
            if "Insufficient Balance" in err_txt:
                err_cnt_by_user[u_idx] = err_cnt_by_user.get(u_idx, 0) + 1
            if str(row.get("Is Fraud?", "") or "").strip().lower() == "yes":
                fraud_cnt_by_user[u_idx] = fraud_cnt_by_user.get(u_idx, 0) + 1
            ym = (yr, mo)
            if u_idx not in max_ym_by_user or ym > max_ym_by_user[u_idx]:
                max_ym_by_user[u_idx] = ym
            txns_by_user_card.setdefault((u_idx, c_idx), []).append({
                "yr": yr,
                "mo": mo,
                "dy": min(28, max(1, dy)),
                "time": str(row.get("Time", "12:00") or "12:00").strip(),
                "amt_usd": amt_usd,
                "chip": str(row.get("Use Chip", "") or "").strip(),
                "merch": str(row.get("Merchant Name", "") or "").strip(),
                "city": str(row.get("Merchant City", "") or "").strip(),
                "state": str(row.get("Merchant State", "") or "").strip(),
                "mcc": mcc_raw,
            })

    # If slice stopped mid-user (> max_users seen), drop the final potentially partial user
    selected_users = (
        seen_users_order[:max_users]
        if len(seen_users_order) > max_users
        else seen_users_order
    )
    selected_users = [u for u in selected_users if u in users and u in cards_by_user]

    cust_rows: list[list[str]] = []
    acct_rows: list[list[str]] = []
    card_rows: list[list[str]] = []
    stmt_rows: list[list[str]] = []
    txn_rows: list[list[str]] = []
    seen_mccs: set[str] = set()
    txn_counter = [0]
    stmt_counter = [0]

    for u_idx in selected_users:
        u = users[u_idx]
        cid = f"IBMCC_U{u_idx:04d}"
        person = str(u.get("Person", f"User {u_idx}") or f"User {u_idx}").strip()
        parts = person.split(" ", 1)
        fn = parts[0]
        ln = parts[1] if len(parts) > 1 else "IBM"
        by = int(u.get("Birth Year") or 1980)
        bm = min(12, max(1, int(u.get("Birth Month") or 1)))
        bdate = dt.date(by, bm, 1)
        gender = "FEML" if str(u.get("Gender", "")).lower().startswith("f") else "MALE"
        state = (str(u.get("State", "US") or "US").strip().upper() or "US")[:2]
        branch = f"US{state}"
        income = _parse_money(u.get("Yearly Income - Person", "50000"))
        debt = _parse_money(u.get("Total Debt", "0"))
        fico = int(_parse_money(u.get("FICO Score", "700")) or 700)
        dti = debt / max(1.0, income)
        err_n = err_cnt_by_user.get(u_idx, 0)

        cust_rows.append([
            cid, fn, ln, _fmt_date(bdate), "ENGL", gender, branch, f"IBMCC_M{u_idx:04d}",
        ])

        # Group user's cards by Card Type -> multi-account customer when user has Credit + Debit/Prepaid
        by_type: dict[str, list[dict[str, str]]] = {}
        for cr in cards_by_user[u_idx]:
            ctype = str(cr.get("Card Type", "Credit") or "Credit").strip()
            bucket = "CREDIT" if "credit" in ctype.lower() else ("PREPAID" if "prepaid" in ctype.lower() else "DEBIT")
            by_type.setdefault(bucket, []).append(cr)

        end_ym = max_ym_by_user.get(u_idx, (2019, 12))
        ym_to_cidx = {_add_months(end_ym[0], end_ym[1], -(months - 1 - i)): i for i in range(months)}

        for slot_i, (bucket, grp_cards) in enumerate(sorted(by_type.items()), start=1):
            aid = f"IBMCC_A{u_idx:04d}_{slot_i:02d}"
            # High-income users with multiple structures have their Credit account as COMMERCIAL
            is_com = income >= 100_000 and len(by_type) >= 2 and bucket == "CREDIT"
            seg_code = "COMMERCIAL" if is_com else "PRIVATE"
            acct_type = (
                "0001"
                if is_com
                else ("0001" if slot_i == 1 else ("0002" if slot_i == 2 else "0003"))
            )
            tla_id = f"IBMCC_TLA_{u_idx:04d}" if is_com else aid

            raw_limits = [max(500.0, _parse_money(c.get("Credit Limit", "5000")) * USD_TO_CHF) for c in grp_cards]
            acct_limit_chf = round(max(raw_limits), 2)
            cash_limit_chf = round(min(4000.0, max(800.0, acct_limit_chf * 0.25)), 2)

            if fico < 610 or err_n >= 40:
                pay_profile = "delinquent"
                fp_code = "MINP" if rng.random() < 0.65 else "FULL"
            elif fico < 670 or dti > 1.8:
                pay_profile = "chronic_revolver"
                fp_code = "MINP" if rng.random() < 0.70 else "FULL"
            elif fico < 720 or dti > 1.0:
                pay_profile = "conv_revolver"
                fp_code = "FULL" if rng.random() < 0.75 else "MINP"
            else:
                pay_profile = "transactor"
                fp_code = "FULL" if rng.random() < 0.85 else "MINP"

            # Collect transactions in the latest `months` cycles across all cards in this account
            cycle_txns: dict[int, list[dict[str, Any]]] = {}
            acct_card_rows: list[dict[str, Any]] = []
            earliest_open = dt.date(2015, 1, 1)

            for card_pos, cr in enumerate(grp_cards):
                c_idx = int(cr["CARD INDEX"])
                card_id = f"IBMCC_C{u_idx:04d}_{c_idx:02d}"
                plastic_id = f"IBMCC_P{u_idx:04d}_{c_idx:02d}"
                chash = _hash16(f"IBMCC:{u_idx}:{c_idx}")
                raw_pan = re.sub(r"\D", "", str(cr.get("Card Number", "") or ""))
                pan = (raw_pan[:16] if len(raw_pan) >= 16 else f"4000{u_idx:06d}{c_idx:06d}")
                # Ensure unique PAN across dataset
                pan = f"{pan[:6]}{int(_hash16(f'PAN:{u_idx}:{c_idx}')[:10], 16) % 10_000_000_000:010d}"

                brand_raw = str(cr.get("Card Brand", "Visa") or "Visa").strip().lower()
                org = "MC" if "master" in brand_raw else ("AMEX" if "amex" in brand_raw else "VISA")
                c_lim = round(max(500.0, _parse_money(cr.get("Credit Limit", "5000")) * USD_TO_CHF), 2)
                prod = (
                    "DIAMOND" if c_lim >= 22000 else
                    "GOLD" if c_lim >= 11000 else
                    "SILVER" if c_lim >= 5500 else "CLASSIC"
                )
                open_d = _parse_mm_yyyy(cr.get("Acct Open Date", ""), dt.date(2014, 1, 1))
                earliest_open = min(earliest_open, open_d)
                exp_d = _parse_mm_yyyy(cr.get("Expires", ""), dt.date(2025, 12, 1))
                valid_from = dt.date(max(1995, exp_d.year - 5), exp_d.month, 1)
                valid_to = _safe_date(exp_d.year, exp_d.month, 28)
                if valid_to < valid_from:
                    valid_from = dt.date(valid_to.year, valid_to.month, 1)
                issue_nbr = str(max(1, int(_parse_money(cr.get("Cards Issued", "1")) or 1)))
                dark_web = str(cr.get("Card on Dark Web", "No") or "No").strip().lower() == "yes"

                raw_txns = txns_by_user_card.get((u_idx, c_idx), [])
                in_window = [tx for tx in raw_txns if (tx["yr"], tx["mo"]) in ym_to_cidx]
                # Cap per card per cycle to keep dashboard responsive while preserving real distribution
                online_n = sum(1 for tx in in_window if "online" in tx["chip"].lower())
                is_virt = "1" if (card_pos > 0 and len(in_window) > 0 and online_n / len(in_window) >= 0.30) else "0"
                is_blocked = dark_web and card_pos > 0 and len(in_window) == 0
                c_status = "BLOCKED" if is_blocked else "READY"
                p_status = "CANI" if is_blocked else ""
                prod_status = "DEST" if is_blocked else "PROD"
                style_code = "COMG" if is_com else ("0608" if prod in {"GOLD", "DIAMOND"} else "0603")
                kost_path = (
                    f"{branch}/CORP/{org}"
                    if (is_com and card_pos > 0)
                    else (f"{branch}/CORP" if is_com else "")
                )

                acct_card_rows.append({
                    "card_id": card_id,
                    "plastic_id": plastic_id,
                    "chash": chash,
                    "pan": pan,
                    "prod": prod,
                    "org": org,
                    "status": c_status,
                    "p_status": p_status,
                    "prod_status": prod_status,
                    "issue_nbr": issue_nbr,
                    "style_code": style_code,
                    "issue_d": valid_from,
                    "valid_from": valid_from,
                    "valid_to": valid_to,
                    "c_lim": c_lim,
                    "is_virt": is_virt,
                    "kost_path": kost_path,
                })

                for tx in in_window[:300]:
                    ci = ym_to_cidx[(tx["yr"], tx["mo"])]
                    amt_chf = round(abs(tx["amt_usd"]) * USD_TO_CHF, 2)
                    if amt_chf <= 0.0:
                        continue
                    is_rev = tx["amt_usd"] < 0
                    mcc = tx["mcc"]
                    seen_mccs.add(mcc)
                    if is_rev:
                        t_code, dc = "1100", "CRED"
                    elif mcc == "7995":
                        t_code, dc = "1040", "DEBT"
                    elif mcc == "6011":
                        t_code, dc = "1140", "DEBT"
                    else:
                        t_code, dc = "1030", "DEBT"
                    t_date = dt.date(tx["yr"], tx["mo"], tx["dy"])
                    t_time = tx["time"].replace(":", ".")
                    if len(t_time) == 5:
                        t_time += ".00"
                    is_fx = bool(tx["state"] and tx["state"].upper() != state and tx["city"].upper() != "ONLINE")
                    txn_curr = "EUR" if (is_fx and len(tx["state"]) != 2) else ("USD" if is_fx else "CHF")
                    fx_rate = "0.960000" if txn_curr == "EUR" else ("0.900000" if txn_curr == "USD" else "1.000000")
                    mk_pct = "0.0150" if is_fx else "0.0000"
                    mk_amt = _fmt_chf(amt_chf * 0.015) if is_fx else "0"
                    txn_amt = round(amt_chf / (0.96 if txn_curr == "EUR" else (0.90 if txn_curr == "USD" else 1.0)), 2)

                    txn_counter[0] += 1
                    rec_row = [
                        f"IBMCC_T{txn_counter[0]:08d}", aid, t_code, _fmt_date(t_date),
                        txn_curr, _fmt_chf(txn_amt), "CHF", _fmt_chf(amt_chf),
                        chash, dc, mcc, "1", t_time,
                        f"{tx['chip'] or 'Card'} {tx['city']}".strip()[:32], _fmt_date(t_date),
                        mk_pct, mk_amt, fx_rate, _hash16(f"AUTH:{txn_counter[0]}")[:6],
                        tx["merch"][:16] or "IBM_MERCH",
                        f"IBM MERCH {tx['merch'][:10]}".strip(),
                        (tx["city"] or "ONLINE")[:20],
                        (tx["state"] or "USA")[:3].upper(),
                        f"T{c_idx:02d}{txn_counter[0] % 9999:04d}",
                        "0",
                    ]
                    txn_rows.append(rec_row)
                    cycle_txns.setdefault(ci, []).append({"posting_amount": amt_chf, "dc": dc})

            s_rows, p_txns, final_bal_r, pay_hist, hi_pay_d, hi_pay_chf, auto_st = (
                _emit_statement_and_payment_txns(
                    prefix="IBMCC",
                    aid=aid,
                    credit_limit_chf=acct_limit_chf,
                    months=months,
                    end_ym=end_ym,
                    cycle_spend_txns=cycle_txns,
                    pay_profile=pay_profile,
                    fixed_pay_code=fp_code,
                    rng=rng,
                    txn_counter=txn_counter,
                    stmt_counter=stmt_counter,
                )
            )
            stmt_rows.extend(s_rows)
            txn_rows.extend(p_txns)

            active_cards_n = sum(1 for c in acct_card_rows if c["status"] == "READY")
            acct_rows.append([
                "IBM1", acct_type, aid, cid,
                _fmt_chf(acct_limit_chf), _fmt_chf(cash_limit_chf),
                str(months), "28", str(active_cards_n),
                str(final_bal_r), auto_st, "", "1" if fp_code == "FULL" else "0",
                _fmt_date(earliest_open), pay_hist,
                _fmt_date(hi_pay_d), _fmt_chf(hi_pay_chf),
                "NOGR", fp_code, "1" if is_com else "0", seg_code, tla_id,
            ])

            bal_chf = final_bal_r / 100.0
            for c in acct_card_rows:
                avail_chf = 0.0 if c["status"] != "READY" else max(0.0, round(c["c_lim"] - bal_chf, 2))
                card_rows.append([
                    c["card_id"], aid, cid, c["prod"], c["org"], c["chash"], c["pan"],
                    c["status"], c["p_status"], c["plastic_id"], c["issue_nbr"], c["style_code"],
                    c["prod_status"], _fmt_date(c["issue_d"]), _fmt_date(c["valid_from"]),
                    _fmt_date(c["valid_to"]), f"{ln} {fn}"[:20], "CHF",
                    _fmt_chf(c["c_lim"]), _fmt_chf(cash_limit_chf), _fmt_chf(avail_chf), "0",
                    fn, ln, _fmt_date(bdate), branch, "1", c["is_virt"], "1", c["kost_path"],
                ])

    _write_csv(
        out_dir / "customers.csv",
        ("customer_id", "first_name", "family_name", "birth_date", "language_code",
         "gender_code", "branch_code", "main_contact_id"),
        cust_rows,
    )
    _write_csv(
        out_dir / "accounts.csv",
        ("institution_code", "account_type_code", "account_id", "customer_id", "credit_limit_amt",
         "cash_limit_amt", "current_cycle_nbr", "preferred_cycle_day", "number_active_cards",
         "current_balance_amt", "auto_status_code", "manual_status_code", "direct_debit_flag",
         "open_date", "payment_history", "highest_payment_date", "highest_payment_amt",
         "guarantee_type_code", "fixed_payment_code", "travel_insurance_flag", "segment_code",
         "tla_id"),
        acct_rows,
    )
    _write_csv(
        out_dir / "cards.csv",
        ("card_id", "account_id", "customer_id", "product", "card_organization_code",
         "card_number_hash", "pan", "card_status", "plastic_status_code", "plastic_id",
         "plastic_issue_nbr", "plastic_style_code", "production_status_code", "issue_date",
         "valid_from_date", "valid_to_date", "embosser_name", "currency_code",
         "spending_limit_amt", "cash_limit_amt", "available_amt", "transferable_credit_amt",
         "holder_first_name", "holder_family_name", "holder_birth_date", "branch_code",
         "secure3d_enrolled", "is_virtual", "money_send_flag", "kost_path"),
        card_rows,
    )
    _write_csv(
        out_dir / "account_statements.csv",
        ("statement_id", "account_id", "statement_date", "period_start_date", "period_end_date",
         "payment_due_date", "currency_code", "opening_balance_amt", "total_debits_amt",
         "total_credits_amt", "closing_balance_amt", "closing_min_payment_amt",
         "credit_limit_amt", "fixed_payment_code", "statement_type_code"),
        stmt_rows,
    )
    _write_csv(
        out_dir / "cleared_transactions.csv",
        ("transaction_id", "account_id", "txn_type_code", "txn_date", "txn_currency",
         "txn_amount", "posting_currency", "posting_amount", "card_number_hash",
         "debit_credit_code", "mcc", "on_statement_flag", "txn_time", "txn_description",
         "posting_date", "markup_pct", "markup_amt", "exchange_rate", "authorization_code",
         "merchant_id", "merchant_name", "merchant_city", "merchant_country",
         "terminal_id", "dcc_flag"),
        txn_rows,
    )
    _write_csv(
        out_dir / "merchant_categories.csv",
        ("mcc", "category_name", "mcc_group", "group_name"),
        _build_merchant_categories_rows(seen_mccs),
    )
    _write_csv(
        out_dir / "txn_type_codes.csv",
        ("institution_code", "txn_type_code", "description", "type_group", "debit_credit_code"),
        [list(r) for r in TXN_TYPE_CODES],
    )
    return {
        "customers": len(cust_rows),
        "accounts": len(acct_rows),
        "cards": len(card_rows),
        "statements": len(stmt_rows),
        "transactions": len(txn_rows),
    }


def map_ibm_aml(
    accounts_csv: Path,
    trans_csv: Path,
    out_dir: Path,
    *,
    max_entities: int = 120,
    months: int = 6,
    seed: int = 2026,
) -> dict[str, int]:
    """Map IBM AML Banking (HI-Small accounts + transactions) into canonical 7-table schema with KOST hierarchy."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stream outgoing transactions grouped by source Account Number
    txns_by_acct: dict[str, list[dict[str, Any]]] = {}
    laundering_by_acct: dict[str, int] = {}
    with trans_csv.open(encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty IBM AML transactions file: {trans_csv}")
        for row in reader:
            if len(row) < 11:
                continue
            ts_raw, _fb, from_acct, _tb, to_acct, _amt_r, rec_curr, amt_p, pay_curr, fmt, is_laun = row[:11]
            from_acct = from_acct.strip()
            if not from_acct:
                continue
            lst = txns_by_acct.setdefault(from_acct, [])
            if len(lst) >= 180:
                continue
            laun = 1 if is_laun.strip() == "1" else 0
            if laun:
                laundering_by_acct[from_acct] = laundering_by_acct.get(from_acct, 0) + 1
            lst.append({
                "ts": ts_raw.strip(),
                "to_acct": to_acct.strip(),
                "amt_paid": _parse_money(amt_p),
                "pay_curr": pay_curr.strip(),
                "rec_curr": rec_curr.strip(),
                "fmt": fmt.strip(),
                "laun": laun,
            })

    # 2. Load accounts and group by Entity ID (keep accounts that have transactions)
    entities: dict[str, dict[str, Any]] = {}
    with accounts_csv.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            acct_no = str(row.get("Account Number", "") or "").strip()
            if acct_no not in txns_by_acct:
                continue
            ent_id = str(row.get("Entity ID", "") or "").strip()
            if not ent_id:
                continue
            ent_name = str(row.get("Entity Name", ent_id) or ent_id).strip()
            ent = entities.setdefault(
                ent_id,
                {"ent_id": ent_id, "ent_name": ent_name, "accounts": []},
            )
            ent["accounts"].append({
                "acct_no": acct_no,
                "bank_id": str(row.get("Bank ID", "001") or "001").strip(),
                "bank_name": str(row.get("Bank Name", "Bank") or "Bank").strip(),
            })

    # 3. Select balanced mix: multi-account COMMERCIAL entities + PRIVATE entities + laundering cases
    def _is_commercial_entity(ename: str) -> bool:
        low = ename.lower()
        return low.startswith(("corporation", "partnership"))

    com_ents = [e for e in entities.values() if _is_commercial_entity(e["ent_name"])]
    priv_ents = [e for e in entities.values() if not _is_commercial_entity(e["ent_name"])]

    def _ent_sort_key(e: dict[str, Any]) -> tuple[int, int, int, str]:
        laun = sum(laundering_by_acct.get(a["acct_no"], 0) for a in e["accounts"])
        n_accts = len(e["accounts"])
        n_txns = sum(len(txns_by_acct.get(a["acct_no"], [])) for a in e["accounts"])
        return (1 if laun > 0 else 0, min(n_accts, 4), n_txns, e["ent_id"])

    com_ents.sort(key=_ent_sort_key, reverse=True)
    priv_ents.sort(key=_ent_sort_key, reverse=True)

    target_com = min(len(com_ents), max(1, round(max_entities * 0.60)))
    target_priv = min(len(priv_ents), max_entities - target_com)
    selected_ents = com_ents[:target_com] + priv_ents[:target_priv]
    if len(selected_ents) < max_entities:
        rem = max_entities - len(selected_ents)
        selected_ents.extend(com_ents[target_com : target_com + rem])

    cust_rows: list[list[str]] = []
    acct_rows: list[list[str]] = []
    card_rows: list[list[str]] = []
    stmt_rows: list[list[str]] = []
    txn_rows: list[list[str]] = []
    seen_mccs: set[str] = set()
    txn_counter = [0]
    stmt_counter = [0]
    end_ym = (2022, 9)

    for e in selected_ents:
        ent_id = e["ent_id"]
        ent_name = e["ent_name"]
        cid = f"IBMAML_E{ent_id}"
        is_com = _is_commercial_entity(ent_name)
        name_parts = ent_name.split(" ", 1)
        fn = name_parts[0]
        ln = name_parts[1] if len(name_parts) > 1 else ent_id
        first_region = _bank_region_code(e["accounts"][0]["bank_name"])
        branch = f"{first_region}HQ"
        bdate = dt.date(1975 + (int(_hash16(ent_id)[:4], 16) % 28), 1 + (int(_hash16(ent_id)[4:6], 16) % 12), 1)

        cust_rows.append([
            cid, fn, ln, _fmt_date(bdate), "ENGL", "CORP" if is_com else "MALE", branch, f"IBMAML_M{ent_id}",
        ])

        # Cap at 4 accounts per entity so one mega-corp doesn't dominate portfolio
        ent_accts = e["accounts"][:4]
        tla_id = f"IBMAML_TLA_{ent_id}" if is_com else ""

        for a_pos, ainfo in enumerate(ent_accts, start=1):
            acct_no = ainfo["acct_no"]
            aid = f"IBMAML_A{acct_no}"
            bank_id = ainfo["bank_id"]
            bank_name = ainfo["bank_name"]
            region = _bank_region_code(bank_name)
            seg_code = "COMMERCIAL" if is_com else "PRIVATE"
            acct_tla = tla_id if is_com else aid
            raw_txns = txns_by_acct.get(acct_no, [])
            laun_n = laundering_by_acct.get(acct_no, 0)

            # Group txns by payment format -> creates L2/L3 parent KOST + L4 child KOST cards for COMMERCIAL
            fmt_groups: dict[str, list[dict[str, Any]]] = {}
            for tx in raw_txns:
                fmt_key = tx["fmt"].upper().replace(" ", "_") or "CARD"
                fmt_groups.setdefault(fmt_key, []).append(tx)
            # Keep top 3 formats per account
            top_fmts = sorted(fmt_groups.items(), key=lambda kv: len(kv[1]), reverse=True)[:3]

            # Estimate realistic monthly spend & credit limit in CHF (winsorize extreme wire outliers)
            chf_amts: list[float] = []
            for _fk, flist in top_fmts:
                for tx in flist:
                    _iso, rate = CURRENCY_TO_ISO.get(tx["pay_curr"], ("USD", 0.90))
                    chf_amts.append(min(25000.0, max(5.0, tx["amt_paid"] * rate)))
            tot_chf = sum(chf_amts)
            avg_cycle_chf = max(400.0, tot_chf / max(1, months))
            acct_limit_chf = round(max(3000.0, min(120_000.0, avg_cycle_chf * rng.uniform(2.5, 4.5))), -2)
            cash_limit_chf = round(min(4000.0, max(800.0, acct_limit_chf * 0.25)), 2)

            if laun_n > 0:
                pay_profile = "delinquent"
                fp_code = "FULL" if rng.random() < 0.6 else "MINP"
            elif any(fk in {"CASH", "BITCOIN"} for fk, _ in top_fmts):
                pay_profile = "chronic_revolver"
                fp_code = "MINP"
            elif a_pos % 3 == 0:
                pay_profile = "conv_revolver"
                fp_code = "FULL"
            else:
                pay_profile = "transactor"
                fp_code = "FULL"

            cycle_txns: dict[int, list[dict[str, Any]]] = {}
            acct_card_rows: list[dict[str, Any]] = []

            for f_pos, (fmt_key, flist) in enumerate(top_fmts):
                card_id = f"IBMAML_C{acct_no}_{f_pos + 1:02d}"
                plastic_id = f"IBMAML_P{acct_no}_{f_pos + 1:02d}"
                chash = _hash16(f"IBMAML:{acct_no}:{fmt_key}")
                pan = f"5200{int(_hash16(f'AMLPAN:{acct_no}:{f_pos}')[:12], 16) % 1_000_000_000_000:012d}"
                org = "VISA" if f_pos % 2 == 0 else "MC"
                prod = "DIAMOND" if acct_limit_chf >= 30000 else ("GOLD" if acct_limit_chf >= 15000 else "SILVER")
                style_code = "COMG" if is_com else "0603"
                is_virt = "1" if fmt_key in {"ACH", "WIRE", "BITCOIN"} and f_pos > 0 else "0"
                # Commercial hierarchy: L2 = Region -> L3 = Bank Unit (direct HAKA on pos 0), L4 = Channel Sub-KOST (pos > 0)
                if is_com:
                    kost_path = (
                        f"{region}/BK-{bank_id}"
                        if f_pos == 0
                        else f"{region}/BK-{bank_id}/{fmt_key[:10]}"
                    )
                else:
                    kost_path = ""

                acct_card_rows.append({
                    "card_id": card_id,
                    "plastic_id": plastic_id,
                    "chash": chash,
                    "pan": pan,
                    "prod": prod,
                    "org": org,
                    "style_code": style_code,
                    "is_virt": is_virt,
                    "kost_path": kost_path,
                    "c_branch": f"{region}{bank_id[:2]}",
                })

                # Spread real transactions deterministically across `months` billing cycles
                for t_i, tx in enumerate(flist):
                    ci = t_i % months
                    cy, cm = _add_months(end_ym[0], end_ym[1], -(months - 1 - ci))
                    dy = 1 + ((t_i * 5 + f_pos * 3) % 27)
                    t_date = dt.date(cy, cm, dy)
                    pay_iso, rate = CURRENCY_TO_ISO.get(tx["pay_curr"], ("USD", 0.90))
                    rec_iso, _ = CURRENCY_TO_ISO.get(tx["rec_curr"], (pay_iso, rate))
                    amt_chf = round(min(18000.0, max(5.0, tx["amt_paid"] * rate)), 2)

                    if fmt_key == "CASH":
                        t_code, mcc = "1140", "6011"
                    elif fmt_key == "BITCOIN":
                        t_code, mcc = "1040", "7995"
                    elif fmt_key == "CREDIT_CARD":
                        t_code = "1030"
                        mcc = ("4511", "7011", "5411", "5812", "5311")[t_i % 5]
                    elif fmt_key in {"WIRE", "ACH"}:
                        t_code, mcc = "1030", "7399"
                    else:
                        t_code, mcc = "1030", "5999"
                    seen_mccs.add(mcc)

                    is_fx = pay_iso != "CHF" or pay_iso != rec_iso
                    mk_pct = "0.0150" if is_fx else "0.0000"
                    mk_amt = _fmt_chf(amt_chf * 0.015) if is_fx else "0"
                    txn_amt = round(amt_chf / max(0.0001, rate), 2) if pay_iso != "CHF" else amt_chf

                    txn_counter[0] += 1
                    txn_rows.append([
                        f"IBMAML_T{txn_counter[0]:08d}", aid, t_code, _fmt_date(t_date),
                        pay_iso, _fmt_chf(txn_amt), "CHF", _fmt_chf(amt_chf),
                        chash, "DEBT", mcc, "1", "12.00.00",
                        f"{tx['fmt']} {bank_name}"[:32], _fmt_date(t_date),
                        mk_pct, mk_amt, f"{rate:.6f}", _hash16(f"AMLAUTH:{txn_counter[0]}")[:6],
                        tx["to_acct"][:16] or "AML_CP",
                        f"CP {tx['to_acct'][:12]}".strip(),
                        bank_name[:20], region, f"B{bank_id[:6]}", "0",
                    ])
                    cycle_txns.setdefault(ci, []).append({"posting_amount": amt_chf, "dc": "DEBT"})

            s_rows, p_txns, final_bal_r, pay_hist, hi_pay_d, hi_pay_chf, auto_st = (
                _emit_statement_and_payment_txns(
                    prefix="IBMAML",
                    aid=aid,
                    credit_limit_chf=acct_limit_chf,
                    months=months,
                    end_ym=end_ym,
                    cycle_spend_txns=cycle_txns,
                    pay_profile=pay_profile,
                    fixed_pay_code=fp_code,
                    rng=rng,
                    txn_counter=txn_counter,
                    stmt_counter=stmt_counter,
                )
            )
            stmt_rows.extend(s_rows)
            txn_rows.extend(p_txns)

            acct_type = (
                "0001"
                if is_com
                else ("0001" if a_pos == 1 else ("0002" if a_pos == 2 else "0003"))
            )
            acct_rows.append([
                "AML1", acct_type, aid, cid,
                _fmt_chf(acct_limit_chf), _fmt_chf(cash_limit_chf),
                str(months), "28", str(len(acct_card_rows)),
                str(final_bal_r), auto_st, "", "1" if fp_code == "FULL" else "0",
                _fmt_date(dt.date(2019, 1, 1)), pay_hist,
                _fmt_date(hi_pay_d), _fmt_chf(hi_pay_chf),
                "BANK" if is_com else "NOGR", fp_code, "1" if is_com else "0", seg_code, acct_tla,
            ])

            bal_chf = final_bal_r / 100.0
            avail_chf = max(0.0, round(acct_limit_chf - bal_chf, 2))
            for idx_c, c in enumerate(acct_card_rows, start=1):
                card_rows.append([
                    c["card_id"], aid, cid, c["prod"], c["org"], c["chash"], c["pan"],
                    "READY", "", c["plastic_id"], str(idx_c), c["style_code"],
                    "PROD", _fmt_date(dt.date(2021, 1, 1)), _fmt_date(dt.date(2021, 1, 1)),
                    _fmt_date(dt.date(2026, 12, 28)), f"{fn} {ln}"[:20], "CHF",
                    _fmt_chf(acct_limit_chf), _fmt_chf(cash_limit_chf), _fmt_chf(avail_chf), "0",
                    fn, ln, _fmt_date(bdate), c["c_branch"], "1", c["is_virt"], "1", c["kost_path"],
                ])

    _write_csv(
        out_dir / "customers.csv",
        ("customer_id", "first_name", "family_name", "birth_date", "language_code",
         "gender_code", "branch_code", "main_contact_id"),
        cust_rows,
    )
    _write_csv(
        out_dir / "accounts.csv",
        ("institution_code", "account_type_code", "account_id", "customer_id", "credit_limit_amt",
         "cash_limit_amt", "current_cycle_nbr", "preferred_cycle_day", "number_active_cards",
         "current_balance_amt", "auto_status_code", "manual_status_code", "direct_debit_flag",
         "open_date", "payment_history", "highest_payment_date", "highest_payment_amt",
         "guarantee_type_code", "fixed_payment_code", "travel_insurance_flag", "segment_code",
         "tla_id"),
        acct_rows,
    )
    _write_csv(
        out_dir / "cards.csv",
        ("card_id", "account_id", "customer_id", "product", "card_organization_code",
         "card_number_hash", "pan", "card_status", "plastic_status_code", "plastic_id",
         "plastic_issue_nbr", "plastic_style_code", "production_status_code", "issue_date",
         "valid_from_date", "valid_to_date", "embosser_name", "currency_code",
         "spending_limit_amt", "cash_limit_amt", "available_amt", "transferable_credit_amt",
         "holder_first_name", "holder_family_name", "holder_birth_date", "branch_code",
         "secure3d_enrolled", "is_virtual", "money_send_flag", "kost_path"),
        card_rows,
    )
    _write_csv(
        out_dir / "account_statements.csv",
        ("statement_id", "account_id", "statement_date", "period_start_date", "period_end_date",
         "payment_due_date", "currency_code", "opening_balance_amt", "total_debits_amt",
         "total_credits_amt", "closing_balance_amt", "closing_min_payment_amt",
         "credit_limit_amt", "fixed_payment_code", "statement_type_code"),
        stmt_rows,
    )
    _write_csv(
        out_dir / "cleared_transactions.csv",
        ("transaction_id", "account_id", "txn_type_code", "txn_date", "txn_currency",
         "txn_amount", "posting_currency", "posting_amount", "card_number_hash",
         "debit_credit_code", "mcc", "on_statement_flag", "txn_time", "txn_description",
         "posting_date", "markup_pct", "markup_amt", "exchange_rate", "authorization_code",
         "merchant_id", "merchant_name", "merchant_city", "merchant_country",
         "terminal_id", "dcc_flag"),
        txn_rows,
    )
    _write_csv(
        out_dir / "merchant_categories.csv",
        ("mcc", "category_name", "mcc_group", "group_name"),
        _build_merchant_categories_rows(seen_mccs),
    )
    _write_csv(
        out_dir / "txn_type_codes.csv",
        ("institution_code", "txn_type_code", "description", "type_group", "debit_credit_code"),
        [list(r) for r in TXN_TYPE_CODES],
    )
    return {
        "customers": len(cust_rows),
        "accounts": len(acct_rows),
        "cards": len(card_rows),
        "statements": len(stmt_rows),
        "transactions": len(txn_rows),
    }
