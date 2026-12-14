"""Map UCI Default of Credit Card Clients (+ optional Sparkov swipes) into 7-table Swiss schema."""

from __future__ import annotations

import csv
import datetime as dt
import random
import urllib.request
from pathlib import Path

from hackathon.synth.generate import (
    BRANCHES,
    MERCHANT_CATEGORIES,
    MERCHANTS_BY_MCC,
    SWISS_CITIES,
    TXN_TYPE_CODES,
    _add_months,
    _fmt_chf,
    _fmt_date,
    _hex16,
    _nonsense_name,
    _safe_date,
)

UCI_DEFAULT_URL = (
    "https://huggingface.co/datasets/scikit-learn/credit-card-clients/resolve/main/"
    "UCI_Credit_Card.csv"
)

TWD_TO_CHF = 1.0 / 35.0

SPARKOV_TO_MCC: dict[str, str] = {
    "grocery_pos": "5411",
    "grocery_net": "5499",
    "food_dining": "5812",
    "shopping_pos": "5311",
    "shopping_net": "5999",
    "misc_net": "5964",
    "misc_pos": "5311",
    "travel": "4511",
    "gas_transport": "5541",
    "entertainment": "7832",
    "health_fitness": "5912",
    "personal_care": "5977",
    "home": "5732",
    "kids_pets": "5651",
}

DEFAULT_MCCS: tuple[str, ...] = tuple(SPARKOV_TO_MCC.values())


def fetch_uci_csv(dest: Path, *, url: str = UCI_DEFAULT_URL) -> Path:
    """Download UCI Credit Card Clients CSV to dest (outside git-tracked folders)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "hackathon-uci-adapter"})
    with urllib.request.urlopen(req, timeout=30) as resp, dest.open("wb") as out:
        out.write(resp.read())
    return dest


def _load_sparkov_cardholders(
    sparkov_csv: Path | None, max_rows: int = 50000
) -> list[list[tuple[str, str, float]]]:
    """Load Sparkov swipes grouped by cc_num, preserving each cardholder's (mcc, merchant, amt)."""
    if sparkov_csv is None:
        return []
    by_card: dict[str, list[tuple[str, str, float]]] = {}
    with sparkov_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            cc_num = (row.get("cc_num") or "").strip() or "_default"
            cat = row.get("category", "").strip().lower()
            mcc = SPARKOV_TO_MCC.get(cat, "5311")
            merchant = (
                row.get("merchant", "MERCHANT EXAMPLE").replace("fraud_", "").upper()[:22]
                or "MERCHANT EXAMPLE"
            )
            try:
                amt = float(row.get("amt") or 0.0)
            except (TypeError, ValueError):
                amt = 0.0
            amt = amt if amt > 0.0 else 50.0
            by_card.setdefault(cc_num, []).append((mcc, merchant, amt))
    return list(by_card.values())


def _split_rappen(total_r: int, weights: list[float]) -> list[int]:
    """Split positive total_r across len(weights) positive parts summing exactly to total_r."""
    n = len(weights)
    if n == 1:
        return [total_r]
    min_part = 100 if total_r >= 100 * n else 1
    remainder = total_r - min_part * n
    w_sum = sum(weights)
    if w_sum <= 0.0:
        weights = [1.0] * n
        w_sum = float(n)
    parts: list[int] = []
    cum_w = 0.0
    prev = 0
    for i, w in enumerate(weights):
        cum_w += w
        curr = remainder if i == n - 1 else round(remainder * cum_w / w_sum)
        curr = max(prev, min(remainder, curr))
        parts.append(min_part + (curr - prev))
        prev = curr
    return parts


def _write_csv(path: Path, header: tuple[str, ...], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def map_uci_credit_card(
    uci_csv: Path,
    out_dir: Path,
    *,
    limit: int = 500,
    seed: int = 2026,
    end_ym: str = "2026-11",
    sparkov_csv: Path | None = None,
) -> Path:
    """Map real UCI Credit Card Clients accounts (+ optional Sparkov swipes) to 7 Swiss CSVs."""
    rng = random.Random(seed)
    end_year, end_month = (int(p) for p in end_ym.split("-"))
    cardholders = _load_sparkov_cardholders(sparkov_csv)
    if cardholders:
        rng.shuffle(cardholders)

    with uci_csv.open(encoding="utf-8") as f:
        all_uci_rows = list(csv.DictReader(f))
    if len(all_uci_rows) > limit:
        idxs = list(range(len(all_uci_rows)))
        rng.shuffle(idxs)
        uci_rows = [all_uci_rows[i] for i in idxs[: max(0, limit)]]
    else:
        uci_rows = all_uci_rows

    out_dir.mkdir(parents=True, exist_ok=True)
    cust_rows: list[list[str]] = []
    acct_rows: list[list[str]] = []
    card_rows: list[list[str]] = []
    stmt_rows: list[list[str]] = []
    txn_rows: list[list[str]] = []

    txn_seq = 500000
    pay_cols = ("PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0")
    bill_cols = ("BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1")
    pay_amt_cols = ("PAY_AMT6", "PAY_AMT5", "PAY_AMT4", "PAY_AMT3", "PAY_AMT2", "PAY_AMT1")

    for acct_idx, row in enumerate(uci_rows):
        acct_profile = cardholders[acct_idx % len(cardholders)] if cardholders else None
        cust_id = _hex16(rng, "0D")
        acct_id = _hex16(rng, "04")
        card_hash = _hex16(rng, "15")
        first_name = _nonsense_name(rng, "TESTFN")
        family_name = _nonsense_name(rng, "TESTDATALN")

        age = max(20, min(80, int(float(row.get("AGE", 35)))))
        birth_date = dt.date(end_year - age, rng.randint(1, 12), 1)
        gender = "MALE" if str(row.get("SEX", "1")).strip() == "1" else "FEML"
        lang = rng.choice(("GERM", "FREN", "ITAL", "ENGL"))
        branch = rng.choice(BRANCHES)

        cust_rows.append([
            cust_id, first_name, family_name, _fmt_date(birth_date),
            lang, gender, branch, _hex16(rng, "0D"),
        ])

        raw_limit_chf = max(1000.0, float(row.get("LIMIT_BAL", 70000)) * TWD_TO_CHF)
        credit_limit_chf = float(max(1000, round(raw_limit_chf / 500.0) * 500))
        cash_limit_chf = float(min(credit_limit_chf * 0.5, 2000.0))
        pref_cycle_day = rng.randint(8, 18)
        open_date = dt.date(end_year - rng.randint(2, 12), rng.randint(1, 12), rng.randint(1, 25))
        base_cycle = max(24, (end_year - open_date.year) * 12)

        pay_statuses = [int(float(row[c])) for c in pay_cols]
        bills_chf = [max(0.0, float(row[c]) * TWD_TO_CHF) for c in bill_cols]
        pays_chf = [max(0.0, float(row[c]) * TWD_TO_CHF) for c in pay_amt_cols]

        delinq_months = sum(1 for p in pay_statuses if p >= 1)
        revolve_months = sum(1 for p in pay_statuses if p == 0)
        fixed_pay_code = "MINP" if (revolve_months + delinq_months) >= 3 else "FULL"

        # Seed opening balance prior to oldest cycle from oldest payment/bill
        opening_rappen = round(bills_chf[0] * 100) if pay_statuses[0] >= 0 else round(pays_chf[0] * 100)
        history_chars: list[str] = []
        highest_pay_chf = 0.0
        highest_pay_date = open_date

        for m_idx in range(6):
            offset = m_idx - 5
            cy_year, cy_month = _add_months(end_year, end_month, offset)
            prev_year, prev_month = _add_months(cy_year, cy_month, -1)
            period_end = _safe_date(cy_year, cy_month, pref_cycle_day)
            period_start = _safe_date(prev_year, prev_month, pref_cycle_day) + dt.timedelta(days=1)
            due_date = period_end + dt.timedelta(days=25)
            cycle_nbr = base_cycle - (5 - m_idx)
            stmt_id = f"{acct_id}{cycle_nbr:03d}"

            p_stat = pay_statuses[m_idx]
            target_close_r = round(bills_chf[m_idx] * 100)
            pay_r = round(pays_chf[m_idx] * 100)
            if p_stat <= -2:
                pay_char = "Z"
            elif p_stat == -1:
                pay_char = "B"
                if opening_rappen > 0:
                    pay_r = max(pay_r, opening_rappen)
            elif p_stat == 0:
                pay_char = "M"
            else:
                pay_char = "N" if pay_r == 0 else "1"
            history_chars.append(pay_char)

            int_r = (
                max(100, round(max(0, opening_rappen - pay_r) * 0.011))
                if p_stat >= 0 and max(0, opening_rappen - pay_r) > 500
                else 0
            )
            late_r = 3000 if p_stat >= 1 else 0
            fee_int_rappen = int_r + late_r

            # Compute and clamp credits_rappen BEFORE emitting 1080 payment transaction
            credits_rappen = pay_r
            organic_r = max(0, target_close_r - opening_rappen + credits_rappen - fee_int_rappen)
            debits_rappen = fee_int_rappen + organic_r
            closing_rappen = opening_rappen + debits_rappen - credits_rappen
            if closing_rappen < 0:
                credits_rappen += closing_rappen
                closing_rappen = 0

            if credits_rappen > 0:
                pay_date = min(period_end, period_start + dt.timedelta(days=rng.randint(5, 20)))
                pay_chf = credits_rappen / 100.0
                if pay_chf > highest_pay_chf:
                    highest_pay_chf = pay_chf
                    highest_pay_date = pay_date
                txn_seq += 1
                txn_rows.append([
                    f"{pay_date.year}{txn_seq:012d}", acct_id, "1080",
                    _fmt_date(pay_date), "756", _fmt_chf(pay_chf), "756", _fmt_chf(pay_chf),
                    "", "CRED", "", "1", "00.00.00", "ZAHLUNG - DANKE", _fmt_date(pay_date),
                    "", "", "", "", "", "", "", "", "", "0",
                ])

            if int_r > 0:
                int_chf = int_r / 100.0
                txn_seq += 1
                txn_rows.append([
                    f"{period_end.year}{txn_seq:012d}", acct_id, "1010",
                    _fmt_date(period_end), "756", _fmt_chf(int_chf), "756", _fmt_chf(int_chf),
                    "", "DEBT", "", "1", "00.00.00", "ZINSEN", _fmt_date(period_end),
                    "", "", "", "", "", "", "", "", "", "0",
                ])

            if late_r > 0:
                txn_seq += 1
                txn_rows.append([
                    f"{period_end.year}{txn_seq:012d}", acct_id, "1060",
                    _fmt_date(period_end), "756", "30", "756", "30",
                    "", "DEBT", "", "1", "00.00.00", "MAHNGEBUEHR", _fmt_date(period_end),
                    "", "", "", "", "", "", "", "", "", "0",
                ])

            # Decompose organic_r into realistic swipes (preserving assigned Sparkov cardholder)
            if organic_r > 0:
                max_swipes = max(1, organic_r // 100)
                n_swipes = min(
                    max_swipes, max(1, min(10, round(organic_r / 8000) + rng.randint(1, 4)))
                )
                if acct_profile:
                    chosen = [rng.choice(acct_profile) for _ in range(n_swipes)]
                    raw_w = [max(0.01, amt) * rng.uniform(0.85, 1.15) for _, _, amt in chosen]
                else:
                    chosen = None
                    raw_w = [rng.uniform(0.3, 2.0) for _ in range(n_swipes)]
                parts = _split_rappen(organic_r, raw_w)
                cycle_days = max(1, (period_end - period_start).days)
                for idx, p_rappen in enumerate(parts):
                    t_date = period_start + dt.timedelta(days=rng.randint(0, cycle_days))
                    p_date = min(period_end, t_date + dt.timedelta(days=rng.randint(0, 1)))
                    if chosen is not None:
                        mcc, m_name, _ = chosen[idx]
                    else:
                        mcc = rng.choice(DEFAULT_MCCS)
                        m_name = rng.choice(MERCHANTS_BY_MCC.get(mcc, ("MERCHANT EXAMPLE",)))
                    city = rng.choice(SWISS_CITIES)
                    amt_chf = p_rappen / 100.0
                    txn_seq += 1
                    txn_rows.append([
                        f"{t_date.year}{txn_seq:012d}", acct_id, "1030",
                        _fmt_date(t_date), "756", _fmt_chf(amt_chf), "756", _fmt_chf(amt_chf),
                        card_hash, "DEBT", mcc, "1",
                        f"{rng.randint(7, 22):02d}.{rng.randint(0, 59):02d}.00",
                        f"{m_name:<22} {city:<12} CHE", _fmt_date(p_date),
                        "", "", "", f"{rng.randint(0, 999999):06d}",
                        str(rng.randint(100000000000000, 999999999999999)),
                        m_name, city, "CHE",
                        "".join(rng.choices("0123456789ABCDEF", k=8)), "0",
                    ])

            min_pay_r = (
                closing_rappen
                if fixed_pay_code == "FULL"
                else min(closing_rappen, max(5000, round(closing_rappen * 0.05)))
            )
            stmt_rows.append([
                stmt_id, acct_id, _fmt_date(period_end),
                _fmt_date(period_start), _fmt_date(period_end), _fmt_date(due_date),
                "756", str(opening_rappen), str(debits_rappen), str(credits_rappen),
                str(closing_rappen), str(min_pay_r), str(round(credit_limit_chf * 100)),
                fixed_pay_code, "REGL",
            ])
            opening_rappen = closing_rappen

        payment_history = "".join(reversed(history_chars)).ljust(24, "Z")
        auto_status = "DQPD" if delinq_months >= 2 else ""

        acct_rows.append([
            "ABC1", "0001", acct_id, cust_id,
            _fmt_chf(credit_limit_chf), _fmt_chf(cash_limit_chf),
            str(base_cycle), str(pref_cycle_day), "1",
            str(opening_rappen), auto_status, "", "0",
            _fmt_date(open_date), payment_history,
            _fmt_date(highest_pay_date), _fmt_chf(highest_pay_chf),
            "NOGR", fixed_pay_code, "0", "PRIVATE",
        ])

        avail_chf = max(0.0, round(credit_limit_chf - opening_rappen / 100.0, 2))
        issue_d = dt.date(end_year - 2, rng.randint(1, 12), 15)
        card_rows.append([
            _hex16(rng, "0C"), acct_id, cust_id, "CLASSIC", "VISA", card_hash,
            "411111" + "".join(rng.choices("0123456789", k=10)),
            "READY", "", _hex16(rng, "0C"), "1", "0603", "PROD",
            _fmt_date(issue_d), _fmt_date(dt.date(issue_d.year, issue_d.month, 1)),
            _fmt_date(_safe_date(issue_d.year + 5, issue_d.month, 31)),
            f"{family_name} {first_name}"[:20], "CHF",
            _fmt_chf(credit_limit_chf), _fmt_chf(cash_limit_chf), _fmt_chf(avail_chf), "0",
            first_name, family_name, _fmt_date(birth_date), branch, "1", "0", "1",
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
         "guarantee_type_code", "fixed_payment_code", "travel_insurance_flag", "segment_code"),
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
         "secure3d_enrolled", "is_virtual", "money_send_flag"),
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
        [list(r) for r in MERCHANT_CATEGORIES],
    )
    _write_csv(
        out_dir / "txn_type_codes.csv",
        ("institution_code", "txn_type_code", "description", "type_group", "debit_credit_code"),
        [list(r) for r in TXN_TYPE_CODES],
    )
    return out_dir
