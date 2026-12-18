#!/usr/bin/env python3
"""Stdlib-only synthetic Swiss credit-card data generator with variation-cluster scenarios.

Generates 7 linked CSV tables matching the canonical Swiss card issuer schema, with zero real
PII/card/account data, deterministic seeding, and 5 distribution-shift scenarios for blind
out-of-distribution testing.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import math
import random
import sys
from pathlib import Path

MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)

BRANCHES = ("CHZH", "CHBE", "CHGE", "CHBS", "CHSG", "CHTI")
LANGUAGES = (("GERM", 0.56), ("FREN", 0.23), ("ENGL", 0.13), ("ITAL", 0.08))
GENDERS = ("MALE", "FEML")

MERCHANT_CATEGORIES: tuple[tuple[str, str, str, str], ...] = (
    ("5411", "Grocery stores, supermarkets", "10", "Groceries"),
    ("5499", "Misc. food stores, convenience", "10", "Groceries"),
    ("5812", "Restaurants", "20", "Dining"),
    ("5814", "Fast food", "20", "Dining"),
    ("5813", "Bars, pubs", "20", "Dining"),
    ("5311", "Department stores", "30", "Retail"),
    ("5651", "Family clothing stores", "30", "Retail"),
    ("5732", "Electronics stores", "30", "Retail"),
    ("5941", "Sporting goods", "30", "Retail"),
    ("5977", "Cosmetics stores", "30", "Retail"),
    ("5999", "Misc. retail / online shops", "40", "E-commerce"),
    ("5964", "Direct marketing – catalogue / online", "40", "E-commerce"),
    ("4511", "Airlines", "50", "Travel"),
    ("7011", "Hotels, resorts", "50", "Travel"),
    ("4722", "Travel agencies", "50", "Travel"),
    ("7512", "Car rental", "51", "Rental cars"),
    ("4111", "Commuter transport, rail", "60", "Transport"),
    ("4121", "Taxis, ride sharing", "60", "Transport"),
    ("5541", "Fuel stations", "60", "Transport"),
    ("6011", "ATM cash withdrawal", "70", "ATM / cash"),
    ("4814", "Telecom services", "80", "Bills & subscriptions"),
    ("4899", "Streaming, cable TV", "80", "Bills & subscriptions"),
    ("5912", "Pharmacies", "90", "Health"),
    ("8099", "Medical services", "90", "Health"),
    ("7832", "Cinemas", "95", "Entertainment"),
    ("7922", "Theatre, concert tickets", "95", "Entertainment"),
    ("5944", "Jewellery, watches", "31", "Luxury"),
    ("5094", "Precious stones, luxury goods", "31", "Luxury"),
    ("7995", "Betting, casino gambling", "96", "Gambling"),
)

TXN_TYPE_CODES: tuple[tuple[str, str, str, str, str], ...] = (
    ("ABC", "1010", "Debit Interest transaction", "INTR", "DEBT"),
    ("ABC", "1020", "Credit interest transaction", "INTR", "CRED"),
    ("ABC", "1030", "Retail Purchase Transaction", "PRES", "DEBT"),
    ("ABC", "1040", "Gambling Transaction", "PRES", "DEBT"),
    ("ABC", "1050", "Gaming credit transaction", "PYMT", "CRED"),
    ("ABC", "1060", "General Fee transaction", "INTR", "DEBT"),
    ("ABC", "1070", "Membership Fee", "INTR", "DEBT"),
    ("ABC", "1080", "Account Payment", "PYMT", "CRED"),
    ("ABC", "1090", "Account Payment Reversal", "PYMT", "DEBT"),
    ("ABC", "1100", "Reversal of DEBIT", "NO", "CRED"),
    ("ABC", "1110", "Reversal of Credit", "NO", "DEBT"),
    ("ABC", "1120", "Reversal of Retail Purchase", "NO", "CRED"),
    ("ABC", "1130", "Reversal of eCom Debit", "NO", "CRED"),
    ("ABC", "1140", "Cash withdrawal/Cash Advance ATM", "PRES", "DEBT"),
    ("ABC", "1150", "Cash withdrawal Reversal", "NO", "CRED"),
    ("ABC", "1160", "TWINT Transaction", "NO", "DEBT"),
    ("ABC", "1170", "TWINT Transaction Reversal", "NO", "CRED"),
    ("ABC", "1180", "General Reversal of FEE", "NO", "CRED"),
)

MERCHANTS_BY_MCC: dict[str, tuple[str, ...]] = {
    "5411": ("ALPEN MARKT", "HELVETIA FRESH", "TAL SUPERMARKT"),
    "5499": ("ECK LADEN", "KIOSK NORD", "QUARTIER SHOP"),
    "5812": ("BISTRO SEEBLICK", "TRATTORIA MONTE", "GASTHOF LINDE"),
    "5814": ("QUICK BITE", "BURGER ECK", "SNACK EXPRESS"),
    "5813": ("BAR CENTRAL", "PUB HELVETIA", "LOUNGE WEST"),
    "5311": ("CITYSTORE", "KAUFHAUS MITTE", "GALERIA NORD"),
    "5651": ("MODE HAUS", "TEXTIL WERKE", "STIL ATELIER"),
    "5732": ("TECH POINT", "ELEKTRO WELT", "DIGI HAUS"),
    "5941": ("ALPIN SPORT", "BERG GEAR", "VELO PRO"),
    "5977": ("PARFUMERIA NOVA", "BEAUTY QUELLE", "GLANZ SHOP"),
    "5999": ("SHOPONLINE.EXAMPLE", "MARKETPLACE.EXAMPLE", "WEBSTORE.EXAMPLE"),
    "5964": ("DIRECTMAIL.EXAMPLE", "CATALOG.EXAMPLE", "CLICKBUY.EXAMPLE"),
    "4511": ("HELVETIA AIR", "ALPINE WINGS", "EUROJET EXAMPLE"),
    "7011": ("HOTEL GRAND ALP", "RESORT SEE", "CITY HOTEL EXAMPLE"),
    "4722": ("REISEBUERO NORD", "HOLIDAY PLANNER", "TOUR EXPRESS"),
    "7512": ("MOBIL RENT", "AUTO MIETE", "DRIVE SWISS"),
    "4111": ("BAHN PASS", "TRANSIT CH", "REGIO RAIL"),
    "4121": ("CITY TAXI", "RIDE SWISS", "CAB EXPRESS"),
    "5541": ("AUTO TANK", "ENERGIE STATION", "FUEL STOP"),
    "6011": ("ATM CASH", "BANCOMAT CH"),
    "4814": ("SWISSCOMEX TEL", "MOBILE NET CH"),
    "4899": ("STREAMFLIX.EXAMPLE", "CABLEPLUS.EXAMPLE"),
    "5912": ("APOTHEKE STADT", "PHARMA PLUS"),
    "8099": ("MED PRAXIS", "DENTAL ZENTRUM"),
    "7832": ("KINO ARENA", "CINE PALACE"),
    "7922": ("KONZERT HALLE", "TICKET PORTAL"),
    "5944": ("UHREN ATELIER", "JUWELIER GOLD"),
    "5094": ("LUXURY MAISON", "DIAMANT HAUS"),
    "7995": ("ALPINE CASINO", "BETONLINE.EXAMPLE"),
}

SWISS_CITIES = ("ZURICH", "BASEL", "BERN", "GENEVA", "LAUSANNE", "ST. GALLEN", "ZUG", "LUGANO")
FOREIGN_DESTS: tuple[tuple[str, str, str, float], ...] = (
    ("978", "DEU", "MUNICH", 0.94),
    ("978", "AUT", "VIENNA", 0.94),
    ("978", "FRA", "PARIS", 0.94),
    ("978", "ITA", "MILAN", 0.94),
    ("978", "ESP", "BARCELONA", 0.94),
    ("826", "GBR", "LONDON", 1.12),
    ("840", "USA", "NEW YORK", 0.88),
    ("764", "THA", "BANGKOK", 0.026),
)

# Canonical 7 fraud signatures & 4 hard-negative look-alikes (SPEC.md [FRAUD-1] / [FRAUD-GEN-1]).
FRAUD_SIGNATURES: tuple[str, ...] = (
    "CARD_TESTING_LADDER",
    "VELOCITY_BURST",
    "IMPOSSIBLE_TRAVEL",
    "DORMANT_ATO",
    "PEER_CHANNEL_BREAK",
    "BIN_MERCHANT_WAVE",
    "SPLIT_TICKET_STRUCTURING",
)

HARD_NEGATIVE_TYPES: tuple[str, ...] = (
    "BENIGN_TRAVEL_GAP",
    "BENIGN_PARKING_MICRO",
    "BENIGN_RECURRING_SUB",
    "BENIGN_WHALE_SINGLE",
)

ECOM_MCCS: frozenset[str] = frozenset({"5999", "5964", "4899"})

LONG_HAUL_DESTS: tuple[tuple[str, str, str, float], ...] = (
    ("840", "USA", "NEW YORK", 0.88),
    ("392", "JPN", "TOKYO", 0.0058),
    ("702", "SGP", "SINGAPORE", 0.66),
)

SCENARIOS: dict[str, dict[str, object]] = {
    "baseline": {
        "payment_weights": {
            "TRANSACTOR": 0.62,
            "CONVENIENCE_REVOLVER": 0.12,
            "CHRONIC_REVOLVER": 0.10,
            "CASH_GAMBLING_STRESS": 0.08,
            "DELINQUENT_DISTRESSED": 0.08,
        },
        "persona_weights": {
            "EVERYDAY_DOMESTIC": 0.42,
            "AFFLUENT_TRAVEL_FX": 0.16,
            "DIGITAL_ECOM": 0.20,
            "COMMERCIAL_BUSINESS": 0.12,
            "LOW_ACTIVITY_DORMANT": 0.10,
        },
        "trajectory_weights": {
            "STABLE": 0.64,
            "GROWING": 0.14,
            "SILENT_ATTRITION": 0.12,
            "EMERGING_STRESS": 0.10,
        },
        "spend_scale": 1.0,
        "fx_boost": 0.0,
        "dirty": False,
    },
    "recession-stress": {
        "payment_weights": {
            "TRANSACTOR": 0.36,
            "CONVENIENCE_REVOLVER": 0.14,
            "CHRONIC_REVOLVER": 0.22,
            "CASH_GAMBLING_STRESS": 0.14,
            "DELINQUENT_DISTRESSED": 0.14,
        },
        "persona_weights": {
            "EVERYDAY_DOMESTIC": 0.48,
            "AFFLUENT_TRAVEL_FX": 0.08,
            "DIGITAL_ECOM": 0.18,
            "COMMERCIAL_BUSINESS": 0.10,
            "LOW_ACTIVITY_DORMANT": 0.16,
        },
        "trajectory_weights": {
            "STABLE": 0.44,
            "GROWING": 0.06,
            "SILENT_ATTRITION": 0.24,
            "EMERGING_STRESS": 0.26,
        },
        "spend_scale": 0.82,
        "fx_boost": -0.04,
        "dirty": False,
    },
    "affluent-fx-skew": {
        "payment_weights": {
            "TRANSACTOR": 0.70,
            "CONVENIENCE_REVOLVER": 0.12,
            "CHRONIC_REVOLVER": 0.08,
            "CASH_GAMBLING_STRESS": 0.05,
            "DELINQUENT_DISTRESSED": 0.05,
        },
        "persona_weights": {
            "EVERYDAY_DOMESTIC": 0.24,
            "AFFLUENT_TRAVEL_FX": 0.34,
            "DIGITAL_ECOM": 0.16,
            "COMMERCIAL_BUSINESS": 0.20,
            "LOW_ACTIVITY_DORMANT": 0.06,
        },
        "trajectory_weights": {
            "STABLE": 0.58,
            "GROWING": 0.24,
            "SILENT_ATTRITION": 0.10,
            "EMERGING_STRESS": 0.08,
        },
        "spend_scale": 1.65,
        "fx_boost": 0.18,
        "dirty": False,
    },
    "prod-dirty-noise": {
        # Mirrors baseline latent accounts 1:1 on the same seed, then injects real prod dirt
        "payment_weights": {
            "TRANSACTOR": 0.62,
            "CONVENIENCE_REVOLVER": 0.12,
            "CHRONIC_REVOLVER": 0.10,
            "CASH_GAMBLING_STRESS": 0.08,
            "DELINQUENT_DISTRESSED": 0.08,
        },
        "persona_weights": {
            "EVERYDAY_DOMESTIC": 0.42,
            "AFFLUENT_TRAVEL_FX": 0.16,
            "DIGITAL_ECOM": 0.20,
            "COMMERCIAL_BUSINESS": 0.12,
            "LOW_ACTIVITY_DORMANT": 0.10,
        },
        "trajectory_weights": {
            "STABLE": 0.64,
            "GROWING": 0.14,
            "SILENT_ATTRITION": 0.12,
            "EMERGING_STRESS": 0.10,
        },
        "spend_scale": 1.0,
        "fx_boost": 0.0,
        "dirty": True,
    },
    "abrupt-drift": {
        "payment_weights": {
            "TRANSACTOR": 0.52,
            "CONVENIENCE_REVOLVER": 0.16,
            "CHRONIC_REVOLVER": 0.12,
            "CASH_GAMBLING_STRESS": 0.10,
            "DELINQUENT_DISTRESSED": 0.10,
        },
        "persona_weights": {
            "EVERYDAY_DOMESTIC": 0.38,
            "AFFLUENT_TRAVEL_FX": 0.16,
            "DIGITAL_ECOM": 0.22,
            "COMMERCIAL_BUSINESS": 0.14,
            "LOW_ACTIVITY_DORMANT": 0.10,
        },
        "trajectory_weights": {
            "STABLE": 0.32,
            "GROWING": 0.10,
            "SILENT_ATTRITION": 0.30,
            "EMERGING_STRESS": 0.28,
        },
        "spend_scale": 1.0,
        "fx_boost": 0.0,
        "dirty": False,
    },
    "fraud-wave": {
        "payment_weights": {
            "TRANSACTOR": 0.62,
            "CONVENIENCE_REVOLVER": 0.12,
            "CHRONIC_REVOLVER": 0.10,
            "CASH_GAMBLING_STRESS": 0.08,
            "DELINQUENT_DISTRESSED": 0.08,
        },
        "persona_weights": {
            "EVERYDAY_DOMESTIC": 0.42,
            "AFFLUENT_TRAVEL_FX": 0.16,
            "DIGITAL_ECOM": 0.20,
            "COMMERCIAL_BUSINESS": 0.12,
            "LOW_ACTIVITY_DORMANT": 0.10,
        },
        "trajectory_weights": {
            "STABLE": 0.64,
            "GROWING": 0.14,
            "SILENT_ATTRITION": 0.12,
            "EMERGING_STRESS": 0.10,
        },
        "spend_scale": 1.0,
        "fx_boost": 0.0,
        "dirty": False,
        "fraud_wave": True,
    },
}

PERSONA_PROFILES: dict[str, dict[str, object]] = {
    "EVERYDAY_DOMESTIC": {
        "txns_per_month": (11, 20),
        "ticket_log_mu": 3.7,
        "ticket_log_sigma": 0.6,
        "fx_prob": 0.04,
        "twint_prob": 0.20,
        "mccs": ("5411", "5499", "5812", "5814", "4111", "5541", "5912", "5311", "7832"),
        "limit_choices": (3000, 5000, 6000, 8000, 10000),
    },
    "AFFLUENT_TRAVEL_FX": {
        "txns_per_month": (12, 22),
        "ticket_log_mu": 5.0,
        "ticket_log_sigma": 0.75,
        "fx_prob": 0.42,
        "twint_prob": 0.04,
        "mccs": ("4511", "7011", "4722", "7512", "5944", "5094", "5812", "5813", "7922"),
        "limit_choices": (15000, 20000, 30000, 40000, 48000),
    },
    "DIGITAL_ECOM": {
        "txns_per_month": (10, 19),
        "ticket_log_mu": 3.9,
        "ticket_log_sigma": 0.65,
        "fx_prob": 0.18,
        "twint_prob": 0.14,
        "mccs": ("5999", "5964", "4899", "4814", "5732", "5651", "5977", "5814"),
        "limit_choices": (4000, 6000, 8000, 12000),
    },
    "COMMERCIAL_BUSINESS": {
        "txns_per_month": (9, 17),
        "ticket_log_mu": 4.85,
        "ticket_log_sigma": 0.7,
        "fx_prob": 0.24,
        "twint_prob": 0.02,
        "mccs": ("4511", "7011", "7512", "5812", "5732", "4121", "4814", "5541", "5311"),
        "limit_choices": (12000, 18000, 25000, 35000),
    },
    "LOW_ACTIVITY_DORMANT": {
        "txns_per_month": (1, 3),
        "ticket_log_mu": 3.5,
        "ticket_log_sigma": 0.55,
        "fx_prob": 0.05,
        "twint_prob": 0.05,
        "mccs": ("5411", "5499", "5999", "4814", "5912"),
        "limit_choices": (2000, 3000, 5000),
    },
}

SYLLABLES = (
    "BRAG", "ZER", "USH", "DEC", "ATN", "ZOT", "IEZ", "UMK", "TSO", "URT",
    "SUI", "YIF", "IJU", "MTR", "KAL", "VON", "PEL", "GOR", "TAN", "BEL",
)


def _derive_customer_segment(
    payment_class: str, spend_persona: str, trajectory_class: str
) -> str:
    if payment_class in {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}:
        return "REVOLVER"
    if trajectory_class == "SILENT_ATTRITION":
        return "DECLINING_ACTIVITY"
    if spend_persona == "AFFLUENT_TRAVEL_FX":
        return "TRAVEL_ORIENTED"
    if spend_persona == "DIGITAL_ECOM":
        return "FREQUENT_SHOPPERS"
    if spend_persona == "COMMERCIAL_BUSINESS":
        return "HIGH_VALUE_HIGH_ENGAGEMENT"
    return "DINING_EVERYDAY"


def _fmt_date(d: dt.date) -> str:
    return f"{d.day:02d}-{MONTH_ABBR[d.month - 1]}-{d.year % 100:02d}"


def _fmt_chf(val: float) -> str:
    s = f"{round(val, 2):.2f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _hex16(rng: random.Random, prefix: str) -> str:
    rest = "".join(rng.choices("0123456789ABCDEF", k=16 - len(prefix)))
    return prefix + rest


def _weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights.keys())
    vals = [weights[k] for k in keys]
    return rng.choices(keys, weights=vals, k=1)[0]


def _nonsense_name(rng: random.Random, suffix: str) -> str:
    parts = "".join(rng.choices(SYLLABLES, k=rng.randint(2, 3)))
    return f"{parts}-{suffix}"


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta
    return divmod(total, 12)[0], divmod(total, 12)[1] + 1


def _safe_date(year: int, month: int, day: int) -> dt.date:
    last_day = calendar.monthrange(year, month)[1]
    return dt.date(year, month, min(day, last_day))


def _write_csv(
    path: Path,
    header: tuple[str, ...],
    rows: list[list[str]],
    sample_dir: Path | None,
    sample_n: int | None,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if sample_dir is not None and sample_n is not None and sample_n > 0:
        sample_dir.mkdir(parents=True, exist_ok=True)
        with (sample_dir / path.name).open("w", encoding="utf-8", newline="") as sf:
            sw = csv.writer(sf)
            sw.writerow(header)
            sw.writerows(rows[:sample_n])


def _fmt_time(t: dt.datetime) -> str:
    return f"{t.hour:02d}.{t.minute:02d}.{t.second:02d}"


def _make_merchant_id(rng: random.Random) -> str:
    return str(rng.randint(100000000000000, 999999999999999))


def _make_terminal_id(rng: random.Random) -> str:
    return "".join(rng.choices("0123456789ABCDEFGHJKLMNPQRSTUVWX", k=8))


def _build_episode_txns(
    *,
    kind: str,
    is_fraud: bool,
    anchor_date: dt.date,
    credit_limit_chf: float,
    organic_amts: list[float],
    ticket_mu: float,
    ticket_sigma: float,
    acct_amt_mult: float,
    spend_scale: float,
    rng: random.Random,
    shared_merchant: tuple[str, str, str] | None = None,
    shared_anchor_dt: dt.datetime | None = None,
) -> list[tuple[dt.datetime, str, str, float, str, str, str, float | None, str, str, str]]:
    """Build coherent multi-event fraud or hard-negative transaction tuples.

    Returns tuples of:
    (ts_dt, code, mcc, amt_chf, t_curr, m_country, m_city, fx_rate_or_none,
     m_name, m_id, term_id)
    """
    specs: list[tuple[dt.datetime, str, str, float, str, str, str, float | None, str, str, str]] = []
    if shared_anchor_dt is not None:
        t0 = shared_anchor_dt
    elif kind == "SPLIT_TICKET_STRUCTURING":
        t0 = dt.datetime(
            anchor_date.year, anchor_date.month, anchor_date.day,
            rng.randint(1, 3), rng.randint(0, 40), rng.randint(0, 59),
        )
    elif kind == "BENIGN_TRAVEL_GAP":
        t0 = dt.datetime(
            anchor_date.year, anchor_date.month, anchor_date.day,
            rng.randint(8, 10), rng.randint(0, 45), rng.randint(0, 59),
        )
    else:
        t0 = dt.datetime(
            anchor_date.year, anchor_date.month, anchor_date.day,
            rng.randint(9, 19), rng.randint(0, 45), rng.randint(0, 59),
        )

    if is_fraud and kind == "CARD_TESTING_LADDER":
        n_probes = rng.choice((3, 4))
        probe_cap = max(1.0, round(credit_limit_chf * 0.0035, 2))
        probes: list[float] = []
        cur_dt = t0
        for _ in range(n_probes):
            amt = round(max(1.0, min(probe_cap, credit_limit_chf * rng.uniform(0.0012, 0.0032))), 2)
            probes.append(amt)
            mcc = rng.choice(("5999", "5964"))
            m_name = rng.choice(MERCHANTS_BY_MCC[mcc])
            specs.append((
                cur_dt, "1030", mcc, amt, "756", "CHE", "ZURICH", None,
                m_name, _make_merchant_id(rng), "",
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(35, 95))
        cashout_amt = round(
            min(credit_limit_chf * 0.65, max(probes) * rng.uniform(15.0, 24.0)), 2
        )
        co_mcc = rng.choice(("5732", "5944"))
        co_name = rng.choice(MERCHANTS_BY_MCC[co_mcc])
        specs.append((
            cur_dt + dt.timedelta(seconds=rng.randint(45, 110)),
            "1030", co_mcc, cashout_amt, "756", "CHE", "ZURICH", None,
            co_name, _make_merchant_id(rng), _make_terminal_id(rng),
        ))

    elif is_fraud and kind == "VELOCITY_BURST":
        n_swipes = rng.choice((5, 6, 7))
        ticket = round(max(35.0, min(220.0, credit_limit_chf * 0.02)), 2)
        cur_dt = t0
        burst_mccs = ("5999", "5732", "5311", "5651", "5964")
        for idx in range(n_swipes):
            mcc = burst_mccs[idx % len(burst_mccs)]
            m_name = rng.choice(MERCHANTS_BY_MCC[mcc])
            term = "" if mcc in ECOM_MCCS else _make_terminal_id(rng)
            specs.append((
                cur_dt, "1030", mcc, ticket, "756", "CHE", "ZURICH", None,
                m_name, _make_merchant_id(rng), term,
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(6, 24))

    elif is_fraud and kind == "IMPOSSIBLE_TRAVEL":
        mcc1 = rng.choice(("5812", "5411", "5311"))
        mcc2 = rng.choice(("5812", "5311", "7011"))
        t_curr, m_country, m_city, fx_rate = rng.choice(LONG_HAUL_DESTS)
        amt1 = round(max(25.0, min(180.0, credit_limit_chf * 0.015)), 2)
        amt2 = round(max(65.0, min(420.0, credit_limit_chf * 0.04)), 2)
        specs.append((
            t0, "1030", mcc1, amt1, "756", "CHE", "ZURICH", None,
            rng.choice(MERCHANTS_BY_MCC[mcc1]), _make_merchant_id(rng), _make_terminal_id(rng),
        ))
        specs.append((
            t0 + dt.timedelta(seconds=rng.randint(12 * 60, 32 * 60)),
            "1030", mcc2, amt2, t_curr, m_country, m_city, fx_rate,
            rng.choice(MERCHANTS_BY_MCC[mcc2]), _make_merchant_id(rng), _make_terminal_id(rng),
        ))

    elif is_fraud and kind == "DORMANT_ATO":
        n_hits = rng.choice((2, 3))
        total_burn = credit_limit_chf * rng.uniform(0.38, 0.48)
        per_hit = round(total_burn / n_hits, 2)
        t_curr, m_country, m_city, fx_rate = rng.choice(LONG_HAUL_DESTS)
        cur_dt = t0
        for idx in range(n_hits):
            mcc = ("5094", "5944", "7995")[idx % 3]
            code = "1040" if mcc == "7995" else "1030"
            m_name = rng.choice(MERCHANTS_BY_MCC[mcc])
            specs.append((
                cur_dt, code, mcc, per_hit, t_curr, m_country, m_city, fx_rate,
                m_name, _make_merchant_id(rng), _make_terminal_id(rng),
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(180, 420))

    elif is_fraud and kind == "PEER_CHANNEL_BREAK":
        sorted_org = sorted(organic_amts)
        med = sorted_org[len(sorted_org) // 2] if sorted_org else 45.0
        n_hits = rng.choice((2, 3))
        t_curr, m_country, m_city, fx_rate = rng.choice(LONG_HAUL_DESTS)
        cur_dt = t0
        choices = (("1040", "7995"), ("1140", "6011"), ("1030", "5094"))
        for idx in range(n_hits):
            code, mcc = choices[idx % len(choices)]
            amt = round(
                min(credit_limit_chf * 0.45, max(med * rng.uniform(4.2, 5.8), 220.0)), 2
            )
            m_name = rng.choice(MERCHANTS_BY_MCC[mcc])
            specs.append((
                cur_dt, code, mcc, amt, t_curr, m_country, m_city, fx_rate,
                m_name, _make_merchant_id(rng), _make_terminal_id(rng),
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(180, 420))

    elif is_fraud and kind == "BIN_MERCHANT_WAVE":
        m_id, term_id, m_name = shared_merchant or (
            "990000000000001", "CMP00001", "COMPROMISED POS EXAMPLE"
        )
        cur_dt = t0
        for _ in range(2):
            amt = round(max(12.0, min(95.0, credit_limit_chf * 0.008)), 2)
            specs.append((
                cur_dt, "1030", "5732", amt, "756", "CHE", "ZURICH", None,
                m_name, m_id, term_id,
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(12, 28))

    elif is_fraud and kind == "SPLIT_TICKET_STRUCTURING":
        n_splits = rng.choice((4, 5))
        sorted_org = sorted(organic_amts)
        emp_q90 = sorted_org[int(0.9 * (len(sorted_org) - 1))] if sorted_org else 0.0
        theo_q90 = math.exp(ticket_mu + 1.2816 * ticket_sigma) * acct_amt_mult * spend_scale
        base_q90 = max(emp_q90, theo_q90, 90.0)
        split_base = round(min(credit_limit_chf * 0.16, (base_q90 * 1.48) / n_splits), 2)
        mcc = rng.choice(("5311", "5732"))
        m_name = rng.choice(MERCHANTS_BY_MCC[mcc])
        m_id = _make_merchant_id(rng)
        term_id = _make_terminal_id(rng)
        cur_dt = t0
        for _ in range(n_splits):
            amt = round(max(10.0, split_base * (1.0 + rng.uniform(-0.02, 0.02))), 2)
            specs.append((
                cur_dt, "1030", mcc, amt, "756", "CHE", "ZURICH", None,
                m_name, m_id, term_id,
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(45, 130))

    elif (not is_fraud) and kind == "BENIGN_TRAVEL_GAP":
        t_curr, m_country, m_city, fx_rate = ("840", "USA", "NEW YORK", 0.88)
        specs.append((
            t0, "1030", "5812", round(rng.uniform(35.0, 95.0), 2),
            "756", "CHE", "ZURICH", None,
            rng.choice(MERCHANTS_BY_MCC["5812"]), _make_merchant_id(rng), _make_terminal_id(rng),
        ))
        gap_s = rng.randint(9 * 3600 + 1800, 12 * 3600 + 1800)  # 9.5h..12.5h (>8h, <670 km/h)
        specs.append((
            t0 + dt.timedelta(seconds=gap_s),
            "1030", "7011", round(rng.uniform(180.0, 460.0), 2),
            t_curr, m_country, m_city, fx_rate,
            rng.choice(MERCHANTS_BY_MCC["7011"]), _make_merchant_id(rng), _make_terminal_id(rng),
        ))

    elif (not is_fraud) and kind == "BENIGN_PARKING_MICRO":
        n_micro = rng.choice((3, 4))
        cur_dt = t0
        for _ in range(n_micro):
            amt = round(min(credit_limit_chf * 0.003, rng.uniform(2.4, 4.6)), 2)
            specs.append((
                cur_dt, "1030", "4111", max(1.0, amt), "756", "CHE", "ZURICH", None,
                rng.choice(MERCHANTS_BY_MCC["4111"]), _make_merchant_id(rng), _make_terminal_id(rng),
            ))
            cur_dt = cur_dt + dt.timedelta(seconds=rng.randint(60, 160))

    elif (not is_fraud) and kind == "BENIGN_RECURRING_SUB":
        amt = rng.choice((19.90, 29.90))
        specs.append((
            t0, "1030", "4899", amt, "756", "CHE", "ZURICH", None,
            "STREAMFLIX.EXAMPLE", "880000000004899", "",
        ))

    elif (not is_fraud) and kind == "BENIGN_WHALE_SINGLE":
        amt = round(min(credit_limit_chf * 0.22, max(1200.0, credit_limit_chf * 0.18)), 2)
        specs.append((
            t0, "1030", "8099", amt, "756", "CHE", "ZURICH", None,
            "MED PRAXIS", _make_merchant_id(rng), _make_terminal_id(rng),
        ))

    return specs


def generate_dataset(
    *,
    customers_n: int,
    months: int,
    end_ym: str,
    seed: int,
    out_dir: Path,
    scenario: str = "baseline",
    sample_n: int | None = None,
    truth_out: Path | None = None,
    fraud_truth_out: Path | None = None,
    endemic_fraud: bool = False,
    profile_pairs: int = 0,
) -> None:
    if profile_pairs < 0:
        raise ValueError("--profile-pairs must be nonnegative")
    if profile_pairs and (months != 12 or scenario != "baseline" or endemic_fraud):
        raise ValueError("--profile-pairs requires 12 baseline cycles without fraud injection")
    if truth_out is not None and truth_out.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError("--truth-out must be outside --out to preserve model blindness")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {sorted(SCENARIOS)}")
    if fraud_truth_out is not None and (
        out_dir.resolve() in fraud_truth_out.resolve().parents
        or fraud_truth_out.resolve() == out_dir.resolve()
    ):
        raise ValueError("--fraud-truth-out must be outside --out to preserve model blindness")

    cfg = SCENARIOS[scenario]
    pay_weights: dict[str, float] = cfg["payment_weights"]  # type: ignore[assignment]
    persona_weights: dict[str, float] = cfg["persona_weights"]  # type: ignore[assignment]
    traj_weights: dict[str, float] = cfg["trajectory_weights"]  # type: ignore[assignment]
    spend_scale = float(cfg["spend_scale"])  # type: ignore[arg-type]
    fx_boost = float(cfg["fx_boost"])  # type: ignore[arg-type]
    is_dirty = bool(cfg["dirty"])
    is_fraud_wave = bool(cfg.get("fraud_wave", False))
    do_fraud = is_fraud_wave or endemic_fraud

    end_year, end_month = (int(p) for p in end_ym.split("-"))
    rng = random.Random(seed)
    noise_rng = random.Random(seed ^ 0x5F3759DF)
    fraud_rng = random.Random(seed ^ 0xF4A0D137)

    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = out_dir / "sample" if sample_n else None

    cust_rows: list[list[str]] = []
    acct_rows: list[list[str]] = []
    card_rows: list[list[str]] = []
    stmt_rows: list[list[str]] = []
    txn_rows: list[list[str]] = []
    truth_rows: list[list[str]] = []
    fraud_truth_rows: list[list[str]] = []

    txn_seq = 100000
    ep_seq = 0

    def _record_txn(
        row: list[str],
        *,
        is_fraud_truth: str = "0",
        fraud_signature_truth: str = "",
        episode_id: str = "",
        hard_negative_type: str = "",
    ) -> None:
        txn_rows.append(row)
        if fraud_truth_out is not None:
            fraud_truth_rows.append([
                row[0], row[1], is_fraud_truth, fraud_signature_truth,
                episode_id, hard_negative_type,
            ])

    # Pre-schedule BIN_MERCHANT_WAVE across >=4 distinct accounts on day 3 of the final cycle
    # (day 3 is always inside [period_start, period_end] for preferred_cycle_day in 8..18).
    bin_wave_plan: dict[int, list[tuple[str, dt.datetime, tuple[str, str, str]]]] = {}
    if is_fraud_wave and customers_n >= 4:
        n_bin_waves = max(1, customers_n // 35)
        victims_per_wave = min(customers_n, max(4, min(6, customers_n // 10)))
        for w_idx in range(1, n_bin_waves + 1):
            ep_seq += 1
            ep_id = f"ep-bin-{ep_seq:05d}"
            w_day = min(6, 2 + (w_idx % 4))
            base_dt = dt.datetime(end_year, end_month, w_day, 14, 10 + (w_idx % 20), 0)
            shared_merch = (
                f"99000{w_idx:010d}",
                f"CMP{w_idx:05d}",
                "COMPROMISED POS EXAMPLE",
            )
            chosen = fraud_rng.sample(range(customers_n), k=victims_per_wave)
            for v_pos, c_idx in enumerate(chosen):
                v_dt = base_dt + dt.timedelta(seconds=v_pos * 45)
                bin_wave_plan.setdefault(c_idx, []).append((ep_id, v_dt, shared_merch))

    # Track emitted fraud signatures & hard negatives so wave/endemic targets are met cleanly
    non_bin_sigs = (
        "CARD_TESTING_LADDER",
        "VELOCITY_BURST",
        "IMPOSSIBLE_TRAVEL",
        "DORMANT_ATO",
        "PEER_CHANNEL_BREAK",
        "SPLIT_TICKET_STRUCTURING",
    )
    sig_counts: dict[str, int] = {s: 0 for s in non_bin_sigs}
    hn_counts: dict[str, int] = {h: 0 for h in HARD_NEGATIVE_TYPES}
    emitted_fraud_txns = 0
    endemic_target_txns = max(4, round(customers_n * months * 13 * 0.002)) if (
        endemic_fraud and not is_fraud_wave
    ) else 0
    wave_per_sig_target = max(1, customers_n // 25) if is_fraud_wave else 0
    hn_per_type_target = max(2, customers_n // 40) if do_fraud else 0
    endemic_sig_cursor = 0

    active_profiles = ("DIGITAL_ECOM", "AFFLUENT_TRAVEL_FX", "EVERYDAY_DOMESTIC")
    routes = [(a, b) for a in active_profiles for b in active_profiles if a != b]
    for c_idx in range(customers_n + 2 * profile_pairs):
        payment_class = _weighted_choice(rng, pay_weights)
        spend_persona = _weighted_choice(rng, persona_weights)
        trajectory_class = _weighted_choice(rng, traj_weights)

        extra = c_idx - customers_n
        mixed = extra >= 0 and extra % 2 == 1
        second_persona = spend_persona
        if extra >= 0:
            spend_persona, second_persona = routes[(extra // 2) % len(routes)]
            payment_class, trajectory_class = "TRANSACTOR", "STABLE"

        # Keep persona/trajectory coherent: dormant accounts don't drop from zero
        if spend_persona == "LOW_ACTIVITY_DORMANT" and trajectory_class == "SILENT_ATTRITION":
            trajectory_class = "STABLE"

        profile = PERSONA_PROFILES[spend_persona]

        # Main customer
        cust_id = _hex16(rng, "0D")
        contact_id = _hex16(rng, "0D")
        first_name = _nonsense_name(rng, "TESTFN")
        family_name = _nonsense_name(rng, "TESTDATALN")
        birth_year = rng.randint(1948, 2002)
        birth_month = rng.randint(1, 12)
        birth_date = dt.date(birth_year, birth_month, 1)
        lang = rng.choices([x[0] for x in LANGUAGES], weights=[x[1] for x in LANGUAGES], k=1)[0]
        gender = rng.choice(GENDERS)
        branch = rng.choice(BRANCHES)

        cust_rows.append([
            cust_id, first_name, family_name, _fmt_date(birth_date),
            lang, gender, branch, contact_id,
        ])

        # Account setup
        acct_id = _hex16(rng, "04")
        limit_choices: tuple[int, ...] = profile["limit_choices"]  # type: ignore[assignment]
        credit_limit_chf = float(rng.choice(limit_choices))
        if spend_scale > 1.2:
            credit_limit_chf = round(credit_limit_chf * 1.4 / 1000.0) * 1000.0
        cash_limit_chf = float(min(credit_limit_chf * 0.5, rng.choice((800, 1500, 2000, 4000))))

        # Contract fixed_payment_code is intentionally imperfectly correlated with true behavior
        if payment_class in {"CHRONIC_REVOLVER", "CASH_GAMBLING_STRESS", "DELINQUENT_DISTRESSED"}:
            fixed_pay_code = "MINP" if rng.random() < 0.72 else "FULL"
        else:
            fixed_pay_code = "FULL" if rng.random() < 0.78 else "MINP"

        # Segment code also imperfectly correlated so static leakage cannot cheat
        if spend_persona == "COMMERCIAL_BUSINESS":
            segment_code = "COMMERCIAL" if rng.random() < 0.70 else "PRIVATE"
        else:
            segment_code = "PRIVATE" if rng.random() < 0.94 else "COMMERCIAL"

        if segment_code == "COMMERCIAL":
            acct_type_code = "0001"
        else:
            acct_type_roll = rng.random()
            acct_type_code = "0003" if acct_type_roll < 0.18 else ("0002" if acct_type_roll < 0.28 else "0001")
        pref_cycle_day = rng.randint(8, 18)
        open_years_ago = rng.randint(2, 22)
        open_date = dt.date(
            max(2000, end_year - open_years_ago), rng.randint(1, 12), rng.randint(1, 25)
        )
        base_cycle_nbr = max(months + 5, (end_year - open_date.year) * 12)
        direct_debit = (
            "1"
            if (payment_class == "TRANSACTOR" and rng.random() < 0.45) or rng.random() < 0.15
            else "0"
        )
        guarantee_code = rng.choices(("NOGR", "BANK", "BLCK"), weights=(0.86, 0.08, 0.06), k=1)[0]
        travel_ins = (
            "1"
            if (spend_persona == "AFFLUENT_TRAVEL_FX" and rng.random() < 0.70) or rng.random() < 0.18
            else "0"
        )

        # Cards (1 main + ~30% additional cardholder)
        has_addl = rng.random() < 0.30
        num_active_cards = 2 if has_addl else 1
        product_map = {
            "LOW_ACTIVITY_DORMANT": ("CLASSIC", "SILVER"),
            "EVERYDAY_DOMESTIC": ("CLASSIC", "SILVER"),
            "DIGITAL_ECOM": ("CLASSIC", "SILVER", "GOLD"),
            "COMMERCIAL_BUSINESS": ("SILVER", "GOLD"),
            "AFFLUENT_TRAVEL_FX": ("GOLD", "DIAMOND"),
        }
        product = rng.choice(product_map[spend_persona])
        org_code = "VISA" if rng.random() < 0.72 else "MC"
        bin_prefix = "411111" if org_code == "VISA" else "555555"

        main_card_hash = _hex16(rng, "15")
        card_hashes = [main_card_hash]

        # Additional cardholder customer
        addl_info = None
        if has_addl:
            a_cid = _hex16(rng, "0D")
            a_fn = _nonsense_name(rng, "TESTFN")
            a_ln = _nonsense_name(rng, "TESTDATALN")
            a_bd = dt.date(rng.randint(1952, 2004), rng.randint(1, 12), 1)
            a_br = rng.choice(BRANCHES)
            cust_rows.append([
                a_cid, a_fn, a_ln, _fmt_date(a_bd),
                lang, rng.choice(GENDERS), a_br, _hex16(rng, "0D"),
            ])
            addl_hash = _hex16(rng, "1A")
            card_hashes.append(addl_hash)
            addl_info = (a_cid, a_fn, a_ln, a_bd, a_br, addl_hash)

        # Simulate billing cycles from oldest to newest
        opening_rappen = 0
        history_chars: list[str] = []
        highest_pay_chf = 0.0
        highest_pay_date = open_date
        delinq_count = 0
        consec_delinq = 0

        # Per-account organic noise multipliers
        acct_freq_mult = rng.uniform(0.75, 1.30)
        acct_amt_mult = rng.uniform(0.75, 1.35) * spend_scale
        acct_organic_amts: list[float] = []

        for m_idx in range(months):
            # Month offset so m_idx = months - 1 is end_ym
            offset = m_idx - (months - 1)
            cy_year, cy_month = _add_months(end_year, end_month, offset)
            prev_year, prev_month = _add_months(cy_year, cy_month, -1)

            period_end = _safe_date(cy_year, cy_month, pref_cycle_day)
            period_start = _safe_date(prev_year, prev_month, pref_cycle_day) + dt.timedelta(days=1)
            due_date = period_end + dt.timedelta(days=25)
            cycle_nbr = base_cycle_nbr - (months - 1 - m_idx)
            stmt_id = f"{acct_id}{cycle_nbr:03d}"

            progress = m_idx / max(1, months - 1)  # 0.0 -> 1.0
            in_second_half = progress >= 0.5

            # Trajectory multipliers
            spend_mult = 1.0
            if trajectory_class == "GROWING":
                spend_mult = 0.72 + 0.65 * progress
            elif trajectory_class == "SILENT_ATTRITION":
                spend_mult = 1.25 - 0.95 * progress if not in_second_half else max(0.18, 0.75 - 0.65 * (progress - 0.5) * 2)
            elif trajectory_class == "EMERGING_STRESS":
                spend_mult = 1.0 + 0.25 * progress

            debits_rappen = 0
            credits_rappen = 0

            # Annual membership fee in month 0
            if m_idx == 0:
                fee_chf = 50.0 if product in ("CLASSIC", "SILVER") else 150.0
                fee_r = round(fee_chf * 100)
                debits_rappen += fee_r
                txn_seq += 1
                _record_txn([
                    f"{period_start.year}{txn_seq:012d}", acct_id, "1070",
                    _fmt_date(period_start), "756", _fmt_chf(fee_chf), "756", _fmt_chf(fee_chf),
                    "", "DEBT", "", "1", "00.00.00", "JAHRESGEBUEHR", _fmt_date(period_start),
                    "", "", "", "", "", "", "", "", "", "0",
                ])

            # Payment on previous cycle's opening_rappen
            # Canonical tokens: B (full), M (min/partial), N (no pay req - other), Z (zero bal), 1..9 (delinq cycles)
            pay_char = "Z"
            if opening_rappen == 0:
                consec_delinq = 0
            if opening_rappen > 0:
                eff_pay = payment_class
                if trajectory_class == "EMERGING_STRESS" and in_second_half:
                    if eff_pay in {"TRANSACTOR", "CONVENIENCE_REVOLVER"}:
                        eff_pay = "CHRONIC_REVOLVER"
                    elif eff_pay == "CHRONIC_REVOLVER" and progress >= 0.75:
                        eff_pay = "DELINQUENT_DISTRESSED"

                if eff_pay == "TRANSACTOR":
                    pay_ratio = 1.0
                    pay_char = "B"
                    consec_delinq = 0
                elif eff_pay == "CONVENIENCE_REVOLVER":
                    if rng.random() < 0.28:
                        pay_ratio = rng.uniform(0.35, 0.75)
                        pay_char = "M"
                    else:
                        pay_ratio = 1.0
                        pay_char = "B"
                    consec_delinq = 0
                elif eff_pay == "CHRONIC_REVOLVER":
                    pay_ratio = rng.uniform(0.08, 0.22)
                    pay_char = "N" if pay_ratio >= 0.205 else "M"
                    consec_delinq = 0
                elif eff_pay == "CASH_GAMBLING_STRESS":
                    if rng.random() < 0.70:
                        pay_ratio = rng.uniform(0.08, 0.30)
                        pay_char = "M"
                    else:
                        pay_ratio = 1.0
                        pay_char = "B"
                    consec_delinq = 0
                else:  # DELINQUENT_DISTRESSED
                    roll = rng.random()
                    if roll < 0.38:
                        pay_ratio = 0.0
                        delinq_count += 1
                        consec_delinq = min(9, consec_delinq + 1)
                        pay_char = str(consec_delinq)
                    elif roll < 0.75:
                        pay_ratio = rng.uniform(0.05, 0.15)
                        delinq_count += 1
                        consec_delinq = min(9, consec_delinq + 1)
                        pay_char = str(consec_delinq)
                    else:
                        pay_ratio = rng.uniform(0.15, 0.40)
                        pay_char = "M"
                        consec_delinq = 0

                pay_rappen = opening_rappen if pay_ratio >= 0.999 else round(opening_rappen * pay_ratio)
                pay_date = min(period_end, period_start + dt.timedelta(days=rng.randint(5, 22)))
                if pay_rappen > 0:
                    credits_rappen += pay_rappen
                    pay_chf = pay_rappen / 100.0
                    if pay_chf > highest_pay_chf:
                        highest_pay_chf = pay_chf
                        highest_pay_date = pay_date
                    txn_seq += 1
                    _record_txn([
                        f"{pay_date.year}{txn_seq:012d}", acct_id, "1080",
                        _fmt_date(pay_date), "756", _fmt_chf(pay_chf), "756", _fmt_chf(pay_chf),
                        "", "CRED", "", "1", "00.00.00", "ZAHLUNG - DANKE", _fmt_date(pay_date),
                        "", "", "", "", "", "", "", "", "", "0",
                    ])

                # Interest on revolved balance
                unpaid_rappen = max(0, opening_rappen - pay_rappen)
                if unpaid_rappen > 500:
                    int_rappen = max(100, round(unpaid_rappen * 0.011))
                    debits_rappen += int_rappen
                    int_chf = int_rappen / 100.0
                    txn_seq += 1
                    _record_txn([
                        f"{period_end.year}{txn_seq:012d}", acct_id, "1010",
                        _fmt_date(period_end), "756", _fmt_chf(int_chf), "756", _fmt_chf(int_chf),
                        "", "DEBT", "", "1", "00.00.00", "ZINSEN", _fmt_date(period_end),
                        "", "", "", "", "", "", "", "", "", "0",
                    ])

                # Late / reminder fee for delinquency (1..9 billing cycles past due)
                if pay_char in {"1", "2", "3", "4", "5", "6", "7", "8", "9"}:
                    late_rappen = 3000  # CHF 30
                    debits_rappen += late_rappen
                    txn_seq += 1
                    _record_txn([
                        f"{period_end.year}{txn_seq:012d}", acct_id, "1060",
                        _fmt_date(period_end), "756", "30", "756", "30",
                        "", "DEBT", "", "1", "00.00.00", "MAHNGEBUEHR", _fmt_date(period_end),
                        "", "", "", "", "", "", "", "", "", "0",
                    ])

            history_chars.append(pay_char)

            # Generate organic transactions for this billing cycle
            cycle_profile = PERSONA_PROFILES[second_persona] if in_second_half and not mixed else profile
            tx_min, tx_max = cycle_profile["txns_per_month"]  # type: ignore[misc]
            n_tx = max(0, round(rng.uniform(tx_min, tx_max) * acct_freq_mult * spend_mult))
            cycle_days = max(1, (period_end - period_start).days)

            for purchase in range(n_tx):
                source = cycle_profile
                if mixed:
                    source = profile if purchase % 2 == 0 else PERSONA_PROFILES[second_persona]
                ticket_mu = float(source["ticket_log_mu"])  # type: ignore[arg-type]
                ticket_sigma = float(source["ticket_log_sigma"])  # type: ignore[arg-type]
                base_fx_prob = max(0.01, min(0.85, float(source["fx_prob"]) + fx_boost))  # type: ignore[arg-type]
                twint_prob = float(source["twint_prob"])  # type: ignore[arg-type]
                persona_mccs: tuple[str, ...] = source["mccs"]  # type: ignore[assignment]
                # Guarantee one identifiable retail purchase per active source each cycle.
                if extra >= 0 and purchase < (2 if mixed else 1):
                    twint_prob = 0.0
                t_date = period_start + dt.timedelta(days=rng.randint(0, cycle_days))
                post_lag = rng.randint(0, 1)
                if is_dirty:
                    post_lag = noise_rng.randint(0, 4)
                p_date = min(period_end, t_date + dt.timedelta(days=post_lag))
                c_hash = rng.choice(card_hashes)

                # Decide txn type: cash/gambling stress vs TWINT vs retail
                if payment_class == "CASH_GAMBLING_STRESS" and rng.random() < 0.24:
                    if rng.random() < 0.50:
                        t_code, mcc = "1140", "6011"
                        amt_chf = round(rng.choice((100.0, 200.0, 300.0, 400.0)) * spend_scale, 2)
                    else:
                        t_code, mcc = "1040", "7995"
                        amt_chf = round(math.exp(rng.gauss(4.4, 0.6)) * spend_scale, 2)
                elif (
                    trajectory_class == "EMERGING_STRESS"
                    and in_second_half
                    and rng.random() < 0.10
                ):
                    t_code, mcc = "1140", "6011"
                    amt_chf = round(rng.choice((100.0, 200.0)) * spend_scale, 2)
                elif rng.random() < twint_prob:
                    t_code, mcc = "1160", ""
                    amt_chf = round(max(5.0, math.exp(rng.gauss(3.2, 0.55)) * spend_scale), 2)
                else:
                    t_code = "1030"
                    mcc = rng.choice(persona_mccs)
                    raw_amt = math.exp(rng.gauss(ticket_mu, ticket_sigma)) * acct_amt_mult
                    amt_chf = round(max(4.5, min(raw_amt, credit_limit_chf * 0.35)), 2)

                # FX handling for retail txns
                if t_code == "1030" and rng.random() < base_fx_prob:
                    t_curr, m_country, m_city, fx_rate = rng.choice(FOREIGN_DESTS)
                    markup_pct = "1.75"
                    orig_amt = round(amt_chf / fx_rate, 2)
                    markup_amt = round(amt_chf * 0.0175, 2)
                    post_amt = round(amt_chf + markup_amt, 2)
                    dcc_flag = "1" if rng.random() < 0.16 else "0"
                    ex_str = f"{fx_rate:.3f}".rstrip("0").rstrip(".")
                    mk_amt_str = _fmt_chf(markup_amt)
                else:
                    t_curr, m_country, m_city = "756", "CHE", rng.choice(SWISS_CITIES)
                    orig_amt = amt_chf
                    post_amt = amt_chf
                    markup_pct, mk_amt_str, ex_str, dcc_flag = "", "", "", "0"

                if t_code == "1160":
                    m_name, m_city, m_country, m_id, term_id, auth_code = (
                        "", "", "", "", "", ""
                    )
                    desc = "TWINT TRANSFER"
                else:
                    m_name = rng.choice(MERCHANTS_BY_MCC.get(mcc, ("MERCHANT EXAMPLE",)))
                    desc = f"{m_name:<22} {m_city:<12} {m_country}"
                    m_id = str(rng.randint(100000000000000, 999999999999999))
                    term_id = "".join(rng.choices("0123456789ABCDEFGHJKLMNPQRSTUVWX", k=8))
                    auth_code = f"{rng.randint(0, 999999):06d}"

                t_time = f"{rng.randint(0, 23):02d}.{rng.randint(0, 59):02d}.{rng.randint(0, 59):02d}"

                # Dirty-noise mutations (uses isolated noise_rng so latent accounts match baseline!)
                out_t_code = t_code
                out_mcc = mcc
                if is_dirty:
                    if t_code in {"1030", "1040", "1140"} and noise_rng.random() < 0.07:
                        out_mcc = ""
                    if noise_rng.random() < 0.015:
                        out_t_code = "9999"
                    if noise_rng.random() < 0.05:
                        t_time = ""

                post_rappen = round(post_amt * 100)
                debits_rappen += post_rappen
                if t_code == "1030":
                    acct_organic_amts.append(post_amt)
                txn_seq += 1
                _record_txn([
                    f"{t_date.year}{txn_seq:012d}", acct_id, out_t_code,
                    _fmt_date(t_date), t_curr, _fmt_chf(orig_amt), "756", _fmt_chf(post_amt),
                    c_hash, "DEBT", out_mcc, "1", t_time, desc, _fmt_date(p_date),
                    markup_pct, mk_amt_str, ex_str, auth_code, m_id, m_name, m_city, m_country,
                    term_id, dcc_flag,
                ])

                # Occasional retail/ecom reversal
                rev_prob = 0.035 if is_dirty else 0.012
                if t_code == "1030" and rng.random() < rev_prob:
                    rev_code = "1130" if mcc in {"5999", "5964"} else "1120"
                    credits_rappen += post_rappen
                    txn_seq += 1
                    _record_txn([
                        f"{p_date.year}{txn_seq:012d}", acct_id, rev_code,
                        _fmt_date(p_date), "756", _fmt_chf(post_amt), "756", _fmt_chf(post_amt),
                        c_hash, "CRED", out_mcc, "1", "00.00.00", desc, _fmt_date(p_date),
                        "", "", "", auth_code, m_id, m_name, m_city, m_country, term_id, "0",
                    ])

            # Dirty-noise: inject occasional one-off whale spike (~5% of accounts in a middle cycle)
            if is_dirty and m_idx == months // 2 and noise_rng.random() < 0.06:
                whale_chf = round(noise_rng.uniform(12000.0, 28000.0), 2)
                whale_rappen = round(whale_chf * 100)
                debits_rappen += whale_rappen
                w_date = period_start + dt.timedelta(days=5)
                txn_seq += 1
                _record_txn([
                    f"{w_date.year}{txn_seq:012d}", acct_id, "1030",
                    _fmt_date(w_date), "756", _fmt_chf(whale_chf), "756", _fmt_chf(whale_chf),
                    main_card_hash, "DEBT", "8099", "1", "10.15.00",
                    "MED PRAXIS             ZURICH       CHE", _fmt_date(w_date),
                    "", "", "", "999111", "999999999999999", "MED PRAXIS", "ZURICH", "CHE",
                    "WHALE001", "0",
                ])

            # Isolated fraud episodes & hard-negative look-alikes (final cycle; zero rng mutation)
            if do_fraud and m_idx == months - 1:
                injected_episodes: list[tuple[str, bool, str, dt.datetime | None, tuple[str, str, str] | None]] = []

                # 1. Pre-scheduled BIN_MERCHANT_WAVE hits on this account
                for bin_ep_id, bin_dt, bin_merch in bin_wave_plan.get(c_idx, ()):
                    injected_episodes.append((
                        "BIN_MERCHANT_WAVE", True, bin_ep_id, bin_dt, bin_merch
                    ))

                # 2. Account-level fraud episode (if not already a BIN wave victim)
                acct_has_fraud = bool(injected_episodes)
                if not acct_has_fraud:
                    chosen_sig: str | None = None
                    if is_fraud_wave:
                        if (
                            (spend_persona == "LOW_ACTIVITY_DORMANT" or trajectory_class == "SILENT_ATTRITION")
                            and sig_counts["DORMANT_ATO"] < wave_per_sig_target
                        ):
                            chosen_sig = "DORMANT_ATO"
                        elif (
                            spend_persona == "EVERYDAY_DOMESTIC"
                            and sig_counts["PEER_CHANNEL_BREAK"] < wave_per_sig_target
                        ):
                            chosen_sig = "PEER_CHANNEL_BREAK"
                        else:
                            general_sigs = (
                                "CARD_TESTING_LADDER",
                                "VELOCITY_BURST",
                                "IMPOSSIBLE_TRAVEL",
                                "SPLIT_TICKET_STRUCTURING",
                            )
                            needed = [s for s in general_sigs if sig_counts[s] < wave_per_sig_target]
                            if needed:
                                chosen_sig = min(needed, key=lambda s: sig_counts[s])
                    elif emitted_fraud_txns < endemic_target_txns and fraud_rng.random() < max(
                        0.03,
                        (endemic_target_txns - emitted_fraud_txns)
                        / max(1, (customers_n - c_idx) * 3),
                    ):
                        if spend_persona == "LOW_ACTIVITY_DORMANT" or trajectory_class == "SILENT_ATTRITION":
                            chosen_sig = "DORMANT_ATO"
                        elif spend_persona == "EVERYDAY_DOMESTIC":
                            chosen_sig = ("PEER_CHANNEL_BREAK", "CARD_TESTING_LADDER", "VELOCITY_BURST")[endemic_sig_cursor % 3]
                        else:
                            chosen_sig = ("IMPOSSIBLE_TRAVEL", "SPLIT_TICKET_STRUCTURING", "CARD_TESTING_LADDER")[endemic_sig_cursor % 3]
                        endemic_sig_cursor += 1

                    if chosen_sig is not None:
                        ep_seq += 1
                        sig_counts[chosen_sig] += 1
                        injected_episodes.append((
                            chosen_sig, True, f"ep-{chosen_sig.lower()[:4]}-{ep_seq:05d}", None, None
                        ))
                        acct_has_fraud = True

                # 3. Hard-negative benign look-alikes on non-fraud accounts
                if not acct_has_fraud:
                    chosen_hn: str | None = None
                    if (
                        spend_persona in {"AFFLUENT_TRAVEL_FX", "COMMERCIAL_BUSINESS"}
                        and hn_counts["BENIGN_TRAVEL_GAP"] < hn_per_type_target
                    ):
                        chosen_hn = "BENIGN_TRAVEL_GAP"
                    elif (
                        spend_persona == "EVERYDAY_DOMESTIC"
                        and hn_counts["BENIGN_PARKING_MICRO"] < hn_per_type_target
                    ):
                        chosen_hn = "BENIGN_PARKING_MICRO"
                    elif (
                        spend_persona in {"DIGITAL_ECOM", "EVERYDAY_DOMESTIC"}
                        and hn_counts["BENIGN_RECURRING_SUB"] < hn_per_type_target
                    ):
                        chosen_hn = "BENIGN_RECURRING_SUB"
                    elif (
                        spend_persona in {"AFFLUENT_TRAVEL_FX", "COMMERCIAL_BUSINESS"}
                        and hn_counts["BENIGN_WHALE_SINGLE"] < hn_per_type_target
                    ):
                        chosen_hn = "BENIGN_WHALE_SINGLE"

                    if chosen_hn is not None:
                        ep_seq += 1
                        hn_counts[chosen_hn] += 1
                        injected_episodes.append((
                            chosen_hn, False, f"hn-{chosen_hn.lower()[7:11]}-{ep_seq:05d}", None, None
                        ))

                for ep_kind, ep_is_fraud, ep_id, sh_dt, sh_merch in injected_episodes:
                    anchor_d = period_start + dt.timedelta(
                        days=min(cycle_days, max(1, fraud_rng.randint(2, max(2, cycle_days - 2))))
                    )
                    ep_txns = _build_episode_txns(
                        kind=ep_kind,
                        is_fraud=ep_is_fraud,
                        anchor_date=anchor_d,
                        credit_limit_chf=credit_limit_chf,
                        organic_amts=acct_organic_amts,
                        ticket_mu=ticket_mu,
                        ticket_sigma=ticket_sigma,
                        acct_amt_mult=acct_amt_mult,
                        spend_scale=spend_scale,
                        rng=fraud_rng,
                        shared_merchant=sh_merch,
                        shared_anchor_dt=sh_dt,
                    )
                    for (
                        e_dt, e_code, e_mcc, e_amt, e_curr, e_country, e_city,
                        e_fx, e_mname, e_mid, e_tid,
                    ) in ep_txns:
                        if e_fx is not None:
                            e_mk_pct = "1.75"
                            e_orig = round(e_amt / e_fx, 2)
                            e_mk_amt = round(e_amt * 0.0175, 2)
                            e_post = round(e_amt + e_mk_amt, 2)
                            e_ex = f"{e_fx:.3f}".rstrip("0").rstrip(".")
                            e_mk_str = _fmt_chf(e_mk_amt)
                        else:
                            e_mk_pct, e_mk_str, e_ex = "", "", ""
                            e_orig = e_amt
                            e_post = e_amt
                        e_date = e_dt.date()
                        e_pdate = min(period_end, e_date)
                        e_rappen = round(e_post * 100)
                        debits_rappen += e_rappen
                        txn_seq += 1
                        e_auth = f"{fraud_rng.randint(0, 999999):06d}"
                        e_desc = f"{e_mname:<22} {e_city:<12} {e_country}"
                        _record_txn(
                            [
                                f"{e_date.year}{txn_seq:012d}", acct_id, e_code,
                                _fmt_date(e_date), e_curr, _fmt_chf(e_orig), "756", _fmt_chf(e_post),
                                main_card_hash, "DEBT", e_mcc, "1", _fmt_time(e_dt), e_desc,
                                _fmt_date(e_pdate), e_mk_pct, e_mk_str, e_ex, e_auth, e_mid,
                                e_mname, e_city, e_country, e_tid, "0",
                            ],
                            is_fraud_truth="1" if ep_is_fraud else "0",
                            fraud_signature_truth=ep_kind if ep_is_fraud else "",
                            episode_id=ep_id,
                            hard_negative_type="" if ep_is_fraud else ep_kind,
                        )
                        if ep_is_fraud:
                            emitted_fraud_txns += 1

            closing_rappen = opening_rappen + debits_rappen - credits_rappen
            if closing_rappen < 0:
                # Rebalance credits so statement balance never goes negative
                credits_rappen += closing_rappen
                closing_rappen = 0

            min_pay_rappen = (
                closing_rappen
                if fixed_pay_code == "FULL"
                else min(closing_rappen, max(5000, round(closing_rappen * 0.05)))
            )
            limit_rappen = round(credit_limit_chf * 100)

            stmt_rows.append([
                stmt_id, acct_id, _fmt_date(period_end),
                _fmt_date(period_start), _fmt_date(period_end), _fmt_date(due_date),
                "756", str(opening_rappen), str(debits_rappen), str(credits_rappen),
                str(closing_rappen), str(min_pay_rappen), str(limit_rappen),
                fixed_pay_code, "REGL",
            ])
            opening_rappen = closing_rappen

        # Payment history: 24 chars, newest cycles on left, padded with Z
        ph_recent = "".join(reversed(history_chars))[:24]
        payment_history = ph_recent.ljust(24, "Z")

        auto_status = "DQPD" if delinq_count >= 3 else ""
        manual_status = "CLOS" if (spend_persona == "LOW_ACTIVITY_DORMANT" and rng.random() < 0.15) else ""

        acct_rows.append([
            "ABC1", acct_type_code, acct_id, cust_id,
            _fmt_chf(credit_limit_chf), _fmt_chf(cash_limit_chf),
            str(base_cycle_nbr), str(pref_cycle_day), str(num_active_cards),
            str(opening_rappen), auto_status, manual_status, direct_debit,
            _fmt_date(open_date), payment_history,
            _fmt_date(highest_pay_date), _fmt_chf(highest_pay_chf),
            guarantee_code, fixed_pay_code, travel_ins, segment_code,
        ])

        # Cards rows (using final opening_rappen so available_amt reconciles)
        bal_chf = opening_rappen / 100.0
        issue_d = dt.date(max(2021, end_year - rng.randint(1, 3)), rng.randint(1, 12), rng.randint(1, 25))
        valid_from = dt.date(issue_d.year, issue_d.month, 1)
        valid_to = _safe_date(issue_d.year + 5, issue_d.month, 31)
        is_virtual = "1" if (spend_persona == "DIGITAL_ECOM" and rng.random() < 0.45) or rng.random() < 0.08 else "0"
        card_status = "CLOSED" if manual_status == "CLOS" else "READY"
        avail_chf = 0.0 if card_status != "READY" else max(0.0, round(credit_limit_chf - bal_chf, 2))

        card_rows.append([
            _hex16(rng, "0C"), acct_id, cust_id, product, org_code, main_card_hash,
            bin_prefix + "".join(rng.choices("0123456789", k=10)),
            card_status, "", _hex16(rng, "0C"), str(rng.randint(1, 3)), "0603", "PROD",
            _fmt_date(issue_d), _fmt_date(valid_from), _fmt_date(valid_to),
            f"{family_name} {first_name}"[:20], "CHF",
            _fmt_chf(credit_limit_chf), _fmt_chf(cash_limit_chf), _fmt_chf(avail_chf), "0",
            first_name, family_name, _fmt_date(birth_date), branch, "1", is_virtual, "1",
        ])

        if addl_info is not None:
            a_cid, a_fn, a_ln, a_bd, a_br, addl_hash = addl_info
            a_limit = round(credit_limit_chf * 0.5, 2)
            card_rows.append([
                _hex16(rng, "0C"), acct_id, a_cid, product, org_code, addl_hash,
                bin_prefix + "".join(rng.choices("0123456789", k=10)),
                "READY", "", _hex16(rng, "0C"), "1", "0603", "PROD",
                _fmt_date(issue_d), _fmt_date(valid_from), _fmt_date(valid_to),
                f"{a_ln} {a_fn}"[:20], "CHF",
                _fmt_chf(a_limit), _fmt_chf(cash_limit_chf), _fmt_chf(a_limit), "0",
                a_fn, a_ln, _fmt_date(a_bd), a_br, "1", "0", "1",
            ])

        first = _derive_customer_segment(payment_class, spend_persona, trajectory_class)
        truth = [acct_id, payment_class, spend_persona, trajectory_class, first]
        if profile_pairs:
            if extra < 0:
                truth.extend(["", ""])
            else:
                second = _derive_customer_segment(payment_class, second_persona, trajectory_class)
                # No single annual persona or business label for these accounts.
                truth[2] = truth[4] = ""
                truth.extend([f"{first}|{second}"] * 2 if mixed else [first, second])
        truth_rows.append(truth)

    # Write exact 7 tables
    _write_csv(
        out_dir / "customers.csv",
        ("customer_id", "first_name", "family_name", "birth_date", "language_code",
         "gender_code", "branch_code", "main_contact_id"),
        cust_rows, sample_dir, sample_n,
    )
    _write_csv(
        out_dir / "accounts.csv",
        ("institution_code", "account_type_code", "account_id", "customer_id", "credit_limit_amt",
         "cash_limit_amt", "current_cycle_nbr", "preferred_cycle_day", "number_active_cards",
         "current_balance_amt", "auto_status_code", "manual_status_code", "direct_debit_flag",
         "open_date", "payment_history", "highest_payment_date", "highest_payment_amt",
         "guarantee_type_code", "fixed_payment_code", "travel_insurance_flag", "segment_code"),
        acct_rows, sample_dir, sample_n,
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
        card_rows, sample_dir, sample_n,
    )
    _write_csv(
        out_dir / "account_statements.csv",
        ("statement_id", "account_id", "statement_date", "period_start_date", "period_end_date",
         "payment_due_date", "currency_code", "opening_balance_amt", "total_debits_amt",
         "total_credits_amt", "closing_balance_amt", "closing_min_payment_amt",
         "credit_limit_amt", "fixed_payment_code", "statement_type_code"),
        stmt_rows, sample_dir, sample_n,
    )
    _write_csv(
        out_dir / "cleared_transactions.csv",
        ("transaction_id", "account_id", "txn_type_code", "txn_date", "txn_currency",
         "txn_amount", "posting_currency", "posting_amount", "card_number_hash",
         "debit_credit_code", "mcc", "on_statement_flag", "txn_time", "txn_description",
         "posting_date", "markup_pct", "markup_amt", "exchange_rate", "authorization_code",
         "merchant_id", "merchant_name", "merchant_city", "merchant_country",
         "terminal_id", "dcc_flag"),
        txn_rows, sample_dir, sample_n,
    )
    _write_csv(
        out_dir / "merchant_categories.csv",
        ("mcc", "category_name", "mcc_group", "group_name"),
        [list(r) for r in MERCHANT_CATEGORIES], sample_dir, sample_n,
    )
    _write_csv(
        out_dir / "txn_type_codes.csv",
        ("institution_code", "txn_type_code", "description", "type_group", "debit_credit_code"),
        [list(r) for r in TXN_TYPE_CODES], sample_dir, sample_n,
    )

    if truth_out is not None:
        truth_out.parent.mkdir(parents=True, exist_ok=True)
        with truth_out.open("w", encoding="utf-8", newline="") as tf:
            tw = csv.writer(tf)
            tw.writerow((
                "account_id",
                "payment_class",
                "spend_persona",
                "trajectory_class",
                "customer_segment",
                *(("segments_h1", "segments_h2") if profile_pairs else ()),
            ))
            tw.writerows(truth_rows)

    if fraud_truth_out is not None:
        fraud_truth_out.parent.mkdir(parents=True, exist_ok=True)
        with fraud_truth_out.open("w", encoding="utf-8", newline="") as ff:
            fw = csv.writer(ff)
            fw.writerow((
                "transaction_id",
                "account_id",
                "is_fraud_truth",
                "fraud_signature_truth",
                "episode_id",
                "hard_negative_type",
            ))
            fw.writerows(fraud_truth_rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate synthetic Swiss credit-card data (Python 3 stdlib only)."
    )
    p.add_argument("--customers", type=int, default=500, help="Number of main accounts")
    p.add_argument("--profile-pairs", type=int, default=0,
                   help="Append N switching and N mixed accounts to a 12-cycle baseline")
    p.add_argument("--months", type=int, default=12, help="Statement months per account")
    p.add_argument("--end", default="2026-11", help="Last statement month (YYYY-MM)")
    p.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    p.add_argument("--out", required=True, help="Output folder for 7 CSV tables")
    p.add_argument("--sample", type=int, default=None, help="Also write N-row sample per table")
    p.add_argument(
        "--scenario",
        default="baseline",
        choices=sorted(SCENARIOS),
        help="Variation-cluster stress scenario",
    )
    p.add_argument(
        "--truth-out",
        default=None,
        help="Optional isolated CSV path for latent 3-axis ground truth (outside --out)",
    )
    p.add_argument(
        "--fraud-truth-out",
        default=None,
        help="Optional isolated CSV path for transaction-level fraud truth (outside --out)",
    )
    p.add_argument(
        "--endemic-fraud",
        action="store_true",
        help="Inject ~0.2%% endemic baseline fraud and hard-negative look-alikes",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    truth_out = Path(args.truth_out) if args.truth_out else None
    fraud_truth_out = Path(args.fraud_truth_out) if args.fraud_truth_out else None
    if truth_out is not None and out_dir.resolve() in truth_out.resolve().parents:
        raise ValueError("--truth-out must be outside --out to preserve model blindness")
    if fraud_truth_out is not None and (
        out_dir.resolve() in fraud_truth_out.resolve().parents
        or fraud_truth_out.resolve() == out_dir.resolve()
    ):
        raise ValueError("--fraud-truth-out must be outside --out to preserve model blindness")
    generate_dataset(
        customers_n=args.customers,
        profile_pairs=args.profile_pairs,
        months=args.months,
        end_ym=args.end,
        seed=args.seed,
        out_dir=out_dir,
        scenario=args.scenario,
        sample_n=args.sample,
        truth_out=truth_out,
        fraud_truth_out=fraud_truth_out,
        endemic_fraud=bool(args.endemic_fraud),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
