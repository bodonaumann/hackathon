"""Repository protocol and shared additive-rollup helpers for EventStore."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from hackathon.live_contracts import (
    ALLOWED_CHANNELS,
    ALLOWED_CUSTOMER_SEGMENTS,
    ALLOWED_CUSTOMER_SORTS,
    ALLOWED_PAYMENT_CLASSES,
    ALLOWED_RESOLUTIONS,
    ALLOWED_SPEND_PERSONAS,
    ALLOWED_TRAJECTORY_CLASSES,
    BUCKET_MS_MAP,
    MAX_SERIES_POINTS,
    AlertCaseEvent,
    BpmnStateEvent,
    CustomerAccountRecord,
    CustomerDetailResponse,
    CustomerRecord,
    CustomerSegmentView,
    FraudSurgeEvent,
    IngestResult,
    PortfolioSnapshotEvent,
    SeriesBucket,
    SeriesResponse,
    TxnEvent,
)

DAY_MS: int = 86_400_000

RETENTION_MS: dict[str, int] = {
    "raw_events": DAY_MS,  # 24 hours
    "rollup_10s": 7 * DAY_MS,  # 7 days
    "rollup_1m": 30 * DAY_MS,  # 30 days
    "rollup_1h": 730 * DAY_MS,  # 2 years
}

FIXED_ROLLUP_TABLES: dict[str, str] = {
    "10s": "rollup_10s",
    "1m": "rollup_1m",
    "1h": "rollup_1h",
    "1d": "rollup_1d",
}

SPEND_ROLES: frozenset[str] = frozenset({"organic_spend", "spend"})
REVERSAL_ROLES: frozenset[str] = frozenset({"spend_reversal", "payment_reversal"})
NOTIFY_MAX_BYTES: int = 7999

CANONICAL_LOAD_ORDER: tuple[str, ...] = (
    "merchant_categories",
    "txn_type_codes",
    "customers",
    "accounts",
    "cards",
    "account_statements",
    "cleared_transactions",
)

WALLET_ELIGIBLE_TXN_TYPES: frozenset[str] = frozenset({"1030", "1040"})
DEFAULT_WALLET_TOKEN_RATE: float = 0.40
WALLET_ID_RE: re.Pattern[str] = re.compile(r"^[0-9A-F]{16}$")

TOKEN_USED_LABEL: str = "Token_used"
CARD_USED_LABEL: str = "Card_used"
EMPTY_WALLET_TOKENS: frozenset[str] = frozenset({"", "NULL", "NONE", "NAN", "<NA>"})


def is_wallet_token_used(wallet_id: object) -> bool:
    """Return True when wallet_id is present (non-null, non-empty identifier), else False."""
    if wallet_id is None:
        return False
    s = str(wallet_id).strip()
    return bool(s) and s.upper() not in EMPTY_WALLET_TOKENS


def classify_token_used(wallet_id: object) -> str:
    """Classify transaction mode: 'Token_used' when wallet_id is present, else 'Card_used'."""
    return TOKEN_USED_LABEL if is_wallet_token_used(wallet_id) else CARD_USED_LABEL


class WalletIdAssigner:
    """Deterministic, collision-free 8-byte (16-hex) wallet_id assigner per card_number_hash."""

    def __init__(
        self,
        *,
        existing_pairs: Sequence[tuple[str | None, str | None]] = (),
        token_rate: float = DEFAULT_WALLET_TOKEN_RATE,
        seed: int = 2026,
        candidate_fn: Callable[[str, int], str] | None = None,
    ) -> None:
        if not (0.0 <= token_rate <= 1.0):
            raise ValueError(f"token_rate must be in [0.0, 1.0], got {token_rate!r}")
        self.token_rate = float(token_rate)
        self.seed = int(seed)
        self._candidate_fn = candidate_fn
        self.card_to_wallet: dict[str, str] = {}
        self.used_wallets: set[str] = set()
        for raw_hash, raw_wid in existing_pairs:
            wid = str(raw_wid or "").strip().upper()
            if not wid:
                continue
            self.used_wallets.add(wid)
            chash = str(raw_hash or "").strip()
            if chash and chash not in self.card_to_wallet:
                self.card_to_wallet[chash] = wid

    def _generate_candidate(self, card_hash: str, attempt: int) -> str:
        if self._candidate_fn is not None:
            return str(self._candidate_fn(card_hash, attempt)).strip().upper()
        digest = hashlib.sha256(
            f"wallet-id:{self.seed}:{card_hash}:{attempt}".encode()
        ).digest()
        return digest[:8].hex().upper()

    def wallet_for_card(self, card_number_hash: str) -> str:
        chash = str(card_number_hash or "").strip()
        if not chash:
            raise ValueError("card_number_hash must be non-empty")
        existing = self.card_to_wallet.get(chash)
        if existing is not None:
            return existing
        attempt = 0
        while True:
            cand = self._generate_candidate(chash, attempt)
            attempt += 1
            if (
                WALLET_ID_RE.fullmatch(cand)
                and cand != "0000000000000000"
                and cand not in self.used_wallets
            ):
                self.card_to_wallet[chash] = cand
                self.used_wallets.add(cand)
                return cand
            if attempt > 10_000:
                raise RuntimeError(f"Unable to allocate unique 16-hex wallet_id for {chash!r}")

    def should_tokenize(self, transaction_id: str) -> bool:
        if self.token_rate <= 0.0:
            return False
        if self.token_rate >= 1.0:
            return True
        digest = hashlib.sha256(
            f"wallet-elig:{self.seed}:{transaction_id}".encode()
        ).digest()
        u = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return u < self.token_rate

    def assign_transaction(
        self,
        *,
        transaction_id: str,
        txn_type_code: str,
        card_number_hash: str | None,
        existing_wallet_id: str | None = None,
    ) -> str | None:
        cur = str(existing_wallet_id or "").strip().upper()
        chash = str(card_number_hash or "").strip()
        if cur:
            self.used_wallets.add(cur)
            if chash and chash not in self.card_to_wallet:
                self.card_to_wallet[chash] = cur
            return cur
        if str(txn_type_code or "").strip() not in WALLET_ELIGIBLE_TXN_TYPES:
            return None
        if not chash:
            return None
        if not self.should_tokenize(str(transaction_id)):
            return None
        return self.wallet_for_card(chash)


def convert_canonical_cell(col: str, raw: str) -> str | None:
    """Normalize one raw CSV cell for PostgreSQL DATE/TIME/NULL compatibility."""
    if raw == "":
        return None
    if col == "txn_time":
        return raw.replace(".", ":")
    if col in ("birth_date", "holder_birth_date") and len(raw) == 9 and raw[2] == "-" and raw[6] == "-":
        dd, mon, yy = raw.split("-")
        yyyy = f"19{yy}" if int(yy) > 26 else f"20{yy}"
        return f"{dd}-{mon}-{yyyy}"
    return raw


def iter_canonical_csv_tables(
    source: str | Path,
) -> Iterator[tuple[str, list[str], list[dict[str, str]]]]:
    """Yield ``(table_name, columns, rows)`` in FK load order from a CSV directory or ``.zip``."""
    src_path = Path(source)
    if src_path.is_file() and src_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(src_path) as zf:
            members: dict[str, str] = {}
            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                p = PurePosixPath(name)
                parts_l = [part.lower() for part in p.parts]
                if "__macosx" in parts_l or "sample" in parts_l[:-1] or p.name.startswith("."):
                    continue
                if p.name not in members or len(p.parts) < len(PurePosixPath(members[p.name]).parts):
                    members[p.name] = name
            for tbl in CANONICAL_LOAD_ORDER:
                csv_name = f"{tbl}.csv"
                if csv_name not in members:
                    raise FileNotFoundError(f"Missing {csv_name} in archive {src_path}")
                with zf.open(members[csv_name]) as raw_fh:
                    reader = csv.DictReader(io.TextIOWrapper(raw_fh, encoding="utf-8-sig"))
                    cols = list(reader.fieldnames or [])
                    yield tbl, cols, list(reader)
        return

    if src_path.is_dir():
        for tbl in CANONICAL_LOAD_ORDER:
            fp = src_path / f"{tbl}.csv"
            if not fp.is_file():
                raise FileNotFoundError(f"Missing {fp}")
            with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                cols = list(reader.fieldnames or [])
                yield tbl, cols, list(reader)
        return

    raise FileNotFoundError(f"Dataset source must be a CSV directory or .zip file: {src_path}")


@dataclass(slots=True)
class MutableRollup:
    """Additive sufficient-statistic accumulator shared by memory and PG stores."""

    n: int
    spend: float
    spend_sq: float
    rev: float
    fx: int
    stress: int
    min_amt: float
    max_amt: float
    fraud_count: int = 0
    fraud_chf: float = 0.0

    @classmethod
    def from_event(cls, ev: TxnEvent) -> MutableRollup:
        spend = ev.amount_chf if ev.txn_role in SPEND_ROLES else 0.0
        rev = ev.amount_chf if ev.txn_role in REVERSAL_ROLES else 0.0
        return cls(
            n=1,
            spend=spend,
            spend_sq=spend * spend,
            rev=rev,
            fx=1 if ev.is_fx else 0,
            stress=1 if ev.is_stress else 0,
            min_amt=ev.amount_chf,
            max_amt=ev.amount_chf,
            fraud_count=1 if ev.is_fraud_suspect else 0,
            fraud_chf=ev.amount_chf if ev.is_fraud_suspect else 0.0,
        )

    def add_event(self, ev: TxnEvent) -> None:
        spend = ev.amount_chf if ev.txn_role in SPEND_ROLES else 0.0
        rev = ev.amount_chf if ev.txn_role in REVERSAL_ROLES else 0.0
        self.n += 1
        self.spend += spend
        self.spend_sq += spend * spend
        self.rev += rev
        self.fx += 1 if ev.is_fx else 0
        self.stress += 1 if ev.is_stress else 0
        self.min_amt = min(self.min_amt, ev.amount_chf)
        self.max_amt = max(self.max_amt, ev.amount_chf)
        if ev.is_fraud_suspect:
            self.fraud_count += 1
            self.fraud_chf += ev.amount_chf

    def merge(self, other: MutableRollup) -> None:
        self.n += other.n
        self.spend += other.spend
        self.spend_sq += other.spend_sq
        self.rev += other.rev
        self.fx += other.fx
        self.stress += other.stress
        self.min_amt = min(self.min_amt, other.min_amt)
        self.max_amt = max(self.max_amt, other.max_amt)
        self.fraud_count += other.fraud_count
        self.fraud_chf += other.fraud_chf

    def copy(self) -> MutableRollup:
        return MutableRollup(
            n=self.n,
            spend=self.spend,
            spend_sq=self.spend_sq,
            rev=self.rev,
            fx=self.fx,
            stress=self.stress,
            min_amt=self.min_amt,
            max_amt=self.max_amt,
            fraud_count=self.fraud_count,
            fraud_chf=self.fraud_chf,
        )

    def to_bucket(self, t: int) -> SeriesBucket:
        return SeriesBucket(
            t=t,
            n=self.n,
            spend=self.spend,
            spend_sq=self.spend_sq,
            rev=self.rev,
            fx=self.fx,
            stress=self.stress,
            min=self.min_amt,
            max=self.max_amt,
            fraud_count=self.fraud_count,
            fraud_chf=self.fraud_chf,
        )


def event_dim_keys(ev: TxnEvent) -> tuple[str, str, str]:
    return ("ALL", f"scenario:{ev.scenario}", f"mcc:{ev.mcc_group}")


def ts_to_cycle_ym(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m")


def cycle_ym_to_ts_ms(ym: str) -> int:
    year = int(ym[0:4])
    month = int(ym[5:7])
    return int(datetime(year, month, 1, tzinfo=UTC).timestamp() * 1000)


def preaggregate_rollups(
    events: Sequence[TxnEvent],
) -> tuple[dict[str, dict[tuple[int, str], MutableRollup]], dict[tuple[str, str], MutableRollup]]:
    """Aggregate newly inserted events into per-resolution rollup deltas."""
    fixed: dict[str, dict[tuple[int, str], MutableRollup]] = {
        res: {} for res in FIXED_ROLLUP_TABLES
    }
    cycle: dict[tuple[str, str], MutableRollup] = {}

    for ev in events:
        dims = event_dim_keys(ev)
        ym = ts_to_cycle_ym(ev.ts_ms)
        for res in FIXED_ROLLUP_TABLES:
            bms = BUCKET_MS_MAP[res]
            bucket_t = (ev.ts_ms // bms) * bms
            table_map = fixed[res]
            for dk in dims:
                key = (bucket_t, dk)
                acc = table_map.get(key)
                if acc is None:
                    table_map[key] = MutableRollup.from_event(ev)
                else:
                    acc.add_event(ev)
        for dk in dims:
            ckey = (ym, dk)
            cacc = cycle.get(ckey)
            if cacc is None:
                cycle[ckey] = MutableRollup.from_event(ev)
            else:
                cacc.add_event(ev)

    return fixed, cycle


def validate_query_args(from_ms: int, to_ms: int, resolution: str, max_points: int) -> int:
    if resolution not in ALLOWED_RESOLUTIONS:
        raise ValueError(f"unsupported resolution {resolution!r}; expected {ALLOWED_RESOLUTIONS}")
    if isinstance(from_ms, bool) or not isinstance(from_ms, int) or from_ms < 0:
        raise ValueError(f"from_ms must be a non-negative int, got {from_ms!r}")
    if isinstance(to_ms, bool) or not isinstance(to_ms, int) or to_ms < from_ms:
        raise ValueError(f"to_ms ({to_ms!r}) must be >= from_ms ({from_ms!r})")
    if isinstance(max_points, bool) or not isinstance(max_points, int):
        raise TypeError(f"max_points must be an int, got {max_points!r}")
    return max(1, min(max_points, MAX_SERIES_POINTS))


def encode_notify_payload(payload: dict[str, Any], channel: str) -> tuple[str, str]:
    if channel not in ALLOWED_CHANNELS:
        raise ValueError(f"channel {channel!r} not in allowlist {ALLOWED_CHANNELS}")
    if not isinstance(payload, dict):
        raise TypeError("notify payload must be a dict")
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    if len(raw.encode("utf-8")) > NOTIFY_MAX_BYTES:
        raise ValueError(f"notify payload exceeds {NOTIFY_MAX_BYTES} byte PG NOTIFY cap")
    return channel, raw


MAX_CUSTOMER_LIST_LIMIT: int = 200
MAX_CUSTOMER_QUERY_LEN: int = 100

BRANCH_CITY_MAP: dict[str, str] = {
    "CHZH": "Zurich",
    "CHBE": "Bern",
    "CHGE": "Geneva",
    "CHBS": "Basel",
    "CHSG": "St. Gallen",
    "CHTI": "Lugano",
}

_SYNTH_SWISS_FIRST_NAMES: tuple[str, ...] = (
    "Anna", "Lukas", "Sophie", "Marc", "Elena", "Matteo", "Claire", "Noah",
    "Laura", "David", "Nina", "Simon", "Julia", "Fabian", "Lea", "Jonas",
)
_SYNTH_SWISS_LAST_NAMES: tuple[str, ...] = (
    "Keller", "Meier", "Brunner", "Weber", "Schmid", "Rossi", "Favre", "Frei",
    "Bauer", "Graf", "Zürcher", "Suter", "Gerber", "Moser", "Huber", "Steiner",
)
_SYNTH_BRANCHES: tuple[tuple[str, str], ...] = (
    ("CHZH", "GERM"),
    ("CHBE", "GERM"),
    ("CHGE", "FREN"),
    ("CHBS", "GERM"),
    ("CHSG", "GERM"),
    ("CHTI", "ITAL"),
)

CUSTOMER_SEGMENT_ACTIONS: dict[str, str] = {
    "HIGH_VALUE_HIGH_ENGAGEMENT": "VIP retention & Platinum tier perks",
    "FREQUENT_SHOPPERS": "Retail/e-com cashback & purchase protection",
    "TRAVEL_ORIENTED": "Travel lounge, insurance & zero-FX perks",
    "DINING_EVERYDAY": "Everyday supermarket & TWINT rewards",
    "DECLINING_ACTIVITY": "Proactive win-back offer before churn",
    "REVOLVER": "Repayment support & credit-risk review",
}

CUSTOMER_PAY_SEVERITY: dict[str, int] = {
    "DELINQUENT_DISTRESSED": 4,
    "CASH_GAMBLING_STRESS": 3,
    "CHRONIC_REVOLVER": 2,
    "CONVENIENCE_REVOLVER": 1,
    "TRANSACTOR": 0,
}

CUSTOMER_TRAJ_SEVERITY: dict[str, int] = {
    "EMERGING_STRESS": 3,
    "SILENT_ATTRITION": 2,
    "STABLE": 1,
    "GROWING": 0,
}

# Issue #34: Canonical card product priority order (1 = highest, 4 = lowest) from `cards.product`.
CARD_PRODUCT_PRIORITY: tuple[str, ...] = ("Diamond", "Gold", "Silver", "Classic")
CARD_PRODUCT_RANK: dict[str, int] = {
    "Diamond": 1,
    "Gold": 2,
    "Silver": 3,
    "Classic": 4,
}
# Dimensionless credit-limit utilization ratio (>= 45% of credit limit used by a full-pay transactor)
HIGH_UTIL_HEADROOM_RATIO: float = 0.45


def normalize_card_product(raw_product: Any) -> str:
    """Normalize raw `cards.product` codes to the 4 Issue #34 priority tiers (`Diamond`, `Gold`, `Silver`, `Classic`)."""
    tok = str(raw_product or "").strip().upper()
    if "DIAMOND" in tok or "PLATINUM" in tok:
        return "Diamond"
    if "GOLD" in tok:
        return "Gold"
    if "SILVER" in tok:
        return "Silver"
    return "Classic"


def next_upgrade_card_product(current_product: Any) -> str:
    """Return the next higher-priority product along `Classic -> Silver -> Gold -> Diamond`, or `''` for `Diamond`."""
    curr = normalize_card_product(current_product)
    idx = CARD_PRODUCT_PRIORITY.index(curr)
    return CARD_PRODUCT_PRIORITY[idx - 1] if idx > 0 else ""


def resolve_primary_card_product(
    cards: Sequence[Mapping[str, Any]],
    *,
    fallback: Any = "Classic",
) -> tuple[str, list[str]]:
    """Resolve `(primary_product, ordered_unique_products)` from `cards`, preferring active non-destroyed plastics."""
    if not cards:
        fb = normalize_card_product(fallback)
        return fb, [fb]

    active_prods: list[str] = []
    all_prods: list[str] = []
    for card in cards:
        raw_p = card.get("product") if "product" in card else card.get("prod", "")
        if not str(raw_p or "").strip():
            continue
        p = normalize_card_product(raw_p)
        all_prods.append(p)
        c_st = str(card.get("card_status") if "card_status" in card else card.get("status", "")).strip().upper()
        p_st = str(
            card.get("production_status_code")
            if "production_status_code" in card
            else card.get("prod_status", "")
        ).strip().upper()
        pl_st = str(
            card.get("plastic_status_code")
            if "plastic_status_code" in card
            else card.get("plastic_st", "")
        ).strip().upper()
        is_inactive = c_st == "BLOCKED" or p_st == "DEST" or pl_st == "CANI"
        if not is_inactive:
            active_prods.append(p)

    pool = active_prods if active_prods else all_prods
    if not pool:
        fb = normalize_card_product(fallback)
        return fb, [fb]

    unique_sorted = sorted(set(pool), key=lambda p: CARD_PRODUCT_RANK[p])
    return unique_sorted[0], unique_sorted


def derive_card_product_strategy(
    *,
    product: Any,
    customer_segment: str = "DINING_EVERYDAY",
    payment_class: str = "TRANSACTOR",
    spend_persona: str = "EVERYDAY_DOMESTIC",
    trajectory_class: str = "STABLE",
    utilization: float = 0.0,
    missed_or_late_rate: float = 0.0,
    fixed_payment_code: str = "FULL",
    is_closed: bool = False,
) -> dict[str, str]:
    """Derive product-aware `risk`, `opportunity`, `campaign_offer`, and `retention_upsell_strategy` (Issues #34 & #39)."""
    prod = normalize_card_product(product)
    util_pct = round(min(150.0, max(0.0, float(utilization or 0.0)) * 100.0))
    late_r = max(0.0, float(missed_or_late_rate or 0.0))
    fp = str(fixed_payment_code or "FULL").strip().upper()

    if is_closed:
        risk_txt = f"Closed Account Status ({prod} Card) — no active credit exposure"
        opp_txt = f"Opt-in {prod} Card reactivation with fee-free first-year onboarding"
        return {
            "current_product": prod,
            "upgrade_target_product": "",
            "risk_level": "watch",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": risk_txt,
            "campaign_offer": f"Reactivation Offer — Reducing the Membership Fee (First-Year Waiver) on {prod} Card",
            "retention_upsell_strategy": (
                f"Suppress {prod} tier upgrades and card limit increases while closed; "
                f"offer fee-free {prod} reactivation only on verified customer opt-in"
            ),
        }

    if payment_class in {"DELINQUENT_DISTRESSED", "CASH_GAMBLING_STRESS"} or (
        late_r > 0.0 and payment_class != "TRANSACTOR"
    ):
        risk_txt = (
            f"High Credit & Repayment Risk on {prod} Card — delinquency or cash/gambling stress ({util_pct}% limit used)"
        )
        opp_txt = f"Repayment recovery & automated direct-debit stabilization on {prod} Card"
        return {
            "current_product": prod,
            "upgrade_target_product": "",
            "risk_level": "high_risk",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": risk_txt,
            "campaign_offer": (
                f"Structured Repayment Plan & Reducing the Membership Fee on {prod} Card During Hardship Recovery"
            ),
            "retention_upsell_strategy": (
                f"Freeze {prod} tier upgrades and card limit increases; "
                f"enroll in automated direct debit and review credit limit exposure"
            ),
        }

    if (
        customer_segment == "REVOLVER"
        or payment_class in {"CHRONIC_REVOLVER", "CONVENIENCE_REVOLVER"}
        or trajectory_class == "EMERGING_STRESS"
    ):
        is_hidden = fp == "FULL" and payment_class in {
            "CHRONIC_REVOLVER",
            "CASH_GAMBLING_STRESS",
            "DELINQUENT_DISTRESSED",
        }
        risk_lvl = "high_risk" if (payment_class == "CHRONIC_REVOLVER" or is_hidden) else "watch"
        risk_txt = (
            f"Hidden Repayment Risk on {prod} Card — Full-Pay contract carrying revolving stress ({util_pct}% limit used)"
            if is_hidden
            else f"Elevated Revolving & Balance Stress Risk on {prod} Card ({util_pct}% limit used)"
        )
        opp_txt = f"Predictable installment conversion & interest-burden reduction on {prod} Card"
        offer_txt = (
            f"Fixed-Installment Balance Plan & Reducing the Membership Fee on {prod} Card"
            if prod in {"Diamond", "Gold"}
            else f"Flexible Fixed-Installment Balance Conversion Plan on {prod} Card"
        )
        return {
            "current_product": prod,
            "upgrade_target_product": "",
            "risk_level": risk_lvl,
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": risk_txt,
            "campaign_offer": offer_txt,
            "retention_upsell_strategy": (
                f"Hold {prod} tier upgrades and card limit increases until full-pay discipline stabilizes; "
                f"guide into auto-minimum direct debit"
            ),
        }

    if (
        customer_segment == "DECLINING_ACTIVITY"
        or trajectory_class == "SILENT_ATTRITION"
        or spend_persona == "LOW_ACTIVITY_DORMANT"
    ):
        risk_txt = (
            f"Elevated Churn & Attrition Risk on {prod} Card — declining spend velocity or low recent activity"
        )
        opp_txt = f"Win-back spend recovery & everyday wallet reactivation on {prod} Card"
        return {
            "current_product": prod,
            "upgrade_target_product": "",
            "risk_level": "watch",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": risk_txt,
            "campaign_offer": (
                f"Retention Win-Back — Reducing the Membership Fee & Increasing Bonus Points (2x Points for 60 Days) on {prod} Card"
            ),
            "retention_upsell_strategy": (
                f"Retain {prod} cardholder via proactive membership fee reduction and bonus points win-back before proposing tier changes"
            ),
        }

    # Healthy full-pay / active engagement (TRANSACTOR, STABLE or GROWING)
    next_tier = next_upgrade_card_product(prod)
    high_headroom_need = float(utilization or 0.0) >= HIGH_UTIL_HEADROOM_RATIO

    if not next_tier:
        # Rank #1 Diamond: never suggest a product upgrade above Diamond
        if customer_segment == "HIGH_VALUE_HIGH_ENGAGEMENT" or high_headroom_need or trajectory_class == "GROWING":
            risk_txt = (
                f"Low credit risk; premium competitor poaching or limit-ceiling friction ({util_pct}% limit used) on Diamond Card"
            )
            opp_txt = (
                f"Top-Tier Diamond Headroom & Loyalty Opportunity — strong full-pay engagement on Rank #1 Diamond Card ({util_pct}% limit used)"
            )
            return {
                "current_product": prod,
                "upgrade_target_product": "",
                "risk_level": "opportunity",
                "risk": risk_txt,
                "opportunity": opp_txt,
                "risk_or_opportunity": opp_txt,
                "campaign_offer": (
                    "Increase the Card Limit & Increasing Bonus Points (3x VIP Points Accelerator) on Diamond Card"
                ),
                "retention_upsell_strategy": (
                    "Retain Rank #1 Diamond holder by proactively increasing the card limit, accelerating bonus points, and rewarding high annual spend with membership fee loyalty credit"
                ),
            }
        perk_domain = (
            "Travel & Zero-FX Spend"
            if (customer_segment == "TRAVEL_ORIENTED" or spend_persona == "AFFLUENT_TRAVEL_FX")
            else "Everyday & Retail Purchases"
        )
        risk_txt = "Low credit risk; secondary-card wallet leakage if VIP rewards under-engaged on Diamond Card"
        opp_txt = "Top-Tier Diamond Loyalty Deepening Opportunity — expand wallet share on Rank #1 Diamond Card"
        return {
            "current_product": prod,
            "upgrade_target_product": "",
            "risk_level": "opportunity",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "campaign_offer": (
                f"Increasing Bonus Points (3x Points Booster on {perk_domain}) & Annual Membership Fee Loyalty Credit on Diamond Card"
            ),
            "retention_upsell_strategy": (
                "Deepen Diamond top-of-wallet usage by increasing bonus points multipliers and keeping proactive card limit increase headroom available"
            ),
        }

    # Eligible for tier upgrade along Classic (4) -> Silver (3) -> Gold (2) -> Diamond (1)
    if high_headroom_need:
        risk_txt = (
            f"Low credit risk; credit-limit cap friction at {util_pct}% utilization constraining {prod} Card spend"
        )
        opp_txt = (
            f"Limit Headroom & Tier Upgrade Opportunity ({prod} → {next_tier}) — disciplined full-pay usage at {util_pct}% of credit limit"
        )
        return {
            "current_product": prod,
            "upgrade_target_product": next_tier,
            "risk_level": "opportunity",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "campaign_offer": (
                f"Increase the Card Limit & Upgrade {prod} to {next_tier} Card + Increasing Bonus Points Welcome Booster"
            ),
            "retention_upsell_strategy": (
                f"Expand {prod} spending capacity by increasing the card limit and migrating up to {next_tier} (priority order: Diamond > Gold > Silver > Classic)"
            ),
        }

    if (
        customer_segment in {"HIGH_VALUE_HIGH_ENGAGEMENT", "TRAVEL_ORIENTED", "FREQUENT_SHOPPERS"}
        or spend_persona in {"AFFLUENT_TRAVEL_FX", "COMMERCIAL_BUSINESS"}
        or trajectory_class == "GROWING"
    ):
        tier_perks = (
            "Zero-FX Travel Lounge & Increasing Bonus Points (2x Miles)"
            if (customer_segment == "TRAVEL_ORIENTED" or spend_persona == "AFFLUENT_TRAVEL_FX")
            else (
                "VIP Concierge, Higher Card Limit & Increasing Bonus Points (3x Points)"
                if next_tier == "Diamond"
                else "Increasing Bonus Points (2x Retail & Online Points) + Intro Fee Discount"
            )
        )
        risk_txt = f"Low credit risk; tier-benefit gap as spend outgrows {prod} Card perks"
        opp_txt = (
            f"Card Tier Upgrade Opportunity ({prod} → {next_tier}) — strong full-pay activity outgrowing {prod} tier"
        )
        return {
            "current_product": prod,
            "upgrade_target_product": next_tier,
            "risk_level": "opportunity",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "campaign_offer": f"Upgrade {prod} to {next_tier} Card — {tier_perks}",
            "retention_upsell_strategy": (
                f"Upsell {prod} holder to {next_tier} (priority order: Diamond > Gold > Silver > Classic) with first-year membership fee reduction"
            ),
        }

    if prod == "Classic":
        risk_txt = "Low credit risk; entry-tier attrition or debit substitution without loyalty perks on Classic Card"
        opp_txt = (
            "Everyday Loyalty & Entry Upgrade Opportunity (Classic → Silver) — consistent full-pay domestic habit"
        )
        return {
            "current_product": prod,
            "upgrade_target_product": "Silver",
            "risk_level": "opportunity",
            "risk": risk_txt,
            "opportunity": opp_txt,
            "risk_or_opportunity": opp_txt,
            "campaign_offer": (
                "Upgrade Classic to Silver Card & Increasing Bonus Points (2x Everyday & TWINT Points)"
            ),
            "retention_upsell_strategy": (
                "Graduate steady Classic transactor to Silver (priority order: Diamond > Gold > Silver > Classic) with bonus points rewards"
            ),
        }

    risk_txt = f"Low credit risk; everyday wallet-share competition on {prod} Card"
    opp_txt = (
        f"Everyday Wallet-Share Opportunity on {prod} Card — steady full-pay habit with room to grow toward {next_tier}"
    )
    return {
        "current_product": prod,
        "upgrade_target_product": "",
        "risk_level": "opportunity",
        "risk": risk_txt,
        "opportunity": opp_txt,
        "risk_or_opportunity": opp_txt,
        "campaign_offer": (
            f"Increasing Bonus Points (2x Everyday & TWINT Points Booster) on {prod} Card"
        ),
        "retention_upsell_strategy": (
            f"Lock in top-of-wallet {prod} engagement by increasing bonus points and nurture spend toward a future {next_tier} upgrade"
        ),
    }


def escape_like_pattern(raw: str) -> str:
    """Escape SQL LIKE/ILIKE wildcards (`\\`, `%`, `_`) for literal substring queries."""
    return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def synthesize_customer_contact(
    *,
    customer_id: str,
    first_name: str = "",
    family_name: str = "",
    branch_code: str = "",
    language_code: str = "",
    email: str = "",
    phone: str = "",
    city: str = "",
    country_code: str = "",
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Deterministically enrich missing synthetic Swiss contact fields (`@example.ch`, `+41`, city)."""
    digest = hashlib.sha256(f"cust-synth:{customer_id}".encode()).digest()
    fn = str(first_name or "").strip()
    ln = str(family_name or "").strip()
    if not fn:
        fn = _SYNTH_SWISS_FIRST_NAMES[digest[0] % len(_SYNTH_SWISS_FIRST_NAMES)]
    if not ln:
        ln = _SYNTH_SWISS_LAST_NAMES[digest[1] % len(_SYNTH_SWISS_LAST_NAMES)]
    br_def, lang_def = _SYNTH_BRANCHES[digest[2] % len(_SYNTH_BRANCHES)]
    br = str(branch_code or "").strip() or br_def
    lang = str(language_code or "").strip() or lang_def
    resolved_city = str(city or "").strip() or BRANCH_CITY_MAP.get(br, "Zurich")
    slug_fn = re.sub(r"[^a-z0-9]+", "", fn.lower().replace("-testfn", "")) or "demo"
    slug_ln = re.sub(r"[^a-z0-9]+", "", ln.lower().replace("-testdataln", "")) or "customer"
    resolved_email = str(email or "").strip() or f"{slug_fn}.{slug_ln}.{customer_id[-4:].lower()}@example.ch"
    p1 = 10 + (digest[3] % 89)
    p2 = 10 + (digest[4] % 89)
    resolved_phone = str(phone or "").strip() or f"+41 44 000 {p1:02d} {p2:02d}"
    resolved_country = str(country_code or "").strip() or "CHE"
    return {
        "customer_id": customer_id,
        "first_name": fn,
        "family_name": ln,
        "branch_code": br,
        "language_code": lang,
        "city": resolved_city,
        "email": resolved_email,
        "phone": resolved_phone,
        "country_code": resolved_country,
        "is_synthetic": bool(is_synthetic),
    }


def validate_customer_list_args(
    *,
    segment: str | None,
    payment_class: str | None,
    spend_persona: str | None,
    trajectory_class: str | None,
    branch_code: str | None,
    query: str | None,
    sort_by: str,
    sort_dir: str,
    limit: int,
    offset: int,
) -> tuple[str | None, str | None, str | None, str | None, str | None, str, str, str, int, int]:
    """Validate and normalize `list_customers` parameters identically across stores."""
    seg = segment.strip() if isinstance(segment, str) and segment.strip() else None
    if seg is not None and seg not in ALLOWED_CUSTOMER_SEGMENTS:
        raise ValueError(f"invalid segment {seg!r}; expected {ALLOWED_CUSTOMER_SEGMENTS}")
    pay = payment_class.strip() if isinstance(payment_class, str) and payment_class.strip() else None
    if pay is not None and pay not in ALLOWED_PAYMENT_CLASSES:
        raise ValueError(f"invalid payment_class {pay!r}; expected {ALLOWED_PAYMENT_CLASSES}")
    sp = spend_persona.strip() if isinstance(spend_persona, str) and spend_persona.strip() else None
    if sp is not None and sp not in ALLOWED_SPEND_PERSONAS:
        raise ValueError(f"invalid spend_persona {sp!r}; expected {ALLOWED_SPEND_PERSONAS}")
    tr = trajectory_class.strip() if isinstance(trajectory_class, str) and trajectory_class.strip() else None
    if tr is not None and tr not in ALLOWED_TRAJECTORY_CLASSES:
        raise ValueError(f"invalid trajectory_class {tr!r}; expected {ALLOWED_TRAJECTORY_CLASSES}")
    br = branch_code.strip().upper() if isinstance(branch_code, str) and branch_code.strip() else None
    if br is not None and not re.fullmatch(r"^[A-Z0-9_-]{2,16}$", br):
        raise ValueError(f"invalid branch_code {br!r}")
    q = query.strip() if isinstance(query, str) else ""
    if len(q) > MAX_CUSTOMER_QUERY_LEN:
        raise ValueError(f"query length exceeds {MAX_CUSTOMER_QUERY_LEN} characters")
    sb = str(sort_by or "spend").strip().lower()
    if sb not in ALLOWED_CUSTOMER_SORTS:
        raise ValueError(f"invalid sort_by {sort_by!r}; expected {ALLOWED_CUSTOMER_SORTS}")
    sd = str(sort_dir or "desc").strip().lower()
    if sd not in {"asc", "desc"}:
        raise ValueError(f"invalid sort_dir {sort_dir!r}; expected ('asc', 'desc')")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_CUSTOMER_LIST_LIMIT:
        raise ValueError(f"limit must be an integer in [1, {MAX_CUSTOMER_LIST_LIMIT}], got {limit!r}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset must be an integer >= 0, got {offset!r}")
    return seg, pay, sp, tr, br, q, sb, sd, limit, offset


def build_customer_record_from_row(raw: dict[str, Any]) -> CustomerRecord:
    """Normalize a raw DB/memory `customers` row into a validated `CustomerRecord`."""
    cid = str(raw.get("customer_id") or "").strip()
    synth = synthesize_customer_contact(
        customer_id=cid,
        first_name=str(raw.get("first_name") or ""),
        family_name=str(raw.get("family_name") or ""),
        branch_code=str(raw.get("branch_code") or ""),
        language_code=str(raw.get("language_code") or ""),
        email=str(raw.get("email") or ""),
        phone=str(raw.get("phone") or ""),
        city=str(raw.get("city") or ""),
        country_code=str(raw.get("country_code") or ""),
        is_synthetic=bool(raw.get("is_synthetic", True)),
    )
    return CustomerRecord(
        customer_id=cid,
        first_name=synth["first_name"],
        family_name=synth["family_name"],
        birth_date=str(raw.get("birth_date") or ""),
        language_code=synth["language_code"],
        gender_code=str(raw.get("gender_code") or ""),
        branch_code=synth["branch_code"],
        main_contact_id=str(raw.get("main_contact_id") or ""),
        email=synth["email"],
        phone=synth["phone"],
        city=synth["city"],
        country_code=synth["country_code"],
        is_synthetic=synth["is_synthetic"],
    )


def build_customer_account_record(
    acct: dict[str, Any],
    state: dict[str, Any] | None,
    cards_for_acct: Sequence[dict[str, Any]],
) -> CustomerAccountRecord:
    """Merge canonical `accounts` metadata, `cards` summary, and `account_live_state`."""
    st = state or {}
    seg = str(st.get("customer_segment") or st.get("current_segment") or "")
    if seg not in ALLOWED_CUSTOMER_SEGMENTS:
        seg = "DINING_EVERYDAY"
    pay = str(st.get("payment_class") or "")
    if pay not in ALLOWED_PAYMENT_CLASSES:
        pay = "TRANSACTOR"
    sp = str(st.get("spend_persona") or "")
    if sp not in ALLOWED_SPEND_PERSONAS:
        sp = "EVERYDAY_DOMESTIC"
    tr = str(st.get("trajectory_class") or "")
    if tr not in ALLOWED_TRAJECTORY_CLASSES:
        tr = "STABLE"
    primary_prod, _ = resolve_primary_card_product(
        cards_for_acct,
        fallback=acct.get("primary_product") or "CLASSIC",
    )
    has_virt = any(
        str(c.get("is_virtual") or "").strip().lower() in {"1", "true", "t", "yes"}
        for c in cards_for_acct
    )
    n_cards = len(cards_for_acct) if cards_for_acct else int(acct.get("number_active_cards") or 1)
    lim_chf = float(acct.get("credit_limit_chf") if "credit_limit_chf" in acct else (acct.get("credit_limit_amt") or 0.0))
    if "current_balance_chf" in acct:
        bal_chf = float(acct.get("current_balance_chf") or 0.0)
    else:
        bal_chf = round(float(acct.get("current_balance_amt") or 0.0) / 100.0, 2)
    cyc_spend = max(0.0, float(st.get("cycle_spend_chf") or 0.0))
    fp_code = str(acct.get("fixed_payment_code") or "FULL")
    man_st = str(acct.get("manual_status_code") or "").strip().upper()
    util_est = max(0.0, bal_chf / lim_chf) if lim_chf > 0 else 0.0
    strat = derive_card_product_strategy(
        product=primary_prod,
        customer_segment=seg,
        payment_class=pay,
        spend_persona=sp,
        trajectory_class=tr,
        utilization=util_est,
        fixed_payment_code=fp_code,
        is_closed=(man_st == "CLOS"),
    )
    rec_act = str(st.get("recommended_action") or strat["campaign_offer"] or CUSTOMER_SEGMENT_ACTIONS.get(seg, ""))
    drvs = str(st.get("top_drivers") or "")
    upd_ms = max(0, int(st.get("updated_ts_ms") or st.get("last_ts_ms") or 0))
    return CustomerAccountRecord(
        account_id=str(acct["account_id"]),
        customer_id=str(acct["customer_id"]),
        account_type_code=str(acct.get("account_type_code") or "0001"),
        credit_limit_chf=max(0.0, round(lim_chf, 2)),
        current_balance_chf=round(bal_chf, 2),
        fixed_payment_code=fp_code,
        segment_code=str(acct.get("segment_code") or "PRIVATE"),
        open_date=str(acct.get("open_date") or ""),
        auto_status_code=str(acct.get("auto_status_code") or ""),
        primary_product=primary_prod,
        number_active_cards=max(0, n_cards),
        has_virtual_card=has_virt,
        customer_segment=seg,
        payment_class=pay,
        spend_persona=sp,
        trajectory_class=tr,
        cycle_spend_chf=round(cyc_spend, 2),
        recommended_action=rec_act,
        top_drivers=drvs,
        updated_ts_ms=upd_ms,
        upgrade_target_product=strat["upgrade_target_product"],
        risk=strat["risk"],
        opportunity=strat["opportunity"],
        risk_or_opportunity=strat["risk_or_opportunity"],
        campaign_offer=strat["campaign_offer"],
        retention_upsell_strategy=strat["retention_upsell_strategy"],
    )


def assemble_customer_list_and_counts(
    *,
    customers_by_id: dict[str, CustomerRecord],
    accounts_by_cid: dict[str, list[CustomerAccountRecord]],
    segment: str | None,
    payment_class: str | None,
    spend_persona: str | None,
    trajectory_class: str | None,
    branch_code: str | None,
    query: str,
    sort_by: str,
    sort_dir: str,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    """Shared filtering, segment-count aggregation, sorting & pagination for `list_customers`."""
    seg_counts: dict[str, int] = {s: 0 for s in ALLOWED_CUSTOMER_SEGMENTS}
    entries: list[tuple[CustomerSegmentView, set[str], set[str], set[str], set[str], list[str]]] = []
    q_low = query.lower()

    for cid in sorted(customers_by_id):
        crec = customers_by_id[cid]
        accts = accounts_by_cid.get(cid, [])
        if not accts:
            continue
        ranked = sorted(
            accts,
            key=lambda a: (
                CUSTOMER_PAY_SEVERITY.get(a.payment_class, 0) * 10
                + CUSTOMER_TRAJ_SEVERITY.get(a.trajectory_class, 0),
                a.cycle_spend_chf,
                a.credit_limit_chf,
            ),
            reverse=True,
        )
        lead = ranked[0]
        segs_set = {a.customer_segment for a in accts}
        pays_set = {a.payment_class for a in accts}
        sps_set = {a.spend_persona for a in accts}
        trs_set = {a.trajectory_class for a in accts}
        for s_item in segs_set:
            if s_item in seg_counts:
                seg_counts[s_item] += 1

        cust_primary_prod, _ = resolve_primary_card_product(
            [{"product": a.primary_product} for a in accts],
            fallback=lead.primary_product,
        )
        tot_lim = round(sum(a.credit_limit_chf for a in accts), 2)
        tot_bal = round(sum(a.current_balance_chf for a in accts), 2)
        tot_cyc = round(sum(a.cycle_spend_chf for a in accts), 2)
        cust_util = max(0.0, tot_bal / tot_lim) if tot_lim > 0 else 0.0
        cust_strat = derive_card_product_strategy(
            product=cust_primary_prod,
            customer_segment=lead.customer_segment,
            payment_class=lead.payment_class,
            spend_persona=lead.spend_persona,
            trajectory_class=lead.trajectory_class,
            utilization=cust_util,
            fixed_payment_code=lead.fixed_payment_code,
        )
        full_name = f"{crec.first_name} {crec.family_name}".strip()
        view = CustomerSegmentView(
            customer_id=cid,
            first_name=crec.first_name,
            family_name=crec.family_name,
            full_name=full_name,
            branch_code=crec.branch_code,
            language_code=crec.language_code,
            city=crec.city,
            email=crec.email,
            is_synthetic=crec.is_synthetic,
            primary_account_id=lead.account_id,
            account_count=len(accts),
            card_count=sum(a.number_active_cards for a in accts),
            customer_segment=lead.customer_segment,
            payment_class=lead.payment_class,
            spend_persona=lead.spend_persona,
            trajectory_class=lead.trajectory_class,
            total_credit_limit_chf=tot_lim,
            total_balance_chf=tot_bal,
            cycle_spend_chf=tot_cyc,
            recommended_action=lead.recommended_action,
            top_drivers=lead.top_drivers,
            updated_ts_ms=max((a.updated_ts_ms for a in accts), default=0),
            primary_product=cust_primary_prod,
            upgrade_target_product=cust_strat["upgrade_target_product"],
            risk=cust_strat["risk"],
            opportunity=cust_strat["opportunity"],
            risk_or_opportunity=cust_strat["risk_or_opportunity"],
            campaign_offer=cust_strat["campaign_offer"],
            retention_upsell_strategy=cust_strat["retention_upsell_strategy"],
        )
        entries.append((view, segs_set, pays_set, sps_set, trs_set, [a.account_id for a in accts]))

    filtered: list[CustomerSegmentView] = []
    for view, segs_set, pays_set, sps_set, trs_set, aid_list in entries:
        if segment is not None and segment not in segs_set:
            continue
        if payment_class is not None and payment_class not in pays_set:
            continue
        if spend_persona is not None and spend_persona not in sps_set:
            continue
        if trajectory_class is not None and trajectory_class not in trs_set:
            continue
        if branch_code is not None and view.branch_code.upper() != branch_code:
            continue
        if q_low:
            hay = " ".join(
                [
                    view.customer_id,
                    view.first_name,
                    view.family_name,
                    view.full_name,
                    view.branch_code,
                    view.city,
                    view.email,
                    *aid_list,
                ]
            ).lower()
            if q_low not in hay:
                continue
        filtered.append(view)

    rev = sort_dir == "desc"
    if sort_by == "name":
        filtered.sort(key=lambda v: (v.family_name.lower(), v.first_name.lower(), v.customer_id), reverse=rev)
    elif sort_by == "limit":
        filtered.sort(key=lambda v: (v.total_credit_limit_chf, v.cycle_spend_chf, v.customer_id), reverse=rev)
    elif sort_by == "updated":
        filtered.sort(key=lambda v: (v.updated_ts_ms, v.cycle_spend_chf, v.customer_id), reverse=rev)
    elif sort_by == "risk":
        filtered.sort(
            key=lambda v: (
                CUSTOMER_PAY_SEVERITY.get(v.payment_class, 0) * 10
                + CUSTOMER_TRAJ_SEVERITY.get(v.trajectory_class, 0),
                v.cycle_spend_chf,
                v.customer_id,
            ),
            reverse=rev,
        )
    else:
        filtered.sort(key=lambda v: (v.cycle_spend_chf, v.total_credit_limit_chf, v.customer_id), reverse=rev)

    page = filtered[offset : offset + limit]
    return {
        "customers": [v.to_dict() for v in page],
        "total": len(filtered),
        "limit": limit,
        "offset": offset,
        "segment_counts": seg_counts,
    }


def assemble_customer_detail_dict(
    *,
    customer: CustomerRecord,
    accounts: Sequence[CustomerAccountRecord],
    cards: Sequence[dict[str, Any]],
    recent_transactions: Sequence[dict[str, Any]],
    recent_alerts: Sequence[dict[str, Any]],
    focus_account_id: str = "",
    server_ts_ms: int = 0,
) -> dict[str, Any]:
    """Assemble validated `CustomerDetailResponse` dict from store components."""
    if accounts:
        ranked = sorted(
            accounts,
            key=lambda a: (
                CUSTOMER_PAY_SEVERITY.get(a.payment_class, 0) * 10
                + CUSTOMER_TRAJ_SEVERITY.get(a.trajectory_class, 0),
                a.cycle_spend_chf,
                a.credit_limit_chf,
            ),
            reverse=True,
        )
        lead = ranked[0]
        p_seg = lead.customer_segment
        p_pay = lead.payment_class
        p_sp = lead.spend_persona
        p_tr = lead.trajectory_class
        rec_act = lead.recommended_action
        drvs = lead.top_drivers
        cust_prod, _ = resolve_primary_card_product(
            cards if cards else [{"product": a.primary_product} for a in accounts],
            fallback=lead.primary_product,
        )
        tot_lim = sum(a.credit_limit_chf for a in accounts)
        tot_bal = sum(a.current_balance_chf for a in accounts)
        cust_util = max(0.0, tot_bal / tot_lim) if tot_lim > 0 else 0.0
        cust_fp = lead.fixed_payment_code
    else:
        p_seg = "DINING_EVERYDAY"
        p_pay = "TRANSACTOR"
        p_sp = "EVERYDAY_DOMESTIC"
        p_tr = "STABLE"
        rec_act = CUSTOMER_SEGMENT_ACTIONS[p_seg]
        drvs = ""
        cust_prod, _ = resolve_primary_card_product(cards, fallback="CLASSIC")
        cust_util = 0.0
        cust_fp = "FULL"
    cust_strat = derive_card_product_strategy(
        product=cust_prod,
        customer_segment=p_seg,
        payment_class=p_pay,
        spend_persona=p_sp,
        trajectory_class=p_tr,
        utilization=cust_util,
        fixed_payment_code=cust_fp,
    )
    resp = CustomerDetailResponse(
        customer=customer,
        primary_segment=p_seg,
        payment_class=p_pay,
        spend_persona=p_sp,
        trajectory_class=p_tr,
        recommended_action=rec_act,
        top_drivers=drvs,
        accounts=tuple(accounts),
        cards=tuple(cards),
        recent_transactions=tuple(recent_transactions),
        recent_alerts=tuple(recent_alerts),
        focus_account_id=focus_account_id,
        server_ts_ms=max(0, int(server_ts_ms)),
        primary_product=cust_prod,
        upgrade_target_product=cust_strat["upgrade_target_product"],
        risk=cust_strat["risk"],
        opportunity=cust_strat["opportunity"],
        risk_or_opportunity=cust_strat["risk_or_opportunity"],
        campaign_offer=cust_strat["campaign_offer"],
        retention_upsell_strategy=cust_strat["retention_upsell_strategy"],
    )
    return resp.to_dict()


@runtime_checkable
class EventStore(Protocol):
    def init_schema(self) -> None: ...
    def ingest_batch(self, events: Sequence[TxnEvent], notify: bool = True) -> IngestResult: ...
    def query_series(
        self,
        from_ms: int,
        to_ms: int,
        resolution: str,
        dim_key: str = "ALL",
        max_points: int = 500,
    ) -> SeriesResponse: ...
    def fetch_events_after(self, seq_id: int, limit: int = 2000) -> list[tuple[int, TxnEvent]]: ...
    def fetch_events_window(
        self, from_ms: int, to_ms: int, limit: int = 50000
    ) -> list[TxnEvent]: ...
    def current_watermark(self) -> int: ...
    def save_snapshot(self, snapshot: PortfolioSnapshotEvent) -> None: ...
    def latest_snapshot(self) -> PortfolioSnapshotEvent | None: ...
    def save_alerts(self, alerts: Sequence[AlertCaseEvent]) -> int: ...
    def recent_alerts(self, limit: int = 50) -> list[AlertCaseEvent]: ...
    def save_bpmn_event(self, event: BpmnStateEvent) -> None: ...
    def recent_bpmn_events(self, limit: int = 50) -> list[BpmnStateEvent]: ...
    def save_fraud_surge(self, event: FraudSurgeEvent) -> None: ...
    def latest_fraud_surge(self) -> FraudSurgeEvent | None: ...
    def recent_events(self, limit: int) -> list[tuple[int, TxnEvent]]: ...
    def recent_fraud_events(self, limit: int = 50) -> list[tuple[int, TxnEvent]]: ...
    def upsert_account_states(self, states: Sequence[dict[str, Any]]) -> None: ...
    def list_account_states(self, limit: int = 500) -> list[dict[str, Any]]: ...
    def upsert_customers(
        self,
        customers: Sequence[dict[str, Any]],
        accounts: Sequence[dict[str, Any]] = (),
    ) -> dict[str, int]: ...
    def ensure_live_accounts_registered(self, account_ids: Sequence[str]) -> int: ...
    def list_customers(
        self,
        *,
        segment: str | None = None,
        payment_class: str | None = None,
        spend_persona: str | None = None,
        trajectory_class: str | None = None,
        branch_code: str | None = None,
        query: str | None = None,
        sort_by: str = "spend",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]: ...
    def get_customer(
        self,
        customer_id: str,
        *,
        txn_limit: int = 25,
        alert_limit: int = 20,
    ) -> dict[str, Any] | None: ...
    def get_customer_by_account(
        self,
        account_id: str,
        *,
        txn_limit: int = 25,
        alert_limit: int = 20,
    ) -> dict[str, Any] | None: ...
    def import_dataset_zip(self, source: str | Path) -> dict[str, int]: ...
    def backfill_wallet_ids(
        self, *, token_rate: float = DEFAULT_WALLET_TOKEN_RATE, seed: int = 2026
    ) -> int: ...
    def list_cleared_transactions(
        self,
        *,
        account_id: str | None = None,
        txn_type_code: str | None = None,
        wallet_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]: ...
    def fetch_canonical_accounts(self, limit: int = 500) -> list[dict[str, Any]]: ...
    def fetch_merchant_categories(self) -> dict[str, dict[str, str]]: ...
    def canonical_dataset_summary(self) -> dict[str, Any]: ...
    def save_authorized_transactions(self, txns: Sequence[dict[str, Any]]) -> int: ...
    def list_authorized_transactions(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]: ...
    def run_clearing_batch(
        self,
        *,
        batch_id: str,
        clearing_date: str,
        file_name: str,
        clearing_records: Sequence[dict[str, Any]],
        now_ms: int,
    ) -> dict[str, Any]: ...
    def clearing_summary(self, *, limit: int = 10) -> dict[str, Any]: ...
    def next_clearing_sequence(self, clearing_date: str) -> int: ...
    def get_user_profile(self, username: str) -> dict[str, Any] | None: ...
    def upsert_user_profile(self, profile: dict[str, Any]) -> dict[str, Any]: ...
    def prune_retention(self, now_ms: int) -> dict[str, int]: ...
    def health_check(self) -> bool: ...
    def notify_channel(
        self, payload: dict[str, Any], channel: str = "hackathon_events"
    ) -> None: ...
    def listen_channel(
        self, channel: str = "hackathon_events"
    ) -> AsyncIterator[dict[str, Any]]: ...
    def close(self) -> None: ...
