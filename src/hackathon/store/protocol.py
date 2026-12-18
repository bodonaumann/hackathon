"""Repository protocol and shared additive-rollup helpers for EventStore."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from hackathon.live_contracts import (
    ALLOWED_CHANNELS,
    ALLOWED_RESOLUTIONS,
    BUCKET_MS_MAP,
    MAX_SERIES_POINTS,
    AlertCaseEvent,
    BpmnStateEvent,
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
    def recent_fraud_events(self, limit: int = 50) -> list[tuple[int, TxnEvent]]: ...
    def upsert_account_states(self, states: Sequence[dict[str, Any]]) -> None: ...
    def list_account_states(self, limit: int = 500) -> list[dict[str, Any]]: ...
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
