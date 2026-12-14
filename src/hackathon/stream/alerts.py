"""State-transition and portfolio drift-spike alert detector with cooldown deduplication."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence

import numpy as np

from hackathon.live_contracts import (
    AlertCaseEvent,
    FraudSurgeEvent,
    PortfolioSnapshotEvent,
)
from hackathon.store.protocol import EventStore
from hackathon.stream.fraud import FraudBatchResult
from hackathon.stream.scorer import STRESS_PAYMENT_CLASSES, SlowRefitResult

# Documented operational fallback (SPEC.md [STREAM-1]) when < 3 baseline JSD windows exist.
DEFAULT_JSD_THRESHOLD: float = 0.05
_JSD_STD_FLOOR: float = 0.01
_PORTFOLIO_ACCOUNT_ID: str = "PORTFOLIO"
_SURGE_STATE_RANK: dict[str, int] = {"NORMAL": 0, "ELEVATED": 1, "SURGE": 2}


def derive_jsd_threshold(baseline_jsd_samples: Sequence[float] | None = None) -> float:
    """Derive DRIFT_SPIKE JSD cutoff from baseline dispersion (median + 3 * max(1.4826*MAD, floor)).

    Falls back to `DEFAULT_JSD_THRESHOLD` (0.05) when fewer than 3 valid baseline samples exist.
    """
    if baseline_jsd_samples is None:
        return DEFAULT_JSD_THRESHOLD

    clean = [
        float(v)
        for v in baseline_jsd_samples
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and 0.0 <= float(v) <= 1.0
    ]
    if len(clean) < 3:
        return DEFAULT_JSD_THRESHOLD

    arr = np.asarray(clean, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    robust_sd = 1.4826 * mad
    std_floor = max(float(np.std(arr)), _JSD_STD_FLOOR)
    derived = med + 3.0 * max(robust_sd, std_floor)
    return float(min(0.95, max(_JSD_STD_FLOOR, derived)))


def _severity_and_action(
    alert_type: str,
    *,
    payment_class: str | None = None,
    jsd_val: float = 0.0,
    jsd_threshold: float = DEFAULT_JSD_THRESHOLD,
) -> tuple[str, str]:
    if alert_type == "HIDDEN_RISK":
        sev = "CRITICAL" if payment_class == "DELINQUENT_DISTRESSED" else "HIGH"
        return sev, "Escalate to credit risk officer for full-pay contract review"
    if alert_type == "REVOLVER":
        sev = (
            "HIGH"
            if payment_class in {"DELINQUENT_DISTRESSED", "CASH_GAMBLING_STRESS"}
            else "MEDIUM"
        )
        return sev, "Review revolving balance and offer structured repayment plan"
    if alert_type == "EMERGING_STRESS":
        sev = "HIGH" if payment_class in STRESS_PAYMENT_CLASSES else "MEDIUM"
        return sev, "Initiate early-intervention credit outreach and limit watch"
    if alert_type == "SILENT_ATTRITION":
        return "MEDIUM", "Trigger retention engagement campaign for declining spend"
    if alert_type == "FRAUD_SIGNATURE":
        return "HIGH", "Card Block & Fraud Ops Verification"
    if alert_type == "FRAUD_SURGE":
        return "CRITICAL", "Activate Fraud War Room & Portfolio Rule Tightening"
    # DRIFT_SPIKE
    sev = "CRITICAL" if jsd_val >= 2.0 * jsd_threshold else "HIGH"
    return sev, "Trigger portfolio drift triage and model recalibration review"


class AlertDetector:
    """Emit AlertCaseEvent strictly on risk-state transitions or JSD drift-spike crossings.

    Enforces `(account_id, alert_type, cooldown_s)` deduplication so unchanged or flapping
    accounts do not flood alerts or downstream BPMN runs.
    """

    def __init__(
        self,
        *,
        cooldown_s: float = 300.0,
        jsd_threshold: float | None = None,
        baseline_jsd_samples: Sequence[float] | None = None,
    ) -> None:
        if cooldown_s < 0.0 or not math.isfinite(cooldown_s):
            raise ValueError(f"cooldown_s must be finite and >= 0, got {cooldown_s!r}")
        if jsd_threshold is not None:
            if (
                isinstance(jsd_threshold, bool)
                or not isinstance(jsd_threshold, (int, float))
                or not math.isfinite(jsd_threshold)
                or not (0.0 < float(jsd_threshold) <= 1.0)
            ):
                raise ValueError(f"jsd_threshold must be in (0.0, 1.0], got {jsd_threshold!r}")
            resolved_thr = float(jsd_threshold)
        else:
            resolved_thr = derive_jsd_threshold(baseline_jsd_samples)

        self._cooldown_ms = int(cooldown_s * 1000)
        self._jsd_threshold = resolved_thr
        self._lock = threading.RLock()
        self._active_states: set[tuple[str, str]] = set()
        self._last_emitted_ms: dict[tuple[str, str], int] = {}
        self._last_surge_state: str = "NORMAL"
        self._case_seq = 0

    @property
    def jsd_threshold(self) -> float:
        return self._jsd_threshold

    def update_jsd_threshold(self, baseline_jsd_samples: Sequence[float]) -> float:
        """Re-derive JSD drift threshold from updated baseline window samples."""
        with self._lock:
            self._jsd_threshold = derive_jsd_threshold(baseline_jsd_samples)
            return self._jsd_threshold

    def _apply_state(
        self,
        *,
        account_id: str,
        alert_type: str,
        is_active: bool,
        ts_ms: int,
        severity: str,
        recommended_action: str,
        drivers: list[str],
    ) -> AlertCaseEvent | None:
        key = (account_id, alert_type)
        with self._lock:
            if not is_active:
                self._active_states.discard(key)
                return None

            if key in self._active_states:
                return None

            last_ms = self._last_emitted_ms.get(key)
            if last_ms is not None and (ts_ms - last_ms) < self._cooldown_ms:
                self._active_states.add(key)
                return None

            self._active_states.add(key)
            self._last_emitted_ms[key] = ts_ms
            self._case_seq += 1
            case_id = f"case-{ts_ms}-{self._case_seq:04d}"

        return AlertCaseEvent(
            case_id=case_id,
            ts_ms=ts_ms,
            account_id=account_id,
            alert_type=alert_type,
            severity=severity,
            recommended_action=recommended_action,
            drivers=drivers,
        )

    def evaluate_account(
        self,
        account_id: str,
        *,
        ts_ms: int,
        customer_segment: str | None = None,
        payment_class: str | None = None,
        trajectory_class: str | None = None,
        fixed_payment_code: str = "FULL",
        had_low_risk_prior: bool = False,
        drivers: Sequence[str] = (),
    ) -> list[AlertCaseEvent]:
        """Evaluate account state and emit alerts strictly on newly entered alert states."""
        fp_norm = fixed_payment_code.strip().upper() or "FULL"
        is_stressed_pay = payment_class in STRESS_PAYMENT_CLASSES

        conditions: tuple[tuple[str, bool], ...] = (
            ("HIDDEN_RISK", is_stressed_pay and (fp_norm == "FULL" or had_low_risk_prior)),
            (
                "REVOLVER",
                (customer_segment == "REVOLVER")
                or (customer_segment is None and is_stressed_pay),
            ),
            ("EMERGING_STRESS", trajectory_class == "EMERGING_STRESS"),
            ("SILENT_ATTRITION", trajectory_class == "SILENT_ATTRITION"),
        )

        clean_drivers = [d.strip() for d in drivers if isinstance(d, str) and d.strip()]
        emitted: list[AlertCaseEvent] = []
        for alert_type, is_active in conditions:
            sev, action = _severity_and_action(alert_type, payment_class=payment_class)
            alert_drivers = clean_drivers or [
                f"payment_class={payment_class or 'UNKNOWN'}",
                f"trajectory_class={trajectory_class or 'UNKNOWN'}",
                f"fixed_payment_code={fp_norm}",
            ]
            ev = self._apply_state(
                account_id=account_id,
                alert_type=alert_type,
                is_active=is_active,
                ts_ms=ts_ms,
                severity=sev,
                recommended_action=action,
                drivers=alert_drivers,
            )
            if ev is not None:
                emitted.append(ev)
        return emitted

    def evaluate_snapshot(self, snapshot: PortfolioSnapshotEvent) -> AlertCaseEvent | None:
        """Emit a portfolio DRIFT_SPIKE alert when snapshot JSD crosses above derived threshold."""
        is_spike = snapshot.jsd_vs_baseline > self._jsd_threshold
        sev, action = _severity_and_action(
            "DRIFT_SPIKE",
            jsd_val=snapshot.jsd_vs_baseline,
            jsd_threshold=self._jsd_threshold,
        )
        drivers = [
            f"jsd_vs_baseline={snapshot.jsd_vs_baseline:.4f}>{self._jsd_threshold:.4f}",
            f"scenario={snapshot.scenario}",
            f"window_txns={snapshot.window_txns}",
        ]
        return self._apply_state(
            account_id=_PORTFOLIO_ACCOUNT_ID,
            alert_type="DRIFT_SPIKE",
            is_active=is_spike,
            ts_ms=snapshot.ts_ms,
            severity=sev,
            recommended_action=action,
            drivers=drivers,
        )

    def evaluate_refit(
        self,
        result: SlowRefitResult,
        *,
        store: EventStore | None = None,
    ) -> list[AlertCaseEvent]:
        """Evaluate all refitted accounts and portfolio drift from a SlowRefitResult."""
        emitted: list[AlertCaseEvent] = []
        ts_ms = result.snapshot.ts_ms

        for aid, st in result.account_states.items():
            raw_drv = str(st.get("top_drivers", ""))
            drv_list = [p.strip() for p in raw_drv.split("·") if p.strip()]
            emitted.extend(
                self.evaluate_account(
                    aid,
                    ts_ms=ts_ms,
                    customer_segment=st.get("customer_segment"),
                    payment_class=st.get("payment_class"),
                    trajectory_class=st.get("trajectory_class"),
                    fixed_payment_code=str(st.get("fixed_payment_code", "FULL")),
                    had_low_risk_prior=bool(st.get("had_low_risk_prior", False)),
                    drivers=drv_list,
                )
            )

        drift_alert = self.evaluate_snapshot(result.snapshot)
        if drift_alert is not None:
            emitted.append(drift_alert)

        if store is not None and emitted:
            store.save_alerts(emitted)
        return emitted

    def evaluate_fraud(
        self,
        batch_result: FraudBatchResult | None = None,
        surge_event: FraudSurgeEvent | None = None,
        now_ms: int | None = None,
        *,
        store: EventStore | None = None,
    ) -> list[AlertCaseEvent]:
        """Emit cooldown-deduped FRAUD_SIGNATURE and transition-only FRAUD_SURGE alerts."""
        if now_ms is not None:
            eff_now_ms = int(now_ms)
        elif surge_event is not None:
            eff_now_ms = surge_event.ts_ms
        elif batch_result is not None and batch_result.detections:
            eff_now_ms = max(d.ts_ms for d in batch_result.detections)
        else:
            eff_now_ms = int(time.time() * 1000)

        emitted: list[AlertCaseEvent] = []

        if batch_result is not None:
            for det in batch_result.detections:
                dedup_key = (det.account_id, f"FRAUD_SIGNATURE:{det.primary_signature}")
                with self._lock:
                    last_ms = self._last_emitted_ms.get(dedup_key)
                    if last_ms is not None and (eff_now_ms - last_ms) < self._cooldown_ms:
                        continue
                    self._last_emitted_ms[dedup_key] = eff_now_ms
                    self._case_seq += 1
                    case_id = f"case-{eff_now_ms}-{self._case_seq:04d}"

                sev = "CRITICAL" if (det.fraud_score >= 0.85 or len(det.signatures) >= 2) else "HIGH"
                drivers = (
                    list(det.drivers)
                    if det.drivers
                    else [
                        f"primary_signature={det.primary_signature}",
                        f"fraud_score={det.fraud_score:.3f}",
                    ]
                )
                emitted.append(
                    AlertCaseEvent(
                        case_id=case_id,
                        ts_ms=eff_now_ms,
                        account_id=det.account_id,
                        alert_type="FRAUD_SIGNATURE",
                        severity=sev,
                        recommended_action="Card Block & Fraud Ops Verification",
                        drivers=drivers,
                    )
                )

        if surge_event is not None:
            emit_surge_case_id: str | None = None
            curr_state = surge_event.state
            with self._lock:
                prev_state = self._last_surge_state
                self._last_surge_state = curr_state
                if (
                    curr_state in {"ELEVATED", "SURGE"}
                    and _SURGE_STATE_RANK[curr_state] > _SURGE_STATE_RANK[prev_state]
                ):
                    surge_key = (_PORTFOLIO_ACCOUNT_ID, f"FRAUD_SURGE:{curr_state}")
                    last_ms = self._last_emitted_ms.get(surge_key)
                    if last_ms is None or (eff_now_ms - last_ms) >= self._cooldown_ms:
                        self._last_emitted_ms[surge_key] = eff_now_ms
                        self._case_seq += 1
                        emit_surge_case_id = f"case-{eff_now_ms}-{self._case_seq:04d}"

            if emit_surge_case_id is not None:
                sev = "CRITICAL" if curr_state == "SURGE" else "HIGH"
                surge_drivers = [
                    f"state={curr_state}",
                    f"rate={surge_event.current_fraud_rate:.4f} ({surge_event.rate_ratio:.1f}x baseline)",
                    f"ewma={surge_event.ewma_rate:.4f} (ucl_crit={surge_event.ucl_crit:.4f})",
                    f"cusum={surge_event.cusum_stat:.4f}/{surge_event.cusum_threshold:.4f}",
                    f"dominant={surge_event.dominant_signature or 'NONE'}",
                ]
                emitted.append(
                    AlertCaseEvent(
                        case_id=emit_surge_case_id,
                        ts_ms=eff_now_ms,
                        account_id=_PORTFOLIO_ACCOUNT_ID,
                        alert_type="FRAUD_SURGE",
                        severity=sev,
                        recommended_action="Activate Fraud War Room & Portfolio Rule Tightening",
                        drivers=surge_drivers,
                    )
                )

        if store is not None and emitted:
            store.save_alerts(emitted)
        return emitted
