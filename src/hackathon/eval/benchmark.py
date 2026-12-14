"""Blind multi-world evaluation harness (5 shift worlds + invariance + bootstrap stability)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)

from hackathon.contract.loader import DatasetBundle, load_dataset
from hackathon.model.classifier import CustomerClassifier
from hackathon.synth.generate import generate_dataset

BENCHMARK_SCENARIOS: tuple[str, ...] = (
    "baseline",
    "recession-stress",
    "affluent-fx-skew",
    "prod-dirty-noise",
    "abrupt-drift",
)


@dataclass(frozen=True)
class WorldMetrics:
    scenario: str
    n_accounts: int
    payment_macro_f1: float
    payment_ari: float
    spend_ari: float
    spend_nmi: float
    spend_macro_f1: float
    trajectory_macro_f1: float
    attrition_recall: float
    attrition_precision: float
    emerging_stress_recall: float
    emerging_stress_precision: float
    segment_macro_f1: float = 0.0
    segment_ari: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    worlds: tuple[WorldMetrics, ...]
    noise_invariance_pay: float
    noise_invariance_spend: float
    noise_invariance_traj: float
    noise_invariance_segment: float
    scale_invariance_pay: float
    scale_invariance_spend: float
    scale_invariance_traj: float
    scale_invariance_segment: float
    static_leakage_agreement: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "worlds": [w.to_dict() for w in self.worlds],
            "noise_invariance_pay": self.noise_invariance_pay,
            "noise_invariance_spend": self.noise_invariance_spend,
            "noise_invariance_traj": self.noise_invariance_traj,
            "noise_invariance_segment": self.noise_invariance_segment,
            "scale_invariance_pay": self.scale_invariance_pay,
            "scale_invariance_spend": self.scale_invariance_spend,
            "scale_invariance_traj": self.scale_invariance_traj,
            "scale_invariance_segment": self.scale_invariance_segment,
            "static_leakage_agreement": self.static_leakage_agreement,
        }


def _scale_dataset(src_dir: Path, dst_dir: Path, factor: float) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for csv_p in src_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name == "accounts.csv":
            for col in (
                "credit_limit_amt",
                "cash_limit_amt",
                "current_balance_amt",
                "highest_payment_amt",
            ):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        elif csv_p.name == "cards.csv":
            for col in (
                "spending_limit_amt",
                "cash_limit_amt",
                "available_amt",
                "transferable_credit_amt",
            ):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        elif csv_p.name == "account_statements.csv":
            for col in (
                "opening_balance_amt",
                "total_debits_amt",
                "total_credits_amt",
                "closing_balance_amt",
                "closing_min_payment_amt",
                "credit_limit_amt",
            ):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{round(x)}")
        elif csv_p.name == "cleared_transactions.csv":
            for col in ("txn_amount", "posting_amount", "markup_amt"):
                vals = pd.to_numeric(df[col], errors="coerce") * factor
                df[col] = vals.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        df.to_csv(dst_dir / csv_p.name, index=False)


def _permute_static_fields(src_dir: Path, dst_dir: Path) -> None:
    """Mutate ALL static contract/demographic/product columns to test zero static leakage."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for csv_p in src_dir.glob("*.csv"):
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        if csv_p.name == "accounts.csv":
            df["fixed_payment_code"] = np.where(df["fixed_payment_code"] == "MINP", "FULL", "MINP")
            df["segment_code"] = np.where(
                df["segment_code"] == "COMMERCIAL", "PRIVATE", "COMMERCIAL"
            )
            df["travel_insurance_flag"] = np.where(df["travel_insurance_flag"] == "1", "0", "1")
            df["guarantee_type_code"] = np.where(df["guarantee_type_code"] == "BLCK", "NOGR", "BLCK")
        elif csv_p.name == "cards.csv":
            df["product"] = np.where(df["product"] == "DIAMOND", "CLASSIC", "DIAMOND")
            df["branch_code"] = np.where(df["branch_code"] == "CHTI", "CHZH", "CHTI")
        elif csv_p.name == "customers.csv":
            df["branch_code"] = np.where(df["branch_code"] == "CHTI", "CHZH", "CHTI")
            df["language_code"] = np.where(df["language_code"] == "ITAL", "GERM", "ITAL")
            df["gender_code"] = np.where(df["gender_code"] == "FEML", "MALE", "FEML")
        elif csv_p.name == "account_statements.csv":
            df["fixed_payment_code"] = np.where(df["fixed_payment_code"] == "MINP", "FULL", "MINP")
        df.to_csv(dst_dir / csv_p.name, index=False)


def _class_recall(y_true: pd.Series, y_pred: pd.Series, label: str) -> float:
    mask = y_true == label
    if not mask.any():
        return 1.0
    return float(recall_score(mask, y_pred == label, zero_division=0))


def _class_precision(y_true: pd.Series, y_pred: pd.Series, label: str) -> float:
    pred_mask = y_pred == label
    if not pred_mask.any():
        return 1.0 if not (y_true == label).any() else 0.0
    return float(precision_score(y_true == label, pred_mask, zero_division=0))


def measure_bootstrap_stability(
    bundle: DatasetBundle, *, n_boot: int = 5, seed: int = 2026
) -> dict[str, float]:
    """Measure unsupervised label stability across 80% account subsamples on any dataset."""
    full_preds = CustomerClassifier(seed=seed).fit_predict(bundle).predictions
    rng = np.random.default_rng(seed)
    all_ids = np.array(bundle.accounts["account_id"].tolist())
    n_sub = max(20, round(len(all_ids) * 0.80))

    aris: dict[str, list[float]] = {
        "customer_segment": [],
        "payment_class": [],
        "spend_persona": [],
        "trajectory_class": [],
    }
    for b_i in range(n_boot):
        sub_ids = set(rng.choice(all_ids, size=n_sub, replace=False).tolist())
        sub_bundle = DatasetBundle(
            customers=bundle.customers,
            accounts=bundle.accounts[bundle.accounts["account_id"].isin(sub_ids)].copy(),
            cards=bundle.cards[bundle.cards["account_id"].isin(sub_ids)].copy(),
            statements=bundle.statements[bundle.statements["account_id"].isin(sub_ids)].copy(),
            transactions=bundle.transactions[bundle.transactions["account_id"].isin(sub_ids)].copy(),
            merchant_categories=bundle.merchant_categories,
            txn_type_codes=bundle.txn_type_codes,
            diagnostics=bundle.diagnostics,
        )
        sub_preds = CustomerClassifier(seed=seed + b_i).fit_predict(sub_bundle).predictions
        ref = full_preds.reindex(sub_preds.index)
        for axis, vals in aris.items():
            vals.append(float(adjusted_rand_score(ref[axis], sub_preds[axis])))

    return {axis: round(float(np.mean(vals)), 4) for axis, vals in aris.items()}


def run_multiworld_benchmark(
    *,
    customers: int = 200,
    months: int = 12,
    seed: int = 2026,
) -> BenchmarkReport:
    """Run blind classification across all 5 shift worlds + invariance checks."""
    clf = CustomerClassifier(seed=seed)
    worlds: list[WorldMetrics] = []
    preds_by_scenario: dict[str, pd.DataFrame] = {}

    with tempfile.TemporaryDirectory(prefix="hackathon_bench_") as tmp_str:
        tmp = Path(tmp_str)
        for sc in BENCHMARK_SCENARIOS:
            ds_dir = tmp / sc
            truth_p = tmp / f"{sc}_truth.csv"
            generate_dataset(
                customers_n=customers,
                months=months,
                end_ym="2026-11",
                seed=seed,
                out_dir=ds_dir,
                scenario=sc,
                truth_out=truth_p,
            )
            bundle = load_dataset(ds_dir)
            preds = clf.fit_predict(bundle).predictions
            preds_by_scenario[sc] = preds

            gt = pd.read_csv(truth_p).set_index("account_id").reindex(preds.index)
            worlds.append(
                WorldMetrics(
                    scenario=sc,
                    n_accounts=len(preds),
                    payment_macro_f1=round(
                        float(f1_score(gt["payment_class"], preds["payment_class"], average="macro")),
                        4,
                    ),
                    payment_ari=round(
                        float(adjusted_rand_score(gt["payment_class"], preds["payment_class"])),
                        4,
                    ),
                    spend_ari=round(
                        float(adjusted_rand_score(gt["spend_persona"], preds["spend_persona"])),
                        4,
                    ),
                    spend_nmi=round(
                        float(
                            normalized_mutual_info_score(
                                gt["spend_persona"], preds["spend_persona"]
                            )
                        ),
                        4,
                    ),
                    spend_macro_f1=round(
                        float(
                            f1_score(gt["spend_persona"], preds["spend_persona"], average="macro")
                        ),
                        4,
                    ),
                    trajectory_macro_f1=round(
                        float(
                            f1_score(
                                gt["trajectory_class"], preds["trajectory_class"], average="macro"
                            )
                        ),
                        4,
                    ),
                    attrition_recall=round(
                        _class_recall(
                            gt["trajectory_class"], preds["trajectory_class"], "SILENT_ATTRITION"
                        ),
                        4,
                    ),
                    attrition_precision=round(
                        _class_precision(
                            gt["trajectory_class"], preds["trajectory_class"], "SILENT_ATTRITION"
                        ),
                        4,
                    ),
                    emerging_stress_recall=round(
                        _class_recall(
                            gt["trajectory_class"], preds["trajectory_class"], "EMERGING_STRESS"
                        ),
                        4,
                    ),
                    emerging_stress_precision=round(
                        _class_precision(
                            gt["trajectory_class"], preds["trajectory_class"], "EMERGING_STRESS"
                        ),
                        4,
                    ),
                    segment_macro_f1=round(
                        float(
                            f1_score(
                                gt["customer_segment"], preds["customer_segment"], average="macro"
                            )
                        ),
                        4,
                    ),
                    segment_ari=round(
                        float(adjusted_rand_score(gt["customer_segment"], preds["customer_segment"])),
                        4,
                    ),
                )
            )

        # Invariance checks against baseline
        p_base = preds_by_scenario["baseline"]
        p_dirty = preds_by_scenario["prod-dirty-noise"].reindex(p_base.index)

        scaled_dir = tmp / "baseline_scaled"
        _scale_dataset(tmp / "baseline", scaled_dir, factor=1.8)
        p_scaled = clf.fit_predict(load_dataset(scaled_dir)).predictions.reindex(p_base.index)

        perm_dir = tmp / "baseline_perm"
        _permute_static_fields(tmp / "baseline", perm_dir)
        p_perm = clf.fit_predict(load_dataset(perm_dir)).predictions.reindex(p_base.index)

        static_agree = float(
            (
                (p_base["customer_segment"] == p_perm["customer_segment"])
                & (p_base["payment_class"] == p_perm["payment_class"])
                & (p_base["spend_persona"] == p_perm["spend_persona"])
                & (p_base["trajectory_class"] == p_perm["trajectory_class"])
            ).mean()
        )

    return BenchmarkReport(
        worlds=tuple(worlds),
        noise_invariance_pay=round(
            float((p_base["payment_class"] == p_dirty["payment_class"]).mean()), 4
        ),
        noise_invariance_spend=round(
            float((p_base["spend_persona"] == p_dirty["spend_persona"]).mean()), 4
        ),
        noise_invariance_traj=round(
            float((p_base["trajectory_class"] == p_dirty["trajectory_class"]).mean()), 4
        ),
        noise_invariance_segment=round(
            float((p_base["customer_segment"] == p_dirty["customer_segment"]).mean()), 4
        ),
        scale_invariance_pay=round(
            float((p_base["payment_class"] == p_scaled["payment_class"]).mean()), 4
        ),
        scale_invariance_spend=round(
            float((p_base["spend_persona"] == p_scaled["spend_persona"]).mean()), 4
        ),
        scale_invariance_traj=round(
            float((p_base["trajectory_class"] == p_scaled["trajectory_class"]).mean()), 4
        ),
        scale_invariance_segment=round(
            float((p_base["customer_segment"] == p_scaled["customer_segment"]).mean()), 4
        ),
        static_leakage_agreement=round(static_agree, 4),
    )


if __name__ == "__main__":
    rep = run_multiworld_benchmark()
    print(json.dumps(rep.to_dict(), indent=2))
