#!/usr/bin/env python3
"""Build the multi-dataset interactive dashboard site (Seed + IBM CC + IBM AML + UCI + 5 shift worlds)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hackathon.adapters import (
    fetch_uci_csv,
    map_ibm_aml,
    map_ibm_credit_card,
    map_uci_credit_card,
)
from hackathon.report import build_multi_dataset_dashboard
from hackathon.synth.generate import generate_dataset

ROOT = Path(__file__).resolve().parent.parent
SEED_ZIP = Path("/home/flapci/dataset/full_dataset.zip")
DATA_EXT = ROOT / "data" / "external"
OUT_HTML = ROOT / "out" / "public_site" / "index.html"


def main() -> int:
    sources: dict[str, Path] = {}
    if SEED_ZIP.exists():
        sources["Seed Swiss (500)"] = SEED_ZIP

    ibm_cc_raw = DATA_EXT / "ibm_cc"
    ibm_cc_mapped = DATA_EXT / "ibm_cc_mapped"
    if (
        (ibm_cc_raw / "sd254_users.csv").exists()
        and (ibm_cc_raw / "sd254_cards.csv").exists()
        and (ibm_cc_raw / "txns_sample.csv").exists()
    ):
        if not (ibm_cc_mapped / "accounts.csv").exists():
            map_ibm_credit_card(
                ibm_cc_raw / "sd254_users.csv",
                ibm_cc_raw / "sd254_cards.csv",
                ibm_cc_raw / "txns_sample.csv",
                ibm_cc_mapped,
                max_users=52,
                months=12,
                seed=2026,
            )
        sources["IBM Credit Card"] = ibm_cc_mapped

    ibm_aml_raw = DATA_EXT / "ibm_aml"
    ibm_aml_mapped = DATA_EXT / "ibm_aml_mapped"
    if (
        (ibm_aml_raw / "HI-Small_accounts.csv").exists()
        and (ibm_aml_raw / "HI-Small_Trans_sample.csv").exists()
    ):
        if not (ibm_aml_mapped / "accounts.csv").exists():
            map_ibm_aml(
                ibm_aml_raw / "HI-Small_accounts.csv",
                ibm_aml_raw / "HI-Small_Trans_sample.csv",
                ibm_aml_mapped,
                max_entities=120,
                months=6,
                seed=2026,
            )
        sources["IBM AML Banking"] = ibm_aml_mapped

    uci_raw = DATA_EXT / "UCI_Credit_Card.csv"
    sparkov_raw = DATA_EXT / "sparkov_sample.csv"
    if not uci_raw.exists():
        fetch_uci_csv(uci_raw)

    uci_dir = DATA_EXT / "uci_500"
    if not (uci_dir / "accounts.csv").exists():
        map_uci_credit_card(uci_raw, uci_dir, limit=500, seed=2026)

    uci_sp_dir = DATA_EXT / "uci_sparkov_500"
    if sparkov_raw.exists():
        if not (uci_sp_dir / "accounts.csv").exists():
            map_uci_credit_card(uci_raw, uci_sp_dir, limit=500, seed=2026, sparkov_csv=sparkov_raw)
        sources["Real UCI + Sparkov (500)"] = uci_sp_dir
    sources["Real UCI (500)"] = uci_dir

    with tempfile.TemporaryDirectory(prefix="hackathon_site_") as td:
        tmp = Path(td)
        d_6m = tmp / "synth_6m"
        generate_dataset(
            customers_n=250, months=6, end_ym="2026-11", seed=2026, out_dir=d_6m, scenario="baseline"
        )
        sources["Synth · Last 6 Months"] = d_6m

        synth_labels = (
            ("baseline", "Synth · Baseline"),
            ("recession-stress", "Synth · Recession"),
            ("affluent-fx-skew", "Synth · Affluent FX"),
            ("prod-dirty-noise", "Synth · Dirty Noise"),
            ("abrupt-drift", "Synth · Abrupt Drift"),
        )
        for sc, label in synth_labels:
            d = tmp / sc
            generate_dataset(
                customers_n=250, months=12, end_ym="2026-11", seed=2026, out_dir=d, scenario=sc
            )
            sources[label] = d

        meta = build_multi_dataset_dashboard(
            sources=sources,
            out_html=OUT_HTML,
            include_benchmark=True,
            seed=2026,
        )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
