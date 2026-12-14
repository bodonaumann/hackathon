#!/usr/bin/env python3
"""Build the multi-dataset interactive dashboard site (Seed + UCI + UCI/Sparkov + 5 shift worlds)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hackathon.adapters import fetch_uci_csv, map_uci_credit_card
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
