---
name: synth-stress-test
description: Read BEFORE writing or modifying src/hackathon/synth/generate.py or adding shift scenarios. Enforces stdlib-only purity, schema exactness, variation clusters, and strict ground-truth isolation.
---
# Synthetic Generator & Variation-Cluster Stress Tests

## Hard Constraints

1. **Stdlib-only:** `src/hackathon/synth/generate.py` MUST use Python 3 standard library only (`csv`, `random`, `argparse`, `datetime`, `math`, `hashlib`, `pathlib`, etc.). Zero `numpy`/`pandas` imports. Verified by `tests/test_synth_stdlib.py`.
2. **Deterministic seeding:** Same `--seed` + args MUST produce byte-identical CSVs.
3. **Zero real data:** Nonsense test names (`*-TESTFN`, `*-TESTDATALN`), synthetic 16-char hex IDs, test BINs (`411111`, `555555`), invented branch codes (`CHZH`, `CHBE`, `CHGE`, `CHBS`, `CHSG`, `CHTI`), fictional merchant names.
4. **Exact schema & CLI (`SPEC.md` [DATA-1], [SYNTH-1]):**
   - `--customers` (500), `--months` (12), `--end` (`2026-11`), `--seed` (`2026`), `--out`, `--sample N`, `--scenario` (`baseline`), `--truth-out PATH`.
   - Exact column order across all 7 tables; empty cell = null; Rappen scaling matches canonical dataset.
5. **Ground-truth isolation:** `--truth-out PATH` writes `ground_truth.csv` strictly outside `--out` (refuses paths inside `--out`).

## Required 5 Variation-Cluster Scenarios

Every scenario generates realistic linked tables with latent ground truth on all 3 axes (`payment_class`, `spend_persona`, `trajectory_class`):

1. `baseline`: balanced Swiss portfolio mirroring `full_dataset.zip` structure & noise.
2. `recession-stress`: 2× revolver/delinquent prevalence, cash/gambling stress surge, contracted discretionary spend.
3. `affluent-fx-skew`: 1.6× spend scale, elevated EUR/USD/GBP/THB & DCC share, higher commercial/travel share.
4. `prod-dirty-noise`: same latent customers/seed as `baseline`, plus missing MCCs/timestamps, unknown `txn_type_code`s, posting lag, elevated reversals (`1100`–`1180`), and 1-off whale ticket outliers.
5. `abrupt-drift`: mid-year regime shifts (transactors slipping into partial payment/revolving, active users entering silent attrition).

## Realism Checklist

- `account_statements` math reconciles: `closing_balance = opening_balance + total_debits - total_credits` (in Rappen, bounded >= 0).
- `payment_history` (24 chars: `B`, `M`, `N`, `Z`, `1..9`) aligns with statement payment outcomes (`N`/`Z` = no payment required; `1..9` = consecutive billing cycles delinquent).
- `fixed_payment_code` (`FULL`/`MINP`) is imperfectly correlated with actual payment behavior (real `MINP` accounts still frequently pay full).
- At least 15–30% of accounts carry additional cardholders (`customers` > `accounts`, `cards` > `customers`).
