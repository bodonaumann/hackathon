---
name: eval-harness
description: Read BEFORE claiming a model, feature, or weighting change improves classification. Runs blind multi-world evaluation across all 5 synthetic shift scenarios and the seed dataset.
---
# Blind Multi-World Evaluation Harness

A model that only looks good on `full_dataset.zip` is untested against production shift. Every model change must pass the multi-world harness.

## Protocol

1. **Strict blindness:** The classifier receives ONLY the 7 CSV tables (never `ground_truth.csv`, never scenario name).
2. **Evaluation worlds:**
   - All 5 synthetic worlds (`baseline`, `recession-stress`, `affluent-fx-skew`, `prod-dirty-noise`, `abrupt-drift`) generated with fixed held-out seeds.
   - Real seed dataset (`/home/flapci/dataset/full_dataset.zip`) for unsupervised diagnostics + bootstrap stability + interpretability audit.
3. **Metrics reported per world & overall:**
   - **Payment axis:** Macro-F1, ARI, NMI vs hidden ground truth.
   - **Spend persona axis:** ARI, NMI, silhouette, cluster balance.
   - **Trajectory axis:** Recall & F1 on `SILENT_ATTRITION` and `EMERGING_STRESS` (especially in `abrupt-drift`).
   - **Noise invariance:** Exact agreement & ARI between `baseline` and `prod-dirty-noise` (same seed).
   - **Scale invariance:** Agreement between `baseline` and `1.8×` rescaled CHF twin.
   - **Bootstrap stability:** Mean pairwise ARI across `B` resampled fits on target dataset.
   - **Zero static leakage:** Verified agreement when `fixed_payment_code`/`product`/`segment_code` are permuted.
4. **Regression gate:** Keep a change only if mean cross-world score improves without regressing noise-invariance or drift recall. Record before/after metrics in commit/PR notes.
