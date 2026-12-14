---
name: numeric-config-derivation
description: Read BEFORE introducing any numeric threshold, feature weight, outlier cutoff, or cluster parameter. Derive values from the target dataset distribution — never hardcode synthetic-tuned magic numbers that break on production data.
---
# Derive It, Don't Hardcode It

Production Swiss card data will have different spend levels, inflation, revolver shares, and noise levels than synthetic test data. Hardcoding raw CHF cutoffs (e.g. `spend > 5000`) or hand-guessed feature weights guarantees overfitting to the seed dataset.

## The Ladder (stop at highest rung that holds)

1. **Dimensionless / scale-invariant by construction:** Express as a ratio, share, entropy, slope-over-median, or within-dataset quantile/rank. (e.g., `payment_ratio = credits / opening_balance`, `fx_share`, `spend_rank_pct` instead of `spend > 3000 CHF`).
2. **Derived from target dataset distribution at fit time:** Compute outlier fences (`Q3 + k*IQR` or empirical upper quantile), scalers (`RobustScaler` / `RankGauss`), and model order (`BIC` / silhouette) on the incoming dataset unsupervised.
3. **Derived from signal-to-noise / stability diagnostics:** Compute adaptive feature weights automatically from completeness (non-null rate), non-degeneracy (robust MAD > 0), and unsupervised clusterability / bootstrap perturbation stability. Equalize semantic block norms so wide blocks cannot drown narrow blocks.
4. **Domain-structural accounting boundary:** Only use fixed numbers when they are accounting definitions, not distributional guesses (e.g., `payment_ratio >= 0.99` for full payment, `ratio == 100` for Rappen-to-CHF conversion, `0` for zero interest/delinquency). Document each in `SPEC.md`.
5. **Operational parameter (last resort):** Batch size, random seed, bootstrap iteration count (`B`), max K search cap. Give a sensible default and expose as CLI flag if needed.

## Anti-Patterns Blocked by This Skill

- Hardcoding CHF spend thresholds (`> 2000 CHF` = affluent).
- Hand-tuning feature weight vectors on `full_dataset.zip` to chase score.
- Fitting a scaler on synthetic data and applying it frozen to production data without adaptation.
