---
name: data-contract
description: Read BEFORE touching CSV loading, schema parsing, monetary normalization, cycle alignment, or transaction denoising. Governs the 7-table Swiss card schema and production-resilient ingestion.
---
# Data Contract & Denoising

## 1. Exact 7 Tables (`SPEC.md` [DATA-1])

Loader accepts either a directory of CSVs or a `.zip` archive containing:
`customers.csv`, `accounts.csv`, `cards.csv`, `account_statements.csv`, `cleared_transactions.csv`, `merchant_categories.csv`, `txn_type_codes.csv`.

- Encoding: UTF-8, comma-separated, header row, empty string `""` = null.
- Dates: `DD-MON-YY` (e.g. `01-AUG-83`, `11-MAR-26`); parse explicitly with century guard (`birth_date` vs `open_date`/`statement_date`/`valid_to_date` — cards expire in the future, birth dates are in the past).

## 2. CHF vs Rappen Normalization (`SPEC.md` [DATA-2])

In the canonical dataset:
- `accounts.current_balance_amt` and ALL `account_statements.*_amt` are in **Rappen (cents)** (`500000` = CHF 5,000).
- `accounts.credit_limit_amt`, `cash_limit_amt`, `highest_payment_amt`, `cards.*_amt`, and `cleared_transactions.*_amt` are in **CHF**.

Never blindly divide by 100 without verifying:
1. Check median `account_statements.credit_limit_amt / accounts.credit_limit_amt` on matched accounts (`~100` → divide statement amounts by 100; `~1` → already CHF; else raise `DataContractError`).
2. Check `cards.available_amt + current_balance_chf ≈ accounts.credit_limit_amt` on active single-card accounts to confirm `current_balance_amt` scale (`100` vs `1`).
3. Log detected scales in the Data-Drift & Noise Diagnostic Report.

## 3. Cycle Alignment & Denoising (`SPEC.md` [DATA-3])

- **Billing cycles, not calendar months:** Map each cleared transaction to its statement period (`period_start_date <= txn_date <= period_end_date`) so partial start/end calendar months never create fake spend-drop signals.
- **Separate transaction classes:**
  - Organic spend: `1030` (retail), `1040` (gambling), `1140` (ATM cash), `1160` (TWINT).
  - Payments: `1080` (payment), `1090` (payment reversal).
  - Interest & fees: `1010` (debit interest), `1020` (credit interest), `1060` (general fee), `1070` (membership fee).
  - Reversals: `1100`, `1110`, `1120`, `1130`, `1150`, `1170`, `1180`.
- **Unknowns & nulls:** Unseen `txn_type_code` or blank `mcc` map cleanly to `UNKNOWN` (counted in diagnostic report, never crash).
- **Outliers:** Winsorize extreme single-txn amounts using data-derived upper quantile/IQR fence before summing spend features, while preserving `outlier_spike_flag` and `max_to_median_txn_ratio`.
