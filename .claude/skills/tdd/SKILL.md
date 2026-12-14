---
name: tdd
description: RED → GREEN → REFACTOR cycle for every code change in hackathon — write the failing pytest assertion first, verify it fails for the right reason, implement the smallest green fix, then refactor on green. Read BEFORE editing src/hackathon/.
---
# TDD — RED → GREEN → REFACTOR

A test written after the code only confirms what the code already does. Write the failing test first so it acts as the behavioral spec.

## Cycle (no pause between phases)

1. **RED:** Write the pytest test. Run `uv run pytest <path>`. It must fail on an **assertion**, not a syntax/import error or fixture typo.
2. **GREEN:** Implement the smallest code change that makes it pass. Run `uv run pytest` (full suite) and `uv run ruff check src tests`.
3. **REFACTOR:** Only on green. Remove duplication, tighten names; do not alter test assertions unless the public contract changed (which starts a new RED).

## What every RED test must pin

1. **Boundaries & edges:** Exact cutoffs, zero-transaction accounts, single-cycle accounts, missing optional columns/cells, empty strings (`""` = null).
2. **Domain invariants:**
   - CHF vs Rappen normalization passes for both 100× Rappen and 1× CHF statement exports.
   - Static contract fields (`fixed_payment_code`, `product`, `segment_code`) changing MUST NOT change behavioral cluster assignments.
   - Scaling all CHF amounts by a constant factor (e.g. `1.8×` inflation) MUST preserve behavioral classifications.
   - Injecting one-off whale spikes or unknown MCC/txn codes MUST NOT crash or flip unaffected accounts.
3. **Strong assertions:** Assert exact values, label sets, or bounded metric floors (`>= threshold`), never bare `assert result is not None`.
4. **Never weaken an assertion to go green:** If a test fails legitimately, fix the implementation or record an explicit `SPEC.md` contract change.
