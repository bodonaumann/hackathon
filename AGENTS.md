# Agent Coordination & Engineering Contract (`hackathon`)

Multiple AI agents (Claude, Antigravity, Codex, humans) work this repo. Every agent follows this contract.

## Ground Rules

1. **Read `SPEC.md` and relevant `.claude/skills/*/SKILL.md` before coding.**
   - Code and `SPEC.md` move in the same commit (`spec-sync` skill).
   - When prose and code/tests disagree, code + tests win — fix the drift in the same change.
2. **TDD: RED before GREEN (`tdd` skill).**
   - Every behavior change starts with a failing assertion test (not a compile/import error).
   - Pin boundaries, corner cases, exact outputs, and data-shift invariants.
   - Never weaken an assertion to make a test pass.
3. **Derive thresholds & weights — never guess magic numbers (`numeric-config-derivation` skill).**
   - Production distributions differ from synthetic data. Every cutoff, scaler, or feature weight must be derived from the target dataset (quantiles, robust dispersion, clusterability/stability, BIC) or explicitly justified as an operational constant in `SPEC.md`.
4. **Stdlib-only boundary for synthetic generator.**
   - `src/hackathon/synth/generate.py` MUST import Python 3 standard library ONLY (zero third-party imports). Enforced by `tests/test_synth_stdlib.py`.
5. **No real data, no secrets in repo.**
   - Never commit production data, synthetic bulk CSV dumps (`data/`, `out/`), or PATs.
   - PAT lives outside repo at `~/.config/hackathon/github-pat` (mode `600`).
6. **Ponytail discipline (simplest solution that works).**
   - Fewest files, minimal abstractions, delete before adding. Mark deliberate simplifications with `# ponytail: <ceiling / upgrade path>`.

## Fast Verification Loop

```bash
uv run pytest                  # full test suite
uv run ruff check src tests    # lint
```

Run both before committing. Never claim done with failing tests.

## Repo Map

- `SPEC.md` — living behavioral spec: data contract, 3-axis taxonomy, adaptive weighting, eval bars.
- `README.md` — setup and CLI runbook.
- `.claude/skills/` — HOW-to skills (`tdd`, `spec-sync`, `numeric-config-derivation`, `data-contract`, `synth-stress-test`, `eval-harness`).
- `src/hackathon/synth/generate.py` — stdlib-only synthetic Swiss card dataset generator + shift scenarios.
- `src/hackathon/contract/` — 7-table loader, CHF/Rappen normalizer, cycle alignment, denoiser, drift diagnostics.
- `src/hackathon/features/` — shift-invariant behavioral & trajectory features.
- `src/hackathon/model/` — block-balanced adaptive feature weighting, 3-axis classifier, explainer.
- `src/hackathon/eval/` — blind multi-world benchmark harness.
