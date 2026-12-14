---
name: spec-sync
description: Keep SPEC.md, README.md, and .claude/skills/* in lockstep with every behavior, schema, taxonomy, or CLI change. Read BEFORE committing any behavior change.
---
# Spec & Documentation Lockstep

`SPEC.md` is the living behavioral specification. Code, tests, and docs move in the same commit.

## Division of Labor

| Doc | Owns | Update when… |
|---|---|---|
| `SPEC.md` | Data contract (`[DATA-*]`), model taxonomy & weighting (`[MODEL-*]`), synth scenarios (`[SYNTH-*]`), eval bars (`[EVAL-*]`) | Any schema, feature block, label, weighting rule, CLI flag, or benchmark bar changes |
| `README.md` | Setup, CLI commands, quickstart | A new CLI command, flag, or workflow appears |
| `.claude/skills/*` | HOW-to doctrine for agents | A workflow, invariant, or pattern taught by a skill changes |

## Precedence Rule

When prose (`SPEC.md`, `README.md`, or a skill) disagrees with code and passing tests:
1. Code + tests win for diagnosing current truth.
2. Fix the drift in the **same commit** — either update the code to satisfy the intended spec or update the spec if the contract intentionally changed. Never leave stale doc claims behind.

## Rules

- Keep stable section IDs (`[DATA-1]`, `[MODEL-1]`, `[SYNTH-1]`, `[EVAL-1]`) — never renumber.
- Write terse present-tense rules, no implementation narration.
- Put each fact in its owning doc once and cross-reference.
