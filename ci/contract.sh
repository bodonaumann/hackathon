#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-}"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

case "$TARGET" in
  ci-light)
    "$UV" run ruff check src tests
    "$UV" run pytest
    ;;
  ci-heavy)
    "$UV" run ruff check src tests
    "$UV" run pytest
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    for sc in baseline recession-stress affluent-fx-skew prod-dirty-noise abrupt-drift; do
      python3 src/hackathon/synth/generate.py \
        --customers 250 --months 12 --end 2026-11 --seed 2026 \
        --scenario "$sc" --out "$tmp/$sc" --truth-out "$tmp/${sc}_truth.csv"
    done
    "$UV" run python -c "
from pathlib import Path
from hackathon.contract import load_dataset
base = Path('$tmp')
for sc in ('baseline','recession-stress','affluent-fx-skew','prod-dirty-noise','abrupt-drift'):
    b = load_dataset(base / sc)
    assert b.diagnostics.statement_math_ok_rate == 1.0, sc
    print(sc, b.diagnostics.row_counts['cleared_transactions.csv'], 'txns OK')
"
    ;;
  ci-nightly)
    bash ci/contract.sh ci-heavy
    "$UV" run python -m hackathon.eval.benchmark
    ;;
  *)
    echo "usage: bash ci/contract.sh ci-light|ci-heavy|ci-nightly" >&2
    exit 2
    ;;
esac
