"""CLI entry point for production-ready customer classification."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hackathon-classify",
        description="Classify Swiss credit-card accounts across payment, spend, and trajectory axes.",
    )
    parser.add_argument("--in", dest="input_path", required=True, help="Input CSV folder or .zip")
    parser.add_argument("--out", dest="output_dir", required=True, help="Output folder")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    print("hackathon-classify: pipeline not yet implemented", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
