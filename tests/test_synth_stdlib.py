from __future__ import annotations

import ast
import sys
from pathlib import Path

GEN_PATH = Path(__file__).resolve().parent.parent / "src" / "hackathon" / "synth" / "generate.py"


def test_generator_uses_python_stdlib_only() -> None:
    tree = ast.parse(GEN_PATH.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    disallowed = sorted(imported - allowed)
    assert not disallowed, f"generate.py must be stdlib-only; found: {disallowed}"
