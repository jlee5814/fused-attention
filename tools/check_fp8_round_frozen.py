"""Confirm the frozen _fp8_round in tests/test_k8v4.py matches quality/kv_quality.py at bf105ad.

    python tools/check_fp8_round_frozen.py [--commit bf105ad]

Reads the source with git show, parses both files, and compares the two function
definitions as syntax trees (ast.dump without line numbers), so comments and spacing do
not matter but any change to the code or docstring does. Exits 0 on a match, 1 otherwise.
The tests do not call git; run this by hand when the frozen copy or the commit changes.
"""

import argparse
import ast
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = "quality/kv_quality.py"
FROZEN = ROOT / "tests" / "test_k8v4.py"
NAME = "_fp8_round"


def function(text, where):
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == NAME:
            return node
    sys.exit(f"no top level {NAME} in {where}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--commit", default="bf105ad")
    args = p.parse_args()
    sha = subprocess.run(["git", "rev-parse", args.commit], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.strip()
    source = subprocess.run(["git", "show", f"{sha}:{SOURCE}"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout
    want = ast.dump(function(source, f"{args.commit}:{SOURCE}"))
    got = ast.dump(function(FROZEN.read_text(), str(FROZEN.relative_to(ROOT))))
    if got == want:
        print(f"match: {NAME} in tests/test_k8v4.py equals {SOURCE} at {sha}")
        return 0
    print(f"MISMATCH: {NAME} in tests/test_k8v4.py differs from {SOURCE} at {sha}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
