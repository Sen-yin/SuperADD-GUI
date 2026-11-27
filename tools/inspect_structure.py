"""Print the project's module tree with per-file line counts.

A quick structural overview — useful to confirm the layering stays tidy
after a refactor, and to spot files that have grown past the point where
they should be split.

Usage::

    python tools/inspect_structure.py
    python tools/inspect_structure.py --src src
    python tools/inspect_structure.py --tests
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

#: Layers, in dependency order (top depends on bottom).
LAYERS = ["ui", "controllers", "core", "engine", "utils"]

#: Colours for the console output (disabled when not a TTY).
COLOURS = {
    "layer": "\033[1;36m",
    "file": "\033[0;37m",
    "count": "\033[0;90m",
    "reset": "\033[0m",
}


def _colourise(text: str, key: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"{COLOURS[key]}{text}{COLOURS['reset']}"


def _count_lines(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        return 0


def _tree(base: Path, colour: bool, depth: int = 0) -> int:
    """Print one directory as an indented tree. Returns the file count."""
    if not base.is_dir():
        return 0

    count = 0
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(base)
        indent = "    " * (depth + len(rel.parts) - 1)
        lines = _count_lines(path)
        print(
            f"{indent}{_colourise(path.name, 'file', colour)}"
            f" {_colourise(f'{lines:>5} lines', 'count', colour)}"
        )
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="src", help="source directory (default: src)")
    parser.add_argument("--tests", default="tests", help="test directory (default: tests)")
    parser.add_argument("--no-tests", action="store_true", help="skip the test tree")
    parser.add_argument("--no-colour", action="store_true", help="plain output")
    args = parser.parse_args()

    colour = sys.stdout.isatty() and not args.no_colour

    src_dir = ROOT / args.src
    total_files = 0

    print(_colourise(f"\n{args.src}/", "layer", colour))
    for layer in LAYERS:
        layer_dir = src_dir / layer
        if not layer_dir.is_dir():
            continue
        print(f"  {layer}/")
        total_files += _tree(layer_dir, colour, depth=1)

    # Loose top-level modules.
    loose = sorted(
        p for p in src_dir.glob("*.py") if p.is_file()
    )
    if loose:
        print("  (root modules)")
        for path in loose:
            lines = _count_lines(path)
            print(
                f"    {_colourise(path.name, 'file', colour)}"
                f" {_colourise(f'{lines:>5} lines', 'count', colour)}"
            )
            total_files += 1

    if not args.no_tests:
        tests_dir = ROOT / args.tests
        if tests_dir.is_dir():
            print(_colourise(f"\n{args.tests}/", "layer", colour))
            total_files += _tree(tests_dir, colour)

    print(f"\n{total_files} python files\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
