"""Audit the native DLL dependencies of torch and PyQt5.

SuperADD runs on Windows, where PyQt5 and PyTorch fight over the MSVC++
runtime DLLs. Importing PyQt5 first makes torch fail with::

    OSError: [WinError 1114] DLL initialization routine failed
    ... Error loading ".../torch/lib/c10.dll"

This tool prints the DLL import tables of the relevant binaries so the
conflict can be diagnosed by inspection rather than by trial and error.

Requires ``pefile``::

    uv pip install pefile

Usage::

    python tools/check_dll_deps.py
    python tools/check_dll_deps.py path/to/c10.dll
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv" / "Lib" / "site-packages"

#: The binaries whose DLL graphs collide on Windows.
DEFAULT_TARGETS = [
    VENV / "torch" / "lib" / "c10.dll",
    VENV / "torch" / "lib" / "torch_cpu.dll",
    VENV / "torch" / "lib" / "libiomp5md.dll",
]


def _describe(path: Path) -> None:
    print(f"=== {path} ===")
    if not path.exists():
        print("  (not found)\n")
        return

    try:
        import pefile
    except ImportError:
        print("  pefile not installed — run: uv pip install pefile\n")
        return

    try:
        pe = pefile.PE(str(path))
    except OSError as exc:
        print(f"  could not parse: {exc}\n")
        return

    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            print(f"  import: {entry.dll.decode(errors='replace')}")

    if hasattr(pe, "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_DELAY_IMPORT:
            print(f"  delay:  {entry.dll.decode(errors='replace')}")

    print()


def main() -> int:
    targets = [Path(a) for a in sys.argv[1:]] or DEFAULT_TARGETS
    for path in targets:
        _describe(path)

    print("Reminder: torch MUST be imported before PyQt5.")
    print("See src/_bootstrap.py and main.py.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
