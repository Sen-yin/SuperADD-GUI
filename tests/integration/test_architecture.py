"""Architecture guards — the layering contract, enforced by tests.

SuperADD follows a strict four-layer, one-way dependency graph::

    src/ui          (pure views)
        ↓
    src/controllers (orchestration)
        ↓
    src/core        (domain)  +  src/engine  (ML runtime)
        ↓
    src/utils       (cross-cutting)

``src/core`` and ``src/engine`` are strictly Qt-free so they stay testable
headlessly. These tests fail the moment that contract is broken.
"""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"

#: Layers that must never import PyQt5.
QT_FREE_PACKAGES = ("core", "engine")

#: Layers that must not import the UI layer at runtime.
NO_UI_IMPORT_PACKAGES = ("core", "engine")


def _python_files(package: str) -> list[Path]:
    return sorted((SRC / package).rglob("*.py"))


def _imported_modules(path: Path) -> set[str]:
    """Every module name imported by ``path``, resolved to dotted form."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import
                continue
            if node.module:
                modules.add(node.module)

    return modules


@pytest.mark.parametrize("package", QT_FREE_PACKAGES)
def test_layer_has_no_qt_imports(package):
    """The domain and ML layers must stay headless."""
    offenders = []
    for path in _python_files(package):
        for module in _imported_modules(path):
            root = module.split(".")[0]
            if root in ("PyQt5", "PySide6", "PyQt6"):
                offenders.append(f"{path.relative_to(SRC)} -> {module}")
    assert not offenders, "Qt import in a Qt-free layer:\n" + "\n".join(offenders)


@pytest.mark.parametrize("package", NO_UI_IMPORT_PACKAGES)
def test_layer_does_not_import_the_ui(package):
    """Lower layers must not depend on the view layer."""
    offenders = []
    for path in _python_files(package):
        for module in _imported_modules(path):
            if module.startswith("src.ui"):
                offenders.append(f"{path.relative_to(SRC)} -> {module}")
    assert not offenders, "UI import in a lower layer:\n" + "\n".join(offenders)


def test_controllers_do_not_import_ui_at_runtime():
    """Controllers may reference the UI only under ``TYPE_CHECKING``."""
    offenders = []
    for path in _python_files("controllers"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level or not node.module:
                continue
            if not node.module.startswith("src.ui"):
                continue
            # Allowed inside an `if TYPE_CHECKING:` block.
            if _is_inside_type_checking(tree, node):
                continue
            offenders.append(f"{path.relative_to(SRC)} -> {node.module}")
    assert not offenders, "Runtime UI import in a controller:\n" + "\n".join(offenders)


def _is_inside_type_checking(tree: ast.AST, target: ast.AST) -> bool:
    """Whether ``target`` sits inside an ``if TYPE_CHECKING:`` block."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        is_type_checking = (
            isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"
        ) or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )
        if not is_type_checking:
            continue
        for statement in node.body:
            for child in ast.walk(statement):
                if child is target:
                    return True
    return False


def test_every_package_has_an_init():
    """Each layer is a proper package."""
    for package in ("core", "engine", "controllers", "ui", "utils"):
        assert (SRC / package / "__init__.py").exists(), f"src/{package}/__init__.py missing"


def test_views_package_has_an_init():
    assert (SRC / "ui" / "views" / "__init__.py").exists()


def test_bootstrap_imports_torch_before_qt():
    """The Windows DLL fix depends on this exact import order.

    ``PyQt5`` injects its Qt5 DLL directory into ``PATH`` and pre-loads the
    MSVC runtime, which then collides with torch's ``c10.dll`` loader and
    raises ``WinError 1114``.
    """
    bootstrap = (SRC / "_bootstrap.py").read_text(encoding="utf-8")
    tree = ast.parse(bootstrap)

    order: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            order.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            order.append(node.module)

    torch_idx = next((i for i, m in enumerate(order) if m.startswith("torch")), None)
    qt_idx = next((i for i, m in enumerate(order) if m.startswith("PyQt5")), None)

    assert torch_idx is not None, "src/_bootstrap.py must import torch"
    if qt_idx is not None:
        assert torch_idx < qt_idx, "torch must be imported before PyQt5"


def test_entry_point_imports_torch_before_qt():
    """Same ordering requirement, enforced at the entry point."""
    entry = SRC.parent / "main.py"
    tree = ast.parse(entry.read_text(encoding="utf-8"))

    order: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            order.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            order.append(node.module)

    torch_idx = next((i for i, m in enumerate(order) if m.startswith("torch")), None)
    qt_idx = next((i for i, m in enumerate(order) if m.startswith("PyQt5")), None)

    assert torch_idx is not None, "main.py must import torch eagerly"
    assert qt_idx is not None
    assert torch_idx < qt_idx, "torch must be imported before PyQt5 in main.py"


def test_core_and_engine_do_not_import_each_other_in_a_cycle():
    """``core`` and ``engine`` may reference each other one-way only."""
    core_imports_engine = [
        p.relative_to(SRC)
        for p in _python_files("core")
        if any(m.startswith("src.engine") for m in _imported_modules(p))
    ]
    # The engine importing core is the expected direction; core importing
    # the engine would be a cycle.
    assert not core_imports_engine, (
        "src/core must not import src/engine:\n"
        + "\n".join(str(p) for p in core_imports_engine)
    )
