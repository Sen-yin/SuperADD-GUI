"""Render every inline SVG icon into a contact sheet.

SuperADD draws its icons from inline SVG strings (``src/ui/icons.py``) rather
than shipping image files, so a typo in an icon path shows up as a blank
square instead of a missing-file error. This tool renders them all onto one
PNG so the whole set can be eyeballed at a glance.

Usage::

    python tools/render_icon_sheet.py
    python tools/render_icon_sheet.py --size 32 --out .downloads/icons.png
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=24, help="icon size in px")
    parser.add_argument("--columns", type=int, default=8, help="icons per row")
    parser.add_argument(
        "--out",
        default=str(ROOT / ".downloads" / "icon_sheet.png"),
        help="output PNG path",
    )
    args = parser.parse_args()

    # torch before PyQt5 - see src/_bootstrap.py.
    import torch  # noqa: F401

    from PyQt5.QtCore import QRectF, Qt
    from PyQt5.QtGui import QColor, QFont, QImage, QPainter
    from PyQt5.QtWidgets import QApplication

    from src.ui.icons import _SVGS, icon
    from src.ui.theme import PALETTE

    # The QApplication must stay alive for the lifetime of the QPixmap /
    # QImage objects below — Qt requires a running application instance for
    # pixmap creation, and a garbage-collected one would abort the process.
    app = QApplication.instance() or QApplication([])
    assert app is not None

    names = sorted(_SVGS.keys())
    if not names:
        print("no icons defined in src/ui/icons.py")
        return 1

    size = args.size
    cell = size + 24
    cols = max(1, args.columns)
    rows = (len(names) + cols - 1) // cols

    sheet = QImage(cols * cell, rows * cell, QImage.Format_ARGB32)
    sheet.fill(QColor(PALETTE["bg"]))

    painter = QPainter(sheet)
    painter.setRenderHint(QPainter.Antialiasing, True)
    font = QFont()
    font.setPointSize(7)
    painter.setFont(font)
    painter.setPen(QColor(PALETTE["text_muted"]))

    for index, name in enumerate(names):
        row, col = divmod(index, cols)
        x = col * cell
        y = row * cell

        pixmap = icon(name, size=size).pixmap(size, size)
        painter.drawPixmap(x + 12, y + 6, pixmap)
        painter.drawText(
            QRectF(x, y + size + 8, cell, 14),
            Qt.AlignHCenter | Qt.AlignTop,
            name[:14],
        )

    painter.end()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out))

    print(f"rendered {len(names)} icons -> {out}")
    print(f"  size   : {size}px")
    print(f"  grid   : {cols} x {rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
