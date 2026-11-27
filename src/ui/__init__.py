"""UI layer — pure views.

Widgets emit intent signals; they never own business rules or call the
engine directly. Everything they need arrives through their public API.

Layout:
    - ``theme.py`` / ``icons.py`` / ``canvas.py`` — shared chrome reused by
      every screen.
    - ``views/`` — the major screens (dataset, train, models, results).
"""
