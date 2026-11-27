"""Task views — the major screens of the application.

Each view is a pure presentation layer: it renders state it is given and
emits intent signals when the user acts. It never calls the engine or the
domain layer directly — everything arrives through its public API.

Views live in their own subpackage (rather than directly under ``src/ui``)
to keep the top-level UI folder focused on shared widgets and chrome:
``canvas.py``, ``icons.py``, ``theme.py`` — the reusable pieces every view
composes.
"""

from src.ui.views.dataset import DatasetPanel
from src.ui.views.models import ModelsPanel
from src.ui.views.testing import TestPanel
from src.ui.views.train import TrainPanel
from src.ui.views.welcome import WelcomePage

__all__ = [
    "DatasetPanel",
    "ModelsPanel",
    "TestPanel",
    "TrainPanel",
    "WelcomePage",
]
