"""Controllers — the orchestration layer.

Controllers own worker lifecycles and coordinate between the domain layer
and the UI. They never import from ``src.ui`` at runtime (only under
``TYPE_CHECKING``), which keeps the dependency direction one-way.
"""
