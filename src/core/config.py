"""Global application configuration (``~/.superadd/config.json``).

Single in-memory authority: the MainWindow loads ``AppConfig`` once at
startup and every writer mutates that shared instance before saving — no
other code should call ``AppConfig.load`` mid-session (a disk round-trip
would create a second authority and cause last-writer-wins data loss).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.utils.fs import read_json, write_json

APP_HOME = Path.home() / ".superadd"
CONFIG_PATH = APP_HOME / "config.json"


@dataclass
class AppConfig:
    """Global app settings persisted across sessions."""

    # Recently opened project directories (most recent first, max 10).
    recent_projects: list[str] = field(default_factory=list)

    # Last-used dataset folder, offered as the default when creating a project.
    last_dataset_dir: str = ""

    # Window geometry, restored on the next launch.
    window_geometry: dict[str, int] = field(
        default_factory=lambda: {"x": 100, "y": 100, "width": 1500, "height": 940}
    )

    # Splitter proportions per panel, so the user's layout survives restarts.
    panel_splitter_sizes: dict[str, list[int]] = field(default_factory=dict)

    # Display preferences.
    detection_threshold_override: float | None = None
    heatmap_opacity: float = 0.55
    show_heatmap: bool = True
    show_regions: bool = True
    show_boxes: bool = True

    def to_dict(self) -> dict:
        return {
            "recent_projects": self.recent_projects,
            "last_dataset_dir": self.last_dataset_dir,
            "window_geometry": self.window_geometry,
            "panel_splitter_sizes": self.panel_splitter_sizes,
            "detection_threshold_override": self.detection_threshold_override,
            "heatmap_opacity": self.heatmap_opacity,
            "show_heatmap": self.show_heatmap,
            "show_regions": self.show_regions,
            "show_boxes": self.show_boxes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AppConfig":
        """Build a config from a dict, sanitizing each field.

        Every field is type-checked so a hand-edited or partially corrupted
        config can never crash the app at startup.
        """
        raw_recent = d.get("recent_projects", [])
        recent = [str(p) for p in raw_recent if isinstance(p, str)] if isinstance(raw_recent, list) else []

        raw_geo = d.get("window_geometry", {})
        geo = {"x": 100, "y": 100, "width": 1500, "height": 940}
        if isinstance(raw_geo, dict):
            for k in geo:
                v = raw_geo.get(k)
                if isinstance(v, int):
                    geo[k] = v

        raw_splitters = d.get("panel_splitter_sizes", {})
        splitters: dict[str, list[int]] = {}
        if isinstance(raw_splitters, dict):
            for key, val in raw_splitters.items():
                if isinstance(key, str) and isinstance(val, list):
                    ints = [int(v) for v in val if isinstance(v, int)]
                    if ints:
                        splitters[key] = ints

        override = d.get("detection_threshold_override")
        if not isinstance(override, (int, float)) or isinstance(override, bool):
            override = None

        def _clamp_float(key: str, default: float, lo: float, hi: float) -> float:
            v = d.get(key, default)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return default
            return max(lo, min(hi, float(v)))

        def _as_bool(key: str, default: bool) -> bool:
            v = d.get(key, default)
            return v if isinstance(v, bool) else default

        return cls(
            recent_projects=recent,
            last_dataset_dir=str(d.get("last_dataset_dir", "") or ""),
            window_geometry=geo,
            panel_splitter_sizes=splitters,
            detection_threshold_override=float(override) if override is not None else None,
            heatmap_opacity=_clamp_float("heatmap_opacity", 0.55, 0.0, 1.0),
            show_heatmap=_as_bool("show_heatmap", True),
            show_regions=_as_bool("show_regions", True),
            show_boxes=_as_bool("show_boxes", True),
        )

    def save(self, path: Path | str = CONFIG_PATH) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path | str = CONFIG_PATH) -> "AppConfig":
        data = read_json(path)
        if not isinstance(data, dict):
            return cls()
        return cls.from_dict(data)

    def add_recent_project(self, project_path: str) -> None:
        """Push a project to the top of the recent list (dedup, max 10)."""
        if project_path in self.recent_projects:
            self.recent_projects.remove(project_path)
        self.recent_projects.insert(0, project_path)
        self.recent_projects = self.recent_projects[:10]

    def remove_recent_project(self, project_path: str) -> bool:
        """Drop a project from the recent list.

        Only the *entry* is removed — the project's files on disk are left
        untouched. Removing a bookmark must never destroy a project.

        Args:
            project_path: The path to remove.

        Returns:
            Whether the path was in the list.
        """
        if project_path not in self.recent_projects:
            return False
        self.recent_projects.remove(project_path)
        return True
