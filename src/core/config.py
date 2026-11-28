"""Global application configuration (``~/.superadd/config.json``).

Single in-memory authority: the MainWindow loads ``AppConfig`` once at
startup and every writer mutates that shared instance before saving — no
other code should call ``AppConfig.load`` mid-session (a disk round-trip
would create a second authority and cause last-writer-wins data loss).
"""

from __future__ import annotations

import contextlib
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.fs import read_json, write_json

logger = logging.getLogger(__name__)

APP_HOME = Path.home() / ".superadd"
CONFIG_PATH = APP_HOME / "config.json"

#: Suffix of the backup copy kept next to the config file.
BACKUP_SUFFIX = ".bak"


@dataclass
class AppConfig:
    """Global app settings persisted across sessions."""

    # Recently opened project directories (most recent first). The list is
    # not capped — an entry stays until the user removes it by hand.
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
    def from_dict(cls, d: dict) -> AppConfig:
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
        """Write the config to disk, keeping a backup copy next to it.

        The backup is a mirror of the last successfully written config.
        If the main file is ever damaged — a truncated write, a manual
        edit, a disk problem — the settings can still be recovered from
        it instead of being reset to the defaults.
        """
        p = Path(path)
        write_json(p, self.to_dict())
        with contextlib.suppress(OSError):
            shutil.copy2(p, p.with_name(p.name + BACKUP_SUFFIX))

    @classmethod
    def load(cls, path: Path | str = CONFIG_PATH) -> AppConfig:
        """Load the config, falling back to the backup if it is corrupt.

        A corrupt config file must never silently reset the user's
        settings: the recent-project list is the thing they care about
        most, and losing it because of a half-written file would be
        indefensible. So the backup copy is tried before giving up.
        """
        p = Path(path)
        data = read_json(p)
        if isinstance(data, dict):
            return cls.from_dict(data)

        backup = p.with_name(p.name + BACKUP_SUFFIX)
        data = read_json(backup)
        if isinstance(data, dict):
            logger.warning(
                "Config file %s is unreadable; recovered from the backup %s",
                p,
                backup,
            )
            return cls.from_dict(data)

        return cls()

    def add_recent_project(self, project_path: str) -> None:
        """Push a project to the top of the recent list.

        The list is not capped: an entry stays until the user removes it
        by hand. A project the user worked on must not fall off the list
        just because they opened a few others in the meantime.

        Args:
            project_path: The project directory.
        """
        if project_path in self.recent_projects:
            self.recent_projects.remove(project_path)
        self.recent_projects.insert(0, project_path)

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
