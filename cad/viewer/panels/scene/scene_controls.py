"""Dynamic per-scene controls section (custom UI defined by the active scene)."""

from __future__ import annotations

from typing import ClassVar, Dict

from cad.viewer._compat import dpg
from ..base import PanelSection


class SceneControlsPanelMixin(PanelSection):
    """Dynamic per-scene controls section (custom UI defined by the active scene)."""
    section_order: ClassVar[int] = 30
    section_headers: ClassVar[Dict[str, bool]] = {"header_scene_controls": True}

    def build_section_ui(self) -> None:
        self._setup_ui_scene_controls()

    def _setup_ui_scene_controls(self) -> None:
        """Build the collapsible container hosting the active scene's custom UI."""
        with dpg.collapsing_header(label="Scene Controls", tag="header_scene_controls", default_open=True):
            with dpg.group(tag="group_scene_controls"):
                self._safe_setup_ui(self.active_scene, "group_scene_controls")


__all__ = ["SceneControlsPanelMixin"]
