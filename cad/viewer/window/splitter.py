"""Draggable horizontal splitter for resizing the properties panel."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import dpg


class PanelSplitterMixin:
    """Draggable horizontal splitter for resizing the properties panel."""

    def _setup_properties_panel_splitter(self) -> None:
        """Create a draggable vertical splitter handle between the properties panel and 3D viewport."""
        dpg.add_button(
            label="",
            tag="properties_panel_splitter",
            width=6,
            height=-1,
        )
        with dpg.tooltip("properties_panel_splitter"):
            dpg.add_text("Drag to resize")
        with dpg.theme() as splitter_theme:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (52, 56, 66, 200))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (90, 165, 245, 240))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (115, 190, 255, 255))
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 2)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
        dpg.bind_item_theme("properties_panel_splitter", splitter_theme)

    def set_properties_panel_width(self, width: int) -> int:
        """Clamp and apply a new width (in pixels) to the resizable properties panel."""
        try:
            vw = int(dpg.get_viewport_client_width() or self.window_width) if getattr(self, "_gui_running", False) else int(self.window_width)
        except Exception:
            vw = int(getattr(self, "window_width", 1280))
        min_w = int(getattr(self, "_properties_panel_min_width", 220))
        max_w = max(min_w + 100, int(vw * 0.65))
        clamped = int(max(min_w, min(max_w, int(width))))
        self.properties_panel_width = clamped
        if getattr(self, "_gui_running", False):
            try:
                if dpg.does_item_exist("properties_panel"):
                    dpg.configure_item("properties_panel", width=clamped)
            except Exception:
                pass
        if getattr(self, "renderer", None) is not None:
            self.renderer.mark_dirty(reload_geometry=False)
        return clamped

    def _on_splitter_mouse_down(self, sender: Any = None, app_data: Any = None) -> None:
        try:
            if dpg.does_item_exist("properties_panel_splitter") and dpg.is_item_hovered("properties_panel_splitter"):
                self._is_resizing_properties_panel = True
        except Exception:
            pass

    def _on_splitter_mouse_move(self, sender: Any = None, app_data: Any = None) -> None:
        if not getattr(self, "_is_resizing_properties_panel", False):
            return
        try:
            if not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
                self._is_resizing_properties_panel = False
                return
            mx = float(dpg.get_mouse_pos(local=False)[0])
            # Account for main window left padding (~8px) so panel edge tracks cursor accurately
            self.set_properties_panel_width(int(round(mx - 8.0)))
        except Exception:
            self._is_resizing_properties_panel = False

    def _on_splitter_mouse_up(self, sender: Any = None, app_data: Any = None) -> None:
        self._is_resizing_properties_panel = False


__all__ = ["PanelSplitterMixin"]
