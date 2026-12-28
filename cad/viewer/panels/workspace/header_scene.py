"""Header banner, Undo/Redo toolbar, scene selector, and loading indicator section."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import dpg
from ..base import PanelSection


class HeaderScenePanelMixin(PanelSection):
    """Header banner, Undo/Redo toolbar, scene selector, and loading indicator section."""
    section_order = 10
    section_headers = {"header_scene_selector": True, "header_security_signature": True}

    def build_section_ui(self) -> None:
        self._setup_ui_header_and_scene_selector()

    def _setup_ui_top_toolbar(self) -> None:
        """Build pinned warning banner, title header, Undo/Redo buttons, and scene loading indicator."""
        with dpg.group(tag="group_sandbox_warning", show=False):
            warn_box_w = self._register_responsive_width("box_sandbox_warning", margin=28, min_width=160)
            with dpg.child_window(
                tag="box_sandbox_warning",
                width=warn_box_w,
                height=40,
                border=True,
                no_scrollbar=True,
                no_scroll_with_mouse=True,
            ):
                dpg.add_text(
                    "",
                    tag="text_sandbox_warning",
                    color=(255, 195, 80, 255),
                    wrap=max(120, warn_box_w - 20),
                )
            with dpg.theme() as _sbx_warn_theme:
                with dpg.theme_component(dpg.mvChildWindow):
                    dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (62, 34, 18, 235))
                    dpg.add_theme_color(dpg.mvThemeCol_Border, (235, 145, 45, 255))
                    dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 4)
                    dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 6)
            dpg.bind_item_theme("box_sandbox_warning", _sbx_warn_theme)
            dpg.add_spacer(height=4)
        with dpg.group(horizontal=True):
            dpg.add_text("3D CAD & Scene Viewer", color=(80, 190, 255, 255))
        with dpg.group(horizontal=True):
            dpg.add_button(label="Undo (Ctrl+Z)", tag="btn_global_undo", width=172, callback=self._on_undo_clicked)
            dpg.add_button(label="Redo (Ctrl+Y)", tag="btn_global_redo", width=172, callback=self._on_redo_clicked)
        with dpg.group(tag="group_scene_loading", show=False):
            dpg.add_spacer(height=4)
            with dpg.group(horizontal=True):
                dpg.add_loading_indicator(
                    tag="spinner_scene_loading",
                    circle_count=7,
                    radius=1.5,
                    speed=1.6,
                    color=(255, 210, 100, 255),
                    secondary_color=(120, 95, 45, 160),
                )
                dpg.add_text("Loading scene...", tag="text_scene_loading", color=(255, 210, 100, 255))
            progress_w = self._register_responsive_width("progress_scene_loading", margin=32)
            dpg.add_progress_bar(
                tag="progress_scene_loading",
                default_value=0.0,
                overlay="Building geometry...",
                width=progress_w,
            )
        dpg.add_spacer(height=4)
        dpg.add_separator()
        dpg.add_spacer(height=4)

    def _setup_ui_header_and_scene_selector(self) -> None:
        """Build the collapsible Scene Selector & Live Reload section."""
        with dpg.collapsing_header(label="Scene Selector", tag="header_scene_selector", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_combo(
                    tag="combo_scene_select",
                    items=self.scene_names,
                    default_value=self.active_scene_name,
                    callback=self.on_scene_changed,
                    width=244
                )
                dpg.add_button(
                    label="Reload (F5)",
                    tag="btn_reload_scene",
                    width=100,
                    callback=lambda: self.reload_active_scene(force_file_reload=True, reset_camera=False, async_load=True)
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="+ New In-Memory Scene",
                    tag="btn_new_memory_scene",
                    width=244,
                    callback=lambda: self._on_create_new_in_memory_scene()
                )
                dpg.add_checkbox(
                    label="Auto-reload",
                    tag="chk_auto_reload",
                    default_value=True,
                    callback=self._on_auto_reload_toggled
                )
        with dpg.collapsing_header(
            label="Security & Signature",
            tag="header_security_signature",
            default_open=True,
        ):
            badge_w = self._register_responsive_width("box_security_badge", margin=28, min_width=160)
            with dpg.child_window(
                tag="box_security_badge",
                width=badge_w,
                height=52,
                border=True,
                no_scrollbar=True,
                no_scroll_with_mouse=True,
            ):
                dpg.add_text(
                    "[UNSIGNED]",
                    tag="text_security_badge_title",
                    color=(200, 210, 225, 255),
                )
                dpg.add_text(
                    "No author signature attached",
                    tag="text_security_signature",
                    color=(170, 180, 195, 255),
                    wrap=max(100, badge_w - 22),
                )
            dpg.add_spacer(height=2)
            dpg.add_text(
                "Isolation: Checking...",
                tag="text_security_isolation",
                color=(180, 220, 255, 255),
                wrap=self._register_responsive_wrap("text_security_isolation"),
            )
            dpg.add_text(
                "Integrity: N/A",
                tag="text_security_integrity",
                color=(170, 180, 195, 255),
                wrap=self._register_responsive_wrap("text_security_integrity"),
            )


__all__ = ["HeaderScenePanelMixin"]
