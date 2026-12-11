"""Camera Controls & Display Settings section."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
import numpy as np
from cad.viewer._compat import dpg
from ..base import PanelSection


class CameraDisplayPanelMixin(PanelSection):
    """Camera Controls & Display Settings section."""
    section_order = 10
    section_headers = {"header_camera_display": True}

    def build_section_ui(self) -> None:
        self._setup_ui_camera_and_display()

    def _setup_ui_camera_and_display(self) -> None:
        """Build Flying Camera & Viewport Display options."""
        with dpg.collapsing_header(label="Flying Camera & Display", tag="header_camera_display", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Reset Camera",
                    width=175,
                    callback=self.reset_camera_callback
                )
                dpg.add_combo(
                    items=["Shaded + Wireframe", "Shaded", "Wireframe", "Skinning Heatmap"],
                    default_value=getattr(self.renderer, "render_mode", "Shaded + Wireframe"),
                    tag="combo_render_mode",
                    width=175,
                    callback=self.render_mode_callback
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Grid",
                    tag="chk_show_grid_display",
                    default_value=bool(getattr(self.renderer, "show_grid", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_grid", bool(v)),
                        setattr(self.renderer.grid, "visible", bool(v)),
                        dpg.set_value("chk_show_grid", bool(v)) if dpg.does_item_exist("chk_show_grid") else None,
                        self._save_editor_setting("show_grid", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Axes",
                    tag="chk_show_axes",
                    default_value=bool(getattr(self.renderer, "show_axes", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_axes", bool(v)),
                        self._save_editor_setting("show_axes", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Bounding Box",
                    tag="chk_show_bbox",
                    default_value=bool(getattr(self.renderer, "show_bbox", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_bbox", bool(v)),
                        self._save_editor_setting("show_bbox", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="HUD",
                    tag="chk_show_hud",
                    default_value=bool(getattr(self.renderer, "show_hud", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_hud", bool(v)),
                        self._save_editor_setting("show_hud", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Selection:", color=(200, 200, 200, 255))
                dpg.add_combo(
                    items=["AABB Box", "Silhouette", "Corner Brackets", "Origin Halo", "None"],
                    default_value=getattr(self.renderer, "selection_highlight_mode", "AABB Box"),
                    tag="combo_selection_highlight",
                    width=165,
                    callback=lambda s, v: (
                        setattr(self.renderer, "selection_highlight_mode", str(v)),
                        self._save_editor_setting("selection_highlight_mode", str(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                with dpg.tooltip("combo_selection_highlight"):
                    dpg.add_text(
                        "Choose how the selected object is highlighted:\n"
                        "AABB Box: full cyan bounding box\n"
                        "Silhouette: contour outline around mesh (joint halo on bones)\n"
                        "Corner Brackets: subtle 3D corner ticks\n"
                        "Origin Halo: minimal center/joint ring\n"
                        "None: no highlight wireframe"
                    )
                dpg.add_checkbox(
                    label="Name Tag",
                    tag="chk_show_selection_badge",
                    default_value=bool(getattr(self.renderer, "show_selection_badge", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_selection_badge", bool(v)),
                        self._save_editor_setting("show_selection_badge", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="OpenGL Z-Buffer",
                    tag="chk_use_opengl",
                    default_value=bool(self.renderer.use_opengl),
                    callback=lambda s, v: (
                        self.renderer.set_use_opengl(bool(v)),
                        self._save_editor_setting("use_opengl", bool(v)),
                    ),
                )
                dpg.add_checkbox(
                    label="Cull Backfaces",
                    tag="chk_backface_culling",
                    default_value=bool(getattr(self.renderer, "backface_culling", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "backface_culling", bool(v)),
                        self._save_editor_setting("backface_culling", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Invert Mouse X",
                    tag="chk_invert_x",
                    default_value=bool(getattr(self.renderer, "invert_x", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "invert_x", bool(v)),
                        self._save_editor_setting("invert_x", bool(v)),
                    ),
                )
                dpg.add_checkbox(
                    label="Invert Mouse Y",
                    tag="chk_invert_y",
                    default_value=bool(getattr(self.renderer, "invert_y", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "invert_y", bool(v)),
                        self._save_editor_setting("invert_y", bool(v)),
                    ),
                )

            dpg.add_checkbox(
                label="Orbit Selected Object Center",
                tag="chk_orbit_selected_object",
                default_value=bool(getattr(self.renderer, "orbit_selected_object", True)),
                callback=lambda s, v: (
                    self.renderer.set_orbit_selected_object(bool(v)),
                    self._save_editor_setting("orbit_selected_object", bool(v)),
                ),
            )

            dpg.add_text("Orbit Pivot: Auto (Object / Target)", tag="text_orbit_pivot_status", color=(170, 185, 205, 255))
            with dpg.group(horizontal=True):
                dpg.add_button(label="Pick Pivot (P)", width=158, callback=self._on_tool_mode_button, user_data="pivot")
                dpg.add_button(label="Reset Pivot", width=158, callback=lambda: self.renderer.clear_custom_orbit_pivot())

            with dpg.group(horizontal=True):
                dpg.add_text("Nav Speed:", color=(200, 200, 200, 255))
                dpg.add_slider_float(
                    tag="slider_camera_speed_coef",
                    default_value=float(getattr(self.renderer.camera, "speed_coef", 1.0)),
                    min_value=0.1,
                    max_value=5.0,
                    format="%.2fx",
                    width=240,
                    callback=lambda s, v: (
                        setattr(self.renderer.camera, "speed_coef", float(v)),
                        self._save_editor_setting("camera_speed_coef", round(float(v), 4)),
                        self.renderer.mark_dirty(False),
                    ),
                )

    def reset_camera_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Reset camera view to frame the model nicely."""
        model = self.get_model_safe()
        if model is not None:
            _, _, size = model.bounding_box
            extent = float(max(size)) if not np.all(size == 0) else 50.0
            self.renderer.clear_custom_orbit_pivot()
            self.renderer.camera.reset_view(model.centroid, extent=extent)
            self.renderer.fly_mode = False
            self.renderer.mark_dirty(reload_geometry=False)
            self.status_message = "Camera reset to default view."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def render_mode_callback(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch shading mode."""
        if app_data:
            self.renderer.render_mode = app_data
            self._save_editor_setting("render_mode", str(app_data))
            self.renderer.mark_dirty(reload_geometry=True)


__all__ = ["CameraDisplayPanelMixin"]
