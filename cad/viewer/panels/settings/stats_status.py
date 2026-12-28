"""Model Statistics, Active Capabilities, and Status footer section."""

from __future__ import annotations
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.common import get_installed_capabilities
from cad.viewer._compat import dpg
from ..base import PanelSection


class StatsStatusPanelMixin(PanelSection):
    """Model Statistics, Active Capabilities, and Status footer section."""
    section_order = 30
    section_headers = {
        "header_model_statistics": True,
        "header_active_capabilities": False,
        "header_status": True,
    }

    def build_section_ui(self) -> None:
        self._setup_ui_stats_and_status()

    def _setup_ui_stats_and_status(self) -> None:
        """Build Model Statistics, Active Capabilities, and Status footer."""
        with dpg.collapsing_header(label="Model Statistics", tag="header_model_statistics", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_text("Dimensions: ")
                dpg.add_text("", tag="text_dim", color=(255, 220, 100, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Volume: ")
                dpg.add_text("", tag="text_vol", color=(180, 255, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Surface Area: ")
                dpg.add_text("", tag="text_area", color=(180, 255, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Triangles: ")
                dpg.add_text("", tag="text_tris", color=(220, 220, 220, 255))

        installed_caps = get_installed_capabilities()
        if installed_caps:
            with dpg.collapsing_header(label="🔌  Active Capabilities", tag="header_active_capabilities", default_open=False):
                for cap_name, cap_info in installed_caps.items():
                    if cap_name == "blender":
                        b_info = cap_info.get("backend") or "available"
                        dpg.add_text(f"  ✔ Blender (.blend) - {b_info}", color=(120, 230, 150, 255))
                    elif cap_name == "remesh":
                        ver = f" (v{cap_info['version']})" if cap_info.get("version") else ""
                        dpg.add_text(f"  ✔ Remesher - PyVista{ver}", color=(120, 230, 150, 255))
                    elif cap_name == "brep":
                        ver = f" (v{cap_info['version']})" if cap_info.get("version") else ""
                        dpg.add_text(f"  ✔ B-rep Kernel - OpenCascade (OCP){ver}", color=(120, 230, 150, 255))

        with dpg.collapsing_header(label="Status", tag="header_status", default_open=True):
            from cad.scene import ErrorScene
            is_err = isinstance(getattr(self, "active_scene", None), ErrorScene)
            init_color = (255, 90, 90, 255) if is_err else (120, 230, 150, 255)
            dpg.add_text(
                self.status_message,
                tag="text_status",
                wrap=self._register_responsive_wrap("text_status"),
                color=init_color,
            )

    def update_stats_ui(self, force: bool = False) -> None:
        """Update statistics displayed in the ImGui control panel with throttled volume/area calculation."""
        try:
            model = self.get_model_safe()
            if model is None:
                return

            min_xyz, max_xyz, size_xyz = model.bounding_box
            if dpg.does_item_exist("text_dim"):
                dpg.set_value("text_dim", f"{size_xyz[0]:.1f} x {size_xyz[1]:.1f} x {size_xyz[2]:.1f} mm")

            if dpg.does_item_exist("slider_slice_pos"):
                axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
                half_size = self._get_slice_half_size(axis_val)
                min_val, max_val = -half_size, half_size
                curr_val = dpg.get_value("slider_slice_pos")
                clamped_val = max(min_val, min(max_val, curr_val)) if curr_val is not None else 0.0
                dpg.configure_item("slider_slice_pos", min_value=min_val, max_value=max_val)
                if curr_val is None or curr_val < min_val or curr_val > max_val:
                    dpg.set_value("slider_slice_pos", clamped_val)
                if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
                    self._apply_slicing_plane(enabled=True)

            # Throttle heavy volume and surface area calculations during active slider dragging
            now = time.perf_counter()
            if not force and hasattr(self, "_last_stats_calc") and (now - self._last_stats_calc) < 0.15:
                return
            self._last_stats_calc = now

            if dpg.does_item_exist("text_vol"):
                vol = model.volume
                vol_cm3 = vol / 1000.0
                dpg.set_value("text_vol", f"{vol:,.1f} mm³ ({vol_cm3:.2f} cm³)")
            if dpg.does_item_exist("text_area"):
                dpg.set_value("text_area", f"{model.surface_area:,.1f} mm²")
            if dpg.does_item_exist("text_tris"):
                dpg.set_value("text_tris", f"{model.face_count} faces ({model.vertex_count} vertices)")
            if dpg.does_item_exist("text_status"):
                from cad.scene import ErrorScene
                if isinstance(self.active_scene, ErrorScene):
                    err_txt = f"Script Error: {self.active_scene.error_message}"
                    self.status_message = err_txt
                    dpg.set_value("text_status", err_txt)
                    dpg.configure_item("text_status", color=(255, 90, 90, 255))
                else:
                    scene_msg = getattr(self.active_scene, "status_message", None)
                    if scene_msg and scene_msg != "Ready":
                        dpg.set_value("text_status", scene_msg)
                    elif self.status_message:
                        dpg.set_value("text_status", self.status_message)
        except Exception:
            pass


__all__ = ["StatsStatusPanelMixin"]
