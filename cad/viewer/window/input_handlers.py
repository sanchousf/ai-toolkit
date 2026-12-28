"""Keyboard shortcuts, mouse tool modes, grid plane, and orbit pivot handlers."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
import numpy as np
from cad.core.rendering import GizmoMode, GridPlane
from cad.viewer._compat import dpg


class InputHandlersMixin:
    """Keyboard shortcuts, mouse tool modes, grid plane, and orbit pivot handlers."""

    def _setup_input_handlers(self) -> None:
        """Register global mouse wheel, keyboard shortcuts, and viewport resize handlers."""
        with dpg.handler_registry():
            dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Left, callback=self._on_splitter_mouse_down)
            dpg.add_mouse_move_handler(callback=self._on_splitter_mouse_move)
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Left, callback=self._on_splitter_mouse_up)
            dpg.add_mouse_wheel_handler(callback=lambda s, a: self.renderer.on_mouse_wheel(a))
            dpg.add_key_press_handler(key=dpg.mvKey_F5, callback=lambda: self.reload_active_scene(force_file_reload=True, reset_camera=False, async_load=True))
            dpg.add_key_press_handler(key=dpg.mvKey_Z, callback=self._on_key_z_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Y, callback=self._on_key_y_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Escape, callback=self._on_key_escape_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Delete, callback=self._on_key_delete_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Back, callback=self._on_key_delete_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_W, callback=self._on_key_w_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_E, callback=self._on_key_e_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_R, callback=self._on_key_r_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Q, callback=self._on_key_q_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_M, callback=self._on_key_m_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_P, callback=self._on_key_p_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_G, callback=self._on_key_g_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_C, callback=self._on_key_c_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_1, callback=lambda: self._on_key_digit_pressed(1))
            dpg.add_key_press_handler(key=dpg.mvKey_2, callback=lambda: self._on_key_digit_pressed(2))
            dpg.add_key_press_handler(key=dpg.mvKey_3, callback=lambda: self._on_key_digit_pressed(3))
            dpg.add_key_press_handler(key=dpg.mvKey_4, callback=lambda: self._on_key_digit_pressed(4))
            dpg.add_key_press_handler(key=dpg.mvKey_5, callback=lambda: self._on_key_digit_pressed(5))
            dpg.add_key_press_handler(key=dpg.mvKey_6, callback=lambda: self._on_key_digit_pressed(6))
            dpg.add_key_press_handler(key=dpg.mvKey_7, callback=lambda: self._on_key_digit_pressed(7))
            dpg.add_key_press_handler(key=dpg.mvKey_8, callback=lambda: self._on_key_digit_pressed(8))

        # Real-time smooth live window resizing callback
        dpg.set_viewport_resize_callback(self.on_viewport_resize)

    def _on_tool_mode_button(self, sender: Any, app_data: Any, user_data: str) -> None:
        """Switch active interactive CAD tool mode."""
        self.renderer.set_tool_mode(user_data)
        self.status_message = f"Tool Mode: {user_data.capitalize()}"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        if user_data == "measure" and dpg.does_item_exist("header_measurements"):
            dpg.set_value("header_measurements", True)

    def _on_orbit_pivot_changed(self, pivot: Optional[np.ndarray]) -> None:
        """Update Display Settings label and status bar when the custom 3D orbit pivot changes."""
        if pivot is not None:
            txt = f"Orbit Pivot: [{pivot[0]:.1f}, {pivot[1]:.1f}, {pivot[2]:.1f}]"
            if dpg.does_item_exist("text_orbit_pivot_status"):
                dpg.set_value("text_orbit_pivot_status", txt)
                dpg.configure_item("text_orbit_pivot_status", color=(255, 160, 235, 255))
            self.status_message = f"Orbit Pivot set to [{pivot[0]:.1f}, {pivot[1]:.1f}, {pivot[2]:.1f}] mm"
        else:
            if dpg.does_item_exist("text_orbit_pivot_status"):
                dpg.set_value("text_orbit_pivot_status", "Orbit Pivot: Auto (Object / Target)")
                dpg.configure_item("text_orbit_pivot_status", color=(170, 185, 205, 255))
            self.status_message = "Orbit Pivot reset to automatic."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_grid_plane_changed(self, sender: Any, app_data: str) -> None:
        """Switch active grid plane (XY, XZ, YZ)."""
        if "XY" in app_data:
            self.renderer.grid.plane = GridPlane.XY
        elif "XZ" in app_data:
            self.renderer.grid.plane = GridPlane.XZ
        elif "YZ" in app_data:
            self.renderer.grid.plane = GridPlane.YZ
        self._save_editor_setting("grid_plane", str(app_data))
        self.renderer.mark_dirty(False)

    def _is_text_input_or_modifier(self) -> bool:
        """Check if an input field is focused or Ctrl/Alt modifier is active."""
        try:
            if dpg.is_key_down(dpg.mvKey_Control) or dpg.is_key_down(dpg.mvKey_Alt):
                return True
            focused = dpg.get_focused_item()
            if focused:
                info = dpg.get_item_info(focused)
                if info and "Input" in str(info.get("type", "")):
                    return True
        except Exception:
            pass
        return False

    def _is_flying_camera_active(self) -> bool:
        """Check if Flying Camera mode is active (fly_mode flag or right mouse button held)."""
        if getattr(self.renderer, "fly_mode", False):
            return True
        if getattr(self.renderer, "is_dragging", False) and getattr(self.renderer, "drag_button", -1) == 1:
            return True
        try:
            right_btn = getattr(dpg, "mvMouseButton_Right", 1)
            if dpg.is_mouse_button_down(right_btn):
                return True
        except Exception:
            pass
        return False

    def _on_key_p_pressed(self) -> None:
        """Toggle Pick Orbit Pivot mode (P)."""
        if self._is_text_input_or_modifier() or self._is_flying_camera_active():
            return
        if getattr(self.renderer, "tool_mode", "") == "pivot":
            prev_mode = getattr(self.renderer, "_prev_tool_mode_before_pivot", "translate")
            self.renderer.set_tool_mode(prev_mode)
            self.status_message = f"Cancelled Pick Pivot. Tool Mode: {prev_mode.capitalize()}"
        else:
            self.renderer.set_tool_mode("pivot")
            self.status_message = "Pick Orbit Pivot: Click any surface or bone (or Alt+Click / Mid-Click anytime)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_delete_pressed(self) -> None:
        """Delete / Backspace: remove selected Auto-Rig Guide Pin (Shift+Delete = whole branch), else fallback to Escape."""
        if self._is_text_input_or_modifier():
            return
        if (
            getattr(self.renderer, "rig_guides", None) is not None
            and getattr(self.renderer.selected_object, "object_type", "") == "GuidePin"
        ):
            shift_down = False
            try:
                shift_down = bool(dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift))
            except Exception:
                pass
            if hasattr(self, "_on_autorig_remove_pin_clicked"):
                self._on_autorig_remove_pin_clicked(recursive=shift_down)
            else:
                self.renderer.remove_selected_guide_pin(recursive=shift_down)
            return
        self._on_key_escape_pressed()

    def _on_key_escape_pressed(self) -> None:
        """Handler for Escape / Delete key to cancel eraser/pivot/measurement or clear custom pivot."""
        if self._is_text_input_or_modifier():
            return
        if hasattr(self.renderer, "scratchpad") and getattr(self.renderer.scratchpad, "eraser_mode", False):
            self.renderer.scratchpad.set_eraser_mode(False)
            if dpg.does_item_exist("chk_scratchpad_eraser"):
                dpg.set_value("chk_scratchpad_eraser", False)
            self.renderer.mark_dirty(False)
            self.status_message = "Exited Scratchpad Eraser Mode."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return
        if getattr(self.renderer, "tool_mode", "") in ("place_pin", "add_child_pin", "add_parent_pin"):
            self.renderer.set_tool_mode("translate")
            self.status_message = "Exited Guide Pin mode. Tool Mode: Translate"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return
        if getattr(self.renderer, "tool_mode", "") == "pivot":
            prev_mode = getattr(self.renderer, "_prev_tool_mode_before_pivot", "translate")
            self.renderer.set_tool_mode(prev_mode)
            self.status_message = f"Cancelled Pick Pivot. Tool Mode: {prev_mode.capitalize()}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return
        if hasattr(self.renderer, "measure_tool") and self.renderer.measure_tool.active:
            if self.renderer.measure_tool.pending_point is not None:
                self.renderer.measure_tool.pending_point = None
                self.renderer.mark_dirty(False)
                self.status_message = "Cancelled pending measurement point."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            elif self.renderer.measure_tool.measurements:
                self._on_clear_measurements_clicked()
            return
        if getattr(self.renderer, "custom_orbit_pivot", None) is not None:
            self.renderer.clear_custom_orbit_pivot()

    def _on_key_z_pressed(self) -> None:
        """Handler for Ctrl+Z (Global Undo) and Ctrl+Shift+Z (Global Redo)."""
        try:
            ctrl = dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)
            if not ctrl:
                return
            shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
            if shift:
                self._on_redo_clicked()
            else:
                self._on_undo_clicked()
        except Exception:
            pass

    def _on_key_y_pressed(self) -> None:
        """Handler for Ctrl+Y shortcut (Global Redo)."""
        try:
            if dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl):
                self._on_redo_clicked()
        except Exception:
            pass

    def _on_key_w_pressed(self) -> None:
        if self._is_text_input_or_modifier() or self._is_flying_camera_active():
            return
        self.renderer.set_tool_mode("translate")
        self.status_message = "Tool Mode: Move / Translate (W)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_e_pressed(self) -> None:
        if self._is_text_input_or_modifier() or self._is_flying_camera_active():
            return
        self.renderer.set_tool_mode("rotate")
        self.status_message = "Tool Mode: Rotate (E)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_r_pressed(self) -> None:
        if self._is_text_input_or_modifier() or self._is_flying_camera_active():
            return
        self.renderer.set_tool_mode("scale")
        self.status_message = "Tool Mode: Scale (R)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_q_pressed(self) -> None:
        if self._is_text_input_or_modifier() or self._is_flying_camera_active():
            return
        self.renderer.set_tool_mode("select")
        self.status_message = "Tool Mode: Select (Q)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_m_pressed(self) -> None:
        if self._is_text_input_or_modifier() or self._is_flying_camera_active():
            return
        self.renderer.set_tool_mode("measure")
        self.status_message = "Tool Mode: Caliper Measure (M)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        if dpg.does_item_exist("header_measurements"):
            dpg.set_value("header_measurements", True)

    def _on_key_g_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.show_grid = not self.renderer.show_grid
        self.renderer.grid.visible = self.renderer.show_grid
        if dpg.does_item_exist("chk_show_grid"):
            dpg.set_value("chk_show_grid", self.renderer.show_grid)
        self.renderer.mark_dirty(False)

    def _on_key_c_pressed(self) -> None:
        """Handler for 'C' key to cycle scratchpad stroke colors."""
        if self._is_text_input_or_modifier():
            return
        if hasattr(self.renderer, "scratchpad"):
            color_name, _ = self.renderer.scratchpad.cycle_color()
            self._sync_scratchpad_color_ui()
            self.renderer.mark_dirty(False)
            self.status_message = f"Scratchpad Stroke Color: {color_name.title()} (C)"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_key_digit_pressed(self, digit: int) -> None:
        """Handler for digit keys 1-8 to quick-select stroke color."""
        if self._is_text_input_or_modifier():
            return
        palette_keys = ["yellow", "red", "green", "blue", "cyan", "purple", "orange", "white"]
        if 1 <= digit <= len(palette_keys):
            self._on_scratchpad_color_selected(palette_keys[digit - 1])


__all__ = ["InputHandlersMixin"]
