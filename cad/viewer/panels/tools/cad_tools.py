"""Interactive CAD Tools section (gizmo, pivot, measurements, exploded view, undo/redo)."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.rendering import GizmoMode, GizmoSpace, GridPlane
from cad.viewer._compat import dpg
from ..base import PanelSection


class CadToolsPanelMixin(PanelSection):
    """Interactive CAD Tools section (gizmo, pivot, measurements, exploded view, undo/redo)."""
    section_order = 10
    section_headers = {
        "header_cad_tools": True,
        "header_grid_snapping": False,
        "header_measurements": False,
    }

    def build_section_ui(self) -> None:
        self._setup_ui_cad_tools()

    def _setup_ui_cad_tools(self) -> None:
        """Build CAD Tools, 3D Transform Gizmo, Grid & Snapping, and Caliper sections."""
        with dpg.collapsing_header(label="🛠  CAD Tools & 3D Transform Gizmo", default_open=True, tag="header_cad_tools"):
            dpg.add_text("Active Tool:", color=(180, 200, 220, 255))
            with dpg.group(horizontal=True):
                dpg.add_button(label="Select (Q)", width=105, callback=self._on_tool_mode_button, user_data="select")
                dpg.add_button(label="Move (W)", width=105, callback=self._on_tool_mode_button, user_data="translate")
                dpg.add_button(label="Rotate (E)", width=105, callback=self._on_tool_mode_button, user_data="rotate")
            with dpg.group(horizontal=True):
                dpg.add_button(label="Scale (R)", width=105, callback=self._on_tool_mode_button, user_data="scale")
                dpg.add_button(label="Measure (M)", width=105, callback=self._on_tool_mode_button, user_data="measure")
                dpg.add_button(label="Pivot (P)", width=105, callback=self._on_tool_mode_button, user_data="pivot")

            with dpg.group(horizontal=True):
                dpg.add_text("Gizmo Space:", color=(180, 200, 220, 255))
                dpg.add_combo(
                    items=["WORLD", "LOCAL"],
                    tag="combo_gizmo_space",
                    default_value="LOCAL" if getattr(self.renderer.gizmo, "space", GizmoSpace.WORLD) == GizmoSpace.LOCAL else "WORLD",
                    width=90,
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "space", GizmoSpace.WORLD if v == "WORLD" else GizmoSpace.LOCAL),
                        self._save_editor_setting("gizmo_space", str(v)),
                    ),
                )
                dpg.add_checkbox(
                    label="Snap",
                    tag="chk_gizmo_snap",
                    default_value=bool(getattr(self.renderer.gizmo, "snap_enabled", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "snap_enabled", bool(v)),
                        self._save_editor_setting("gizmo_snap_enabled", bool(v)),
                    ),
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Snap Step:", color=(180, 200, 220, 255))
                dpg.add_drag_float(
                    tag="drag_snap_translate",
                    default_value=float(getattr(self.renderer.gizmo, "snap_step_translate", 5.0)),
                    min_value=0.1,
                    max_value=100.0,
                    speed=0.1,
                    format="%.1f mm",
                    width=95,
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "snap_step_translate", float(v)),
                        setattr(self.renderer.grid, "grid_step", float(v)),
                        self._save_editor_setting("gizmo_snap_step_translate", round(float(v), 4)),
                    ),
                )
                dpg.add_drag_float(
                    tag="drag_snap_rotate",
                    default_value=float(getattr(self.renderer.gizmo, "snap_step_rotate_deg", 15.0)),
                    min_value=1.0,
                    max_value=90.0,
                    format="%.1f deg",
                    width=90,
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "snap_step_rotate_deg", float(v)),
                        self._save_editor_setting("gizmo_snap_step_rotate_deg", round(float(v), 4)),
                    ),
                )

        # Multi-Plane Grid & Snapping
        with dpg.collapsing_header(label="📐  Multi-Plane Grid & Snapping", tag="header_grid_snapping", default_open=False):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Show Grid",
                    tag="chk_show_grid",
                    default_value=bool(getattr(self.renderer, "show_grid", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_grid", bool(v)),
                        setattr(self.renderer.grid, "visible", bool(v)),
                        dpg.set_value("chk_show_grid_display", bool(v)) if dpg.does_item_exist("chk_show_grid_display") else None,
                        self._save_editor_setting("show_grid", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Snap to Grid",
                    tag="chk_snap_to_grid",
                    default_value=bool(getattr(self.renderer.grid, "snap_enabled", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer.grid, "snap_enabled", bool(v)),
                        self._save_editor_setting("grid_snap_enabled", bool(v)),
                    ),
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Grid Plane:", color=(180, 200, 220, 255))
                dpg.add_combo(
                    items=["XY (Ground)", "XZ (Front)", "YZ (Side)"],
                    tag="combo_grid_plane",
                    default_value=str(self._editor_settings.get("grid_plane", "XY (Ground)")),
                    width=150,
                    callback=self._on_grid_plane_changed,
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Elevation:", color=(180, 200, 220, 255))
                dpg.add_drag_float(
                    tag="drag_grid_elevation",
                    default_value=float(getattr(self.renderer.grid, "elevation", 0.0)),
                    min_value=-500.0,
                    max_value=500.0,
                    format="%.1f mm",
                    width=120,
                    callback=lambda s, v: (
                        setattr(self.renderer.grid, "elevation", float(v)),
                        self._save_editor_setting("grid_elevation", round(float(v), 4)),
                        self.renderer.mark_dirty(False),
                    ),
                )

        # Caliper & Dimensions
        with dpg.collapsing_header(label="📏  Caliper & Dimensions", tag="header_measurements", default_open=False):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Vertex Snapping",
                    tag="chk_measure_snap",
                    default_value=bool(getattr(self.renderer.measure_tool, "snap_to_vertices", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer.measure_tool, "snap_to_vertices", bool(v)),
                        self._save_editor_setting("measure_snap_to_vertices", bool(v)),
                    ),
                )
                dpg.add_checkbox(
                    label="Show Bounding Box Dim",
                    tag="chk_measure_bbox",
                    default_value=bool(getattr(self.renderer.measure_tool, "show_bounding_box_dims", False)),
                    callback=lambda s, v: (
                        setattr(self.renderer.measure_tool, "show_bounding_box_dims", bool(v)),
                        self._save_editor_setting("measure_show_bbox_dims", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Clear Measurements", width=160, callback=self._on_clear_measurements_clicked)

    def _on_undo_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Global Undo across all scene edits (transforms, bones, properties, visibility, scratchpad, pivots, etc.)."""
        label = self.renderer.undo()
        if label is not None:
            self.status_message = f"Undo: {label}"
        else:
            self.status_message = "Nothing to undo."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        self._sync_undo_redo_ui()

    def _on_redo_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Global Redo across all scene edits."""
        label = self.renderer.redo()
        if label is not None:
            self.status_message = f"Redo: {label}"
        else:
            self.status_message = "Nothing to redo."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        self._sync_undo_redo_ui()

    def _on_history_replayed(self, direction: str, label: str) -> None:
        """Refresh UI panels after an Undo or Redo action executes."""
        self._sync_scratchpad_ui()
        self._sync_undo_redo_ui()
        sel = getattr(self.renderer, "selected_object", None)
        if sel is not None:
            try:
                self._update_selected_info_labels(sel)
                self._build_dynamic_properties_ui(sel)
            except Exception:
                pass
        try:
            model = self.get_model_safe()
            if model is not None:
                self.rebuild_scene_objects_tree(model)
                self.update_stats_ui()
        except Exception:
            pass

    def _sync_undo_redo_ui(self) -> None:
        """Update Undo / Redo button labels with the current history counts."""
        um = getattr(self, "undo_manager", None)
        if um is None:
            return
        if dpg.does_item_exist("btn_global_undo"):
            u_lbl = f"Undo ({um.undo_count})" if um.can_undo else "Undo (Ctrl+Z)"
            dpg.configure_item("btn_global_undo", label=u_lbl)
        if dpg.does_item_exist("btn_global_redo"):
            r_lbl = f"Redo ({um.redo_count})" if um.can_redo else "Redo (Ctrl+Y)"
            dpg.configure_item("btn_global_redo", label=r_lbl)

    def _on_clear_measurements_clicked(self) -> None:
        """Clear all caliper measurements (reversible via global Undo)."""
        if hasattr(self.renderer, "measure_tool"):
            saved = list(self.renderer.measure_tool.measurements)
            self.renderer.measure_tool.clear()
            if saved and hasattr(self, "undo_manager") and self.undo_manager is not None:
                def _restore_meas(ms=saved):
                    self.renderer.measure_tool.measurements[:] = list(ms)
                    self.renderer.mark_dirty(False)
                def _clear_meas():
                    self.renderer.measure_tool.clear()
                    self.renderer.mark_dirty(False)
                self.undo_manager.record(f"Clear {len(saved)} Measurements", _restore_meas, _clear_meas)
            self.renderer.mark_dirty(False)
            self.status_message = "Cleared all measurements."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def on_exploded_ratio_changed(self, sender: Optional[str] = None, val: Optional[float] = None) -> None:
        """Handle real-time exploded view slider changes."""
        ratio = float(val if val is not None else dpg.get_value("slider_exploded_ratio"))
        model = self.get_model_safe()
        if model is not None and hasattr(model, "set_exploded_ratio"):
            model.set_exploded_ratio(ratio)
        elif hasattr(self.active_scene, "set_exploded_ratio"):
            self.active_scene.set_exploded_ratio(ratio)
        self.renderer.mark_dirty(reload_geometry=True)
        self.update_stats_ui()


__all__ = ["CadToolsPanelMixin"]
