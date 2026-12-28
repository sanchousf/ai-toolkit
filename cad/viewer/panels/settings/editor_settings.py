"""Layered Editor Settings (Workspace & Global) section and persistence callbacks."""

from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.rendering import GizmoSpace, GridPlane
from cad.viewer._compat import dpg
from ..base import PanelSection


class EditorSettingsPanelMixin(PanelSection):
    """Layered Editor Settings (Workspace & Global) section and persistence callbacks."""
    section_order = 20
    section_headers = {"header_editor_settings": False}

    def build_section_ui(self) -> None:
        self._setup_ui_editor_settings()

    def _setup_ui_editor_settings(self) -> None:
        """Build Editor Settings Persistence (Workspace & Global Defaults) panel."""
        with dpg.collapsing_header(label="⚙  Editor Settings (Workspace / Global)", tag="header_editor_settings", default_open=False):
            with dpg.group(horizontal=True):
                dpg.add_text("Save Changes To:", color=(180, 200, 220, 255))
                dpg.add_combo(
                    items=["Workspace (This Folder)", "Global (All Workspaces)"],
                    tag="combo_settings_scope",
                    default_value="Workspace (This Folder)",
                    width=226,
                    callback=self._on_settings_scope_changed,
                )
            with dpg.tooltip("combo_settings_scope"):
                dpg.add_text(
                    "Workspace (This Folder): changes auto-save to <workspace>/.cad/settings.json.\n"
                    "Global (All Workspaces): changes save to your user config so they become the default across all workspaces."
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Save Current as Global",
                    width=172,
                    callback=lambda: self._on_save_all_as_global_clicked(),
                )
                dpg.add_button(
                    label="Reset Workspace",
                    width=172,
                    callback=lambda: self._on_reset_workspace_settings_clicked(),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Reset Global Defaults",
                    width=352,
                    callback=lambda: self._on_reset_global_settings_clicked(),
                )
            dpg.add_text(
                f"Workspace: {self.get_workspace_settings_file()}\nGlobal: {self.get_global_settings_file()}",
                tag="text_settings_paths",
                color=(150, 170, 195, 255),
                wrap=self._register_responsive_wrap("text_settings_paths"),
            )
            dpg.add_text(
                "Settings auto-save when modified.",
                tag="text_settings_status",
                color=(140, 220, 175, 255),
                wrap=self._register_responsive_wrap("text_settings_status"),
            )

    def _resolve_settings_start_path(self) -> Optional[Path]:
        """Determine starting directory for resolving workspace ``.cad/settings.json``."""
        s_dir = getattr(self, "scenes_dir", None)
        if s_dir is not None:
            p = Path(s_dir).expanduser().resolve()
            if p.name.lower() == "scenes" and p.parent.is_dir():
                return p.parent
            return p
        return None

    def get_workspace_settings_file(self) -> Path:
        from cad.core.config import get_workspace_settings_path
        return get_workspace_settings_path(
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
        )

    def get_global_settings_file(self) -> Path:
        from cad.core.config import get_global_settings_path
        return get_global_settings_path()

    def load_and_apply_editor_settings(self, *, sync_ui: bool = False) -> Dict[str, Any]:
        """
        Load merged editor settings (Built-in -> Global -> Workspace) and apply them
        to the active renderer, camera, gizmo, grid, scratchpad, and measurement tool.
        """
        from cad.core.config import load_editor_settings

        settings = load_editor_settings(
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
        )
        self._editor_settings = dict(settings)
        r = getattr(self, "renderer", None)
        if r is None:
            return settings

        # Viewport & Display
        if "render_mode" in settings:
            r.render_mode = str(settings["render_mode"])
        if "selection_highlight_mode" in settings:
            r.selection_highlight_mode = str(settings["selection_highlight_mode"])
        if "show_selection_badge" in settings:
            r.show_selection_badge = bool(settings["show_selection_badge"])
        if "show_grid" in settings:
            r.show_grid = bool(settings["show_grid"])
            if hasattr(r, "grid"):
                r.grid.visible = bool(settings["show_grid"])
        if "show_axes" in settings:
            r.show_axes = bool(settings["show_axes"])
        if "show_bbox" in settings:
            r.show_bbox = bool(settings["show_bbox"])
        if "show_hud" in settings:
            r.show_hud = bool(settings["show_hud"])
        if "backface_culling" in settings:
            r.backface_culling = bool(settings["backface_culling"])
        if "use_opengl" in settings and settings["use_opengl"] is not None and getattr(self, "_explicit_use_opengl", None) is None:
            try:
                r.set_use_opengl(bool(settings["use_opengl"]))
            except Exception:
                pass

        # Camera & Navigation
        if "invert_x" in settings:
            r.invert_x = bool(settings["invert_x"])
        if "invert_y" in settings:
            r.invert_y = bool(settings["invert_y"])
        if "orbit_selected_object" in settings:
            r.orbit_selected_object = bool(settings["orbit_selected_object"])
        if "camera_speed_coef" in settings and hasattr(r, "camera"):
            r.camera.speed_coef = float(settings["camera_speed_coef"])

        # Gizmo, Grid & Snapping
        if hasattr(r, "gizmo"):
            if "gizmo_space" in settings:
                sp = str(settings["gizmo_space"]).strip().upper()
                r.gizmo.space = GizmoSpace.LOCAL if sp == "LOCAL" else GizmoSpace.WORLD
            if "gizmo_snap_enabled" in settings:
                r.gizmo.snap_enabled = bool(settings["gizmo_snap_enabled"])
            if "gizmo_snap_step_translate" in settings:
                step_t = float(settings["gizmo_snap_step_translate"])
                r.gizmo.snap_step_translate = step_t
                if hasattr(r, "grid"):
                    r.grid.grid_step = step_t
            if "gizmo_snap_step_rotate_deg" in settings:
                r.gizmo.snap_step_rotate_deg = float(settings["gizmo_snap_step_rotate_deg"])
        if hasattr(r, "grid"):
            if "grid_snap_enabled" in settings:
                r.grid.snap_enabled = bool(settings["grid_snap_enabled"])
            if "grid_plane" in settings:
                gp = str(settings["grid_plane"])
                if "XZ" in gp:
                    r.grid.plane = GridPlane.XZ
                elif "YZ" in gp:
                    r.grid.plane = GridPlane.YZ
                else:
                    r.grid.plane = GridPlane.XY
            if "grid_elevation" in settings:
                r.grid.elevation = float(settings["grid_elevation"])

        # Rigging & Skeleton
        if "show_skeleton_gizmos" in settings:
            r.show_skeleton_gizmos = bool(settings["show_skeleton_gizmos"])
        if "show_bone_axes" in settings:
            r.show_bone_axes = bool(settings["show_bone_axes"])
        if "bone_max_distance" in settings:
            r.bone_max_distance = max(0.0, float(settings["bone_max_distance"]))
        if "rig_mirror_x" in settings:
            r.rig_mirror_x = bool(settings["rig_mirror_x"])

        # Scratchpad & Measurements
        if hasattr(r, "scratchpad"):
            if "show_drawings" in settings:
                r.scratchpad.is_enabled = bool(settings["show_drawings"])
            if "scratchpad_eraser_radius_px" in settings:
                r.scratchpad.eraser_radius_px = float(settings["scratchpad_eraser_radius_px"])
        if hasattr(r, "measure_tool"):
            if "measure_snap_to_vertices" in settings:
                r.measure_tool.snap_to_vertices = bool(settings["measure_snap_to_vertices"])
            if "measure_show_bbox_dims" in settings:
                r.measure_tool.show_bounding_box_dims = bool(settings["measure_show_bbox_dims"])

        if sync_ui:
            self._sync_editor_settings_ui()
            r.mark_dirty(reload_geometry=True)
        return settings

    def collect_current_editor_settings(self) -> Dict[str, Any]:
        """Collect all current editor settings from the live renderer and UI widgets."""
        r = self.renderer
        gp_map = {
            GridPlane.XY: "XY (Ground)",
            GridPlane.XZ: "XZ (Front)",
            GridPlane.YZ: "YZ (Side)",
        }
        cur_plane = gp_map.get(getattr(getattr(r, "grid", None), "plane", GridPlane.XY), "XY (Ground)")
        recomp = (
            bool(dpg.get_value("chk_rig_recompute_weights"))
            if dpg.does_item_exist("chk_rig_recompute_weights")
            else bool(self._editor_settings.get("rig_recompute_weights_on_exit", False))
        )
        data: Dict[str, Any] = {
            "render_mode": str(getattr(r, "render_mode", "Shaded + Wireframe")),
            "selection_highlight_mode": str(getattr(r, "selection_highlight_mode", "AABB Box")),
            "show_selection_badge": bool(getattr(r, "show_selection_badge", True)),
            "show_grid": bool(getattr(r, "show_grid", True)),
            "show_axes": bool(getattr(r, "show_axes", True)),
            "show_bbox": bool(getattr(r, "show_bbox", True)),
            "show_hud": bool(getattr(r, "show_hud", True)),
            "backface_culling": bool(getattr(r, "backface_culling", True)),
            "invert_x": bool(getattr(r, "invert_x", True)),
            "invert_y": bool(getattr(r, "invert_y", True)),
            "orbit_selected_object": bool(getattr(r, "orbit_selected_object", True)),
            "camera_speed_coef": round(float(getattr(r.camera, "speed_coef", 1.0)), 4),
            "gizmo_space": "LOCAL" if getattr(r.gizmo, "space", GizmoSpace.WORLD) == GizmoSpace.LOCAL else "WORLD",
            "gizmo_snap_enabled": bool(getattr(r.gizmo, "snap_enabled", True)),
            "gizmo_snap_step_translate": round(float(getattr(r.gizmo, "snap_step_translate", 5.0)), 4),
            "gizmo_snap_step_rotate_deg": round(float(getattr(r.gizmo, "snap_step_rotate_deg", 15.0)), 4),
            "grid_snap_enabled": bool(getattr(r.grid, "snap_enabled", True)),
            "grid_plane": cur_plane,
            "grid_elevation": round(float(getattr(r.grid, "elevation", 0.0)), 4),
            "show_skeleton_gizmos": bool(getattr(r, "show_skeleton_gizmos", True)),
            "show_bone_axes": bool(getattr(r, "show_bone_axes", False)),
            "bone_max_distance": round(float(getattr(r, "bone_max_distance", 0.0)), 4),
            "rig_mirror_x": bool(getattr(r, "rig_mirror_x", False)),
            "rig_recompute_weights_on_exit": recomp,
            "show_drawings": bool(getattr(r.scratchpad, "is_enabled", True)),
            "scratchpad_eraser_radius_px": round(float(getattr(r.scratchpad, "eraser_radius_px", 14.0)), 4),
            "measure_snap_to_vertices": bool(getattr(r.measure_tool, "snap_to_vertices", True)),
            "measure_show_bbox_dims": bool(getattr(r.measure_tool, "show_bounding_box_dims", False)),
        }
        if dpg.does_item_exist("combo_printer_bed"):
            pb = dpg.get_value("combo_printer_bed")
            if pb and pb != "[NONE]":
                data["printer_bed"] = str(pb)
        elif self._editor_settings.get("printer_bed"):
            data["printer_bed"] = str(self._editor_settings["printer_bed"])
        data["panel_sections"] = self._collect_panel_section_states()
        return data

    def _get_effective_panel_sections(self) -> Dict[str, bool]:
        """Merge auto-discovered section defaults with saved ``panel_sections`` editor settings."""
        from .. import get_panel_section_defaults

        merged = get_panel_section_defaults()
        saved = self._editor_settings.get("panel_sections") if hasattr(self, "_editor_settings") else None
        if isinstance(saved, dict):
            for tag, val in saved.items():
                merged[str(tag)] = bool(val)
        return merged

    def _collect_panel_section_states(self) -> Dict[str, bool]:
        """Read current open/folded states of all properties panel collapsing headers."""
        from .. import get_panel_section_defaults

        states = self._get_effective_panel_sections()
        for tag in get_panel_section_defaults():
            if dpg.does_item_exist(tag):
                try:
                    states[tag] = bool(dpg.get_value(tag))
                except Exception:
                    pass
        return states

    def _apply_panel_sections_ui(self) -> None:
        """Apply saved open/folded states to all existing properties panel collapsing headers."""
        states = self._get_effective_panel_sections()
        applied: Dict[str, bool] = {}
        for tag, is_open in states.items():
            if dpg.does_item_exist(tag):
                try:
                    dpg.set_value(tag, bool(is_open))
                    applied[tag] = bool(is_open)
                except Exception:
                    pass
        self._last_panel_sections: Dict[str, bool] = dict(states)
        self._last_panel_sections.update(applied)

    def _poll_panel_section_states(self, *, force: bool = False) -> None:
        """Detect user-toggled properties panel collapsing headers and auto-save them to editor settings."""
        from .. import get_panel_section_defaults

        now = time.perf_counter()
        if not force and (now - getattr(self, "_last_panel_section_poll_time", 0.0)) < 0.35:
            return
        self._last_panel_section_poll_time = now

        prev = getattr(self, "_last_panel_sections", None)
        if not isinstance(prev, dict):
            prev = self._get_effective_panel_sections()
            self._last_panel_sections = dict(prev)

        current = dict(prev)
        changed = False
        for tag in get_panel_section_defaults():
            if dpg.does_item_exist(tag):
                try:
                    val = bool(dpg.get_value(tag))
                    if current.get(tag) != val:
                        current[tag] = val
                        changed = True
                except Exception:
                    pass

        if changed:
            self._last_panel_sections = current
            self._save_editor_setting("panel_sections", dict(current))

    def _sync_editor_settings_ui(self) -> None:
        """Synchronize sidebar DearPyGui widgets with the loaded editor settings."""
        s = self._editor_settings
        r = self.renderer
        widget_vals = {
            "combo_render_mode": str(r.render_mode),
            "combo_selection_highlight": str(r.selection_highlight_mode),
            "chk_show_selection_badge": bool(r.show_selection_badge),
            "chk_show_grid": bool(r.show_grid),
            "chk_show_grid_display": bool(r.show_grid),
            "chk_show_axes": bool(r.show_axes),
            "chk_show_bbox": bool(r.show_bbox),
            "chk_show_hud": bool(r.show_hud),
            "chk_use_opengl": bool(r.use_opengl),
            "chk_backface_culling": bool(r.backface_culling),
            "chk_invert_x": bool(r.invert_x),
            "chk_invert_y": bool(r.invert_y),
            "chk_orbit_selected_object": bool(r.orbit_selected_object),
            "slider_camera_speed_coef": float(r.camera.speed_coef),
            "combo_gizmo_space": "LOCAL" if r.gizmo.space == GizmoSpace.LOCAL else "WORLD",
            "chk_gizmo_snap": bool(r.gizmo.snap_enabled),
            "drag_snap_translate": float(r.gizmo.snap_step_translate),
            "drag_snap_rotate": float(r.gizmo.snap_step_rotate_deg),
            "chk_snap_to_grid": bool(r.grid.snap_enabled),
            "combo_grid_plane": str(s.get("grid_plane", "XY (Ground)")),
            "drag_grid_elevation": float(r.grid.elevation),
            "chk_measure_snap": bool(r.measure_tool.snap_to_vertices),
            "chk_measure_bbox": bool(r.measure_tool.show_bounding_box_dims),
            "chk_show_skeleton_gizmos": bool(r.show_skeleton_gizmos),
            "chk_show_bone_axes": bool(r.show_bone_axes),
            "sld_bone_max_distance": float(r.bone_max_distance),
            "chk_rig_mirror_x": bool(r.rig_mirror_x),
            "chk_rig_recompute_weights": bool(s.get("rig_recompute_weights_on_exit", False)),
            "sld_scratchpad_eraser_size": float(r.scratchpad.eraser_radius_px),
            "chk_show_drawings": bool(r.scratchpad.is_enabled),
        }
        if s.get("printer_bed"):
            widget_vals["combo_printer_bed"] = str(s["printer_bed"])

        for tag, val in widget_vals.items():
            if dpg.does_item_exist(tag):
                try:
                    dpg.set_value(tag, val)
                except Exception:
                    pass
        self._apply_panel_sections_ui()
        if dpg.does_item_exist("text_settings_paths"):
            dpg.set_value(
                "text_settings_paths",
                f"Workspace: {self.get_workspace_settings_file()}\nGlobal: {self.get_global_settings_file()}",
            )

    def _save_editor_setting(self, key: str, value: Any, *, scope: Optional[str] = None) -> None:
        """Persist a single editor setting to the active scope ('workspace' or 'global')."""
        if os.environ.get("CAD_DISABLE_SETTINGS_SAVE", "").strip().lower() in ("1", "true", "yes"):
            return
        from cad.core.config import save_editor_settings

        eff_scope = str(scope or getattr(self, "_settings_scope", "workspace")).strip().lower()
        self._editor_settings[key] = value
        try:
            save_editor_settings(
                {key: value},
                scope=eff_scope,
                start_path=self._resolve_settings_start_path(),
                config_dir=getattr(self, "_config_dir", None),
                config_file=getattr(self, "_config_file", None),
                prune_workspace_overrides=(eff_scope == "global"),
            )
            if dpg.does_item_exist("text_settings_status"):
                dest = "Global (all workspaces)" if eff_scope == "global" else "Workspace (.cad/settings.json)"
                dpg.set_value("text_settings_status", f"Saved '{key}' -> {dest}")
        except Exception as e:
            if dpg.does_item_exist("text_settings_status"):
                dpg.set_value("text_settings_status", f"Settings save error: {e}")

    def _on_settings_scope_changed(self, sender: Any, app_data: str) -> None:
        is_global = "global" in str(app_data).lower()
        self._settings_scope = "global" if is_global else "workspace"
        msg = (
            "Editing Global Defaults: changes will apply to ALL workspaces."
            if is_global
            else "Editing Workspace Settings: changes save to this workspace's .cad/settings.json."
        )
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _on_save_all_as_global_clicked(self) -> None:
        """Promote all current editor settings into Global Defaults for all workspaces."""
        from cad.core.config import save_editor_settings

        data = self.collect_current_editor_settings()
        path = save_editor_settings(
            data,
            scope="global",
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
            prune_workspace_overrides=True,
        )
        msg = f"Saved current settings as Global Defaults ({path.name})."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _on_reset_workspace_settings_clicked(self) -> None:
        """Clear workspace overrides so this workspace inherits Global / built-in defaults."""
        from cad.core.config import reset_editor_settings

        reset_editor_settings(
            scope="workspace",
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
        )
        self.load_and_apply_editor_settings(sync_ui=True)
        msg = "Cleared workspace overrides; reloaded Global Defaults."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _on_reset_global_settings_clicked(self) -> None:
        """Clear global user defaults back to built-in defaults."""
        from cad.core.config import reset_editor_settings

        reset_editor_settings(scope="global")
        self.load_and_apply_editor_settings(sync_ui=True)
        msg = "Cleared Global Defaults back to built-in defaults."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)


__all__ = ["EditorSettingsPanelMixin"]
