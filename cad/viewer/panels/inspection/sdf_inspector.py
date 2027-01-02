"""SDF Inspection panel section and callbacks inside Printability & Inspection."""

from __future__ import annotations

from typing import Any, Optional
from cad.core.analysis.sdf_inspection import SDFDisplayMode, SDFInspectionConfig
from cad.viewer._compat import dpg
from ..base import PanelSection


class SDFInspectorPanelMixin(PanelSection):
    """Realtime 3D Signed Distance Field (SDF) Inspection controls and callbacks."""

    section_order = 30
    section_headers = {"header_sdf_inspection": False}

    def build_section_ui(self) -> None:
        self._setup_ui_sdf_inspection()

    def _setup_ui_sdf_inspection(self) -> None:
        """Build the SDF Inspection foldable section inside Printability & Inspection."""
        modes = [m.value for m in SDFDisplayMode]
        cfg = self._get_sdf_config()
        with dpg.collapsing_header(
            label="🌐  SDF Inspection",
            tag="header_sdf_inspection",
            default_open=False,
        ):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Show SDF",
                    tag="chk_sdf_enable",
                    default_value=bool(cfg.enabled),
                    callback=self._on_sdf_param_changed,
                )
                dpg.add_checkbox(
                    label="Slice with Slicer",
                    tag="chk_sdf_slice",
                    default_value=bool(cfg.slice_with_live_slicer),
                    callback=self._on_sdf_param_changed,
                )
                dpg.add_checkbox(
                    label="Hide Mesh",
                    tag="chk_sdf_hide_mesh",
                    default_value=bool(cfg.hide_original_mesh),
                    callback=self._on_sdf_param_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Mode:")
                dpg.add_combo(
                    items=modes,
                    default_value=str(cfg.mode.value),
                    tag="combo_sdf_mode",
                    width=286,
                    callback=self._on_sdf_param_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Min SDF:")
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_min",
                    default_value=float(cfg.min_val) if cfg.min_val is not None else -20.0,
                    min_value=-50.0,
                    max_value=50.0,
                    format="%.2f mm",
                    width=268,
                    callback=self._on_sdf_range_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Max SDF:")
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_max",
                    default_value=float(cfg.max_val) if cfg.max_val is not None else 0.0,
                    min_value=-50.0,
                    max_value=50.0,
                    format="%.2f mm",
                    width=268,
                    callback=self._on_sdf_range_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Interior (<= 0)",
                    width=112,
                    callback=lambda: self._on_sdf_range_preset("interior"),
                )
                dpg.add_button(
                    label="Near Surface",
                    width=112,
                    callback=lambda: self._on_sdf_range_preset("surface"),
                )
                dpg.add_button(
                    label="Full Range",
                    width=112,
                    callback=lambda: self._on_sdf_range_preset("full"),
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Opacity:")
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_opacity",
                    default_value=float(cfg.opacity),
                    min_value=0.05,
                    max_value=1.0,
                    format="%.2f",
                    width=268,
                    callback=self._on_sdf_param_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Opaque <=",
                    tag="chk_sdf_opaque_thr",
                    default_value=bool(cfg.opaque_threshold_enabled),
                    callback=self._on_sdf_param_changed,
                )
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_opaque_thr",
                    default_value=float(cfg.opaque_threshold),
                    min_value=-50.0,
                    max_value=50.0,
                    format="%.2f mm",
                    width=242,
                    callback=self._on_sdf_param_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Res:")
                dpg.add_slider_int(
                    label="",
                    tag="slider_sdf_res",
                    default_value=int(cfg.resolution),
                    min_value=16,
                    max_value=128,
                    width=126,
                    callback=self._on_sdf_param_changed,
                )
                dpg.add_text("Iso:")
                dpg.add_slider_int(
                    label="",
                    tag="slider_sdf_iso_levels",
                    default_value=int(cfg.iso_levels),
                    min_value=1,
                    max_value=16,
                    width=138,
                    callback=self._on_sdf_param_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Pt:")
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_point_size",
                    default_value=float(cfg.point_size),
                    min_value=1.5,
                    max_value=10.0,
                    format="%.1f px",
                    width=126,
                    callback=self._on_sdf_param_changed,
                )
                dpg.add_text("Stride:")
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_stride",
                    default_value=float(cfg.streamline_stride),
                    min_value=0.5,
                    max_value=6.0,
                    format="%.1f",
                    width=124,
                    callback=self._on_sdf_param_changed,
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Show Local Minima",
                    tag="chk_sdf_hessian_minima",
                    default_value=bool(cfg.show_hessian_minima),
                    callback=self._on_sdf_param_changed,
                )
                dpg.add_text("Size:")
                dpg.add_slider_float(
                    label="",
                    tag="slider_sdf_hessian_pt_size",
                    default_value=float(cfg.hessian_point_size),
                    min_value=1.5,
                    max_value=16.0,
                    format="%.1f px",
                    width=132,
                    callback=self._on_sdf_param_changed,
                )
            with dpg.tooltip("chk_sdf_hessian_minima"):
                dpg.add_text("Highlights interior SDF local minima/ridges:\nGold = Sphere, Cyan = Cylinder, Magenta = Plane")

            dpg.add_text(
                "SDF: Disabled (select an object or inspect full scene AABB).",
                tag="text_sdf_status",
                color=(170, 220, 255, 255),
                wrap=self._register_responsive_wrap("text_sdf_status"),
            )

    def _get_sdf_config(self) -> SDFInspectionConfig:
        return self.renderer.get_sdf_inspection_config()

    def _sync_config_from_sdf_ui(self, *, update_range_values: bool = False) -> SDFInspectionConfig:
        cfg = self._get_sdf_config()
        if dpg.does_item_exist("chk_sdf_enable"):
            cfg.enabled = bool(dpg.get_value("chk_sdf_enable"))
        if dpg.does_item_exist("chk_sdf_slice"):
            cfg.slice_with_live_slicer = bool(dpg.get_value("chk_sdf_slice"))
        if dpg.does_item_exist("chk_sdf_hide_mesh"):
            cfg.hide_original_mesh = bool(dpg.get_value("chk_sdf_hide_mesh"))
        if dpg.does_item_exist("combo_sdf_mode"):
            raw_mode = str(dpg.get_value("combo_sdf_mode"))
            for m in SDFDisplayMode:
                if m.value == raw_mode:
                    cfg.mode = m
                    break
        if dpg.does_item_exist("slider_sdf_opacity"):
            cfg.opacity = float(dpg.get_value("slider_sdf_opacity"))
        if dpg.does_item_exist("chk_sdf_opaque_thr"):
            cfg.opaque_threshold_enabled = bool(dpg.get_value("chk_sdf_opaque_thr"))
        if dpg.does_item_exist("slider_sdf_opaque_thr"):
            cfg.opaque_threshold = float(dpg.get_value("slider_sdf_opaque_thr"))
        if dpg.does_item_exist("slider_sdf_res"):
            cfg.resolution = int(dpg.get_value("slider_sdf_res"))
        if dpg.does_item_exist("slider_sdf_iso_levels"):
            cfg.iso_levels = int(dpg.get_value("slider_sdf_iso_levels"))
        if dpg.does_item_exist("slider_sdf_point_size"):
            cfg.point_size = float(dpg.get_value("slider_sdf_point_size"))
        if dpg.does_item_exist("slider_sdf_hessian_pt_size"):
            cfg.hessian_point_size = float(dpg.get_value("slider_sdf_hessian_pt_size"))
        if dpg.does_item_exist("slider_sdf_stride"):
            cfg.streamline_stride = float(dpg.get_value("slider_sdf_stride"))
        if dpg.does_item_exist("chk_sdf_hessian_minima"):
            cfg.show_hessian_minima = bool(dpg.get_value("chk_sdf_hessian_minima"))
        if update_range_values:
            if dpg.does_item_exist("slider_sdf_min"):
                cfg.min_val = float(dpg.get_value("slider_sdf_min"))
            if dpg.does_item_exist("slider_sdf_max"):
                cfg.max_val = float(dpg.get_value("slider_sdf_max"))
        return cfg

    def _save_sdf_editor_settings(self, cfg: SDFInspectionConfig, sender: Optional[str] = None) -> None:
        """Persist modified SDF Inspection control(s) into workspace/global editor settings."""
        if not hasattr(self, "_save_editor_setting"):
            return
        sender_map = {
            "chk_sdf_enable": ("sdf_enabled", bool(cfg.enabled)),
            "chk_sdf_slice": ("sdf_slice_with_slicer", bool(cfg.slice_with_live_slicer)),
            "chk_sdf_hide_mesh": ("sdf_hide_mesh", bool(cfg.hide_original_mesh)),
            "combo_sdf_mode": ("sdf_mode", str(cfg.mode.value)),
            "slider_sdf_opacity": ("sdf_opacity", round(float(cfg.opacity), 4)),
            "chk_sdf_opaque_thr": ("sdf_opaque_threshold_enabled", bool(cfg.opaque_threshold_enabled)),
            "slider_sdf_opaque_thr": ("sdf_opaque_threshold", round(float(cfg.opaque_threshold), 4)),
            "slider_sdf_res": ("sdf_resolution", int(cfg.resolution)),
            "slider_sdf_iso_levels": ("sdf_iso_levels", int(cfg.iso_levels)),
            "slider_sdf_point_size": ("sdf_point_size", round(float(cfg.point_size), 2)),
            "slider_sdf_hessian_pt_size": ("sdf_hessian_point_size", round(float(cfg.hessian_point_size), 2)),
            "slider_sdf_stride": ("sdf_streamline_stride", round(float(cfg.streamline_stride), 2)),
            "chk_sdf_hessian_minima": ("sdf_show_hessian_minima", bool(cfg.show_hessian_minima)),
        }
        if sender in sender_map:
            k, v = sender_map[sender]
            self._save_editor_setting(k, v)
        else:
            self._save_editor_setting("sdf_min_val", round(float(cfg.min_val), 4) if cfg.min_val is not None else None)
            self._save_editor_setting("sdf_max_val", round(float(cfg.max_val), 4) if cfg.max_val is not None else None)

    def _on_sdf_param_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        was_enabled = bool(self._get_sdf_config().enabled)
        cfg = self._sync_config_from_sdf_ui(update_range_values=False)
        # First time enabling: default to Interior (<= 0) so opaque/transparent modes show the solid interior immediately
        if cfg.enabled and not was_enabled and cfg.min_val is None and cfg.max_val is None:
            cfg.max_val = 0.0
        self._save_sdf_editor_settings(cfg, sender=sender)
        if not cfg.enabled and not cfg.show_hessian_minima and dpg.does_item_exist("text_sdf_status"):
            dpg.set_value("text_sdf_status", "SDF: Disabled (select an object or inspect full scene AABB).")
        self.renderer.mark_dirty(reload_geometry=False)

    def _on_sdf_range_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        cfg = self._sync_config_from_sdf_ui(update_range_values=True)
        if cfg.min_val is not None and cfg.max_val is not None and cfg.min_val > cfg.max_val:
            if sender == "slider_sdf_min":
                cfg.max_val = cfg.min_val
                if dpg.does_item_exist("slider_sdf_max"):
                    dpg.set_value("slider_sdf_max", cfg.max_val)
            else:
                cfg.min_val = cfg.max_val
                if dpg.does_item_exist("slider_sdf_min"):
                    dpg.set_value("slider_sdf_min", cfg.min_val)
        self._save_sdf_editor_settings(cfg, sender=None)
        self.renderer.mark_dirty(reload_geometry=False)

    def _on_sdf_range_preset(self, preset: str) -> None:
        cfg = self._get_sdf_config()
        data = getattr(self.renderer, "last_sdf_render_data", None)
        a_min = float(data.actual_min) if data is not None else -20.0
        a_max = float(data.actual_max) if data is not None else 20.0

        if preset == "interior":
            lo, hi = a_min, min(0.0, a_max)
        elif preset == "surface":
            span = max(2.0, 0.15 * (a_max - a_min))
            lo, hi = max(a_min, -span), min(a_max, span)
        else:
            lo, hi = a_min, a_max

        cfg.min_val = lo
        cfg.max_val = hi
        if dpg.does_item_exist("slider_sdf_min"):
            dpg.set_value("slider_sdf_min", lo)
        if dpg.does_item_exist("slider_sdf_max"):
            dpg.set_value("slider_sdf_max", hi)
        self._save_sdf_editor_settings(cfg, sender=None)
        self.renderer.mark_dirty(reload_geometry=False)

    def _poll_sdf_inspector_ui(self) -> None:
        """Keep SDF min/max/threshold sliders clamped to the active target's actual SDF range."""
        cfg = self._get_sdf_config()
        if not cfg.enabled:
            return
        data = getattr(self.renderer, "last_sdf_render_data", None)
        if data is None:
            return

        bounds_sig = (round(data.actual_min, 2), round(data.actual_max, 2), data.target_name, data.grid_shape)
        if bounds_sig != getattr(self, "_sdf_ui_last_bounds_sig", None):
            self._sdf_ui_last_bounds_sig = bounds_sig
            a_min = float(data.actual_min)
            a_max = float(data.actual_max) if data.actual_max > data.actual_min + 1e-4 else (a_min + 1.0)
            for tag in ("slider_sdf_min", "slider_sdf_max", "slider_sdf_opaque_thr"):
                if dpg.does_item_exist(tag):
                    dpg.configure_item(tag, min_value=a_min, max_value=a_max)
            if dpg.does_item_exist("slider_sdf_min"):
                dpg.set_value("slider_sdf_min", float(data.effective_min))
            if dpg.does_item_exist("slider_sdf_max"):
                dpg.set_value("slider_sdf_max", float(data.effective_max))
            if dpg.does_item_exist("slider_sdf_opaque_thr"):
                cur_thr = float(dpg.get_value("slider_sdf_opaque_thr"))
                dpg.set_value("slider_sdf_opaque_thr", max(a_min, min(a_max, cur_thr)))

        status_sig = (bounds_sig, round(data.effective_min, 2), round(data.effective_max, 2), round(data.build_ms, 1))
        if status_sig != getattr(self, "_sdf_ui_last_status_sig", None):
            self._sdf_ui_last_status_sig = status_sig
            if dpg.does_item_exist("text_sdf_status"):
                gx, gy, gz = data.grid_shape
                dpg.set_value(
                    "text_sdf_status",
                    f"{data.target_name} ({gx}x{gy}x{gz}) | Range: [{data.actual_min:.1f}, {data.actual_max:.1f}] mm | {data.build_ms:.1f} ms",
                )


__all__ = ["SDFInspectorPanelMixin"]
