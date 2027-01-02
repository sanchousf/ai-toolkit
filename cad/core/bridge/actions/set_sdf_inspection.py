"""Configure, enable, or disable live SDF inspection in the viewport."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from ...analysis.sdf_inspection import resolve_sdf_display_mode
from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SetSDFInspectionAction(BridgeAction):
    action_type = "set_sdf_inspection"
    aliases = ("sdf_config", "sdf")

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        renderer = getattr(app, "renderer", None) if app is not None else None
        if renderer is None or not hasattr(renderer, "get_sdf_inspection_config"):
            return

        cfg = renderer.get_sdf_inspection_config()
        if "enabled" in action and action["enabled"] is not None:
            cfg.enabled = bool(action["enabled"])
        if "mode" in action and action["mode"] is not None:
            cfg.mode = resolve_sdf_display_mode(action["mode"])
        if "resolution" in action and action["resolution"] is not None:
            cfg.resolution = max(8, min(128, int(action["resolution"])))
        if "min_val" in action:
            cfg.min_val = float(action["min_val"]) if action["min_val"] is not None else None
        if "max_val" in action:
            cfg.max_val = float(action["max_val"]) if action["max_val"] is not None else None
        if "opacity" in action and action["opacity"] is not None:
            cfg.opacity = max(0.02, min(1.0, float(action["opacity"])))
        if "opaque_threshold_enabled" in action and action["opaque_threshold_enabled"] is not None:
            cfg.opaque_threshold_enabled = bool(action["opaque_threshold_enabled"])
        if "opaque_threshold" in action and action["opaque_threshold"] is not None:
            cfg.opaque_threshold = float(action["opaque_threshold"])
        if "iso_levels" in action and action["iso_levels"] is not None:
            cfg.iso_levels = max(1, min(16, int(action["iso_levels"])))
        if "point_size" in action and action["point_size"] is not None:
            cfg.point_size = max(1.0, min(16.0, float(action["point_size"])))
        if "hessian_point_size" in action and action["hessian_point_size"] is not None:
            cfg.hessian_point_size = max(1.0, min(20.0, float(action["hessian_point_size"])))
        if "streamline_stride" in action and action["streamline_stride"] is not None:
            cfg.streamline_stride = max(0.5, float(action["streamline_stride"]))
        if "slice_with_live_slicer" in action and action["slice_with_live_slicer"] is not None:
            cfg.slice_with_live_slicer = bool(action["slice_with_live_slicer"])
        if "hide_original_mesh" in action and action["hide_original_mesh"] is not None:
            cfg.hide_original_mesh = bool(action["hide_original_mesh"])
        if "show_hessian_minima" in action and action["show_hessian_minima"] is not None:
            cfg.show_hessian_minima = bool(action["show_hessian_minima"])

        cache = getattr(renderer, "_sdf_inspection_cache", None)
        if cache is not None and hasattr(cache, "invalidate"):
            cache.invalidate()
        if hasattr(renderer, "mark_dirty"):
            renderer.mark_dirty(True)
        print(
            f"[CollabBridge] SDF inspection updated: enabled={cfg.enabled}, "
            f"mode='{cfg.mode.value}', res={cfg.resolution}"
        )
