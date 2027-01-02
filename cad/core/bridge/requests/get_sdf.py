"""GET /sdf — inspect live SDF viewer configuration and target SDF summary statistics."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from ...analysis.sdf_inspection import summarize_target_sdf
from .base import BridgeRequest, RequestContext


def _config_to_dict(cfg: Any) -> Dict[str, Any]:
    return {
        "enabled": bool(getattr(cfg, "enabled", False)),
        "mode": getattr(getattr(cfg, "mode", None), "value", str(getattr(cfg, "mode", ""))),
        "resolution": int(getattr(cfg, "resolution", 28)),
        "min_val": getattr(cfg, "min_val", None),
        "max_val": getattr(cfg, "max_val", None),
        "opacity": float(getattr(cfg, "opacity", 0.35)),
        "opaque_threshold_enabled": bool(getattr(cfg, "opaque_threshold_enabled", False)),
        "opaque_threshold": float(getattr(cfg, "opaque_threshold", -2.0)),
        "iso_levels": int(getattr(cfg, "iso_levels", 4)),
        "point_size": float(getattr(cfg, "point_size", 4.0)),
        "hessian_point_size": float(getattr(cfg, "hessian_point_size", 7.0)),
        "streamline_stride": float(getattr(cfg, "streamline_stride", 3.0)),
        "slice_with_live_slicer": bool(getattr(cfg, "slice_with_live_slicer", True)),
        "hide_original_mesh": bool(getattr(cfg, "hide_original_mesh", False)),
        "show_hessian_minima": bool(getattr(cfg, "show_hessian_minima", False)),
    }


class GetSDFRequest(BridgeRequest):
    method = "GET"
    paths = ("/sdf", "/sdf/status", "/sdf/stats")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        renderer = getattr(getattr(ctx.bridge, "app", None), "renderer", None)
        cfg = (
            renderer.get_sdf_inspection_config()
            if renderer is not None and hasattr(renderer, "get_sdf_inspection_config")
            else None
        )
        resp: Dict[str, Any] = {
            "config": _config_to_dict(cfg) if cfg is not None else None,
        }

        target_vals = ctx.query.get("target") or ctx.query.get("object") or []
        target_name = target_vals[0] if target_vals else None
        res_vals = ctx.query.get("resolution") or []
        res_raw = res_vals[0] if res_vals else None
        resolution = int(res_raw) if res_raw is not None else (int(cfg.resolution) if cfg is not None else 28)

        model = ctx.bridge.get_active_model()
        if model is None:
            if ctx.path == "/sdf/stats":
                return HTTPStatus.NOT_FOUND, {"error": "No active model"}
            return HTTPStatus.OK, resp

        target: Any = model
        if target_name:
            found = ctx.bridge._find_object_by_name(model, target_name)
            if found is None:
                return HTTPStatus.NOT_FOUND, {"error": f"Object '{target_name}' not found"}
            target = found

        try:
            resp["stats"] = summarize_target_sdf(target, resolution=resolution)
            return HTTPStatus.OK, resp
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"SDF summary failed: {e}"}
