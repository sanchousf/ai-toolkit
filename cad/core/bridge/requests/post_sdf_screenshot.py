"""POST /sdf/screenshot — render an offscreen OpenGL PNG/JPEG snapshot with SDF inspection overlay."""

from __future__ import annotations

from dataclasses import replace
from http import HTTPStatus
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ...analysis.sdf_inspection import (
    SDFInspectionConfig,
    render_sdf_screenshot_to_file,
    resolve_sdf_display_mode,
)
from .base import BridgeRequest, RequestContext


def _parse_axis_normal(axis: Any, flip: bool = False) -> np.ndarray:
    if isinstance(axis, str):
        a = axis.strip().upper()
        neg = a.startswith("-")
        if neg:
            a = a[1:]
        if a.startswith("X"):
            n = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        elif a.startswith("Y"):
            n = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if neg:
            n = -n
    else:
        n = np.asarray(axis, dtype=np.float32).reshape(3)
        norm = float(np.linalg.norm(n))
        if norm > 1e-8:
            n = n / norm
        else:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if flip:
        n = -n
    return n


class PostSDFScreenshotRequest(BridgeRequest):
    method = "POST"
    paths = ("/sdf/screenshot", "/sdf/snapshot")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No active model"}

        filepath = ctx.data.get("filepath") or ctx.data.get("path") or ctx.data.get("output")
        if not filepath:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'filepath' for SDF screenshot output"}

        target_name = ctx.data.get("target") or ctx.data.get("object")
        target: Any = model
        if target_name:
            found = ctx.bridge._find_object_by_name(model, str(target_name))
            if found is None:
                return HTTPStatus.NOT_FOUND, {"error": f"Object '{target_name}' not found"}
            target = found

        renderer = getattr(getattr(ctx.bridge, "app", None), "renderer", None)
        live_cfg = (
            renderer.get_sdf_inspection_config()
            if renderer is not None and hasattr(renderer, "get_sdf_inspection_config")
            else None
        )
        cfg = replace(live_cfg) if live_cfg is not None else SDFInspectionConfig(enabled=True)
        cfg.enabled = True

        try:
            if ctx.data.get("mode") is not None:
                cfg.mode = resolve_sdf_display_mode(ctx.data["mode"])
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}

        if ctx.data.get("resolution") is not None:
            cfg.resolution = max(8, min(128, int(ctx.data["resolution"])))
        if "min_val" in ctx.data:
            cfg.min_val = float(ctx.data["min_val"]) if ctx.data["min_val"] is not None else None
        if "max_val" in ctx.data:
            cfg.max_val = float(ctx.data["max_val"]) if ctx.data["max_val"] is not None else None
        if ctx.data.get("opacity") is not None:
            cfg.opacity = max(0.02, min(1.0, float(ctx.data["opacity"])))
        if ctx.data.get("opaque_threshold_enabled") is not None:
            cfg.opaque_threshold_enabled = bool(ctx.data["opaque_threshold_enabled"])
        if ctx.data.get("opaque_threshold") is not None:
            cfg.opaque_threshold = float(ctx.data["opaque_threshold"])
        if ctx.data.get("iso_levels") is not None:
            cfg.iso_levels = max(1, min(16, int(ctx.data["iso_levels"])))
        if ctx.data.get("point_size") is not None:
            cfg.point_size = max(1.0, min(16.0, float(ctx.data["point_size"])))
        if ctx.data.get("hessian_point_size") is not None:
            cfg.hessian_point_size = max(1.0, min(20.0, float(ctx.data["hessian_point_size"])))
        if ctx.data.get("streamline_stride") is not None:
            cfg.streamline_stride = max(0.5, float(ctx.data["streamline_stride"]))
        if ctx.data.get("slice_with_live_slicer") is not None:
            cfg.slice_with_live_slicer = bool(ctx.data["slice_with_live_slicer"])
        if ctx.data.get("hide_original_mesh") is not None:
            cfg.hide_original_mesh = bool(ctx.data["hide_original_mesh"])
        if ctx.data.get("show_hessian_minima") is not None:
            cfg.show_hessian_minima = bool(ctx.data["show_hessian_minima"])

        # Resolve optional slicing plane (explicit params override live renderer clip plane)
        clip_plane: Optional[Tuple[np.ndarray, float]] = None
        clip_enabled = False
        cap = bool(ctx.data.get("cap", True))
        if ctx.data.get("slice_axis") is not None or ctx.data.get("slice_offset") is not None:
            n_vec = _parse_axis_normal(
                ctx.data.get("slice_axis", "Z"),
                flip=bool(ctx.data.get("slice_flip", False)),
            )
            offset_val = float(ctx.data.get("slice_offset", 0.0))
            if bool(ctx.data.get("slice_flip", False)):
                offset_val = -offset_val
            clip_plane = (n_vec, offset_val)
            clip_enabled = bool(ctx.data.get("clip_enabled", True))
        elif renderer is not None:
            clip_plane = getattr(renderer, "clip_plane", None)
            clip_enabled = bool(getattr(renderer, "clip_plane_enabled", False))
            cap = bool(getattr(renderer, "cap_enabled", True))

        width = max(64, int(ctx.data.get("width", 800)))
        height = max(64, int(ctx.data.get("height", 600)))
        view = str(ctx.data.get("view", "iso"))
        render_mode = str(ctx.data.get("render_mode", "Shaded"))
        live_camera = getattr(renderer, "camera", None) if renderer is not None else None

        try:
            result = render_sdf_screenshot_to_file(
                filepath=filepath,
                model=model,
                target=target,
                config=cfg,
                clip_plane=clip_plane,
                clip_enabled=clip_enabled,
                cap=cap,
                view=view,
                width=width,
                height=height,
                render_mode=render_mode,
                live_camera=live_camera,
            )
            return HTTPStatus.OK, result
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"SDF screenshot failed: {e}"}
