"""POST /sdf/config — queue a live SDF inspection configuration update on the viewer main thread."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from ...analysis.sdf_inspection import resolve_sdf_display_mode
from .base import BridgeRequest, RequestContext

_ALLOWED_CONFIG_KEYS = (
    "enabled",
    "mode",
    "resolution",
    "min_val",
    "max_val",
    "opacity",
    "opaque_threshold_enabled",
    "opaque_threshold",
    "iso_levels",
    "point_size",
    "hessian_point_size",
    "streamline_stride",
    "slice_with_live_slicer",
    "hide_original_mesh",
    "show_hessian_minima",
)


class PostSDFConfigRequest(BridgeRequest):
    method = "POST"
    paths = ("/sdf/config", "/sdf/configure")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        payload: Dict[str, Any] = {"type": "set_sdf_inspection"}
        for key in _ALLOWED_CONFIG_KEYS:
            if key in ctx.data:
                payload[key] = ctx.data[key]

        if "mode" in payload and payload["mode"] is not None:
            try:
                payload["mode"] = resolve_sdf_display_mode(payload["mode"]).value
            except ValueError as e:
                return HTTPStatus.BAD_REQUEST, {"error": str(e)}

        ctx.bridge.queue_action(payload)
        return HTTPStatus.OK, {
            "status": "ok",
            "action": "set_sdf_inspection",
            "updated": {k: v for k, v in payload.items() if k != "type"},
        }
