"""POST /model/fill_cavity — queue cavity detection and fill/plug operation."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostFillCavityRequest(BridgeRequest):
    method = "POST"
    paths = ("/model/fill_cavity", "/fill_cavity", "/cavity/fill", "/cavity")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        post_data = ctx.data
        target_name = post_data.get("target") or post_data.get("name")
        close_holes = bool(post_data.get("close_internal_holes", True))
        overlap = float(post_data.get("buffer_overlap", 0.5))
        plug_only = bool(post_data.get("plug_only", False))
        algorithm = post_data.get("algorithm")
        auto_cap = bool(post_data.get("auto_cap", False))
        axis = str(post_data.get("axis", "Z"))
        step = float(post_data.get("step", 0.5))
        min_vol = float(post_data.get("min_volume", post_data.get("min_vol", 50.0)))
        min_c = post_data.get("min_coord", post_data.get("min_z"))
        max_c = post_data.get("max_coord", post_data.get("max_z"))
        if min_c is not None:
            min_c = float(min_c)
        if max_c is not None:
            max_c = float(max_c)

        action_payload = {
            "type": "fill_cavity",
            "target": target_name,
            "close_internal_holes": close_holes,
            "buffer_overlap": overlap,
            "plug_only": plug_only,
            "algorithm": algorithm,
            "auto_cap": auto_cap,
            "axis": axis,
            "step": step,
            "min_volume": min_vol,
            "min_coord": min_c,
            "max_coord": max_c,
        }
        ctx.bridge.queue_action(action_payload)
        resp_data: Dict[str, Any] = {"status": "queued", "action": "fill_cavity"}
        resp_data.update(action_payload)
        return HTTPStatus.OK, resp_data
