"""POST /scratchpad/to_polyline — queue converting a stroke into a PolylineModel."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostStrokeToPolylineRequest(BridgeRequest):
    method = "POST"
    paths = ("/scratchpad/to_polyline", "/scratchpad/polyline")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        idx = int(ctx.data.get("stroke_index", -1))
        thickness = float(ctx.data.get("thickness", 1.5))
        ctx.bridge.queue_action({
            "type": "stroke_to_polyline",
            "stroke_index": idx,
            "thickness": thickness,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "stroke_to_polyline",
            "stroke_index": idx,
            "thickness": thickness,
        }
