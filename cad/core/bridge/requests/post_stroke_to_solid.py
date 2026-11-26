"""POST /scratchpad/to_solid — queue sweeping a stroke into a solid tube CADPart."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostStrokeToSolidRequest(BridgeRequest):
    method = "POST"
    paths = ("/scratchpad/to_solid", "/scratchpad/sweep")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        idx = int(ctx.data.get("stroke_index", -1))
        radius = float(ctx.data.get("radius", 2.5))
        segments = int(ctx.data.get("segments", 16))
        ctx.bridge.queue_action({
            "type": "stroke_to_solid",
            "stroke_index": idx,
            "radius": radius,
            "segments": segments,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "stroke_to_solid",
            "stroke_index": idx,
            "radius": radius,
            "segments": segments,
        }
