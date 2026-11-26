"""POST /scratchpad/color — queue setting active stroke color or recoloring a stroke."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostStrokeColorRequest(BridgeRequest):
    method = "POST"
    paths = ("/scratchpad/color", "/drawings/color", "/color")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        color_val = ctx.data.get("color") or ctx.data.get("value") or "yellow"
        stroke_idx = ctx.data.get("stroke_index", None)
        ctx.bridge.queue_action({"type": "set_stroke_color", "color": color_val, "stroke_index": stroke_idx})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "set_stroke_color",
            "color": color_val,
            "stroke_index": stroke_idx,
        }
