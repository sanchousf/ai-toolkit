"""GET /scratchpad/color — return active stroke color and available palette."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetStrokeColorRequest(BridgeRequest):
    method = "GET"
    paths = ("/scratchpad/color", "/drawings/color", "/color")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        drawings = snapshot.get("drawings", {})
        return HTTPStatus.OK, {
            "active_stroke_color": drawings.get("active_stroke_color", [255, 215, 0, 255]),
            "active_color_name": drawings.get("active_color_name", "yellow"),
            "available_palette": drawings.get("available_palette", {}),
        }
