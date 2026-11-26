"""POST /measure — queue adding or clearing 3D measurements."""

from __future__ import annotations

import math
from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostMeasureRequest(BridgeRequest):
    method = "POST"
    paths = ("/measure", "/measurement")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        action_type = ctx.data.get("action", "add")
        if action_type == "clear":
            ctx.bridge.queue_action({"type": "clear_measurements"})
            return HTTPStatus.OK, {"status": "queued", "action": "clear_measurements"}

        p1 = ctx.data.get("point1", [0, 0, 0])
        p2 = ctx.data.get("point2", [0, 0, 0])
        ctx.bridge.queue_action({"type": "add_measurement", "point1": p1, "point2": p2})
        dist = math.dist(p1, p2)
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "add_measurement",
            "point1": p1,
            "point2": p2,
            "distance_mm": round(dist, 3),
        }
