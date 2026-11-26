"""POST /object/scale — queue scaling a selected or named object."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostScaleRequest(BridgeRequest):
    method = "POST"
    paths = ("/object/scale", "/scale")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("name")
        factor = ctx.data.get("factor") or ctx.data.get("scale", [1, 1, 1])
        ctx.bridge.queue_action({"type": "scale_object", "name": target_name, "scale": factor})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "scale_object",
            "name": target_name,
            "scale": factor,
        }
