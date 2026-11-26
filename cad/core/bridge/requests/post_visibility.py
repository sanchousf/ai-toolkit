"""POST /visibility, /hide, /show — queue changing object visibility."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostVisibilityRequest(BridgeRequest):
    method = "POST"
    paths = ("/visibility", "/hide", "/show")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("name") or ctx.data.get("target")
        if not target_name:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'name' parameter in JSON payload"}
        vis = ctx.data.get("visible", False if ctx.path == "/hide" else True)
        ctx.bridge.queue_action({"type": "set_visibility", "name": str(target_name), "visible": bool(vis)})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "set_visibility",
            "name": target_name,
            "visible": bool(vis),
        }
