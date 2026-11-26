"""POST /select — queue selecting an object by name."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostSelectRequest(BridgeRequest):
    method = "POST"
    paths = ("/select",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("name") or ctx.data.get("target")
        if not target_name:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'name' parameter in JSON payload"}
        ctx.bridge.queue_action({"type": "select_object", "name": str(target_name)})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "select_object",
            "name": target_name,
        }
