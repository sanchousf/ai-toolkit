"""POST /object/rotate — queue rotating a selected or named object."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostRotateRequest(BridgeRequest):
    method = "POST"
    paths = ("/object/rotate", "/rotate")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("name")
        delta = ctx.data.get("delta", [0, 0, 0])
        ctx.bridge.queue_action({"type": "rotate_object", "name": target_name, "delta": delta})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "rotate_object",
            "name": target_name,
            "delta": delta,
        }
