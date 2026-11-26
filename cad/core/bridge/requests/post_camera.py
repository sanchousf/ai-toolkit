"""POST /camera — queue a camera control action."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostCameraRequest(BridgeRequest):
    method = "POST"
    paths = ("/camera",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        action_type = ctx.data.get("action", "reset")
        ctx.bridge.queue_action({"type": "camera", "action": action_type})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "camera",
            "camera_action": action_type,
        }
