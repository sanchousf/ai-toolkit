"""POST /drawings/clear — queue clearing all 3D scratchpad drawings."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostClearDrawingsRequest(BridgeRequest):
    method = "POST"
    paths = ("/drawings/clear", "/clear_drawings", "/scratchpad/clear")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        ctx.bridge.queue_action({"type": "clear_drawings"})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "clear_drawings",
        }
