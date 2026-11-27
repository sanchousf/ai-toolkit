"""POST /deselect — queue clearing object selection."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostDeselectRequest(BridgeRequest):
    method = "POST"
    paths = ("/deselect",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        ctx.bridge.queue_action({"type": "deselect"})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "deselect",
        }
