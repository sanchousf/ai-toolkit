"""POST /reload — queue reloading the active scene."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostReloadRequest(BridgeRequest):
    method = "POST"
    paths = ("/reload",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        force = bool(ctx.data.get("force", True))
        reset_camera = bool(ctx.data.get("reset_camera", False))
        ctx.bridge.queue_action({"type": "reload", "force": force, "reset_camera": reset_camera})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "reload",
            "force": force,
            "reset_camera": reset_camera,
        }
