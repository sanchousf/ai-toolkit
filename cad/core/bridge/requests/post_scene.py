"""POST /scene — queue switching to a named scene."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostSceneRequest(BridgeRequest):
    method = "POST"
    paths = ("/scene",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        scene_name = ctx.data.get("scene") or ctx.data.get("name")
        if not scene_name:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'scene' or 'name' parameter in JSON payload"}
        ctx.bridge.queue_action({"type": "switch_scene", "scene": str(scene_name)})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "switch_scene",
            "scene": scene_name,
        }
