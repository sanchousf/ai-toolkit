"""POST /scene/code — queue injecting/updating an in-memory scene from Python code."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostSceneCodeRequest(BridgeRequest):
    method = "POST"
    paths = ("/scene/code", "/load_code")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        code_str = ctx.data.get("code")
        if not code_str:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'code' parameter in JSON payload"}
        name = ctx.data.get("name") or ctx.data.get("scene") or "in_memory_scene"
        reset_camera = bool(ctx.data.get("reset_camera", False))
        ctx.bridge.queue_action({
            "type": "load_scene_code",
            "code": code_str,
            "name": str(name),
            "reset_camera": reset_camera,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "load_scene_code",
            "name": name,
        }
