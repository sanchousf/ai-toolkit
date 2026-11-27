"""POST /project/load — queue loading a project directory or scenes list."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostLoadProjectRequest(BridgeRequest):
    method = "POST"
    paths = ("/project/load", "/project/push", "/load_project")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        proj_path = ctx.data.get("path") or ctx.data.get("project_dir")
        scenes_payload = ctx.data.get("scenes")
        if not proj_path and not scenes_payload:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'path' or 'scenes' parameter in JSON payload"}
        default_scene = ctx.data.get("default_scene") or ctx.data.get("scene")
        replace = bool(ctx.data.get("replace", False))
        reset_camera = bool(ctx.data.get("reset_camera", False))
        ctx.bridge.queue_action({
            "type": "load_project",
            "path": proj_path,
            "scenes": scenes_payload,
            "default_scene": default_scene,
            "replace": replace,
            "reset_camera": reset_camera,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "load_project",
            "path": proj_path,
            "default_scene": default_scene,
            "replace": replace,
        }
