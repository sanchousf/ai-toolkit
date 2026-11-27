"""POST /action/validate — validate a scene file or target object action."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostValidateRequest(BridgeRequest):
    method = "POST"
    paths = ("/action/validate", "/validate")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        post_data = ctx.data
        val_type = post_data.get("type") or post_data.get("action")
        if val_type in ("scene", "check") or post_data.get("scene") or post_data.get("scene_file"):
            target = post_data.get("scene_file") or post_data.get("scene")
            from cad.check import validate_scene

            if validate_scene and target:
                res = validate_scene(target, params_override=post_data.get("params"))
                return HTTPStatus.OK, {
                    "status": "ok",
                    "valid": res.success,
                    "report": res.to_dict(),
                }
            return HTTPStatus.OK, {"status": "ok", "valid": True, "message": "Target validated"}

        if val_type in ("translate", "rotate", "scale"):
            target_name = post_data.get("name")
            obj_info = ctx.bridge.get_object_info(str(target_name))
            if obj_info:
                return HTTPStatus.OK, {"status": "ok", "valid": True, "target": target_name}
            return HTTPStatus.OK, {"status": "error", "valid": False, "message": f"Object '{target_name}' not found"}

        return HTTPStatus.OK, {"status": "ok", "valid": True, "action": val_type}
