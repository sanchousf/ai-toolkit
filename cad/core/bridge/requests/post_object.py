"""POST /object — inspect complete geometry and properties of a named object."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostObjectRequest(BridgeRequest):
    method = "POST"
    paths = ("/object", "/get_object", "/inspect")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("name") or ctx.data.get("target")
        if not target_name:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'name' parameter in JSON payload"}
        obj_info = ctx.bridge.get_object_info(str(target_name))
        if obj_info is not None:
            return HTTPStatus.OK, {"status": "ok", "object": obj_info}
        return HTTPStatus.NOT_FOUND, {"error": f"Object '{target_name}' not found"}
