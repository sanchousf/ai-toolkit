"""GET /object — inspect complete geometry and properties of an object by name."""

from __future__ import annotations

import urllib.parse
from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetObjectRequest(BridgeRequest):
    method = "GET"
    paths = ("/object",)
    path_prefixes = ("/object/",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        if ctx.path == "/object":
            target_name = ctx.query.get("name", [""])[0]
        else:
            target_name = urllib.parse.unquote(ctx.path[len("/object/"):].strip())
        if not target_name:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'name' query parameter"}
        obj_info = ctx.bridge.get_object_info(target_name)
        if obj_info is not None:
            return HTTPStatus.OK, {"status": "ok", "object": obj_info}
        return HTTPStatus.NOT_FOUND, {"error": f"Object '{target_name}' not found"}
