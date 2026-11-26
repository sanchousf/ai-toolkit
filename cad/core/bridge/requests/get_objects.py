"""GET /objects — return flat list of scene objects."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetObjectsRequest(BridgeRequest):
    method = "GET"
    paths = ("/objects",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, {
            "objects": snapshot.get("scene_objects", []),
        }
