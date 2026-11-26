"""GET /drawings — return 3D scratchpad stroke annotations."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetDrawingsRequest(BridgeRequest):
    method = "GET"
    paths = ("/drawings", "/annotations", "/scratchpad")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, snapshot.get("drawings", {"stroke_count": 0, "strokes": []})
