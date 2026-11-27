"""GET /selected — return currently selected object details."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetSelectedRequest(BridgeRequest):
    method = "GET"
    paths = ("/selected",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, {
            "selected_object": snapshot.get("selected_object"),
        }
