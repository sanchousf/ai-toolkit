"""GET /assembly/status — return assembly status metadata."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetAssemblyRequest(BridgeRequest):
    method = "GET"
    paths = ("/assembly/status", "/assembly")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, snapshot.get("assembly", {})
