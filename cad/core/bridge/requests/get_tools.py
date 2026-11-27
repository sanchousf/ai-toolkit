"""GET /tools — return active viewport tool mode, gizmo, and grid state."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetToolsRequest(BridgeRequest):
    method = "GET"
    paths = ("/tools", "/tool")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, {
            "tool_mode": snapshot.get("tool_mode", "select"),
            "gizmo": snapshot.get("gizmo", {}),
            "grid": snapshot.get("grid", {}),
        }
