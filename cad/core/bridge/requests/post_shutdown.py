"""POST /shutdown — cleanly stop a running CAD viewer (headless or GUI)."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostShutdownRequest(BridgeRequest):
    method = "POST"
    paths = ("/shutdown", "/close", "/exit")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        ctx.bridge.request_shutdown()
        return HTTPStatus.OK, {
            "status": "shutting_down",
            "port": ctx.bridge.port,
            "mode": getattr(ctx.bridge, "mode", "gui"),
        }
