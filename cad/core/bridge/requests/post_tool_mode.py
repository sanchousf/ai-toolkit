"""POST /gizmo/mode, /tool — queue setting active viewport tool mode."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostToolModeRequest(BridgeRequest):
    method = "POST"
    paths = ("/gizmo/mode", "/tool")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        mode = ctx.data.get("mode") or ctx.data.get("tool_mode") or "select"
        ctx.bridge.queue_action({"type": "set_tool_mode", "mode": str(mode)})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "set_tool_mode",
            "mode": mode,
        }
