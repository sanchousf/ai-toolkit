"""POST /section — queue enabling or clearing the section clipping plane."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostSectionRequest(BridgeRequest):
    method = "POST"
    paths = ("/section", "/clip", "/section_plane", "/clipping_plane")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        action_val = str(ctx.data.get("action", "")).lower()
        if action_val in ("clear", "reset") or ctx.data.get("clear"):
            ctx.bridge.queue_action({"type": "set_section_plane", "enabled": False})
            return HTTPStatus.OK, {"status": "queued", "action": "clear_section_plane"}

        axis = str(ctx.data.get("axis", "Z"))
        offset = float(ctx.data.get("offset", 0.0))
        flip = bool(ctx.data.get("flip", False))
        enabled = bool(ctx.data.get("enabled", True))
        ctx.bridge.queue_action({
            "type": "set_section_plane",
            "axis": axis,
            "offset": offset,
            "flip": flip,
            "enabled": enabled,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "set_section_plane",
            "axis": axis,
            "offset": offset,
            "flip": flip,
            "enabled": enabled,
        }
