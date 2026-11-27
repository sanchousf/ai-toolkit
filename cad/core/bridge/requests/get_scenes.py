"""GET /scenes — return active and available scene names."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetScenesRequest(BridgeRequest):
    method = "GET"
    paths = ("/scenes",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, {
            "active_scene": snapshot.get("active_scene"),
            "available_scenes": snapshot.get("available_scenes", []),
        }
