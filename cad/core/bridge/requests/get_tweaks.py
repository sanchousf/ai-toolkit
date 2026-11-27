"""GET /tweaks — return recorded UI parameter tweaks."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetTweaksRequest(BridgeRequest):
    method = "GET"
    paths = ("/tweaks",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        return HTTPStatus.OK, {
            "ui_tweaks": snapshot.get("ui_tweaks", {}),
        }
