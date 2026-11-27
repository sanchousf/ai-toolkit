"""GET /scene/tree — return hierarchical scene graph tree."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetSceneTreeRequest(BridgeRequest):
    method = "GET"
    paths = ("/scene/tree", "/tree")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        return HTTPStatus.OK, ctx.bridge.get_scene_tree()
