"""POST /assembly/explode — queue setting assembly exploded ratio."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostExplodeRequest(BridgeRequest):
    method = "POST"
    paths = ("/assembly/explode", "/explode")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        ratio = float(ctx.data.get("ratio", 0.0))
        ctx.bridge.queue_action({"type": "set_exploded_ratio", "ratio": ratio})
        return HTTPStatus.OK, {"status": "queued", "action": "set_exploded_ratio", "ratio": ratio}
