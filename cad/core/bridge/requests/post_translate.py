"""POST /object/translate — queue translating a selected or named object."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostTranslateRequest(BridgeRequest):
    method = "POST"
    paths = ("/object/translate", "/translate")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("name")
        delta = ctx.data.get("delta", [0, 0, 0])
        ctx.bridge.queue_action({"type": "translate_object", "name": target_name, "delta": delta})
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "translate_object",
            "name": target_name,
            "delta": delta,
        }
