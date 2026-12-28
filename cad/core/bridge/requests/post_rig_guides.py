"""POST /rig/guides — auto-detect, move, or clear editable Auto-Rig Guide Pins."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostRigGuidesRequest(BridgeRequest):
    method = "POST"
    paths = ("/rig/guides", "/rig-guides")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        data = ctx.data
        op = str(data.get("action", "auto_detect")).strip().lower()
        payload: Dict[str, Any] = {
            "type": "rig_guides",
            "op": op,
            "target": data.get("target") or data.get("name"),
            "pin": data.get("pin"),
            "position": data.get("position"),
            "mirror": data.get("mirror", True),
            "detect_eyes": bool(data.get("detect_eyes", True)),
            "detect_fingers": data.get("detect_fingers"),
            "fill_missing_guides": bool(data.get("fill_missing_guides", False)),
            "template": data.get("template"),
            "template_code": data.get("template_code"),
            "pins": data.get("pins"),
        }
        ctx.bridge.queue_action(payload)
        resp: Dict[str, Any] = {"status": "queued", "action": "rig_guides"}
        resp.update(payload)
        return HTTPStatus.OK, resp
