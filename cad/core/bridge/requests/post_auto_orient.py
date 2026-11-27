"""POST /analysis/auto_orient — queue finding optimal 3D print orientation."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostAutoOrientRequest(BridgeRequest):
    method = "POST"
    paths = ("/analysis/auto_orient", "/auto_orient")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        bed = ctx.data.get("bed_spec", "bambu")
        ctx.bridge.queue_action({"type": "auto_orient", "bed_spec": bed})
        return HTTPStatus.OK, {"status": "queued", "action": "auto_orient", "bed_spec": bed}
