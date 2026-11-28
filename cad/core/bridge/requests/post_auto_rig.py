"""POST /rig/auto_rig — build & skin a full humanoid rig from active or provided Guide Pins."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostAutoRigRequest(BridgeRequest):
    method = "POST"
    paths = ("/rig/auto_rig", "/auto_rig", "/auto-rig")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        data = ctx.data
        method = str(data.get("weight_method", data.get("method", "voxel"))).strip().lower()
        if method not in ("voxel", "heat", "geodesic", "distance"):
            return HTTPStatus.BAD_REQUEST, {
                "error": f"Unknown weight_method '{method}'. Use 'voxel', 'heat', 'geodesic', or 'distance'."
            }
        payload: Dict[str, Any] = {
            "type": "auto_rig",
            "target": data.get("target") or data.get("name"),
            "weight_method": method,
            "include_fingers": bool(data.get("include_fingers", True)),
            "voxel_res": int(data.get("voxel_res", 56)),
            "guides": data.get("guides"),
            "clear_guides": bool(data.get("clear_guides", True)),
        }
        ctx.bridge.queue_action(payload)
        resp: Dict[str, Any] = {"status": "queued", "action": "auto_rig"}
        resp.update(payload)
        return HTTPStatus.OK, resp
