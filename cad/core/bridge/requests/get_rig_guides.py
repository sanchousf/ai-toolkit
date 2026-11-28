"""GET /rig/guides — inspect active (or auto-detected) editable Auto-Rig Guide Pins."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetRigGuidesRequest(BridgeRequest):
    method = "GET"
    paths = ("/rig/guides", "/rig-guides", "/analysis/rig_guides")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        app = ctx.bridge.app
        renderer = getattr(app, "renderer", None) if app is not None else None
        guides = getattr(renderer, "rig_guides", None) if renderer is not None else None

        auto_param = str(ctx.query.get("auto", ["0"])[0]).lower() in ("1", "true", "yes")
        if guides is None and auto_param:
            target_name = ctx.query.get("target", [None])[0]
            model = ctx.bridge.get_active_model()
            if target_name and model is not None:
                found = ctx.bridge._find_object_by_name(model, target_name)
                if found is not None:
                    model = found
            if model is None:
                return HTTPStatus.NOT_FOUND, {"error": "No model active"}
            try:
                from ...rigging.auto_rig import auto_detect_humanoid_guides

                guides = auto_detect_humanoid_guides(model)
            except Exception as e:
                return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}

        if guides is None:
            return HTTPStatus.OK, {
                "active": False,
                "pins": {},
                "message": "No active rig guides. Run 'cad-bridge rig-guides auto' or click '1. Auto Guides'.",
            }

        data = guides.to_dict()
        data["active"] = True
        return HTTPStatus.OK, data
