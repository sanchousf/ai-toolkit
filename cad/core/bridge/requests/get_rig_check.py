"""GET /analysis/rig_check — validate skeletal bone containment, symmetry, and skinning weights."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetRigCheckRequest(BridgeRequest):
    method = "GET"
    paths = ("/analysis/rig_check", "/rig_check", "/rig-check", "/analysis/verify_rig")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.query.get("target", [None])[0] or ctx.query.get("name", [None])[0]
        model = None
        if target_name:
            model = ctx.bridge._find_object_by_name(ctx.bridge.get_active_model(), target_name)
        if model is None:
            model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No model active"}

        sym_tol = float(ctx.query.get("symmetry_tol", [2.0])[0])
        surf_tol = float(ctx.query.get("surface_tol", [0.25])[0])

        try:
            from ...analysis.anatomy import verify_rig

            report = verify_rig(
                model,
                symmetry_tolerance_mm=sym_tol,
                surface_tolerance_mm=surf_tol,
            )
            return HTTPStatus.OK, report.to_dict()
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
