"""POST /sdf/probe — probe SDF value, gradient, Laplacian, and Hessian shape at 3D point(s)."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from ...analysis.sdf_inspection import probe_target_sdf
from .base import BridgeRequest, RequestContext


class PostSDFProbeRequest(BridgeRequest):
    method = "POST"
    paths = ("/sdf/probe",)

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No active model"}

        points = ctx.data.get("points")
        if points is None:
            points = ctx.data.get("point")
        if points is None:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'points' (or 'point') coordinate(s) for SDF probe"}

        target_name = ctx.data.get("target") or ctx.data.get("object")
        target: Any = model
        if target_name:
            found = ctx.bridge._find_object_by_name(model, str(target_name))
            if found is None:
                return HTTPStatus.NOT_FOUND, {"error": f"Object '{target_name}' not found"}
            target = found

        resolution = int(ctx.data.get("resolution", 32))
        include_hessian = bool(ctx.data.get("include_hessian", True))

        try:
            result = probe_target_sdf(
                target,
                points,
                resolution=resolution,
                include_hessian=include_hessian,
            )
            return HTTPStatus.OK, result
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"SDF probe failed: {e}"}
