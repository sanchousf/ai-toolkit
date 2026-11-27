"""POST /analysis/slice_center — project a 3D surface/query point to its cross-section centroid."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostSliceCenterRequest(BridgeRequest):
    method = "POST"
    paths = ("/analysis/slice_center", "/slice_center", "/slice-center")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.data.get("target") or ctx.data.get("name")
        model = None
        if target_name:
            model = ctx.bridge._find_object_by_name(ctx.bridge.get_active_model(), str(target_name))
        if model is None:
            model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No active model"}

        point = ctx.data.get("point")
        if point is None or not isinstance(point, (list, tuple)) or len(point) != 3:
            return HTTPStatus.BAD_REQUEST, {
                "error": "Missing or invalid 'point' (expected [x, y, z] list of 3 floats)"
            }

        normal = ctx.data.get("normal", (0.0, 0.0, 1.0))
        compute_sd = bool(ctx.data.get("compute_signed_distance", True))
        try:
            from ...analysis.slice import slice_center

            res = slice_center(
                model,
                point=[float(point[0]), float(point[1]), float(point[2])],
                normal=normal,
                compute_signed_distance=compute_sd,
            )
            return HTTPStatus.OK, res.to_dict()
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
