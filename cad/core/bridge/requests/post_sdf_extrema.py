"""POST /sdf/extrema — extract global/local SDF minima, maxima, saddles, and Hessian medial points."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from ...analysis.sdf_inspection import extract_target_sdf_extrema
from .base import BridgeRequest, RequestContext


class PostSDFExtremaRequest(BridgeRequest):
    method = "POST"
    paths = ("/sdf/extrema", "/sdf/minima", "/sdf/maxima")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No active model"}

        target_name = ctx.data.get("target") or ctx.data.get("object")
        target: Any = model
        if target_name:
            found = ctx.bridge._find_object_by_name(model, str(target_name))
            if found is None:
                return HTTPStatus.NOT_FOUND, {"error": f"Object '{target_name}' not found"}
            target = found

        default_kind = "all"
        if ctx.path == "/sdf/minima":
            default_kind = "minima"
        elif ctx.path == "/sdf/maxima":
            default_kind = "maxima"

        kind = str(ctx.data.get("kind", default_kind))
        resolution = int(ctx.data.get("resolution", 28))
        stride = float(ctx.data.get("stride", 1.0))
        settle_iters = int(ctx.data.get("settle_iters", 10))
        min_val = float(ctx.data["min_val"]) if ctx.data.get("min_val") is not None else None
        max_val = float(ctx.data["max_val"]) if ctx.data.get("max_val") is not None else None
        max_points = int(ctx.data.get("max_points", 250))

        try:
            result = extract_target_sdf_extrema(
                target,
                resolution=resolution,
                kind=kind,
                stride=stride,
                settle_iters=settle_iters,
                min_val=min_val,
                max_val=max_val,
                max_points=max_points,
            )
            return HTTPStatus.OK, result
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"SDF extrema extraction failed: {e}"}
