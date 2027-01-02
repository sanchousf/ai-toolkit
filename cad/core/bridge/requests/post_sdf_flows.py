"""POST /sdf/flows — trace 3D SDF gradient descent/ascent flow streamlines."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from ...analysis.sdf_inspection import extract_target_sdf_flows
from .base import BridgeRequest, RequestContext


class PostSDFFlowsRequest(BridgeRequest):
    method = "POST"
    paths = ("/sdf/flows", "/sdf/streamlines")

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

        seeds = ctx.data.get("seeds")
        direction = str(ctx.data.get("direction", "descent"))
        resolution = int(ctx.data.get("resolution", 28))
        stride = float(ctx.data.get("stride", 3.0))
        max_steps = int(ctx.data.get("max_steps", 32))
        min_val = float(ctx.data["min_val"]) if ctx.data.get("min_val") is not None else None
        max_val = float(ctx.data["max_val"]) if ctx.data.get("max_val") is not None else None
        max_paths = int(ctx.data.get("max_paths", 200))

        try:
            result = extract_target_sdf_flows(
                target,
                seeds=seeds,
                direction=direction,
                resolution=resolution,
                stride=stride,
                max_steps=max_steps,
                min_val=min_val,
                max_val=max_val,
                max_paths=max_paths,
            )
            return HTTPStatus.OK, result
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"SDF flow extraction failed: {e}"}
