"""GET /analysis/skeleton_graph — extract pose-agnostic geodesic curve-skeleton, tips, junctions & bends."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetSkeletonGraphRequest(BridgeRequest):
    method = "GET"
    paths = ("/analysis/skeleton_graph", "/skeleton_graph", "/skeleton-graph")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.query.get("target", [None])[0] or ctx.query.get("name", [None])[0]
        model = None
        if target_name:
            model = ctx.bridge._find_object_by_name(ctx.bridge.get_active_model(), target_name)
        if model is None:
            model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No model active"}

        num_bands = int(ctx.query.get("bands", [24])[0])
        min_branch_ratio = float(ctx.query.get("min_branch_ratio", [0.18])[0])
        max_extremities = int(ctx.query.get("max_extremities", [12])[0])
        bend_angle_deg = float(ctx.query.get("bend_angle", [18.0])[0])

        try:
            from ...analysis.anatomy import extract_skeleton_graph

            report = extract_skeleton_graph(
                model,
                num_bands=num_bands,
                min_branch_ratio=min_branch_ratio,
                max_extremities=max_extremities,
                bend_angle_deg=bend_angle_deg,
            )
            return HTTPStatus.OK, report.to_dict()
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
