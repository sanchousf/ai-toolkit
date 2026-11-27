"""GET /analysis/topology — run deep topology diagnostics on active model or named object."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetTopologyRequest(BridgeRequest):
    method = "GET"
    paths = ("/analysis/topology", "/diagnostics/topology", "/topology")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_obj_name = ctx.query.get("target", [None])[0] or ctx.query.get("name", [None])[0]
        model = None
        if target_obj_name:
            model = ctx.bridge._find_object_by_name(ctx.bridge.get_active_model(), target_obj_name)
        if model is None:
            model = ctx.bridge.get_active_model()
        if model is not None:
            from ...analysis.topology import analyze_topology

            min_deb = float(ctx.query.get("min_debris", [1.0])[0])
            report = analyze_topology(model, min_debris_volume=min_deb)
            return HTTPStatus.OK, report.to_dict()
        return HTTPStatus.NOT_FOUND, {"error": "No model active"}
