"""GET /analysis/print_check — run 3D printability analysis on active model."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetPrintCheckRequest(BridgeRequest):
    method = "GET"
    paths = ("/analysis/print_check", "/print_check", "/printability")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        model = ctx.bridge.get_active_model()
        from ...analysis import analyze_printability

        bed = ctx.query.get("bed", ["bambu"])[0]
        details = ctx.query.get("details", ["false"])[0].lower() in ("1", "true", "yes")
        if model is not None:
            report = analyze_printability(model, bed_spec=bed, detailed=details)
            return HTTPStatus.OK, report.to_dict()
        return HTTPStatus.NOT_FOUND, {"error": "No model active"}
