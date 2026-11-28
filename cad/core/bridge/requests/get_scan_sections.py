"""GET /analysis/scan_sections — sweep cross-sections and anatomical landmarks across active model."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetScanSectionsRequest(BridgeRequest):
    method = "GET"
    paths = ("/analysis/scan_sections", "/scan_sections", "/scan-sections", "/analysis/anatomy")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        target_name = ctx.query.get("target", [None])[0] or ctx.query.get("name", [None])[0]
        model = None
        if target_name:
            model = ctx.bridge._find_object_by_name(ctx.bridge.get_active_model(), target_name)
        if model is None:
            model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No model active"}

        axis = str(ctx.query.get("axis", ["Z"])[0] or "Z")
        num_slices = int(ctx.query.get("slices", [20])[0])
        min_raw = ctx.query.get("min_coord", [None])[0]
        max_raw = ctx.query.get("max_coord", [None])[0]
        min_coord = float(min_raw) if min_raw is not None else None
        max_coord = float(max_raw) if max_raw is not None else None
        origin_raw = ctx.query.get("origin", [None])[0]
        origin = None
        if origin_raw:
            parts = [p.strip() for p in str(origin_raw).replace(";", ",").split(",") if p.strip()]
            if len(parts) != 3:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid origin '{origin_raw}', expected 'x,y,z'"}
            origin = [float(p) for p in parts]
        radius_raw = ctx.query.get("radius", [None])[0]
        radius_mm = float(radius_raw) if radius_raw is not None else None

        try:
            from ...analysis.anatomy import scan_sections

            report = scan_sections(
                model,
                axis=axis,
                num_slices=num_slices,
                min_coord=min_coord,
                max_coord=max_coord,
                origin=origin,
                radius_mm=radius_mm,
            )
            return HTTPStatus.OK, report.to_dict()
        except ValueError as e:
            return HTTPStatus.BAD_REQUEST, {"error": str(e)}
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
