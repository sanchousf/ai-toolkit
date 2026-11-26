"""GET /measurements — return active 3D viewport measurements."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetMeasurementsRequest(BridgeRequest):
    method = "GET"
    paths = ("/measurements", "/measures")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        snapshot = ctx.bridge.get_snapshot()
        measurements = snapshot.get("measurements", [])
        return HTTPStatus.OK, {
            "measurements": measurements,
            "count": len(measurements),
        }
