"""GET /diagnostics/last-error — return latest recorded viewer/bridge error."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetLastErrorRequest(BridgeRequest):
    method = "GET"
    paths = ("/diagnostics/last-error", "/last-error", "/diagnostics")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        return HTTPStatus.OK, {"status": "ok", "last_error": ctx.bridge.get_last_error()}
