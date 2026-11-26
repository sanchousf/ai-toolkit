"""GET /status — return full viewer snapshot."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetStatusRequest(BridgeRequest):
    method = "GET"
    paths = ("", "/", "/status")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        return HTTPStatus.OK, ctx.bridge.get_snapshot()
