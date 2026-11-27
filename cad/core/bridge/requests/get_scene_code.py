"""GET /scene/code — return Python source code of the active scene."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetSceneCodeRequest(BridgeRequest):
    method = "GET"
    paths = ("/scene/code", "/code")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        entry = ctx.bridge.get_active_scene_entry()
        if entry is not None:
            code_text = entry.get_code() if hasattr(entry, "get_code") else None
            return HTTPStatus.OK, {
                "status": "ok",
                "name": getattr(entry, "display_name", str(entry)),
                "key": getattr(entry, "key", str(entry)),
                "source": "memory" if getattr(entry, "file_path", None) is None else "file",
                "file_path": str(entry.file_path) if getattr(entry, "file_path", None) else None,
                "code": code_text,
            }
        return HTTPStatus.NOT_FOUND, {"status": "error", "error": "No active scene loaded"}
