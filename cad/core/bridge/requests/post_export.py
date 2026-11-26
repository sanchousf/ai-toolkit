"""POST /export — export active model in memory (base64) or queue disk export."""

from __future__ import annotations

import base64
from pathlib import Path
from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostExportRequest(BridgeRequest):
    method = "POST"
    paths = ("/export", "/export_cad")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        post_data = ctx.data
        file_path = post_data.get("file_path")
        fmt = post_data.get("format") or (
            Path(file_path).suffix.lstrip(".")
            if file_path and file_path not in ("-", "memory")
            else "stl"
        )
        in_mem = bool(post_data.get("in_memory") or file_path in ("-", "memory", None))
        is_ascii = bool(
            post_data.get("ascii")
            or post_data.get("ascii_stl")
            or fmt in ("stl_ascii", "stla")
        )
        if in_mem and ctx.bridge.app and getattr(ctx.bridge.app, "active_scene", None):
            try:
                model = ctx.bridge.app.active_scene.get_model()
                from ...io import CADExporter

                data_b = CADExporter.export_to_bytes(model, file_format=fmt, ascii=is_ascii)
                return HTTPStatus.OK, {
                    "status": "success",
                    "in_memory": True,
                    "format": fmt,
                    "ascii": is_ascii,
                    "size_bytes": len(data_b),
                    "data_base64": base64.b64encode(data_b).decode("ascii"),
                }
            except Exception as e:
                return HTTPStatus.INTERNAL_SERVER_ERROR, {"status": "error", "error": str(e)}

        file_path = file_path or "export.stl"
        ctx.bridge.queue_action({
            "type": "export_cad",
            "file_path": file_path,
            "format": fmt,
            "ascii": is_ascii,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "export_cad",
            "file_path": file_path,
            "format": fmt,
            "ascii": is_ascii,
        }
