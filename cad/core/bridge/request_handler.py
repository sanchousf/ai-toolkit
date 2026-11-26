"""
HTTP Request Handler for the CollabBridge REST API.

Delegates normalized ``GET`` and ``POST`` routes to auto-discovered
:class:`~cad.core.bridge.requests.BridgeRequest` handlers in
:mod:`cad.core.bridge.requests`.
"""

from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .requests import RequestContext, get_request_router

if TYPE_CHECKING:
    from .collab_bridge import CollabBridge


class _BridgeRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the collaborative bridge REST API."""

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress routine HTTP access logs from polluting viewer terminal
        pass

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def _send_json_response(self, code: int, data: Any) -> None:
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _parse_request_target(self) -> Tuple[str, Dict[str, List[str]]]:
        """Parse and normalize ``self.path`` (stripping optional ``/api`` prefix)."""
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        if path.startswith("/api"):
            path = path[4:]
        if not path:
            path = "/"
        query = urllib.parse.parse_qs(parsed.query)
        return path, query

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Read and decode JSON body for POST requests."""
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            return {}, None
        try:
            body = self.rfile.read(content_length).decode("utf-8")
            return (json.loads(body) if body.strip() else {}), None
        except Exception as e:
            return None, f"Invalid JSON body: {e}"

    def _dispatch(self, method: str, post_data: Optional[Dict[str, Any]] = None) -> None:
        bridge: Optional[CollabBridge] = getattr(self.server, "bridge", None)
        if bridge is None:
            self._send_json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Bridge reference not available"})
            return

        path, query = self._parse_request_target()
        handler = get_request_router().resolve(method, path)
        if handler is None:
            if method == "POST":
                self._send_json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint '{self.path}'"})
            else:
                self._send_json_response(HTTPStatus.NOT_FOUND, {"error": f"Path '{self.path}' not found"})
            return

        ctx = RequestContext(
            bridge=bridge,
            method=method,
            path=path,
            raw_path=self.path,
            query=query,
            data=post_data if post_data is not None else {},
        )
        code, payload = handler.handle(ctx)
        self._send_json_response(code, payload)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        bridge: Optional[CollabBridge] = getattr(self.server, "bridge", None)
        if bridge is None:
            self._send_json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Bridge reference not available"})
            return

        post_data, err = self._read_json_body()
        if err is not None:
            self._send_json_response(HTTPStatus.BAD_REQUEST, {"error": err})
            return

        self._dispatch("POST", post_data=post_data)


BridgeRequestHandler = _BridgeRequestHandler

__all__ = ["_BridgeRequestHandler", "BridgeRequestHandler"]
