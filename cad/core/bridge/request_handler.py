"""
HTTP Request Handler for the CollabBridge REST API.

Delegates normalized ``GET`` and ``POST`` routes to auto-discovered
:class:`~cad.core.bridge.requests.BridgeRequest` handlers in
:mod:`cad.core.bridge.requests`.
"""

from __future__ import annotations

import hmac
import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .requests import RequestContext, get_request_router

if TYPE_CHECKING:
    from .collab_bridge import CollabBridge

MAX_BRIDGE_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})


def _is_allowed_host_header(host_header: Optional[str]) -> bool:
    """Return True if ``Host`` header is absent or targets a loopback address (blocks DNS rebinding)."""
    if not host_header:
        return True
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end_bracket = raw.find("]")
        if end_bracket == -1:
            return False
        hostname = raw[: end_bracket + 1]
    else:
        hostname = raw.split(":", 1)[0]
    return hostname in _ALLOWED_LOOPBACK_HOSTS


class _BridgeRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the collaborative bridge REST API."""

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress routine HTTP access logs from polluting viewer terminal
        pass

    def _send_security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")

    def _check_security(self, bridge: Optional[CollabBridge], *, check_auth: bool = True) -> bool:
        """
        Enforce loopback-only ``Host`` validation (anti-DNS-rebinding), reject browser
        cross-origin requests (``Origin`` / ``Sec-Fetch-Site`` anti-CSRF), and verify
        per-session Bearer token when ``bridge.require_auth`` is enabled.
        """
        host_hdr = self.headers.get("Host")
        if not _is_allowed_host_header(host_hdr):
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: invalid Host header (loopback only)."},
            )
            return False

        origin_hdr = self.headers.get("Origin")
        if origin_hdr is not None and origin_hdr.strip() != "":
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: cross-origin browser requests are not allowed."},
            )
            return False

        sec_fetch_site = self.headers.get("Sec-Fetch-Site")
        if sec_fetch_site is not None and sec_fetch_site.strip().lower() not in ("", "none"):
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: browser fetch requests are not allowed."},
            )
            return False

        if check_auth and bridge is not None and getattr(bridge, "require_auth", False) is True:
            expected = getattr(bridge, "auth_token", None)
            if isinstance(expected, str) and expected:
                auth_hdr = (self.headers.get("Authorization") or "").strip()
                if not auth_hdr.startswith("Bearer "):
                    self._send_json_response(
                        HTTPStatus.UNAUTHORIZED,
                        {"error": "Unauthorized: missing Bearer token."},
                    )
                    return False
                provided = auth_hdr[7:].strip()
                if not hmac.compare_digest(provided, str(expected)):
                    self._send_json_response(
                        HTTPStatus.UNAUTHORIZED,
                        {"error": "Unauthorized: invalid Bearer token."},
                    )
                    return False

        if bridge is not None and hasattr(bridge, "touch_activity"):
            bridge.touch_activity()
        return True

    def do_OPTIONS(self) -> None:
        bridge: Optional[CollabBridge] = getattr(self.server, "bridge", None)
        if not self._check_security(bridge, check_auth=False):
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_security_headers()
        self.end_headers()

    def _send_json_response(self, code: int, data: Any) -> None:
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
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

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        """Read and decode JSON body for POST requests with size cap."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            return None, "Invalid Content-Length header", int(HTTPStatus.BAD_REQUEST)
        if content_length > MAX_BRIDGE_BODY_BYTES:
            return (
                None,
                f"Request body exceeds {MAX_BRIDGE_BODY_BYTES} byte limit.",
                int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
            )
        if content_length <= 0:
            return {}, None, int(HTTPStatus.OK)
        try:
            body = self.rfile.read(content_length).decode("utf-8")
            return (json.loads(body) if body.strip() else {}), None, int(HTTPStatus.OK)
        except Exception as e:
            return None, f"Invalid JSON body: {e}", int(HTTPStatus.BAD_REQUEST)

    def _dispatch(self, method: str, post_data: Optional[Dict[str, Any]] = None) -> None:
        bridge: Optional[CollabBridge] = getattr(self.server, "bridge", None)
        if bridge is None:
            self._send_json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Bridge reference not available"})
            return
        if not self._check_security(bridge, check_auth=True):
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
        if not self._check_security(bridge, check_auth=True):
            return

        post_data, err, err_code = self._read_json_body()
        if err is not None:
            self._send_json_response(err_code, {"error": err})
            return

        self._dispatch("POST", post_data=post_data)


BridgeRequestHandler = _BridgeRequestHandler

__all__ = ["_BridgeRequestHandler", "BridgeRequestHandler"]
