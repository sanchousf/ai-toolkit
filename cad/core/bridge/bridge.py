"""
CollabBridge: Real-Time Interactive Interaction Bridge between CAD Viewer and AI Assistant.
Provides standalone HTTP client helpers, CLI entrypoint (`cad-bridge`), and re-exports
:class:`CollabBridge` and :class:`_BridgeRequestHandler` for backwards compatibility.
Zero external dependencies (uses Python standard library: http.server, threading, json, queue, urllib).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __name__ == "__main__" and not __package__:
    _repo_root = str(Path(__file__).resolve().parents[3])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    __package__ = "cad.core.bridge"

from cad.version import __version__

from .collab_bridge import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    CollabBridge,
    _json_serializable,
    bridge_token_file,
    list_bridge_instances,
    prune_stale_bridge_tokens,
)
from .request_handler import BridgeRequestHandler, _BridgeRequestHandler


def load_bridge_token(port: int = DEFAULT_PORT) -> Optional[str]:
    """Load the per-session Bearer token for ``port`` from ``CAD_BRIDGE_TOKEN`` or host app-data."""
    env_tok = os.environ.get("CAD_BRIDGE_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        tf = bridge_token_file(port)
        if tf.is_file():
            data = json.loads(tf.read_text(encoding="utf-8"))
            tok = data.get("token")
            if isinstance(tok, str) and tok.strip():
                return tok.strip()
    except Exception:
        pass
    return None


def _client_headers(port: int, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers: Dict[str, str] = {"User-Agent": "CollabBridgeClient/1.0"}
    if extra:
        headers.update(extra)
    tok = load_bridge_token(port)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


# ==============================================================================
# Standalone CLI Client for Querying & Controlling Running Viewer
# ==============================================================================

def query_status(port: int = DEFAULT_PORT, timeout: float = 10.0) -> Dict[str, Any]:
    """Fetch live status from running CAD viewer."""
    url = f"http://127.0.0.1:{port}/status"
    req = urllib.request.Request(url, headers=_client_headers(port))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_command(
    endpoint: str,
    payload: Optional[Dict[str, Any]] = None,
    port: int = DEFAULT_PORT,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Send command to running CAD viewer."""
    url = f"http://127.0.0.1:{port}/{endpoint.lstrip('/')}"
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers=_client_headers(port, {"Content-Type": "application/json"}),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"error": f"HTTP {e.code}: {e.reason}"}


def query_object(name: str, port: int = DEFAULT_PORT, timeout: float = 30.0) -> Dict[str, Any]:
    """Fetch complete object details by name directly from running CAD viewer without altering selection."""
    quoted = urllib.parse.quote(name)
    url = f"http://127.0.0.1:{port}/object?name={quoted}"
    req = urllib.request.Request(url, headers=_client_headers(port))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"error": f"HTTP {e.code}: {e.reason}"}


def run_commands(
    parsed_commands: Sequence[Any],
    command_map: Optional[Dict[str, Any]] = None,
    *,
    query_status_fn: Any = None,
    send_command_fn: Any = None,
    query_object_fn: Any = None,
) -> List[Any]:
    """Execute one or more parsed bridge CLI commands in sequence."""
    from ..config import get_bridge_port
    from .commands import CommandContext, get_command_map

    commands = command_map if command_map is not None else get_command_map()
    q_status = query_status_fn if query_status_fn is not None else query_status
    s_command = send_command_fn if send_command_fn is not None else send_command
    q_object = query_object_fn if query_object_fn is not None else query_object

    results: List[Any] = []
    for args in parsed_commands:
        explicit_port = args.port
        resolved_port = get_bridge_port(explicit_port, config_dir=args.config_dir, config_file=args.config)
        # Smart single-GUI fallback: if user didn't pass --port and the default port has no
        # active descriptor, automatically target the sole running GUI viewer if exactly one exists.
        if explicit_port is None and args.command != "instances" and not bridge_token_file(resolved_port).is_file():
            live_gui = [
                inst for inst in list_bridge_instances(probe_live=False)
                if inst.get("mode") == "gui"
            ]
            if len(live_gui) == 1:
                resolved_port = int(live_gui[0]["port"])
        args.port = resolved_port
        handler = commands.get(args.command)
        if handler is None:
            raise ValueError(f"Unknown bridge command: '{args.command}'")
        ctx = CommandContext(
            port=args.port,
            query_status_fn=q_status,
            send_command_fn=s_command,
            query_object_fn=q_object,
        )
        results.append(handler.execute(args, ctx))
    return results


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entrypoint for ``cad-bridge`` commands against a running CAD viewer."""
    from .cli_parser import parse_bridge_args
    from .commands import get_command_map

    command_map = get_command_map()
    parsed_commands = parse_bridge_args(argv, command_map=command_map, default_port=DEFAULT_PORT)

    for args in parsed_commands:
        try:
            run_commands([args], command_map=command_map)
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode("utf-8", errors="replace").strip()
            except Exception:
                err_body = str(e.reason)
            print(f"[CollabBridge Client Error] HTTP {e.code} on port {args.port}: {err_body}")
            sys.exit(1)
        except urllib.error.URLError as e:
            print(
                f"[CollabBridge Client] CAD Viewer is not currently running on port {args.port} ({e.reason})."
            )
            sys.exit(2)
        except Exception as e:
            print(f"[CollabBridge Client Error] {e}")
            sys.exit(1)


__all__ = [
    "__version__",
    "DEFAULT_PORT",
    "DEFAULT_HOST",
    "_json_serializable",
    "_BridgeRequestHandler",
    "BridgeRequestHandler",
    "CollabBridge",
    "query_status",
    "send_command",
    "query_object",
    "run_commands",
    "main",
]


if __name__ == "__main__":
    main()
