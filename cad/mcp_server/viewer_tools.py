"""
MCP tool for launching the interactive 3D CAD Viewer (`cad-view`) for human-AI collaboration.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .schema import ToolHandler

StatusProbeFn = Callable[[int], Dict[str, Any]]
PopenFn = Callable[..., Any]


def _pick_free_port() -> int:
    """Ask the OS for a free loopback TCP port for an isolated headless bridge."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _default_probe_status(port: int) -> Dict[str, Any]:
    from cad.core.bridge.bridge import query_status

    return query_status(port=port)


def _resolve_port(arguments: Dict[str, Any]) -> int:
    from cad.core.config import get_bridge_port

    raw_port = arguments.get("port")
    headless = bool(arguments.get("headless", False))
    if raw_port is not None:
        p = int(raw_port)
        return _pick_free_port() if p == 0 else p
    if headless:
        return _pick_free_port()
    return int(
        get_bridge_port(
            None,
            config_dir=arguments.get("config_dir"),
            config_file=arguments.get("config"),
        )
    )


def _build_viewer_command(arguments: Dict[str, Any], port: int) -> List[str]:
    cmd = [sys.executable, "-m", "cad.view", "--bridge-port", str(port)]
    if arguments.get("headless"):
        cmd.append("--headless")
    if arguments.get("idle_timeout") is not None:
        cmd.extend(["--idle-timeout", str(float(arguments["idle_timeout"]))])
    if arguments.get("scene_file"):
        cmd.extend(["--scene-file", str(arguments["scene_file"])])
    if arguments.get("scene"):
        cmd.extend(["--scene", str(arguments["scene"])])
    if arguments.get("code"):
        cmd.extend(["--code", str(arguments["code"])])
    if arguments.get("scenes_dir"):
        cmd.extend(["--scenes-dir", str(arguments["scenes_dir"])])
    if arguments.get("config_dir"):
        cmd.extend(["--config-dir", str(arguments["config_dir"])])
    if arguments.get("config"):
        cmd.extend(["--config", str(arguments["config"])])

    backend = str(arguments.get("render_backend") or "auto").lower()
    if backend == "opengl":
        cmd.append("--opengl")
    elif backend == "cpu":
        cmd.append("--cpu")
    return cmd


def _spawn_detached(cmd: List[str], popen_fn: PopenFn = subprocess.Popen) -> Any:
    popen_kwargs: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True
    return popen_fn(cmd, **popen_kwargs)


def build_viewer_tools(
    *,
    probe_status_fn: Optional[StatusProbeFn] = None,
    popen_fn: Optional[PopenFn] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Build MCP tool definitions and handlers for launching the interactive CAD viewer."""
    probe = probe_status_fn if probe_status_fn is not None else _default_probe_status
    spawner = popen_fn if popen_fn is not None else subprocess.Popen

    def _tool_open_viewer(arguments: Dict[str, Any]) -> Dict[str, Any]:
        headless = bool(arguments.get("headless", False))
        port = _resolve_port(arguments)
        force_new = bool(arguments.get("force_new", False)) or (headless and arguments.get("port") is None)
        wait_ready = bool(arguments.get("wait_ready", True))
        timeout = float(arguments.get("timeout", 15.0))

        # Avoid launching a duplicate viewer if CollabBridge is already responsive on this port
        if not force_new:
            try:
                live_status = probe(port)
                return {
                    "status": "already_running",
                    "port": port,
                    "viewer_status": live_status,
                }
            except Exception:
                pass

        cmd = _build_viewer_command(arguments, port)
        proc = _spawn_detached(cmd, popen_fn=spawner)
        pid = getattr(proc, "pid", None)

        if not wait_ready:
            return {
                "status": "launched",
                "pid": pid,
                "port": port,
                "bridge_ready": False,
            }

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            poll_rc = proc.poll() if hasattr(proc, "poll") else None
            if poll_rc is not None:
                raise RuntimeError(
                    f"CAD viewer process exited early with code {poll_rc} before CollabBridge became ready."
                )
            try:
                live_status = probe(port)
                return {
                    "status": "launched",
                    "pid": pid,
                    "port": port,
                    "bridge_ready": True,
                    "viewer_status": live_status,
                }
            except Exception:
                pass

            if time.monotonic() >= deadline:
                return {
                    "status": "launched",
                    "pid": pid,
                    "port": port,
                    "bridge_ready": False,
                    "warning": f"Viewer launched (PID {pid}), but CollabBridge on port {port} did not respond within {timeout:.1f}s.",
                }
            sleep_fn(0.25)

    tools = [
        {
            "name": "cad_open_viewer",
            "description": (
                "Launch the 3D CAD Viewer (`cad-view`) in the background with CollabBridge enabled. "
                "Set `headless: true` to start an isolated windowless bridge daemon on an auto-picked free port "
                "(ideal for inspecting .fbx/.stl/.py files, taking screenshots, measuring, or constructing/exporting meshes "
                "without disturbing the user's GUI viewer). Call `cad_bridge_shutdown` with the returned port when done."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "headless": {
                        "type": "boolean",
                        "description": "Run without opening a GUI window (auto-picks a free port unless `port` is set).",
                        "default": False,
                    },
                    "idle_timeout": {
                        "type": "number",
                        "description": "Idle auto-exit timeout in seconds for headless mode (default: 900; 0 disables).",
                    },
                    "scene_file": {
                        "type": "string",
                        "description": "Optional direct path to a scene (.py), package (.cadpkg), or 3D model (.fbx, .stl, .glb, .step, ...).",
                    },
                    "scene": {
                        "type": "string",
                        "description": "Optional initial scene name, stem, or path to a .py scene file.",
                    },
                    "code": {
                        "type": "string",
                        "description": "Optional inline Python scene code to open directly in memory.",
                    },
                    "scenes_dir": {
                        "type": "string",
                        "description": "Optional directory to scan for scene files.",
                    },
                    "port": {
                        "type": "integer",
                        "description": "CollabBridge HTTP port (default: 8765 for GUI, auto-picked free port for headless; 0 = auto-pick).",
                    },
                    "render_backend": {
                        "type": "string",
                        "enum": ["auto", "opengl", "cpu"],
                        "description": "Optional renderer backend override ('auto', 'opengl', or 'cpu').",
                        "default": "auto",
                    },
                    "wait_ready": {
                        "type": "boolean",
                        "description": "Wait until CollabBridge responds on the target port before returning (default: true).",
                        "default": True,
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Maximum seconds to wait for CollabBridge readiness (default: 15.0).",
                        "default": 15.0,
                    },
                    "force_new": {
                        "type": "boolean",
                        "description": "Launch a new viewer window even if CollabBridge is already listening on the port.",
                        "default": False,
                    },
                    "config_dir": {
                        "type": "string",
                        "description": "Optional workspace directory for resolving CAD configuration.",
                    },
                    "config": {
                        "type": "string",
                        "description": "Optional explicit path to a CAD configuration file.",
                    },
                },
                "additionalProperties": False,
            },
        }
    ]
    handlers: Dict[str, ToolHandler] = {"cad_open_viewer": _tool_open_viewer}
    return tools, handlers
