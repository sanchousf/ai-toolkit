"""
CollabBridge: Thread-safe Collaborative Bridge embedding an HTTP REST server inside CAD Viewer.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import secrets
import sys
import threading
import time
from http.server import HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .request_handler import _BridgeRequestHandler

DEFAULT_PORT = 8765
DEFAULT_HOST = "127.0.0.1"


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with ``pid`` currently exists on this host."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def prune_stale_bridge_tokens(token_dir: Optional[Path] = None) -> int:
    """Delete leftover ``bridge_token_*.json`` files whose owning PID is no longer running."""
    base = token_dir if token_dir is not None else (Path.home() / ".cad")
    if not base.is_dir():
        return 0
    removed = 0
    for tf in base.glob("bridge_token_*.json"):
        try:
            data = json.loads(tf.read_text(encoding="utf-8"))
            pid = int(data.get("pid", 0))
            if pid > 0 and _is_pid_alive(pid):
                continue
        except Exception:
            pass
        try:
            tf.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def bridge_token_file(port: int) -> Path:
    """Return the host-private token file path for a running CollabBridge on ``port``.

    Stored under ``~/.cad/`` (rather than ``%LOCALAPPDATA%``) so Windows Store MSIX
    Python and non-MSIX clients (such as MCP servers or system Python) always see
    the exact same token file without LocalAppData virtualization mismatches.
    """
    return Path.home() / ".cad" / f"bridge_token_{int(port)}.json"


def _json_serializable(val: Any) -> Any:
    """Convert numpy arrays, tuples, and custom types into JSON-serializable structures."""
    if hasattr(val, "tolist"):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return [_json_serializable(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_serializable(v) for k, v in val.items()}
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    return str(val)


class CollabBridge:
    """
    Thread-safe Collaborative Bridge that embeds an HTTP REST server inside CAD Viewer.
    Allows external processes (like the AI assistant) to inspect viewer state, query selected objects,
    detect live UI parameter adjustments, and dispatch control commands (switch scene, select object, reload).
    """

    def __init__(
        self,
        app: Optional[Any] = None,
        port: Optional[int] = None,
        host: str = DEFAULT_HOST,
        state_file: Optional[Path] = None,
        config_dir: Optional[Union[str, Path]] = None,
        config_file: Optional[Union[str, Path]] = None,
        require_auth: bool = False,
        auth_token: Optional[str] = None,
    ):
        self.app: Optional[Any] = app
        self.host: str = host
        self.port: int
        if port is None:
            from ..config import get_bridge_port
            self.port = get_bridge_port(None, config_dir=config_dir, config_file=config_file)
        else:
            self.port = int(port)
        self.state_file: Optional[Path] = state_file
        self.require_auth: bool = bool(require_auth or auth_token is not None)
        self.auth_token: Optional[str] = (
            str(auth_token)
            if auth_token is not None
            else (secrets.token_urlsafe(32) if self.require_auth else None)
        )
        self._token_file: Optional[Path] = None
        self.start_time: float = time.time()

        self._lock: threading.Lock = threading.Lock()
        self._action_queue: queue.Queue = queue.Queue()
        self._httpd: Optional[HTTPServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._is_running: bool = False

        # Live session state cached for fast non-blocking HTTP responses
        self._state: Dict[str, Any] = {
            "app": "3D CAD & Scene Viewer",
            "version": "1.0",
            "active_scene": None,
            "active_scene_file": None,
            "available_scenes": [],
            "selected_object": None,
            "ui_tweaks": {},
            "scene_objects": [],
            "status_message": "Viewer initialized",
            "uptime_seconds": 0.0,
            "last_updated": time.time(),
            "last_error": None,
        }

    # ---------------- Server Lifecycle ----------------

    def start(self) -> bool:
        """Start the background HTTP server daemon thread."""
        if self._is_running:
            return True

        # Try designated port, fallback to sequential ports if in use
        selected_port = self.port
        server_created = False

        for p in range(selected_port, selected_port + 10):
            try:
                server = ThreadingHTTPServer((self.host, p), _BridgeRequestHandler)
                server.bridge = self
                self._httpd = server
                self.port = p
                server_created = True
                break
            except OSError:
                continue

        if not server_created or self._httpd is None:
            print(f"[WARN] [CollabBridge] Could not bind HTTP server to ports {selected_port}-{selected_port+9}.")
            return False

        self._is_running = True
        prune_stale_bridge_tokens()
        self._write_token_file()
        self._server_thread = threading.Thread(
            target=self._run_server,
            name="CollabBridgeServerThread",
            daemon=True
        )
        self.thread = self._server_thread  # Public alias
        self._server_thread.start()
        try:
            atexit.register(self.stop)
        except Exception:
            pass
        print(f"[CollabBridge] Live Collaborative API listening on http://{self.host}:{self.port}")
        self._save_state_file()
        return True

    def _write_token_file(self) -> None:
        if not (self.require_auth and self.auth_token):
            return
        try:
            tf = bridge_token_file(self.port)
            tf.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps({"port": self.port, "token": self.auth_token, "pid": os.getpid()})
            tf.write_text(payload, encoding="utf-8")
            try:
                os.chmod(tf, 0o600)
            except OSError:
                pass
            self._token_file = tf
        except Exception:
            pass

    def _remove_token_file(self) -> None:
        tf = self._token_file
        self._token_file = None
        if tf is not None:
            try:
                if tf.is_file():
                    tf.unlink()
            except OSError:
                pass

    def _run_server(self) -> None:
        """Daemon worker loop serving HTTP requests."""
        try:
            if self._httpd:
                self._httpd.serve_forever()
        except Exception:
            pass

    def stop(self) -> None:
        """Stop HTTP server and worker thread."""
        self._is_running = False
        self._remove_token_file()
        try:
            atexit.unregister(self.stop)
        except Exception:
            pass
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None

    # ---------------- State Updates (Invoked by CAD Viewer) ----------------

    def update_scene(
        self,
        scene_name: str,
        file_path: Optional[Any],
        available_scenes: Optional[List[str]] = None,
        model: Optional[Any] = None
    ) -> None:
        """Update active scene information in cached state."""
        with self._lock:
            self._state["active_scene"] = scene_name
            self._state["active_scene_file"] = str(file_path) if file_path else None
            if available_scenes is not None:
                self._state["available_scenes"] = list(available_scenes)
            self._state["selected_object"] = None
            self._state["ui_tweaks"] = {}
            self._state["last_updated"] = time.time()
            if model is not None:
                self._extract_scene_objects_locked(model)
        self._save_state_file()

    def update_selection(
        self,
        obj: Optional[Any],
        name: str,
        info: Optional[Dict[str, Any]] = None
    ) -> None:
        """Update currently selected object information in cached state."""
        with self._lock:
            if obj is not None and info:
                # Extract editable properties and attributes
                props = {}
                for attr_name in ("length", "width", "height", "radius", "thickness", "segments", "mesh_resolution", "color", "euler_angles", "origin_mode"):
                    if hasattr(obj, attr_name):
                        val = getattr(obj, attr_name)
                        props[attr_name] = _json_serializable(val)
                props["position"] = _json_serializable(getattr(obj, "position", [0, 0, 0]))
                props["scale"] = _json_serializable(getattr(obj, "scale", [1, 1, 1]))

                self._state["selected_object"] = {
                    "name": name,
                    "type": info.get("type", getattr(obj, "object_type", obj.__class__.__name__)),
                    "class": info.get("class", obj.__class__.__name__),
                    "parent": info.get("parent", "None"),
                    "position": _json_serializable(info.get("position", [0, 0, 0])),
                    "centroid": _json_serializable(info.get("centroid", [0, 0, 0])),
                    "size": _json_serializable(info.get("size", [0, 0, 0])),
                    "min_xyz": _json_serializable(info.get("min_xyz", [0, 0, 0])),
                    "max_xyz": _json_serializable(info.get("max_xyz", [0, 0, 0])),
                    "color": _json_serializable(info.get("color", [200, 200, 200, 255])),
                    "face_count": info.get("face_count", 0),
                    "vertex_count": info.get("vertex_count", 0),
                    "user_data": _json_serializable(info.get("user_data")),
                    "properties": props,
                    "features": _json_serializable(getattr(obj, "feature_tree", None).to_dict()) if hasattr(obj, "feature_tree") and getattr(obj, "feature_tree", None) is not None else [],
                }
            else:
                self._state["selected_object"] = None
            self._state["last_updated"] = time.time()
        self._save_state_file()

    def record_tweak(self, obj_name: str, prop_name: str, value: Any) -> None:
        """Record a property adjusted by user via UI sliders or inputs."""
        with self._lock:
            tweaks = self._state.setdefault("ui_tweaks", {})
            obj_tweaks = tweaks.setdefault(obj_name, {})
            obj_tweaks[prop_name] = _json_serializable(value)
            self._state["last_updated"] = time.time()
        self._save_state_file()

    def clear_tweaks(self) -> None:
        """Reset UI tweak records."""
        with self._lock:
            self._state["ui_tweaks"] = {}
            self._state["last_updated"] = time.time()
        self._save_state_file()

    def update_status_message(self, msg: str) -> None:
        """Update current viewer status bar message."""
        with self._lock:
            self._state["status_message"] = msg
            self._state["last_updated"] = time.time()

    def refresh_scene_objects(self, model: Any) -> None:
        """Extract flat list of all objects in current active model."""
        if model is None:
            return
        with self._lock:
            self._extract_scene_objects_locked(model)
        self._save_state_file()

    def _extract_scene_objects_locked(self, root: Any) -> None:
        """Traverse scene graph and catalog all objects with metadata."""
        items = []

        def _walk(node: Any, parent_name: Optional[str] = None):
            if node is None:
                return
            n_name = getattr(node, "name", None) or f"Obj_{id(node) & 0xFFFF}"
            c_name = getattr(node, "__class__", type(node)).__name__
            children = getattr(node, "children", [])

            dim = [0.0, 0.0, 0.0]
            if hasattr(node, "bounding_box"):
                try:
                    _, _, size = node.bounding_box
                    dim = [float(s) for s in size]
                except Exception:
                    pass

            items.append({
                "name": n_name,
                "class": c_name,
                "parent": parent_name,
                "children_count": len(children),
                "position": _json_serializable(getattr(node, "position", [0, 0, 0])),
                "size": dim,
                "visible": bool(getattr(node, "visible", True)),
                "is_visible": bool(getattr(node, "is_visible", True)),
            })

            for child in children:
                _walk(child, n_name)

        _walk(root, None)
        self._state["scene_objects"] = items

    def _save_state_file(self) -> None:
        """Optionally mirror current state into a JSON file on disk."""
        if self.state_file is None:
            return
        try:
            snapshot = self.get_snapshot()
            tmp_path = self.state_file.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
            tmp_path.replace(self.state_file)
        except Exception:
            pass

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a copy of the current state snapshot with live uptime."""
        with self._lock:
            snap = dict(self._state)
            snap["uptime_seconds"] = round(time.time() - self.start_time, 1)
            # Include live camera info if app is available
            if self.app and hasattr(self.app, "renderer") and hasattr(self.app.renderer, "camera"):
                cam = self.app.renderer.camera
                snap["camera"] = {
                    "position": _json_serializable(getattr(cam, "pos", [0, 0, 0])),
                    "pitch": float(getattr(cam, "pitch", 0.0)),
                    "yaw": float(getattr(cam, "yaw", 0.0)),
                }
            if self.app and hasattr(self.app, "active_scene") and hasattr(self.app.active_scene, "floor_zones"):
                snap["active_scene_floor_zones"] = _json_serializable(self.app.active_scene.floor_zones)
            if self.app and hasattr(self.app, "renderer") and hasattr(self.app.renderer, "scratchpad"):
                snap["drawings"] = self.app.renderer.scratchpad.get_annotations_summary(
                    getattr(self.app, "active_scene", None)
                )
            if self.app and hasattr(self.app, "renderer"):
                rend = self.app.renderer
                if hasattr(rend, "tool_mode"):
                    snap["tool_mode"] = rend.tool_mode
                if hasattr(rend, "gizmo"):
                    snap["gizmo"] = {
                        "mode": getattr(rend.gizmo.mode, "value", str(rend.gizmo.mode)),
                        "space": getattr(rend.gizmo.space, "value", str(rend.gizmo.space)),
                        "snap_enabled": rend.gizmo.snap_enabled,
                        "snap_step_translate": rend.gizmo.snap_step_translate,
                        "snap_step_rotate_deg": rend.gizmo.snap_step_rotate_deg,
                    }
                if hasattr(rend, "grid"):
                    snap["grid"] = {
                        "plane": getattr(rend.grid.plane, "value", str(rend.grid.plane)),
                        "grid_step": rend.grid.grid_step,
                        "elevation": rend.grid.elevation,
                        "visible": rend.grid.visible,
                        "snap_enabled": getattr(rend.grid, "snap_enabled", False),
                    }
                if hasattr(rend, "measure_tool"):
                    snap["measurements"] = [
                        {
                            "point1": [float(c) for c in m.point1],
                            "point2": [float(c) for c in m.point2],
                            "distance_mm": float(m.distance_mm),
                        }
                        for m in rend.measure_tool.measurements
                    ]
            if self.app and getattr(self.app, "active_scene", None):
                try:
                    m = getattr(self.app, "_last_valid_model", None)
                    if m is not None and hasattr(m, "to_dict"):
                        snap["assembly"] = m.to_dict()
                except Exception:
                    pass
            return snap

    def get_active_model(self) -> Optional[Any]:
        """Return the active scene 3D model entity, if available."""
        if self.app:
            if getattr(self.app, "active_scene", None):
                try:
                    return self.app.active_scene.get_model()
                except Exception:
                    pass
            cached = getattr(self.app, "_last_valid_model", None)
            if cached is not None and not type(cached).__name__.startswith("MagicMock"):
                return cached
        return None

    def get_object_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Inspect and retrieve complete geometric details and properties of an object by name
        WITHOUT altering the user's active viewport selection or GUI state.
        """
        if not name or not isinstance(name, str):
            return None

        # 1. Obtain active model
        model = None
        scene = None
        if self.app:
            scene = getattr(self.app, "active_scene", None)
            if scene and hasattr(scene, "get_model"):
                try:
                    model = scene.get_model()
                except Exception:
                    model = None

        if model is None:
            with self._lock:
                for obj_meta in self._state.get("scene_objects", []):
                    if obj_meta.get("name", "").lower() == name.lower():
                        return dict(obj_meta)
            return None

        found_obj = self._find_object_by_name(model, name)
        if found_obj is None:
            return None

        actual_name = getattr(found_obj, "name", name)

        # 2. Compute world transform and bounding box
        parent_transform = None
        try:
            from ..rendering.preview import find_object_parent_transform
            parent_transform = find_object_parent_transform(model, found_obj)
        except Exception:
            parent_transform = None

        verts = []
        if hasattr(found_obj, "get_vertices"):
            try:
                verts = found_obj.get_vertices(parent_transform)
            except Exception:
                pass

        if verts is not None and len(verts) > 0:
            import numpy as np
            min_p = [float(v) for v in np.min(verts, axis=0)]
            max_p = [float(v) for v in np.max(verts, axis=0)]
            size_p = [float(s) for s in (np.array(max_p) - np.array(min_p))]
            centroid_p = [float(c) for c in ((np.array(min_p) + np.array(max_p)) / 2.0)]
        elif hasattr(found_obj, "bounding_box"):
            try:
                b_min, b_max, b_size = found_obj.bounding_box
                min_p = [float(v) for v in b_min]
                max_p = [float(v) for v in b_max]
                size_p = [float(s) for s in b_size]
                centroid_p = [float((min_p[i] + max_p[i]) / 2.0) for i in range(3)]
            except Exception:
                min_p = [0.0, 0.0, 0.0]
                max_p = [0.0, 0.0, 0.0]
                size_p = [0.0, 0.0, 0.0]
                centroid_p = [0.0, 0.0, 0.0]
        else:
            min_p = [0.0, 0.0, 0.0]
            max_p = [0.0, 0.0, 0.0]
            size_p = [0.0, 0.0, 0.0]
            centroid_p = [0.0, 0.0, 0.0]

        # 3. Extract editable properties
        props = {}
        for attr_name in (
            "length", "width", "height", "radius", "thickness",
            "segments", "mesh_resolution", "color", "euler_angles", "origin_mode"
        ):
            if hasattr(found_obj, attr_name):
                val = getattr(found_obj, attr_name)
                props[attr_name] = _json_serializable(val)
        props["position"] = _json_serializable(getattr(found_obj, "position", [0, 0, 0]))
        props["scale"] = _json_serializable(getattr(found_obj, "scale", [1, 1, 1]))

        # 4. Floor zone coordinates if applicable
        floor_zone_info = None
        if scene and hasattr(scene, "floor_zones") and actual_name in scene.floor_zones:
            fz = scene.floor_zones[actual_name]
            floor_zone_info = {
                "u": float(fz[0]),
                "v": float(fz[1]),
                "width_du": float(fz[2]),
                "height_dv": float(fz[3]),
            }
            if len(fz) > 4:
                floor_zone_info["color"] = _json_serializable(fz[4])

        parent_node = getattr(found_obj, "_parent", None)
        parent_name = getattr(parent_node, "name", "None") if parent_node else "None"

        result = {
            "name": actual_name,
            "type": getattr(found_obj, "object_type", found_obj.__class__.__name__),
            "class": found_obj.__class__.__name__,
            "parent": parent_name,
            "position": _json_serializable(getattr(found_obj, "position", [0, 0, 0])),
            "centroid": centroid_p,
            "size": size_p,
            "min_xyz": min_p,
            "max_xyz": max_p,
            "visible": bool(getattr(found_obj, "visible", True)),
            "is_visible": bool(getattr(found_obj, "is_visible", True)),
            "color": _json_serializable(getattr(found_obj, "color", [200, 200, 200, 255])),
            "face_count": int(getattr(found_obj, "face_count", 0)),
            "vertex_count": int(getattr(found_obj, "vertex_count", 0)),
            "user_data": _json_serializable(getattr(found_obj, "user_data", None)),
            "properties": props,
            "features": _json_serializable(getattr(found_obj, "feature_tree", None).to_dict()) if hasattr(found_obj, "feature_tree") and getattr(found_obj, "feature_tree", None) is not None else [],
        }
        if floor_zone_info:
            result["floor_zone"] = floor_zone_info

        return result

    def set_last_error(self, error: Any) -> None:
        """Record the latest domain or runtime error encountered by the viewer or bridge."""
        with self._lock:
            if hasattr(error, "to_dict"):
                self._state["last_error"] = error.to_dict()
            elif isinstance(error, dict):
                self._state["last_error"] = error
            elif error is not None:
                self._state["last_error"] = {"message": str(error)}
            else:
                self._state["last_error"] = None
            self._state["last_updated"] = time.time()
        self._save_state_file()

    def get_last_error(self) -> Optional[Dict[str, Any]]:
        """Retrieve the latest recorded error."""
        with self._lock:
            return self._state.get("last_error")

    def get_scene_tree(self) -> Dict[str, Any]:
        """Hierarchical tree representation of the active scene and 3D model graph."""
        model = self.get_active_model()
        active_scene_name = None
        with self._lock:
            active_scene_name = self._state.get("active_scene")

        if model is None:
            return {
                "active_scene": active_scene_name,
                "tree": None,
            }

        def _node_to_dict(node: Any) -> Dict[str, Any]:
            if node is None:
                return {}
            name = getattr(node, "name", "Unnamed")
            c_name = getattr(node, "__class__", type(node)).__name__
            pos = _json_serializable(getattr(node, "position", [0, 0, 0]))
            scale = _json_serializable(getattr(node, "scale", [1, 1, 1]))
            color = _json_serializable(getattr(node, "color", [200, 200, 200, 255]))
            f_count = int(getattr(node, "face_count", 0))
            v_count = int(getattr(node, "vertex_count", 0))
            dim = [0.0, 0.0, 0.0]
            if hasattr(node, "bounding_box"):
                try:
                    _, _, size = node.bounding_box
                    dim = [round(float(s), 2) for s in size]
                except Exception:
                    pass

            children = getattr(node, "children", [])
            return {
                "name": name,
                "class": c_name,
                "type": getattr(node, "object_type", c_name),
                "position": pos,
                "scale": scale,
                "color": color,
                "dimensions_mm": dim,
                "face_count": f_count,
                "vertex_count": v_count,
                "children": [_node_to_dict(c) for c in children] if children else [],
            }

        return {
            "active_scene": active_scene_name,
            "tree": _node_to_dict(model),
        }

    def get_active_scene_entry(self) -> Optional[Any]:
        """Return the active SceneEntry object from the running SceneViewerApp."""
        if self.app is None:
            return None
        active_name = getattr(self.app, "active_scene_name", None)
        if active_name and hasattr(self.app, "scene_entries"):
            return self.app.scene_entries.get(active_name)
        return None

    # ---------------- Action Queue & Main Thread Execution ----------------

    def queue_action(self, action: Dict[str, Any]) -> None:
        """Enqueue an action from an HTTP request to be executed on the CAD Viewer main thread."""
        self._action_queue.put(action)

    def process_pending_actions(self) -> List[Dict[str, Any]]:
        """
        Drain and execute all pending actions on the viewer main GUI thread.
        Must be called inside SceneViewerApp.run() on each frame.
        """
        executed: List[Dict[str, Any]] = []
        if self.app is None:
            return executed

        from .actions import get_action_map

        action_map = get_action_map()

        while not self._action_queue.empty():
            try:
                action = self._action_queue.get_nowait()
            except queue.Empty:
                break

            atype = action.get("type")
            try:
                handler = action_map.get(atype) if atype else None
                if handler is not None:
                    handler.execute(self, action)
                executed.append(action)
            except Exception as e:
                print(f"[WARN] [CollabBridge] Error executing action {action}: {e}")

        return executed

    def _find_object_by_name(self, root: Any, search_name: str) -> Optional[Any]:
        """Search scene graph hierarchy for an object matching name."""
        s_lower = search_name.lower().strip()

        # 1. Exact match
        def _walk_exact(node: Any) -> Optional[Any]:
            if node is None:
                return None
            n = (getattr(node, "name", "") or "").lower()
            if n == s_lower:
                return node
            for child in getattr(node, "children", []):
                res = _walk_exact(child)
                if res is not None:
                    return res
            return None

        exact = _walk_exact(root)
        if exact is not None:
            return exact

        # 2. Substring match
        def _walk_sub(node: Any) -> Optional[Any]:
            if node is None:
                return None
            n = (getattr(node, "name", "") or "").lower()
            if s_lower in n:
                return node
            for child in getattr(node, "children", []):
                res = _walk_sub(child)
                if res is not None:
                    return res
            return None

        return _walk_sub(root)


__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_HOST",
    "_json_serializable",
    "CollabBridge",
]
