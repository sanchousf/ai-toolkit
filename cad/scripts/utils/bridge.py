"""
CollabBridge: Real-Time Interactive Interaction Bridge between CAD Viewer and AI Assistant.
Provides an embedded, lightweight HTTP REST API (default localhost:8765) and state synchronization.
Zero external dependencies (uses Python standard library: http.server, threading, json, queue, urllib).
"""

from __future__ import annotations
import sys
import os
import json
import time
import queue
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from typing import Optional, Dict, Any, List, Tuple
import urllib.request
import urllib.parse
import urllib.error


DEFAULT_PORT = 8765
DEFAULT_HOST = "127.0.0.1"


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
        self.send_response(204)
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

    def do_GET(self) -> None:
        bridge: CollabBridge = getattr(self.server, "bridge", None)
        if bridge is None:
            self._send_json_response(500, {"error": "Bridge reference not available"})
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path in ("", "/status"):
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, snapshot)
        elif path == "/scenes":
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, {
                "active_scene": snapshot.get("active_scene"),
                "available_scenes": snapshot.get("available_scenes", [])
            })
        elif path == "/selected":
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, {
                "selected_object": snapshot.get("selected_object")
            })
        elif path == "/tweaks":
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, {
                "ui_tweaks": snapshot.get("ui_tweaks", {})
            })
        elif path == "/objects":
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, {
                "objects": snapshot.get("scene_objects", [])
            })
        else:
            self._send_json_response(404, {"error": f"Path '{self.path}' not found"})

    def do_POST(self) -> None:
        bridge: CollabBridge = getattr(self.server, "bridge", None)
        if bridge is None:
            self._send_json_response(500, {"error": "Bridge reference not available"})
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        content_length = int(self.headers.get("Content-Length", 0))
        post_data = {}
        if content_length > 0:
            try:
                body = self.rfile.read(content_length).decode("utf-8")
                post_data = json.loads(body) if body.strip() else {}
            except Exception as e:
                self._send_json_response(400, {"error": f"Invalid JSON body: {e}"})
                return

        if path == "/scene":
            scene_name = post_data.get("scene") or post_data.get("name")
            if not scene_name:
                self._send_json_response(400, {"error": "Missing 'scene' or 'name' parameter in JSON payload"})
                return
            bridge.queue_action({"type": "switch_scene", "scene": str(scene_name)})
            self._send_json_response(200, {
                "status": "queued",
                "action": "switch_scene",
                "scene": scene_name
            })
        elif path == "/select":
            target_name = post_data.get("name") or post_data.get("target")
            if not target_name:
                self._send_json_response(400, {"error": "Missing 'name' parameter in JSON payload"})
                return
            bridge.queue_action({"type": "select_object", "name": str(target_name)})
            self._send_json_response(200, {
                "status": "queued",
                "action": "select_object",
                "name": target_name
            })
        elif path == "/deselect":
            bridge.queue_action({"type": "deselect"})
            self._send_json_response(200, {
                "status": "queued",
                "action": "deselect"
            })
        elif path == "/reload":
            force = bool(post_data.get("force", True))
            reset_camera = bool(post_data.get("reset_camera", False))
            bridge.queue_action({"type": "reload", "force": force, "reset_camera": reset_camera})
            self._send_json_response(200, {
                "status": "queued",
                "action": "reload",
                "force": force,
                "reset_camera": reset_camera
            })
        elif path == "/camera":
            action_type = post_data.get("action", "reset")
            bridge.queue_action({"type": "camera", "action": action_type})
            self._send_json_response(200, {
                "status": "queued",
                "action": "camera",
                "camera_action": action_type
            })
        else:
            self._send_json_response(404, {"error": f"Unknown POST endpoint '{self.path}'"})


class CollabBridge:
    """
    Thread-safe Collaborative Bridge that embeds an HTTP REST server inside CAD Viewer.
    Allows external processes (like the AI assistant) to inspect viewer state, query selected objects,
    detect live UI parameter adjustments, and dispatch control commands (switch scene, select object, reload).
    """

    def __init__(
        self,
        app: Optional[Any] = None,
        port: int = DEFAULT_PORT,
        host: str = DEFAULT_HOST,
        state_file: Optional[Path] = None,
    ):
        self.app: Optional[Any] = app
        self.host: str = host
        self.port: int = port
        self.state_file: Optional[Path] = state_file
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
        self._server_thread = threading.Thread(
            target=self._run_server,
            name="CollabBridgeServerThread",
            daemon=True
        )
        self._server_thread.start()
        print(f"[CollabBridge] Live Collaborative API listening on http://{self.host}:{self.port}")
        self._save_state_file()
        return True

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
            return snap

    # ---------------- Action Queue & Main Thread Execution ----------------

    def queue_action(self, action: Dict[str, Any]) -> None:
        """Enqueue an action from an HTTP request to be executed on the CAD Viewer main thread."""
        self._action_queue.put(action)

    def process_pending_actions(self) -> List[Dict[str, Any]]:
        """
        Drain and execute all pending actions on the viewer main GUI thread.
        Must be called inside SceneViewerApp.run() on each frame.
        """
        executed = []
        if self.app is None:
            return executed

        while not self._action_queue.empty():
            try:
                action = self._action_queue.get_nowait()
            except queue.Empty:
                break

            atype = action.get("type")
            try:
                if atype == "switch_scene":
                    target_scene = action.get("scene", "").strip().lower()
                    matched_key = None
                    for sname in getattr(self.app, "scene_names", []):
                        if (
                            target_scene == sname.lower()
                            or f"({target_scene})" in sname.lower()
                            or target_scene in sname.lower()
                        ):
                            matched_key = sname
                            break
                    if matched_key:
                        self.app.on_scene_changed(None, matched_key, None)
                        print(f"[CollabBridge] Switched active scene to '{matched_key}'")
                    else:
                        print(f"[CollabBridge] Scene '{action.get('scene')}' not found among {self.app.scene_names}")

                elif atype == "select_object":
                    target_name = action.get("name", "").strip().lower()
                    model = self.app.active_scene.get_model() if self.app.active_scene else None
                    if model is not None:
                        found_obj = self._find_object_by_name(model, target_name)
                        if found_obj is not None:
                            self.app.renderer.select_by_object(found_obj)
                            if hasattr(self.app, "_sync_scene_tree_selection"):
                                self.app._sync_scene_tree_selection(found_obj)
                            print(f"[CollabBridge] Selected object '{getattr(found_obj, 'name', target_name)}'")
                        else:
                            print(f"[CollabBridge] Object matching '{target_name}' not found in active model")

                elif atype == "deselect":
                    self.app.deselect_object()
                    print("[CollabBridge] Deselected active object")

                elif atype == "reload":
                    force = action.get("force", True)
                    reset_cam = action.get("reset_camera", False)
                    self.app.reload_active_scene(force_file_reload=force, reset_camera=reset_cam)
                    print(f"[CollabBridge] Reloaded active scene (force={force}, reset_camera={reset_cam})")

                elif atype == "camera":
                    cam_action = action.get("action", "reset")
                    if cam_action == "reset":
                        self.app.reset_camera_callback()
                    print(f"[CollabBridge] Camera action: {cam_action}")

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


# ==============================================================================
# Standalone CLI Client for Querying & Controlling Running Viewer
# ==============================================================================

def query_status(port: int = DEFAULT_PORT) -> Dict[str, Any]:
    """Fetch live status from running CAD viewer."""
    url = f"http://127.0.0.1:{port}/status"
    req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
    with urllib.request.urlopen(req, timeout=1.5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_command(endpoint: str, payload: Optional[Dict[str, Any]] = None, port: int = DEFAULT_PORT) -> Dict[str, Any]:
    """Send command to running CAD viewer."""
    url = f"http://127.0.0.1:{port}/{endpoint.lstrip('/')}"
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "CollabBridgeClient/1.0"}
    )
    with urllib.request.urlopen(req, timeout=2.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    import argparse
    parser = argparse.ArgumentParser(description="CollabBridge CLI: Query & Control Running 3D CAD Viewer")
    parser.add_argument("command", choices=["status", "scenes", "selected", "tweaks", "scene", "select", "deselect", "reload", "camera"], help="Action to perform")
    parser.add_argument("target", nargs="?", default=None, help="Target scene name or object name (for scene or select)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bridge HTTP port (default: 8765)")
    args = parser.parse_args()

    try:
        if args.command == "status":
            res = query_status(args.port)
            print(json.dumps(res, indent=2))
        elif args.command == "scenes":
            res = query_status(args.port)
            print(f"Active Scene: {res.get('active_scene')}")
            print(f"Available Scenes: {', '.join(res.get('available_scenes', []))}")
        elif args.command == "selected":
            res = query_status(args.port)
            sel = res.get("selected_object")
            if sel:
                print(f"Selected Object: {sel.get('name')} | Type: {sel.get('type', sel.get('class'))}")
                print(f"Position: {sel.get('position')} mm")
                print(f"Size: {sel.get('size')} mm")
                print(f"Properties: {json.dumps(sel.get('properties', {}), indent=2)}")
            else:
                print("(No object currently selected)")
        elif args.command == "tweaks":
            res = query_status(args.port)
            tweaks = res.get("ui_tweaks", {})
            if tweaks:
                print(json.dumps(tweaks, indent=2))
            else:
                print("(No UI tweaks recorded)")
        elif args.command == "scene":
            if not args.target:
                print("Error: Specify target scene name, e.g.: python bridge.py scene gsp03s")
                sys.exit(1)
            res = send_command("scene", {"scene": args.target}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "select":
            if not args.target:
                print("Error: Specify object name, e.g.: python bridge.py select floor_slab_main")
                sys.exit(1)
            res = send_command("select", {"name": args.target}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "deselect":
            res = send_command("deselect", {}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "reload":
            res = send_command("reload", {"force": True}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "camera":
            res = send_command("camera", {"action": args.target or "reset"}, port=args.port)
            print(f"Result: {res}")

    except urllib.error.URLError as e:
        print(f"[CollabBridge Client] CAD Viewer is not currently running on port {args.port} (Connection Refused).")
        sys.exit(2)
    except Exception as e:
        print(f"[CollabBridge Client Error] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
