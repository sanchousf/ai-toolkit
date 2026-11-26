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
import atexit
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
        if path.startswith("/api"):
            path = path[4:]
        if not path:
            path = "/"
        query = urllib.parse.parse_qs(parsed.query)

        if path in ("", "/", "/status"):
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
        elif path in ("/drawings", "/annotations", "/scratchpad"):
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, snapshot.get("drawings", {"stroke_count": 0, "strokes": []}))
        elif path in ("/scratchpad/color", "/drawings/color", "/color"):
            snapshot = bridge.get_snapshot()
            drawings = snapshot.get("drawings", {})
            self._send_json_response(200, {
                "active_stroke_color": drawings.get("active_stroke_color", [255, 215, 0, 255]),
                "active_color_name": drawings.get("active_color_name", "yellow"),
                "available_palette": drawings.get("available_palette", {}),
            })
        elif path in ("/measurements", "/measures"):
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, {
                "measurements": snapshot.get("measurements", []),
                "count": len(snapshot.get("measurements", []))
            })
        elif path in ("/tools", "/tool"):
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, {
                "tool_mode": snapshot.get("tool_mode", "select"),
                "gizmo": snapshot.get("gizmo", {}),
                "grid": snapshot.get("grid", {})
            })
        elif path in ("/analysis/print_check", "/print_check", "/printability"):
            model = bridge.get_active_model()
            from ..analysis import analyze_printability
            bed = query.get("bed", ["bambu"])[0]
            if model is not None:
                report = analyze_printability(model, bed_spec=bed)
                self._send_json_response(200, report.to_dict())
            else:
                self._send_json_response(404, {"error": "No model active"})
        elif path in ("/analysis/topology", "/diagnostics/topology", "/topology"):
            target_obj_name = query.get("target", [None])[0] or query.get("name", [None])[0]
            model = None
            if target_obj_name:
                model = bridge._find_object_by_name(bridge.get_active_model(), target_obj_name)
            if model is None:
                model = bridge.get_active_model()
            if model is not None:
                from ..analysis.topology import analyze_topology
                min_deb = float(query.get("min_debris", [1.0])[0])
                report = analyze_topology(model, min_debris_volume=min_deb)
                self._send_json_response(200, report.to_dict())
            else:
                self._send_json_response(404, {"error": "No model active"})
        elif path in ("/assembly/status", "/assembly"):
            snapshot = bridge.get_snapshot()
            self._send_json_response(200, snapshot.get("assembly", {}))
        elif path == "/object" or path.startswith("/object/"):
            target_name = query.get("name", [""])[0] if path == "/object" else urllib.parse.unquote(path[len("/object/"):].strip())
            if not target_name:
                self._send_json_response(400, {"error": "Missing 'name' query parameter"})
                return
            obj_info = bridge.get_object_info(target_name)
            if obj_info is not None:
                self._send_json_response(200, {"status": "ok", "object": obj_info})
            else:
                self._send_json_response(404, {"error": f"Object '{target_name}' not found"})
        elif path in ("/schema", "/schemas"):
            type_query = query.get("type", [None])[0]
            from ..introspection import get_primitives_schema, get_operations_schema, get_schema_for_type

            if type_query:
                s = get_schema_for_type(type_query)
                if s is not None:
                    self._send_json_response(200, {"status": "ok", "type": type_query, "schema": s})
                else:
                    self._send_json_response(404, {"status": "error", "error": f"Type '{type_query}' not found in schemas"})
            else:
                self._send_json_response(200, {
                    "status": "ok",
                    "primitives": get_primitives_schema(),
                    "operations": get_operations_schema(),
                })
        elif path in ("/scene/tree", "/tree"):
            self._send_json_response(200, bridge.get_scene_tree())
        elif path in ("/scene/code", "/code"):
            entry = bridge.get_active_scene_entry()
            if entry is not None:
                code_text = entry.get_code() if hasattr(entry, "get_code") else None
                self._send_json_response(200, {
                    "status": "ok",
                    "name": getattr(entry, "display_name", str(entry)),
                    "key": getattr(entry, "key", str(entry)),
                    "source": "memory" if getattr(entry, "file_path", None) is None else "file",
                    "file_path": str(entry.file_path) if getattr(entry, "file_path", None) else None,
                    "code": code_text,
                })
            else:
                self._send_json_response(404, {"status": "error", "error": "No active scene loaded"})
        elif path in ("/diagnostics/last-error", "/last-error", "/diagnostics"):
            self._send_json_response(200, {"status": "ok", "last_error": bridge.get_last_error()})
        else:
            self._send_json_response(404, {"error": f"Path '{self.path}' not found"})

    def do_POST(self) -> None:
        bridge: CollabBridge = getattr(self.server, "bridge", None)
        if bridge is None:
            self._send_json_response(500, {"error": "Bridge reference not available"})
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        if path.startswith("/api"):
            path = path[4:]
        if not path:
            path = "/"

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
        elif path in ("/visibility", "/hide", "/show"):
            target_name = post_data.get("name") or post_data.get("target")
            if not target_name:
                self._send_json_response(400, {"error": "Missing 'name' parameter in JSON payload"})
                return
            vis = post_data.get("visible", False if path == "/hide" else True)
            bridge.queue_action({"type": "set_visibility", "name": str(target_name), "visible": bool(vis)})
            self._send_json_response(200, {
                "status": "queued",
                "action": "set_visibility",
                "name": target_name,
                "visible": bool(vis)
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
        elif path in ("/drawings/clear", "/clear_drawings", "/scratchpad/clear"):
            bridge.queue_action({"type": "clear_drawings"})
            self._send_json_response(200, {
                "status": "queued",
                "action": "clear_drawings"
            })
        elif path in ("/scratchpad/color", "/drawings/color", "/color"):
            color_val = post_data.get("color") or post_data.get("value") or "yellow"
            stroke_idx = post_data.get("stroke_index", None)
            bridge.queue_action({"type": "set_stroke_color", "color": color_val, "stroke_index": stroke_idx})
            self._send_json_response(200, {
                "status": "queued",
                "action": "set_stroke_color",
                "color": color_val,
                "stroke_index": stroke_idx
            })
        elif path in ("/gizmo/mode", "/tool"):
            mode = post_data.get("mode") or post_data.get("tool_mode") or "select"
            bridge.queue_action({"type": "set_tool_mode", "mode": str(mode)})
            self._send_json_response(200, {
                "status": "queued",
                "action": "set_tool_mode",
                "mode": mode
            })
        elif path in ("/object/translate", "/translate"):
            target_name = post_data.get("name")
            delta = post_data.get("delta", [0, 0, 0])
            bridge.queue_action({"type": "translate_object", "name": target_name, "delta": delta})
            self._send_json_response(200, {
                "status": "queued",
                "action": "translate_object",
                "name": target_name,
                "delta": delta
            })
        elif path in ("/object/rotate", "/rotate"):
            target_name = post_data.get("name")
            delta = post_data.get("delta", [0, 0, 0])
            bridge.queue_action({"type": "rotate_object", "name": target_name, "delta": delta})
            self._send_json_response(200, {
                "status": "queued",
                "action": "rotate_object",
                "name": target_name,
                "delta": delta
            })
        elif path in ("/object/scale", "/scale"):
            target_name = post_data.get("name")
            factor = post_data.get("factor") or post_data.get("scale", [1, 1, 1])
            bridge.queue_action({"type": "scale_object", "name": target_name, "scale": factor})
            self._send_json_response(200, {
                "status": "queued",
                "action": "scale_object",
                "name": target_name,
                "scale": factor
            })
        elif path in ("/measure", "/measurement"):
            action_type = post_data.get("action", "add")
            if action_type == "clear":
                bridge.queue_action({"type": "clear_measurements"})
                self._send_json_response(200, {"status": "queued", "action": "clear_measurements"})
            else:
                p1 = post_data.get("point1", [0, 0, 0])
                p2 = post_data.get("point2", [0, 0, 0])
                bridge.queue_action({"type": "add_measurement", "point1": p1, "point2": p2})
                import math
                dist = math.dist(p1, p2)
                self._send_json_response(200, {
                    "status": "queued",
                    "action": "add_measurement",
                    "point1": p1,
                    "point2": p2,
                    "distance_mm": round(dist, 3)
                })
        elif path in ("/scratchpad/to_solid", "/scratchpad/sweep"):
            idx = int(post_data.get("stroke_index", -1))
            radius = float(post_data.get("radius", 2.5))
            segments = int(post_data.get("segments", 16))
            bridge.queue_action({"type": "stroke_to_solid", "stroke_index": idx, "radius": radius, "segments": segments})
            self._send_json_response(200, {
                "status": "queued",
                "action": "stroke_to_solid",
                "stroke_index": idx,
                "radius": radius,
                "segments": segments
            })
        elif path in ("/scratchpad/to_polyline", "/scratchpad/polyline"):
            idx = int(post_data.get("stroke_index", -1))
            thickness = float(post_data.get("thickness", 1.5))
            bridge.queue_action({"type": "stroke_to_polyline", "stroke_index": idx, "thickness": thickness})
            self._send_json_response(200, {
                "status": "queued",
                "action": "stroke_to_polyline",
                "stroke_index": idx,
                "thickness": thickness
            })
        elif path in ("/assembly/explode", "/explode"):
            ratio = float(post_data.get("ratio", 0.0))
            bridge.queue_action({"type": "set_exploded_ratio", "ratio": ratio})
            self._send_json_response(200, {"status": "queued", "action": "set_exploded_ratio", "ratio": ratio})
        elif path in ("/analysis/auto_orient", "/auto_orient"):
            bed = post_data.get("bed_spec", "bambu")
            bridge.queue_action({"type": "auto_orient", "bed_spec": bed})
            self._send_json_response(200, {"status": "queued", "action": "auto_orient", "bed_spec": bed})
        elif path in ("/section", "/clip", "/section_plane", "/clipping_plane"):
            action_val = str(post_data.get("action", "")).lower()
            if action_val in ("clear", "reset") or post_data.get("clear"):
                bridge.queue_action({"type": "set_section_plane", "enabled": False})
                self._send_json_response(200, {"status": "queued", "action": "clear_section_plane"})
            else:
                axis = str(post_data.get("axis", "Z"))
                offset = float(post_data.get("offset", 0.0))
                flip = bool(post_data.get("flip", False))
                enabled = bool(post_data.get("enabled", True))
                bridge.queue_action({
                    "type": "set_section_plane",
                    "axis": axis,
                    "offset": offset,
                    "flip": flip,
                    "enabled": enabled,
                })
                self._send_json_response(200, {
                    "status": "queued",
                    "action": "set_section_plane",
                    "axis": axis,
                    "offset": offset,
                    "flip": flip,
                    "enabled": enabled,
                })
        elif path in ("/model/fill_cavity", "/fill_cavity", "/cavity/fill", "/cavity"):
            target_name = post_data.get("target") or post_data.get("name")
            close_holes = bool(post_data.get("close_internal_holes", True))
            overlap = float(post_data.get("buffer_overlap", 0.5))
            plug_only = bool(post_data.get("plug_only", False))
            algorithm = post_data.get("algorithm")
            auto_cap = bool(post_data.get("auto_cap", False))
            axis = str(post_data.get("axis", "Z"))
            step = float(post_data.get("step", 0.5))
            min_vol = float(post_data.get("min_volume", post_data.get("min_vol", 50.0)))
            min_c = post_data.get("min_coord", post_data.get("min_z"))
            max_c = post_data.get("max_coord", post_data.get("max_z"))
            if min_c is not None:
                min_c = float(min_c)
            if max_c is not None:
                max_c = float(max_c)
            action_payload = {
                "type": "fill_cavity",
                "target": target_name,
                "close_internal_holes": close_holes,
                "buffer_overlap": overlap,
                "plug_only": plug_only,
                "algorithm": algorithm,
                "auto_cap": auto_cap,
                "axis": axis,
                "step": step,
                "min_volume": min_vol,
                "min_coord": min_c,
                "max_coord": max_c,
            }
            bridge.queue_action(action_payload)
            resp_data = {"status": "queued", "action": "fill_cavity"}
            resp_data.update(action_payload)
            self._send_json_response(200, resp_data)
        elif path in ("/export", "/export_cad"):
            file_path = post_data.get("file_path")
            fmt = post_data.get("format") or (Path(file_path).suffix.lstrip(".") if file_path and file_path not in ("-", "memory") else "stl")
            in_mem = bool(post_data.get("in_memory") or file_path in ("-", "memory", None))
            is_ascii = bool(post_data.get("ascii") or post_data.get("ascii_stl") or fmt in ("stl_ascii", "stla"))
            if in_mem and bridge.app and getattr(bridge.app, "active_scene", None):
                try:
                    model = bridge.app.active_scene.get_model()
                    from ..io import CADExporter
                    data_b = CADExporter.export_to_bytes(model, file_format=fmt, ascii=is_ascii)
                    import base64
                    self._send_json_response(200, {
                        "status": "success",
                        "in_memory": True,
                        "format": fmt,
                        "ascii": is_ascii,
                        "size_bytes": len(data_b),
                        "data_base64": base64.b64encode(data_b).decode("ascii"),
                    })
                    return
                except Exception as e:
                    self._send_json_response(500, {"status": "error", "error": str(e)})
                    return
            file_path = file_path or "export.stl"
            bridge.queue_action({"type": "export_cad", "file_path": file_path, "format": fmt, "ascii": is_ascii})
            self._send_json_response(200, {"status": "queued", "action": "export_cad", "file_path": file_path, "format": fmt, "ascii": is_ascii})
        elif path in ("/scene/code", "/load_code"):
            code_str = post_data.get("code")
            if not code_str:
                self._send_json_response(400, {"error": "Missing 'code' parameter in JSON payload"})
                return
            name = post_data.get("name") or post_data.get("scene") or "in_memory_scene"
            bridge.queue_action({"type": "load_scene_code", "code": code_str, "name": str(name)})
            self._send_json_response(200, {
                "status": "queued",
                "action": "load_scene_code",
                "name": name,
            })
        elif path in ("/project/load", "/project/push", "/load_project"):
            proj_path = post_data.get("path") or post_data.get("project_dir")
            scenes_payload = post_data.get("scenes")
            if not proj_path and not scenes_payload:
                self._send_json_response(400, {"error": "Missing 'path' or 'scenes' parameter in JSON payload"})
                return
            default_scene = post_data.get("default_scene") or post_data.get("scene")
            replace = bool(post_data.get("replace", False))
            bridge.queue_action({
                "type": "load_project",
                "path": proj_path,
                "scenes": scenes_payload,
                "default_scene": default_scene,
                "replace": replace,
            })
            self._send_json_response(200, {
                "status": "queued",
                "action": "load_project",
                "path": proj_path,
                "default_scene": default_scene,
                "replace": replace,
            })
        elif path in ("/scene/new", "/scene/create", "/new_scene"):
            name = post_data.get("name") or "New In-Memory Scene"
            code_str = post_data.get("code")
            if not code_str:
                code_str = f'''from cad.scene import CadScene, BoxModel

class InMemScene(CadScene):
    name = "{name}"

    def __init__(self):
        super().__init__()
        self.box = BoxModel(30, 30, 20)
        self.box.name = "Box"
        self.box.color = (70, 160, 240, 255)
        self.model = self.construct_model()

    def construct_model(self):
        return self.box
'''
            bridge.queue_action({"type": "load_scene_code", "code": code_str, "name": str(name)})
            self._send_json_response(200, {
                "status": "queued",
                "action": "create_new_scene",
                "name": name,
            })
        elif path in ("/object", "/get_object", "/inspect"):
            target_name = post_data.get("name") or post_data.get("target")
            if not target_name:
                self._send_json_response(400, {"error": "Missing 'name' parameter in JSON payload"})
                return
            obj_info = bridge.get_object_info(str(target_name))
            if obj_info is not None:
                self._send_json_response(200, {"status": "ok", "object": obj_info})
            else:
                self._send_json_response(404, {"error": f"Object '{target_name}' not found"})
        elif path in ("/action/validate", "/validate"):
            val_type = post_data.get("type") or post_data.get("action")
            if val_type in ("scene", "check") or post_data.get("scene") or post_data.get("scene_file"):
                target = post_data.get("scene_file") or post_data.get("scene")
                from cad.check import validate_scene
                if validate_scene and target:
                    res = validate_scene(target, params_override=post_data.get("params"))
                    self._send_json_response(200, {
                        "status": "ok",
                        "valid": res.success,
                        "report": res.to_dict(),
                    })
                else:
                    self._send_json_response(200, {"status": "ok", "valid": True, "message": "Target validated"})
            elif val_type in ("translate", "rotate", "scale"):
                target_name = post_data.get("name")
                obj_info = bridge.get_object_info(str(target_name))
                if obj_info:
                    self._send_json_response(200, {"status": "ok", "valid": True, "target": target_name})
                else:
                    self._send_json_response(200, {"status": "error", "valid": False, "message": f"Object '{target_name}' not found"})
            else:
                self._send_json_response(200, {"status": "ok", "valid": True, "action": val_type})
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
        port: Optional[int] = None,
        host: str = DEFAULT_HOST,
        state_file: Optional[Path] = None,
        config_dir: Optional[Union[str, Path]] = None,
        config_file: Optional[Union[str, Path]] = None,
    ):
        self.app: Optional[Any] = app
        self.host: str = host
        if port is None:
            from ..config import get_bridge_port
            self.port: int = get_bridge_port(None, config_dir=config_dir, config_file=config_file)
        else:
            self.port: int = int(port)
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
                size_p = [float(v) for v in b_size]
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
                if atype == "load_scene_code":
                    code_str = action.get("code", "")
                    scene_name = action.get("name", "in_memory_scene")
                    try:
                        import importlib
                        for mod_name in ("cad.core.geometry.file_model", "cad.core.geometry", "cad.scene"):
                            if mod_name in sys.modules:
                                try:
                                    importlib.reload(sys.modules[mod_name])
                                except Exception:
                                    pass
                        from cad.scene.loader import load_scene_from_code
                        entry = load_scene_from_code(code_str, name=scene_name)
                        if hasattr(self.app, "register_in_memory_scene"):
                            self.app.register_in_memory_scene(entry)
                        else:
                            self.app.scene_entries[entry.key] = entry
                            if entry.key not in self.app.scene_names:
                                self.app.scene_names.insert(0, entry.key)
                            self.app.on_scene_changed(None, entry.key, None)
                        print(f"[CollabBridge] Injected and loaded in-memory scene '{entry.key}'")
                    except Exception as e:
                        import traceback
                        tb = traceback.format_exc()
                        print(f"[CollabBridge] Error loading in-memory scene: {e}\n{tb}")
                        self.set_last_error(f"Error loading in-memory scene: {e}")

                elif atype == "load_project":
                    proj_path = action.get("path")
                    scenes_payload = action.get("scenes")
                    default_scene = action.get("default_scene")
                    replace = bool(action.get("replace", False))
                    try:
                        if hasattr(self.app, "load_project"):
                            loaded_keys = self.app.load_project(
                                project_dir=proj_path,
                                scenes=scenes_payload,
                                default_scene=default_scene,
                                replace=replace,
                            )
                            print(f"[CollabBridge] Loaded project ({len(loaded_keys)} scenes): {loaded_keys}")
                        else:
                            self.set_last_error("Viewer app does not support load_project")
                    except Exception as e:
                        import traceback
                        tb = traceback.format_exc()
                        print(f"[CollabBridge] Error loading project: {e}\n{tb}")
                        self.set_last_error(f"Error loading project: {e}")

                elif atype == "switch_scene":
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

                elif atype in ("set_visibility", "set_visible", "hide_object", "show_object"):
                    target_name = action.get("name", "").strip().lower()
                    vis = action.get("visible", True if atype == "show_object" else False)
                    model = self.app.active_scene.get_model() if self.app.active_scene else None
                    if model is not None:
                        found_obj = self._find_object_by_name(model, target_name)
                        if found_obj is not None:
                            found_obj.visible = vis
                            if hasattr(self.app, "_toggle_object_visibility"):
                                try:
                                    self.app._toggle_object_visibility(found_obj, visible=vis)
                                except Exception:
                                    pass
                            print(f"[CollabBridge] Set visibility of '{getattr(found_obj, 'name', target_name)}' to {vis}")
                        else:
                            print(f"[CollabBridge] Object matching '{target_name}' not found for visibility change")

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

                elif atype == "clear_drawings":
                    if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "scratchpad"):
                        self.app.renderer.scratchpad.clear()
                        self.app.renderer.mark_dirty(False)
                        if hasattr(self.app, "_sync_scratchpad_ui"):
                            self.app._sync_scratchpad_ui()
                        print("[CollabBridge] Cleared all scratchpad drawings")

                elif atype == "set_stroke_color":
                    c_val = action.get("color", "yellow")
                    s_idx = action.get("stroke_index")
                    if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "scratchpad"):
                        sp = self.app.renderer.scratchpad
                        if s_idx is not None:
                            sp.recolor_stroke(int(s_idx), c_val)
                            print(f"[CollabBridge] Recolored stroke {s_idx} to {c_val}")
                        else:
                            new_col = sp.set_color(c_val)
                            print(f"[CollabBridge] Set active stroke color to '{sp.active_color_name}' ({new_col})")
                        if hasattr(self.app, "_sync_scratchpad_color_ui"):
                            self.app._sync_scratchpad_color_ui()
                        self.app.renderer.mark_dirty(False)

                elif atype == "set_tool_mode":
                    mode = action.get("mode", "select")
                    if hasattr(self.app, "renderer"):
                        self.app.renderer.set_tool_mode(mode)
                        self.app.status_message = f"Tool Mode: {mode.capitalize()}"
                        print(f"[CollabBridge] Tool mode set to '{mode}'")

                elif atype == "translate_object":
                    import numpy as np
                    target_name = action.get("name")
                    target_obj = self.app.renderer.selected_object if hasattr(self.app, "renderer") else None
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    if target_name and model:
                        found = self._find_object_by_name(model, target_name)
                        if found:
                            target_obj = found
                    if target_obj is not None:
                        delta = np.array(action.get("delta", [0, 0, 0]), dtype=np.float32)
                        target_obj.position = np.array(target_obj.position, dtype=np.float32) + delta
                        if hasattr(self.app, "renderer"):
                            self.app.renderer.refresh_selected_object_transform()
                            self.app.renderer.mark_dirty(reload_geometry=True)
                        print(f"[CollabBridge] Translated '{getattr(target_obj, 'name', '')}' by {delta}")

                elif atype == "rotate_object":
                    import numpy as np
                    target_name = action.get("name")
                    target_obj = self.app.renderer.selected_object if hasattr(self.app, "renderer") else None
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    if target_name and model:
                        found = self._find_object_by_name(model, target_name)
                        if found:
                            target_obj = found
                    if target_obj is not None:
                        delta = np.array(action.get("delta", [0, 0, 0]), dtype=np.float32)
                        target_obj.rotation = np.array(target_obj.rotation, dtype=np.float32) + delta
                        if hasattr(self.app, "renderer"):
                            self.app.renderer.refresh_selected_object_transform()
                            self.app.renderer.mark_dirty(reload_geometry=True)
                        print(f"[CollabBridge] Rotated '{getattr(target_obj, 'name', '')}' by {delta}")

                elif atype == "scale_object":
                    import numpy as np
                    target_name = action.get("name")
                    target_obj = self.app.renderer.selected_object if hasattr(self.app, "renderer") else None
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    if target_name and model:
                        found = self._find_object_by_name(model, target_name)
                        if found:
                            target_obj = found
                    if target_obj is not None:
                        factor = action.get("scale", [1, 1, 1])
                        if isinstance(factor, (int, float)):
                            factor = [factor, factor, factor]
                        scale_vec = np.array(factor, dtype=np.float32)
                        target_obj.scale = np.array(target_obj.scale, dtype=np.float32) * scale_vec
                        if hasattr(self.app, "renderer"):
                            self.app.renderer.refresh_selected_object_transform()
                            self.app.renderer.mark_dirty(reload_geometry=True)
                        print(f"[CollabBridge] Scaled '{getattr(target_obj, 'name', '')}' by {scale_vec}")

                elif atype == "clear_measurements":
                    if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "measure_tool"):
                        self.app.renderer.measure_tool.clear()
                        self.app.renderer.mark_dirty(False)
                        print("[CollabBridge] Cleared all measurements")

                elif atype == "add_measurement":
                    import numpy as np
                    if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "measure_tool"):
                        p1 = np.array(action.get("point1", [0, 0, 0]), dtype=np.float32)
                        p2 = np.array(action.get("point2", [0, 0, 0]), dtype=np.float32)
                        self.app.renderer.measure_tool.add_measurement(p1, p2)
                        self.app.renderer.mark_dirty(False)
                        print(f"[CollabBridge] Added measurement between {p1} and {p2}")

                elif atype == "stroke_to_solid":
                    idx = action.get("stroke_index", -1)
                    radius = action.get("radius", 2.5)
                    segments = action.get("segments", 16)
                    if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "scratchpad"):
                        solid = self.app.renderer.scratchpad.stroke_to_sweep(idx, radius=radius, segments=segments)
                        if solid:
                            model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                            if model is not None and hasattr(model, "add"):
                                model.add(solid)
                            if hasattr(self.app, "renderer"):
                                self.app.renderer.mark_dirty(reload_geometry=True)
                            if hasattr(self.app, "rebuild_scene_objects_tree"):
                                self.app.rebuild_scene_objects_tree(model)
                            if hasattr(self.app, "update_stats_ui"):
                                self.app.update_stats_ui()
                            print(f"[CollabBridge] Swept stroke {idx} to solid CADPart '{solid.name}'")

                elif atype == "stroke_to_polyline":
                    idx = action.get("stroke_index", -1)
                    thickness = action.get("thickness", 1.5)
                    if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "scratchpad"):
                        poly = self.app.renderer.scratchpad.stroke_to_polyline(idx, thickness=thickness)
                        if poly:
                            model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                            if model is not None and hasattr(model, "add"):
                                model.add(poly)
                            if hasattr(self.app, "renderer"):
                                self.app.renderer.mark_dirty(reload_geometry=True)
                            if hasattr(self.app, "rebuild_scene_objects_tree"):
                                self.app.rebuild_scene_objects_tree(model)
                            if hasattr(self.app, "update_stats_ui"):
                                self.app.update_stats_ui()
                            print(f"[CollabBridge] Converted stroke {idx} to PolylineModel '{poly.name}'")

                elif atype == "set_exploded_ratio":
                    ratio = float(action.get("ratio", 0.0))
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    if model is not None and hasattr(model, "set_exploded_ratio"):
                        model.set_exploded_ratio(ratio)
                    elif hasattr(self.app.active_scene, "set_exploded_ratio"):
                        self.app.active_scene.set_exploded_ratio(ratio)
                    if hasattr(self.app, "renderer"):
                        self.app.renderer.mark_dirty(reload_geometry=True)
                    print(f"[CollabBridge] Updated assembly exploded ratio: {ratio:.2f}")

                elif atype == "auto_orient":
                    bed = action.get("bed_spec", "bambu")
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    if model is not None:
                        from ..analysis import find_optimal_print_orientation
                        _, new_model, report = find_optimal_print_orientation(model, bed_spec=bed)
                        if self.app and self.app.active_scene:
                            self.app.active_scene.model = new_model
                        if hasattr(self.app, "renderer"):
                            self.app.renderer.mark_dirty(reload_geometry=True)
                        if hasattr(self.app, "rebuild_scene_objects_tree"):
                            self.app.rebuild_scene_objects_tree(new_model)
                        print(f"[CollabBridge] Auto-oriented model. Overhang area: {report.overhang_area_mm2:.1f} mm²")

                elif atype == "set_section_plane":
                    enabled = bool(action.get("enabled", True))
                    axis = action.get("axis", "Z")
                    offset = float(action.get("offset", 0.0))
                    flip = bool(action.get("flip", False))
                    if hasattr(self.app, "renderer"):
                        if enabled:
                            self.app.renderer.set_clip_plane(axis=axis, offset=offset, flip=flip, enabled=True)
                            print(f"[CollabBridge] Section plane enabled on axis {axis} at offset {offset:.2f} mm")
                        else:
                            self.app.renderer.clear_clip_plane()
                            print("[CollabBridge] Section plane cleared")

                elif atype == "fill_cavity":
                    target = action.get("target")
                    close_holes = bool(action.get("close_internal_holes", True))
                    overlap = float(action.get("buffer_overlap", 0.5))
                    plug_only = bool(action.get("plug_only", False))
                    algo = action.get("algorithm")
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    target_obj = self._find_object_by_name(model, target) if target else model
                    if target_obj is not None:
                        if algo:
                            from ..analysis.topology import detect_hollow_spaces
                            from cad.scene import SDFGroup, CSGOperation
                            cav_infos = detect_hollow_spaces(
                                target_obj,
                                axis=str(action.get("axis", "Z")),
                                step=float(action.get("step", 0.5)),
                                min_volume=float(action.get("min_volume", 50.0)),
                                min_coord=action.get("min_coord"),
                                max_coord=action.get("max_coord"),
                                algorithm=str(algo),
                                auto_cap=bool(action.get("auto_cap", False)),
                            )
                            if cav_infos:
                                plug_parts = [c.part for c in cav_infos]
                                if plug_only:
                                    result_part = plug_parts[0] if len(plug_parts) == 1 else SDFGroup(objects=plug_parts, op=CSGOperation.UNION, name=f"{getattr(target_obj, 'name', 'Model')}_Plugs")
                                else:
                                    result_part = SDFGroup(objects=[target_obj] + plug_parts, op=CSGOperation.UNION, name=f"{getattr(target_obj, 'name', 'Model')}_Solidified")
                            else:
                                print(f"[CollabBridge] No cavities detected with algorithm '{algo}'. Model unchanged.")
                                result_part = target_obj
                        else:
                            from ..modeling.features import extract_cavity, fill_cavity
                            if plug_only:
                                result_part = extract_cavity(target_obj, close_internal_holes=close_holes, buffer_overlap=overlap)
                            else:
                                result_part = fill_cavity(target_obj, close_internal_holes=close_holes, buffer_overlap=overlap)
                        if self.app and self.app.active_scene:
                            self.app.active_scene.model = result_part
                        if hasattr(self.app, "renderer"):
                            self.app.renderer.mark_dirty(reload_geometry=True)
                        if hasattr(self.app, "rebuild_scene_objects_tree"):
                            self.app.rebuild_scene_objects_tree(result_part)
                        print(f"[CollabBridge] Cavity operation completed: '{getattr(result_part, 'name', 'Model')}'")

                elif atype == "export_cad":
                    fpath = action.get("file_path", "export.stl")
                    fmt = action.get("format")
                    model = self.app.active_scene.get_model() if self.app and self.app.active_scene else None
                    if model is not None:
                        from ..io import CADExporter
                        out_path = CADExporter.export(model, fpath, file_format=fmt, ascii=action.get("ascii", False))
                        print(f"[CollabBridge] Exported CAD file: {out_path}")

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
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"error": f"HTTP {e.code}: {e.reason}"}


def query_object(name: str, port: int = DEFAULT_PORT) -> Dict[str, Any]:
    """Fetch complete object details by name directly from running CAD viewer without altering selection."""
    quoted = urllib.parse.quote(name)
    url = f"http://127.0.0.1:{port}/object?name={quoted}"
    req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8"))
        except Exception:
            return {"error": f"HTTP {e.code}: {e.reason}"}


from cad.version import __version__



def main(argv: Optional[List[str]] = None):
    import argparse
    parser = argparse.ArgumentParser(
        prog="cad-bridge",
        description="CollabBridge CLI: Query & Control Running 3D CAD Viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
commands:
  # Scene & In-Memory Code Management
  code, get-code            Fetch Python source code of the active scene
  push-code, load-code      Inject / update in-memory scene code in running viewer (or '-' for stdin)
  push-project, load-project Push a project directory (cad.config.json / scenes/) to running viewer
  new-scene, create-scene   Create a new isolated in-memory scene without modifying on-disk scenes
  scene <name>              Switch to a specific scene (on-disk or in-memory)
  scenes                    List active scene and all available scenes
  tree                      Inspect hierarchical scene graph / object tree

  # Status & Diagnostics
  status                    Query viewer state, bounding box, face counts, and camera
  selected                  Inspect currently selected object
  get, inspect <obj>        Inspect detailed geometry bounds and properties for an object
  last-error, diagnostics   Show last runtime error or exception traceback
  validate <scene>          Validate a scene file before switching

  # Interaction & Transform
  select <name>             Select an object by name
  deselect                  Clear object selection
  translate <dx,dy,dz>      Translate selected object (or target object)
  rotate <rx,ry,rz>         Rotate selected object in degrees
  scale <factor>            Scale selected object
  camera <preset>           Reset or set camera view ('iso', 'top', 'front', etc.)
  reload                    Force reload active scene from disk or memory

  # 3D Scratchpad & Annotations
  drawings                  List 3D drawn strokes, bounds, lengths, and colors
  clear-drawings            Clear all 3D drawn annotations
  color [name] [idx]        Query or set stroke color
  sweep [idx] [radius]      Sweep 3D stroke into a solid tube CADPart
  polyline [idx] [thick]    Convert stroke into a PolylineModel

  # Analysis & Operations
  print-check [bed]         Run 3D printability analysis on current scene model
  topology [target]         Deep topology & defect diagnostics (Euler, genus, shells, debris)
  section, clip [ax] [off]  Interactive clipping / cross-section plane (e.g. 'section Z 12.0', 'section X 0.0 --flip')
  solidify, plug, fill-cavity [target]  Detect hollow cavities and plug with boolean union (preserves assembly structure)
  auto-orient [bed]         Find optimal print orientation to minimize overhangs
  export <path> [fmt]       Export current scene model to STL, OBJ, GLB, etc.

examples:
  # Create a new in-memory scene tab
  cad-bridge new-scene "My Animated Part"

  # Push in-memory Python code into the active viewer (zero files created)
  cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part

  # Push code from stdin
  cat scene.py | cad-bridge push-code - my_part

  # Read active scene's source code
  cad-bridge code

  # Toggle cross-section clipping plane
  cad-bridge section Z 5.0
  cad-bridge section X 0.0 --flip
  cad-bridge section clear

  # Solidify cavity / plug hollow space
  cad-bridge solidify
  cad-bridge plug "Housing_Assembly" --plug-only

  # Switch between scenes (both on-disk and in-memory)
  cad-bridge scene "in_memory_scene"
  cad-bridge scene "parametric_demo"
"""
    )
    parser.add_argument(
        "-v", "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit."
    )
    parser.add_argument(
        "command",
        choices=[
            "status", "scenes", "selected", "tweaks", "scene", "select", "deselect",
            "reload", "camera", "drawings", "clear-drawings", "color", "get", "inspect",
            "tool", "measure", "translate", "rotate", "scale", "sweep", "polyline",
            "explode", "print-check", "auto-orient", "export",
            "topology", "inspect-topology", "section", "clip", "fill-cavity", "cavity",
            "solidify", "plug",
            "schema", "tree", "last-error", "diagnostics", "validate",
            "code", "get-code", "push-code", "load-code",
            "push-project", "load-project",
            "new-scene", "create-scene"
        ],
        help="Action to perform"
    )
    parser.add_argument("target", nargs="?", default=None, help="Target scene name, object name, tool mode, or command parameter")
    parser.add_argument("value", nargs="?", default=None, help="Secondary parameter (e.g. delta [x,y,z], factor, or radius)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON response")
    parser.add_argument("--ascii", "--ascii-stl", dest="ascii_stl", action="store_true", help="Export STL in ASCII format")
    parser.add_argument("--flip", action="store_true", help="Invert section clipping plane normal")
    parser.add_argument("--clear", action="store_true", help="Clear section clipping plane")
    parser.add_argument("--replace", action="store_true", help="Replace existing scenes when pushing a project")
    parser.add_argument("--close-holes", action="store_true", default=True, help="Close internal hub holes when filling cavity")
    parser.add_argument("--plug-only", action="store_true", help="Return cavity plug only rather than solid merge")
    parser.add_argument("--algorithm", "--cavity-algo", dest="algorithm", default=None, choices=["manifold", "linear_slice", "step_slice"], help="Cavity detection algorithm ('manifold', 'linear_slice', 'step_slice')")
    parser.add_argument("--auto-cap", dest="auto_cap", action="store_true", default=False, help="Auto-cap cavity openings at boundary in manifold mode")
    parser.add_argument("--no-auto-cap", dest="auto_cap", action="store_false", help="Disable auto-capping boundary openings")
    parser.add_argument("--axis", dest="axis", type=str, default="Z", choices=["X", "Y", "Z"], help="Cavity slicing axis (default: Z)")
    parser.add_argument("--step", dest="step", type=float, default=0.5, help="Layer slicing step in mm (default: 0.5)")
    parser.add_argument("--min-vol", "--min-volume", dest="min_vol", type=float, default=50.0, help="Minimum cavity volume in mm³ (default: 50.0)")
    parser.add_argument("--min-z", "--min-coord", dest="min_coord", type=float, default=None, help="Lower cutoff coordinate in mm")
    parser.add_argument("--max-z", "--max-coord", dest="max_coord", type=float, default=None, help="Upper cutoff coordinate in mm")
    parser.add_argument("-p", "--port", type=int, default=None, help=f"Bridge HTTP port (default: from config or {DEFAULT_PORT})")
    parser.add_argument("--config-dir", type=str, default=None, help="Directory containing CAD workspace configuration")
    parser.add_argument("--config", type=str, default=None, help="Path to CAD configuration file (.cadrc, .json, .toml)")
    args = parser.parse_args(argv)

    from ..config import get_bridge_port
    args.port = get_bridge_port(args.port, config_dir=args.config_dir, config_file=args.config)

    try:
        if args.command == "status":
            res = query_status(args.port)
            print(json.dumps(res, indent=2))
        elif args.command == "scenes":
            res = query_status(args.port)
            if args.json:
                print(json.dumps({"active_scene": res.get("active_scene"), "available_scenes": res.get("available_scenes", [])}, indent=2))
            else:
                print(f"Active Scene: {res.get('active_scene')}")
                print(f"Available Scenes: {', '.join(res.get('available_scenes', []))}")
        elif args.command == "selected":
            res = query_status(args.port)
            sel = res.get("selected_object")
            if args.json:
                print(json.dumps(sel, indent=2))
            elif sel:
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
        elif args.command in ("get", "inspect"):
            if not args.target:
                print("Error: Specify object name, e.g.: python bridge.py get core_central_elevators")
                sys.exit(1)
            res = query_object(args.target, port=args.port)
            if "error" in res:
                print(f"Error: {res.get('error')}")
                sys.exit(1)
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                obj = res.get("object", {})
                print(f"Object: {obj.get('name')} | Type: {obj.get('type', obj.get('class'))} | Parent: {obj.get('parent')}")
                pos = obj.get("position", [0, 0, 0])
                size = obj.get("size", [0, 0, 0])
                print(f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] mm")
                print(f"Size (dx, dy, dz): {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} mm")
                bmin = obj.get("min_xyz", [0, 0, 0])
                bmax = obj.get("max_xyz", [0, 0, 0])
                print(f"Bounding Box: [{bmin[0]:.2f}, {bmin[1]:.2f}, {bmin[2]:.2f}] to [{bmax[0]:.2f}, {bmax[1]:.2f}, {bmax[2]:.2f}]")
                if "floor_zone" in obj:
                    fz = obj["floor_zone"]
                    print(f"Floor Zone UV: U={fz.get('u'):.3f}, V={fz.get('v'):.3f}, Width={fz.get('width_du'):.3f}, Height={fz.get('height_dv'):.3f}")
                props = obj.get("properties", {})
                if props:
                    print(f"Properties: {json.dumps(props, indent=2)}")
        elif args.command == "scene":
            if not args.target:
                print("Error: Specify target scene name, e.g.: python bridge.py scene test")
                sys.exit(1)
            res = send_command("scene", {"scene": args.target}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "select":
            if not args.target:
                print("Error: Specify object name, e.g.: python bridge.py select <object_name>")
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
        elif args.command in ("drawings", "annotations"):
            if args.target in ("clear", "reset"):
                res = send_command("drawings/clear", {}, port=args.port)
                print(f"Result: {res}")
            else:
                res = query_status(args.port)
                drawings = res.get("drawings", {})
                cnt = drawings.get("stroke_count", 0)
                if cnt == 0:
                    print("(No scratchpad drawings currently on scene. Hold Ctrl+LMouse in viewer to draw.)")
                else:
                    print(f"=== Scratchpad Annotations ({cnt} strokes) ===")
                    for s in drawings.get("strokes", []):
                        sid = s.get("stroke_id")
                        pts = s.get("point_count")
                        length = s.get("length_mm")
                        bounds = s.get("bounds_3d", {})
                        size = bounds.get("size_mm", [0, 0, 0])
                        centroid = s.get("centroid_3d", [0, 0, 0])
                        uv = s.get("floor_uv", {})
                        zones = s.get("intersected_zones", [])
                        closed_str = " (closed loop)" if s.get("closed") else ""
                        col_name = s.get("color_name") or "yellow"
                        col_hex = s.get("color_hex") or "#FFD700"
                        print(f"Stroke #{sid} [{col_name} {col_hex}]{closed_str}:")
                        print(f"  Points: {pts} | Length: {length} mm")
                        print(f"  Size (dx, dy): {size[0]} x {size[1]} mm")
                        print(f"  Centroid (3D): X={centroid[0]}, Y={centroid[1]}, Z={centroid[2]} mm")
                        print(f"  Floor UV: U=[{uv.get('u_min')}..{uv.get('u_max')}], V=[{uv.get('v_min')}..{uv.get('v_max')}], Centroid=[{uv.get('u_centroid')}, {uv.get('v_centroid')}]")
                        if zones:
                            print(f"  Intersected/Enclosed Floor Zones: {', '.join(zones)}")
                        print()
        elif args.command == "clear-drawings":
            res = send_command("drawings/clear", {}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "color":
            if args.target:
                s_idx = int(args.value) if args.value is not None else None
                res = send_command("scratchpad/color", {"color": args.target, "stroke_index": s_idx}, port=args.port)
                print(f"Result: {res}")
            else:
                url = f"http://127.0.0.1:{args.port}/scratchpad/color"
                req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                if getattr(args, "json", False):
                    print(json.dumps(res, indent=2))
                else:
                    print(f"Active Stroke Color: {res.get('active_color_name')} ({res.get('active_stroke_color')})")
                    print(f"Available Palette: {', '.join(res.get('available_palette', {}).keys())}")
        elif args.command == "tool":
            mode = args.target or "select"
            res = send_command("tool", {"mode": mode}, port=args.port)
            print(f"Tool mode: {res}")
        elif args.command == "measure":
            if args.target == "clear":
                res = send_command("measure", {"action": "clear"}, port=args.port)
                print(f"Result: {res}")
            else:
                res = query_status(args.port)
                measures = res.get("measurements", [])
                if not measures:
                    print("(No active measurements on scene. Switch to Measure tool [M] and click two points.)")
                else:
                    print(f"=== Active Measurements ({len(measures)}) ===")
                    for i, m in enumerate(measures, 1):
                        p1 = m.get("point1", [0, 0, 0])
                        p2 = m.get("point2", [0, 0, 0])
                        dist = m.get("distance_mm", 0.0)
                        print(f"  #{i}: [{p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}] -> [{p2[0]:.1f}, {p2[1]:.1f}, {p2[2]:.1f}] = {dist:.2f} mm")
        elif args.command == "translate":
            target_obj = args.target if args.value is not None else None
            vec_str = args.value if args.value is not None else args.target
            if not vec_str:
                print("Error: Specify translation delta, e.g.: python bridge.py translate 10,0,0")
                sys.exit(1)
            delta = [float(x.strip()) for x in vec_str.split(",")]
            res = send_command("object/translate", {"name": target_obj, "delta": delta}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "rotate":
            target_obj = args.target if args.value is not None else None
            vec_str = args.value if args.value is not None else args.target
            if not vec_str:
                print("Error: Specify rotation delta degrees, e.g.: python bridge.py rotate 0,0,45")
                sys.exit(1)
            delta = [float(x.strip()) for x in vec_str.split(",")]
            res = send_command("object/rotate", {"name": target_obj, "delta": delta}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "scale":
            target_obj = args.target if args.value is not None else None
            val_str = args.value if args.value is not None else args.target
            if not val_str:
                print("Error: Specify scale factor, e.g.: python bridge.py scale 1.5")
                sys.exit(1)
            factor = [float(x.strip()) for x in val_str.split(",")] if "," in val_str else float(val_str)
            res = send_command("object/scale", {"name": target_obj, "scale": factor}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "sweep":
            radius = float(args.target) if args.target else 2.5
            res = send_command("scratchpad/to_solid", {"radius": radius}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "polyline":
            thickness = float(args.target) if args.target else 1.5
            res = send_command("scratchpad/to_polyline", {"thickness": thickness}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "explode":
            if args.target is None:
                print("Error: Specify exploded ratio (0.0 to 1.0), e.g.: bridge.bat explode 0.5")
                sys.exit(1)
            ratio = float(args.target)
            res = send_command("assembly/explode", {"ratio": ratio}, port=args.port)
            print(f"Result: {res}")
        elif args.command == "print-check":
            bed = args.target or "bambu"
            url = f"http://127.0.0.1:{args.port}/analysis/print_check?bed={bed}"
            req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                from ..analysis import PrintabilityReport, PrinterBedSpec
                spec = PrinterBedSpec(name=res["bed_spec"]["name"], size_x=res["bed_spec"]["dimensions"][0], size_y=res["bed_spec"]["dimensions"][1], size_z=res["bed_spec"]["dimensions"][2])
                rep = PrintabilityReport(
                    part_name=res["part_name"],
                    is_watertight=res["is_watertight"],
                    is_manifold=res["is_manifold"],
                    euler_number=res["euler_number"],
                    dimensions_mm=tuple(res["dimensions_mm"]),
                    bed_spec=spec,
                    fits_bed=res["fits_bed"],
                    total_surface_area_mm2=res["total_surface_area_mm2"],
                    overhang_angle_threshold_deg=res["overhang_angle_threshold_deg"],
                    overhang_area_mm2=res["overhang_area_mm2"],
                    overhang_percentage=res["overhang_percentage"],
                    overhang_faces_count=res["overhang_faces_count"],
                    estimated_support_volume_mm3=res["estimated_support_volume_mm3"],
                    bed_contact_area_mm2=res["bed_contact_area_mm2"],
                    min_wall_thickness_mm=res["min_wall_thickness_mm"],
                    has_thin_walls=res["has_thin_walls"],
                    warnings=res.get("warnings", []),
                )
                print("\n" + rep.summary_text() + "\n")
        elif args.command == "auto-orient":
            bed = args.target or "bambu"
            res = send_command("analysis/auto_orient", {"bed_spec": bed}, port=args.port)
            print(f"Result: {res}")
        elif args.command in ("topology", "inspect-topology"):
            target_str = f"?target={urllib.parse.quote(args.target)}" if args.target else ""
            url = f"http://127.0.0.1:{args.port}/analysis/topology{target_str}"
            req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                summary_str = res.get("summary")
                if summary_str:
                    print("\n" + summary_str + "\n")
                else:
                    from ..analysis.topology import TopologyReport
                    rep_fields = {k: v for k, v in res.items() if k in getattr(TopologyReport, "__dataclass_fields__", {})}
                    rep = TopologyReport(**rep_fields)
                    print("\n" + rep.summary_text() + "\n")
        elif args.command in ("section", "clip"):
            if args.target in ("clear", "reset") or getattr(args, "clear", False):
                res = send_command("section", {"action": "clear"}, port=args.port)
                print(f"Result: {res}")
            else:
                axis = args.target or "Z"
                offset = float(args.value) if args.value is not None else 0.0
                flip = bool(getattr(args, "flip", False))
                res = send_command("section", {"axis": axis, "offset": offset, "flip": flip, "enabled": True}, port=args.port)
                print(f"Result: {res}")
        elif args.command in ("fill-cavity", "cavity", "solidify", "plug"):
            target_obj = args.target if args.target not in ("--plug-only", "--close-holes") else None
            plug_only = bool(getattr(args, "plug_only", False) or args.command == "plug")
            close_holes = bool(getattr(args, "close_holes", True))
            cmd_data = {
                "target": target_obj,
                "plug_only": plug_only,
                "close_internal_holes": close_holes,
            }
            if getattr(args, "algorithm", None):
                cmd_data["algorithm"] = args.algorithm
            if getattr(args, "auto_cap", False):
                cmd_data["auto_cap"] = args.auto_cap
            if getattr(args, "axis", None):
                cmd_data["axis"] = args.axis
            if getattr(args, "step", None) is not None:
                cmd_data["step"] = args.step
            if getattr(args, "min_vol", None) is not None:
                cmd_data["min_volume"] = args.min_vol
            if getattr(args, "min_coord", None) is not None:
                cmd_data["min_coord"] = args.min_coord
            if getattr(args, "max_coord", None) is not None:
                cmd_data["max_coord"] = args.max_coord
            res = send_command("fill_cavity", cmd_data, port=args.port)
            print(f"Result: {res}")
        elif args.command == "export":
            if not args.target:
                print("Error: Specify output file path, e.g.: bridge.bat export model.glb (or 'memory' / '-' for in-memory)")
                sys.exit(1)
            target_p = args.target
            is_ascii = getattr(args, "ascii_stl", False) or getattr(args, "value", "") in ("ascii", "stl_ascii")
            if target_p in ("-", "memory"):
                res = send_command("export", {"in_memory": True, "format": args.value or "stl", "ascii": is_ascii}, port=args.port)
            else:
                res = send_command("export", {"file_path": target_p, "format": args.value, "ascii": is_ascii}, port=args.port)
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                if res.get("in_memory"):
                    fmt_desc = f"{res.get('format', '').upper()} (ASCII)" if res.get("ascii") else res.get("format", "").upper()
                    print(f"Exported in memory: {res.get('size_bytes')} bytes ({fmt_desc})")
                else:
                    print(f"Result: {res}")
        elif args.command == "schema":
            url = f"http://127.0.0.1:{args.port}/schema"
            if args.target:
                url += f"?type={urllib.parse.quote(args.target)}"
            req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            print(json.dumps(res, indent=2))
        elif args.command == "tree":
            url = f"http://127.0.0.1:{args.port}/scene/tree"
            req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                def _print_tree(node, depth=0):
                    if not node:
                        return
                    indent = "  " * depth
                    n = node.get("name", "Unnamed")
                    t = node.get("type", node.get("class", ""))
                    f = node.get("face_count", 0)
                    dims = node.get("dimensions_mm", [0, 0, 0])
                    dim_str = f" [{dims[0]} x {dims[1]} x {dims[2]} mm]" if any(dims) else ""
                    print(f"{indent}- {n} ({t}, {f} faces){dim_str}")
                    for child in node.get("children", []):
                        _print_tree(child, depth + 1)

                print(f"=== Scene Graph: {res.get('active_scene')} ===")
                _print_tree(res.get("tree"))
        elif args.command in ("last-error", "diagnostics"):
            url = f"http://127.0.0.1:{args.port}/diagnostics/last-error"
            req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                err = res.get("last_error")
                if err:
                    print(f"=== Last Recorded Error ===")
                    print(f"Code: {err.get('code')} | Title: {err.get('title')}")
                    print(f"Message: {err.get('message')}")
                    if err.get("location"):
                        print(f"Location: {err.get('location')}")
                    if err.get("hint"):
                        print(f"Hint: {err.get('hint')}")
                else:
                    print("(No errors recorded)")
        elif args.command == "validate":
            res = send_command("action/validate", {"type": "scene", "scene": args.target}, port=args.port)
            print(json.dumps(res, indent=2))
        elif args.command in ("code", "get-code"):
            url = f"http://127.0.0.1:{args.port}/scene/code"
            req = urllib.request.Request(url, headers={"User-Agent": "CollabBridgeClient/1.0"})
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                code_text = res.get("code")
                if code_text:
                    try:
                        print(code_text)
                    except UnicodeEncodeError:
                        enc = sys.stdout.encoding or "utf-8"
                        print(code_text.encode(enc, errors="replace").decode(enc, errors="replace"))
                else:
                    print(f"(No code available for scene '{res.get('name')}')")
        elif args.command in ("push-code", "load-code"):
            code_str = None
            if args.target == "-":
                code_str = sys.stdin.read()
            elif args.target and (os.path.isfile(args.target) or args.target.endswith(".py")):
                code_str = Path(args.target).read_text(encoding="utf-8")
            elif args.target:
                code_str = args.target
            else:
                code_str = sys.stdin.read()
            name_val = args.value or "in_memory_scene"
            res = send_command("scene/code", {"code": code_str, "name": name_val}, port=args.port)
            print(f"Result: {res}")
        elif args.command in ("push-project", "load-project"):
            proj_dir = Path(args.target or ".").expanduser().resolve()
            if not proj_dir.is_dir():
                print(f"[CollabBridge Client Error] Project directory not found: {proj_dir}")
                sys.exit(1)
            payload = {
                "path": str(proj_dir),
                "default_scene": args.value,
                "replace": bool(getattr(args, "replace", False)),
            }
            res = send_command("project/load", payload, port=args.port)
            print(f"Result: {res}")
        elif args.command in ("new-scene", "create-scene"):
            name_val = args.target or "New In-Memory Scene"
            res = send_command("scene/new", {"name": name_val}, port=args.port)
            print(f"Result: {res}")

    except urllib.error.URLError as e:
        print(f"[CollabBridge Client] CAD Viewer is not currently running on port {args.port} (Connection Refused).")
        sys.exit(2)
    except Exception as e:
        print(f"[CollabBridge Client Error] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
