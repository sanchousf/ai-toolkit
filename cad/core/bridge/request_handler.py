"""
HTTP Request Handler for the CollabBridge REST API.
"""

from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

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


BridgeRequestHandler = _BridgeRequestHandler

__all__ = ["_BridgeRequestHandler", "BridgeRequestHandler"]
