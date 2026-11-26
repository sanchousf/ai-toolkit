"""
CollabBridge: Thread-safe Collaborative Bridge embedding an HTTP REST server inside CAD Viewer.
"""

from __future__ import annotations

import atexit
import json
import queue
import sys
import threading
import time
from http.server import HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .request_handler import _BridgeRequestHandler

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


__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_HOST",
    "_json_serializable",
    "CollabBridge",
]
