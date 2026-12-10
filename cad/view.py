"""
3D CAD & Scene Viewer.
Main application providing 3D viewport, camera controls, multi-format CAD file management (save/load GLB, STL, OBJ, PLY, BLEND, DXF, SVG),
and dynamic scene loading from 'scripts/scenes/'.
"""

from __future__ import annotations
import os
import sys
import time
import math
import threading
import argparse
import inspect
import importlib
import importlib.util
from enum import Enum
from pathlib import Path
from typing import Dict, Any, Optional, Sequence, Type, Callable, List, Tuple, Union
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
parent_root = WORKSPACE_ROOT.parent
if str(parent_root) not in sys.path:
    sys.path.insert(0, str(parent_root))

# On Windows, set explicit AppUserModelID and attach to interactive Default desktop
# BEFORE GLFW or Dear PyGui initialize any window/COM hooks so the taskbar uses our custom icon.
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("sanchousf.ai_toolkit.cad")
        _user32 = ctypes.windll.user32
        _h_default = _user32.OpenDesktopW("default", 0, False, 0x1FF)
        if _h_default:
            _user32.SetThreadDesktop(_h_default)
    except Exception:
        pass

import dearpygui.dearpygui as dpg
import dearpygui._dearpygui as _internal_dpg

# Guard against DearPyGui C-level segfaults when does_item_exist is called before create_context()
if not getattr(_internal_dpg, "_context_guard_installed", False):
    _dpg_orig_create_context = _internal_dpg.create_context
    _dpg_orig_destroy_context = _internal_dpg.destroy_context
    _dpg_orig_does_item_exist = _internal_dpg.does_item_exist
    _dpg_context_active = False

    def _safe_create_context(*args, **kwargs):
        global _dpg_context_active
        res = _dpg_orig_create_context(*args, **kwargs)
        _dpg_context_active = True
        return res

    def _safe_destroy_context(*args, **kwargs):
        global _dpg_context_active
        _dpg_context_active = False
        return _dpg_orig_destroy_context(*args, **kwargs)

    def _safe_does_item_exist(item, **kwargs):
        if not _dpg_context_active:
            return False
        try:
            return _dpg_orig_does_item_exist(item, **kwargs)
        except Exception:
            return False

    _internal_dpg.create_context = _safe_create_context
    _internal_dpg.destroy_context = _safe_destroy_context
    _internal_dpg.does_item_exist = _safe_does_item_exist
    dpg.create_context = _safe_create_context
    dpg.destroy_context = _safe_destroy_context
    dpg.does_item_exist = _safe_does_item_exist
    _internal_dpg._context_guard_installed = True
from cad.scene import (
    BaseScene,
    EmptyScene,
    ErrorScene,
    ModelWrapperScene,
    SceneEntry,
    discover_scenes,
    resolve_scene,
    load_scene_from_file,
    load_scene_from_code,
)
from cad.core.geometry import MeshObject, ObjectGroup, STLHelper
from cad.core.geometry.enums import CavityAlgorithm, CSGOperation, OriginMode
from cad.core.geometry.vector import Axis
from cad.core.sdf import (
    SDFGroup,
    SDFOperation,
    CompositeOp,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    SolidifyOp,
    CavitiesOp,
    PlugOp,
    SmoothUnionOp,
    SmoothIntersectionOp,
    SmoothDifferenceOp,
    BlendOp,
)
from cad.core.rendering import PreviewRenderer, GizmoMode, GizmoSpace, GridPlane, HAS_OPENGL
from cad.core.primitives import get_system_fonts_map, resolve_font_path, get_available_fonts
from cad.core.bridge import CollabBridge
from cad.core.io import CADExporter, CADLoader
from cad.core.modeling import fill_cavity
from cad.core.analysis import analyze_printability, find_optimal_print_orientation, PrinterBedSpec, PRINTER_PRESETS
from cad.core.common import (
    is_blender_installed,
    is_remesh_installed,
    get_available_formats,
    get_installed_capabilities,
)



def get_object_icon(obj: Any) -> str:
    """Return an intuitive emoji icon according to object class type."""
    cls_name = obj.__class__.__name__ if hasattr(obj, "__class__") else type(obj).__name__
    if "SDF" in cls_name:
        return "🔮"
    if isinstance(obj, ObjectGroup) or hasattr(obj, "children"):
        return "📁"
    if "Box" in cls_name:
        return "⬛"
    if "Sphere" in cls_name:
        return "⚪"
    if "Cylinder" in cls_name or "Capsule" in cls_name:
        return "🥫"
    if "Cone" in cls_name:
        return "🔺"
    if "Torus" in cls_name:
        return "🍩"
    if "Assembly" in cls_name:
        return "🗃️"
    if "CADPart" in cls_name or "Part" in cls_name:
        return "⚙️"
    if "Wedge" in cls_name:
        return "📐"
    if "Prism" in cls_name:
        return "⬡"
    if "Extrude" in cls_name:
        return "🏛️"
    if "Revolve" in cls_name:
        return "🔄"
    if "Sweep" in cls_name:
        return "〰️"
    if "Loft" in cls_name:
        return "🏺"
    return "🔷"



class SceneViewerApp:
    """
    Modular 3D CAD & Scene Viewer Application.
    Supports dynamic scene selection, arbitrary scene file loading from anywhere on disk,
    real-time 3D rendering, flying camera, and STL export.
    """

    def __init__(
        self,
        window_width: int = 1200,
        window_height: int = 750,
        initial_scene: Optional[str] = None,
        scenes_dir: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        scene_file: Optional[Union[str, Path]] = None,
        use_opengl: Optional[bool] = None,
        start_bridge: bool = True,
        bridge_port: Optional[int] = None,
        config_dir: Optional[Union[str, Path]] = None,
        config_file: Optional[Union[str, Path]] = None,
        debug: bool = False,
        in_memory_code: Optional[str] = None,
        slice_enabled: bool = False,
        slice_axis: str = "Z",
        slice_offset: float = 0.0,
        slice_flip: bool = False,
        solidify: bool = False,
    ):
        self.window_width: int = window_width
        self.window_height: int = window_height
        self._start_bridge: bool = start_bridge
        self._config_dir = config_dir
        self._config_file = config_file
        self.debug: bool = debug
        self._last_error: Optional[Dict[str, Any]] = None
        self._init_slice_enabled: bool = bool(slice_enabled)
        self._init_slice_axis: str = str(slice_axis or "Z").upper()
        self._init_slice_offset: float = float(slice_offset or 0.0)
        self._init_slice_flip: bool = bool(slice_flip)
        self._init_solidify: bool = bool(solidify)

        if self.debug:
            print("[DEBUG] Initializing SceneViewerApp...")

        from cad.core.config import resolve_scene_and_dirs, _normalize_dir_entries
        if scenes_dir and initial_scene:
            self.scenes_dirs: List[Path] = _normalize_dir_entries(scenes_dir) or [WORKSPACE_ROOT]
            self.scenes_dir: Path = self.scenes_dirs[0]
        else:
            self.scenes_dirs, def_sc = resolve_scene_and_dirs(
                scenes_dir=scenes_dir,
                scene=initial_scene,
                config_dir=config_dir,
                config_file=config_file,
                default_dir=WORKSPACE_ROOT,
            )
            self.scenes_dir = self.scenes_dirs[0]
            if not initial_scene:
                initial_scene = def_sc

        from cad.core.config import get_bridge_port
        self._bridge_port: int = get_bridge_port(bridge_port, config_dir=config_dir, config_file=config_file)
        explicit_files = [Path(scene_file).expanduser().resolve()] if scene_file else []

        # Discovered scenes mapping
        self.scene_entries: Dict[str, SceneEntry] = discover_scenes(
            directories=[d for d in self.scenes_dirs if d.is_dir()],
            explicit_files=explicit_files,
        )

        # In-memory scene injection from startup code
        if in_memory_code:
            try:
                mem_entry = load_scene_from_code(in_memory_code, name="in_memory_scene")
                self.scene_entries[mem_entry.key] = mem_entry
                initial_scene = mem_entry.key
            except Exception as e:
                print(f"[ERROR] Failed to compile in-memory scene code: {e}")

        # Fallback to EmptyScene if no scene files exist in the target directory
        if not self.scene_entries:
            empty_entry = SceneEntry(
                key="Empty Scene (empty)",
                display_name="Empty Scene",
                stem="empty",
                module_name="empty",
                file_path=None,
                factory=EmptyScene,
                scene_cls=EmptyScene,
            )
            self.scene_entries[empty_entry.key] = empty_entry

        # Safety & Fallback State
        self._last_valid_model: Optional[MeshObject] = None
        self._fallback_empty_model: MeshObject = MeshObject("FallbackEmpty")
        self._last_model_err_log_time: float = 0.0
        self._last_frame_err_time: float = 0.0

        # Resolve initial scene (in-memory, direct file, name match, or first available)
        query = initial_scene if in_memory_code else (scene_file if scene_file else initial_scene)
        try:
            self.active_scene_name, entry = resolve_scene(self.scene_entries, str(query) if query else None)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            err_entry = SceneEntry(
                key="⚠️ Startup Error (broken)",
                display_name="⚠️ Startup Error",
                stem="error",
                module_name="error",
                file_path=Path(scene_file).resolve() if scene_file else None,
                factory=lambda: ErrorScene("Startup", error=e, traceback_str=tb),
                scene_cls=ErrorScene,
            )
            self.scene_entries[err_entry.key] = err_entry
            self.active_scene_name, entry = err_entry.key, err_entry

        self.scene_names: List[str] = list(self.scene_entries.keys())
        self.scene_factories: Dict[str, Callable[[], BaseScene]] = {
            k: e.factory for k, e in self.scene_entries.items()
        }

        try:
            self.active_scene: BaseScene = entry.factory()
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[ERROR] Scene '{entry.display_name}' crashed during instantiation: {e}\n{tb}")
            self.active_scene = ErrorScene(
                scene_name=entry.display_name,
                error=e,
                traceback_str=tb,
                file_path=entry.file_path,
            )

        # Resolve OpenGL vs CPU rendering mode
        resolved_opengl = use_opengl
        if resolved_opengl is None:
            cad_gl_env = os.environ.get("CAD_USE_OPENGL", "").strip().lower()
            if cad_gl_env in ("1", "true", "yes", "on"):
                resolved_opengl = True
            elif cad_gl_env in ("0", "false", "no", "off"):
                resolved_opengl = False
            else:
                # Default to hardware-accelerated OpenGL with Zink/Turnip GPU acceleration
                resolved_opengl = HAS_OPENGL

        self.renderer: PreviewRenderer = PreviewRenderer(
            width=780,
            height=680,
            use_opengl=resolved_opengl
        )
        self._explicit_use_opengl: Optional[bool] = use_opengl
        self._settings_scope: str = "workspace"
        self._editor_settings: Dict[str, Any] = {}
        self.load_and_apply_editor_settings(sync_ui=False)

        self.renderer.on_object_selected = self.on_object_selected
        self.renderer.on_pivot_changed = self._on_orbit_pivot_changed
        self.undo_manager = self.renderer.undo_manager
        self.undo_manager.on_change = self._sync_undo_redo_ui
        self.renderer.on_history_replayed = self._on_history_replayed
        current_dir = Path.cwd().resolve()
        self.default_file_path: str = str((current_dir / "export.glb").resolve())
        self._last_browsed_dir: str = str(current_dir)
        if isinstance(self.active_scene, ErrorScene):
            self.status_message = f"⚠️ Script Error in {self.active_scene_name}"
        else:
            self.status_message = f"Loaded scene: {self.active_scene_name}"

        # Async printability check state
        self._print_check_lock = threading.Lock()
        self._print_check_running: bool = False
        self._print_check_start_time: float = 0.0
        self._print_check_result: Optional[Dict[str, Any]] = None

        # Resizable left control panel state
        self.left_panel_width: int = 380
        self._left_panel_min_width: int = 220
        self._is_resizing_left_panel: bool = False

        # Live hot-reloading tracking
        self.auto_reload_enabled: bool = True
        self._last_file_check_time: float = 0.0

        # Async scene loading & progress bar state
        self._gui_running: bool = False
        self._bridge_loading_active: bool = False
        self._bridge_loading_title: str = ""
        self._bridge_loading_start_time: float = 0.0
        self._scene_load_lock = threading.Lock()
        self._scene_load_generation: int = 0
        self._scene_loading: bool = False
        self._scene_load_target_name: str = ""
        self._scene_load_start_time: float = 0.0
        self._scene_load_stage: str = ""
        self._scene_load_progress: Optional[float] = None
        self._scene_load_result: Optional[Dict[str, Any]] = None
        self._scene_load_thread: Optional[threading.Thread] = None

        # Scene Hierarchy Tree State & Caching
        self._scene_tree_items: Dict[int, Any] = {}
        self._scene_tree_nodes: Dict[int, Any] = {}
        self._tree_node_open_states: Dict[int, bool] = {}
        self._last_selected_tree_node_id: Optional[int] = None
        self._last_hierarchy_fingerprint: Tuple = ()
        self._last_structure_version: int = -1
        self._last_model_id: int = -1
        self._filter_scene_query: str = ""
        self._total_scene_objects: int = 0
        self._last_tree_check_time: float = 0.0
        self._last_tree_rebuild_time: float = 0.0
        self._is_rebuilding_tree: bool = False

        # Collaborative AI Bridge (REST API)
        if self._start_bridge:
            self.bridge: Optional[CollabBridge] = CollabBridge(
                app=self,
                port=self._bridge_port,
                config_dir=self._config_dir,
                config_file=self._config_file,
            )
            self.bridge.start()
            entry = self.scene_entries.get(self.active_scene_name)
            self.bridge.update_scene(
                scene_name=self.active_scene_name,
                file_path=entry.file_path if entry else None,
                available_scenes=self.scene_names,
                model=self.get_model_safe()
            )
        else:
            self.bridge = None
        self._last_scratchpad_count: int = 0
        if hasattr(self.renderer, "scratchpad"):
            self.renderer.scratchpad.set_active_scene(self.active_scene)

    def get_model_safe(self, scene: Optional[BaseScene] = None) -> Optional[MeshObject]:
        """
        Safely retrieve and evaluate the 3D model from the scene without crashing on script errors.
        Caches and returns the last valid model or a fallback placeholder if get_model() fails.
        """
        target_scene = scene if scene is not None else getattr(self, "active_scene", None)
        if target_scene is None:
            return getattr(self, "_fallback_empty_model", None)

        try:
            model = None
            if hasattr(target_scene, "get_model"):
                try:
                    model = target_scene.get_model()
                except NotImplementedError:
                    if hasattr(target_scene, "construct_model"):
                        model = target_scene.construct_model()
                    elif hasattr(target_scene, "model") and target_scene.model is not None:
                        model = target_scene.model
                    else:
                        raise
            elif hasattr(target_scene, "construct_model"):
                model = target_scene.construct_model()
            elif hasattr(target_scene, "model") and target_scene.model is not None:
                model = target_scene.model

            if model is not None:
                self._last_valid_model = model
            return model
        except Exception as e:
            from cad.core.common.errors import CADSceneError, extract_location_from_exc
            loc = extract_location_from_exc(e)
            domain_err = CADSceneError(
                code=205,
                title=f"Scene '{getattr(self, 'active_scene_name', 'current')}' get_model() failed",
                message=str(e),
                location=loc,
                hint="Verify that construct_model() or get_model() returns a valid MeshObject without uncaught math or dimension errors.",
                original_exc=e,
            )
            self._last_error = domain_err.to_dict()
            if getattr(self, "bridge", None) is not None:
                self.bridge.set_last_error(self._last_error)

            now = time.perf_counter()
            if (now - getattr(self, "_last_model_err_log_time", 0.0)) > 2.0:
                if getattr(self, "debug", False):
                    print(domain_err.format_diagnostic(show_traceback=True), file=sys.stderr)
                else:
                    import traceback
                    print(f"[ERROR] Scene '{getattr(self, 'active_scene_name', 'current')}' get_model() crashed: {e}\n{traceback.format_exc()}")
                self._last_model_err_log_time = now

            err_msg = f"⚠️ Model Error: {type(e).__name__}: {e}"
            self.status_message = err_msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", err_msg)
                dpg.configure_item("text_status", color=(255, 90, 90, 255))

            fallback = getattr(self, "_last_valid_model", None)
            if fallback is not None:
                return fallback
            return getattr(self, "_fallback_empty_model", None)

    @staticmethod
    def _snapshot_scene_params(scene: Any) -> Dict[str, Any]:
        """Capture a baseline copy of scalar/serializable scene parameters."""
        if scene is None or not hasattr(scene, "get_params"):
            return {}
        try:
            params = scene.get_params()
            return dict(params) if isinstance(params, dict) else {}
        except Exception:
            return {}

    def _record_modified_scene_params(self) -> None:
        """Record any scene parameters that differ from their post-setup baseline."""
        bridge = getattr(self, "bridge", None)
        scene = getattr(self, "active_scene", None)
        if bridge is None or scene is None:
            return
        baseline = getattr(self, "_scene_initial_params", {})
        current = self._snapshot_scene_params(scene)
        scene_key = str(getattr(scene, "name", None) or getattr(self, "active_scene_name", None) or "scene")
        for k, v in current.items():
            if k not in baseline or baseline[k] != v:
                try:
                    bridge.record_tweak(scene_key, str(k), v)
                except Exception:
                    pass

    def _instrument_scene_ui_tweaks(self, scene: Any, parent_tag: str) -> None:
        """Wrap DearPyGui value-widget callbacks under parent_tag so custom UI tweaks are recorded."""
        if getattr(self, "bridge", None) is None or not dpg.does_item_exist(parent_tag):
            return
        scene_key = str(getattr(scene, "name", None) or getattr(self, "active_scene_name", None) or "scene")
        queue = [parent_tag]
        visited = set()
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            try:
                children = dpg.get_item_children(node, 1)
            except Exception:
                continue
            if not isinstance(children, (list, tuple)):
                continue
            for item in children:
                queue.append(item)
                try:
                    info = dpg.get_item_info(item)
                    if isinstance(info, dict) and "mvButton" in str(info.get("type", "")):
                        continue
                    val = dpg.get_value(item)
                    if val is None:
                        continue
                    cfg = dpg.get_item_configuration(item)
                    if not isinstance(cfg, dict):
                        continue
                except Exception:
                    continue

                ud = cfg.get("user_data")
                lbl = cfg.get("label")
                if isinstance(ud, str) and ud.strip():
                    param_name = ud.strip()
                elif isinstance(lbl, str) and lbl.strip():
                    param_name = lbl.strip()
                else:
                    param_name = str(item)

                orig_cb = cfg.get("callback")

                def _make_tweak_cb(cb, p_name):
                    def _wrapped(sender, app_data, user_data=None):
                        if cb is not None:
                            try:
                                cb(sender, app_data, user_data)
                            except TypeError:
                                try:
                                    cb(sender, app_data)
                                except TypeError:
                                    cb()
                        b = getattr(self, "bridge", None)
                        if b is not None:
                            rec_val = app_data
                            if rec_val is None:
                                try:
                                    rec_val = dpg.get_value(sender)
                                except Exception:
                                    rec_val = None
                            if rec_val is not None:
                                b.record_tweak(scene_key, p_name, rec_val)
                    return _wrapped

                try:
                    dpg.set_item_callback(item, _make_tweak_cb(orig_cb, param_name))
                except Exception:
                    pass

    def _safe_setup_ui(self, scene: BaseScene, parent_tag: str) -> None:
        """Safely execute scene setup_ui without crashing CAD if the scene script raises."""
        try:
            scene.setup_ui(parent_tag, self.on_model_modified)
            self._scene_initial_params = self._snapshot_scene_params(scene)
            self._instrument_scene_ui_tweaks(scene, parent_tag)
        except Exception as e:
            from cad.core.common.errors import CADUIError, extract_location_from_exc
            loc = extract_location_from_exc(e)
            ui_err = CADUIError(
                code=302,
                title=f"Scene '{getattr(self, 'active_scene_name', 'current')}' setup_ui() failed",
                message=str(e),
                location=loc,
                hint="Check DearPyGui widget parameters and ensure callbacks do not raise unhandled exceptions.",
                original_exc=e,
            )
            self._last_error = ui_err.to_dict()
            if getattr(self, "bridge", None) is not None:
                self.bridge.set_last_error(self._last_error)

            import traceback
            tb = traceback.format_exc()
            if getattr(self, "debug", False):
                print(ui_err.format_diagnostic(show_traceback=True), file=sys.stderr)
            else:
                print(f"[ERROR] Scene '{getattr(self, 'active_scene_name', 'current')}' setup_ui() crashed: {e}\n{tb}")

            if dpg.does_item_exist(parent_tag):
                dpg.add_text("⚠️ Scene UI Setup Failed", parent=parent_tag, color=(255, 90, 90, 255))
                dpg.add_text(f"Error: {e}", parent=parent_tag, color=(255, 180, 180, 255), wrap=340)
                with dpg.collapsing_header(label="Show Traceback", parent=parent_tag, default_open=False):
                    dpg.add_text(tb, color=(200, 200, 200, 255), wrap=340)

    def _set_loading_ui(
        self,
        visible: bool,
        scene_name: str = "",
        progress: Optional[float] = None,
        stage: str = "Building geometry...",
        elapsed_s: float = 0.0,
    ) -> None:
        """
        Show, update, or hide the left-panel scene loading progress bar.

        When `progress` is None (indeterminate), shows a live pulsing activity bar and spinner
        with no fake percentages. When `progress` is a float in [0.0, 1.0] (reported by the scene
        via `self.report_progress(...)`), displays the exact percentage and custom stage text.
        """
        try:
            if visible:
                elapsed_txt = f"{elapsed_s:.1f}s"
                if progress is None:
                    # Indeterminate activity pulse — no fake percentage
                    bar_val = 0.15 + 0.70 * 0.5 * (1.0 - math.cos(elapsed_s * 3.0))
                    sidebar_overlay = f"{stage} ({elapsed_txt})"
                    status_txt = f"Loading '{scene_name}': {stage} ({elapsed_txt})"
                else:
                    bar_val = float(max(0.0, min(1.0, progress)))
                    pct = int(round(bar_val * 100))
                    sidebar_overlay = f"{pct}%  {stage}"
                    status_txt = f"Loading '{scene_name}': {pct}% - {stage} ({elapsed_txt})"

                if getattr(self, "_bridge_loading_active", False):
                    self.update_bridge_loading(progress=progress, stage=stage)
                    return

                if dpg.does_item_exist("group_scene_loading"):
                    dpg.configure_item("group_scene_loading", show=True)
                if dpg.does_item_exist("text_scene_loading"):
                    dpg.set_value("text_scene_loading", f"Loading: {scene_name}")
                if dpg.does_item_exist("progress_scene_loading"):
                    dpg.set_value("progress_scene_loading", bar_val)
                    dpg.configure_item("progress_scene_loading", overlay=sidebar_overlay)
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", status_txt)
                    dpg.configure_item("text_status", color=(255, 210, 100, 255))
            else:
                if dpg.does_item_exist("group_scene_loading"):
                    dpg.configure_item("group_scene_loading", show=False)
        except Exception:
            pass

    def _build_scene_entry(
        self,
        entry: SceneEntry,
        force_file_reload: bool = True,
    ) -> Tuple[BaseScene, Optional[MeshObject]]:
        """Headlessly instantiate/reload a SceneEntry and evaluate its initial model."""
        try:
            should_reload = force_file_reload or (
                hasattr(entry, "has_file_changed") and entry.has_file_changed()
            )
            if should_reload:
                new_scene = entry.reload()
            else:
                new_scene = entry.factory()
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[SceneViewerApp] Error reloading scene '{entry.display_name}': {e}\n{tb}")
            new_scene = ErrorScene(
                scene_name=entry.display_name,
                error=e,
                traceback_str=tb,
                file_path=entry.file_path,
            )

        model = self.get_model_safe(new_scene)
        return new_scene, model

    def _finalize_loaded_scene(
        self,
        scene_name: str,
        entry: SceneEntry,
        new_scene: BaseScene,
        model: Optional[MeshObject],
        reset_camera: bool = False,
        elapsed_s: float = 0.0,
    ) -> bool:
        """Apply a loaded scene and model onto the main UI/OpenGL thread and hide loading UI."""
        # Cleanup old scene UI
        if hasattr(self.active_scene, "cleanup_ui"):
            try:
                self.active_scene.cleanup_ui()
            except Exception:
                pass

        self.active_scene_name = scene_name
        self.active_scene = new_scene

        # Synchronize default scene render mode if specified
        if hasattr(self.active_scene, "default_render_mode"):
            self.renderer.render_mode = self.active_scene.default_render_mode
            if dpg.does_item_exist("combo_render_mode"):
                dpg.set_value("combo_render_mode", self.renderer.render_mode)

        # Re-populate dynamic scene controls safely
        if dpg.does_item_exist("group_scene_controls"):
            dpg.delete_item("group_scene_controls", children_only=True)
            self._safe_setup_ui(self.active_scene, "group_scene_controls")

        # Reset camera if requested
        if model is not None and reset_camera:
            try:
                _, _, size = model.bounding_box
                extent = float(max(size)) if not np.all(size == 0) else 50.0
                self.renderer.clear_custom_orbit_pivot()
                self.renderer.camera.reset_view(model.centroid, extent=extent)
            except Exception:
                pass

        # Invalidate renderer geometry cache so OpenGL and CPU re-upload geometry
        self.renderer.mark_dirty(reload_geometry=True)
        self._set_loading_ui(visible=False)

        if isinstance(new_scene, ErrorScene):
            self.status_message = f"⚠️ Script Error: {new_scene.error_message}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
                dpg.configure_item("text_status", color=(255, 90, 90, 255))
        else:
            timing_suffix = f" ({elapsed_s:.2f}s)" if elapsed_s >= 0.2 else ""
            self.status_message = f"Active Scene: {self.active_scene_name}{timing_suffix}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
                dpg.configure_item("text_status", color=(180, 220, 255, 255))

        self.check_scene_hierarchy_changes(model=model, force=True)
        if getattr(self, "bridge", None) is not None:
            try:
                self.bridge.update_scene(
                    scene_name=self.active_scene_name,
                    file_path=entry.file_path if entry else None,
                    available_scenes=self.scene_names,
                    model=model
                )
            except Exception:
                pass
        if hasattr(self.renderer, "scratchpad"):
            try:
                self.renderer.scratchpad.set_active_scene(self.active_scene)
            except Exception:
                pass
        self.update_stats_ui(force=True)
        return True

    def _start_async_scene_load(
        self,
        scene_name: str,
        entry: SceneEntry,
        force_file_reload: bool = True,
        reset_camera: bool = False,
    ) -> bool:
        """Launch scene instantiation & geometry evaluation on a background thread with live progress UI."""
        with self._scene_load_lock:
            self._scene_load_generation += 1
            gen = self._scene_load_generation
            self._scene_loading = True
            self._scene_load_target_name = scene_name
            self._scene_load_start_time = time.perf_counter()
            self._scene_load_stage = "Reloading script & building geometry..." if force_file_reload else "Building geometry..."
            self._scene_load_progress = None
            self._scene_load_result = None

        self._set_loading_ui(
            visible=True,
            scene_name=scene_name,
            progress=None,
            stage=self._scene_load_stage,
            elapsed_s=0.0,
        )

        def _on_scene_progress(progress: Optional[float], stage: Optional[str]) -> None:
            with self._scene_load_lock:
                if gen != self._scene_load_generation:
                    return
                if progress is not None:
                    self._scene_load_progress = float(max(0.0, min(1.0, progress)))
                if stage is not None and str(stage).strip():
                    self._scene_load_stage = str(stage).strip()

        def _worker() -> None:
            from cad.scene.base import bind_scene_progress_callback
            t0 = time.perf_counter()
            with bind_scene_progress_callback(_on_scene_progress):
                new_scene, model = self._build_scene_entry(entry, force_file_reload=force_file_reload)
            elapsed = time.perf_counter() - t0
            with self._scene_load_lock:
                if gen == self._scene_load_generation:
                    self._scene_load_result = {
                        "generation": gen,
                        "scene_name": scene_name,
                        "entry": entry,
                        "scene": new_scene,
                        "model": model,
                        "reset_camera": reset_camera,
                        "elapsed_s": elapsed,
                    }

        worker = threading.Thread(
            target=_worker,
            name=f"SceneLoader-{gen}",
            daemon=True,
        )
        self._scene_load_thread = worker
        worker.start()
        return True

    def _poll_async_scene_load(self) -> None:
        """Advance loading progress animation and finalize completed background scene loads on main thread."""
        if not getattr(self, "_scene_loading", False):
            return

        ready: Optional[Dict[str, Any]] = None
        cur_progress: Optional[float] = None
        cur_stage: str = "Building geometry..."
        with self._scene_load_lock:
            if self._scene_load_result is not None:
                ready = self._scene_load_result
                self._scene_load_result = None
                self._scene_loading = False
                self._scene_load_progress = None
            else:
                cur_progress = self._scene_load_progress
                cur_stage = self._scene_load_stage or "Building geometry..."

        if ready is not None:
            self._finalize_loaded_scene(
                scene_name=ready["scene_name"],
                entry=ready["entry"],
                new_scene=ready["scene"],
                model=ready["model"],
                reset_camera=ready["reset_camera"],
                elapsed_s=ready["elapsed_s"],
            )
            return

        elapsed = max(0.0, time.perf_counter() - self._scene_load_start_time)
        self._set_loading_ui(
            visible=True,
            scene_name=self._scene_load_target_name,
            progress=cur_progress,
            stage=cur_stage,
            elapsed_s=elapsed,
        )

    def reload_active_scene(
        self,
        force_file_reload: bool = True,
        reset_camera: bool = False,
        async_load: bool = False,
    ) -> bool:
        """
        Reload the active scene's python module and refresh its 3D geometry in the viewport.

        Args:
            force_file_reload: Whether to re-import/reload the .py file from disk.
            reset_camera: Whether to reset camera framing to fit the new model bounds.
            async_load: If True (and GUI is running), loads on a background thread while
                animating the progress bar at 60 FPS so the window never freezes.
        """
        entry = self.scene_entries.get(self.active_scene_name)
        if entry is None:
            return False

        self.deselect_object()
        if hasattr(self, "undo_manager") and self.undo_manager is not None:
            self.undo_manager.clear()

        gui_running = bool(getattr(self, "_gui_running", False))

        if async_load and gui_running:
            return self._start_async_scene_load(
                scene_name=self.active_scene_name,
                entry=entry,
                force_file_reload=force_file_reload,
                reset_camera=reset_camera,
            )

        # Cancel any in-flight async load if a synchronous reload is requested
        with self._scene_load_lock:
            self._scene_load_generation += 1
            self._scene_loading = False
            self._scene_load_progress = None
            self._scene_load_result = None

        t0 = time.perf_counter()
        if gui_running:
            self._set_loading_ui(
                visible=True,
                scene_name=self.active_scene_name,
                progress=None,
                stage="Building geometry...",
                elapsed_s=0.0,
            )
            try:
                dpg.render_dearpygui_frame()
            except Exception:
                pass

        def _sync_progress(progress: Optional[float], stage: Optional[str]) -> None:
            if not gui_running:
                return
            self._set_loading_ui(
                visible=True,
                scene_name=self.active_scene_name,
                progress=progress,
                stage=stage or "Building geometry...",
                elapsed_s=max(0.0, time.perf_counter() - t0),
            )
            try:
                dpg.render_dearpygui_frame()
            except Exception:
                pass

        from cad.scene.base import bind_scene_progress_callback
        with bind_scene_progress_callback(_sync_progress):
            new_scene, model = self._build_scene_entry(entry, force_file_reload=force_file_reload)
        elapsed = time.perf_counter() - t0
        return self._finalize_loaded_scene(
            scene_name=self.active_scene_name,
            entry=entry,
            new_scene=new_scene,
            model=model,
            reset_camera=reset_camera,
            elapsed_s=elapsed,
        )

    def on_scene_changed(
        self,
        sender: Optional[str] = None,
        app_data: Optional[str] = None,
        user_data: Optional[Any] = None,
        reset_camera: Optional[bool] = None,
    ) -> None:
        """Switch active scene when a new item is selected in the dropdown or updated via bridge."""
        if not app_data or app_data not in self.scene_entries:
            return

        prev_scene_name = getattr(self, "active_scene_name", None)
        if reset_camera is None:
            # Manual UI dropdown selection resets camera when switching to a different scene;
            # programmatic / bridge scene updates (sender is None) preserve camera framing.
            reset_camera = sender is not None and app_data != prev_scene_name

        self.active_scene_name = app_data
        try:
            if sender is not None and getattr(self, "_gui_running", False):
                self.reload_active_scene(force_file_reload=False, reset_camera=reset_camera, async_load=True)
            else:
                self.reload_active_scene(force_file_reload=False, reset_camera=reset_camera)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[ERROR] Failed to switch to scene '{app_data}': {e}\n{tb}")
            self.active_scene = ErrorScene(scene_name=app_data, error=e, traceback_str=tb)
            if dpg.does_item_exist("group_scene_controls"):
                dpg.delete_item("group_scene_controls", children_only=True)
                self._safe_setup_ui(self.active_scene, "group_scene_controls")
            self.renderer.mark_dirty(reload_geometry=True)

    def register_in_memory_scene(self, entry: SceneEntry, reset_camera: bool = False) -> None:
        """Register a dynamically loaded in-memory scene and update UI controls without jumping the camera."""
        prev_entry = self.scene_entries.get(entry.key)
        prev_path = getattr(prev_entry, "file_path", None) if prev_entry is not None else None
        if prev_path is not None:
            known_paths = getattr(self, "_known_disk_scene_paths", None)
            if known_paths is None:
                known_paths = set()
                self._known_disk_scene_paths = known_paths
            try:
                known_paths.add(str(Path(prev_path).resolve()))
            except Exception:
                pass
        self.scene_entries[entry.key] = entry
        if entry.key not in self.scene_names:
            self.scene_names.insert(0, entry.key)
        self.scene_factories[entry.key] = entry.factory
        for tag in ("combo_scene_select", "combo_scenes"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, items=self.scene_names, default_value=entry.key)
        if reset_camera:
            self.on_scene_changed(None, entry.key, None, reset_camera=True)
        else:
            self.on_scene_changed(None, entry.key, None)

    def load_project(
        self,
        project_dir: Optional[str] = None,
        scenes: Optional[List[Dict[str, str]]] = None,
        default_scene: Optional[str] = None,
        replace: bool = False,
        reset_camera: bool = False,
        preserve_active: bool = False,
    ) -> List[str]:
        """Load an entire CAD project (on-disk directory or in-memory scene list) into the running viewer."""
        new_entries: Dict[str, SceneEntry] = {}

        if project_dir:
            proj_path = Path(project_dir).expanduser().resolve()
            if proj_path.is_dir():
                from cad.core.config import resolve_scene_and_dirs
                resolved_dirs, cfg_default = resolve_scene_and_dirs(
                    config_dir=proj_path,
                    default_dir=proj_path,
                )
                if len(resolved_dirs) == 1 and resolved_dirs[0] == proj_path and (proj_path / "scenes").is_dir():
                    resolved_dirs = [proj_path / "scenes"]
                if not default_scene:
                    default_scene = cfg_default
                search_dirs = [d for d in resolved_dirs if d.is_dir()] or [proj_path]
                discovered = discover_scenes(directories=search_dirs)
                new_entries.update(discovered)
                self.scenes_dirs = resolved_dirs
                self.scenes_dir = resolved_dirs[0]
                self._config_dir = str(proj_path)
                self.load_and_apply_editor_settings(sync_ui=True)

        if scenes:
            for idx, item in enumerate(scenes):
                code_str = item.get("code", "")
                if not code_str:
                    continue
                sc_name = item.get("name") or f"project_scene_{idx + 1}"
                entry = load_scene_from_code(code_str, name=sc_name)
                new_entries[entry.key] = entry

        if not new_entries:
            return []

        if replace:
            self.scene_entries.clear()
            self.scene_names.clear()
            self.scene_factories.clear()
        elif "Empty Scene (empty)" in self.scene_entries and len(self.scene_entries) == 1:
            self.scene_entries.pop("Empty Scene (empty)", None)
            if "Empty Scene (empty)" in self.scene_names:
                self.scene_names.remove("Empty Scene (empty)")
            self.scene_factories.pop("Empty Scene (empty)", None)

        for key, entry in new_entries.items():
            # Do not overwrite an active in-memory override of a disk scene when refreshing folder
            if preserve_active and key == getattr(self, "active_scene_name", None) and key in self.scene_entries:
                prev_e = self.scene_entries[key]
                if getattr(prev_e, "file_path", None) is None and getattr(entry, "file_path", None) is not None:
                    known_paths = getattr(self, "_known_disk_scene_paths", None)
                    if known_paths is None:
                        known_paths = set()
                        self._known_disk_scene_paths = known_paths
                    try:
                        known_paths.add(str(Path(entry.file_path).resolve()))
                    except Exception:
                        pass
                    if key not in self.scene_names:
                        self.scene_names.append(key)
                    continue
            self.scene_entries[key] = entry
            self.scene_factories[key] = entry.factory
            if key not in self.scene_names:
                self.scene_names.append(key)

        cur_active = getattr(self, "active_scene_name", None)
        if preserve_active and cur_active and cur_active != "Empty Scene (empty)" and cur_active in self.scene_entries:
            for tag in ("combo_scene_select", "combo_scenes"):
                if dpg.does_item_exist(tag):
                    dpg.configure_item(tag, items=self.scene_names, default_value=cur_active)
            return list(new_entries.keys())

        try:
            active_key, _ = resolve_scene(new_entries, str(default_scene) if default_scene else None)
        except Exception:
            active_key = next(iter(new_entries.keys()))

        for tag in ("combo_scene_select", "combo_scenes"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, items=self.scene_names, default_value=active_key)
        if reset_camera:
            self.on_scene_changed(None, active_key, None, reset_camera=True)
        else:
            self.on_scene_changed(None, active_key, None)
        return list(new_entries.keys())

    def _on_create_new_in_memory_scene(self) -> None:
        """Create and switch to a new blank in-memory CAD scene without creating any files on disk."""
        idx = 1
        existing_keys = set(self.scene_names)
        while any(f"Scene {idx}" in k for k in existing_keys):
            idx += 1
        scene_title = f"[Memory] New Scene {idx}"
        code = f'''from cad.scene import CadScene, BoxModel

class InMemScene(CadScene):
    name = "{scene_title}"

    def __init__(self):
        super().__init__()
        self.box = BoxModel(30, 30, 20)
        self.box.name = "Box"
        self.box.color = (70, 160, 240, 255)
        self.model = self.construct_model()

    def construct_model(self):
        return self.box
'''
        from .scene.loader import load_scene_from_code
        entry = load_scene_from_code(code, name=f"memory_{idx}")
        self.register_in_memory_scene(entry)

    def _check_project_folder_changes(self, now: float) -> None:
        """Auto-discover newly created cad.config.json or scene files in scenes_dir."""
        PROJECT_CHECK_INTERVAL_S = 1.0
        last_proj_check = getattr(self, "_last_project_check_time", 0.0)
        if (now - last_proj_check) < PROJECT_CHECK_INTERVAL_S:
            return
        self._last_project_check_time = now

        try:
            watch_root = Path(self._config_dir).expanduser().resolve() if getattr(self, "_config_dir", None) else WORKSPACE_ROOT
            # 1. If started in an empty workspace and cad.config.json / .cadrc / scenes/ appears, load project
            if list(self.scene_entries.keys()) == ["Empty Scene (empty)"]:
                has_cfg = (watch_root / "cad.config.json").is_file() or (watch_root / ".cadrc").is_file()
                has_scenes = (watch_root / "scenes").is_dir() and any((watch_root / "scenes").glob("*.py"))
                if has_cfg or has_scenes:
                    self.load_project(project_dir=str(watch_root))
                    return

            # 2. Check for newly added .py files across all configured scenes directories
            watched_dirs: List[Path] = []
            raw_dirs = getattr(self, "scenes_dirs", None)
            if raw_dirs:
                for d in raw_dirs:
                    if d and Path(d).is_dir():
                        watched_dirs.append(Path(d))
            scenes_dir = getattr(self, "scenes_dir", None)
            if scenes_dir and Path(scenes_dir).is_dir():
                sd_resolved = Path(scenes_dir).expanduser().resolve()
                if all(w.expanduser().resolve() != sd_resolved for w in watched_dirs):
                    watched_dirs.append(Path(scenes_dir))

            if watched_dirs:
                known = {
                    str(e.file_path.resolve())
                    for e in self.scene_entries.values()
                    if getattr(e, "file_path", None) is not None
                }
                known.update(getattr(self, "_known_disk_scene_paths", set()))
                disk_files = {
                    str(p.resolve())
                    for d in watched_dirs
                    for p in d.glob("*.py")
                    if not p.name.startswith("_")
                }
                if disk_files - known:
                    if not getattr(self, "_config_dir", None):
                        sd_path = watched_dirs[0].expanduser().resolve()
                        watch_root = sd_path.parent if sd_path.name == "scenes" else sd_path
                    self.load_project(project_dir=str(watch_root), preserve_active=True)
        except Exception:
            pass

    def check_active_scene_file_changes(self) -> None:
        """Auto hot-reload geometry when the active scene file on disk is modified."""
        if not self.auto_reload_enabled:
            return

        now = time.perf_counter()
        if (now - self._last_file_check_time) < 0.25:
            return
        self._last_file_check_time = now

        self._check_project_folder_changes(now)

        entry = self.scene_entries.get(self.active_scene_name)
        if entry is None or not entry.file_path or not entry.file_path.exists():
            return

        try:
            has_changed = (
                entry.has_file_changed()
                if hasattr(entry, "has_file_changed")
                else (entry.file_path.stat().st_mtime > entry.last_mtime)
            )
            if has_changed:
                # Update seen file signatures immediately to avoid rapid duplicate reload attempts
                if hasattr(entry, "mark_file_seen"):
                    entry.mark_file_seen()
                elif entry.file_path and entry.file_path.exists():
                    entry.last_mtime = entry.file_path.stat().st_mtime
                # Small debounce delay for atomic writes
                time.sleep(0.04)
                print(f"[SceneViewerApp] File changed on disk: '{entry.file_path.name}'. Reloading geometry...")
                self.reload_active_scene(force_file_reload=True, reset_camera=False)
        except Exception as e:
            print(f"[WARN] Auto-reload check failed: {e}")

    def _on_auto_reload_toggled(self, sender: Optional[str] = None, app_data: Optional[bool] = None, user_data: Optional[Any] = None) -> None:
        if app_data is not None:
            self.auto_reload_enabled = bool(app_data)

    def on_model_modified(self) -> None:
        """Callback invoked by scenes whenever their 3D model geometry updates."""
        if getattr(self, "_is_updating_model", False):
            return
        self._is_updating_model = True
        try:
            self.renderer.mark_dirty(reload_geometry=True)
            self.check_scene_hierarchy_changes(force=True)
            self._record_modified_scene_params()
            self.update_stats_ui()
        except Exception as e:
            import traceback
            print(f"[WARN] on_model_modified error: {e}\n{traceback.format_exc()}")
        finally:
            self._is_updating_model = False

    def update_stats_ui(self, force: bool = False) -> None:
        """Update statistics displayed in the ImGui control panel with throttled volume/area calculation."""
        try:
            model = self.get_model_safe()
            if model is None:
                return

            min_xyz, max_xyz, size_xyz = model.bounding_box
            if dpg.does_item_exist("text_dim"):
                dpg.set_value("text_dim", f"{size_xyz[0]:.1f} x {size_xyz[1]:.1f} x {size_xyz[2]:.1f} mm")

            if dpg.does_item_exist("slider_slice_pos"):
                axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
                half_size = self._get_slice_half_size(axis_val)
                min_val, max_val = -half_size, half_size
                curr_val = dpg.get_value("slider_slice_pos")
                clamped_val = max(min_val, min(max_val, curr_val)) if curr_val is not None else 0.0
                dpg.configure_item("slider_slice_pos", min_value=min_val, max_value=max_val)
                if curr_val is None or curr_val < min_val or curr_val > max_val:
                    dpg.set_value("slider_slice_pos", clamped_val)
                if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
                    self._apply_slicing_plane(enabled=True)

            # Throttle heavy volume and surface area calculations during active slider dragging
            now = time.perf_counter()
            if not force and hasattr(self, "_last_stats_calc") and (now - self._last_stats_calc) < 0.15:
                return
            self._last_stats_calc = now

            if dpg.does_item_exist("text_vol"):
                vol = model.volume
                vol_cm3 = vol / 1000.0
                dpg.set_value("text_vol", f"{vol:,.1f} mm³ ({vol_cm3:.2f} cm³)")
            if dpg.does_item_exist("text_area"):
                dpg.set_value("text_area", f"{model.surface_area:,.1f} mm²")
            if dpg.does_item_exist("text_tris"):
                dpg.set_value("text_tris", f"{model.face_count} faces ({model.vertex_count} vertices)")
            if dpg.does_item_exist("text_status"):
                scene_msg = getattr(self.active_scene, "status_message", self.status_message)
                dpg.set_value("text_status", scene_msg)
        except Exception:
            pass

    def on_object_selected(
        self,
        obj: Optional[MeshObject],
        name: str,
        info: Dict[str, Any],
        rebuild_props: bool = True
    ) -> None:
        """Callback triggered when an object is selected or deselected in the 3D viewport."""
        if not dpg.does_item_exist("prop_obj_name"):
            return

        if obj is not None:
            dpg.set_value("prop_obj_name", name)
            dpg.configure_item("prop_obj_name", color=(80, 220, 255, 255))
            if dpg.does_item_exist("group_selected_details"):
                dpg.show_item("group_selected_details")

            if dpg.does_item_exist("prop_obj_type"):
                dpg.set_value("prop_obj_type", info.get("class", "MeshObject"))
            if dpg.does_item_exist("prop_obj_parent"):
                dpg.set_value("prop_obj_parent", info.get("parent", "None"))
            parent_obj = info.get("parent_obj")
            if dpg.does_item_exist("btn_select_parent"):
                if parent_obj is not None:
                    p_name = info.get("parent", "Parent")
                    dpg.configure_item("btn_select_parent", show=True, label=f"Select {p_name}", user_data=parent_obj)
                else:
                    dpg.hide_item("btn_select_parent")
            if dpg.does_item_exist("prop_obj_dim"):
                size = info.get("size", [0.0, 0.0, 0.0])
                dpg.set_value("prop_obj_dim", f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm")
            if dpg.does_item_exist("prop_obj_pos"):
                pos = info.get("position", [0.0, 0.0, 0.0])
                dpg.set_value("prop_obj_pos", f"[{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm")
            if dpg.does_item_exist("prop_obj_bbox"):
                min_p = info.get("min_xyz", [0.0, 0.0, 0.0])
                max_p = info.get("max_xyz", [0.0, 0.0, 0.0])
                dpg.set_value("prop_obj_bbox", f"[{min_p[0]:.1f}, {min_p[1]:.1f}, {min_p[2]:.1f}] to [{max_p[0]:.1f}, {max_p[1]:.1f}, {max_p[2]:.1f}]")
            if dpg.does_item_exist("prop_obj_color"):
                dpg.set_value("prop_obj_color", str(info.get("color", "")))
            if dpg.does_item_exist("prop_obj_tris"):
                dpg.set_value("prop_obj_tris", f"{info.get('face_count', 0)} faces ({info.get('vertex_count', 0)} verts)")
            if dpg.does_item_exist("prop_obj_visible"):
                dpg.set_value("prop_obj_visible", bool(getattr(obj, "visible", True)))
            if dpg.does_item_exist("prop_obj_userdata"):
                ud = info.get("user_data", None)
                if isinstance(ud, dict):
                    ud_str = ", ".join(f"{k}: {v}" for k, v in ud.items())
                elif ud is not None:
                    ud_str = str(ud)
                else:
                    ud_str = "(None)"
                dpg.set_value("prop_obj_userdata", ud_str)

            if hasattr(self.active_scene, "on_object_selected"):
                try:
                    self.active_scene.on_object_selected(obj, name, info)
                except Exception as e:
                    print(f"[WARN] Error in active_scene.on_object_selected: {e}")

            # Check if this object is a floor zone in active scene for direct tweaking
            if hasattr(self.active_scene, "floor_zones") and name in self.active_scene.floor_zones:
                if dpg.does_item_exist("group_zone_quick_edit"):
                    dpg.show_item("group_zone_quick_edit")
                    props = self.active_scene.floor_zones[name]
                    if dpg.does_item_exist("prop_slider_u"):
                        dpg.set_value("prop_slider_u", props[0])
                    if dpg.does_item_exist("prop_slider_v"):
                        dpg.set_value("prop_slider_v", props[1])
                    if dpg.does_item_exist("prop_slider_w"):
                        dpg.set_value("prop_slider_w", props[2])
                    if dpg.does_item_exist("prop_slider_h"):
                        dpg.set_value("prop_slider_h", props[3])
            else:
                if dpg.does_item_exist("group_zone_quick_edit"):
                    dpg.hide_item("group_zone_quick_edit")

            # Build dynamic editable properties UI only when required
            if rebuild_props:
                if dpg.does_item_exist("header_dynamic_properties"):
                    try:
                        dpg.set_value("header_dynamic_properties", True)
                    except Exception:
                        pass
                self._build_dynamic_properties_ui(obj)
                self._sync_scene_tree_selection(obj)

            self.status_message = f"Selected: {name}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            self._update_rig_status_label(obj)
            if hasattr(self, "bridge"):
                self.bridge.update_selection(obj, name, info)
        else:
            dpg.set_value("prop_obj_name", "(None - Click object in 3D view)")
            dpg.configure_item("prop_obj_name", color=(140, 150, 170, 255))
            if dpg.does_item_exist("group_selected_details"):
                dpg.hide_item("group_selected_details")
            if dpg.does_item_exist("group_zone_quick_edit"):
                dpg.hide_item("group_zone_quick_edit")
            if dpg.does_item_exist("btn_select_parent"):
                dpg.hide_item("btn_select_parent")
            self._build_dynamic_properties_ui(None)
            self._sync_scene_tree_selection(None)
            self._update_rig_status_label(None)
            if hasattr(self, "bridge"):
                self.bridge.update_selection(None, "", {})

        # Refresh live slicing bounds and plane for the new target (selected object or whole scene)
        axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        half_size = self._get_slice_half_size(axis_val)
        if dpg.does_item_exist("slider_slice_pos"):
            dpg.configure_item("slider_slice_pos", min_value=-half_size, max_value=half_size)
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)
            if hasattr(self, "renderer"):
                self.renderer.mark_dirty()

    def deselect_object(self, sender: Optional[Any] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Deselect the currently selected object."""
        self.renderer.deselect()
        self._sync_scene_tree_selection(None)
        if hasattr(self, "bridge"):
            self.bridge.update_selection(None, "", {})
        if dpg.does_item_exist("btn_select_parent"):
            dpg.hide_item("btn_select_parent")

        axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        half_size = self._get_slice_half_size(axis_val)
        if dpg.does_item_exist("slider_slice_pos"):
            dpg.configure_item("slider_slice_pos", min_value=-half_size, max_value=half_size)
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)
            if hasattr(self, "renderer"):
                self.renderer.mark_dirty()

    def _on_select_parent_clicked(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Select the parent group of the currently selected object."""
        if user_data is not None and hasattr(self.renderer, "select_by_object"):
            self.renderer.select_by_object(user_data)

    def _select_object_from_ui(self, target_obj: Any) -> None:
        """Select an object directly from a UI button click."""
        if target_obj is not None and hasattr(self.renderer, "select_by_object"):
            self.renderer.select_by_object(target_obj)

    def _update_rig_status_label(self, obj: Optional[Any] = None, custom_msg: Optional[str] = None) -> None:
        """Update the Rigging & Skeleton panel status hint for the active bone selection."""
        if not dpg.does_item_exist("text_rig_status"):
            return
        if custom_msg is not None:
            dpg.set_value("text_rig_status", custom_msg)
            return
        from cad.core.geometry.bone import Bone
        target = obj if obj is not None else getattr(self.renderer, "selected_object", None)
        if isinstance(target, Bone):
            opp = target.find_mirror_bone()
            branch_cnt = len(target.get_all_bones())
            opp_str = f"-> {opp.name}" if opp is not None else "(no L/R pair)"
            dpg.set_value("text_rig_status", f"Bone: {target.name} {opp_str} | Branch: {branch_cnt} bone(s)")
        else:
            dpg.set_value("text_rig_status", "Select a bone to mirror a single bone or whole branch.")

    def _on_rig_edit_mode_toggled(self, sender: Any, app_data: Any) -> None:
        """Toggle Rig Edit Mode (freeze mesh while editing bones, rebind current mesh on exit)."""
        enabled = bool(app_data)
        recompute = bool(dpg.get_value("chk_rig_recompute_weights")) if dpg.does_item_exist("chk_rig_recompute_weights") else False
        self.renderer.set_rig_edit_mode(
            enabled,
            apply_bind_pose=True,
            recompute_weights=recompute,
            capture_current_mesh=True,
        )
        if enabled:
            msg = "Rig Edit Mode ON: mesh frozen — edit bones freely."
        elif recompute:
            msg = "Rig Edit Mode OFF: rebound to current mesh & recomputed weights."
        else:
            msg = "Rig Edit Mode OFF: rebound skeleton to current mesh pose."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_mirror_clicked(self, recursive: bool = False) -> None:
        """Mirror the currently selected bone or Guide Pin (or its entire branch) onto the opposite L/R side."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        if getattr(sel, "object_type", "") == "GuidePin":
            pin_name = getattr(sel, "pin_name", "")
            mirrored = self.renderer.mirror_guide_pin(pin_name, recursive=recursive)
            if mirrored:
                if recursive:
                    msg = f"Mirrored pin branch '{pin_name}' ({len(mirrored)} pin(s)) to opposite side."
                else:
                    msg = f"Mirrored pin {pin_name} -> {mirrored[0]}."
            else:
                msg = f"No opposite L/R pin found for '{pin_name}'."
            self.status_message = msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", msg)
            self._update_rig_status_label(custom_msg=msg)
            return
        if not isinstance(sel, Bone):
            msg = "Select a bone or Guide Pin first (e.g. UpperArm_L / shoulder_l) to mirror."
            self.status_message = msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", msg)
            self._update_rig_status_label(custom_msg=msg)
            return
        res = self.renderer.mirror_bone(sel, recursive=recursive)
        if res:
            if recursive:
                msg = f"Mirrored branch '{sel.name}' ({len(res)} bone(s)) to opposite side."
            else:
                msg = f"Mirrored {sel.name} -> {res[0].name}."
        else:
            msg = f"No opposite L/R bone found for '{sel.name}'."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_recompute_weights_clicked(self) -> None:
        """Rebind and recompute geodesic skinning weights for the active skeleton(s)."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        roots = [sel.root_bone] if isinstance(sel, Bone) else self.renderer._collect_skeleton_roots()
        total = 0
        for root in roots:
            total += root.rebind_skinned_targets(recompute_weights=True, capture_current_mesh=True)
        self.renderer.mark_dirty(reload_geometry=True)
        msg = f"Rebound & recomputed weights on {total} skinned mesh(es)." if total > 0 else "No skinned meshes found to rebind."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_reset_pose_clicked(self) -> None:
        """Reset all bones in the active skeleton(s) to rest pose with Undo/Redo support."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        roots = [sel.root_bone] if isinstance(sel, Bone) else self.renderer._collect_skeleton_roots()
        if not roots:
            msg = "No skeleton found in scene."
            self._update_rig_status_label(custom_msg=msg)
            return
        all_bones = []
        for r in roots:
            all_bones.extend(r.skeleton_bones)
        before_tfs = [(b, b.transform.copy()) for b in all_bones]
        for r in roots:
            r.reset_pose(recursive=True)
        after_tfs = [(b, b.transform.copy()) for b in all_bones]
        if any(a != b for (_, b), (_, a) in zip(before_tfs, after_tfs)) and hasattr(self, "undo_manager") and self.undo_manager is not None:
            def _apply_rig_tfs(pairs):
                for bn, tf in pairs:
                    bn.transform = tf.copy()
                    bn.invalidate_transform_cache()
                self.renderer.update_selected_object_info(rebuild_props=True)
                self.renderer.mark_dirty(reload_geometry=True)
            self.undo_manager.record(
                "Reset Rig Pose",
                lambda p=before_tfs: _apply_rig_tfs(p),
                lambda p=after_tfs: _apply_rig_tfs(p),
            )
        self.renderer.update_selected_object_info(rebuild_props=True)
        self.renderer.mark_dirty(reload_geometry=True)
        msg = f"Reset pose on {len(all_bones)} bone(s)."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_align_hinges_clicked(self) -> None:
        """Auto-align local +X hinge axes on the selected hand (all digits) or limb chain."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        if not isinstance(sel, Bone):
            msg = "Select a hand or limb root bone first to align hinges."
            self.status_message = msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", msg)
            self._update_rig_status_label(custom_msg=msg)
            return
        deltas = self.renderer.align_bone_hinges(sel)
        moved = sum(1 for v in deltas.values() if abs(v) > 0.1)
        msg = f"Aligned hinges under '{sel.name}' ({moved}/{len(deltas)} bone(s) rolled cleanly)."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _set_autorig_status(self, msg: str) -> None:
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_autorig_status"):
            dpg.set_value("text_autorig_status", msg)

    def _on_autorig_detect_guides_clicked(self) -> None:
        """Auto-detect editable 3D Auto-Rig Guide Pins on the active scene model."""
        model = self.active_scene.get_model() if self.active_scene else None
        if model is None:
            self._set_autorig_status("Load a 3D model first to auto-detect rig guides.")
            return
        try:
            guides = self.renderer.auto_detect_rig_guides(model)
            src = guides.metadata.get("source", "mesh")
            f_cnt = len(guides.fingers_l)
            if src == "existing_skeleton":
                msg = (
                    f"Seeded {len(guides.pins)} pins + {f_cnt} fingers from existing skeleton! "
                    "Drag (W) or Shift+Click to refine, then '2. Build & Skin'."
                )
            else:
                msg = (
                    f"Detected {len(guides.pins)} pins + {f_cnt} fingers from mesh. "
                    "Drag (W) or Shift+Click to refine, then '2. Build & Skin'."
                )
        except Exception as e:
            msg = f"Guide detection failed: {e}"
        self._set_autorig_status(msg)

    def _on_autorig_build_clicked(self) -> None:
        """Build full skeleton & skinning weights from active Guide Pins."""
        model = self.active_scene.get_model() if self.active_scene else None
        if model is None:
            self._set_autorig_status("Load a 3D model first to build a rig.")
            return
        label_to_method = {
            "Geodesic Voxel": "voxel",
            "Bone Heat": "heat",
            "Geodesic Surface": "geodesic",
            "Distance": "distance",
        }
        sel_label = dpg.get_value("combo_autorig_weight_method") if dpg.does_item_exist("combo_autorig_weight_method") else "Geodesic Voxel"
        method = label_to_method.get(str(sel_label), "voxel")
        include_fingers = bool(dpg.get_value("chk_autorig_include_fingers")) if dpg.does_item_exist("chk_autorig_include_fingers") else True
        try:
            res = self.renderer.build_rig_from_active_guides(
                model,
                weight_method=method,
                include_fingers=include_fingers,
            )
            self.check_scene_hierarchy_changes(model=model, force=True)
            out_cnt = res.verification.outside_count if res.verification is not None else 0
            msg = (
                f"Auto-Rig built {res.bone_count} bones ({method}, {res.elapsed_seconds:.2f}s) "
                f"— {out_cnt} outside."
            )
        except Exception as e:
            msg = f"Auto-Rig build failed: {e}"
        self._set_autorig_status(msg)

    def _on_autorig_clear_guides_clicked(self) -> None:
        """Clear active Auto-Rig Guide Pins from the viewport."""
        if getattr(self.renderer, "tool_mode", "") == "place_pin":
            self.renderer.set_tool_mode("translate")
        self.renderer.clear_rig_guides()
        self._set_autorig_status("Cleared Auto-Rig Guide Pins.")

    def _on_autorig_aim_place_toggled(self) -> None:
        """Toggle Aim & Place Pin mode (click any joint on mesh to snap selected pin to entry/exit midpoint)."""
        if getattr(self.renderer, "tool_mode", "") == "place_pin":
            self.renderer.set_tool_mode("translate")
            self._set_autorig_status("Aim & Place mode OFF (Shift+Click still snaps selected pin).")
        else:
            if getattr(self.renderer, "rig_guides", None) is None:
                self._on_autorig_detect_guides_clicked()
            self.renderer.set_tool_mode("place_pin")
            self._set_autorig_status("Aim & Place ON: select a pin, then click any joint on mesh to center it inside.")

    # ---------------- Scene Graph Hierarchy & Object Selection ----------------

    def compute_scene_hierarchy_fingerprint(self, root: Any) -> Tuple:
        """
        Fast hierarchical fingerprint of the scene graph.
        Captures object identity, name, parent identity, child count, and class type.
        """
        items = []
        visited = set()

        def _walk(node):
            if node is None or id(node) in visited:
                return
            visited.add(id(node))
            pid = id(getattr(node, "_parent", None))
            name = getattr(node, "name", "")
            cls_name = getattr(node, "__class__", type(node)).__name__
            children = getattr(node, "children", [])
            items.append((id(node), name, pid, len(children), cls_name))
            for child in children:
                _walk(child)

        _walk(root)
        return tuple(items)

    def check_scene_hierarchy_changes(self, model: Optional[Any] = None, force: bool = False) -> bool:
        """
        Check if scene graph hierarchy has changed (objects added/removed/reparented/renamed).
        Automatically rebuilds the scene tree UI when changes occur.
        """
        if getattr(self, "_is_rebuilding_tree", False):
            return False

        if model is None:
            if self.active_scene:
                try:
                    model = self.active_scene.get_model()
                except Exception:
                    model = None
            if model is None:
                return False

        curr_model_id = id(model)
        curr_version = getattr(ObjectGroup, "_global_structure_version", 0)

        needs_rebuild = force or (curr_model_id != self._last_model_id) or (curr_version != self._last_structure_version)

        now = time.perf_counter()
        if not needs_rebuild:
            if (now - getattr(self, "_last_tree_check_time", 0.0)) > 0.2:
                self._last_tree_check_time = now
                curr_fp = self.compute_scene_hierarchy_fingerprint(model)
                if curr_fp != self._last_hierarchy_fingerprint:
                    needs_rebuild = True

        if needs_rebuild:
            if not force and (now - getattr(self, "_last_tree_rebuild_time", 0.0)) < 0.15:
                return False
            self._last_tree_rebuild_time = now
            self.rebuild_scene_objects_tree(model)
            return True
        return False

    def rebuild_scene_objects_tree(self, model: Optional[Any] = None) -> None:
        """
        Reconstruct the DearPyGui Scene Objects tree view from the active scene graph model.
        Preserves expanded/collapsed states and current selection.
        """
        if getattr(self, "_is_rebuilding_tree", False):
            return
        if not dpg.does_item_exist("container_scene_objects_tree"):
            return

        self._is_rebuilding_tree = True
        try:
            self._do_rebuild_scene_objects_tree(model)
        finally:
            self._is_rebuilding_tree = False

    def _do_rebuild_scene_objects_tree(self, model: Optional[Any] = None) -> None:
        """Internal worker for constructing the DearPyGui scene objects tree."""
        # 1. Preserve open/collapsed states of existing tree nodes
        for node_id, item_list in list(self._scene_tree_nodes.items()):
            items = item_list if isinstance(item_list, list) else [item_list]
            for item_id in items:
                if dpg.does_item_exist(item_id):
                    try:
                        self._tree_node_open_states[node_id] = bool(dpg.get_value(item_id))
                        break
                    except Exception:
                        pass

        self._scene_tree_items.clear()
        self._scene_tree_nodes.clear()
        self._last_selected_tree_node_id = None
        try:
            dpg.delete_item("container_scene_objects_tree", children_only=True)
        except Exception:
            pass

        if model is None:
            try:
                dpg.add_text("(No active model)", parent="container_scene_objects_tree", color=(150, 150, 150, 255))
                if dpg.does_item_exist("header_scene_objects"):
                    dpg.configure_item("header_scene_objects", label="Scene Objects (0)")
            except Exception:
                pass
            self._last_hierarchy_fingerprint = ()
            self._last_structure_version = getattr(ObjectGroup, "_global_structure_version", 0)
            self._last_model_id = -1
            return

        filter_q = self._filter_scene_query.lower().strip()

        def matches_filter(node: Any, path_visited: Optional[Set[int]] = None) -> bool:
            if not filter_q:
                return True
            if path_visited is None:
                path_visited = set()
            if id(node) in path_visited:
                return False
            current_path = path_visited | {id(node)}
            n_name = (getattr(node, "name", "") or "").lower()
            c_name = getattr(node, "__class__", type(node)).__name__.lower()
            u_data = str(getattr(node, "user_data", "") or "").lower()
            if filter_q in n_name or filter_q in c_name or filter_q in u_data:
                return True
            for ch in getattr(node, "children", []):
                if matches_filter(ch, current_path):
                    return True
            return False

        total_count = [0]

        def _render_node(node: Any, parent_ui_tag: Any, path_visited: Optional[Set[int]] = None) -> None:
            if not dpg.does_item_exist(parent_ui_tag):
                return
            if path_visited is None:
                path_visited = set()
            if id(node) in path_visited:
                return  # Prevent cycle recursion
            current_path = path_visited | {id(node)}

            total_count[0] += 1
            node_id = id(node)
            raw_name = getattr(node, "name", None) or f"Object_{node_id & 0xFFFF}"
            cls_name = getattr(node, "__class__", type(node)).__name__
            icon = get_object_icon(node)
            children = getattr(node, "children", None)
            has_children = bool(children and len(children) > 0)

            if has_children:
                # If searching, auto-expand matching branches; otherwise respect user open states
                if filter_q:
                    default_open = True
                else:
                    default_open = self._tree_node_open_states.get(node_id, True)

                vis_indicator = "" if getattr(node, "visible", True) else " [Hidden]"
                try:
                    tree_node = dpg.add_tree_node(
                        label=f"{icon} {raw_name} [{len(children)}]{vis_indicator}",
                        parent=parent_ui_tag,
                        default_open=default_open
                    )
                except Exception:
                    tree_node = None

                if tree_node is not None and dpg.does_item_exist(tree_node):
                    self._scene_tree_nodes.setdefault(node_id, []).append(tree_node)
                    self._tree_node_open_states[node_id] = default_open

                    # Selectable and visibility toggle for the group itself
                    try:
                        with dpg.group(horizontal=True, parent=tree_node):
                            is_vis = getattr(node, "visible", True)
                            vis_lbl = "👁" if is_vis else "🚫"
                            dpg.add_button(
                                label=vis_lbl,
                                user_data=node,
                                callback=self._on_toggle_node_visibility,
                                width=24,
                            )
                            sel_item = dpg.add_selectable(
                                label=f"↳ Select Group ({raw_name})",
                                user_data=node,
                                callback=self._on_scene_tree_item_clicked
                            )
                        self._scene_tree_items.setdefault(node_id, []).append(sel_item)
                    except Exception:
                        pass

                    for child in children:
                        if filter_q and not matches_filter(child, current_path):
                            continue
                        _render_node(child, tree_node, current_path)
                else:
                    for child in children:
                        if filter_q and not matches_filter(child, current_path):
                            continue
                        _render_node(child, parent_ui_tag, current_path)
            else:
                try:
                    with dpg.group(horizontal=True, parent=parent_ui_tag):
                        is_vis = getattr(node, "visible", True)
                        vis_lbl = "👁" if is_vis else "🚫"
                        dpg.add_button(
                            label=vis_lbl,
                            user_data=node,
                            callback=self._on_toggle_node_visibility,
                            width=24,
                        )
                        sel_item = dpg.add_selectable(
                            label=f"{icon} {raw_name} ({cls_name})",
                            user_data=node,
                            callback=self._on_scene_tree_item_clicked
                        )
                    self._scene_tree_items.setdefault(node_id, []).append(sel_item)
                except Exception:
                    pass

        if filter_q and not matches_filter(model):
            try:
                dpg.add_text(f"No objects match '{self._filter_scene_query}'", parent="container_scene_objects_tree", color=(255, 180, 100, 255))
            except Exception:
                pass
        else:
            _render_node(model, "container_scene_objects_tree")

        self._total_scene_objects = total_count[0]
        header_label = f"Scene Objects ({total_count[0]})"
        if filter_q:
            header_label += f" [Filter: {filter_q}]"
        if dpg.does_item_exist("header_scene_objects"):
            try:
                dpg.configure_item("header_scene_objects", label=header_label)
            except Exception:
                pass

        self._last_hierarchy_fingerprint = self.compute_scene_hierarchy_fingerprint(model)
        self._last_structure_version = getattr(ObjectGroup, "_global_structure_version", 0)
        self._last_model_id = id(model)

        # Sync active selection highlight with current renderer selection
        sel_obj = getattr(self.renderer, "selected_object", None)
        self._sync_scene_tree_selection(sel_obj)

    def _sync_scene_tree_selection(self, selected_obj: Optional[Any] = None) -> None:
        """Highlight the currently selected object in the scene hierarchy tree and un-highlight others."""
        target_id = id(selected_obj) if selected_obj is not None else None

        # O(1) update: un-highlight previous item(s) if different
        if self._last_selected_tree_node_id is not None and self._last_selected_tree_node_id != target_id:
            old_items = self._scene_tree_items.get(self._last_selected_tree_node_id, [])
            if not isinstance(old_items, list):
                old_items = [old_items]
            for old_item in old_items:
                if old_item is not None and dpg.does_item_exist(old_item):
                    try:
                        dpg.set_value(old_item, False)
                    except Exception:
                        pass

        # Highlight newly selected item(s)
        if target_id is not None:
            new_items = self._scene_tree_items.get(target_id, [])
            if not isinstance(new_items, list):
                new_items = [new_items]
            for new_item in new_items:
                if new_item is not None and dpg.does_item_exist(new_item):
                    try:
                        dpg.set_value(new_item, True)
                    except Exception:
                        pass

        self._last_selected_tree_node_id = target_id

        # If an object is selected, ensure all ancestor tree nodes are expanded in the UI
        if selected_obj is not None:
            curr = getattr(selected_obj, "_parent", None)
            while curr is not None:
                p_items = self._scene_tree_nodes.get(id(curr), [])
                if not isinstance(p_items, list):
                    p_items = [p_items]
                for p_item in p_items:
                    if p_item is not None and dpg.does_item_exist(p_item):
                        try:
                            dpg.set_value(p_item, True)
                        except Exception:
                            pass
                self._tree_node_open_states[id(curr)] = True
                curr = getattr(curr, "_parent", None)

    def _on_scene_tree_item_clicked(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Callback when an object or group is clicked in the scene hierarchy tree."""
        if user_data is not None:
            if hasattr(self.renderer, "select_by_object"):
                try:
                    self.renderer.select_by_object(user_data)
                except Exception as e:
                    print(f"[WARN] Failed to select object from scene tree: {e}")
            self._sync_scene_tree_selection(user_data)

    def _on_toggle_node_visibility(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Callback when the visibility toggle button (👁/🚫) is clicked in the Scene Objects tree."""
        if user_data is None:
            return
        self._toggle_object_visibility(user_data)

    def _on_prop_visible_changed(self, sender: Any, app_data: bool, user_data: Any = None) -> None:
        """Checkbox callback from Selected Object Property Panel."""
        obj = self.renderer.selected_object
        if obj is None:
            return
        self._toggle_object_visibility(obj, bool(app_data))

    def _toggle_object_visibility(self, obj: Any, visible: Optional[bool] = None) -> None:
        """Toggle or set visibility of a scene graph object or group and update renderer and UI."""
        if obj is None:
            return
        old_vis = bool(getattr(obj, "visible", True))
        new_vis = (not old_vis) if visible is None else bool(visible)
        if old_vis == new_vis:
            return
        obj.visible = new_vis

        if hasattr(self, "undo_manager") and self.undo_manager is not None and not self.undo_manager.is_suspended:
            obj_name_rec = getattr(obj, "name", "Object")
            self.undo_manager.record(
                f"{'Show' if new_vis else 'Hide'} {obj_name_rec}",
                lambda o=obj, v=old_vis: self._toggle_object_visibility(o, v),
                lambda o=obj, v=new_vis: self._toggle_object_visibility(o, v),
            )

        if hasattr(self.renderer, "mark_dirty"):
            self.renderer.mark_dirty(reload_geometry=True)

        if hasattr(self.active_scene, "_cached_model"):
            self.active_scene._cached_model = None

        self.on_model_modified()

        if dpg.does_item_exist("prop_obj_visible") and getattr(self.renderer, "selected_object", None) is obj:
            dpg.set_value("prop_obj_visible", new_vis)

        model = self.get_model_safe()
        self.rebuild_scene_objects_tree(model)
        self.update_stats_ui()

        obj_name = getattr(obj, "name", "Object")
        status_txt = "visible" if new_vis else "hidden"
        self.status_message = f"Set '{obj_name}' to {status_txt}."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_decimate_selected_mesh_clicked(self, *args) -> None:
        """Decimate polygon count of selected object or active model using MeshSimplifier."""
        target = getattr(self.renderer, "selected_object", None) or (self.active_scene.get_model() if self.active_scene else None)
        if target is None:
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", "⚠ Select a mesh to decimate")
            return

        from cad.core.modeling import MeshSimplifier
        from cad.core.geometry import SimplifierBackend, DecimateMethod

        reduction = float(dpg.get_value("slider_remesh_reduction") or 0.5) if dpg.does_item_exist("slider_remesh_reduction") else 0.5
        method_str = dpg.get_value("combo_remesh_method") if dpg.does_item_exist("combo_remesh_method") else "Decimate Pro"
        method = DecimateMethod.DECIMATE_PRO if "Pro" in method_str else DecimateMethod.QUADRIC

        try:
            simplifier = MeshSimplifier(
                backend=SimplifierBackend.PYVISTA,
                method=method,
                target_reduction=reduction,
            )
            old_faces = getattr(target, "face_count", 0)
            simplified = simplifier.simplify(target)
            if hasattr(target, "_vertices") and hasattr(simplified, "get_vertices"):
                target._vertices = simplified.get_vertices()
                target._faces = simplified.get_faces()
                target.invalidate_cache()
            new_faces = getattr(target, "face_count", 0)
            if hasattr(self.renderer, "mark_dirty"):
                self.renderer.mark_dirty(reload_geometry=True)
            self.on_model_modified()
            model = self.get_model_safe()
            self.rebuild_scene_objects_tree(model)
            self.update_stats_ui()
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", f"✔ Decimated: {old_faces:,} → {new_faces:,} triangles (-{reduction*100:.0f}%)")
        except Exception as e:
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", f"❌ Decimation failed: {e}")

    def _on_filter_scene_objects_changed(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Filter the scene hierarchy tree when the user types in the search box."""
        self._filter_scene_query = app_data if app_data is not None else ""
        model = self.get_model_safe()
        self.rebuild_scene_objects_tree(model)

    def _clear_filter_scene_objects(self) -> None:
        """Clear the filter search box and restore full hierarchy tree."""
        self._filter_scene_query = ""
        if dpg.does_item_exist("input_filter_scene_objects"):
            try:
                dpg.set_value("input_filter_scene_objects", "")
            except Exception:
                pass
        model = self.get_model_safe()
        self.rebuild_scene_objects_tree(model)

    def _expand_all_tree_nodes(self) -> None:
        """Expand all tree nodes in the hierarchy tree."""
        for node_id, item_id in list(self._scene_tree_nodes.items()):
            if dpg.does_item_exist(item_id):
                try:
                    dpg.set_value(item_id, True)
                except Exception:
                    pass
            self._tree_node_open_states[node_id] = True

    def _collapse_all_tree_nodes(self) -> None:
        """Collapse all tree nodes in the hierarchy tree."""
        for node_id, item_id in list(self._scene_tree_nodes.items()):
            if dpg.does_item_exist(item_id):
                try:
                    dpg.set_value(item_id, False)
                except Exception:
                    pass
            self._tree_node_open_states[node_id] = False

    @staticmethod
    def _is_composite_op(op: Any) -> bool:
        return op is not None and (hasattr(op, "operations") or "Composite" in op.__class__.__name__ or "Pipeline" in op.__class__.__name__ or "Chain" in op.__class__.__name__)

    @staticmethod
    def _get_op_stages(op: Any) -> List[Any]:
        if op is None:
            return []
        if SceneViewerApp._is_composite_op(op) and hasattr(op, "operations"):
            return list(op.operations)
        return [op]

    def _clean_prop_label(self, name: str) -> str:
        """Format property identifier into a clean UI label."""
        return name.replace("_", " ").strip().title()

    def _update_selected_info_labels(self, obj: MeshObject) -> None:
        """Refresh read-only summary labels for the currently selected object."""
        if obj is None:
            return
        from cad.core.geometry.bone import Bone
        if isinstance(obj, Bone) or hasattr(obj, "get_gizmo_mesh"):
            min_p, max_p, size_p = obj.bounding_box
            pos = getattr(obj, "head_world_position", getattr(obj, "world_position", obj.position))
        else:
            self.renderer.refresh_selected_object_transform()
            verts = obj.get_vertices(self.renderer.selected_object_transform)
            if len(verts) > 0:
                min_p = np.min(verts, axis=0)
                max_p = np.max(verts, axis=0)
                size_p = max_p - min_p
            else:
                min_p = np.zeros(3, dtype=np.float32)
                max_p = np.zeros(3, dtype=np.float32)
                size_p = np.zeros(3, dtype=np.float32)
            pos = getattr(obj, "world_position", obj.position)

        if dpg.does_item_exist("prop_obj_dim"):
            dpg.set_value("prop_obj_dim", f"{size_p[0]:.1f} x {size_p[1]:.1f} x {size_p[2]:.1f} mm")
        if dpg.does_item_exist("prop_obj_pos"):
            dpg.set_value("prop_obj_pos", f"[{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm")
        if dpg.does_item_exist("prop_obj_bbox"):
            dpg.set_value("prop_obj_bbox", f"[{min_p[0]:.1f}, {min_p[1]:.1f}, {min_p[2]:.1f}] to [{max_p[0]:.1f}, {max_p[1]:.1f}, {max_p[2]:.1f}]")
        if dpg.does_item_exist("prop_obj_color"):
            dpg.set_value("prop_obj_color", str(getattr(obj, "color", "")))
        if dpg.does_item_exist("prop_obj_tris"):
            dpg.set_value("prop_obj_tris", f"{getattr(obj, 'face_count', 0)} faces ({getattr(obj, 'vertex_count', 0)} verts)")
        if dpg.does_item_exist("prop_obj_visible"):
            dpg.set_value("prop_obj_visible", bool(getattr(obj, "visible", True)))

    def _build_dynamic_properties_ui(self, obj: Optional[MeshObject]) -> None:
        """Dynamically inspect and construct editable widgets for all properties of the selected object."""
        if not dpg.does_item_exist("group_dynamic_properties"):
            return

        dpg.delete_item("group_dynamic_properties", children_only=True)

        if obj is None:
            dpg.add_text("(No object selected)", color=(140, 150, 170, 255), parent="group_dynamic_properties")
            return

        # 1. Transform & Spatial Identity
        dpg.add_text("Transform & Identity:", color=(100, 200, 255, 255), parent="group_dynamic_properties")
        dpg.add_input_text(label="Name", default_value=str(obj.name), width=180, on_enter=True, callback=self._on_dynamic_prop_changed, user_data=("name", str), parent="group_dynamic_properties")
        dpg.add_color_edit(default_value=list(obj.color), label="Color", alpha_bar=True, callback=self._on_dynamic_prop_changed, user_data=("color", "color"), parent="group_dynamic_properties")
        dpg.add_drag_floatx(label="Position [X,Y,Z]", default_value=list(obj.position), size=3, speed=0.5, format="%.2f", min_value=-100000.0, max_value=100000.0, callback=self._on_dynamic_prop_changed, user_data=("position", "float3"), parent="group_dynamic_properties")
        dpg.add_drag_floatx(label="Rotation [R,P,Y]", default_value=list(obj.euler_angles), size=3, speed=1.0, format="%.1f°", min_value=-360.0, max_value=360.0, callback=self._on_dynamic_prop_changed, user_data=("euler_angles", "float3"), parent="group_dynamic_properties")
        dpg.add_drag_floatx(label="Scale [X,Y,Z]", default_value=list(obj.scale), size=3, speed=0.05, format="%.3f", min_value=0.001, max_value=1000.0, callback=self._on_dynamic_prop_changed, user_data=("scale", "float3"), parent="group_dynamic_properties")

        if getattr(obj, "_parent", None) is not None:
            wpos = getattr(obj, "world_position", None)
            if wpos is not None:
                dpg.add_text(f"World Pos: [{wpos[0]:.2f}, {wpos[1]:.2f}, {wpos[2]:.2f}] mm", color=(160, 200, 240, 255), parent="group_dynamic_properties")

        # Bone & Skeleton Inspector
        from cad.core.geometry.bone import Bone
        if isinstance(obj, Bone):
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("Bone Hierarchy & Dimensions:", color=(120, 220, 160, 255), parent="group_dynamic_properties")
            dpg.add_text(f"Length: {obj.length:.2f} mm | Radius: {obj.radius:.2f} mm", color=(200, 230, 255, 255), parent="group_dynamic_properties")
            head_p = obj.world_head
            tail_p = obj.world_tail
            dpg.add_text(f"Head: [{head_p[0]:.1f}, {head_p[1]:.1f}, {head_p[2]:.1f}]", color=(170, 210, 230, 255), parent="group_dynamic_properties")
            dpg.add_text(f"Tail: [{tail_p[0]:.1f}, {tail_p[1]:.1f}, {tail_p[2]:.1f}]", color=(170, 210, 230, 255), parent="group_dynamic_properties")
            child_bone_names = [cb.name for cb in obj.child_bones]
            dpg.add_text(f"Child Bones: {', '.join(child_bone_names) if child_bone_names else '(leaf)'}", color=(180, 180, 200, 255), parent="group_dynamic_properties")
            with dpg.group(horizontal=True, parent="group_dynamic_properties"):
                dpg.add_button(label="Rotate (E)", width=82, callback=lambda: self.renderer.set_tool_mode("rotate"))
                dpg.add_button(label="Move (W)", width=74, callback=lambda: self.renderer.set_tool_mode("translate"))
                def _reset_bone_pose(bone_ref=obj):
                    before_tf = bone_ref.transform.copy()
                    bone_ref.reset_pose(recursive=False)
                    after_tf = bone_ref.transform.copy()
                    if after_tf != before_tf and hasattr(self, "undo_manager") and self.undo_manager is not None:
                        self.undo_manager.record(
                            f"Reset Bone {bone_ref.name}",
                            lambda b=bone_ref, tf=before_tf: self.renderer._restore_object_transform(b, tf),
                            lambda b=bone_ref, tf=after_tf: self.renderer._restore_object_transform(b, tf),
                        )
                    self.renderer.update_selected_object_info(rebuild_props=True)
                    self.renderer.mark_dirty(reload_geometry=True)
                def _reset_skel_pose(bone_ref=obj):
                    all_bones = list(bone_ref.root_bone.skeleton_bones)
                    before_tfs = [(b, b.transform.copy()) for b in all_bones]
                    bone_ref.root_bone.reset_pose(recursive=True)
                    after_tfs = [(b, b.transform.copy()) for b in all_bones]
                    if any(a != b for (_, b), (_, a) in zip(before_tfs, after_tfs)) and hasattr(self, "undo_manager") and self.undo_manager is not None:
                        def _apply_rig_tfs(pairs):
                            for bn, tf in pairs:
                                bn.transform = tf.copy()
                                bn.invalidate_transform_cache()
                            self.renderer.update_selected_object_info(rebuild_props=True)
                            self.renderer.mark_dirty(reload_geometry=True)
                        self.undo_manager.record(
                            f"Reset Rig {bone_ref.root_bone.name}",
                            lambda p=before_tfs: _apply_rig_tfs(p),
                            lambda p=after_tfs: _apply_rig_tfs(p),
                        )
                    self.renderer.update_selected_object_info(rebuild_props=True)
                    self.renderer.mark_dirty(reload_geometry=True)
                dpg.add_button(label="Reset Bone", width=84, callback=_reset_bone_pose)
                dpg.add_button(label="Reset Rig", width=76, callback=_reset_skel_pose)

            # Rig Edit Mode & Bilateral Mirroring controls
            with dpg.group(horizontal=True, parent="group_dynamic_properties"):
                def _on_mirror_bone(bone_ref=obj):
                    res = self.renderer.mirror_bone(bone_ref, recursive=False)
                    self.status_message = f"Mirrored {bone_ref.name} -> {res[0].name}" if res else f"No opposite L/R bone found for {bone_ref.name}."
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                def _on_mirror_limb(bone_ref=obj):
                    res = self.renderer.mirror_bone(bone_ref, recursive=True)
                    self.status_message = f"Mirrored {len(res)} bones from {bone_ref.name} branch." if res else f"No opposite L/R bones found under {bone_ref.name}."
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                def _on_rebind_reweight(bone_ref=obj):
                    cnt = bone_ref.rebind_skinned_targets(recompute_weights=True)
                    self.renderer.mark_dirty(reload_geometry=True)
                    self.status_message = f"Rebound & recomputed weights on {cnt} skinned mesh(es)."
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                dpg.add_button(label="Mirror Bone L<>R", width=116, callback=_on_mirror_bone)
                dpg.add_button(label="Mirror Branch L<>R", width=116, callback=_on_mirror_limb)
                dpg.add_button(label="Rebind", width=62, callback=_on_rebind_reweight)

        # Skin Binding & Weight Visualization Inspector
        if getattr(obj, "skin_binding", None) is not None:
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("Skin Binding & Weights:", color=(255, 180, 80, 255), parent="group_dynamic_properties")
            sb = obj.skin_binding
            dpg.add_text(f"Bones Influencing: {sb.num_bones} | Vertices: {sb.num_vertices}", color=(220, 220, 220, 255), parent="group_dynamic_properties")
            def _toggle_weights(s, v):
                obj.show_weights = bool(v)
                if hasattr(self, "on_model_modified"):
                    self.on_model_modified()
            dpg.add_checkbox(label="Show Weight Heatmap", default_value=bool(getattr(obj, "show_weights", False)), callback=_toggle_weights, parent="group_dynamic_properties")

        # 2. SDF Container Properties & Operator Pipeline
        if hasattr(obj, "_op") or hasattr(obj, "operation"):
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("SDF Container Settings:", color=(120, 220, 255, 255), parent="group_dynamic_properties")

            # Mesh resolution
            curr_res = getattr(obj, "mesh_resolution", getattr(obj, "_mesh_resolution", 32))
            res_val = int(curr_res if isinstance(curr_res, (int, np.integer)) else curr_res[0])
            dpg.add_drag_int(
                label="Resolution",
                default_value=res_val,
                speed=2,
                min_value=8,
                max_value=512,
                callback=self._on_dynamic_prop_changed,
                user_data=("mesh_resolution", int),
                parent="group_dynamic_properties"
            )

            # Origin mode
            orig_m = getattr(obj, "origin_mode", getattr(obj, "_origin_mode", "center"))
            orig_str = str(orig_m.value if hasattr(orig_m, "value") else orig_m).lower()
            if orig_str not in ("center", "ground"):
                orig_str = "center"
            dpg.add_combo(
                items=["center", "ground"],
                default_value=orig_str,
                label="Origin Mode",
                callback=self._on_dynamic_prop_changed,
                user_data=("origin_mode", "origin_mode"),
                parent="group_dynamic_properties"
            )

            # Simplify
            simp_val = bool(getattr(obj, "simplify_enabled", True))
            dpg.add_checkbox(
                label="Simplify Mesh",
                default_value=simp_val,
                callback=self._on_dynamic_prop_changed,
                user_data=("simplify_enabled", bool),
                parent="group_dynamic_properties"
            )

            # Operators Pipeline
            curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
            stages = self._get_op_stages(curr_op)

            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text(f"SDF Operators Pipeline ({len(stages)} stage{'s' if len(stages) != 1 else ''}):", color=(255, 190, 80, 255), parent="group_dynamic_properties")

            type_options = ["Union", "Intersection", "Difference", "Solidify", "Cavities/Plug", "Smooth Union", "Smooth Intersection", "Smooth Difference", "Blend"]

            for stage_idx, stage_op in enumerate(stages):
                stage_cls = stage_op.__class__.__name__
                stage_name = getattr(stage_op, "name", stage_cls)

                with dpg.collapsing_header(
                    label=f"[{stage_idx + 1}] {stage_name} ({stage_cls})",
                    default_open=True,
                    parent="group_dynamic_properties"
                ):
                    # Determine current type
                    if "Solidify" in stage_cls:
                        cur_type = "Solidify"
                    elif "Cavities" in stage_cls or "Plug" in stage_cls:
                        cur_type = "Cavities/Plug"
                    elif "SmoothUnion" in stage_cls:
                        cur_type = "Smooth Union"
                    elif "SmoothIntersection" in stage_cls:
                        cur_type = "Smooth Intersection"
                    elif "SmoothDifference" in stage_cls:
                        cur_type = "Smooth Difference"
                    elif "Blend" in stage_cls:
                        cur_type = "Blend"
                    elif "Intersection" in stage_cls:
                        cur_type = "Intersection"
                    elif "Difference" in stage_cls:
                        cur_type = "Difference"
                    else:
                        cur_type = "Union"

                    dpg.add_combo(
                        items=type_options,
                        default_value=cur_type,
                        label="Operator",
                        callback=self._on_operator_type_changed,
                        user_data=(obj, stage_idx),
                    )

                    # Properties for SolidifyOp / CavitiesOp
                    if cur_type in ("Solidify", "Cavities/Plug"):
                        # Algorithm
                        algo_val = getattr(stage_op, "algorithm", "manifold")
                        algo_str = algo_val.value if hasattr(algo_val, "value") else str(algo_val)
                        if algo_str not in ("manifold", "linear_slice", "step_slice"):
                            algo_str = "manifold"
                        dpg.add_combo(
                            items=["manifold", "linear_slice", "step_slice"],
                            default_value=algo_str,
                            label="Algorithm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "algorithm", "algo"),
                        )

                        # Max Z / Coord
                        max_z = getattr(stage_op, "max_coord", getattr(stage_op, "max_z", float("inf")))
                        mz_disp = float(max_z) if math.isfinite(max_z) else 16.0
                        dpg.add_drag_float(
                            label="Max Z (Ceiling)",
                            default_value=mz_disp,
                            speed=0.2,
                            min_value=-500.0,
                            max_value=500.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "max_coord", float),
                        )

                        # Min Z / Coord
                        min_z = getattr(stage_op, "min_coord", getattr(stage_op, "min_z", float("-inf")))
                        mnz_disp = float(min_z) if math.isfinite(min_z) else -10.0
                        dpg.add_drag_float(
                            label="Min Z (Floor)",
                            default_value=mnz_disp,
                            speed=0.2,
                            min_value=-500.0,
                            max_value=500.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "min_coord", float),
                        )

                        # Slice step
                        s_step = float(getattr(stage_op, "step", 0.4))
                        dpg.add_drag_float(
                            label="Slice Step",
                            default_value=s_step,
                            speed=0.05,
                            min_value=0.05,
                            max_value=10.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "step", float),
                        )

                        # Min volume
                        s_vol = float(getattr(stage_op, "min_volume", 500.0))
                        dpg.add_drag_float(
                            label="Min Volume",
                            default_value=s_vol,
                            speed=10.0,
                            min_value=1.0,
                            max_value=100000.0,
                            format="%.1f mm³",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "min_volume", float),
                        )

                        # Auto Cap
                        s_cap = bool(getattr(stage_op, "auto_cap", False))
                        dpg.add_checkbox(
                            label="Auto Cap",
                            default_value=s_cap,
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "auto_cap", bool),
                        )

                        # Axis
                        s_axis = str(getattr(stage_op, "axis", "Z"))
                        axis_choice = "Z" if "Z" in s_axis or "[0. 0. 1.]" in s_axis else ("Y" if "Y" in s_axis else "X")
                        dpg.add_combo(
                            items=["Z", "Y", "X"],
                            default_value=axis_choice,
                            label="Axis",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "axis", "axis"),
                        )

                    elif cur_type in ("Smooth Union", "Smooth Intersection", "Smooth Difference"):
                        k_val = float(getattr(stage_op, "k", 2.0))
                        dpg.add_drag_float(
                            label="Blend Radius (k)",
                            default_value=k_val,
                            speed=0.1,
                            min_value=0.0,
                            max_value=100.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "k", float),
                        )

                    elif cur_type == "Blend":
                        f_val = float(getattr(stage_op, "factor", 0.5))
                        dpg.add_slider_float(
                            label="Factor",
                            default_value=f_val,
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "factor", float),
                        )

                    # Stage controls: Up, Down, Remove
                    with dpg.group(horizontal=True):
                        if stage_idx > 0:
                            dpg.add_button(
                                label="↑ Up",
                                callback=self._on_operator_move_stage,
                                user_data=(obj, stage_idx, -1),
                            )
                        if stage_idx < len(stages) - 1:
                            dpg.add_button(
                                label="↓ Down",
                                callback=self._on_operator_move_stage,
                                user_data=(obj, stage_idx, 1),
                            )
                        if len(stages) > 1:
                            dpg.add_button(
                                label="✕ Remove",
                                callback=self._on_operator_remove_stage,
                                user_data=(obj, stage_idx),
                            )

            # Add stage button & combo
            with dpg.group(horizontal=True, parent="group_dynamic_properties"):
                dpg.add_combo(
                    items=["Union", "Intersection", "Difference", "Solidify", "Cavities/Plug", "Smooth Union"],
                    default_value="Solidify",
                    tag="combo_new_stage_type",
                    width=130,
                )
                dpg.add_button(
                    label="+ Add Stage",
                    callback=self._on_add_operator_stage,
                    user_data=obj,
                )

        # 3. Group Container / Children Navigation
        if hasattr(obj, "children") and len(obj.children) > 0:
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text(f"Child Objects ({len(obj.children)}):", color=(180, 220, 255, 255), parent="group_dynamic_properties")
            for child in obj.children:
                if child is None:
                    continue
                c_name = getattr(child, "name", str(child))
                dpg.add_button(
                    label=f"Select: {c_name}",
                    user_data=child,
                    callback=lambda s, a, u: self._select_object_from_ui(u),
                    parent="group_dynamic_properties"
                )
            if not hasattr(obj, "construct_mesh") and not hasattr(obj, "update_parameters"):
                # Pure container without own mesh parameters
                return

        # 4. Object-Specific Parameters Discovery
        blacklist = {
            "vertices", "faces", "normals", "vertex_normals", "face_colors",
            "transform_matrix", "inverse_transform_matrix", "quaternion",
            "rotation_quaternion", "rotation", "rotation_euler", "euler_angles",
            "position", "scale", "name", "color", "parent", "_parent",
            "children", "user_data", "_user_data", "bounding_box", "centroid",
            "surface_area", "volume", "face_count", "vertex_count",
            "effective_resolution", "segment_count", "total_length",
            "local_points", "_local_points", "points", "_raw_points",
            "mesh_cached", "_mesh_cached", "is_dirty", "normals_valid",
            "drawlist_tag", "_origin_x_mm", "_origin_y_mm", "_pad_px",
            "_mm_per_px", "_sdf_2d_grid", "_effective_resolution",
            "_segments", "_segment_starts", "_segment_ends", "_segment_vecs",
            "_segment_lens_sq", "_offset",
            "_op", "op", "operation", "operations", "_cavities_op",
            "simplify_enabled", "_origin_mode", "origin_mode",
            "_mesh_resolution", "mesh_resolution", "_init_done",
            "simplifier", "_z_ground_offset",
        }

        props: Dict[str, Any] = {}
        cls = type(obj)

        if hasattr(obj, "update_parameters"):
            try:
                sig = inspect.signature(obj.update_parameters)
                for p_name in sig.parameters.keys():
                    if p_name in ("self", "args", "kwargs") or p_name in blacklist:
                        continue
                    val = getattr(obj, p_name, getattr(obj, f"_{p_name}", None))
                    if val is not None:
                        props[p_name] = val
            except Exception:
                pass

        for name, member in inspect.getmembers(cls):
            if name in props or name in blacklist or name.startswith("_"):
                continue
            if isinstance(member, property) and member.fset is not None:
                try:
                    val = getattr(obj, name, None)
                    if val is not None and not callable(val):
                        props[name] = val
                except Exception:
                    pass

        for name, val in vars(obj).items():
            clean_name = name.lstrip("_")
            if clean_name in props or name in props or clean_name in blacklist or name in blacklist:
                continue
            if callable(val) or name.startswith("_cached"):
                continue
            if not name.startswith("_"):
                props[name] = val
            elif not hasattr(cls, clean_name):
                props[clean_name] = val

        if "resolution" in props and "mesh_resolution" in props:
            del props["resolution"]
        if "simplify" in props and "simplify_enabled" in props:
            del props["simplify"]

        if props:
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("Object Parameters:", color=(255, 200, 100, 255), parent="group_dynamic_properties")

            for p_name, val in props.items():
                lbl = self._clean_prop_label(p_name)
                if isinstance(val, Enum):
                    enum_cls = type(val)
                    enum_items = [str(m.value) for m in enum_cls]
                    curr_str = str(val.value)
                    dpg.add_combo(items=enum_items, default_value=curr_str, label=lbl, callback=self._on_dynamic_prop_changed, user_data=(p_name, ("enum", enum_cls)), parent="group_dynamic_properties")
                elif p_name == "origin_mode":
                    curr_str = str(val.value if hasattr(val, "value") else val).lower()
                    dpg.add_combo(items=["ground", "center"], default_value=curr_str, label=lbl, callback=self._on_dynamic_prop_changed, user_data=(p_name, "origin_mode"), parent="group_dynamic_properties")
                elif p_name == "mesh_mode":
                    dpg.add_combo(items=["sdf", "sweep"], default_value=str(val).lower(), label=lbl, callback=self._on_dynamic_prop_changed, user_data=(p_name, "mesh_mode"), parent="group_dynamic_properties")
                elif p_name == "font_name":
                    fonts = get_available_fonts()
                    dpg.add_combo(items=fonts, default_value=str(val) if val else "Arial", label=lbl, width=180, callback=self._on_dynamic_prop_changed, user_data=(p_name, "font_name"), parent="group_dynamic_properties")
                elif isinstance(val, bool):
                    dpg.add_checkbox(label=lbl, default_value=bool(val), callback=self._on_dynamic_prop_changed, user_data=(p_name, bool), parent="group_dynamic_properties")
                elif isinstance(val, (int, np.integer)):
                    min_v = 3 if any(s in p_name for s in ("segment", "ring", "sector")) else 0
                    dpg.add_drag_int(label=lbl, default_value=int(val), speed=1, min_value=min_v, max_value=2000, callback=self._on_dynamic_prop_changed, user_data=(p_name, int), parent="group_dynamic_properties")
                elif isinstance(val, (float, np.floating)):
                    speed = 0.5 if abs(float(val)) >= 10.0 else 0.1
                    min_v = 0.0 if "bevel" in p_name else (0.01 if any(s in p_name for s in ("radius", "thick", "len", "wid", "hei", "size", "depth")) else -10000.0)
                    dpg.add_drag_float(label=lbl, default_value=float(val), speed=speed, min_value=min_v, max_value=10000.0, format="%.2f", callback=self._on_dynamic_prop_changed, user_data=(p_name, float), parent="group_dynamic_properties")
                elif isinstance(val, str):
                    dpg.add_input_text(label=lbl, default_value=str(val), width=180, callback=self._on_dynamic_prop_changed, user_data=(p_name, str), parent="group_dynamic_properties")
                elif isinstance(val, (list, tuple, np.ndarray)) and len(val) == 3:
                    if all(isinstance(x, (int, np.integer)) for x in val):
                        dpg.add_drag_intx(label=lbl, default_value=[int(x) for x in val], size=3, speed=1, min_value=1, max_value=1024, callback=self._on_dynamic_prop_changed, user_data=(p_name, "int3"), parent="group_dynamic_properties")
                    elif all(isinstance(x, (float, int, np.number)) for x in val):
                        dpg.add_drag_floatx(label=lbl, default_value=[float(x) for x in val], size=3, speed=0.1, format="%.2f", callback=self._on_dynamic_prop_changed, user_data=(p_name, "float3"), parent="group_dynamic_properties")

    def _on_dynamic_prop_changed(self, sender: Any, app_data: Any, user_data: Tuple[str, Any]) -> None:
        """Callback when an editable property widget in the Properties section is changed."""
        obj = self.renderer.selected_object
        if obj is None:
            return

        prop_name, prop_type = user_data

        # Convert app_data to target type
        try:
            if prop_type is bool:
                val = bool(app_data)
            elif prop_type is int:
                val = int(app_data)
            elif prop_type is float:
                val = float(app_data)
            elif isinstance(prop_type, tuple) and len(prop_type) == 2 and prop_type[0] == "enum":
                enum_cls = prop_type[1]
                if hasattr(enum_cls, "from_value"):
                    val = enum_cls.from_value(app_data)
                else:
                    try:
                        val = enum_cls(app_data)
                    except ValueError:
                        target_s = str(app_data).strip().lower()
                        matched = next(
                            (m for m in enum_cls if str(m.value).lower() == target_s or m.name.lower() == target_s),
                            None,
                        )
                        val = matched if matched is not None else app_data
            elif prop_type is str or prop_type in ("origin_mode", "mesh_mode", "font_name"):
                val = str(app_data)
            elif prop_type == "float3":
                arr_slice = app_data[:3] if hasattr(app_data, "__getitem__") else app_data
                val = np.array([float(x) for x in arr_slice], dtype=np.float32)
            elif prop_type == "int3":
                arr_slice = app_data[:3] if hasattr(app_data, "__getitem__") else app_data
                val = tuple(int(x) for x in arr_slice)
            elif prop_type == "color":
                if all(isinstance(c, (int, np.integer)) or (isinstance(c, float) and c > 1.0) for c in app_data):
                    val = tuple(int(max(0, min(255, round(c)))) for c in app_data[:4])
                else:
                    val = tuple(int(max(0, min(255, round(c * 255)))) for c in app_data[:4])
                if len(val) == 3:
                    val = (*val, 255)
            else:
                val = app_data
        except Exception:
            return

        # Special handling for spatial transform and identity properties
        if prop_name == "name":
            old_name = str(obj.name)
            new_name = str(val)
            def _apply_name(target_obj, target_name):
                target_obj.name = target_name
                if getattr(self.renderer, "selected_object", None) is target_obj:
                    self.renderer.selected_object_name = target_name
                    if dpg.does_item_exist("prop_obj_name"):
                        dpg.set_value("prop_obj_name", target_name)
                self.status_message = f"Selected: {target_name}"
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            _apply_name(obj, new_name)
            if old_name != new_name and hasattr(self, "undo_manager") and self.undo_manager is not None:
                self.undo_manager.record(
                    f"Rename {old_name}",
                    lambda o=obj, v=old_name: _apply_name(o, v),
                    lambda o=obj, v=new_name: _apply_name(o, v),
                )
            return

        if prop_type == "csg_op":
            if hasattr(obj, "set_operation"):
                old_op = getattr(obj, "operation", getattr(obj, "_op", None))
                def _apply_csg(target_obj, target_op):
                    target_obj.set_operation(target_op)
                    if hasattr(target_obj, "construct_mesh"):
                        target_obj.construct_mesh()
                    if hasattr(self.renderer, "refresh_selected_object_transform"):
                        self.renderer.refresh_selected_object_transform()
                    self.on_model_modified()
                    self._update_selected_info_labels(target_obj)
                _apply_csg(obj, str(val))
                new_op = getattr(obj, "operation", getattr(obj, "_op", None))
                if old_op is not new_op and hasattr(self, "undo_manager") and self.undo_manager is not None:
                    self.undo_manager.record(
                        f"Change Op on {obj.name}",
                        lambda o=obj, op=old_op: _apply_csg(o, op),
                        lambda o=obj, op=new_op: _apply_csg(o, op),
                    )
                return

        if prop_name == "color":
            old_col = tuple(obj.color) if hasattr(obj, "color") and obj.color is not None else None
            def _apply_color(target_obj, target_col):
                target_obj.color = target_col
                target_obj.invalidate_cache()
                p = getattr(target_obj, "_parent", None)
                while p is not None:
                    p.invalidate_cache()
                    p = getattr(p, "_parent", None)
                self.on_model_modified()
                if getattr(self.renderer, "selected_object", None) is target_obj and dpg.does_item_exist("prop_obj_color"):
                    dpg.set_value("prop_obj_color", str(target_col))
            _apply_color(obj, val)
            if old_col != tuple(val) and hasattr(self, "undo_manager") and self.undo_manager is not None:
                self.undo_manager.record(
                    f"Recolor {obj.name}",
                    lambda o=obj, c=old_col: _apply_color(o, c),
                    lambda o=obj, c=tuple(val): _apply_color(o, c),
                    merge_key=f"prop:{id(obj)}:color",
                )
            return

        if prop_name in ("position", "euler_angles", "scale"):
            before_tf = obj.transform.copy() if hasattr(obj, "transform") else None
            if prop_name == "position":
                obj.position = val[:3] if hasattr(val, "__getitem__") else val
            elif prop_name == "euler_angles":
                obj.euler_angles = val[:3] if hasattr(val, "__getitem__") else val
            elif prop_name == "scale":
                obj.scale = val[:3] if hasattr(val, "__getitem__") else val

            after_tf = obj.transform.copy() if hasattr(obj, "transform") else None
            if getattr(self.renderer, "rig_mirror_x", False):
                from cad.core.geometry.bone import Bone
                if isinstance(obj, Bone):
                    obj.mirror_to_opposite(axis=0, center=float(getattr(self.renderer, "rig_symmetry_x", 0.0)), recursive=False)
            if before_tf is not None and after_tf is not None and after_tf != before_tf and hasattr(self, "undo_manager") and self.undo_manager is not None:
                lbl_map = {"position": "Move", "euler_angles": "Rotate", "scale": "Scale"}
                self.undo_manager.record(
                    f"{lbl_map[prop_name]} {obj.name}",
                    lambda o=obj, tf=before_tf: self.renderer._restore_object_transform(o, tf),
                    lambda o=obj, tf=after_tf: self.renderer._restore_object_transform(o, tf),
                    merge_key=f"prop:{id(obj)}:{prop_name}",
                )

            obj.invalidate_cache()
            p = getattr(obj, "_parent", None)
            while p is not None:
                p.invalidate_cache()
                if hasattr(p, "construct_mesh"):
                    try:
                        p.construct_mesh()
                    except Exception:
                        pass
                p = getattr(p, "_parent", None)

            if hasattr(self.renderer, "refresh_selected_object_transform"):
                self.renderer.refresh_selected_object_transform()

            self.on_model_modified()
            self._update_selected_info_labels(obj)
            return

        # Capture previous value for global undo before mutating object parameter
        prev_val = getattr(obj, prop_name, getattr(obj, f"_{prop_name}", None))
        if isinstance(prev_val, np.ndarray):
            prev_val = prev_val.copy()

        def _apply_generic_prop(target_obj, target_prop, target_val):
            updated_via = False
            if hasattr(target_obj, "update_parameters"):
                try:
                    sig = inspect.signature(target_obj.update_parameters)
                    if target_prop in sig.parameters:
                        target_obj.update_parameters(**{target_prop: target_val})
                        updated_via = True
                except Exception:
                    pass
            if not updated_via:
                if hasattr(target_obj, target_prop):
                    try:
                        setattr(target_obj, target_prop, target_val)
                    except Exception:
                        setattr(target_obj, f"_{target_prop}", target_val)
                elif hasattr(target_obj, f"_{target_prop}"):
                    setattr(target_obj, f"_{target_prop}", target_val)
                else:
                    setattr(target_obj, target_prop, target_val)
            target_obj.invalidate_cache()
            if hasattr(target_obj, "construct_mesh"):
                try:
                    target_obj.construct_mesh()
                except Exception:
                    pass
            p_node = getattr(target_obj, "_parent", None)
            while p_node is not None:
                p_node.invalidate_cache()
                if hasattr(p_node, "construct_mesh"):
                    try:
                        p_node.construct_mesh()
                    except Exception:
                        pass
                p_node = getattr(p_node, "_parent", None)
            if hasattr(self.renderer, "refresh_selected_object_transform"):
                self.renderer.refresh_selected_object_transform()
            if hasattr(self.active_scene, "_cached_model"):
                self.active_scene._cached_model = None
            self.on_model_modified()
            self._update_selected_info_labels(target_obj)
            if target_prop == "euler_order" and getattr(self.renderer, "selected_object", None) is target_obj:
                self._build_dynamic_properties_ui(target_obj)

        _apply_generic_prop(obj, prop_name, val)

        new_val_copy = val.copy() if isinstance(val, np.ndarray) else val
        if hasattr(self, "undo_manager") and self.undo_manager is not None:
            self.undo_manager.record(
                f"Edit {self._clean_prop_label(prop_name)} on {obj.name}",
                lambda o=obj, p=prop_name, v=prev_val: _apply_generic_prop(o, p, v),
                lambda o=obj, p=prop_name, v=new_val_copy: _apply_generic_prop(o, p, v),
                merge_key=f"prop:{id(obj)}:{prop_name}",
            )
        if hasattr(self, "bridge"):
            self.bridge.record_tweak(str(obj.name), prop_name, val)

    def _create_op_by_name(self, name: str) -> SDFOperation:
        name_clean = name.lower()
        if "solidify" in name_clean:
            return SolidifyOp(axis=Axis.Z, max_z=16.0, step=0.4, min_volume=500.0, algorithm=CavityAlgorithm.MANIFOLD, auto_cap=True)
        elif "cavities" in name_clean or "plug" in name_clean:
            return CavitiesOp(axis=Axis.Z, max_z=16.0, step=0.4, min_volume=500.0, algorithm=CavityAlgorithm.MANIFOLD, auto_cap=True)
        elif "smooth_union" in name_clean or "smooth union" in name_clean:
            return SmoothUnionOp(k=3.0)
        elif "smooth_intersection" in name_clean or "smooth intersection" in name_clean:
            return SmoothIntersectionOp(k=3.0)
        elif "smooth_difference" in name_clean or "smooth difference" in name_clean:
            return SmoothDifferenceOp(k=3.0)
        elif "blend" in name_clean:
            return BlendOp(factor=0.5)
        elif "intersection" in name_clean:
            return IntersectionOp()
        elif "difference" in name_clean:
            return DifferenceOp()
        return UnionOp()

    def _set_obj_stages(self, obj: Any, stages: List[SDFOperation]) -> None:
        old_op = getattr(obj, "operation", getattr(obj, "_op", None))
        if not stages:
            new_op = UnionOp()
        elif len(stages) == 1:
            new_op = stages[0]
        else:
            new_op = CompositeOp(stages)

        def _apply_op(target_obj, op_val):
            if hasattr(target_obj, "set_operation"):
                target_obj.set_operation(op_val)
            else:
                target_obj._op = op_val

            target_obj.invalidate_cache()
            if hasattr(target_obj, "construct_mesh"):
                target_obj.construct_mesh()

            p = getattr(target_obj, "_parent", None)
            while p is not None:
                p.invalidate_cache()
                if hasattr(p, "construct_mesh"):
                    try:
                        p.construct_mesh()
                    except Exception:
                        pass
                p = getattr(p, "_parent", None)

            self.on_model_modified()
            self.renderer.mark_dirty(reload_geometry=True)
            self._update_selected_info_labels(target_obj)
            if getattr(self.renderer, "selected_object", None) is target_obj:
                self._build_dynamic_properties_ui(target_obj)

        _apply_op(obj, new_op)
        if old_op is not new_op and hasattr(self, "undo_manager") and self.undo_manager is not None:
            self.undo_manager.record(
                f"Edit Operators on {getattr(obj, 'name', 'Object')}",
                lambda o=obj, op=old_op: _apply_op(o, op),
                lambda o=obj, op=new_op: _apply_op(o, op),
            )

    def _on_operator_prop_changed(self, sender: Any, app_data: Any, user_data: Tuple[Any, int, str, Any]) -> None:
        obj, stage_idx, prop_name, prop_type = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if stage_idx < 0 or stage_idx >= len(stages):
            return

        target_op = stages[stage_idx]

        if prop_type is bool:
            val = bool(app_data)
        elif prop_type is int:
            val = int(app_data)
        elif prop_type is float:
            val = float(app_data)
        elif prop_type == "algo":
            val = CavityAlgorithm.from_value(app_data)
        elif prop_type == "axis":
            val = Axis.to_vector(app_data)
        else:
            val = app_data

        setattr(target_op, prop_name, val)
        if prop_name == "max_coord":
            setattr(target_op, "max_z", val)
        elif prop_name == "min_coord":
            setattr(target_op, "min_z", val)
        elif prop_name == "algorithm":
            target_op.algorithm = val
            if hasattr(target_op, "interpolation"):
                target_op.interpolation = str(val.value if hasattr(val, "value") else val)

        if hasattr(target_op, "_cavities_op") and target_op._cavities_op is not None:
            cop = target_op._cavities_op
            if hasattr(cop, prop_name):
                setattr(cop, prop_name, val)
            if prop_name == "max_coord":
                setattr(cop, "max_z", val)
            elif prop_name == "min_coord":
                setattr(cop, "min_z", val)
            elif prop_name == "algorithm":
                cop.algorithm = val
                if hasattr(cop, "interpolation"):
                    cop.interpolation = str(val.value if hasattr(val, "value") else val)

        obj.invalidate_cache()
        if hasattr(obj, "construct_mesh"):
            obj.construct_mesh()

        p = getattr(obj, "_parent", None)
        while p is not None:
            p.invalidate_cache()
            if hasattr(p, "construct_mesh"):
                try:
                    p.construct_mesh()
                except Exception:
                    pass
            p = getattr(p, "_parent", None)

        self.on_model_modified()
        self.renderer.mark_dirty(reload_geometry=True)
        self._update_selected_info_labels(obj)

    def _on_operator_type_changed(self, sender: Any, app_data: Any, user_data: Tuple[Any, int]) -> None:
        obj, stage_idx = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if stage_idx < 0 or stage_idx >= len(stages):
            return

        new_op = self._create_op_by_name(str(app_data))
        stages[stage_idx] = new_op
        self._set_obj_stages(obj, stages)

    def _on_operator_move_stage(self, sender: Any, app_data: Any, user_data: Tuple[Any, int, int]) -> None:
        obj, stage_idx, direction = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if len(stages) <= 1:
            return
        new_idx = stage_idx + direction
        if 0 <= new_idx < len(stages):
            stages[stage_idx], stages[new_idx] = stages[new_idx], stages[stage_idx]
            self._set_obj_stages(obj, stages)

    def _on_operator_remove_stage(self, sender: Any, app_data: Any, user_data: Tuple[Any, int]) -> None:
        obj, stage_idx = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if 0 <= stage_idx < len(stages) and len(stages) > 1:
            stages.pop(stage_idx)
            self._set_obj_stages(obj, stages)

    def _on_add_operator_stage(self, sender: Any, app_data: Any, user_data: Any) -> None:
        obj = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)

        chosen_type = "Solidify"
        if dpg.does_item_exist("combo_new_stage_type"):
            chosen_type = str(dpg.get_value("combo_new_stage_type") or "Solidify")

        new_op = self._create_op_by_name(chosen_type)
        stages.append(new_op)
        self._set_obj_stages(obj, stages)

    def _on_prop_zone_slider_changed(self, sender: Any, app_data: float, user_data: int) -> None:
        """Live slider tweak callback from the Selected Object Property Panel."""
        sel_name = self.renderer.selected_object_name
        if hasattr(self.active_scene, "floor_zones") and sel_name in self.active_scene.floor_zones:
            self.active_scene.floor_zones[sel_name][user_data] = float(app_data)
            if hasattr(self.active_scene, "update_zone_geometry"):
                self.active_scene.update_zone_geometry(sel_name)
            else:
                self.active_scene.construct_model()
            self.on_model_modified()
            if hasattr(self, "bridge"):
                param_names = ["zone_u", "zone_v", "zone_width_du", "zone_height_dv"]
                p_name = param_names[user_data] if 0 <= user_data < len(param_names) else f"param_{user_data}"
                self.bridge.record_tweak(sel_name, p_name, float(app_data))

            # Update dimensions and coordinates without re-setting active slider widgets
            obj = self.renderer.selected_object
            if obj is not None:
                self._update_selected_info_labels(obj)

    def _on_clear_scratchpad_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Clear all drawn polyline annotations."""
        if hasattr(self.renderer, "scratchpad"):
            self.renderer.scratchpad.clear()
            self.renderer.mark_dirty(False)
            self._sync_scratchpad_ui()

    def _on_undo_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Global Undo across all scene edits (transforms, bones, properties, visibility, scratchpad, pivots, etc.)."""
        label = self.renderer.undo()
        if label is not None:
            self.status_message = f"Undo: {label}"
        else:
            self.status_message = "Nothing to undo."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        self._sync_undo_redo_ui()

    def _on_redo_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Global Redo across all scene edits."""
        label = self.renderer.redo()
        if label is not None:
            self.status_message = f"Redo: {label}"
        else:
            self.status_message = "Nothing to redo."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        self._sync_undo_redo_ui()

    def _on_history_replayed(self, direction: str, label: str) -> None:
        """Refresh UI panels after an Undo or Redo action executes."""
        self._sync_scratchpad_ui()
        self._sync_undo_redo_ui()
        sel = getattr(self.renderer, "selected_object", None)
        if sel is not None:
            try:
                self._update_selected_info_labels(sel)
                self._build_dynamic_properties_ui(sel)
            except Exception:
                pass
        try:
            model = self.get_model_safe()
            if model is not None:
                self.rebuild_scene_objects_tree(model)
                self.update_stats_ui()
        except Exception:
            pass

    def _sync_undo_redo_ui(self) -> None:
        """Update Undo / Redo button labels with the current history counts."""
        um = getattr(self, "undo_manager", None)
        if um is None:
            return
        if dpg.does_item_exist("btn_global_undo"):
            u_lbl = f"Undo ({um.undo_count})" if um.can_undo else "Undo (Ctrl+Z)"
            dpg.configure_item("btn_global_undo", label=u_lbl)
        if dpg.does_item_exist("btn_global_redo"):
            r_lbl = f"Redo ({um.redo_count})" if um.can_redo else "Redo (Ctrl+Y)"
            dpg.configure_item("btn_global_redo", label=r_lbl)

    def _on_undo_scratchpad_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Undo the most recent action (global Undo)."""
        self._on_undo_clicked()

    def _on_sweep_stroke_to_solid(self, *args: Any, **kwargs: Any) -> None:
        """Convert the last drawn scratchpad stroke into a 3D CAD sweep solid."""
        if not hasattr(self.renderer, "scratchpad") or not self.renderer.scratchpad.strokes:
            self.status_message = "No scratchpad strokes to convert."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return

        try:
            solid = self.renderer.scratchpad.stroke_to_sweep(-1, radius=2.5, segments=16)
            if solid is not None:
                model = self.active_scene.get_model()
                if isinstance(model, ObjectGroup) or hasattr(model, "add"):
                    model.add(solid)
                    if hasattr(self, "undo_manager") and self.undo_manager is not None:
                        def _rm_solid(m=model, s=solid):
                            if hasattr(m, "children") and s in m.children:
                                m.children.remove(s)
                                s._parent = None
                                m.invalidate_cache()
                            self.renderer.mark_dirty(reload_geometry=True)
                        def _add_solid(m=model, s=solid):
                            if hasattr(m, "children") and s not in m.children:
                                m.add(s)
                            self.renderer.mark_dirty(reload_geometry=True)
                        self.undo_manager.record(f"Sweep Stroke to {solid.name}", _rm_solid, _add_solid)
                self.renderer.mark_dirty(reload_geometry=True)
                self.rebuild_scene_objects_tree(model)
                self.update_stats_ui()
                self.status_message = f"Created swept CADPart '{solid.name}' from stroke."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
        except Exception as e:
            self.status_message = f"Error sweeping stroke: {e}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_stroke_to_polyline(self, *args: Any, **kwargs: Any) -> None:
        """Convert the last drawn scratchpad stroke into a PolylineModel."""
        if not hasattr(self.renderer, "scratchpad") or not self.renderer.scratchpad.strokes:
            return
        try:
            poly = self.renderer.scratchpad.stroke_to_polyline(-1, thickness=1.5)
            if poly is not None:
                model = self.active_scene.get_model()
                if isinstance(model, ObjectGroup) or hasattr(model, "add"):
                    model.add(poly)
                    if hasattr(self, "undo_manager") and self.undo_manager is not None:
                        def _rm_poly(m=model, p=poly):
                            if hasattr(m, "children") and p in m.children:
                                m.children.remove(p)
                                p._parent = None
                                m.invalidate_cache()
                            self.renderer.mark_dirty(reload_geometry=True)
                        def _add_poly(m=model, p=poly):
                            if hasattr(m, "children") and p not in m.children:
                                m.add(p)
                            self.renderer.mark_dirty(reload_geometry=True)
                        self.undo_manager.record(f"Stroke to {poly.name}", _rm_poly, _add_poly)
                self.renderer.mark_dirty(reload_geometry=True)
                self.rebuild_scene_objects_tree(model)
                self.update_stats_ui()
                self.status_message = f"Created PolylineModel '{poly.name}' from stroke."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
        except Exception as e:
            self.status_message = f"Error creating polyline: {e}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_tool_mode_button(self, sender: Any, app_data: Any, user_data: str) -> None:
        """Switch active interactive CAD tool mode."""
        self.renderer.set_tool_mode(user_data)
        self.status_message = f"Tool Mode: {user_data.capitalize()}"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        if user_data == "measure" and dpg.does_item_exist("header_measurements"):
            dpg.set_value("header_measurements", True)

    def _on_clear_measurements_clicked(self) -> None:
        """Clear all caliper measurements (reversible via global Undo)."""
        if hasattr(self.renderer, "measure_tool"):
            saved = list(self.renderer.measure_tool.measurements)
            self.renderer.measure_tool.clear()
            if saved and hasattr(self, "undo_manager") and self.undo_manager is not None:
                def _restore_meas(ms=saved):
                    self.renderer.measure_tool.measurements[:] = list(ms)
                    self.renderer.mark_dirty(False)
                def _clear_meas():
                    self.renderer.measure_tool.clear()
                    self.renderer.mark_dirty(False)
                self.undo_manager.record(f"Clear {len(saved)} Measurements", _restore_meas, _clear_meas)
            self.renderer.mark_dirty(False)
            self.status_message = "Cleared all measurements."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_orbit_pivot_changed(self, pivot: Optional[np.ndarray]) -> None:
        """Update Display Settings label and status bar when the custom 3D orbit pivot changes."""
        if pivot is not None:
            txt = f"Orbit Pivot: [{pivot[0]:.1f}, {pivot[1]:.1f}, {pivot[2]:.1f}]"
            if dpg.does_item_exist("text_orbit_pivot_status"):
                dpg.set_value("text_orbit_pivot_status", txt)
                dpg.configure_item("text_orbit_pivot_status", color=(255, 160, 235, 255))
            self.status_message = f"Orbit Pivot set to [{pivot[0]:.1f}, {pivot[1]:.1f}, {pivot[2]:.1f}] mm"
        else:
            if dpg.does_item_exist("text_orbit_pivot_status"):
                dpg.set_value("text_orbit_pivot_status", "Orbit Pivot: Auto (Object / Target)")
                dpg.configure_item("text_orbit_pivot_status", color=(170, 185, 205, 255))
            self.status_message = "Orbit Pivot reset to automatic."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_p_pressed(self) -> None:
        """Toggle Pick Orbit Pivot mode (P)."""
        if self._is_text_input_or_modifier():
            return
        if getattr(self.renderer, "tool_mode", "") == "pivot":
            prev_mode = getattr(self.renderer, "_prev_tool_mode_before_pivot", "translate")
            self.renderer.set_tool_mode(prev_mode)
            self.status_message = f"Cancelled Pick Pivot. Tool Mode: {prev_mode.capitalize()}"
        else:
            self.renderer.set_tool_mode("pivot")
            self.status_message = "Pick Orbit Pivot: Click any surface or bone (or Alt+Click / Mid-Click anytime)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_escape_pressed(self) -> None:
        """Handler for Escape / Delete key to cancel eraser/pivot/measurement or clear custom pivot."""
        if self._is_text_input_or_modifier():
            return
        if hasattr(self.renderer, "scratchpad") and getattr(self.renderer.scratchpad, "eraser_mode", False):
            self.renderer.scratchpad.set_eraser_mode(False)
            if dpg.does_item_exist("chk_scratchpad_eraser"):
                dpg.set_value("chk_scratchpad_eraser", False)
            self.renderer.mark_dirty(False)
            self.status_message = "Exited Scratchpad Eraser Mode."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return
        if getattr(self.renderer, "tool_mode", "") == "pivot":
            prev_mode = getattr(self.renderer, "_prev_tool_mode_before_pivot", "translate")
            self.renderer.set_tool_mode(prev_mode)
            self.status_message = f"Cancelled Pick Pivot. Tool Mode: {prev_mode.capitalize()}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return
        if hasattr(self.renderer, "measure_tool") and self.renderer.measure_tool.active:
            if self.renderer.measure_tool.pending_point is not None:
                self.renderer.measure_tool.pending_point = None
                self.renderer.mark_dirty(False)
                self.status_message = "Cancelled pending measurement point."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            elif self.renderer.measure_tool.measurements:
                self._on_clear_measurements_clicked()
            return
        if getattr(self.renderer, "custom_orbit_pivot", None) is not None:
            self.renderer.clear_custom_orbit_pivot()

    def _on_key_z_pressed(self) -> None:
        """Handler for Ctrl+Z (Global Undo) and Ctrl+Shift+Z (Global Redo)."""
        try:
            ctrl = dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)
            if not ctrl:
                return
            shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
            if shift:
                self._on_redo_clicked()
            else:
                self._on_undo_clicked()
        except Exception:
            pass

    def _on_key_y_pressed(self) -> None:
        """Handler for Ctrl+Y shortcut (Global Redo)."""
        try:
            if dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl):
                self._on_redo_clicked()
        except Exception:
            pass

    def _on_grid_plane_changed(self, sender: Any, app_data: str) -> None:
        """Switch active grid plane (XY, XZ, YZ)."""
        if "XY" in app_data:
            self.renderer.grid.plane = GridPlane.XY
        elif "XZ" in app_data:
            self.renderer.grid.plane = GridPlane.XZ
        elif "YZ" in app_data:
            self.renderer.grid.plane = GridPlane.YZ
        self._save_editor_setting("grid_plane", str(app_data))
        self.renderer.mark_dirty(False)

    def _is_text_input_or_modifier(self) -> bool:
        """Check if an input field is focused or Ctrl/Alt modifier is active."""
        try:
            if dpg.is_key_down(dpg.mvKey_Control) or dpg.is_key_down(dpg.mvKey_Alt):
                return True
            focused = dpg.get_focused_item()
            if focused:
                info = dpg.get_item_info(focused)
                if info and "Input" in str(info.get("type", "")):
                    return True
        except Exception:
            pass
        return False

    def _on_key_w_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.set_tool_mode("translate")
        self.status_message = "Tool Mode: Move / Translate (W)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_e_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.set_tool_mode("rotate")
        self.status_message = "Tool Mode: Rotate (E)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_r_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.set_tool_mode("scale")
        self.status_message = "Tool Mode: Scale (R)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_q_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.set_tool_mode("select")
        self.status_message = "Tool Mode: Select (Q)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_key_m_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.set_tool_mode("measure")
        self.status_message = "Tool Mode: Caliper Measure (M)"
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)
        if dpg.does_item_exist("header_measurements"):
            dpg.set_value("header_measurements", True)

    def _on_key_g_pressed(self) -> None:
        if self._is_text_input_or_modifier():
            return
        self.renderer.show_grid = not self.renderer.show_grid
        self.renderer.grid.visible = self.renderer.show_grid
        if dpg.does_item_exist("chk_show_grid"):
            dpg.set_value("chk_show_grid", self.renderer.show_grid)
        self.renderer.mark_dirty(False)

    def _sync_scratchpad_ui(self) -> None:
        """Synchronize UI label for scratchpad stroke counter."""
        if dpg.does_item_exist("text_scratchpad_count") and hasattr(self.renderer, "scratchpad"):
            count = len(self.renderer.scratchpad.strokes)
            dpg.set_value("text_scratchpad_count", f"Strokes: {count}")
        self._sync_scratchpad_color_ui()

    def _sync_scratchpad_color_ui(self, skip_picker: bool = False) -> None:
        """Update UI indicators for the active scratchpad color."""
        if not hasattr(self.renderer, "scratchpad"):
            return
        sp = self.renderer.scratchpad
        col_name = getattr(sp, "active_color_name", "yellow").title()
        col_rgba = getattr(sp, "stroke_color", (255, 215, 0, 255))
        if dpg.does_item_exist("text_scratchpad_color"):
            dpg.set_value("text_scratchpad_color", f"Color: {col_name}")
            dpg.configure_item("text_scratchpad_color", color=col_rgba)
        if not skip_picker and dpg.does_item_exist("picker_scratchpad_color"):
            dpg.set_value("picker_scratchpad_color", [float(c) for c in col_rgba])

    def _on_scratchpad_color_selected(self, color_name: Any = "yellow", *args: Any, **kwargs: Any) -> None:
        """Callback when a color preset chip is clicked."""
        if not color_name:
            color_name = "yellow"
        if hasattr(self.renderer, "scratchpad"):
            self.renderer.scratchpad.set_color(color_name)
            self._sync_scratchpad_color_ui()
            self.renderer.mark_dirty(False)
            self.status_message = f"Scratchpad Stroke Color: {str(color_name).title()}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_scratchpad_color_picker_changed(self, sender: Any = None, app_data: Any = None, user_data: Any = None, *args: Any, **kwargs: Any) -> None:
        """Callback when the color picker widget changes."""
        val = app_data
        if val is None and sender and dpg.does_item_exist(sender):
            val = dpg.get_value(sender)
        if hasattr(self.renderer, "scratchpad") and val:
            self.renderer.scratchpad.set_color(val)
            self._sync_scratchpad_color_ui(skip_picker=True)
            self.renderer.mark_dirty(False)
            col_name = getattr(self.renderer.scratchpad, "active_color_name", "custom").title()
            self.status_message = f"Scratchpad Stroke Color: {col_name}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_recolor_last_stroke_clicked(self, *args: Any, **kwargs: Any) -> None:
        """Recolor the most recent stroke with the currently active color."""
        if hasattr(self.renderer, "scratchpad") and self.renderer.scratchpad.strokes:
            active_col = self.renderer.scratchpad.stroke_color
            self.renderer.scratchpad.recolor_stroke(-1, active_col)
            self.renderer.mark_dirty(False)
            self.status_message = f"Recolored last stroke to {self.renderer.scratchpad.active_color_name.title()}."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_key_c_pressed(self) -> None:
        """Handler for 'C' key to cycle scratchpad stroke colors."""
        if self._is_text_input_or_modifier():
            return
        if hasattr(self.renderer, "scratchpad"):
            color_name, _ = self.renderer.scratchpad.cycle_color()
            self._sync_scratchpad_color_ui()
            self.renderer.mark_dirty(False)
            self.status_message = f"Scratchpad Stroke Color: {color_name.title()} (C)"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_key_digit_pressed(self, digit: int) -> None:
        """Handler for digit keys 1-8 to quick-select stroke color."""
        if self._is_text_input_or_modifier():
            return
        palette_keys = ["yellow", "red", "green", "blue", "cyan", "purple", "orange", "white"]
        if 1 <= digit <= len(palette_keys):
            self._on_scratchpad_color_selected(palette_keys[digit - 1])


    def _set_file_status(self, msg: str, color: Tuple[int, int, int, int] = (120, 230, 150, 255)) -> None:
        """Update file status label and global status label."""
        self.status_message = msg
        for tag in ("text_file_status", "text_stl_status"):
            if dpg.does_item_exist(tag):
                try:
                    dpg.set_value(tag, msg)
                    dpg.configure_item(tag, color=color, show=bool(msg and msg.strip()))
                except Exception:
                    pass
        if dpg.does_item_exist("text_status"):
            try:
                dpg.set_value("text_status", msg)
            except Exception:
                pass


    _set_stl_status = _set_file_status

    def _file_selected(self, sender: str, app_data: Dict[str, Any]) -> None:
        """Handle selection from native file dialog."""
        selected = app_data.get("file_path_name", "")
        if not selected and "selections" in app_data and app_data["selections"]:
            selected = list(app_data["selections"].values())[0]
        if selected:
            clean_path = str(Path(selected).resolve())
            self._last_browsed_dir = str(Path(selected).parent.resolve())
            for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, clean_path)
            ext = Path(selected).suffix.lower().lstrip(".")
            if ext in ("glb", "stl", "obj", "ply", "blend", "gltf", "3mf", "fbx", "dxf", "svg"):
                for combo_tag in ("combo_file_format", "combo_export_format"):
                    if dpg.does_item_exist(combo_tag):
                        dpg.set_value(combo_tag, ext.upper())
            self._set_file_status(f"Selected: {Path(selected).name}", color=(180, 220, 255, 255))

    _stl_file_selected = _file_selected

    def _show_cad_file_dialog(self, *args: Any, **kwargs: Any) -> None:
        """Show native file dialog starting from current directory or last browsed folder."""
        cur_dir = getattr(self, "_last_browsed_dir", None) or str(Path.cwd().resolve())
        if dpg.does_item_exist("input_file_path"):
            val = dpg.get_value("input_file_path")
            if val and str(val).strip():
                try:
                    p = Path(str(val).strip(' \t\r\n"\'')).expanduser()
                    if p.is_dir():
                        cur_dir = str(p.resolve())
                    elif p.parent.is_dir():
                        cur_dir = str(p.parent.resolve())
                except Exception:
                    pass
        if dpg.does_item_exist("cad_file_dialog"):
            try:
                dpg.configure_item("cad_file_dialog", default_path=cur_dir)
            except Exception:
                pass
            dpg.show_item("cad_file_dialog")

    def _show_import_file_dialog(self, *args: Any, **kwargs: Any) -> None:
        """Open the file selector window to choose a 3D model or scene to import."""
        self._show_cad_file_dialog(*args, **kwargs)

    def _show_export_file_dialog(self, *args: Any, **kwargs: Any) -> None:
        """Open the file selector window to choose a target destination to export."""
        self._show_cad_file_dialog(*args, **kwargs)

    def _on_file_format_changed(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Update file extension in input field when format dropdown changes."""
        fmt = (app_data or (dpg.get_value("combo_file_format") if dpg.does_item_exist("combo_file_format") else "")).strip().lower()
        if not fmt or fmt == "auto":
            return
        for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
            if dpg.does_item_exist(tag):
                cur = dpg.get_value(tag)
                if cur:
                    p = Path(cur)
                    new_val = str(p.with_suffix(f".{fmt}"))
                    dpg.set_value(tag, new_val)

    def save_file_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Save the active scene model to any supported CAD format (.stl, .obj, .ply, .glb, .gltf, .3mf, .fbx, .blend, .dxf, .svg)."""
        try:
            raw_path = ""
            for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    if val and str(val).strip():
                        raw_path = str(val).strip(' \t\r\n"\'')
                        break
            if not raw_path:
                raw_path = self.default_file_path

            combo_fmt = ""
            for tag in ("combo_file_format", "combo_export_format"):
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    if val:
                        combo_fmt = str(val).strip().lower()
                        break

            dest = Path(raw_path)
            if combo_fmt and combo_fmt != "auto":
                fmt_clean = combo_fmt
                if not dest.suffix or dest.suffix.lower().lstrip(".") != fmt_clean:
                    dest = dest.with_suffix(f".{fmt_clean}")
            else:
                ext = dest.suffix.lower().lstrip(".")
                if ext in CADExporter.supported_formats():
                    fmt_clean = ext
                else:
                    fmt_clean = "glb"
                    dest = dest.with_suffix(".glb")

            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self._set_file_status(f"Invalid directory path: {e}", color=(255, 90, 90, 255))
                return

            model = self.get_model_safe()
            if model is None:
                self._set_file_status("Error: No 3D model geometry to export!", color=(255, 90, 90, 255))
                return
            face_cnt = getattr(model, "face_count", 0)
            if face_cnt == 0 and not hasattr(model, "segments") and not hasattr(model, "vertices"):
                self._set_file_status("Error: No 3D model geometry to export!", color=(255, 90, 90, 255))
                return

            saved_path = dest
            try:
                out_path = CADExporter.export(model, dest, file_format=fmt_clean)
                saved_path = Path(out_path)
            except PermissionError:
                # Destination locked by external application, fallback to alternate timestamped filename
                timestamp = time.strftime("%H%M%S")
                alt_path = dest.with_stem(f"{dest.stem}_{timestamp}")
                try:
                    out_path = CADExporter.export(model, alt_path, file_format=fmt_clean)
                    saved_path = Path(out_path)
                    try:
                        file_size_kb = os.path.getsize(saved_path) / 1024.0
                    except Exception:
                        file_size_kb = 0.0
                    msg = (
                        f"Notice: '{dest.name}' was locked by external app.\n"
                        f"Saved to: {saved_path.name} ({face_cnt} tris, {file_size_kb:.1f} KB)"
                    )
                    self._set_file_status(msg, color=(255, 210, 80, 255))
                    for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                        if dpg.does_item_exist(tag):
                            dpg.set_value(tag, str(saved_path.resolve()))
                    return
                except Exception as e2:
                    self._set_file_status(f"Permission error saving {fmt_clean.upper()}: {e2}", color=(255, 90, 90, 255))
                    return
            except Exception as e:
                self._set_file_status(f"Error saving {fmt_clean.upper()}: {e}", color=(255, 90, 90, 255))
                return

            try:
                file_size_kb = os.path.getsize(saved_path) / 1024.0
            except Exception:
                file_size_kb = 0.0
            face_info = f"{face_cnt} tris, " if face_cnt > 0 else ""
            msg = f"Saved {fmt_clean.upper()}: {saved_path.name} ({face_info}{file_size_kb:.1f} KB)\n{saved_path.resolve()}"
            self._set_file_status(msg, color=(120, 230, 150, 255))
            for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, str(saved_path.resolve()))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._set_file_status(f"Unexpected error during save: {e}", color=(255, 90, 90, 255))

    @property
    def default_stl_path(self) -> str:
        """Backward-compatibility property returning an STL path alongside default_file_path."""
        base = getattr(self, "default_file_path", None)
        if base:
            return str(Path(base).with_suffix(".stl"))
        return str((Path.cwd().resolve() / "export.stl").resolve())

    @default_stl_path.setter
    def default_stl_path(self, val: str) -> None:
        self.default_file_path = val

    save_stl_callback = save_file_callback
    export_cad_callback = save_file_callback

    def load_file_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Load an existing CAD model or scene file into the 3D viewport (supports .blend, .stl, .obj, .ply, .glb, .gltf, .3mf, .fbx, .py)."""
        try:
            raw_path = ""
            for tag in ("input_file_path", "input_stl_path"):
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    if val and str(val).strip():
                        raw_path = str(val).strip(' \t\r\n"\'')
                        break
            if not raw_path:
                raw_path = self.default_file_path

            p = Path(raw_path).expanduser().resolve()
            if not p.is_file():
                self._set_file_status(f"Error: File not found: {raw_path}", color=(255, 90, 90, 255))
                return

            ext = p.suffix.lower()
            if ext == ".py" or ext in (".blend", ".stl", ".obj", ".ply", ".glb", ".gltf", ".3mf", ".fbx"):
                entry = load_scene_from_file(p)
            else:
                loaded_cad = CADLoader.load(p)
                display_name = getattr(loaded_cad, "name", p.stem) or p.stem
                key = f"{display_name} ({p.name})"
                entry = SceneEntry(
                    key=key,
                    display_name=display_name,
                    stem=p.stem,
                    module_name=f"mesh_{p.stem}_{abs(hash(str(p))) % 100000}",
                    file_path=p,
                    factory=lambda p=p, dn=display_name: ModelWrapperScene(CADLoader.load(p), name=dn),
                )
            self.register_in_memory_scene(entry)
            model = self.get_model_safe()
            tri_count = getattr(model, "face_count", 0) if model is not None else 0
            fmt_label = ext.upper().lstrip(".") if ext else "FILE"
            msg = f"Loaded {fmt_label}: {p.name} ({tri_count} tris)"
            self._set_file_status(msg, color=(120, 230, 150, 255))
            self.update_stats_ui(force=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._set_file_status(f"Error loading file: {e}", color=(255, 90, 90, 255))

    load_stl_callback = load_file_callback

    def on_exploded_ratio_changed(self, sender: Optional[str] = None, val: Optional[float] = None) -> None:
        """Handle real-time exploded view slider changes."""
        ratio = float(val if val is not None else dpg.get_value("slider_exploded_ratio"))
        model = self.get_model_safe()
        if model is not None and hasattr(model, "set_exploded_ratio"):
            model.set_exploded_ratio(ratio)
        elif hasattr(self.active_scene, "set_exploded_ratio"):
            self.active_scene.set_exploded_ratio(ratio)
        self.renderer.mark_dirty(reload_geometry=True)
        self.update_stats_ui()

    def _set_print_check_ui_running(self, running: bool, elapsed_s: float = 0.0) -> None:
        """Update Print Check button label/enabled state and spinner row while analysis runs."""
        try:
            if running:
                elapsed_txt = f"{elapsed_s:.1f}s"
                if dpg.does_item_exist("btn_print_check"):
                    dpg.configure_item("btn_print_check", label=f"Checking... ({elapsed_txt})", enabled=False)
                if dpg.does_item_exist("group_print_check_loading"):
                    dpg.configure_item("group_print_check_loading", show=True)
                if dpg.does_item_exist("text_print_check_status"):
                    dpg.set_value("text_print_check_status", f"Analyzing printability... ({elapsed_txt})")
            else:
                if dpg.does_item_exist("btn_print_check"):
                    dpg.configure_item("btn_print_check", label="Print Check", enabled=True)
                if dpg.does_item_exist("group_print_check_loading"):
                    dpg.configure_item("group_print_check_loading", show=False)
        except Exception:
            pass

    def _apply_printability_report(self, report: Any) -> None:
        """Apply a completed PrintabilityReport to the diagnostics panel widgets."""
        if dpg.does_item_exist("text_print_watertight"):
            dpg.set_value("text_print_watertight", f"{'PASS (Watertight)' if report.is_watertight else 'FAIL (Open Edges)'}")
            dpg.configure_item("text_print_watertight", color=(120, 230, 150, 255) if report.is_watertight else (255, 90, 90, 255))
        if dpg.does_item_exist("text_print_manifold"):
            if report.is_manifold:
                dpg.set_value("text_print_manifold", "PASS (Manifold)")
                dpg.configure_item("text_print_manifold", color=(120, 230, 150, 255))
            else:
                nm_cnt = getattr(report, "non_manifold_edges_count", 0)
                msg = f"FAIL ({nm_cnt} non-manifold)" if nm_cnt > 0 else "FAIL (Non-manifold)"
                dpg.set_value("text_print_manifold", msg)
                dpg.configure_item("text_print_manifold", color=(255, 90, 90, 255))
        if dpg.does_item_exist("text_print_floating"):
            flt_cnt = getattr(report, "floating_objects_count", 0)
            comp_cnt = getattr(report, "component_count", 1)
            if flt_cnt == 0:
                dpg.set_value("text_print_floating", "PASS (1 solid shell)")
                dpg.configure_item("text_print_floating", color=(120, 230, 150, 255))
            else:
                dpg.set_value("text_print_floating", f"WARN ({flt_cnt} floating / {comp_cnt} shells)")
                dpg.configure_item("text_print_floating", color=(255, 190, 90, 255))
        if dpg.does_item_exist("text_print_bed_fit"):
            dpg.set_value("text_print_bed_fit", f"{'FITS BED' if report.fits_bed else 'EXCEEDS BED'}")
            dpg.configure_item("text_print_bed_fit", color=(120, 230, 150, 255) if report.fits_bed else (255, 90, 90, 255))
        if dpg.does_item_exist("text_print_overhang"):
            dpg.set_value("text_print_overhang", f"{report.overhang_area_mm2:.1f} mm² ({report.overhang_percentage:.1f}%)")
        if dpg.does_item_exist("text_print_support_vol"):
            dpg.set_value("text_print_support_vol", f"{report.estimated_support_volume_mm3:.1f} mm³")
        if dpg.does_item_exist("text_print_contact"):
            dpg.set_value("text_print_contact", f"{report.bed_contact_area_mm2:.1f} mm²")
        print("\n" + report.summary_text() + "\n")

    def _poll_async_print_check(self) -> None:
        """Advance running indicator and apply completed background printability check on main thread."""
        if not getattr(self, "_print_check_running", False):
            return
        ready: Optional[Dict[str, Any]] = None
        with self._print_check_lock:
            if self._print_check_result is not None:
                ready = self._print_check_result
                self._print_check_result = None
                self._print_check_running = False

        if ready is not None:
            self._set_print_check_ui_running(False)
            if ready.get("error") is not None:
                err_msg = f"Print Check failed: {ready['error']}"
                self.status_message = err_msg
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", err_msg)
                    dpg.configure_item("text_status", color=(255, 90, 90, 255))
            elif ready.get("report") is not None:
                self._apply_printability_report(ready["report"])
                elapsed_s = float(ready.get("elapsed_s", 0.0))
                self.status_message = f"Print Check complete ({elapsed_s:.2f}s)"
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
                    dpg.configure_item("text_status", color=(120, 230, 150, 255))
            return

        elapsed = max(0.0, time.perf_counter() - getattr(self, "_print_check_start_time", time.perf_counter()))
        self._set_print_check_ui_running(True, elapsed_s=elapsed)

    def run_printability_check(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Analyze active model for 3D printability and update diagnostics UI (non-blocking in GUI)."""
        model = self.get_model_safe()
        if model is None:
            return
        bed_choice = dpg.get_value("combo_printer_bed") if dpg.does_item_exist("combo_printer_bed") else "bambu"

        if not getattr(self, "_gui_running", False):
            report = analyze_printability(model, bed_spec=bed_choice)
            self._apply_printability_report(report)
            return

        with self._print_check_lock:
            if self._print_check_running:
                return
            self._print_check_running = True
            self._print_check_start_time = time.perf_counter()
            self._print_check_result = None

        self._set_print_check_ui_running(True, elapsed_s=0.0)

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                report = analyze_printability(model, bed_spec=bed_choice)
                res: Dict[str, Any] = {"report": report, "error": None, "elapsed_s": time.perf_counter() - t0}
            except Exception as exc:
                res = {"report": None, "error": exc, "elapsed_s": time.perf_counter() - t0}
            with self._print_check_lock:
                self._print_check_result = res

        threading.Thread(target=_worker, name="PrintCheckWorker", daemon=True).start()

    def run_auto_orient(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Find optimal print orientation and apply to model."""
        model = self.get_model_safe()
        if model is None:
            return
        bed_choice = dpg.get_value("combo_printer_bed") if dpg.does_item_exist("combo_printer_bed") else "bambu"
        _, new_model, report = find_optimal_print_orientation(model, bed_spec=bed_choice)
        if self.active_scene:
            self.active_scene.model = new_model
        self.rebuild_scene_objects_tree(new_model)
        self.renderer.mark_dirty(reload_geometry=True)
        self.run_printability_check()

    # --------------------------------------------------------------------------
    # Live Slicing & Cavity Inspector
    # --------------------------------------------------------------------------
    def _get_slice_target_info(self) -> Tuple[Any, np.ndarray, np.ndarray]:
        """Get the target object for slicing (selected object or full scene model), its center, and extents."""
        selected_obj = getattr(self.renderer, "selected_object", None)
        target = selected_obj if selected_obj is not None else self.get_model_safe()
        if target is None:
            return None, np.zeros(3, dtype=np.float32), np.array([100.0, 100.0, 100.0], dtype=np.float32)

        try:
            transform = getattr(self.renderer, "selected_object_transform", None) if selected_obj is not None else None
            if hasattr(target, "get_world_bounds"):
                min_xyz, max_xyz, ext = target.get_world_bounds()
            elif hasattr(target, "bounding_box") and target.bounding_box is not None:
                min_xyz, max_xyz, ext = target.bounding_box
                if transform is not None and not np.allclose(transform, np.eye(4)):
                    corners = np.array([
                        [min_xyz[0], min_xyz[1], min_xyz[2], 1.0],
                        [max_xyz[0], min_xyz[1], min_xyz[2], 1.0],
                        [min_xyz[0], max_xyz[1], min_xyz[2], 1.0],
                        [max_xyz[0], max_xyz[1], min_xyz[2], 1.0],
                        [min_xyz[0], min_xyz[1], max_xyz[2], 1.0],
                        [max_xyz[0], min_xyz[1], max_xyz[2], 1.0],
                        [min_xyz[0], max_xyz[1], max_xyz[2], 1.0],
                        [max_xyz[0], max_xyz[1], max_xyz[2], 1.0],
                    ], dtype=np.float32)
                    world_corners = (corners @ transform.T)[:, :3]
                    min_xyz = world_corners.min(axis=0)
                    max_xyz = world_corners.max(axis=0)
                    ext = max_xyz - min_xyz
            else:
                min_xyz, max_xyz, ext = np.array([-50.0, -50.0, 0.0]), np.array([50.0, 50.0, 50.0]), np.array([100.0, 100.0, 50.0])
        except Exception:
            min_xyz, max_xyz, ext = np.array([-50.0, -50.0, 0.0]), np.array([50.0, 50.0, 50.0]), np.array([100.0, 100.0, 50.0])

        min_arr = np.asarray(min_xyz, dtype=np.float32)
        max_arr = np.asarray(max_xyz, dtype=np.float32)
        center = (min_arr + max_arr) * 0.5
        ext_arr = np.maximum(max_arr - min_arr, 1.0)
        return target, center, ext_arr

    def _parse_slice_axis_mode(self, axis_str: Optional[str] = None) -> str:
        """Parse UI or CLI slice axis string into canonical mode ('X', 'Y', 'Z', 'CAMERA_LIVE', 'CAMERA_FIXED')."""
        if axis_str is None:
            axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        s = str(axis_str).strip().upper()
        if "CAMERA" in s or "FORWARD" in s or "CAM" in s:
            if any(k in s for k in ("FIXED", "STATIC", "FREEZE", "FROZEN", "LOCK")):
                return "CAMERA_FIXED"
            return "CAMERA_LIVE"
        if s.startswith("X") or s.startswith("-X") or s.startswith("+X"):
            return "X"
        if s.startswith("Y") or s.startswith("-Y") or s.startswith("+Y"):
            return "Y"
        return "Z"

    def _get_slice_half_size(self, axis_str: Optional[str] = None, ext: Optional[np.ndarray] = None) -> float:
        """Compute half-range for the slice position slider along the active slice axis."""
        if ext is None:
            _, _, ext = self._get_slice_target_info()
        mode = self._parse_slice_axis_mode(axis_str)
        if mode == "X":
            return float(max(1.0, ext[0] * 0.6))
        if mode == "Y":
            return float(max(1.0, ext[1] * 0.6))
        if mode == "Z":
            return float(max(1.0, ext[2] * 0.6))
        diag = float(np.linalg.norm(ext))
        return float(max(1.0, diag * 0.6))

    def _get_slice_normal_and_origin(
        self,
        axis_str: Optional[str] = None,
        offset: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, str]:
        """Return (normal, origin, plane_d, axis_label) in world coordinates for the active slice configuration."""
        _, center, _ = self._get_slice_target_info()
        if offset is None:
            offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
        mode = self._parse_slice_axis_mode(axis_str)
        if mode in ("X", "Y", "Z"):
            ax_idx = 0 if mode == "X" else (1 if mode == "Y" else 2)
            normal = np.zeros(3, dtype=np.float32)
            normal[ax_idx] = 1.0
            world_pos = float(center[ax_idx] + offset)
            origin = center.copy()
            origin[ax_idx] = world_pos
            return normal, origin, world_pos, mode
        elif mode == "CAMERA_LIVE":
            normal = self.renderer._get_camera_forward_normal()
            origin = center + normal * float(offset)
            plane_d = float(np.dot(normal, center) + offset)
            return normal, origin, plane_d, "CamFwd(Live)"
        else:
            locked = getattr(self.renderer, "_locked_camera_normal", None)
            if locked is None:
                locked = self.renderer._get_camera_forward_normal()
                self.renderer._locked_camera_normal = locked.copy()
            normal = np.asarray(locked, dtype=np.float32)
            origin = center + normal * float(offset)
            plane_d = float(np.dot(normal, center) + offset)
            return normal, origin, plane_d, "CamFwd(Fixed)"

    def _apply_slicing_plane(self, enabled: Optional[bool] = None) -> None:
        """Apply dynamic clipping cross-section to viewport renderer based on current UI state."""
        try:
            if enabled is None:
                enabled = bool(dpg.get_value("chk_slice_enable")) if dpg.does_item_exist("chk_slice_enable") else False

            if not enabled:
                self.renderer.clear_clip_plane()
                return

            target, center, ext = self._get_slice_target_info()
            if target is None:
                self.renderer.clear_clip_plane()
                return

            self.renderer._current_model = self.get_model_safe()
            self.renderer._slice_center = center.copy()

            axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
            offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
            flip = bool(dpg.get_value("chk_slice_flip")) if dpg.does_item_exist("chk_slice_flip") else False
            cap = bool(dpg.get_value("chk_slice_cap")) if dpg.does_item_exist("chk_slice_cap") else True

            mode = self._parse_slice_axis_mode(axis_str)
            if mode in ("X", "Y", "Z"):
                ax_idx = 0 if mode == "X" else (1 if mode == "Y" else 2)
                world_pos = float(center[ax_idx] + offset)
                self.renderer.set_clip_plane(axis=mode, offset=world_pos, flip=flip, enabled=True, cap=cap)
            else:
                self.renderer.set_clip_plane(axis=axis_str, offset=offset, flip=flip, enabled=True, cap=cap)
        except Exception as e:
            print(f"[WARN] Failed to apply slicing plane: {e}")

    def _on_live_slicing_toggled(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when the live cross-section checkbox is toggled."""
        enabled = bool(app_data) if app_data is not None else bool(dpg.get_value("chk_slice_enable"))
        if enabled:
            axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
            if self._parse_slice_axis_mode(axis_val) == "CAMERA_FIXED" and getattr(self.renderer, "_locked_camera_normal", None) is None:
                self.renderer._locked_camera_normal = self.renderer._get_camera_forward_normal()
        self._apply_slicing_plane(enabled=enabled)

    def _on_slice_axis_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when cross-section axis changes (X, Y, Z, Camera Forward Live, or Camera Forward Fixed)."""
        target, center, ext = self._get_slice_target_info()
        axis_val = str(app_data) if app_data is not None else (dpg.get_value("combo_slice_axis") or "Z")
        mode = self._parse_slice_axis_mode(axis_val)
        if mode == "CAMERA_FIXED":
            self.renderer._locked_camera_normal = self.renderer._get_camera_forward_normal()
        else:
            self.renderer._locked_camera_normal = None

        if target is not None and dpg.does_item_exist("slider_slice_pos"):
            half_size = self._get_slice_half_size(axis_val, ext=ext)
            curr_val = dpg.get_value("slider_slice_pos")
            curr_pos = float(curr_val) if curr_val is not None else 0.0
            clamped_pos = float(max(-half_size, min(half_size, curr_pos)))
            dpg.configure_item("slider_slice_pos", min_value=-half_size, max_value=half_size)
            dpg.set_value("slider_slice_pos", clamped_pos)

        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)

    def _on_slice_pos_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when slicing slider position changes."""
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)

    def _on_slice_flip_toggled(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when normal flip is toggled."""
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)

    def _on_slice_cap_toggled(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when cap cut surface checkbox is toggled."""
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)

    def _on_slice_reset_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Reset slicing plane to center (offset 0.0 mm) and clear clipping."""
        if dpg.does_item_exist("slider_slice_pos"):
            dpg.set_value("slider_slice_pos", 0.0)
        if dpg.does_item_exist("chk_slice_flip"):
            dpg.set_value("chk_slice_flip", False)
        if dpg.does_item_exist("chk_slice_enable"):
            dpg.set_value("chk_slice_enable", False)
        self.renderer.clear_clip_plane()

    def _on_slice_step_clicked(self, sign: int = 1) -> None:
        """Step slice position forwards or backwards by layer height relative to center."""
        step = 0.2
        if dpg.does_item_exist("input_slice_step"):
            step = float(dpg.get_value("input_slice_step") or 0.2)
        curr = 0.0
        if dpg.does_item_exist("slider_slice_pos"):
            curr = float(dpg.get_value("slider_slice_pos") or 0.0)
            new_pos = curr + float(sign) * step
            dpg.set_value("slider_slice_pos", new_pos)
        if dpg.does_item_exist("chk_slice_enable") and not dpg.get_value("chk_slice_enable"):
            dpg.set_value("chk_slice_enable", True)
        self._apply_slicing_plane(enabled=True)

    def _on_analyze_layer_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Slice the 2D cross-section at current plane position, detecting perimeters, holes, and internal cavities."""
        target, center, ext = self._get_slice_target_info()
        if target is None:
            if dpg.does_item_exist("text_slice_status"):
                dpg.set_value("text_slice_status", "No model loaded")
            return

        axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
        normal_arr, origin_arr, _, ax_name = self._get_slice_normal_and_origin(axis_str, offset)
        origin = origin_arr.tolist()
        normal = normal_arr.tolist()

        try:
            from cad.core.io.exporter import CADExporter

            leaf_meshes = CADExporter._to_trimesh_leaves(target) if hasattr(CADExporter, "_to_trimesh_leaves") else [CADExporter._to_trimesh(target)]
            all_polygons = []
            for sub_tm in leaf_meshes:
                try:
                    section = sub_tm.section(plane_origin=origin, plane_normal=normal)
                    if section is None:
                        continue
                    if hasattr(section, "to_2D"):
                        res = section.to_2D()
                        slice_2d = res[0] if isinstance(res, tuple) else res
                    elif hasattr(section, "to_planar"):
                        slice_2d, _ = section.to_planar()
                    else:
                        slice_2d = section
                    all_polygons.extend(list(getattr(slice_2d, "polygons_closed", [])))
                except Exception:
                    continue

            if not all_polygons:
                if dpg.does_item_exist("text_slice_status"):
                    dpg.set_value("text_slice_status", f"Empty slice at {ax_name} {offset:+.2f} mm")
                    dpg.configure_item("text_slice_status", color=(180, 180, 180, 255))
                if dpg.does_item_exist("text_slice_details"):
                    dpg.set_value("text_slice_details", "0 contours | 0 mm²")
                return

            from cad.core.analysis.topology import resolve_planar_solid_polygons

            solid_polys = resolve_planar_solid_polygons(all_polygons)
            num_contours = len(solid_polys)
            interior_holes = sum(len(p.interiors) for p in solid_polys)
            num_holes = interior_holes
            total_area = sum(p.area for p in solid_polys)

            if num_holes > 0:
                msg = f"⚠️ CAVITY DETECTED: {num_holes} Void(s)"
                color = (255, 100, 100, 255)
            else:
                msg = "✅ PASS: Solid Layer"
                color = (120, 230, 150, 255)

            if dpg.does_item_exist("text_slice_status"):
                dpg.set_value("text_slice_status", msg)
                dpg.configure_item("text_slice_status", color=color)
            if dpg.does_item_exist("text_slice_details"):
                target_name = getattr(target, "name", "Scene")
                dpg.set_value("text_slice_details", f"[{target_name}] {num_contours} perim | {num_holes} void(s) | {total_area:,.1f} mm²")
        except Exception as e:
            if dpg.does_item_exist("text_slice_status"):
                dpg.set_value("text_slice_status", f"Error: {e}")
                dpg.configure_item("text_slice_status", color=(255, 100, 100, 255))

    def _on_slice_export_svg_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Export current 2D cross-section to an SVG vector file."""
        target, center, ext = self._get_slice_target_info()
        if target is None:
            return

        axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
        normal_arr, origin_arr, _, ax_name = self._get_slice_normal_and_origin(axis_str, offset)
        origin = origin_arr.tolist()
        normal = normal_arr.tolist()

        try:
            from cad.core.io.exporter import CADExporter

            import trimesh
            leaf_meshes = CADExporter._to_trimesh_leaves(target) if hasattr(CADExporter, "_to_trimesh_leaves") else [CADExporter._to_trimesh(target)]
            sections_2d = []
            for sub_tm in leaf_meshes:
                try:
                    section = sub_tm.section(plane_origin=origin, plane_normal=normal)
                    if section is None:
                        continue
                    if hasattr(section, "to_2D"):
                        res = section.to_2D()
                        slice_2d = res[0] if isinstance(res, tuple) else res
                    elif hasattr(section, "to_planar"):
                        slice_2d, _ = section.to_planar()
                    else:
                        slice_2d = section
                    sections_2d.append(slice_2d)
                except Exception:
                    continue

            if not sections_2d:
                self.status_message = "Cannot export SVG: no cross-section at this position."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
                return

            combined_2d = trimesh.path.util.concatenate(sections_2d) if len(sections_2d) > 1 else sections_2d[0]
            svg_data = combined_2d.export(file_type="svg")
            target_name = getattr(target, "name", "Scene")
            safe_ax_name = ax_name.replace("(", "_").replace(")", "")
            out_filename = f"slice_{target_name}_{safe_ax_name}_{offset:+.2f}mm.svg"
            out_path = Path.cwd() / out_filename
            if isinstance(svg_data, str):
                out_path.write_text(svg_data, encoding="utf-8")
            else:
                out_path.write_bytes(svg_data)

            self.status_message = f"Exported slice SVG to {out_filename}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
        except Exception as e:
            self.status_message = f"SVG export error: {e}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_slice_fill_cavity_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Detect and plug hollow spaces inside target object or group, adding each plug to an SDFGroup boolean union."""
        model = self.get_model_safe()
        if model is None:
            return

        try:
            from cad.core.analysis.topology import detect_hollow_spaces
            from cad.core.sdf import SDFGroup
            from cad.core.geometry.enums import CSGOperation

            selected_obj = getattr(self.renderer, "selected_object", None)
            target = selected_obj if selected_obj is not None else model
            target_name = getattr(target, "name", "Model")

            axis = "Z"
            if hasattr(self, "renderer") and getattr(self.renderer, "clip_plane_axis", None) in ("X", "Y", "Z"):
                axis = getattr(self.renderer, "clip_plane_axis", "Z")
            else:
                try:
                    if dpg.does_item_exist("combo_slice_axis"):
                        val = dpg.get_value("combo_slice_axis")
                        if val:
                            mode = self._parse_slice_axis_mode(str(val))
                            if mode in ("X", "Y", "Z"):
                                axis = mode
                            else:
                                normal_arr, _, _, _ = self._get_slice_normal_and_origin(str(val), 0.0)
                                dom_idx = int(np.argmax(np.abs(normal_arr)))
                                axis = ("X", "Y", "Z")[dom_idx]
                except Exception:
                    pass

            cavities = detect_hollow_spaces(target, axis=axis, min_volume=50.0)

            if not cavities:
                self.status_message = f"Solidify: No enclosed hollow spaces found in '{target_name}'. (Mesh is solid or open)."
                try:
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                except Exception:
                    pass
                return

            plugs = [c.mesh for c in cavities]
            for idx, p in enumerate(plugs):
                p.name = f"{target_name}_Plug_{idx+1}"

            # Record original parent and position before target is reparented
            target_parent = getattr(target, "_parent", None)
            parent_idx = None
            if target_parent is not None and hasattr(target_parent, "children") and target in target_parent.children:
                parent_idx = target_parent.children.index(target)
            elif hasattr(model, "children") and target in model.children:
                target_parent = model
                parent_idx = model.children.index(target)

            # Create SDFGroup with boolean union containing original target and all extracted plugs
            plugged_group = SDFGroup(
                name=f"{target_name}_Solidified",
                objects=[target, *plugs],
                op=CSGOperation.UNION,
            )

            # Insert plugged_group into the scene hierarchy replacing target, preserving all unselected objects
            if target_parent is not None and parent_idx is not None:
                target_parent.children.insert(parent_idx, plugged_group)
                plugged_group._parent = target_parent

                if hasattr(target_parent, "_solved_poses"):
                    target_parent._solved_poses[plugged_group.name] = (plugged_group.position.copy(), plugged_group.rotation.copy())
                if hasattr(target_parent, "grounded_part") and target_parent.grounded_part is target:
                    target_parent.grounded_part = plugged_group
                if hasattr(target_parent, "mates"):
                    for m in target_parent.mates:
                        if getattr(m, "part_a", None) is target:
                            m.part_a = plugged_group
                        if getattr(m, "part_b", None) is target:
                            m.part_b = plugged_group

                if hasattr(target_parent, "invalidate_cache"):
                    target_parent.invalidate_cache()
                if hasattr(model, "invalidate_cache"):
                    model.invalidate_cache()
                if hasattr(target_parent, "solve_constraints"):
                    target_parent.solve_constraints()
                if hasattr(target_parent, "set_exploded_ratio"):
                    target_parent.set_exploded_ratio(getattr(target_parent, "exploded_ratio", 0.0))
            else:
                # Target was the root model
                if self.active_scene:
                    self.active_scene.model = plugged_group
                model = plugged_group

            self.renderer.selected_object = plugged_group
            self.rebuild_scene_objects_tree(self.get_model_safe())
            self.renderer.mark_dirty(reload_geometry=True)
            self.update_stats_ui(force=True)
            self._on_analyze_layer_clicked()
            self.status_message = f"Filled interior cavity: added SDFGroup '{plugged_group.name}' with {len(plugs)} plug(s); preserved other scene objects."
            try:
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            except Exception:
                pass
        except Exception as e:
            self.status_message = f"Solidify error: {e}"
            try:
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            except Exception:
                pass

    def reset_camera_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Reset camera view to frame the model nicely."""
        model = self.get_model_safe()
        if model is not None:
            _, _, size = model.bounding_box
            extent = float(max(size)) if not np.all(size == 0) else 50.0
            self.renderer.clear_custom_orbit_pivot()
            self.renderer.camera.reset_view(model.centroid, extent=extent)
            self.renderer.fly_mode = False
            self.renderer.mark_dirty(reload_geometry=False)
            self.status_message = "Camera reset to default view."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def render_mode_callback(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch shading mode."""
        if app_data:
            self.renderer.render_mode = app_data
            self._save_editor_setting("render_mode", str(app_data))
            self.renderer.mark_dirty(reload_geometry=True)

    # ---------------- Layered Editor Settings Persistence (Workspace & Global) ----------------

    def _resolve_settings_start_path(self) -> Optional[Path]:
        """Determine starting directory for resolving workspace ``.cad/settings.json``."""
        s_dir = getattr(self, "scenes_dir", None)
        if s_dir is not None:
            p = Path(s_dir).expanduser().resolve()
            if p.name.lower() == "scenes" and p.parent.is_dir():
                return p.parent
            return p
        return None

    def get_workspace_settings_file(self) -> Path:
        from cad.core.config import get_workspace_settings_path
        return get_workspace_settings_path(
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
        )

    def get_global_settings_file(self) -> Path:
        from cad.core.config import get_global_settings_path
        return get_global_settings_path()

    def load_and_apply_editor_settings(self, *, sync_ui: bool = False) -> Dict[str, Any]:
        """
        Load merged editor settings (Built-in -> Global -> Workspace) and apply them
        to the active renderer, camera, gizmo, grid, scratchpad, and measurement tool.
        """
        from cad.core.config import load_editor_settings

        settings = load_editor_settings(
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
        )
        self._editor_settings = dict(settings)
        r = getattr(self, "renderer", None)
        if r is None:
            return settings

        # Viewport & Display
        if "render_mode" in settings:
            r.render_mode = str(settings["render_mode"])
        if "selection_highlight_mode" in settings:
            r.selection_highlight_mode = str(settings["selection_highlight_mode"])
        if "show_selection_badge" in settings:
            r.show_selection_badge = bool(settings["show_selection_badge"])
        if "show_grid" in settings:
            r.show_grid = bool(settings["show_grid"])
            if hasattr(r, "grid"):
                r.grid.visible = bool(settings["show_grid"])
        if "show_axes" in settings:
            r.show_axes = bool(settings["show_axes"])
        if "show_bbox" in settings:
            r.show_bbox = bool(settings["show_bbox"])
        if "show_hud" in settings:
            r.show_hud = bool(settings["show_hud"])
        if "backface_culling" in settings:
            r.backface_culling = bool(settings["backface_culling"])
        if "use_opengl" in settings and settings["use_opengl"] is not None and getattr(self, "_explicit_use_opengl", None) is None:
            try:
                r.set_use_opengl(bool(settings["use_opengl"]))
            except Exception:
                pass

        # Camera & Navigation
        if "invert_x" in settings:
            r.invert_x = bool(settings["invert_x"])
        if "invert_y" in settings:
            r.invert_y = bool(settings["invert_y"])
        if "orbit_selected_object" in settings:
            r.orbit_selected_object = bool(settings["orbit_selected_object"])
        if "camera_speed_coef" in settings and hasattr(r, "camera"):
            r.camera.speed_coef = float(settings["camera_speed_coef"])

        # Gizmo, Grid & Snapping
        if hasattr(r, "gizmo"):
            if "gizmo_space" in settings:
                sp = str(settings["gizmo_space"]).strip().upper()
                r.gizmo.space = GizmoSpace.LOCAL if sp == "LOCAL" else GizmoSpace.WORLD
            if "gizmo_snap_enabled" in settings:
                r.gizmo.snap_enabled = bool(settings["gizmo_snap_enabled"])
            if "gizmo_snap_step_translate" in settings:
                step_t = float(settings["gizmo_snap_step_translate"])
                r.gizmo.snap_step_translate = step_t
                if hasattr(r, "grid"):
                    r.grid.grid_step = step_t
            if "gizmo_snap_step_rotate_deg" in settings:
                r.gizmo.snap_step_rotate_deg = float(settings["gizmo_snap_step_rotate_deg"])
        if hasattr(r, "grid"):
            if "grid_snap_enabled" in settings:
                r.grid.snap_enabled = bool(settings["grid_snap_enabled"])
            if "grid_plane" in settings:
                gp = str(settings["grid_plane"])
                if "XZ" in gp:
                    r.grid.plane = GridPlane.XZ
                elif "YZ" in gp:
                    r.grid.plane = GridPlane.YZ
                else:
                    r.grid.plane = GridPlane.XY
            if "grid_elevation" in settings:
                r.grid.elevation = float(settings["grid_elevation"])

        # Rigging & Skeleton
        if "show_skeleton_gizmos" in settings:
            r.show_skeleton_gizmos = bool(settings["show_skeleton_gizmos"])
        if "show_bone_axes" in settings:
            r.show_bone_axes = bool(settings["show_bone_axes"])
        if "bone_max_distance" in settings:
            r.bone_max_distance = max(0.0, float(settings["bone_max_distance"]))
        if "rig_mirror_x" in settings:
            r.rig_mirror_x = bool(settings["rig_mirror_x"])

        # Scratchpad & Measurements
        if hasattr(r, "scratchpad"):
            if "show_drawings" in settings:
                r.scratchpad.is_enabled = bool(settings["show_drawings"])
            if "scratchpad_eraser_radius_px" in settings:
                r.scratchpad.eraser_radius_px = float(settings["scratchpad_eraser_radius_px"])
        if hasattr(r, "measure_tool"):
            if "measure_snap_to_vertices" in settings:
                r.measure_tool.snap_to_vertices = bool(settings["measure_snap_to_vertices"])
            if "measure_show_bbox_dims" in settings:
                r.measure_tool.show_bounding_box_dims = bool(settings["measure_show_bbox_dims"])

        if sync_ui:
            self._sync_editor_settings_ui()
            r.mark_dirty(reload_geometry=True)
        return settings

    def collect_current_editor_settings(self) -> Dict[str, Any]:
        """Collect all current editor settings from the live renderer and UI widgets."""
        r = self.renderer
        gp_map = {
            GridPlane.XY: "XY (Ground)",
            GridPlane.XZ: "XZ (Front)",
            GridPlane.YZ: "YZ (Side)",
        }
        cur_plane = gp_map.get(getattr(getattr(r, "grid", None), "plane", GridPlane.XY), "XY (Ground)")
        recomp = (
            bool(dpg.get_value("chk_rig_recompute_weights"))
            if dpg.does_item_exist("chk_rig_recompute_weights")
            else bool(self._editor_settings.get("rig_recompute_weights_on_exit", False))
        )
        data: Dict[str, Any] = {
            "render_mode": str(getattr(r, "render_mode", "Shaded + Wireframe")),
            "selection_highlight_mode": str(getattr(r, "selection_highlight_mode", "AABB Box")),
            "show_selection_badge": bool(getattr(r, "show_selection_badge", True)),
            "show_grid": bool(getattr(r, "show_grid", True)),
            "show_axes": bool(getattr(r, "show_axes", True)),
            "show_bbox": bool(getattr(r, "show_bbox", True)),
            "show_hud": bool(getattr(r, "show_hud", True)),
            "backface_culling": bool(getattr(r, "backface_culling", True)),
            "invert_x": bool(getattr(r, "invert_x", True)),
            "invert_y": bool(getattr(r, "invert_y", True)),
            "orbit_selected_object": bool(getattr(r, "orbit_selected_object", True)),
            "camera_speed_coef": round(float(getattr(r.camera, "speed_coef", 1.0)), 4),
            "gizmo_space": "LOCAL" if getattr(r.gizmo, "space", GizmoSpace.WORLD) == GizmoSpace.LOCAL else "WORLD",
            "gizmo_snap_enabled": bool(getattr(r.gizmo, "snap_enabled", True)),
            "gizmo_snap_step_translate": round(float(getattr(r.gizmo, "snap_step_translate", 5.0)), 4),
            "gizmo_snap_step_rotate_deg": round(float(getattr(r.gizmo, "snap_step_rotate_deg", 15.0)), 4),
            "grid_snap_enabled": bool(getattr(r.grid, "snap_enabled", True)),
            "grid_plane": cur_plane,
            "grid_elevation": round(float(getattr(r.grid, "elevation", 0.0)), 4),
            "show_skeleton_gizmos": bool(getattr(r, "show_skeleton_gizmos", True)),
            "show_bone_axes": bool(getattr(r, "show_bone_axes", False)),
            "bone_max_distance": round(float(getattr(r, "bone_max_distance", 0.0)), 4),
            "rig_mirror_x": bool(getattr(r, "rig_mirror_x", False)),
            "rig_recompute_weights_on_exit": recomp,
            "show_drawings": bool(getattr(r.scratchpad, "is_enabled", True)),
            "scratchpad_eraser_radius_px": round(float(getattr(r.scratchpad, "eraser_radius_px", 14.0)), 4),
            "measure_snap_to_vertices": bool(getattr(r.measure_tool, "snap_to_vertices", True)),
            "measure_show_bbox_dims": bool(getattr(r.measure_tool, "show_bounding_box_dims", False)),
        }
        if dpg.does_item_exist("combo_printer_bed"):
            pb = dpg.get_value("combo_printer_bed")
            if pb and pb != "[NONE]":
                data["printer_bed"] = str(pb)
        elif self._editor_settings.get("printer_bed"):
            data["printer_bed"] = str(self._editor_settings["printer_bed"])
        return data

    def _sync_editor_settings_ui(self) -> None:
        """Synchronize sidebar DearPyGui widgets with the loaded editor settings."""
        s = self._editor_settings
        r = self.renderer
        widget_vals = {
            "combo_render_mode": str(r.render_mode),
            "combo_selection_highlight": str(r.selection_highlight_mode),
            "chk_show_selection_badge": bool(r.show_selection_badge),
            "chk_show_grid": bool(r.show_grid),
            "chk_show_grid_display": bool(r.show_grid),
            "chk_show_axes": bool(r.show_axes),
            "chk_show_bbox": bool(r.show_bbox),
            "chk_show_hud": bool(r.show_hud),
            "chk_use_opengl": bool(r.use_opengl),
            "chk_backface_culling": bool(r.backface_culling),
            "chk_invert_x": bool(r.invert_x),
            "chk_invert_y": bool(r.invert_y),
            "chk_orbit_selected_object": bool(r.orbit_selected_object),
            "slider_camera_speed_coef": float(r.camera.speed_coef),
            "combo_gizmo_space": "LOCAL" if r.gizmo.space == GizmoSpace.LOCAL else "WORLD",
            "chk_gizmo_snap": bool(r.gizmo.snap_enabled),
            "drag_snap_translate": float(r.gizmo.snap_step_translate),
            "drag_snap_rotate": float(r.gizmo.snap_step_rotate_deg),
            "chk_snap_to_grid": bool(r.grid.snap_enabled),
            "combo_grid_plane": str(s.get("grid_plane", "XY (Ground)")),
            "drag_grid_elevation": float(r.grid.elevation),
            "chk_measure_snap": bool(r.measure_tool.snap_to_vertices),
            "chk_measure_bbox": bool(r.measure_tool.show_bounding_box_dims),
            "chk_show_skeleton_gizmos": bool(r.show_skeleton_gizmos),
            "chk_show_bone_axes": bool(r.show_bone_axes),
            "sld_bone_max_distance": float(r.bone_max_distance),
            "chk_rig_mirror_x": bool(r.rig_mirror_x),
            "chk_rig_recompute_weights": bool(s.get("rig_recompute_weights_on_exit", False)),
            "sld_scratchpad_eraser_size": float(r.scratchpad.eraser_radius_px),
            "chk_show_drawings": bool(r.scratchpad.is_enabled),
        }
        if s.get("printer_bed"):
            widget_vals["combo_printer_bed"] = str(s["printer_bed"])

        for tag, val in widget_vals.items():
            if dpg.does_item_exist(tag):
                try:
                    dpg.set_value(tag, val)
                except Exception:
                    pass
        if dpg.does_item_exist("text_settings_paths"):
            dpg.set_value(
                "text_settings_paths",
                f"Workspace: {self.get_workspace_settings_file()}\nGlobal: {self.get_global_settings_file()}",
            )

    def _save_editor_setting(self, key: str, value: Any, *, scope: Optional[str] = None) -> None:
        """Persist a single editor setting to the active scope ('workspace' or 'global')."""
        if os.environ.get("CAD_DISABLE_SETTINGS_SAVE", "").strip().lower() in ("1", "true", "yes"):
            return
        from cad.core.config import save_editor_settings

        eff_scope = str(scope or getattr(self, "_settings_scope", "workspace")).strip().lower()
        self._editor_settings[key] = value
        try:
            save_editor_settings(
                {key: value},
                scope=eff_scope,
                start_path=self._resolve_settings_start_path(),
                config_dir=getattr(self, "_config_dir", None),
                config_file=getattr(self, "_config_file", None),
                prune_workspace_overrides=(eff_scope == "global"),
            )
            if dpg.does_item_exist("text_settings_status"):
                dest = "Global (all workspaces)" if eff_scope == "global" else "Workspace (.cad/settings.json)"
                dpg.set_value("text_settings_status", f"Saved '{key}' -> {dest}")
        except Exception as e:
            if dpg.does_item_exist("text_settings_status"):
                dpg.set_value("text_settings_status", f"Settings save error: {e}")

    def _on_settings_scope_changed(self, sender: Any, app_data: str) -> None:
        is_global = "global" in str(app_data).lower()
        self._settings_scope = "global" if is_global else "workspace"
        msg = (
            "Editing Global Defaults: changes will apply to ALL workspaces."
            if is_global
            else "Editing Workspace Settings: changes save to this workspace's .cad/settings.json."
        )
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _on_save_all_as_global_clicked(self) -> None:
        """Promote all current editor settings into Global Defaults for all workspaces."""
        from cad.core.config import save_editor_settings

        data = self.collect_current_editor_settings()
        path = save_editor_settings(
            data,
            scope="global",
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
            prune_workspace_overrides=True,
        )
        msg = f"Saved current settings as Global Defaults ({path.name})."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _on_reset_workspace_settings_clicked(self) -> None:
        """Clear workspace overrides so this workspace inherits Global / built-in defaults."""
        from cad.core.config import reset_editor_settings

        reset_editor_settings(
            scope="workspace",
            start_path=self._resolve_settings_start_path(),
            config_dir=getattr(self, "_config_dir", None),
            config_file=getattr(self, "_config_file", None),
        )
        self.load_and_apply_editor_settings(sync_ui=True)
        msg = "Cleared workspace overrides; reloaded Global Defaults."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _on_reset_global_settings_clicked(self) -> None:
        """Clear global user defaults back to built-in defaults."""
        from cad.core.config import reset_editor_settings

        reset_editor_settings(scope="global")
        self.load_and_apply_editor_settings(sync_ui=True)
        msg = "Cleared Global Defaults back to built-in defaults."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_settings_status"):
            dpg.set_value("text_settings_status", msg)

    def _setup_fonts(self) -> None:
        """Load modern system font with full Unicode and Emoji support."""
        font_path = None

        # 1. Search for preferred cross-platform UI font families with emoji/symbol support
        if not font_path:
            ui_preferred = [
                "Segoe UI Emoji",
                "Segoe UI Symbol",
                "Apple Color Emoji",
                "Noto Color Emoji",
                "DejaVu Sans",
                "Segoe UI",
                "Inter",
                "Roboto",
                "Arial",
            ]
            for pref in ui_preferred:
                path = resolve_font_path(pref)
                if path and os.path.isfile(path) and path.lower().endswith((".ttf", ".otf")):
                    font_path = path
                    break

        # 2. Fallback to any valid TTF/OTF font in system fonts map
        if not font_path:
            fonts_map = get_system_fonts_map()
            for name, path in fonts_map.items():
                if path and os.path.isfile(path) and path.lower().endswith((".ttf", ".otf")):
                    font_path = path
                    break

        if font_path:
            try:
                with dpg.font_registry():
                    font = dpg.add_font(font_path, 15)
                    dpg.bind_font(font)
                    self._loaded_font = font
            except Exception as e:
                print(f"[WARN] Failed to load system font {font_path}: {e}")

    def setup_ui(self) -> None:
        """Construct Dear ImGui interface layout and widgets."""
        icon_file = self._setup_viewport()

        with dpg.window(tag="main_window", label="CAD Workspace", no_title_bar=True):
            with dpg.group(horizontal=True):
                self._setup_left_control_panel()
                self._setup_left_panel_splitter()
                self._setup_viewport_panel()

        self._setup_viewport_theme()
        self._setup_bridge_loading_popup()
        self._setup_input_handlers()
        self._setup_file_dialog()

        dpg.setup_dearpygui()
        if icon_file.is_file():
            try:
                dpg.set_viewport_small_icon(str(icon_file))
                dpg.set_viewport_large_icon(str(icon_file))
            except Exception:
                pass
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
        try:
            dpg.render_dearpygui_frame()
        except Exception:
            pass

        self._apply_win32_window_icon_and_focus(icon_file)
        self._apply_initial_scene_state()

    def _setup_viewport(self) -> Path:
        """Initialize Win32 desktop/AppUserModelID, DPG context, fonts, and viewport."""
        if sys.platform == "win32":
            try:
                import ctypes
                user32 = ctypes.windll.user32
                DESKTOP_ALL = 0x1FF
                h_default = user32.OpenDesktopW("default", 0, False, DESKTOP_ALL)
                if h_default:
                    user32.SetThreadDesktop(h_default)
            except Exception:
                pass

        # Set explicit AppUserModelID BEFORE any GUI/COM context creation so Windows taskbar
        # groups this window under its own app identity instead of generic python.exe
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("sanchousf.ai_toolkit.cad")
            except Exception:
                pass

        dpg.create_context()
        self._setup_fonts()
        icon_file = Path(__file__).resolve().parent / "assets" / ("app_icon.ico" if sys.platform == "win32" else "app_icon.png")
        viewport_kwargs: Dict[str, Any] = {
            "title": "3D CAD & Scene Viewer",
            "width": self.window_width,
            "height": self.window_height,
            "min_width": 900,
            "min_height": 600,
        }
        if icon_file.is_file():
            viewport_kwargs["small_icon"] = str(icon_file)
            viewport_kwargs["large_icon"] = str(icon_file)
        dpg.create_viewport(**viewport_kwargs)
        return icon_file

    def _setup_left_control_panel(self) -> None:
        """Build the resizable, vertically & horizontally scrollable left-hand CAD control sidebar."""
        with dpg.child_window(
            tag="left_control_panel",
            width=self.left_panel_width,
            height=-1,
            border=True,
            horizontal_scrollbar=True,
        ):
            self._setup_ui_header_and_scene_selector()
            self._setup_ui_file_manager()
            self._setup_ui_scene_objects()
            self._setup_ui_selected_object_properties()
            self._setup_ui_cad_tools()

            # Dynamic Scene Parameters Container
            with dpg.group(tag="group_scene_controls"):
                self._safe_setup_ui(self.active_scene, "group_scene_controls")
            dpg.add_spacer(height=6)
            dpg.add_separator()

            self._setup_ui_remesh_panel()
            self._setup_ui_rigging_panel()
            self._setup_ui_camera_and_display()
            self._setup_ui_editor_settings()
            self._setup_ui_scratchpad()
            self._setup_ui_printability()
            self._setup_ui_live_slicing()
            self._setup_ui_stats_and_status()

    def _setup_ui_header_and_scene_selector(self) -> None:
        """Build title header, Undo/Redo buttons, and active scene selector."""
        with dpg.group(horizontal=True):
            dpg.add_text("3D CAD & Scene Viewer", color=(80, 190, 255, 255))
        with dpg.group(horizontal=True):
            dpg.add_button(label="Undo (Ctrl+Z)", tag="btn_global_undo", width=170, callback=self._on_undo_clicked)
            dpg.add_button(label="Redo (Ctrl+Y)", tag="btn_global_redo", width=170, callback=self._on_redo_clicked)
        dpg.add_separator()

        # Scene Selection Dropdown & Live Reload Controls
        dpg.add_text("Select Active Scene:", color=(255, 200, 80, 255))
        with dpg.group(horizontal=True):
            dpg.add_combo(
                tag="combo_scene_select",
                items=self.scene_names,
                default_value=self.active_scene_name,
                callback=self.on_scene_changed,
                width=240
            )
            dpg.add_button(
                label="Reload (F5)",
                tag="btn_reload_scene",
                width=100,
                callback=lambda: self.reload_active_scene(force_file_reload=True, reset_camera=False, async_load=True)
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="+ New In-Memory Scene",
                tag="btn_new_memory_scene",
                width=180,
                callback=lambda: self._on_create_new_in_memory_scene()
            )
            dpg.add_checkbox(
                label="Auto-reload",
                tag="chk_auto_reload",
                default_value=True,
                callback=self._on_auto_reload_toggled
            )
        with dpg.group(tag="group_scene_loading", show=False):
            dpg.add_spacer(height=4)
            with dpg.group(horizontal=True):
                dpg.add_loading_indicator(
                    tag="spinner_scene_loading",
                    circle_count=7,
                    radius=1.5,
                    speed=1.6,
                    color=(255, 210, 100, 255),
                    secondary_color=(120, 95, 45, 160),
                )
                dpg.add_text("Loading scene...", tag="text_scene_loading", color=(255, 210, 100, 255))
            dpg.add_progress_bar(
                tag="progress_scene_loading",
                default_value=0.0,
                overlay="Building geometry...",
                width=-1,
            )
        dpg.add_spacer(height=6)
        dpg.add_separator()

    def _setup_ui_file_manager(self) -> None:
        """Build the Universal CAD File Manager (Save / Load Any Format)."""
        dpg.add_text("CAD File Manager:", color=(220, 220, 220, 255))
        hint_path = "Path (e.g. model.glb, part.stl, scene.blend)" if is_blender_installed() else "Path (e.g. model.glb, part.stl)"
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="input_file_path",
                default_value=self.default_file_path,
                hint=hint_path,
                width=275
            )
            dpg.add_button(
                label="Browse...",
                width=75,
                callback=self._show_cad_file_dialog
            )
        with dpg.group(horizontal=True):
            dpg.add_combo(
                items=get_available_formats(include_auto=True),
                default_value="AUTO",
                width=95,
                tag="combo_file_format",
                callback=self._on_file_format_changed,
            )
            dpg.add_button(
                label="Save / Export",
                width=118,
                height=28,
                callback=self.save_file_callback
            )
            dpg.add_button(
                label="Load / Import",
                width=118,
                height=28,
                callback=self.load_file_callback
            )
        dpg.add_text("", tag="text_file_status", wrap=360, color=(120, 230, 150, 255), show=False)
        dpg.add_separator()

    def _setup_ui_scene_objects(self) -> None:
        """Build the Scene Objects hierarchy tree and search filter."""
        with dpg.collapsing_header(label="Scene Objects", default_open=True, tag="header_scene_objects"):
            with dpg.group(horizontal=True):
                dpg.add_input_text(
                    hint="Search objects...",
                    tag="input_filter_scene_objects",
                    callback=self._on_filter_scene_objects_changed,
                    width=270
                )
                dpg.add_button(
                    label="Clear",
                    tag="btn_clear_filter_scene_objects",
                    width=60,
                    callback=self._clear_filter_scene_objects
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Expand All", tag="btn_expand_all_tree", width=105, callback=self._expand_all_tree_nodes)
                dpg.add_button(label="Collapse All", tag="btn_collapse_all_tree", width=105, callback=self._collapse_all_tree_nodes)
                dpg.add_button(label="Deselect", tag="btn_tree_deselect", width=105, callback=self.deselect_object)
            with dpg.child_window(tag="container_scene_objects_tree", height=220, border=True):
                pass

        dpg.add_spacer(height=6)
        dpg.add_separator()

    def _setup_ui_selected_object_properties(self) -> None:
        """Build the Selected Object Properties inspector and dynamic operator panel."""
        with dpg.collapsing_header(label="Selected Object Properties", default_open=True, tag="header_object_properties"):
            with dpg.group(horizontal=True):
                dpg.add_text("Selected:", color=(180, 200, 220, 255))
                dpg.add_text("(None - Click object in 3D view)", tag="prop_obj_name", color=(140, 150, 170, 255), wrap=260)

            with dpg.group(tag="group_selected_details", show=False):
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    dpg.add_text("Type:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_type", color=(255, 200, 80, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Parent:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_parent", color=(200, 200, 200, 255))
                    dpg.add_button(label="Select", tag="btn_select_parent", show=False, callback=self._on_select_parent_clicked)
                with dpg.group(horizontal=True):
                    dpg.add_text("Dimensions:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_dim", color=(120, 255, 180, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Center Pos:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_pos", color=(255, 220, 140, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Bounding Box:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_bbox", color=(180, 220, 255, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Color (RGBA):", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_color", color=(220, 220, 220, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Mesh:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_tris", color=(200, 200, 200, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Visibility:", color=(150, 160, 180, 255))
                    dpg.add_checkbox(label="Visible", tag="prop_obj_visible", default_value=True, callback=self._on_prop_visible_changed)

                dpg.add_text("User Data / Metadata:", color=(150, 160, 180, 255))
                dpg.add_text("", tag="prop_obj_userdata", wrap=360, color=(240, 240, 160, 255))

                with dpg.collapsing_header(label="Quick Tweak Zone", tag="group_zone_quick_edit", default_open=True, show=False):
                    dpg.add_slider_float(label="U", tag="prop_slider_u", min_value=0.0, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=0)
                    dpg.add_slider_float(label="V", tag="prop_slider_v", min_value=0.0, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=1)
                    dpg.add_slider_float(label="Width", tag="prop_slider_w", min_value=0.01, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=2)
                    dpg.add_slider_float(label="Height", tag="prop_slider_h", min_value=0.01, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=3)

                with dpg.collapsing_header(label="Properties & Operators", tag="header_dynamic_properties", default_open=True):
                    with dpg.group(tag="group_dynamic_properties"):
                        dpg.add_text("(No object selected)", color=(140, 150, 170, 255))

                dpg.add_spacer(height=4)
                dpg.add_button(label="Deselect Object", width=-1, callback=self.deselect_object)

        dpg.add_spacer(height=6)
        dpg.add_separator()

    def _setup_ui_cad_tools(self) -> None:
        """Build CAD Tools, 3D Transform Gizmo, Grid & Snapping, and Caliper sections."""
        with dpg.collapsing_header(label="🛠  CAD Tools & 3D Transform Gizmo", default_open=True, tag="header_cad_tools"):
            dpg.add_text("Active Tool:", color=(180, 200, 220, 255))
            with dpg.group(horizontal=True):
                dpg.add_button(label="Select (Q)", width=105, callback=self._on_tool_mode_button, user_data="select")
                dpg.add_button(label="Move (W)", width=105, callback=self._on_tool_mode_button, user_data="translate")
                dpg.add_button(label="Rotate (E)", width=105, callback=self._on_tool_mode_button, user_data="rotate")
            with dpg.group(horizontal=True):
                dpg.add_button(label="Scale (R)", width=105, callback=self._on_tool_mode_button, user_data="scale")
                dpg.add_button(label="Measure (M)", width=105, callback=self._on_tool_mode_button, user_data="measure")
                dpg.add_button(label="Pivot (P)", width=105, callback=self._on_tool_mode_button, user_data="pivot")

            with dpg.group(horizontal=True):
                dpg.add_text("Gizmo Space:", color=(180, 200, 220, 255))
                dpg.add_combo(
                    items=["WORLD", "LOCAL"],
                    tag="combo_gizmo_space",
                    default_value="LOCAL" if getattr(self.renderer.gizmo, "space", GizmoSpace.WORLD) == GizmoSpace.LOCAL else "WORLD",
                    width=90,
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "space", GizmoSpace.WORLD if v == "WORLD" else GizmoSpace.LOCAL),
                        self._save_editor_setting("gizmo_space", str(v)),
                    ),
                )
                dpg.add_checkbox(
                    label="Snap",
                    tag="chk_gizmo_snap",
                    default_value=bool(getattr(self.renderer.gizmo, "snap_enabled", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "snap_enabled", bool(v)),
                        self._save_editor_setting("gizmo_snap_enabled", bool(v)),
                    ),
                )

            with dpg.group(horizontal=True):
                dpg.add_text("Snap Step:", color=(180, 200, 220, 255))
                dpg.add_drag_float(
                    tag="drag_snap_translate",
                    default_value=float(getattr(self.renderer.gizmo, "snap_step_translate", 5.0)),
                    min_value=0.1,
                    max_value=100.0,
                    speed=0.1,
                    format="%.1f mm",
                    width=95,
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "snap_step_translate", float(v)),
                        setattr(self.renderer.grid, "grid_step", float(v)),
                        self._save_editor_setting("gizmo_snap_step_translate", round(float(v), 4)),
                    ),
                )
                dpg.add_drag_float(
                    tag="drag_snap_rotate",
                    default_value=float(getattr(self.renderer.gizmo, "snap_step_rotate_deg", 15.0)),
                    min_value=1.0,
                    max_value=90.0,
                    format="%.1f deg",
                    width=90,
                    callback=lambda s, v: (
                        setattr(self.renderer.gizmo, "snap_step_rotate_deg", float(v)),
                        self._save_editor_setting("gizmo_snap_step_rotate_deg", round(float(v), 4)),
                    ),
                )

        # Multi-Plane Grid & Snapping
        with dpg.collapsing_header(label="📐  Multi-Plane Grid & Snapping", tag="header_grid_snapping", default_open=False):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Show Grid",
                    tag="chk_show_grid",
                    default_value=bool(getattr(self.renderer, "show_grid", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_grid", bool(v)),
                        setattr(self.renderer.grid, "visible", bool(v)),
                        dpg.set_value("chk_show_grid_display", bool(v)) if dpg.does_item_exist("chk_show_grid_display") else None,
                        self._save_editor_setting("show_grid", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Snap to Grid",
                    tag="chk_snap_to_grid",
                    default_value=bool(getattr(self.renderer.grid, "snap_enabled", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer.grid, "snap_enabled", bool(v)),
                        self._save_editor_setting("grid_snap_enabled", bool(v)),
                    ),
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Grid Plane:", color=(180, 200, 220, 255))
                dpg.add_combo(
                    items=["XY (Ground)", "XZ (Front)", "YZ (Side)"],
                    tag="combo_grid_plane",
                    default_value=str(self._editor_settings.get("grid_plane", "XY (Ground)")),
                    width=150,
                    callback=self._on_grid_plane_changed,
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Elevation:", color=(180, 200, 220, 255))
                dpg.add_drag_float(
                    tag="drag_grid_elevation",
                    default_value=float(getattr(self.renderer.grid, "elevation", 0.0)),
                    min_value=-500.0,
                    max_value=500.0,
                    format="%.1f mm",
                    width=120,
                    callback=lambda s, v: (
                        setattr(self.renderer.grid, "elevation", float(v)),
                        self._save_editor_setting("grid_elevation", round(float(v), 4)),
                        self.renderer.mark_dirty(False),
                    ),
                )

        # Caliper & Dimensions
        with dpg.collapsing_header(label="📏  Caliper & Dimensions", tag="header_measurements", default_open=False):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Vertex Snapping",
                    tag="chk_measure_snap",
                    default_value=bool(getattr(self.renderer.measure_tool, "snap_to_vertices", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer.measure_tool, "snap_to_vertices", bool(v)),
                        self._save_editor_setting("measure_snap_to_vertices", bool(v)),
                    ),
                )
                dpg.add_checkbox(
                    label="Show Bounding Box Dim",
                    tag="chk_measure_bbox",
                    default_value=bool(getattr(self.renderer.measure_tool, "show_bounding_box_dims", False)),
                    callback=lambda s, v: (
                        setattr(self.renderer.measure_tool, "show_bounding_box_dims", bool(v)),
                        self._save_editor_setting("measure_show_bbox_dims", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Clear Measurements", width=160, callback=self._on_clear_measurements_clicked)

        dpg.add_spacer(height=6)
        dpg.add_separator()

    def _setup_ui_remesh_panel(self) -> None:
        """Build optional PyVista Mesh Decimation & Remesh panel."""
        if not is_remesh_installed():
            return
        with dpg.collapsing_header(label="⚡  Mesh Decimation & Remesh (PyVista)", tag="header_remesh_tool", default_open=False):
            dpg.add_text("Polygon reduction for selected mesh:", color=(180, 200, 220, 255), wrap=340)
            with dpg.group(horizontal=True):
                dpg.add_text("Reduction:")
                dpg.add_slider_float(
                    tag="slider_remesh_reduction",
                    default_value=0.5,
                    min_value=0.05,
                    max_value=0.95,
                    format="%.0f%%",
                    width=160,
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Method:")
                dpg.add_combo(
                    items=["Decimate Pro", "Quadric Decimation"],
                    default_value="Decimate Pro",
                    tag="combo_remesh_method",
                    width=160,
                )
            dpg.add_button(
                label="Decimate Selected Mesh",
                width=260,
                callback=self._on_decimate_selected_mesh_clicked,
            )
            dpg.add_text("", tag="text_remesh_status", wrap=340, color=(120, 230, 150, 255))
        dpg.add_spacer(height=6)
        dpg.add_separator()

    def _setup_ui_rigging_panel(self) -> None:
        """Build Rigging & Skeleton controls and Auto-Rig Guide Pin pipeline."""
        with dpg.collapsing_header(label="🦴  Rigging & Skeleton", tag="header_rigging_skeleton", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Show Skeleton Gizmos",
                    tag="chk_show_skeleton_gizmos",
                    default_value=bool(getattr(self.renderer, "show_skeleton_gizmos", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_skeleton_gizmos", bool(v)),
                        self._save_editor_setting("show_skeleton_gizmos", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Show Bone Axes (RGB)",
                    tag="chk_show_bone_axes",
                    default_value=bool(getattr(self.renderer, "show_bone_axes", False)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_bone_axes", bool(v)),
                        self._save_editor_setting("show_bone_axes", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
            with dpg.tooltip("chk_show_bone_axes"):
                dpg.add_text("Show local Red (+X hinge), Green (+Y dorsal), Blue (+Z shaft) axes on all visible bones.\nSelected bone always displays its local RGB axes.")

            with dpg.group(horizontal=True):
                dpg.add_text("Nearby Bones:", color=(200, 200, 200, 255))
                dpg.add_slider_float(
                    tag="sld_bone_max_distance",
                    default_value=float(getattr(self.renderer, "bone_max_distance", 0.0)),
                    min_value=0.0,
                    max_value=500.0,
                    clamped=False,
                    format="%.0f mm",
                    width=195,
                    callback=lambda s, v: (
                        self.renderer.set_bone_max_distance(float(v)),
                        self._save_editor_setting("bone_max_distance", round(max(0.0, float(v)), 4)),
                    ),
                )
                with dpg.tooltip("sld_bone_max_distance"):
                    dpg.add_text("Hide bone gizmos farther than this distance from the camera.\n0 = show all bones. Ctrl+Click slider to enter a custom value.")
                dpg.add_button(
                    label="All",
                    width=34,
                    callback=lambda: (
                        dpg.set_value("sld_bone_max_distance", 0.0) if dpg.does_item_exist("sld_bone_max_distance") else None,
                        self.renderer.set_bone_max_distance(0.0),
                        self._save_editor_setting("bone_max_distance", 0.0),
                    )
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Rig Edit Mode (Freeze Mesh)",
                    tag="chk_rig_edit_mode",
                    default_value=bool(getattr(self.renderer, "rig_edit_mode", False)),
                    callback=self._on_rig_edit_mode_toggled,
                )
            with dpg.tooltip("chk_rig_edit_mode"):
                dpg.add_text("Move/rotate/resize bones without deforming the mesh.\nWhen turned off, rebinds the skeleton to the current mesh shape.")

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Live Mirror L<>R",
                    tag="chk_rig_mirror_x",
                    default_value=bool(getattr(self.renderer, "rig_mirror_x", False)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "rig_mirror_x", bool(v)),
                        self._save_editor_setting("rig_mirror_x", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Recompute Weights on Exit",
                    tag="chk_rig_recompute_weights",
                    default_value=bool(self._editor_settings.get("rig_recompute_weights_on_exit", False)),
                    callback=lambda s, v: self._save_editor_setting("rig_recompute_weights_on_exit", bool(v)),
                )
            with dpg.tooltip("chk_rig_recompute_weights"):
                dpg.add_text("Also recompute geodesic vertex weights when exiting Rig Edit Mode.\nLeave off to keep existing/FBX weights while updating the bind pose.")

            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Mirror Bone L<>R",
                    width=172,
                    callback=lambda: self._on_rig_mirror_clicked(recursive=False),
                )
                dpg.add_button(
                    label="Mirror Branch L<>R",
                    width=172,
                    callback=lambda: self._on_rig_mirror_clicked(recursive=True),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Align Branch Hinges",
                    width=172,
                    callback=lambda: self._on_rig_align_hinges_clicked(),
                )
                dpg.add_button(
                    label="Recompute Weights",
                    width=172,
                    callback=lambda: self._on_rig_recompute_weights_clicked(),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Reset Rig Pose",
                    width=352,
                    callback=lambda: self._on_rig_reset_pose_clicked(),
                )
            dpg.add_text(
                "Select a bone to mirror a single bone or whole branch.",
                tag="text_rig_status",
                color=(170, 200, 225, 255),
                wrap=345,
            )
            dpg.add_spacer(height=4)
            dpg.add_separator()
            dpg.add_text("Auto-Rig Pipeline (Guide Pins):", color=(235, 175, 255, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Weights:", color=(200, 200, 200, 255))
                dpg.add_combo(
                    items=["Geodesic Voxel", "Bone Heat", "Geodesic Surface", "Distance"],
                    default_value="Geodesic Voxel",
                    tag="combo_autorig_weight_method",
                    width=170,
                )
                dpg.add_checkbox(
                    label="5 Fingers",
                    tag="chk_autorig_include_fingers",
                    default_value=True,
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="1. Auto Guides",
                    width=114,
                    callback=lambda: self._on_autorig_detect_guides_clicked(),
                )
                dpg.add_button(
                    label="2. Build & Skin",
                    width=116,
                    callback=lambda: self._on_autorig_build_clicked(),
                )
                dpg.add_button(
                    label="Aim Pin",
                    width=60,
                    callback=lambda: self._on_autorig_aim_place_toggled(),
                )
                dpg.add_button(
                    label="Clear",
                    width=46,
                    callback=lambda: self._on_autorig_clear_guides_clicked(),
                )
            dpg.add_text(
                "Tip: Drag (W) or Shift+Click any joint on mesh to center pin inside volume.",
                tag="text_autorig_status",
                color=(205, 175, 225, 255),
                wrap=345,
            )
        dpg.add_spacer(height=4)
        dpg.add_separator()

    def _setup_ui_camera_and_display(self) -> None:
        """Build Flying Camera & Viewport Display options."""
        dpg.add_text("Flying Camera & Display:", color=(220, 220, 220, 255))

        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Reset Camera",
                width=175,
                callback=self.reset_camera_callback
            )
            dpg.add_combo(
                items=["Shaded + Wireframe", "Shaded", "Wireframe", "Skinning Heatmap"],
                default_value=getattr(self.renderer, "render_mode", "Shaded + Wireframe"),
                tag="combo_render_mode",
                width=175,
                callback=self.render_mode_callback
            )

        with dpg.group(horizontal=True):
            dpg.add_checkbox(
                label="Grid",
                tag="chk_show_grid_display",
                default_value=bool(getattr(self.renderer, "show_grid", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "show_grid", bool(v)),
                    setattr(self.renderer.grid, "visible", bool(v)),
                    dpg.set_value("chk_show_grid", bool(v)) if dpg.does_item_exist("chk_show_grid") else None,
                    self._save_editor_setting("show_grid", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )
            dpg.add_checkbox(
                label="Axes",
                tag="chk_show_axes",
                default_value=bool(getattr(self.renderer, "show_axes", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "show_axes", bool(v)),
                    self._save_editor_setting("show_axes", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )
            dpg.add_checkbox(
                label="Bounding Box",
                tag="chk_show_bbox",
                default_value=bool(getattr(self.renderer, "show_bbox", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "show_bbox", bool(v)),
                    self._save_editor_setting("show_bbox", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )
            dpg.add_checkbox(
                label="HUD",
                tag="chk_show_hud",
                default_value=bool(getattr(self.renderer, "show_hud", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "show_hud", bool(v)),
                    self._save_editor_setting("show_hud", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )

        with dpg.group(horizontal=True):
            dpg.add_text("Selection:", color=(200, 200, 200, 255))
            dpg.add_combo(
                items=["AABB Box", "Silhouette", "Corner Brackets", "Origin Halo", "None"],
                default_value=getattr(self.renderer, "selection_highlight_mode", "AABB Box"),
                tag="combo_selection_highlight",
                width=165,
                callback=lambda s, v: (
                    setattr(self.renderer, "selection_highlight_mode", str(v)),
                    self._save_editor_setting("selection_highlight_mode", str(v)),
                    self.renderer.mark_dirty(False),
                ),
            )
            with dpg.tooltip("combo_selection_highlight"):
                dpg.add_text(
                    "Choose how the selected object is highlighted:\n"
                    "AABB Box: full cyan bounding box\n"
                    "Silhouette: contour outline around mesh (joint halo on bones)\n"
                    "Corner Brackets: subtle 3D corner ticks\n"
                    "Origin Halo: minimal center/joint ring\n"
                    "None: no highlight wireframe"
                )
            dpg.add_checkbox(
                label="Name Tag",
                tag="chk_show_selection_badge",
                default_value=bool(getattr(self.renderer, "show_selection_badge", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "show_selection_badge", bool(v)),
                    self._save_editor_setting("show_selection_badge", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )

        with dpg.group(horizontal=True):
            dpg.add_checkbox(
                label="OpenGL Z-Buffer",
                tag="chk_use_opengl",
                default_value=bool(self.renderer.use_opengl),
                callback=lambda s, v: (
                    self.renderer.set_use_opengl(bool(v)),
                    self._save_editor_setting("use_opengl", bool(v)),
                ),
            )
            dpg.add_checkbox(
                label="Cull Backfaces",
                tag="chk_backface_culling",
                default_value=bool(getattr(self.renderer, "backface_culling", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "backface_culling", bool(v)),
                    self._save_editor_setting("backface_culling", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )

        with dpg.group(horizontal=True):
            dpg.add_checkbox(
                label="Invert Mouse X",
                tag="chk_invert_x",
                default_value=bool(getattr(self.renderer, "invert_x", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "invert_x", bool(v)),
                    self._save_editor_setting("invert_x", bool(v)),
                ),
            )
            dpg.add_checkbox(
                label="Invert Mouse Y",
                tag="chk_invert_y",
                default_value=bool(getattr(self.renderer, "invert_y", True)),
                callback=lambda s, v: (
                    setattr(self.renderer, "invert_y", bool(v)),
                    self._save_editor_setting("invert_y", bool(v)),
                ),
            )

        dpg.add_checkbox(
            label="Orbit Selected Object Center",
            tag="chk_orbit_selected_object",
            default_value=bool(getattr(self.renderer, "orbit_selected_object", True)),
            callback=lambda s, v: (
                self.renderer.set_orbit_selected_object(bool(v)),
                self._save_editor_setting("orbit_selected_object", bool(v)),
            ),
        )

        dpg.add_text("Orbit Pivot: Auto (Object / Target)", tag="text_orbit_pivot_status", color=(170, 185, 205, 255))
        with dpg.group(horizontal=True):
            dpg.add_button(label="Pick Pivot (P)", width=158, callback=self._on_tool_mode_button, user_data="pivot")
            dpg.add_button(label="Reset Pivot", width=158, callback=lambda: self.renderer.clear_custom_orbit_pivot())

        with dpg.group(horizontal=True):
            dpg.add_text("Nav Speed:", color=(200, 200, 200, 255))
            dpg.add_slider_float(
                tag="slider_camera_speed_coef",
                default_value=float(getattr(self.renderer.camera, "speed_coef", 1.0)),
                min_value=0.1,
                max_value=5.0,
                format="%.2fx",
                width=240,
                callback=lambda s, v: (
                    setattr(self.renderer.camera, "speed_coef", float(v)),
                    self._save_editor_setting("camera_speed_coef", round(float(v), 4)),
                    self.renderer.mark_dirty(False),
                ),
            )
        dpg.add_separator()

    def _setup_ui_editor_settings(self) -> None:
        """Build Editor Settings Persistence (Workspace & Global Defaults) panel."""
        with dpg.collapsing_header(label="⚙  Editor Settings (Workspace / Global)", tag="header_editor_settings", default_open=False):
            with dpg.group(horizontal=True):
                dpg.add_text("Save Changes To:", color=(180, 200, 220, 255))
                dpg.add_combo(
                    items=["Workspace (This Folder)", "Global (All Workspaces)"],
                    tag="combo_settings_scope",
                    default_value="Workspace (This Folder)",
                    width=220,
                    callback=self._on_settings_scope_changed,
                )
            with dpg.tooltip("combo_settings_scope"):
                dpg.add_text(
                    "Workspace (This Folder): changes auto-save to <workspace>/.cad/settings.json.\n"
                    "Global (All Workspaces): changes save to your user config so they become the default across all workspaces."
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Save Current as Global",
                    width=172,
                    callback=lambda: self._on_save_all_as_global_clicked(),
                )
                dpg.add_button(
                    label="Reset Workspace",
                    width=172,
                    callback=lambda: self._on_reset_workspace_settings_clicked(),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Reset Global Defaults",
                    width=352,
                    callback=lambda: self._on_reset_global_settings_clicked(),
                )
            dpg.add_text(
                f"Workspace: {self.get_workspace_settings_file()}\nGlobal: {self.get_global_settings_file()}",
                tag="text_settings_paths",
                color=(150, 170, 195, 255),
                wrap=345,
            )
            dpg.add_text(
                "Settings auto-save when modified.",
                tag="text_settings_status",
                color=(140, 220, 175, 255),
                wrap=345,
            )
        dpg.add_separator()

    def _setup_ui_scratchpad(self) -> None:
        """Build Scratchpad / 3D Polyline Annotations panel."""
        with dpg.collapsing_header(label="✏  Scratchpad / Annotations", tag="header_scratchpad", default_open=True):
            dpg.add_text("Ctrl+Left Drag: draw 3D polylines | Ctrl+Right Drag: erase individual strokes.", color=(170, 190, 215, 255), wrap=340)
            with dpg.group(horizontal=True):
                dpg.add_text("Strokes: 0", tag="text_scratchpad_count", color=(255, 220, 100, 255))
                dpg.add_button(label="Clear All", callback=self._on_clear_scratchpad_clicked)
                dpg.add_button(label="Undo (Ctrl+Z)", callback=self._on_undo_scratchpad_clicked)

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Eraser Mode",
                    tag="chk_scratchpad_eraser",
                    default_value=False,
                    callback=lambda s, v: (
                        self.renderer.scratchpad.set_eraser_mode(bool(v)),
                        self.renderer.mark_dirty(False),
                    )
                )
                dpg.add_text("Radius:", color=(180, 200, 220, 255))
                dpg.add_slider_float(
                    tag="sld_scratchpad_eraser_size",
                    default_value=float(getattr(self.renderer.scratchpad, "eraser_radius_px", 14.0)),
                    min_value=6.0,
                    max_value=36.0,
                    format="%.0f px",
                    width=120,
                    callback=lambda s, v: (
                        setattr(self.renderer.scratchpad, "eraser_radius_px", float(v)),
                        self._save_editor_setting("scratchpad_eraser_radius_px", round(float(v), 4)),
                        self.renderer.mark_dirty(False),
                    ),
                )

            # Color Palette & Active Swatch
            with dpg.group(horizontal=True):
                dpg.add_text("Color: Yellow", tag="text_scratchpad_color", color=(255, 215, 0, 255))
                dpg.add_text("(C to cycle, 1-7)", color=(140, 160, 185, 255))

            palette_chips = [
                ("Yel", "yellow"),
                ("Red", "red"),
                ("Grn", "green"),
                ("Blu", "blue"),
                ("Cyn", "cyan"),
                ("Pur", "purple"),
                ("Org", "orange"),
                ("Wht", "white"),
            ]
            with dpg.group(horizontal=True):
                for chip_lbl, chip_name in palette_chips:
                    dpg.add_button(
                        label=chip_lbl,
                        width=38,
                        user_data=chip_name,
                        callback=lambda s, a, u, name=chip_name: self._on_scratchpad_color_selected(u if u is not None else name)
                    )

            with dpg.group(horizontal=True):
                dpg.add_color_edit(
                    default_value=[255.0, 215.0, 0.0, 255.0],
                    tag="picker_scratchpad_color",
                    no_inputs=True,
                    no_label=True,
                    no_alpha=True,
                    width=40,
                    callback=self._on_scratchpad_color_picker_changed
                )
                dpg.add_button(label="Recolor Last Stroke", callback=self._on_recolor_last_stroke_clicked)

            with dpg.group(horizontal=True):
                dpg.add_button(label="Sweep to Solid", width=160, callback=self._on_sweep_stroke_to_solid)
                dpg.add_button(label="Stroke to Polyline", width=160, callback=self._on_stroke_to_polyline)
            dpg.add_checkbox(
                label="Show Drawings",
                tag="chk_show_drawings",
                default_value=bool(getattr(self.renderer.scratchpad, "is_enabled", True)),
                callback=lambda s, v: (
                    setattr(self.renderer.scratchpad, "is_enabled", bool(v)),
                    self._save_editor_setting("show_drawings", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )
        dpg.add_separator()

    def _setup_ui_printability(self) -> None:
        """Build 3D Printability Diagnostics & Auto-Orientation panel."""
        with dpg.collapsing_header(label="🖨  3D Printability & Auto-Orientation", tag="header_printability_ui", default_open=True):
            printer_items = [spec.name for spec in PRINTER_PRESETS.values()]
            default_printer = printer_items[0] if printer_items else "[NONE]"
            try:
                from cad.core.config import get_printer_bed
                saved_bed = self._editor_settings.get("printer_bed")
                cfg_bed = saved_bed or get_printer_bed(config_dir=self._config_dir, config_file=self._config_file)
                resolved_bed = PrinterBedSpec.from_name_or_dimensions(cfg_bed)
                if resolved_bed.name not in printer_items:
                    printer_items.append(resolved_bed.name)
                default_printer = resolved_bed.name
            except Exception:
                pass
            if not printer_items:
                printer_items = ["[NONE]"]
            with dpg.group(horizontal=True):
                dpg.add_text("Printer Bed:")
                dpg.add_combo(
                    items=printer_items,
                    default_value=default_printer,
                    width=220,
                    tag="combo_printer_bed",
                    callback=lambda s, v: self._save_editor_setting("printer_bed", str(v)),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Print Check", tag="btn_print_check", width=175, callback=self.run_printability_check)
                dpg.add_button(label="Auto-Orient", tag="btn_auto_orient", width=175, callback=self.run_auto_orient)
            with dpg.group(tag="group_print_check_loading", horizontal=True, show=False):
                dpg.add_loading_indicator(
                    tag="spinner_print_check",
                    circle_count=7,
                    radius=1.3,
                    speed=1.6,
                    color=(255, 210, 100, 255),
                    secondary_color=(120, 95, 45, 160),
                )
                dpg.add_text("Analyzing printability...", tag="text_print_check_status", color=(255, 210, 100, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Watertight: ")
                dpg.add_text("-", tag="text_print_watertight", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Manifold: ")
                dpg.add_text("-", tag="text_print_manifold", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Floating Objects: ")
                dpg.add_text("-", tag="text_print_floating", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Bed Fit: ")
                dpg.add_text("-", tag="text_print_bed_fit", color=(180, 180, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Overhang Area: ")
                dpg.add_text("-", tag="text_print_overhang", color=(255, 200, 100, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Support Vol: ")
                dpg.add_text("-", tag="text_print_support_vol", color=(255, 180, 120, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Bed Contact: ")
                dpg.add_text("-", tag="text_print_contact", color=(120, 230, 150, 255))
        dpg.add_separator()

    def _setup_ui_live_slicing(self) -> None:
        """Build Live Slicing & Cavity Inspector panel."""
        with dpg.collapsing_header(label="🔪  Live Slicing & Cavity Inspector", tag="header_live_slicing_ui", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(label="Enable Cross-Section", tag="chk_slice_enable", default_value=False, callback=self._on_live_slicing_toggled)
                dpg.add_checkbox(label="Flip Direction", tag="chk_slice_flip", default_value=False, callback=self._on_slice_flip_toggled)
                dpg.add_checkbox(label="Cap Cut", tag="chk_slice_cap", default_value=True, callback=self._on_slice_cap_toggled)
            with dpg.group(horizontal=True):
                dpg.add_text("Slice Axis:")
                dpg.add_combo(
                    items=[
                        "Z (Horizontal / Layers)",
                        "X (Side / Sagittal)",
                        "Y (Front / Coronal)",
                        "Camera Forward (Live)",
                        "Camera Forward (Fixed)",
                    ],
                    default_value="Z (Horizontal / Layers)",
                    width=235,
                    tag="combo_slice_axis",
                    callback=self._on_slice_axis_changed
                )
            dpg.add_slider_float(
                label="Position (mm)",
                tag="slider_slice_pos",
                default_value=0.0,
                min_value=-100.0,
                max_value=100.0,
                format="%.2f mm",
                width=355,
                callback=self._on_slice_pos_changed
            )
            with dpg.group(horizontal=True):
                dpg.add_button(label="◀ Prev", width=75, callback=lambda: self._on_slice_step_clicked(-1))
                dpg.add_input_float(tag="input_slice_step", default_value=0.2, step=0.04, width=175, format="Step: %.2f mm")
                dpg.add_button(label="Next ▶", width=75, callback=lambda: self._on_slice_step_clicked(1))
            with dpg.group(horizontal=True):
                dpg.add_button(label="🔍 Analyze Layer", width=175, callback=self._on_analyze_layer_clicked)
                dpg.add_button(label="Solidify", width=175, callback=self._on_slice_fill_cavity_clicked)
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset Plane", width=175, callback=self._on_slice_reset_clicked)
                dpg.add_button(label="Export Slice SVG", width=175, callback=self._on_slice_export_svg_clicked)
            with dpg.group(horizontal=True):
                dpg.add_text("Contour Status: ")
                dpg.add_text("Ready", tag="text_slice_status", color=(180, 255, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Layer Voids: ")
                dpg.add_text("-", tag="text_slice_details", color=(255, 220, 100, 255))
        dpg.add_separator()

    def _setup_ui_stats_and_status(self) -> None:
        """Build Model Statistics, Active Capabilities, and Status footer."""
        dpg.add_text("Model Statistics:", color=(100, 200, 255, 255))
        with dpg.group(horizontal=True):
            dpg.add_text("Dimensions: ")
            dpg.add_text("", tag="text_dim", color=(255, 220, 100, 255))
        with dpg.group(horizontal=True):
            dpg.add_text("Volume: ")
            dpg.add_text("", tag="text_vol", color=(180, 255, 180, 255))
        with dpg.group(horizontal=True):
            dpg.add_text("Surface Area: ")
            dpg.add_text("", tag="text_area", color=(180, 255, 180, 255))
        with dpg.group(horizontal=True):
            dpg.add_text("Triangles: ")
            dpg.add_text("", tag="text_tris", color=(220, 220, 220, 255))

        installed_caps = get_installed_capabilities()
        if installed_caps:
            dpg.add_separator()
            with dpg.collapsing_header(label="🔌  Active Capabilities", tag="header_active_capabilities", default_open=False):
                for cap_name, cap_info in installed_caps.items():
                    if cap_name == "blender":
                        b_info = cap_info.get("backend") or "available"
                        dpg.add_text(f"  ✔ Blender (.blend) - {b_info}", color=(120, 230, 150, 255))
                    elif cap_name == "remesh":
                        ver = f" (v{cap_info['version']})" if cap_info.get("version") else ""
                        dpg.add_text(f"  ✔ Remesher - PyVista{ver}", color=(120, 230, 150, 255))

        dpg.add_separator()
        dpg.add_text("Status:", color=(150, 160, 180, 255))
        dpg.add_text(self.status_message, tag="text_status", wrap=360, color=(120, 230, 150, 255))

    def _setup_left_panel_splitter(self) -> None:
        """Create a draggable vertical splitter handle between the left control panel and 3D viewport."""
        dpg.add_button(
            label="",
            tag="left_panel_splitter",
            width=6,
            height=-1,
        )
        with dpg.tooltip("left_panel_splitter"):
            dpg.add_text("Drag to resize")
        with dpg.theme() as splitter_theme:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (52, 56, 66, 200))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (90, 165, 245, 240))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (115, 190, 255, 255))
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 2)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
        dpg.bind_item_theme("left_panel_splitter", splitter_theme)

    def set_left_panel_width(self, width: int) -> int:
        """Clamp and apply a new width (in pixels) to the resizable left control panel."""
        try:
            vw = int(dpg.get_viewport_client_width() or self.window_width) if getattr(self, "_gui_running", False) else int(self.window_width)
        except Exception:
            vw = int(getattr(self, "window_width", 1280))
        min_w = int(getattr(self, "_left_panel_min_width", 220))
        max_w = max(min_w + 100, int(vw * 0.65))
        clamped = int(max(min_w, min(max_w, int(width))))
        self.left_panel_width = clamped
        if getattr(self, "_gui_running", False):
            try:
                if dpg.does_item_exist("left_control_panel"):
                    dpg.configure_item("left_control_panel", width=clamped)
            except Exception:
                pass
        if getattr(self, "renderer", None) is not None:
            self.renderer.mark_dirty(reload_geometry=False)
        return clamped

    def _on_splitter_mouse_down(self, sender: Any = None, app_data: Any = None) -> None:
        try:
            if dpg.does_item_exist("left_panel_splitter") and dpg.is_item_hovered("left_panel_splitter"):
                self._is_resizing_left_panel = True
        except Exception:
            pass

    def _on_splitter_mouse_move(self, sender: Any = None, app_data: Any = None) -> None:
        if not getattr(self, "_is_resizing_left_panel", False):
            return
        try:
            if not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
                self._is_resizing_left_panel = False
                return
            mx = float(dpg.get_mouse_pos(local=False)[0])
            # Account for main window left padding (~8px) so panel edge tracks cursor accurately
            self.set_left_panel_width(int(round(mx - 8.0)))
        except Exception:
            self._is_resizing_left_panel = False

    def _on_splitter_mouse_up(self, sender: Any = None, app_data: Any = None) -> None:
        self._is_resizing_left_panel = False

    def _setup_viewport_panel(self) -> None:
        """Build the right-hand 3D viewport container and drawlist."""
        with dpg.child_window(
            tag="viewport_container",
            width=-1,
            height=-1,
            border=True,
            no_scrollbar=True,
            no_scroll_with_mouse=True
        ):
            self.renderer.setup_drawlist("viewport_container")

    def _setup_viewport_theme(self) -> None:
        """Apply zero-padding theme to viewport container for a flush 3D canvas."""
        with dpg.theme() as viewport_theme:
            with dpg.theme_component(dpg.mvChildWindow):
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0)
        dpg.bind_item_theme("viewport_container", viewport_theme)

    def _setup_bridge_loading_popup(self) -> None:
        """Create a centered floating loading popup shown when CollabBridge switches, reloads, or pushes scene updates."""
        with dpg.window(
            tag="win_bridge_loading_popup",
            label="Bridge Loading",
            no_title_bar=True,
            no_resize=True,
            no_move=True,
            no_collapse=True,
            no_scrollbar=True,
            autosize=True,
            min_size=(380, 96),
            show=False,
        ):
            with dpg.group(horizontal=True):
                dpg.add_loading_indicator(
                    tag="spinner_bridge_loading",
                    circle_count=7,
                    radius=1.8,
                    speed=1.6,
                    color=(100, 210, 255, 255),
                    secondary_color=(50, 95, 130, 180),
                )
                dpg.add_text("Bridge: Updating scene...", tag="text_bridge_loading_title", color=(100, 210, 255, 255))
            dpg.add_spacer(height=4)
            dpg.add_progress_bar(
                tag="progress_bridge_loading",
                default_value=0.0,
                overlay="Building geometry...",
                width=-1,
            )
            dpg.add_spacer(height=2)
            dpg.add_text("Elapsed: 0.0s", tag="text_bridge_loading_elapsed", color=(180, 195, 215, 255))

    def begin_bridge_loading(self, title: str, stage: str = "Building geometry...") -> None:
        """Show the centered bridge loading popup and pump one frame so it appears immediately."""
        self._bridge_loading_active = True
        self._bridge_loading_title = str(title)
        self._bridge_loading_start_time = time.perf_counter()
        self.update_bridge_loading(progress=None, stage=stage, pump_frame=True)

    def update_bridge_loading(
        self,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        pump_frame: bool = True,
    ) -> None:
        """Update the bridge loading popup progress/stage and optionally render a DPG frame."""
        if not getattr(self, "_gui_running", False):
            return
        try:
            elapsed_s = max(0.0, time.perf_counter() - getattr(self, "_bridge_loading_start_time", time.perf_counter()))
            elapsed_txt = f"{elapsed_s:.1f}s"
            stage_txt = str(stage).strip() if stage else "Building geometry..."
            if progress is None:
                bar_val = 0.15 + 0.70 * 0.5 * (1.0 - math.cos(elapsed_s * 3.0))
                overlay_txt = stage_txt
            else:
                bar_val = float(max(0.0, min(1.0, progress)))
                overlay_txt = f"{int(round(bar_val * 100))}%  {stage_txt}"

            if dpg.does_item_exist("win_bridge_loading_popup"):
                try:
                    vw = int(dpg.get_viewport_client_width() or self.window_width)
                    vh = int(dpg.get_viewport_client_height() or self.window_height)
                    left_w = int(getattr(self, "left_panel_width", 380)) + 12
                    cur_w = int(dpg.get_item_width("win_bridge_loading_popup") or 0)
                    cur_h = int(dpg.get_item_height("win_bridge_loading_popup") or 0)
                    box_w = cur_w if cur_w >= 200 else 380
                    box_h = cur_h if cur_h >= 60 else 112
                    px = max(left_w + 16, left_w + (vw - left_w - box_w) // 2)
                    py = max(24, (vh - box_h) // 2)
                    dpg.configure_item("win_bridge_loading_popup", pos=(px, py), show=True)
                except Exception:
                    dpg.configure_item("win_bridge_loading_popup", show=True)
            if dpg.does_item_exist("text_bridge_loading_title"):
                dpg.set_value("text_bridge_loading_title", f"Bridge: {self._bridge_loading_title}")
            if dpg.does_item_exist("progress_bridge_loading"):
                dpg.set_value("progress_bridge_loading", bar_val)
                dpg.configure_item("progress_bridge_loading", overlay=overlay_txt)
            if dpg.does_item_exist("text_bridge_loading_elapsed"):
                dpg.set_value("text_bridge_loading_elapsed", f"Elapsed: {elapsed_txt}")
            if pump_frame:
                dpg.render_dearpygui_frame()
        except Exception:
            pass

    def end_bridge_loading(self) -> None:
        """Hide the centered bridge loading popup."""
        self._bridge_loading_active = False
        if not getattr(self, "_gui_running", False):
            return
        try:
            if dpg.does_item_exist("win_bridge_loading_popup"):
                dpg.configure_item("win_bridge_loading_popup", show=False)
        except Exception:
            pass

    def bridge_loading_scope(self, title: str, stage: str = "Building geometry..."):
        """Context manager showing the bridge loading popup and binding real scene progress updates."""
        from contextlib import contextmanager
        from cad.scene.base import bind_scene_progress_callback

        @contextmanager
        def _ctx():
            self.begin_bridge_loading(title=title, stage=stage)
            try:
                with bind_scene_progress_callback(
                    lambda p, s: self.update_bridge_loading(progress=p, stage=s, pump_frame=True)
                ):
                    yield
            finally:
                self.end_bridge_loading()

        return _ctx()

    def _setup_input_handlers(self) -> None:
        """Register global mouse wheel, keyboard shortcuts, and viewport resize handlers."""
        with dpg.handler_registry():
            dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Left, callback=self._on_splitter_mouse_down)
            dpg.add_mouse_move_handler(callback=self._on_splitter_mouse_move)
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Left, callback=self._on_splitter_mouse_up)
            dpg.add_mouse_wheel_handler(callback=lambda s, a: self.renderer.on_mouse_wheel(a))
            dpg.add_key_press_handler(key=dpg.mvKey_F5, callback=lambda: self.reload_active_scene(force_file_reload=True, reset_camera=False, async_load=True))
            dpg.add_key_press_handler(key=dpg.mvKey_Z, callback=self._on_key_z_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Y, callback=self._on_key_y_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Escape, callback=self._on_key_escape_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Delete, callback=self._on_key_escape_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Back, callback=self._on_key_escape_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_W, callback=self._on_key_w_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_E, callback=self._on_key_e_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_R, callback=self._on_key_r_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Q, callback=self._on_key_q_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_M, callback=self._on_key_m_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_P, callback=self._on_key_p_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_G, callback=self._on_key_g_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_C, callback=self._on_key_c_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_1, callback=lambda: self._on_key_digit_pressed(1))
            dpg.add_key_press_handler(key=dpg.mvKey_2, callback=lambda: self._on_key_digit_pressed(2))
            dpg.add_key_press_handler(key=dpg.mvKey_3, callback=lambda: self._on_key_digit_pressed(3))
            dpg.add_key_press_handler(key=dpg.mvKey_4, callback=lambda: self._on_key_digit_pressed(4))
            dpg.add_key_press_handler(key=dpg.mvKey_5, callback=lambda: self._on_key_digit_pressed(5))
            dpg.add_key_press_handler(key=dpg.mvKey_6, callback=lambda: self._on_key_digit_pressed(6))
            dpg.add_key_press_handler(key=dpg.mvKey_7, callback=lambda: self._on_key_digit_pressed(7))
            dpg.add_key_press_handler(key=dpg.mvKey_8, callback=lambda: self._on_key_digit_pressed(8))

        # Real-time smooth live window resizing callback
        dpg.set_viewport_resize_callback(self.on_viewport_resize)

    def _setup_file_dialog(self) -> None:
        """Register the native multi-format CAD file import/export dialog."""
        current_folder_str = str(Path.cwd().resolve())
        with dpg.file_dialog(
            tag="cad_file_dialog",
            label="Import / Export CAD File",
            directory_selector=False,
            show=False,
            callback=self._file_selected,
            width=700,
            height=450,
            default_path=current_folder_str,
        ):
            # All Supported Files filter (shows all supported 3D models, 2D drawings, and scene scripts)
            all_supported_exts = [".3mf", ".fbx", ".stl", ".obj", ".glb", ".gltf", ".ply", ".dxf", ".svg", ".py"]
            if is_blender_installed():
                all_supported_exts.insert(0, ".blend")
            filter_exts = ",".join(all_supported_exts)
            filter_wildcards = " ".join(f"*{e}" for e in all_supported_exts)
            dpg.add_file_extension(
                f"All Supported Files ({filter_wildcards}){{{filter_exts}}}",
                color=(120, 255, 180, 255),
            )

            # 3D Mesh & Manufacturing Models filter
            mesh_exts = [".3mf", ".fbx", ".stl", ".obj", ".glb", ".gltf", ".ply"]
            if is_blender_installed():
                mesh_exts.insert(0, ".blend")
            dpg.add_file_extension(
                f"3D Models ({' '.join(f'*{e}' for e in mesh_exts)}){{{','.join(mesh_exts)}}}",
                color=(80, 220, 255, 255),
            )

            # Individual formats with human-readable labels
            dpg.add_file_extension(".3mf", color=(255, 140, 80, 255), custom_text="[3MF] 3D Manufacturing Format (.3mf)")
            dpg.add_file_extension(".fbx", color=(180, 140, 255, 255), custom_text="[FBX] Autodesk Filmbox (.fbx)")
            dpg.add_file_extension(".stl", color=(0, 255, 120, 255), custom_text="[STL] Stereolithography (.stl)")
            dpg.add_file_extension(".obj", color=(200, 120, 255, 255), custom_text="[OBJ] Wavefront OBJ (.obj)")
            dpg.add_file_extension(".glb", color=(80, 180, 255, 255), custom_text="[GLB] GL Transmission Format Binary (.glb)")
            dpg.add_file_extension(".gltf", color=(100, 200, 255, 255), custom_text="[GLTF] GL Transmission Format JSON (.gltf)")
            dpg.add_file_extension(".ply", color=(80, 230, 220, 255), custom_text="[PLY] Polygon File Format (.ply)")
            if is_blender_installed():
                dpg.add_file_extension(".blend", color=(255, 160, 40, 255), custom_text="[BLEND] Blender Scene (.blend)")
            dpg.add_file_extension(".dxf", color=(255, 220, 80, 255), custom_text="[DXF] AutoCAD Drawing Exchange (.dxf)")
            dpg.add_file_extension(".svg", color=(255, 120, 180, 255), custom_text="[SVG] Scalable Vector Graphics (.svg)")
            dpg.add_file_extension(".py", color=(120, 255, 120, 255), custom_text="[PY] Parametric Python Scene (.py)")
            dpg.add_file_extension(".*", custom_text="All Files (*.*)")

    def _apply_win32_window_icon_and_focus(self, icon_file: Path) -> None:
        """Bind Win32 titlebar/taskbar icons (including MSIX IPropertyStore) and foreground window."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
            user32.FindWindowW.restype = wintypes.HWND
            hwnd = user32.FindWindowW(None, "3D CAD & Scene Viewer")

            # Fallback: locate visible top-level window owned by current PID via EnumWindows
            if not hwnd:
                pid_self = os.getpid()
                found_hwnds: List[int] = []
                WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

                def _enum_cb(h: int, _lparam: int) -> bool:
                    if user32.IsWindowVisible(h):
                        proc_id = wintypes.DWORD()
                        user32.GetWindowThreadProcessId(h, ctypes.byref(proc_id))
                        if proc_id.value == pid_self:
                            found_hwnds.append(h)
                            return False
                    return True

                user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
                if found_hwnds:
                    hwnd = found_hwnds[0]

            if not hwnd:
                return

            # Explicitly bind .ico to both titlebar (ICON_SMALL) and Windows taskbar / Alt+Tab (ICON_BIG)
            if icon_file.is_file():
                IMAGE_ICON = 1
                LR_LOADFROMFILE = 0x0010
                LR_DEFAULTSIZE = 0x0040
                WM_SETICON = 0x0080
                ICON_SMALL = 0
                ICON_BIG = 1
                GCLP_HICON = -14
                GCLP_HICONSM = -34
                SM_CXSMICON = 49
                SM_CYSMICON = 50
                SWP_NOMOVE = 0x0002
                SWP_NOSIZE = 0x0001
                SWP_NOZORDER = 0x0004
                SWP_FRAMECHANGED = 0x0020

                user32.LoadImageW.argtypes = [
                    wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                    ctypes.c_int, ctypes.c_int, wintypes.UINT,
                ]
                user32.LoadImageW.restype = wintypes.HANDLE
                user32.SendMessageW.argtypes = [
                    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                ]
                user32.SendMessageW.restype = ctypes.c_ssize_t

                sm_w = user32.GetSystemMetrics(SM_CXSMICON) or 16
                sm_h = user32.GetSystemMetrics(SM_CYSMICON) or 16
                hicon_big = user32.LoadImageW(None, str(icon_file), IMAGE_ICON, 0, 0, LR_LOADFROMFILE | LR_DEFAULTSIZE)
                hicon_small = user32.LoadImageW(None, str(icon_file), IMAGE_ICON, sm_w, sm_h, LR_LOADFROMFILE)
                self._win32_icon_handles = (hicon_big, hicon_small)
                if hicon_big:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
                if hicon_small:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
                try:
                    set_class_ptr = getattr(user32, "SetClassLongPtrW", user32.SetClassLongW)
                    set_class_ptr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                    set_class_ptr.restype = ctypes.c_void_p
                    if hicon_big:
                        set_class_ptr(hwnd, GCLP_HICON, hicon_big)
                    if hicon_small:
                        set_class_ptr(hwnd, GCLP_HICONSM, hicon_small)
                except Exception:
                    pass
                # Override per-window IPropertyStore (required for Microsoft Store / MSIX Python on Windows 11
                # so Explorer displays our .ico in the taskbar instead of the Store Python package icon)
                try:
                    class _GUID(ctypes.Structure):
                        _fields_ = [
                            ("Data1", wintypes.DWORD),
                            ("Data2", wintypes.WORD),
                            ("Data3", wintypes.WORD),
                            ("Data4", ctypes.c_ubyte * 8),
                        ]

                    class _PROPERTYKEY(ctypes.Structure):
                        _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]

                    class _PROPVARIANT(ctypes.Structure):
                        _fields_ = [
                            ("vt", wintypes.WORD),
                            ("wReserved1", wintypes.WORD),
                            ("wReserved2", wintypes.WORD),
                            ("wReserved3", wintypes.WORD),
                            ("pwszVal", wintypes.LPWSTR),
                            ("_pad", ctypes.c_void_p),
                        ]

                    IID_IPropertyStore = _GUID(
                        0x886D8EEB, 0x8CF2, 0x4446,
                        (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99),
                    )
                    FMTID_AppUserModel = _GUID(
                        0x9F4C2855, 0x9F79, 0x4B39,
                        (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3),
                    )
                    PKEY_ID = _PROPERTYKEY(FMTID_AppUserModel, 5)
                    PKEY_RelaunchIcon = _PROPERTYKEY(FMTID_AppUserModel, 3)
                    PKEY_RelaunchName = _PROPERTYKEY(FMTID_AppUserModel, 4)
                    VT_LPWSTR = 31

                    shell32 = ctypes.windll.shell32
                    shell32.SHGetPropertyStoreForWindow.argtypes = [
                        wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
                    ]
                    shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long

                    pstore = ctypes.c_void_p()
                    hr = shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(IID_IPropertyStore), ctypes.byref(pstore))
                    if hr == 0 and pstore.value:
                        vtbl = ctypes.cast(pstore, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                        # IPropertyStore vtable: 0=QI, 1=AddRef, 2=Release, 3=GetCount, 4=GetAt, 5=GetValue, 6=SetValue, 7=Commit
                        fn_release = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])
                        fn_set_val = ctypes.WINFUNCTYPE(
                            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT)
                        )(vtbl[6])
                        fn_commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
                        for pkey, text_val in (
                            (PKEY_ID, "sanchousf.ai_toolkit.cad"),
                            (PKEY_RelaunchIcon, str(icon_file)),
                            (PKEY_RelaunchName, "3D CAD & Scene Viewer"),
                        ):
                            pv = _PROPVARIANT()
                            pv.vt = VT_LPWSTR
                            pv.pwszVal = text_val
                            fn_set_val(pstore, ctypes.byref(pkey), ctypes.byref(pv))
                        fn_commit(pstore)
                        fn_release(pstore)
                except Exception:
                    pass

                # Notify Windows Shell / Explorer to refresh the titlebar & taskbar icon immediately
                user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED)

            SW_RESTORE = 9
            SW_SHOW = 5
            user32.ShowWindow(hwnd, SW_RESTORE)
            user32.ShowWindow(hwnd, SW_SHOW)
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass

    def _apply_initial_scene_state(self) -> None:
        """Frame initial camera, populate scene tree/stats, and apply CLI startup overrides."""
        model = self.get_model_safe()
        if model is not None:
            try:
                _, _, size = model.bounding_box
                extent = float(max(size)) if not np.all(size == 0) else 50.0
                self.renderer.clear_custom_orbit_pivot()
                self.renderer.camera.reset_view(model.centroid, extent=extent)
            except Exception:
                pass
        self.rebuild_scene_objects_tree(model)
        self.update_stats_ui()
        if self.renderer.selected_object is not None:
            self.on_object_selected(
                self.renderer.selected_object,
                self.renderer.selected_object_name,
                getattr(self.renderer, "selected_object_info", {})
            )

        # Apply CLI startup overrides (slicing inspector & cavity solidify)
        if getattr(self, "_init_solidify", False):
            try:
                self._on_slice_fill_cavity_clicked()
            except Exception as e:
                if getattr(self, "debug", False):
                    print(f"[DEBUG] CLI solidify failed: {e}")

        if getattr(self, "_init_slice_enabled", False):
            if dpg.does_item_exist("combo_slice_axis") and getattr(self, "_init_slice_axis", None):
                ax_map = {
                    "Z": "Z (Horizontal / Layers)",
                    "X": "X (Side / Sagittal)",
                    "Y": "Y (Front / Coronal)",
                    "CAMERA": "Camera Forward (Live)",
                    "CAMERA_LIVE": "Camera Forward (Live)",
                    "CAMERA_FIXED": "Camera Forward (Fixed)",
                }
                ax_key = str(self._init_slice_axis).upper()
                if ax_key in ax_map:
                    dpg.set_value("combo_slice_axis", ax_map[ax_key])
            if dpg.does_item_exist("slider_slice_pos") and getattr(self, "_init_slice_offset", None) is not None:
                dpg.set_value("slider_slice_pos", float(self._init_slice_offset))
            if dpg.does_item_exist("chk_slice_flip") and getattr(self, "_init_slice_flip", False):
                dpg.set_value("chk_slice_flip", True)
            if dpg.does_item_exist("chk_slice_enable"):
                dpg.set_value("chk_slice_enable", True)
                self._on_live_slicing_toggled(None, True)

    def on_viewport_resize(self) -> None:
        """Instant responsive callback triggered continuously as the window border is dragged."""
        self.renderer.mark_dirty(reload_geometry=False)

    def run(self) -> None:
        """Main application render and event loop with 60 FPS frame pacing."""
        self.setup_ui()
        self._gui_running = True
        target_frame_time = 1.0 / 60.0
        while dpg.is_dearpygui_running():
            try:
                t_frame_start = time.perf_counter()
                if hasattr(self, "bridge"):
                    try:
                        self.bridge.process_pending_actions()
                    except Exception as be:
                        print(f"[CollabBridge] Error processing actions: {be}")
                self._poll_async_scene_load()
                self._poll_async_print_check()
                if not getattr(self, "_scene_loading", False):
                    self.check_active_scene_file_changes()
                model = self.get_model_safe()
                if model is not None:
                    if getattr(self.active_scene, "is_animated", False) or getattr(model, "is_animated", False):
                        self.renderer.mark_dirty(reload_geometry=True)
                        if self.renderer.selected_object is not None:
                            self._update_selected_info_labels(self.renderer.selected_object)
                    self.check_scene_hierarchy_changes(model)
                    self.renderer.update_and_render(model)
                if hasattr(self.renderer, "scratchpad"):
                    try:
                        cnt = len(self.renderer.scratchpad.strokes)
                        if cnt != getattr(self, "_last_scratchpad_count", 0):
                            self._last_scratchpad_count = cnt
                            self._sync_scratchpad_ui()
                    except Exception:
                        pass
                dpg.render_dearpygui_frame()
                elapsed = time.perf_counter() - t_frame_start
                sleep_time = target_frame_time - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)
            except Exception as e:
                now = time.perf_counter()
                if (now - getattr(self, "_last_frame_err_time", 0.0)) > 2.0:
                    import traceback
                    print(f"[ERROR] Exception in CAD frame loop: {e}\n{traceback.format_exc()}")
                    self._last_frame_err_time = now
                try:
                    dpg.render_dearpygui_frame()
                except Exception:
                    pass
        self._gui_running = False
        if getattr(self, "bridge", None) is not None:
            self.bridge.stop()
        self.renderer.cleanup()
        dpg.destroy_context()


def main(argv: Optional[Sequence[str]] = None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in ("check", "validate"):
        from cad.check import main as check_main
        sys.exit(check_main(args_list[1:]))

    if args_list and args_list[0] in ("save", "export"):
        from cad.save import main as save_main
        res = save_main(args_list[1:])
        sys.exit(0 if not isinstance(res, int) else res)

    if args_list and args_list[0] in ("bridge", "collab-bridge"):
        from cad.core.bridge.bridge import main as bridge_main
        sys.exit(bridge_main(args_list[1:]))

    if args_list and args_list[0] in ("init", "new-project", "init-project"):
        from cad.core.init import run_init_cli
        sys.exit(run_init_cli(args_list[1:]))

    if args_list and args_list[0] in ("config", "configure"):
        from cad.core.init import run_config_cli
        sys.exit(run_config_cli(args_list[1:]))

    if args_list and args_list[0] in ("-v", "-V", "--version", "version"):
        from cad.version import __version__
        print(f"cad {__version__}")
        sys.exit(0)

    if args_list and args_list[0] in ("info", "schema", "new-scene", "init-scene"):
        from cad.core.introspection import run_introspection_cli
        sys.exit(run_introspection_cli(args_list))

    from cad.version import __version__

    parser = argparse.ArgumentParser(
        prog="cad",
        description="3D CAD & Scene Viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
subcommands:
  check, validate     Run headless scene validator and geometry health analyzer
  save, export        Export scene models to 3D files (STL, OBJ, GLB, etc.) or images
  bridge              Query and control running CAD viewer via CollabBridge IPC
  init                Initialize a new CAD project with structure and config
  config              Inspect and validate workspace configuration
  info, schema        Inspect primitive and operation schemas
  new-scene           Scaffold starter scene template

examples:
  # Launch viewer scanning workspace for scene files
  cad

  # Launch viewer with an in-memory scene script (zero files created on disk)
  cad --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)"

  # Read in-memory scene script from standard input
  cat my_script.py | cad --code -

  # Launch viewer for a specific scene file or directory
  cad -f scenes/my_scene.py
  cad -d scenes/ -s MyScene

  # Launch viewer with live cross-section slicing enabled along X axis at 0.0 mm
  cad -s assembly_demo --slice --slice-axis X --slice-offset 0.0

  # Launch viewer and solidify cavities in model on startup
  cad -s hornet_base --solidify

  # Force rendering backend (use --cpu for environments without hardware GPU)
  cad --opengl
  cad --cpu
"""
    )
    parser.add_argument(
        "-v", "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit."
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional path to a scene file (.py), scenes directory, or scene name"
    )
    parser.add_argument(
        "scene_name",
        nargs="?",
        default=None,
        help="Optional scene name or stem if target is a scenes directory"
    )
    parser.add_argument(
        "-s", "--scene",
        type=str,
        default=None,
        help="Initial scene name, stem, or direct file path (.py)"
    )
    parser.add_argument(
        "-d", "--scenes-dir",
        type=str,
        default=None,
        help="Directory to scan for scene files (default: cad/scenes)"
    )
    parser.add_argument(
        "-f", "--scene-file",
        type=str,
        default=None,
        help="Direct path to a standalone scene file anywhere on disk"
    )
    parser.add_argument(
        "--opengl",
        action="store_true",
        default=None,
        help="Force hardware OpenGL Z-buffer offscreen rendering"
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        default=None,
        help="Force CPU Painter's algorithm rendering (recommended for Termux/PRoot)"
    )
    parser.add_argument(
        "--no-bridge",
        action="store_true",
        help="Disable automatic CollabBridge HTTP server startup"
    )
    parser.add_argument(
        "--bridge-port",
        type=int,
        default=None,
        help="Port for CollabBridge HTTP/REST server (default: from config or 8765)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable detailed diagnostic pipeline logs and print full call stacks on errors."
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Alias for --debug."
    )
    parser.add_argument(
        "--code",
        type=str,
        default=None,
        help="In-memory Python scene code string, or '-' to read from standard input"
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD configuration file (.cadrc, cad.config.json, or pyproject.toml)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Direct path to configuration file (.cadrc, .json, .toml)"
    )
    parser.add_argument(
        "--install-skill",
        "--install-skills",
        dest="install_skill",
        nargs="?",
        const="workspace",
        default=None,
        help=(
            "Install bundled CAD agent skills (all bundled skills by default, or one via --skill). "
            "Destination: 'workspace' (default), 'global', 'print' (path only), or a custom directory path. "
            "Combine with --agent, --skill, --all, and --folder-name for custom installs."
        ),
    )
    parser.add_argument(
        "--agent",
        default="antigravity",
        help=(
            "AI agent convention for --install-skill. "
            "Choices: antigravity (default), claude, cursor, windsurf, copilot."
        ),
    )
    parser.add_argument(
        "--skill",
        default=None,
        dest="skill_name",
        help="Specific bundled CAD skill to install (e.g. 'cad-tool', 'cad-rigging').",
    )
    parser.add_argument(
        "--all",
        "--all-skills",
        action="store_true",
        default=False,
        dest="install_all_skills",
        help="Install all bundled CAD skills simultaneously.",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        default=False,
        dest="list_skills",
        help="List all bundled CAD agent skills and exit.",
    )
    parser.add_argument(
        "--folder-name",
        default=None,
        dest="folder_name",
        help="Skill sub-folder override name for single-skill --install-skill.",
    )

    # Live Slicing & Cavity Solidify Inspector
    slicing_group = parser.add_argument_group("Live Slicing & Cavity Solidify Inspector")
    slicing_group.add_argument(
        "--slice", "--enable-slice",
        dest="slice_enabled",
        action="store_true",
        default=False,
        help="Enable live cross-section clipping plane on launch."
    )
    slicing_group.add_argument(
        "--slice-axis",
        dest="slice_axis",
        type=str,
        default="Z",
        choices=[
            "X", "Y", "Z", "x", "y", "z",
            "camera", "camera_live", "camera_fixed",
            "CAMERA", "CAMERA_LIVE", "CAMERA_FIXED",
        ],
        help="Slicing normal axis (Z: Layers/Horizontal, X: Side, Y: Front, camera_live, camera_fixed). Default: 'Z'."
    )
    slicing_group.add_argument(
        "--slice-offset", "--slice-pos",
        dest="slice_offset",
        type=float,
        default=0.0,
        help="Cross-section plane offset in millimeters relative to selected object's center (default: 0.0 mm)."
    )
    slicing_group.add_argument(
        "--slice-flip",
        dest="slice_flip",
        action="store_true",
        default=False,
        help="Flip direction of cross-section clipping plane normal."
    )
    slicing_group.add_argument(
        "--solidify",
        dest="solidify",
        action="store_true",
        default=False,
        help="Automatically detect and plug internal cavities/hollow spaces on launch."
    )
    args = parser.parse_args(args_list)

    if args.list_skills:
        from cad.skills import list_bundled_skills
        for sk in list_bundled_skills():
            print(f"  * {sk}")
        return

    if args.install_skill is not None:
        from cad.skills import install_all_skills, install_skill
        if args.install_all_skills or (args.skill_name is None and args.folder_name is None):
            install_all_skills(
                destination=args.install_skill,
                agent=args.agent,
            )
        else:
            install_skill(
                destination=args.install_skill,
                agent=args.agent,
                folder_name=args.folder_name,
                skill_name=args.skill_name or "cad-tool",
            )
        return

    target_str = str(args.target).strip() if args.target else None
    if target_str:
        target_path = Path(target_str).expanduser().resolve()
        if target_path.is_file() or target_str.endswith(".py"):
            if not args.scene_file and not args.scene:
                args.scene_file = str(target_path)
        elif target_path.is_dir():
            if not args.scenes_dir:
                args.scenes_dir = str(target_path)
            if args.scene_name and not args.scene:
                args.scene = args.scene_name
        else:
            if not args.scene:
                args.scene = target_str
    elif not args.scenes_dir and not args.scene_file and not args.scene:
        from cad.core.config import resolve_scene_and_dirs
        resolved_dirs, resolved_scene = resolve_scene_and_dirs(
            scenes_dir=args.scenes_dir,
            scene=args.scene,
            config_dir=args.config_dir,
            config_file=args.config,
            default_dir=Path.cwd().resolve(),
        )
        args.scenes_dir = (
            [str(d) for d in resolved_dirs]
            if len(resolved_dirs) > 1
            else str(resolved_dirs[0])
        )
        if not args.scene:
            args.scene = resolved_scene

    if args.scenes_dir:
        if isinstance(args.scenes_dir, (list, tuple)):
            args.scenes_dir = [str(Path(d).expanduser().resolve()) for d in args.scenes_dir]
        else:
            args.scenes_dir = str(Path(args.scenes_dir).expanduser().resolve())
    if args.scene_file:
        args.scene_file = str(Path(args.scene_file).expanduser().resolve())

    in_memory_code = None
    if getattr(args, "code", None):
        if args.code == "-":
            in_memory_code = sys.stdin.read()
        else:
            in_memory_code = args.code

    use_gl = True if args.opengl else (False if args.cpu else None)
    app = SceneViewerApp(
        initial_scene=args.scene,
        scenes_dir=args.scenes_dir,
        scene_file=args.scene_file,
        use_opengl=use_gl,
        start_bridge=(not args.no_bridge),
        bridge_port=args.bridge_port,
        config_dir=args.config_dir,
        config_file=args.config,
        debug=(args.debug or args.trace),
        in_memory_code=in_memory_code,
        slice_enabled=args.slice_enabled,
        slice_axis=args.slice_axis,
        slice_offset=args.slice_offset,
        slice_flip=args.slice_flip,
        solidify=args.solidify,
    )
    app.run()


if __name__ == "__main__":
    main()


