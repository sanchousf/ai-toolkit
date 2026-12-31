"""Main :class:`SceneViewerApp` class composing window, properties panels, and scene lifecycle."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

from cad.core.bridge import CollabBridge
from cad.core.geometry import MeshObject, ObjectGroup
from cad.core.rendering import PreviewRenderer, HAS_OPENGL
from cad.scene import (
    BaseScene,
    EmptyScene,
    ErrorScene,
    SceneEntry,
    discover_scenes,
    resolve_scene,
    load_scene_from_code,
)
from cad.viewer._compat import WORKSPACE_ROOT, dpg
from cad.viewer.panels import PropertiesPanelMixin
from cad.viewer.scene import SceneLifecycleMixin
from cad.viewer.window import ViewerWindowMixin


class SceneViewerApp(
    ViewerWindowMixin,
    PropertiesPanelMixin,
    SceneLifecycleMixin,
):
    """
    Modular 3D CAD & Scene Viewer Application.
    Supports dynamic scene selection, arbitrary scene file loading from anywhere on disk,
    real-time 3D rendering, flying camera, and multi-format export.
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
        defer_initial_load: bool = False,
        headless: bool = False,
        idle_timeout_s: Optional[float] = None,
    ):
        self.window_width: int = window_width
        self.window_height: int = window_height
        self._start_bridge: bool = start_bridge
        self._config_dir = config_dir
        self._config_file = config_file
        self.debug: bool = debug
        self.headless: bool = bool(headless)
        self._idle_timeout_s: Optional[float] = (
            float(idle_timeout_s)
            if idle_timeout_s is not None
            else (900.0 if self.headless else None)
        )
        self._last_error: Optional[Dict[str, Any]] = None
        self._init_slice_enabled: bool = bool(slice_enabled)
        self._init_slice_axis: str = str(slice_axis or "Z").upper()
        self._init_slice_offset: float = float(slice_offset or 0.0)
        self._init_slice_flip: bool = bool(slice_flip)
        self._init_solidify: bool = bool(solidify)

        if self.debug:
            print("[DEBUG] Initializing SceneViewerApp...")

        from cad.core.config import resolve_scene_and_dirs, _normalize_dir_entries
        if scene_file and not scenes_dir:
            # Explicit file / .cadpkg / 3D asset launch: show only that target's scene(s),
            # never mix in bundled repo demo scenes.
            self.scenes_dirs = []
            self._scenes_dir = Path(scene_file).expanduser().resolve().parent
        elif scenes_dir and initial_scene:
            self.scenes_dirs = _normalize_dir_entries(scenes_dir) or [WORKSPACE_ROOT]
            self._scenes_dir = self.scenes_dirs[0]
        else:
            self.scenes_dirs, def_sc = resolve_scene_and_dirs(
                scenes_dir=scenes_dir,
                scene=initial_scene,
                config_dir=config_dir,
                config_file=config_file,
                default_dir=WORKSPACE_ROOT,
            )
            self._scenes_dir = self.scenes_dirs[0]
            if not initial_scene:
                initial_scene = def_sc

        from cad.core.config import get_bridge_port
        if self.headless and bridge_port is None:
            self._bridge_port: int = 0
        else:
            self._bridge_port = (
                int(bridge_port)
                if bridge_port is not None and int(bridge_port) == 0
                else get_bridge_port(bridge_port, config_dir=config_dir, config_file=config_file)
            )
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
            err_obj = e
            err_entry = SceneEntry(
                key="⚠️ Startup Error (broken)",
                display_name="⚠️ Startup Error",
                stem="error",
                module_name="error",
                file_path=Path(scene_file).resolve() if scene_file else None,
                factory=lambda _err=err_obj, _tb=tb: ErrorScene("Startup", error=_err, traceback_str=_tb),
                scene_cls=ErrorScene,
            )
            self.scene_entries[err_entry.key] = err_entry
            self.active_scene_name, entry = err_entry.key, err_entry

        self.scene_names: List[str] = list(self.scene_entries.keys())
        self.scene_factories: Dict[str, Callable[[], BaseScene]] = {
            k: e.factory for k, e in self.scene_entries.items()
        }

        self._pending_initial_scene_entry: Optional[Tuple[str, SceneEntry]] = None
        self._apply_init_overrides_on_next_finalize: bool = False

        if defer_initial_load and entry.scene_cls is not EmptyScene:
            # Open the viewer window immediately with an empty viewport, then load the
            # target scene asynchronously once the UI is visible so the progress bar shows.
            self.active_scene: BaseScene = EmptyScene()
            self._pending_initial_scene_entry = (self.active_scene_name, entry)
        else:
            try:
                self.active_scene = entry.factory()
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
            if self.headless:
                resolved_opengl = False
            else:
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
            self.status_message = f"Script Error in {self.active_scene_name}: {self.active_scene.error_message}"
        else:
            self.status_message = f"Loaded scene: {self.active_scene_name}"

        # Async printability check state
        self._print_check_lock = threading.Lock()
        self._print_check_running: bool = False
        self._print_check_start_time: float = 0.0
        self._print_check_result: Optional[Dict[str, Any]] = None

        # Resizable properties panel state
        self.properties_panel_width: int = 380
        self._properties_panel_min_width: int = 220
        self._is_resizing_properties_panel: bool = False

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
            ws_dir = self._config_dir or self._scenes_dir
            self.bridge: Optional[CollabBridge] = CollabBridge(
                app=self,
                port=self._bridge_port,
                config_dir=self._config_dir,
                config_file=self._config_file,
                require_auth=True,
                mode="headless" if self.headless else "gui",
                workspace=ws_dir,
            )
            self.bridge.start()
            self._bridge_port = self.bridge.port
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
        from cad.viewer.scene.hud_renderer import SceneHUDManager
        self._scene_hud_manager: SceneHUDManager = SceneHUDManager()
        self.renderer.scene_hud_manager = self._scene_hud_manager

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

    def _run_headless(self) -> None:
        """Headless event loop serving CollabBridge actions without creating a DearPyGui window."""
        self._gui_running = False
        if self.bridge is not None:
            print(f"[CAD Headless] Bridge ready on http://{self.bridge.host}:{self.bridge.port}", flush=True)
        try:
            while True:
                if self.bridge is not None:
                    try:
                        self.bridge.process_pending_actions()
                    except Exception as be:
                        print(f"[CollabBridge] Error processing actions: {be}")
                    if self.bridge.shutdown_requested:
                        break
                    if (
                        self._idle_timeout_s is not None
                        and self._idle_timeout_s > 0.0
                        and (time.time() - self.bridge.last_activity) >= self._idle_timeout_s
                    ):
                        print(f"[CAD Headless] Idle timeout ({self._idle_timeout_s:.0f}s) reached; shutting down.", flush=True)
                        break
                self._poll_async_scene_load()
                self._poll_async_print_check()
                self._poll_async_panel_tasks()
                self._poll_sdf_inspector_ui()
                if not getattr(self, "_scene_loading", False):
                    self.check_active_scene_file_changes()
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass
        finally:
            if getattr(self, "bridge", None) is not None:
                self.bridge.stop()
            if hasattr(self.active_scene, "close"):
                try:
                    self.active_scene.close()
                except Exception:
                    pass
            self.renderer.cleanup()

    def run(self) -> None:
        """Main application render and event loop (or headless bridge loop when ``headless=True``)."""
        if self.headless:
            self._run_headless()
            return
        self.setup_ui()
        self._gui_running = True
        target_frame_time = 1.0 / 60.0
        while dpg.is_dearpygui_running():
            try:
                t_frame_start = time.perf_counter()
                if hasattr(self, "bridge") and self.bridge is not None:
                    try:
                        self.bridge.process_pending_actions()
                    except Exception as be:
                        print(f"[CollabBridge] Error processing actions: {be}")
                    if self.bridge.shutdown_requested:
                        dpg.stop_dearpygui()
                        break
                self._poll_async_scene_load()
                self._poll_async_print_check()
                self._poll_async_panel_tasks()
                self._poll_sdf_inspector_ui()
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
                self._poll_panel_section_states()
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
        self._poll_panel_section_states(force=True)
        self._gui_running = False
        if getattr(self, "bridge", None) is not None:
            self.bridge.stop()
        self.renderer.cleanup()
        dpg.destroy_context()

    @property
    def scenes_dir(self) -> Optional[Path]:
        """Primary scenes directory (first entry of ``scenes_dirs``)."""
        return getattr(self, "_scenes_dir", None)

    @scenes_dir.setter
    def scenes_dir(self, value: Optional[Union[str, Path]]) -> None:
        if value is None:
            self._scenes_dir = None
            self.scenes_dirs = []
        else:
            p = Path(value).expanduser().resolve()
            self._scenes_dir = p
            self.scenes_dirs = [p]


__all__ = ["SceneViewerApp"]
