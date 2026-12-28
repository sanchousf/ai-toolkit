"""Scene loading, async loading progress, hot-reload, in-memory scenes, and project loading."""

from __future__ import annotations
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
import numpy as np
from cad.core.geometry import MeshObject
from cad.scene import (
    BaseScene,
    EmptyScene,
    ErrorScene,
    SceneEntry,
    discover_scenes,
    resolve_scene,
    load_scene_from_code,
)
from cad.viewer._compat import dpg


class SceneLoaderMixin:
    """Scene loading, async loading progress, hot-reload, in-memory scenes, and project loading."""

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
        if dpg.does_item_exist("header_scene_controls"):
            dpg.delete_item("header_scene_controls", children_only=True)
            self._safe_setup_ui(self.active_scene, "header_scene_controls")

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
            tier = getattr(new_scene, "sandbox_tier", None)
            tier_badge = {
                "untrusted_py": " [Sandboxed]",
                "static_asset": " [Isolated 3D Asset]",
                "package": " [Packaged]",
                "trusted_project": " [Project Sandbox]",
            }.get(tier, "")
            sig_status = getattr(new_scene, "signature_status", None)
            sig_signer = getattr(new_scene, "signature_signer", None)
            if sig_status == "verified" and sig_signer:
                tier_badge = f" [Verified: {sig_signer}]"
            elif tier == "package" and sig_status == "signed_unverified":
                tier_badge = " [Packaged / Unknown Signer]"
            elif tier == "package":
                tier_badge = " [Packaged / Unsigned]"
            warning_banner = getattr(new_scene, "warning_banner", None)
            if warning_banner:
                self.status_message = warning_banner
                status_color = (255, 200, 90, 255)
            elif tier is None:
                self.status_message = (
                    "Security Warning: Safety sandbox is OFF. Scenes have full access to your files and internet."
                )
                status_color = (255, 150, 75, 255)
            else:
                self.status_message = f"Active Scene: {self.active_scene_name}{tier_badge}{timing_suffix}"
                status_color = (180, 220, 255, 255)
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
                dpg.configure_item("text_status", color=status_color)
        self._update_sandbox_warning_banner(new_scene)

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
        if getattr(self, "_apply_init_overrides_on_next_finalize", False):
            self._apply_init_overrides_on_next_finalize = False
            self._apply_initial_scene_state()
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
            if dpg.does_item_exist("header_scene_controls"):
                dpg.delete_item("header_scene_controls", children_only=True)
                self._safe_setup_ui(self.active_scene, "header_scene_controls")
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
                self._scenes_dir = resolved_dirs[0]
                self._config_dir = str(proj_path)
                self.load_and_apply_editor_settings(sync_ui=True)

        if scenes:
            active_trusted_root = self.get_active_trusted_project_root()
            for idx, item in enumerate(scenes):
                code_str = item.get("code", "")
                if not code_str:
                    continue
                sc_name = item.get("name") or f"project_scene_{idx + 1}"
                entry = load_scene_from_code(code_str, name=sc_name, project_root=active_trusted_root)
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

    def get_active_trusted_project_root(self) -> Optional[Path]:
        """
        Return the verified Trusted Project Folder root for the currently open workspace,
        or ``None`` if viewing an untrusted folder, naked file, or ``.cadpkg`` archive.
        """
        from cad.scene.trust import find_trusted_project_root

        active = getattr(self, "active_scene", None)
        if active is not None:
            # Never inherit a trusted project root while inspecting a .cadpkg archive
            if getattr(active, "package_path", None) is not None:
                return None
            runner = getattr(active, "_runner", None)
            pol_root = getattr(getattr(runner, "policy", None), "project_root", None)
            if pol_root is not None and getattr(active, "sandbox_tier", None) == "trusted_project":
                verified = find_trusted_project_root(Path(pol_root))
                if verified is not None:
                    return verified

        for attr in ("_config_dir", "scenes_dirs", "scenes_dir"):
            raw_dir = getattr(self, attr, None)
            candidates = raw_dir if isinstance(raw_dir, (list, tuple)) else [raw_dir]
            for item in candidates:
                if item and isinstance(item, (str, Path)):
                    p_dir = Path(item).expanduser()
                    if p_dir.exists():
                        verified = find_trusted_project_root(p_dir)
                        if verified is not None:
                            return verified
        return None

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
        from cad.scene.loader import load_scene_from_code
        trusted_root = self.get_active_trusted_project_root()
        entry = load_scene_from_code(code, name=f"memory_{idx}", project_root=trusted_root)
        self.register_in_memory_scene(entry)

    def _set_viewport_unsafe_title(self, is_unsafe: bool) -> None:
        """Update the native window title bar to include '[UNSAFE MODE]' when isolation is weakened or off."""
        if not getattr(self, "_viewport_ready", False):
            return
        base_title = "3D CAD & Scene Viewer"
        title = f"{base_title} [UNSAFE MODE]" if is_unsafe else base_title
        try:
            if dpg.is_dearpygui_running():
                dpg.set_viewport_title(title)
        except Exception:
            pass

    def _update_security_signature_panel(self, scene: Optional[BaseScene] = None) -> None:
        """Update the foldable 'Security & Signature' panel with isolation, signature badge, and integrity."""
        if not getattr(self, "_viewport_ready", False):
            return
        target = scene if scene is not None else getattr(self, "active_scene", None)
        tier = getattr(target, "sandbox_tier", None) if target is not None else None
        backend = getattr(target, "sandbox_backend", None) if target is not None else None
        iso_warn = getattr(target, "isolation_warning", None) if target is not None else None
        sig_status = getattr(target, "signature_status", None) if target is not None else None
        sig_signer = getattr(target, "signature_signer", None) if target is not None else None
        integrity = getattr(target, "integrity_status", None) if target is not None else None

        # 1. Isolation line
        if tier is None:
            iso_txt = "Isolation: OFF (Unsafe Mode — host process)"
            iso_col = (255, 115, 85, 255)
        elif iso_warn:
            iso_txt = f"Isolation: Reduced Safety ({backend or 'fallback'})"
            iso_col = (255, 195, 85, 255)
        else:
            tier_label = {
                "untrusted_py": "Zero-FS Sandbox",
                "static_asset": "Isolated 3D Asset",
                "package": "Package Sandbox",
                "trusted_project": "Project Sandbox",
            }.get(str(tier), "Sandboxed")
            iso_txt = f"Isolation: Full OS Container ({tier_label})"
            iso_col = (115, 225, 145, 255)

        # 2. Signature badge card (title + subtitle + vivid background/border theme)
        if sig_status == "verified":
            badge_title = "[VERIFIED SIGNATURE]"
            sig_txt = f"Trusted signer: {sig_signer or 'Verified Key'}"
            title_col = (110, 255, 160, 255)
            sig_col = (185, 245, 205, 255)
            bg_col = (18, 56, 36, 240)
            border_col = (60, 215, 125, 255)
        elif sig_status == "invalid":
            badge_title = "[INVALID SIGNATURE]"
            sig_txt = "Signature verification FAILED (forged or corrupted)"
            title_col = (255, 115, 115, 255)
            sig_col = (255, 190, 190, 255)
            bg_col = (72, 20, 24, 245)
            border_col = (245, 70, 75, 255)
        elif sig_status == "signed_unverified":
            badge_title = "[SIGNED — UNKNOWN KEY]"
            sig_txt = "Signed, but key is not in your trusted keyring"
            title_col = (255, 215, 95, 255)
            sig_col = (245, 225, 170, 255)
            bg_col = (64, 46, 16, 240)
            border_col = (240, 175, 45, 255)
        else:
            badge_title = "[UNSIGNED]"
            sig_txt = "No cryptographic author signature"
            title_col = (195, 205, 220, 255)
            sig_col = (155, 165, 180, 255)
            bg_col = (34, 38, 48, 235)
            border_col = (95, 108, 130, 220)

        # 3. Integrity line
        if integrity == "verified":
            int_txt = "Integrity: SHA-256 Verified"
            int_col = (115, 225, 145, 255)
        elif integrity == "tampered":
            int_txt = "Integrity: TAMPERED / CORRUPTED"
            int_col = (255, 95, 95, 255)
        elif integrity == "unhashed":
            int_txt = "Integrity: Unhashed (legacy package)"
            int_col = (255, 205, 95, 255)
        else:
            int_txt = "Integrity: N/A (local file)"
            int_col = (165, 175, 190, 255)

        for tag, txt, col in (
            ("text_security_badge_title", badge_title, title_col),
            ("text_security_isolation", iso_txt, iso_col),
            ("text_security_signature", sig_txt, sig_col),
            ("text_security_integrity", int_txt, int_col),
        ):
            try:
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, txt)
                    dpg.configure_item(tag, color=col)
            except Exception:
                pass

        try:
            if dpg.does_item_exist("box_security_badge"):
                old_theme = getattr(self, "_security_badge_theme", None)
                with dpg.theme() as new_theme:
                    with dpg.theme_component(dpg.mvChildWindow):
                        dpg.add_theme_color(dpg.mvThemeCol_ChildBg, bg_col)
                        dpg.add_theme_color(dpg.mvThemeCol_Border, border_col)
                        dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 6)
                        dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 6)
                dpg.bind_item_theme("box_security_badge", new_theme)
                self._security_badge_theme = new_theme
                if old_theme is not None and dpg.does_item_exist(old_theme):
                    dpg.delete_item(old_theme)
                if hasattr(self, "_resize_security_badge_box"):
                    self._resize_security_badge_box()
        except Exception:
            pass

    def _update_sandbox_warning_banner(self, scene: Optional[BaseScene] = None) -> None:
        """Show or hide the pinned top-of-sidebar sandbox isolation warning banner and title bar tag."""
        target = scene if scene is not None else getattr(self, "active_scene", None)
        self._update_security_signature_panel(target)
        if target is None or isinstance(target, ErrorScene):
            self._sandbox_warning_text = ""
            if getattr(self, "_viewport_ready", False) and dpg.does_item_exist("group_sandbox_warning"):
                dpg.configure_item("group_sandbox_warning", show=False)
            self._set_viewport_unsafe_title(False)
            return

        tier = getattr(target, "sandbox_tier", None)
        isolation_warning = getattr(target, "isolation_warning", None)
        warning_banner = getattr(target, "warning_banner", None)
        is_unsafe = (tier is None) or bool(isolation_warning)
        self._set_viewport_unsafe_title(is_unsafe)

        if warning_banner:
            msg = warning_banner
            color = (255, 205, 95, 255)
        elif tier is None:
            msg = (
                "Security Warning: Safety sandbox is OFF. Scenes have full access to your files "
                "and internet. Avoid opening downloaded or untrusted scenes. "
                "To fix: restart without --unsafe-no-sandbox (or re-enable sandbox in settings)."
            )
            color = (255, 145, 75, 255)
        else:
            self._sandbox_warning_text = ""
            if getattr(self, "_viewport_ready", False) and dpg.does_item_exist("group_sandbox_warning"):
                dpg.configure_item("group_sandbox_warning", show=False)
            return

        self._sandbox_warning_text = msg
        self.status_message = msg
        if not getattr(self, "_viewport_ready", False):
            return
        if not dpg.does_item_exist("group_sandbox_warning"):
            return
        if dpg.does_item_exist("text_sandbox_warning"):
            dpg.set_value("text_sandbox_warning", msg)
            dpg.configure_item("text_sandbox_warning", color=color)
        dpg.configure_item("group_sandbox_warning", show=True)
        self._resize_sandbox_warning_box()
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
            dpg.configure_item("text_status", color=color)

    def _resize_sandbox_warning_box(self) -> None:
        """Fit the pinned sandbox warning box width, word-wrap, and height snugly to its text."""
        msg = str(getattr(self, "_sandbox_warning_text", "") or "")
        if not msg or not getattr(self, "_viewport_ready", False):
            return
        if not dpg.does_item_exist("box_sandbox_warning") or not dpg.does_item_exist("text_sandbox_warning"):
            return
        box_w = self._get_properties_panel_inner_width(margin=28, min_width=160)
        inner_w = max(120, box_w - 20)
        line_h = 18.0
        lines = 0
        for para in (msg.splitlines() or [""]):
            words = para.split()
            if not words:
                lines += 1
                continue
            cur = words[0]
            for word in words[1:]:
                cand = f"{cur} {word}"
                try:
                    sz = dpg.get_text_size(cand)
                    cand_w = float(sz[0]) if sz and sz[0] > 0 else len(cand) * 7.5
                    if sz and sz[1] > 0:
                        line_h = max(line_h, float(sz[1]) + 3.0)
                except Exception:
                    cand_w = len(cand) * 7.5
                if cand_w <= inner_w:
                    cur = cand
                else:
                    lines += 1
                    cur = word
            lines += 1
        target_h = int(round(max(1, lines) * line_h + 16))
        try:
            dpg.configure_item("text_sandbox_warning", wrap=inner_w)
            dpg.configure_item("box_sandbox_warning", width=box_w, height=target_h)
        except Exception:
            pass

    def _apply_initial_scene_state(self) -> None:
        """Frame initial camera, populate scene tree/stats, and apply CLI startup overrides."""
        self._update_sandbox_warning_banner(getattr(self, "active_scene", None))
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


__all__ = ["SceneLoaderMixin"]
