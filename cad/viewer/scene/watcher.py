"""Auto-reload file watcher and project folder change detector."""

from __future__ import annotations
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import WORKSPACE_ROOT


class SceneWatcherMixin:
    """Auto-reload file watcher and project folder change detector."""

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

    def on_model_modified(self, delta_only: bool = False) -> None:
        """Callback invoked by scenes whenever their 3D model geometry updates.

        Args:
            delta_only: When True, only transforms/visual properties changed in-place
                (e.g. bone posing), so the scene hierarchy UI tree does not need a full rebuild.
        """
        if getattr(self, "_is_updating_model", False):
            return
        self._is_updating_model = True
        try:
            self.renderer.mark_dirty(reload_geometry=True)
            if not delta_only:
                self.check_scene_hierarchy_changes(force=True)
                self.update_stats_ui()
            self._record_modified_scene_params()
        except Exception as e:
            import traceback
            print(f"[WARN] on_model_modified error: {e}\n{traceback.format_exc()}")
        finally:
            self._is_updating_model = False


__all__ = ["SceneWatcherMixin"]
