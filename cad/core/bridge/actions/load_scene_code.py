"""Inject and load an in-memory scene from Python source code."""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class LoadSceneCodeAction(BridgeAction):
    action_type = "load_scene_code"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        code_str = action.get("code", "")
        scene_name = action.get("name", "in_memory_scene")
        app = bridge.app
        try:
            from contextlib import nullcontext
            from pathlib import Path
            from cad.scene.loader import load_scene_from_code, reload_changed_local_modules

            scope_fn = getattr(app, "bridge_loading_scope", None)
            ctx = scope_fn(f"Pushing code '{scene_name}'...", "Compiling & building scene...") if callable(scope_fn) else nullcontext()
            with ctx:
                watch_dirs = []
                for attr in ("scenes_dirs", "scenes_dir", "_config_dir"):
                    raw_dir = getattr(app, attr, None)
                    candidates = raw_dir if isinstance(raw_dir, (list, tuple)) else [raw_dir]
                    for item in candidates:
                        if item and isinstance(item, (str, Path)):
                            p_dir = Path(item).expanduser().resolve()
                            if p_dir.is_dir() and p_dir not in watch_dirs:
                                watch_dirs.append(p_dir)
                if watch_dirs:
                    reload_changed_local_modules(watch_dirs)

                trusted_root = None
                get_trusted = getattr(app, "get_active_trusted_project_root", None)
                if callable(get_trusted):
                    trusted_root = get_trusted()
                else:
                    active = getattr(app, "active_scene", None)
                    if getattr(active, "package_path", None) is None:
                        from cad.scene.trust import find_trusted_project_root
                        for d in watch_dirs:
                            found = find_trusted_project_root(d)
                            if found is not None:
                                trusted_root = found
                                break

                entry = load_scene_from_code(code_str, name=scene_name, project_root=trusted_root)
                reset_camera = bool(action.get("reset_camera", False))
                if hasattr(app, "register_in_memory_scene"):
                    if reset_camera:
                        app.register_in_memory_scene(entry, reset_camera=True)
                    else:
                        app.register_in_memory_scene(entry)
                else:
                    app.scene_entries[entry.key] = entry
                    if entry.key not in app.scene_names:
                        app.scene_names.insert(0, entry.key)
                    if reset_camera:
                        app.on_scene_changed(None, entry.key, None, reset_camera=True)
                    else:
                        app.on_scene_changed(None, entry.key, None)
            print(f"[CollabBridge] Injected and loaded in-memory scene '{entry.key}'")
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[CollabBridge] Error loading in-memory scene: {e}\n{tb}")
            bridge.set_last_error(f"Error loading in-memory scene: {e}")
