"""Inject and load an in-memory scene from Python source code."""

from __future__ import annotations

import importlib
import sys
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
            for mod_name in ("cad.core.geometry.file_model", "cad.core.geometry", "cad.scene"):
                if mod_name in sys.modules:
                    try:
                        importlib.reload(sys.modules[mod_name])
                    except Exception:
                        pass
            from cad.scene.loader import load_scene_from_code

            entry = load_scene_from_code(code_str, name=scene_name)
            if hasattr(app, "register_in_memory_scene"):
                app.register_in_memory_scene(entry)
            else:
                app.scene_entries[entry.key] = entry
                if entry.key not in app.scene_names:
                    app.scene_names.insert(0, entry.key)
                app.on_scene_changed(None, entry.key, None)
            print(f"[CollabBridge] Injected and loaded in-memory scene '{entry.key}'")
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[CollabBridge] Error loading in-memory scene: {e}\n{tb}")
            bridge.set_last_error(f"Error loading in-memory scene: {e}")
