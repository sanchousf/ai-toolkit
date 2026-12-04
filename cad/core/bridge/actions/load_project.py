"""Load a project directory or list of in-memory scenes into the viewer."""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class LoadProjectAction(BridgeAction):
    action_type = "load_project"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        proj_path = action.get("path")
        scenes_payload = action.get("scenes")
        default_scene = action.get("default_scene")
        replace = bool(action.get("replace", False))
        reset_camera = bool(action.get("reset_camera", False))
        app = bridge.app
        try:
            from contextlib import nullcontext
            if hasattr(app, "load_project"):
                scope_fn = getattr(app, "bridge_loading_scope", None)
                ctx = scope_fn("Loading project...", "Discovering & building scenes...") if callable(scope_fn) else nullcontext()
                with ctx:
                    load_kwargs: Dict[str, Any] = {
                        "project_dir": proj_path,
                        "scenes": scenes_payload,
                        "default_scene": default_scene,
                        "replace": replace,
                    }
                    if reset_camera:
                        load_kwargs["reset_camera"] = True
                    loaded_keys = app.load_project(**load_kwargs)
                print(f"[CollabBridge] Loaded project ({len(loaded_keys)} scenes): {loaded_keys}")
            else:
                bridge.set_last_error("Viewer app does not support load_project")
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[CollabBridge] Error loading project: {e}\n{tb}")
            bridge.set_last_error(f"Error loading project: {e}")
