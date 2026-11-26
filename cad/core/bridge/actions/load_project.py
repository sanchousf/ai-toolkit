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
        app = bridge.app
        try:
            if hasattr(app, "load_project"):
                loaded_keys = app.load_project(
                    project_dir=proj_path,
                    scenes=scenes_payload,
                    default_scene=default_scene,
                    replace=replace,
                )
                print(f"[CollabBridge] Loaded project ({len(loaded_keys)} scenes): {loaded_keys}")
            else:
                bridge.set_last_error("Viewer app does not support load_project")
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[CollabBridge] Error loading project: {e}\n{tb}")
            bridge.set_last_error(f"Error loading project: {e}")
