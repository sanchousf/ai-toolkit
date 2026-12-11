"""Switch active scene in the viewer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SwitchSceneAction(BridgeAction):
    action_type = "switch_scene"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        target_scene = action.get("scene", "").strip().lower()
        matched_key = None
        for sname in getattr(app, "scene_names", []):
            if (
                target_scene == sname.lower()
                or f"({target_scene})" in sname.lower()
                or target_scene in sname.lower()
            ):
                matched_key = sname
                break
        if matched_key:
            from contextlib import nullcontext
            scope_fn = getattr(app, "bridge_loading_scope", None)
            ctx = scope_fn(f"Switching to '{matched_key}'...", "Building scene...") if callable(scope_fn) else nullcontext()
            with ctx:
                if action.get("reset_camera", False):
                    app.on_scene_changed(None, matched_key, None, reset_camera=True)
                else:
                    app.on_scene_changed(None, matched_key, None)
            print(f"[CollabBridge] Switched active scene to '{matched_key}'")
        else:
            print(f"[CollabBridge] Scene '{action.get('scene')}' not found among {app.scene_names}")
