"""Reload the active scene from disk or memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class ReloadAction(BridgeAction):
    action_type = "reload"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        from contextlib import nullcontext
        force = action.get("force", True)
        reset_cam = action.get("reset_camera", False)
        app = bridge.app
        active_name = getattr(app, "active_scene_name", "scene")
        scope_fn = getattr(app, "bridge_loading_scope", None)
        ctx = scope_fn(f"Reloading '{active_name}'...", "Reloading script & geometry...") if callable(scope_fn) else nullcontext()
        with ctx:
            app.reload_active_scene(force_file_reload=force, reset_camera=reset_cam)
        print(f"[CollabBridge] Reloaded active scene (force={force}, reset_camera={reset_cam})")
