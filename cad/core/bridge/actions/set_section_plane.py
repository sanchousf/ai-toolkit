"""Enable, configure, or clear the viewport section clipping plane."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SetSectionPlaneAction(BridgeAction):
    action_type = "set_section_plane"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        enabled = bool(action.get("enabled", True))
        axis = action.get("axis", "Z")
        offset = float(action.get("offset", 0.0))
        flip = bool(action.get("flip", False))
        if hasattr(app, "renderer"):
            if enabled:
                app.renderer.set_clip_plane(axis=axis, offset=offset, flip=flip, enabled=True)
                print(f"[CollabBridge] Section plane enabled on axis {axis} at offset {offset:.2f} mm")
            else:
                app.renderer.clear_clip_plane()
                print("[CollabBridge] Section plane cleared")
