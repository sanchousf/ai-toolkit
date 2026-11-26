"""Execute a camera control action in the viewer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class CameraAction(BridgeAction):
    action_type = "camera"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        cam_action = action.get("action", "reset")
        if cam_action == "reset":
            bridge.app.reset_camera_callback()
        print(f"[CollabBridge] Camera action: {cam_action}")
