"""Set active viewport tool mode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SetToolModeAction(BridgeAction):
    action_type = "set_tool_mode"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        mode = action.get("mode", "select")
        if hasattr(app, "renderer"):
            app.renderer.set_tool_mode(mode)
            app.status_message = f"Tool Mode: {mode.capitalize()}"
            print(f"[CollabBridge] Tool mode set to '{mode}'")
