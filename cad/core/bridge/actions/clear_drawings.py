"""Clear all 3D scratchpad drawn annotations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class ClearDrawingsAction(BridgeAction):
    action_type = "clear_drawings"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        if hasattr(app, "renderer") and hasattr(app.renderer, "scratchpad"):
            app.renderer.scratchpad.clear()
            app.renderer.mark_dirty(False)
            if hasattr(app, "_sync_scratchpad_ui"):
                app._sync_scratchpad_ui()
            print("[CollabBridge] Cleared all scratchpad drawings")
