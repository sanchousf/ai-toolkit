"""Clear all active 3D viewport measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class ClearMeasurementsAction(BridgeAction):
    action_type = "clear_measurements"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        if hasattr(app, "renderer") and hasattr(app.renderer, "measure_tool"):
            app.renderer.measure_tool.clear()
            app.renderer.mark_dirty(False)
            print("[CollabBridge] Cleared all measurements")
