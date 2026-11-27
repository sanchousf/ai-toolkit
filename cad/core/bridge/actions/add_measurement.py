"""Add a 3D point-to-point measurement in the viewport."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class AddMeasurementAction(BridgeAction):
    action_type = "add_measurement"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        import numpy as np

        app = bridge.app
        if hasattr(app, "renderer") and hasattr(app.renderer, "measure_tool"):
            p1 = np.array(action.get("point1", [0, 0, 0]), dtype=np.float32)
            p2 = np.array(action.get("point2", [0, 0, 0]), dtype=np.float32)
            app.renderer.measure_tool.add_measurement(p1, p2)
            app.renderer.mark_dirty(False)
            print(f"[CollabBridge] Added measurement between {p1} and {p2}")
