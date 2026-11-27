"""Convert a scratchpad stroke into a PolylineModel and add it to the scene."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class StrokeToPolylineAction(BridgeAction):
    action_type = "stroke_to_polyline"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        idx = action.get("stroke_index", -1)
        thickness = action.get("thickness", 1.5)
        if hasattr(app, "renderer") and hasattr(app.renderer, "scratchpad"):
            poly = app.renderer.scratchpad.stroke_to_polyline(idx, thickness=thickness)
            if poly:
                model = self.get_active_model(bridge)
                if model is not None and hasattr(model, "add"):
                    model.add(poly)
                if hasattr(app, "renderer"):
                    app.renderer.mark_dirty(reload_geometry=True)
                if hasattr(app, "rebuild_scene_objects_tree"):
                    app.rebuild_scene_objects_tree(model)
                if hasattr(app, "update_stats_ui"):
                    app.update_stats_ui()
                print(f"[CollabBridge] Converted stroke {idx} to PolylineModel '{poly.name}'")
