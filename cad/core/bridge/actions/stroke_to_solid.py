"""Sweep a scratchpad stroke into a solid CADPart and add it to the scene."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class StrokeToSolidAction(BridgeAction):
    action_type = "stroke_to_solid"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        idx = action.get("stroke_index", -1)
        radius = action.get("radius", 2.5)
        segments = action.get("segments", 16)
        if hasattr(app, "renderer") and hasattr(app.renderer, "scratchpad"):
            solid = app.renderer.scratchpad.stroke_to_sweep(idx, radius=radius, segments=segments)
            if solid:
                model = self.get_active_model(bridge)
                if model is not None and hasattr(model, "add"):
                    model.add(solid)
                if hasattr(app, "renderer"):
                    app.renderer.mark_dirty(reload_geometry=True)
                if hasattr(app, "rebuild_scene_objects_tree"):
                    app.rebuild_scene_objects_tree(model)
                if hasattr(app, "update_stats_ui"):
                    app.update_stats_ui()
                print(f"[CollabBridge] Swept stroke {idx} to solid CADPart '{solid.name}'")
