"""Auto-orient the active model for optimal 3D printing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class AutoOrientAction(BridgeAction):
    action_type = "auto_orient"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        bed = action.get("bed_spec", "bambu")
        model = self.get_active_model(bridge)
        if model is not None:
            from ...analysis import find_optimal_print_orientation

            _, new_model, report = find_optimal_print_orientation(model, bed_spec=bed)
            if app and app.active_scene:
                app.active_scene.model = new_model
            if hasattr(app, "renderer"):
                app.renderer.mark_dirty(reload_geometry=True)
            if hasattr(app, "rebuild_scene_objects_tree"):
                app.rebuild_scene_objects_tree(new_model)
            print(f"[CollabBridge] Auto-oriented model. Overhang area: {report.overhang_area_mm2:.1f} mm²")
