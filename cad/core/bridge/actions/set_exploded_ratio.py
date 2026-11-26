"""Update assembly exploded view ratio."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SetExplodedRatioAction(BridgeAction):
    action_type = "set_exploded_ratio"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        ratio = float(action.get("ratio", 0.0))
        model = self.get_active_model(bridge)
        if model is not None and hasattr(model, "set_exploded_ratio"):
            model.set_exploded_ratio(ratio)
        elif hasattr(app.active_scene, "set_exploded_ratio"):
            app.active_scene.set_exploded_ratio(ratio)
        if hasattr(app, "renderer"):
            app.renderer.mark_dirty(reload_geometry=True)
        print(f"[CollabBridge] Updated assembly exploded ratio: {ratio:.2f}")
