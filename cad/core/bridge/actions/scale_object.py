"""Scale the selected or named object."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class ScaleObjectAction(BridgeAction):
    action_type = "scale_object"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        import numpy as np

        app = bridge.app
        target_obj = self.resolve_target_object(bridge, action.get("name"))
        if target_obj is not None:
            factor = action.get("scale", [1, 1, 1])
            if isinstance(factor, (int, float)):
                factor = [factor, factor, factor]
            scale_vec = np.array(factor, dtype=np.float32)
            target_obj.scale = np.array(target_obj.scale, dtype=np.float32) * scale_vec
            if hasattr(app, "renderer"):
                app.renderer.refresh_selected_object_transform()
                app.renderer.mark_dirty(reload_geometry=True)
            print(f"[CollabBridge] Scaled '{getattr(target_obj, 'name', '')}' by {scale_vec}")
