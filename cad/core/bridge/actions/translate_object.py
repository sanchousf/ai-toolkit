"""Translate the selected or named object."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class TranslateObjectAction(BridgeAction):
    action_type = "translate_object"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        import numpy as np

        app = bridge.app
        target_obj = self.resolve_target_object(bridge, action.get("name"))
        if target_obj is not None:
            delta = np.array(action.get("delta", [0, 0, 0]), dtype=np.float32)
            target_obj.position = np.array(target_obj.position, dtype=np.float32) + delta
            if hasattr(app, "renderer"):
                app.renderer.refresh_selected_object_transform()
                app.renderer.mark_dirty(reload_geometry=True)
            print(f"[CollabBridge] Translated '{getattr(target_obj, 'name', '')}' by {delta}")
