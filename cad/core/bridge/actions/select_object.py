"""Select a named object in the active scene model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SelectObjectAction(BridgeAction):
    action_type = "select_object"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        target_name = action.get("name", "").strip().lower()
        model = self.get_active_model(bridge)
        if model is not None:
            found_obj = bridge._find_object_by_name(model, target_name)
            if found_obj is not None:
                app.renderer.select_by_object(found_obj)
                if hasattr(app, "_sync_scene_tree_selection"):
                    app._sync_scene_tree_selection(found_obj)
                print(f"[CollabBridge] Selected object '{getattr(found_obj, 'name', target_name)}'")
            else:
                print(f"[CollabBridge] Object matching '{target_name}' not found in active model")
