"""Show or hide a named object in the active scene model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SetVisibilityAction(BridgeAction):
    action_type = "set_visibility"
    aliases = ("set_visible", "hide_object", "show_object")

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        atype = action.get("type")
        target_name = action.get("name", "").strip().lower()
        vis = action.get("visible", True if atype == "show_object" else False)
        model = self.get_active_model(bridge)
        if model is not None:
            found_obj = bridge._find_object_by_name(model, target_name)
            if found_obj is not None:
                found_obj.visible = vis
                if hasattr(app, "_toggle_object_visibility"):
                    try:
                        app._toggle_object_visibility(found_obj, visible=vis)
                    except Exception:
                        pass
                print(f"[CollabBridge] Set visibility of '{getattr(found_obj, 'name', target_name)}' to {vis}")
            else:
                print(f"[CollabBridge] Object matching '{target_name}' not found for visibility change")
