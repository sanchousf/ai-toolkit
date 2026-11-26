"""Set active scratchpad stroke color or recolor an existing stroke."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class SetStrokeColorAction(BridgeAction):
    action_type = "set_stroke_color"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        c_val = action.get("color", "yellow")
        s_idx = action.get("stroke_index")
        if hasattr(app, "renderer") and hasattr(app.renderer, "scratchpad"):
            sp = app.renderer.scratchpad
            if s_idx is not None:
                sp.recolor_stroke(int(s_idx), c_val)
                print(f"[CollabBridge] Recolored stroke {s_idx} to {c_val}")
            else:
                new_col = sp.set_color(c_val)
                print(f"[CollabBridge] Set active stroke color to '{sp.active_color_name}' ({new_col})")
            if hasattr(app, "_sync_scratchpad_color_ui"):
                app._sync_scratchpad_color_ui()
            app.renderer.mark_dirty(False)
