"""Clear the currently selected object in the viewer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class DeselectAction(BridgeAction):
    action_type = "deselect"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        bridge.app.deselect_object()
        print("[CollabBridge] Deselected active object")
