"""
Base abstractions for CollabBridge queued viewer actions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Optional, Tuple

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class BridgeAction(ABC):
    """Base class implemented by every CollabBridge main-thread viewer action."""

    action_type: ClassVar[str]
    aliases: ClassVar[Tuple[str, ...]] = ()

    @classmethod
    def all_types(cls) -> Tuple[str, ...]:
        """Return primary action type followed by all aliases."""
        return (cls.action_type, *cls.aliases)

    @staticmethod
    def get_active_model(bridge: CollabBridge) -> Optional[Any]:
        """Return active scene model from the viewer app if available."""
        app = bridge.app
        if app and getattr(app, "active_scene", None):
            return app.active_scene.get_model()
        return None

    @staticmethod
    def resolve_target_object(bridge: CollabBridge, target_name: Optional[str]) -> Optional[Any]:
        """Resolve a named object in the active model, falling back to the selected object."""
        app = bridge.app
        target_obj = app.renderer.selected_object if app and hasattr(app, "renderer") else None
        model = BridgeAction.get_active_model(bridge)
        if target_name and model is not None:
            found = bridge._find_object_by_name(model, target_name)
            if found is not None:
                target_obj = found
        return target_obj

    @abstractmethod
    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        """Execute this action on the CAD Viewer main GUI thread."""
