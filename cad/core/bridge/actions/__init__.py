"""
CollabBridge queued action discovery and registry.

Every module in this package (except ``base`` and private ``_*`` modules) defines
a concrete :class:`BridgeAction` subclass. ``get_action_map()`` discovers all
actions automatically and maps each action's primary type and aliases to its
handler instance.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Dict, List, Optional, Type

from .base import BridgeAction

_ACTION_MAP_CACHE: Optional[Dict[str, BridgeAction]] = None


def discover_action_classes() -> List[Type[BridgeAction]]:
    """Discover all concrete BridgeAction subclasses defined in this package."""
    classes: List[Type[BridgeAction]] = []
    seen: set[Type[BridgeAction]] = set()

    for module_info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if module_info.name.startswith("_") or module_info.name == "base":
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BridgeAction)
                and obj is not BridgeAction
                and not inspect.isabstract(obj)
                and obj.__module__ == module.__name__
                and obj not in seen
            ):
                seen.add(obj)
                classes.append(obj)

    return classes


def build_action_map() -> Dict[str, BridgeAction]:
    """Instantiate all discovered actions and build a type/alias -> action map."""
    action_map: Dict[str, BridgeAction] = {}
    for action_cls in discover_action_classes():
        instance = action_cls()
        for atype in action_cls.all_types():
            if atype in action_map:
                existing = type(action_map[atype]).__name__
                raise ValueError(
                    f"Duplicate bridge action type '{atype}' "
                    f"registered by {action_cls.__name__} and {existing}"
                )
            action_map[atype] = instance
    return action_map


def get_action_map(refresh: bool = False) -> Dict[str, BridgeAction]:
    """Return a map of every bridge action type and alias to its BridgeAction instance."""
    global _ACTION_MAP_CACHE
    if _ACTION_MAP_CACHE is None or refresh:
        _ACTION_MAP_CACHE = build_action_map()
    return dict(_ACTION_MAP_CACHE)


__all__ = [
    "BridgeAction",
    "discover_action_classes",
    "build_action_map",
    "get_action_map",
]
