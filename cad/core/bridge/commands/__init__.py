"""
CollabBridge CLI command discovery and registry.

Every module in this package (except ``base`` and private ``_*`` modules) defines
a concrete :class:`BridgeCommand` subclass. ``get_command_map()`` discovers all
commands automatically and maps each command's primary name and aliases to its
handler instance.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Dict, List, Optional, Type

from .base import BridgeCommand, CommandContext

_COMMAND_MAP_CACHE: Optional[Dict[str, BridgeCommand]] = None


def discover_command_classes() -> List[Type[BridgeCommand]]:
    """Discover all concrete BridgeCommand subclasses defined in this package."""
    classes: List[Type[BridgeCommand]] = []
    seen: set[Type[BridgeCommand]] = set()

    for module_info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if module_info.name.startswith("_") or module_info.name == "base":
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BridgeCommand)
                and obj is not BridgeCommand
                and not inspect.isabstract(obj)
                and obj.__module__ == module.__name__
                and obj not in seen
            ):
                seen.add(obj)
                classes.append(obj)

    return classes


def build_command_map() -> Dict[str, BridgeCommand]:
    """Instantiate all discovered commands and build a name/alias -> command map."""
    command_map: Dict[str, BridgeCommand] = {}
    for cmd_cls in discover_command_classes():
        instance = cmd_cls()
        for cmd_name in cmd_cls.all_names():
            if cmd_name in command_map:
                existing = type(command_map[cmd_name]).__name__
                raise ValueError(
                    f"Duplicate bridge command name '{cmd_name}' "
                    f"registered by {cmd_cls.__name__} and {existing}"
                )
            command_map[cmd_name] = instance
    return command_map


def get_command_map(refresh: bool = False) -> Dict[str, BridgeCommand]:
    """Return a map of every CLI command name and alias to its BridgeCommand instance."""
    global _COMMAND_MAP_CACHE
    if _COMMAND_MAP_CACHE is None or refresh:
        _COMMAND_MAP_CACHE = build_command_map()
    return dict(_COMMAND_MAP_CACHE)


__all__ = [
    "BridgeCommand",
    "CommandContext",
    "discover_command_classes",
    "build_command_map",
    "get_command_map",
]
