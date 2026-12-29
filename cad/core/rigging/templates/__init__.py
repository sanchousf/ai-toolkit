"""
Auto-discovering package of Composable Auto-Rig Templates.

Every sibling ``*.py`` module (excluding ``base.py`` and ``__init__.py``) is imported
automatically on package load so body-part and creature templates register themselves
into ``RIG_TEMPLATES``.
"""

from __future__ import annotations

import importlib
import pkgutil

from .base import (
    RIG_TEMPLATES,
    RigTemplate,
    RigTemplateNode,
    TemplateRegistry,
    build_chain,
    register_template,
    resolve_template,
    templates,
)


def _discover_builtin_templates() -> None:
    """Import parts first, then all sibling creature template modules."""
    importlib.import_module(f"{__name__}.parts")
    for mod_info in pkgutil.iter_modules(__path__):
        if mod_info.name.startswith("_") or mod_info.name in ("base", "parts"):
            continue
        importlib.import_module(f"{__name__}.{mod_info.name}")


_discover_builtin_templates()


__all__ = [
    "RIG_TEMPLATES",
    "RigTemplate",
    "RigTemplateNode",
    "TemplateRegistry",
    "build_chain",
    "register_template",
    "resolve_template",
    "templates",
]
