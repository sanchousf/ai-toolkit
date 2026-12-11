"""Base classes for auto-discovered foldable panels and their inner sections."""

from __future__ import annotations

from typing import ClassVar, Dict


class PanelGroup:
    """Base class for a top-level foldable panel folder under ``cad/viewer/panels/``.

    Each panel subpackage (e.g. ``workspace/``, ``scene/``, ``tools/``,
    ``inspection/``, ``settings/``) defines one :class:`PanelGroup` subclass in
    its ``__init__.py``. All :class:`PanelSection` subclasses in modules inside
    that folder are automatically discovered, ordered by ``section_order``, and
    rendered inside this panel's collapsible header.
    """

    panel_tag: ClassVar[str] = ""
    panel_title: ClassVar[str] = ""
    panel_order: ClassVar[int] = 100
    default_open: ClassVar[bool] = True


class PanelSection:
    """Base class for a foldable section inside a :class:`PanelGroup` folder.

    Subclasses placed inside a panel subpackage are automatically discovered,
    ordered by ``section_order`` within their parent panel, and have their
    ``section_headers`` open/folded defaults persisted in editor settings.
    """

    section_order: ClassVar[int] = 100
    section_headers: ClassVar[Dict[str, bool]] = {}

    def build_section_ui(self) -> None:
        """Build this section's DearPyGui widgets inside its parent panel."""
        raise NotImplementedError


__all__ = ["PanelGroup", "PanelSection"]
