"""Properties panel container with two-level auto-discovery (Panels -> Sections).

Each subpackage inside ``cad/viewer/panels/`` (e.g. ``workspace/``, ``scene/``,
``tools/``, ``inspection/``, ``settings/``) defines a :class:`PanelGroup` in its
``__init__.py`` and one or more :class:`PanelSection` modules inside that folder.

- Panels are auto-discovered and sorted by ``(panel_order, __name__)``.
- Sections inside each panel are auto-discovered and sorted by ``(section_order, __name__)``.
- Both panels and their inner sections are independently foldable via DearPyGui
  collapsing headers, and both levels' open/folded states are persisted automatically
  in editor settings (``panel_sections``). Folding a panel preserves each inner
  section's open/folded state when the panel is unfolded again.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Dict, List, Optional, Tuple, Type

from cad.viewer._compat import dpg
from .base import PanelGroup, PanelSection

_CACHED_PANEL_GROUPS: Optional[Tuple[Tuple[Type[PanelGroup], Tuple[Type[PanelSection], ...]], ...]] = None


def discover_panel_groups(
    *,
    force_refresh: bool = False,
) -> Tuple[Tuple[Type[PanelGroup], Tuple[Type[PanelSection], ...]], ...]:
    """Discover all ``(PanelGroup, (PanelSection, ...))`` pairs from subpackages,
    sorted by ``panel_order`` and inner ``section_order``.
    """
    global _CACHED_PANEL_GROUPS
    if _CACHED_PANEL_GROUPS is not None and not force_refresh:
        return _CACHED_PANEL_GROUPS

    discovered: List[Tuple[Type[PanelGroup], Tuple[Type[PanelSection], ...]]] = []

    for pkg_info in pkgutil.iter_modules(__path__):
        if not pkg_info.ispkg or pkg_info.name.startswith("_"):
            continue
        pkg = importlib.import_module(f"{__name__}.{pkg_info.name}")

        panel_cls: Optional[Type[PanelGroup]] = None
        for _, obj in inspect.getmembers(pkg, inspect.isclass):
            if issubclass(obj, PanelGroup) and obj is not PanelGroup and obj.__module__ == pkg.__name__:
                panel_cls = obj
                break
        if panel_cls is None:
            continue

        sections: List[Type[PanelSection]] = []
        seen_sections: set[Type[PanelSection]] = set()
        pkg_path = getattr(pkg, "__path__", None)
        if pkg_path is not None:
            for mod_info in pkgutil.iter_modules(pkg_path):
                if mod_info.name.startswith("_"):
                    continue
                mod = importlib.import_module(f"{pkg.__name__}.{mod_info.name}")
                for _, obj in inspect.getmembers(mod, inspect.isclass):
                    if (
                        issubclass(obj, PanelSection)
                        and obj is not PanelSection
                        and obj.__module__ == mod.__name__
                        and obj not in seen_sections
                    ):
                        seen_sections.add(obj)
                        sections.append(obj)

        sections.sort(key=lambda cls: (int(cls.section_order), cls.__name__))
        discovered.append((panel_cls, tuple(sections)))

    discovered.sort(key=lambda item: (int(item[0].panel_order), item[0].__name__))
    _CACHED_PANEL_GROUPS = tuple(discovered)
    return _CACHED_PANEL_GROUPS


def discover_panel_sections(*, force_refresh: bool = False) -> Tuple[Type[PanelSection], ...]:
    """Return a flat, ordered tuple of all discovered :class:`PanelSection` subclasses."""
    result: List[Type[PanelSection]] = []
    for _, sections in discover_panel_groups(force_refresh=force_refresh):
        result.extend(sections)
    return tuple(result)


def get_panel_section_defaults(*, force_refresh: bool = False) -> Dict[str, bool]:
    """Collect default open/folded states for all foldable panels AND their inner sections."""
    defaults: Dict[str, bool] = {}
    for panel_cls, sections in discover_panel_groups(force_refresh=force_refresh):
        if panel_cls.panel_tag:
            defaults[str(panel_cls.panel_tag)] = bool(panel_cls.default_open)
        for section_cls in sections:
            headers = getattr(section_cls, "section_headers", None)
            if isinstance(headers, dict):
                for tag, is_open in headers.items():
                    defaults[str(tag)] = bool(is_open)
    return defaults


_DISCOVERED_SECTIONS = discover_panel_sections()
_DiscoveredSectionsBase = type("_DiscoveredSectionsBase", _DISCOVERED_SECTIONS, {})


class PropertiesPanelMixin(_DiscoveredSectionsBase):  # type: ignore[misc,valid-type]
    """Composite mixin assembling the properties panel from auto-discovered foldable panels and sections."""

    @staticmethod
    def _add_panel_divider() -> None:
        """Insert a consistent visual break between top-level foldable panels."""
        dpg.add_spacer(height=6)
        dpg.add_separator()
        dpg.add_spacer(height=4)

    def _setup_properties_panel(self) -> None:
        """Build the resizable, vertically & horizontally scrollable CAD properties panel."""
        panel_groups = discover_panel_groups()
        with dpg.child_window(
            tag="properties_panel",
            width=self.properties_panel_width,
            height=-1,
            border=True,
            horizontal_scrollbar=True,
        ):
            # Pinned top toolbar (Title, Undo/Redo, Scene Loading progress bar)
            if hasattr(self, "_setup_ui_top_toolbar"):
                self._setup_ui_top_toolbar()

            for idx, (panel_cls, sections) in enumerate(panel_groups):
                if idx > 0:
                    self._add_panel_divider()
                panel_label = panel_cls.panel_title or panel_cls.__name__
                panel_tag = panel_cls.panel_tag or f"panel_{panel_cls.__name__.lower()}"
                with dpg.collapsing_header(
                    label=panel_label,
                    tag=panel_tag,
                    default_open=bool(panel_cls.default_open),
                ):
                    with dpg.group(indent=8):
                        for section_cls in sections:
                            section_cls.build_section_ui(self)

        # Restore persisted folded/expanded states for all panels and inner sections
        self._apply_panel_sections_ui()


__all__ = [
    "PanelGroup",
    "PanelSection",
    "PropertiesPanelMixin",
    "discover_panel_groups",
    "discover_panel_sections",
    "get_panel_section_defaults",
]
