"""Scene & Selection panel group."""

from __future__ import annotations

from ..base import PanelGroup


class ScenePanel(PanelGroup):
    """Top-level panel for Scene Objects tree, Selected Object Properties, and Scene Controls."""

    panel_tag = "panel_scene"
    panel_title = "Scene & Selection"
    panel_order = 20
    default_open = True


__all__ = ["ScenePanel"]
