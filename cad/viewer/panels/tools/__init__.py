"""Modeling & Editing Tools panel group."""

from __future__ import annotations

from ..base import PanelGroup


class ToolsPanel(PanelGroup):
    """Top-level panel for CAD Tools, Scratchpad, Remeshing, and Skeletal Rigging."""

    panel_tag = "panel_tools"
    panel_title = "Modeling & Editing Tools"
    panel_order = 30
    default_open = True


__all__ = ["ToolsPanel"]
