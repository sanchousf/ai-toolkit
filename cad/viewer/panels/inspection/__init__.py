"""Printability & Inspection panel group."""

from __future__ import annotations

from ..base import PanelGroup


class InspectionPanel(PanelGroup):
    """Top-level panel for 3D Printability Analysis and Live Cross-Section Slicing."""

    panel_tag = "panel_inspection"
    panel_title = "Printability & Inspection"
    panel_order = 40
    default_open = True


__all__ = ["InspectionPanel"]
