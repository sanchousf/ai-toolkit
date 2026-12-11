"""Viewport, Settings & Diagnostics panel group."""

from __future__ import annotations

from ..base import PanelGroup


class SettingsPanel(PanelGroup):
    """Top-level panel for Camera & Display, Editor Settings, Statistics, and Status."""

    panel_tag = "panel_settings"
    panel_title = "Viewport, Settings & Diagnostics"
    panel_order = 50
    default_open = True


__all__ = ["SettingsPanel"]
