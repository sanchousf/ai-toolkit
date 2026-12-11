"""Workspace & Files panel group."""

from __future__ import annotations

from ..base import PanelGroup


class WorkspacePanel(PanelGroup):
    """Top-level panel for scene selection and multi-format file management."""

    panel_tag = "panel_workspace"
    panel_title = "Workspace & Files"
    panel_order = 10
    default_open = True


__all__ = ["WorkspacePanel"]
