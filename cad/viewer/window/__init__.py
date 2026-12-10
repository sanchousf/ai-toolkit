"""Viewer window, viewport, fonts, splitter, bridge popup, input handlers, and Win32 helpers."""

from __future__ import annotations

from .bridge_popup import BridgePopupMixin
from .fonts import FontsMixin
from .input_handlers import InputHandlersMixin
from .layout import WindowLayoutMixin
from .splitter import PanelSplitterMixin
from .win32_window import Win32WindowMixin


class ViewerWindowMixin(
    WindowLayoutMixin,
    FontsMixin,
    PanelSplitterMixin,
    BridgePopupMixin,
    InputHandlersMixin,
    Win32WindowMixin,
):
    """Composite mixin combining all main-window and viewport setup/handlers."""


__all__ = [
    "ViewerWindowMixin",
    "WindowLayoutMixin",
    "FontsMixin",
    "PanelSplitterMixin",
    "BridgePopupMixin",
    "InputHandlersMixin",
    "Win32WindowMixin",
]
