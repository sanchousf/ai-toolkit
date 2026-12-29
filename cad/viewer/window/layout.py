"""Main DearPyGui window, viewport panel, theme, and resize handling."""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import WORKSPACE_ROOT, dpg


class WindowLayoutMixin:
    """Main DearPyGui window, viewport panel, theme, and resize handling."""

    def setup_ui(self) -> None:
        """Construct Dear ImGui interface layout and widgets."""
        icon_file = self._setup_viewport()

        with dpg.window(tag="main_window", label="CAD Workspace", no_title_bar=True):
            with dpg.group(horizontal=True):
                self._setup_properties_panel()
                self._setup_properties_panel_splitter()
                self._setup_viewport_panel()

        # If initial scene UI ran before viewport_container existed (defer_initial_load=False),
        # re-materialize floating HUD panels now that viewport_container is ready.
        hud_mgr = getattr(self, "_scene_hud_manager", None)
        if hud_mgr is not None and any(p.get("panel_id") is None for p in getattr(hud_mgr, "_panels", [])):
            if dpg.does_item_exist("header_scene_controls"):
                dpg.delete_item("header_scene_controls", children_only=True)
                self._safe_setup_ui(self.active_scene, "header_scene_controls")

        self._setup_viewport_theme()
        self._setup_bridge_loading_popup()
        self._setup_input_handlers()
        self._setup_file_dialog()

        dpg.setup_dearpygui()
        if icon_file.is_file():
            try:
                dpg.set_viewport_small_icon(str(icon_file))
                dpg.set_viewport_large_icon(str(icon_file))
            except Exception:
                pass
        dpg.show_viewport()
        self._viewport_ready = True
        dpg.set_primary_window("main_window", True)
        try:
            dpg.render_dearpygui_frame()
        except Exception:
            pass

        self._apply_win32_window_icon_and_focus(icon_file)

        pending = getattr(self, "_pending_initial_scene_entry", None)
        if pending is not None:
            self._pending_initial_scene_entry = None
            self._apply_init_overrides_on_next_finalize = True
            pending_name, pending_entry = pending
            self._start_async_scene_load(
                pending_name,
                pending_entry,
                force_file_reload=False,
                reset_camera=True,
            )
            try:
                dpg.render_dearpygui_frame()
            except Exception:
                pass
        else:
            self._apply_initial_scene_state()

    def _setup_viewport(self) -> Path:
        """Initialize Win32 desktop/AppUserModelID, DPG context, fonts, and viewport."""
        if sys.platform == "win32":
            try:
                import ctypes
                user32 = ctypes.windll.user32
                DESKTOP_ALL = 0x1FF
                h_default = user32.OpenDesktopW("default", 0, False, DESKTOP_ALL)
                if h_default:
                    user32.SetThreadDesktop(h_default)
            except Exception:
                pass

        # Set explicit AppUserModelID BEFORE any GUI/COM context creation so Windows taskbar
        # groups this window under its own app identity instead of generic python.exe
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("sanchousf.ai_toolkit.cad")
            except Exception:
                pass

        dpg.create_context()
        self._dpg_context_ready = True
        if getattr(self, "renderer", None) is not None:
            self.renderer._dpg_context_ready = True
        self._setup_fonts()
        icon_file = WORKSPACE_ROOT / "assets" / ("app_icon.ico" if sys.platform == "win32" else "app_icon.png")
        viewport_kwargs: Dict[str, Any] = {
            "title": "3D CAD & Scene Viewer",
            "width": self.window_width,
            "height": self.window_height,
            "min_width": 900,
            "min_height": 600,
        }
        if icon_file.is_file():
            viewport_kwargs["small_icon"] = str(icon_file)
            viewport_kwargs["large_icon"] = str(icon_file)
        dpg.create_viewport(**viewport_kwargs)
        return icon_file

    def _setup_viewport_panel(self) -> None:
        """Build the right-hand 3D viewport container and drawlist."""
        with dpg.child_window(
            tag="viewport_container",
            width=-1,
            height=-1,
            border=True,
            no_scrollbar=True,
            no_scroll_with_mouse=True
        ):
            self.renderer.setup_drawlist("viewport_container")

    def _setup_viewport_theme(self) -> None:
        """Apply zero-padding theme to viewport container for a flush 3D canvas."""
        with dpg.theme() as viewport_theme:
            with dpg.theme_component(dpg.mvChildWindow):
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0)
        dpg.bind_item_theme("viewport_container", viewport_theme)

    def on_viewport_resize(self) -> None:
        """Instant responsive callback triggered continuously as the window border is dragged."""
        self.renderer.mark_dirty(reload_geometry=False)


__all__ = ["WindowLayoutMixin"]
