"""Centered loading popup for bridge-initiated scene changes and code pushes."""

from __future__ import annotations
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import dpg


class BridgePopupMixin:
    """Centered loading popup for bridge-initiated scene changes and code pushes."""

    def _setup_bridge_loading_popup(self) -> None:
        """Create a centered floating loading popup shown when CollabBridge switches, reloads, or pushes scene updates."""
        with dpg.window(
            tag="win_bridge_loading_popup",
            label="Bridge Loading",
            no_title_bar=True,
            no_resize=True,
            no_move=True,
            no_collapse=True,
            no_scrollbar=True,
            autosize=True,
            min_size=(380, 96),
            show=False,
        ):
            with dpg.group(horizontal=True):
                dpg.add_loading_indicator(
                    tag="spinner_bridge_loading",
                    circle_count=7,
                    radius=1.8,
                    speed=1.6,
                    color=(100, 210, 255, 255),
                    secondary_color=(50, 95, 130, 180),
                )
                dpg.add_text("Bridge: Updating scene...", tag="text_bridge_loading_title", color=(100, 210, 255, 255))
            dpg.add_spacer(height=4)
            dpg.add_progress_bar(
                tag="progress_bridge_loading",
                default_value=0.0,
                overlay="Building geometry...",
                width=-1,
            )
            dpg.add_spacer(height=2)
            dpg.add_text("Elapsed: 0.0s", tag="text_bridge_loading_elapsed", color=(180, 195, 215, 255))

    def begin_bridge_loading(self, title: str, stage: str = "Building geometry...") -> None:
        """Show the centered bridge loading popup and pump one frame so it appears immediately."""
        self._bridge_loading_active = True
        self._bridge_loading_title = str(title)
        self._bridge_loading_start_time = time.perf_counter()
        self.update_bridge_loading(progress=None, stage=stage, pump_frame=True)

    def update_bridge_loading(
        self,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        pump_frame: bool = True,
    ) -> None:
        """Update the bridge loading popup progress/stage and optionally render a DPG frame."""
        if not getattr(self, "_gui_running", False):
            return
        try:
            elapsed_s = max(0.0, time.perf_counter() - getattr(self, "_bridge_loading_start_time", time.perf_counter()))
            elapsed_txt = f"{elapsed_s:.1f}s"
            stage_txt = str(stage).strip() if stage else "Building geometry..."
            if progress is None:
                bar_val = 0.15 + 0.70 * 0.5 * (1.0 - math.cos(elapsed_s * 3.0))
                overlay_txt = stage_txt
            else:
                bar_val = float(max(0.0, min(1.0, progress)))
                overlay_txt = f"{int(round(bar_val * 100))}%  {stage_txt}"

            if dpg.does_item_exist("win_bridge_loading_popup"):
                try:
                    vw = int(dpg.get_viewport_client_width() or self.window_width)
                    vh = int(dpg.get_viewport_client_height() or self.window_height)
                    panel_w = int(getattr(self, "properties_panel_width", 380)) + 12
                    cur_w = int(dpg.get_item_width("win_bridge_loading_popup") or 0)
                    cur_h = int(dpg.get_item_height("win_bridge_loading_popup") or 0)
                    box_w = cur_w if cur_w >= 200 else 380
                    box_h = cur_h if cur_h >= 60 else 112
                    px = max(panel_w + 16, panel_w + (vw - panel_w - box_w) // 2)
                    py = max(24, (vh - box_h) // 2)
                    dpg.configure_item("win_bridge_loading_popup", pos=(px, py), show=True)
                except Exception:
                    dpg.configure_item("win_bridge_loading_popup", show=True)
            if dpg.does_item_exist("text_bridge_loading_title"):
                dpg.set_value("text_bridge_loading_title", f"Bridge: {self._bridge_loading_title}")
            if dpg.does_item_exist("progress_bridge_loading"):
                dpg.set_value("progress_bridge_loading", bar_val)
                dpg.configure_item("progress_bridge_loading", overlay=overlay_txt)
            if dpg.does_item_exist("text_bridge_loading_elapsed"):
                dpg.set_value("text_bridge_loading_elapsed", f"Elapsed: {elapsed_txt}")
            if pump_frame:
                dpg.render_dearpygui_frame()
        except Exception:
            pass

    def end_bridge_loading(self) -> None:
        """Hide the centered bridge loading popup."""
        self._bridge_loading_active = False
        if not getattr(self, "_gui_running", False):
            return
        try:
            if dpg.does_item_exist("win_bridge_loading_popup"):
                dpg.configure_item("win_bridge_loading_popup", show=False)
        except Exception:
            pass

    def bridge_loading_scope(self, title: str, stage: str = "Building geometry..."):
        """Context manager showing the bridge loading popup and binding real scene progress updates."""
        from contextlib import contextmanager
        from cad.scene.base import bind_scene_progress_callback

        @contextmanager
        def _ctx():
            self.begin_bridge_loading(title=title, stage=stage)
            try:
                with bind_scene_progress_callback(
                    lambda p, s: self.update_bridge_loading(progress=p, stage=s, pump_frame=True)
                ):
                    yield
            finally:
                self.end_bridge_loading()

        return _ctx()


__all__ = ["BridgePopupMixin"]
