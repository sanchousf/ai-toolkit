"""Draggable horizontal splitter for resizing the properties panel."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import dpg


class PanelSplitterMixin:
    """Draggable horizontal splitter for resizing the properties panel."""

    def _setup_properties_panel_splitter(self) -> None:
        """Create a draggable vertical splitter handle between the properties panel and 3D viewport."""
        dpg.add_button(
            label="",
            tag="properties_panel_splitter",
            width=6,
            height=-1,
        )
        with dpg.tooltip("properties_panel_splitter"):
            dpg.add_text("Drag to resize")
        with dpg.theme() as splitter_theme:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (52, 56, 66, 200))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (90, 165, 245, 240))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (115, 190, 255, 255))
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 2)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
        dpg.bind_item_theme("properties_panel_splitter", splitter_theme)

    def _get_properties_panel_inner_width(self, margin: int = 32, min_width: int = 120) -> int:
        """Return the visible inner width of the properties panel (independent of horizontal scroll)."""
        panel_w = int(getattr(self, "properties_panel_width", 380))
        return max(int(min_width), panel_w - int(margin))

    def _register_responsive_width(self, tag: str, *, margin: int = 32, min_width: int = 120) -> int:
        """Register a widget tag to track the visible width of the properties panel on resize."""
        registry = getattr(self, "_responsive_panel_items", None)
        if not isinstance(registry, dict):
            registry = {}
            self._responsive_panel_items = registry
        registry[str(tag)] = (int(margin), int(min_width))
        return self._get_properties_panel_inner_width(margin=margin, min_width=min_width)

    def _register_responsive_wrap(self, tag: str, *, margin: int = 36, min_width: int = 120) -> int:
        """Register a text widget tag so its word-wrap width tracks panel growth AND shrinkage."""
        registry = getattr(self, "_responsive_wrap_items", None)
        if not isinstance(registry, dict):
            registry = {}
            self._responsive_wrap_items = registry
        registry[str(tag)] = (int(margin), int(min_width))
        return self._get_properties_panel_inner_width(margin=margin, min_width=min_width)

    def _resize_badge_box(
        self,
        box_tag: str,
        text_tags: Sequence[str],
        *,
        margin: int = 28,
        pad_x: int = 20,
        pad_y: int = 18,
        min_width: int = 160,
    ) -> None:
        """Fit a bordered badge child_window's width, text word-wrap, and height snugly to all lines."""
        if not getattr(self, "_dpg_context_ready", False):
            return
        if not dpg.does_item_exist(box_tag):
            return
        box_w = self._get_properties_panel_inner_width(margin=margin, min_width=min_width)
        inner_w = max(100, box_w - int(pad_x))
        total_h = 0.0
        n_visible = 0
        for ttag in text_tags:
            if not dpg.does_item_exist(ttag):
                continue
            try:
                msg = str(dpg.get_value(ttag) or "")
            except Exception:
                msg = ""
            if not msg:
                continue
            n_visible += 1
            line_h = 18.0
            lines = 0
            for para in (msg.splitlines() or [""]):
                words = para.split()
                if not words:
                    lines += 1
                    continue
                cur = words[0]
                for word in words[1:]:
                    cand = f"{cur} {word}"
                    try:
                        sz = dpg.get_text_size(cand)
                        cand_w = float(sz[0]) if sz and sz[0] > 0 else len(cand) * 7.8
                        if sz and sz[1] > 0:
                            line_h = max(line_h, float(sz[1]) + 3.0)
                    except Exception:
                        cand_w = len(cand) * 7.8
                    if cand_w <= inner_w:
                        cur = cand
                    else:
                        lines += 1
                        cur = word
                # Also account for a single long unbroken token (e.g. a file path)
                try:
                    sz_cur = dpg.get_text_size(cur)
                    cur_w = float(sz_cur[0]) if sz_cur and sz_cur[0] > 0 else len(cur) * 7.8
                    if sz_cur and sz_cur[1] > 0:
                        line_h = max(line_h, float(sz_cur[1]) + 3.0)
                except Exception:
                    cur_w = len(cur) * 7.8
                lines += max(1, int((cur_w + inner_w - 1) // inner_w))
            total_h += max(1, lines) * line_h
            try:
                dpg.configure_item(ttag, wrap=inner_w)
            except Exception:
                pass
        if n_visible > 1:
            total_h += (n_visible - 1) * 4.0
        target_h = max(36, int(round(total_h + pad_y)))
        try:
            dpg.configure_item(box_tag, width=box_w, height=target_h)
        except Exception:
            pass

    def _resize_security_badge_box(self) -> None:
        """Fit the Security & Signature badge box height and wrap to its current text."""
        self._resize_badge_box(
            "box_security_badge",
            ("text_security_badge_title", "text_security_signature"),
            margin=28,
            pad_x=22,
            pad_y=16,
            min_width=160,
        )

    def _sync_responsive_panel_widths(self) -> None:
        """Update all registered responsive widths, word-wrap widths, and auto-height badges."""
        registry = getattr(self, "_responsive_panel_items", None)
        if isinstance(registry, dict):
            for tag, (margin, min_width) in list(registry.items()):
                target_w = self._get_properties_panel_inner_width(margin=margin, min_width=min_width)
                try:
                    if dpg.does_item_exist(tag):
                        dpg.configure_item(tag, width=target_w)
                except Exception:
                    pass
        wrap_reg = getattr(self, "_responsive_wrap_items", None)
        if isinstance(wrap_reg, dict):
            for tag, (margin, min_width) in list(wrap_reg.items()):
                target_w = self._get_properties_panel_inner_width(margin=margin, min_width=min_width)
                try:
                    if dpg.does_item_exist(tag):
                        dpg.configure_item(tag, wrap=target_w)
                except Exception:
                    pass
        self._resize_security_badge_box()
        if hasattr(self, "_resize_sandbox_warning_box"):
            try:
                self._resize_sandbox_warning_box()
            except Exception:
                pass

    def set_properties_panel_width(self, width: int) -> int:
        """Clamp and apply a new width (in pixels) to the resizable properties panel."""
        try:
            vw = int(dpg.get_viewport_client_width() or self.window_width) if getattr(self, "_gui_running", False) else int(self.window_width)
        except Exception:
            vw = int(getattr(self, "window_width", 1280))
        min_w = int(getattr(self, "_properties_panel_min_width", 220))
        max_w = max(min_w + 100, int(vw * 0.65))
        clamped = int(max(min_w, min(max_w, int(width))))
        self.properties_panel_width = clamped
        if getattr(self, "_gui_running", False):
            try:
                if dpg.does_item_exist("properties_panel"):
                    dpg.configure_item("properties_panel", width=clamped)
            except Exception:
                pass
            self._sync_responsive_panel_widths()
        if getattr(self, "renderer", None) is not None:
            self.renderer.mark_dirty(reload_geometry=False)
        return clamped

    def _on_splitter_mouse_down(self, sender: Any = None, app_data: Any = None) -> None:
        try:
            if dpg.does_item_exist("properties_panel_splitter") and dpg.is_item_hovered("properties_panel_splitter"):
                self._is_resizing_properties_panel = True
                if getattr(self, "renderer", None) is not None:
                    self.renderer._splitter_resizing = True
        except Exception:
            pass

    def _on_splitter_mouse_move(self, sender: Any = None, app_data: Any = None) -> None:
        if not getattr(self, "_is_resizing_properties_panel", False):
            return
        try:
            if not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
                self._is_resizing_properties_panel = False
                if getattr(self, "renderer", None) is not None:
                    self.renderer._splitter_resizing = False
                return
            mx = float(dpg.get_mouse_pos(local=False)[0])
            # Account for main window left padding (~8px) so panel edge tracks cursor accurately
            self.set_properties_panel_width(int(round(mx - 8.0)))
        except Exception:
            self._is_resizing_properties_panel = False
            if getattr(self, "renderer", None) is not None:
                self.renderer._splitter_resizing = False

    def _on_splitter_mouse_up(self, sender: Any = None, app_data: Any = None) -> None:
        self._is_resizing_properties_panel = False
        if getattr(self, "renderer", None) is not None:
            self.renderer._splitter_resizing = False


__all__ = ["PanelSplitterMixin"]
