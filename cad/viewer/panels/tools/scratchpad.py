"""3D Scratchpad Drawing & Annotations section and stroke conversion callbacks."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.geometry import ObjectGroup
from cad.viewer._compat import dpg
from ..base import PanelSection


class ScratchpadPanelMixin(PanelSection):
    """3D Scratchpad Drawing & Annotations section and stroke conversion callbacks."""
    section_order = 20
    section_headers = {"header_scratchpad": True}

    def build_section_ui(self) -> None:
        self._setup_ui_scratchpad()

    def _setup_ui_scratchpad(self) -> None:
        """Build Scratchpad / 3D Polyline Annotations panel."""
        with dpg.collapsing_header(label="✏  Scratchpad / Annotations", tag="header_scratchpad", default_open=True):
            dpg.add_text(
                "Ctrl+Left Drag: draw 3D polylines | Ctrl+Right Drag: erase individual strokes.",
                tag="text_scratchpad_tip",
                color=(170, 190, 215, 255),
                wrap=self._register_responsive_wrap("text_scratchpad_tip"),
            )
            with dpg.group(horizontal=True):
                dpg.add_text("Strokes: 0", tag="text_scratchpad_count", color=(255, 220, 100, 255))
                dpg.add_button(label="Clear All", callback=self._on_clear_scratchpad_clicked)
                dpg.add_button(label="Undo (Ctrl+Z)", callback=self._on_undo_scratchpad_clicked)

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Eraser Mode",
                    tag="chk_scratchpad_eraser",
                    default_value=False,
                    callback=lambda s, v: (
                        self.renderer.scratchpad.set_eraser_mode(bool(v)),
                        self.renderer.mark_dirty(False),
                    )
                )
                dpg.add_text("Radius:", color=(180, 200, 220, 255))
                dpg.add_slider_float(
                    tag="sld_scratchpad_eraser_size",
                    default_value=float(getattr(self.renderer.scratchpad, "eraser_radius_px", 14.0)),
                    min_value=6.0,
                    max_value=36.0,
                    format="%.0f px",
                    width=120,
                    callback=lambda s, v: (
                        setattr(self.renderer.scratchpad, "eraser_radius_px", float(v)),
                        self._save_editor_setting("scratchpad_eraser_radius_px", round(float(v), 4)),
                        self.renderer.mark_dirty(False),
                    ),
                )

            # Color Palette & Active Swatch
            with dpg.group(horizontal=True):
                dpg.add_text("Color: Yellow", tag="text_scratchpad_color", color=(255, 215, 0, 255))
                dpg.add_text("(C to cycle, 1-7)", color=(140, 160, 185, 255))

            palette_chips = [
                ("Yel", "yellow"),
                ("Red", "red"),
                ("Grn", "green"),
                ("Blu", "blue"),
                ("Cyn", "cyan"),
                ("Pur", "purple"),
                ("Org", "orange"),
                ("Wht", "white"),
            ]
            with dpg.group(horizontal=True):
                for chip_lbl, chip_name in palette_chips:
                    dpg.add_button(
                        label=chip_lbl,
                        width=38,
                        user_data=chip_name,
                        callback=lambda s, a, u, name=chip_name: self._on_scratchpad_color_selected(u if u is not None else name)
                    )

            with dpg.group(horizontal=True):
                dpg.add_color_edit(
                    default_value=[255.0, 215.0, 0.0, 255.0],
                    tag="picker_scratchpad_color",
                    no_inputs=True,
                    no_label=True,
                    no_alpha=True,
                    width=40,
                    callback=self._on_scratchpad_color_picker_changed
                )
                dpg.add_button(label="Recolor Last Stroke", callback=self._on_recolor_last_stroke_clicked)

            with dpg.group(horizontal=True):
                dpg.add_button(label="Sweep to Solid", width=172, callback=self._on_sweep_stroke_to_solid)
                dpg.add_button(label="Stroke to Polyline", width=172, callback=self._on_stroke_to_polyline)
            dpg.add_checkbox(
                label="Show Drawings",
                tag="chk_show_drawings",
                default_value=bool(getattr(self.renderer.scratchpad, "is_enabled", True)),
                callback=lambda s, v: (
                    setattr(self.renderer.scratchpad, "is_enabled", bool(v)),
                    self._save_editor_setting("show_drawings", bool(v)),
                    self.renderer.mark_dirty(False),
                ),
            )

    def _on_clear_scratchpad_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Clear all drawn polyline annotations."""
        if hasattr(self.renderer, "scratchpad"):
            self.renderer.scratchpad.clear()
            self.renderer.mark_dirty(False)
            self._sync_scratchpad_ui()

    def _on_undo_scratchpad_clicked(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """Undo the most recent action (global Undo)."""
        self._on_undo_clicked()

    def _on_sweep_stroke_to_solid(self, *args: Any, **kwargs: Any) -> None:
        """Convert the last drawn scratchpad stroke into a 3D CAD sweep solid."""
        if not hasattr(self.renderer, "scratchpad") or not self.renderer.scratchpad.strokes:
            self.status_message = "No scratchpad strokes to convert."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            return

        try:
            solid = self.renderer.scratchpad.stroke_to_sweep(-1, radius=2.5, segments=16)
            if solid is not None:
                model = self.active_scene.get_model()
                if isinstance(model, ObjectGroup) or hasattr(model, "add"):
                    model.add(solid)
                    if hasattr(self, "undo_manager") and self.undo_manager is not None:
                        def _rm_solid(m=model, s=solid):
                            if hasattr(m, "children") and s in m.children:
                                m.children.remove(s)
                                s._parent = None
                                m.invalidate_cache()
                            self.renderer.mark_dirty(reload_geometry=True)
                        def _add_solid(m=model, s=solid):
                            if hasattr(m, "children") and s not in m.children:
                                m.add(s)
                            self.renderer.mark_dirty(reload_geometry=True)
                        self.undo_manager.record(f"Sweep Stroke to {solid.name}", _rm_solid, _add_solid)
                self.renderer.mark_dirty(reload_geometry=True)
                self.rebuild_scene_objects_tree(model)
                self.update_stats_ui()
                self.status_message = f"Created swept CADPart '{solid.name}' from stroke."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
        except Exception as e:
            self.status_message = f"Error sweeping stroke: {e}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_stroke_to_polyline(self, *args: Any, **kwargs: Any) -> None:
        """Convert the last drawn scratchpad stroke into a PolylineModel."""
        if not hasattr(self.renderer, "scratchpad") or not self.renderer.scratchpad.strokes:
            return
        try:
            poly = self.renderer.scratchpad.stroke_to_polyline(-1, thickness=1.5)
            if poly is not None:
                model = self.active_scene.get_model()
                if isinstance(model, ObjectGroup) or hasattr(model, "add"):
                    model.add(poly)
                    if hasattr(self, "undo_manager") and self.undo_manager is not None:
                        def _rm_poly(m=model, p=poly):
                            if hasattr(m, "children") and p in m.children:
                                m.children.remove(p)
                                p._parent = None
                                m.invalidate_cache()
                            self.renderer.mark_dirty(reload_geometry=True)
                        def _add_poly(m=model, p=poly):
                            if hasattr(m, "children") and p not in m.children:
                                m.add(p)
                            self.renderer.mark_dirty(reload_geometry=True)
                        self.undo_manager.record(f"Stroke to {poly.name}", _rm_poly, _add_poly)
                self.renderer.mark_dirty(reload_geometry=True)
                self.rebuild_scene_objects_tree(model)
                self.update_stats_ui()
                self.status_message = f"Created PolylineModel '{poly.name}' from stroke."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
        except Exception as e:
            self.status_message = f"Error creating polyline: {e}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _sync_scratchpad_ui(self) -> None:
        """Synchronize UI label for scratchpad stroke counter."""
        if dpg.does_item_exist("text_scratchpad_count") and hasattr(self.renderer, "scratchpad"):
            count = len(self.renderer.scratchpad.strokes)
            dpg.set_value("text_scratchpad_count", f"Strokes: {count}")
        self._sync_scratchpad_color_ui()

    def _sync_scratchpad_color_ui(self, skip_picker: bool = False) -> None:
        """Update UI indicators for the active scratchpad color."""
        if not hasattr(self.renderer, "scratchpad"):
            return
        sp = self.renderer.scratchpad
        col_name = getattr(sp, "active_color_name", "yellow").title()
        col_rgba = getattr(sp, "stroke_color", (255, 215, 0, 255))
        if dpg.does_item_exist("text_scratchpad_color"):
            dpg.set_value("text_scratchpad_color", f"Color: {col_name}")
            dpg.configure_item("text_scratchpad_color", color=col_rgba)
        if not skip_picker and dpg.does_item_exist("picker_scratchpad_color"):
            dpg.set_value("picker_scratchpad_color", [float(c) for c in col_rgba])

    def _on_scratchpad_color_selected(self, color_name: Any = "yellow", *args: Any, **kwargs: Any) -> None:
        """Callback when a color preset chip is clicked."""
        if not color_name:
            color_name = "yellow"
        if hasattr(self.renderer, "scratchpad"):
            self.renderer.scratchpad.set_color(color_name)
            self._sync_scratchpad_color_ui()
            self.renderer.mark_dirty(False)
            self.status_message = f"Scratchpad Stroke Color: {str(color_name).title()}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_scratchpad_color_picker_changed(self, sender: Any = None, app_data: Any = None, user_data: Any = None, *args: Any, **kwargs: Any) -> None:
        """Callback when the color picker widget changes."""
        val = app_data
        if val is None and sender and dpg.does_item_exist(sender):
            val = dpg.get_value(sender)
        if hasattr(self.renderer, "scratchpad") and val:
            self.renderer.scratchpad.set_color(val)
            self._sync_scratchpad_color_ui(skip_picker=True)
            self.renderer.mark_dirty(False)
            col_name = getattr(self.renderer.scratchpad, "active_color_name", "custom").title()
            self.status_message = f"Scratchpad Stroke Color: {col_name}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_recolor_last_stroke_clicked(self, *args: Any, **kwargs: Any) -> None:
        """Recolor the most recent stroke with the currently active color."""
        if hasattr(self.renderer, "scratchpad") and self.renderer.scratchpad.strokes:
            active_col = self.renderer.scratchpad.stroke_color
            self.renderer.scratchpad.recolor_stroke(-1, active_col)
            self.renderer.mark_dirty(False)
            self.status_message = f"Recolored last stroke to {self.renderer.scratchpad.active_color_name.title()}."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)


__all__ = ["ScratchpadPanelMixin"]
