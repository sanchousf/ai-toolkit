"""Mesh Remeshing & Retopology section."""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.common import is_remesh_installed
from cad.viewer._compat import dpg
from ..base import PanelSection


class RemeshPanelMixin(PanelSection):
    """Mesh Remeshing & Retopology section."""
    section_order = 30
    section_headers = {"header_remesh_tool": False}

    def build_section_ui(self) -> None:
        self._setup_ui_remesh_panel()

    def _setup_ui_remesh_panel(self) -> None:
        """Build optional PyVista Mesh Decimation & Remesh panel."""
        if not is_remesh_installed():
            return
        with dpg.collapsing_header(label="⚡  Mesh Decimation & Remesh (PyVista)", tag="header_remesh_tool", default_open=False):
            dpg.add_text("Polygon reduction for selected mesh:", color=(180, 200, 220, 255), wrap=340)
            with dpg.group(horizontal=True):
                dpg.add_text("Reduction:")
                dpg.add_slider_float(
                    tag="slider_remesh_reduction",
                    default_value=0.5,
                    min_value=0.05,
                    max_value=0.95,
                    format="%.0f%%",
                    width=160,
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Method:")
                dpg.add_combo(
                    items=["Decimate Pro", "Quadric Decimation"],
                    default_value="Decimate Pro",
                    tag="combo_remesh_method",
                    width=160,
                )
            dpg.add_button(
                label="Decimate Selected Mesh",
                width=260,
                callback=self._on_decimate_selected_mesh_clicked,
            )
            dpg.add_text("", tag="text_remesh_status", wrap=340, color=(120, 230, 150, 255))


__all__ = ["RemeshPanelMixin"]
