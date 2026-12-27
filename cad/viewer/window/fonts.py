"""Font registry and Unicode/emoji glyph setup for the CAD viewer."""

from __future__ import annotations
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.primitives import get_system_fonts_map, resolve_font_path
from cad.viewer._compat import dpg


class FontsMixin:
    """Font registry and Unicode/emoji glyph setup for the CAD viewer."""

    def _setup_fonts(self) -> None:
        """Load modern system font with full Unicode and Emoji support."""
        font_path = None

        # 1. Search for preferred cross-platform UI font families with emoji/symbol support
        if not font_path:
            ui_preferred = [
                "Segoe UI Emoji",
                "Segoe UI Symbol",
                "Apple Color Emoji",
                "Noto Color Emoji",
                "DejaVu Sans",
                "Segoe UI",
                "Inter",
                "Roboto",
                "Arial",
            ]
            for pref in ui_preferred:
                path = resolve_font_path(pref)
                if path and os.path.isfile(path) and path.lower().endswith((".ttf", ".otf")):
                    font_path = path
                    break

        # 2. Fallback to any valid TTF/OTF font in system fonts map
        if not font_path:
            fonts_map = get_system_fonts_map()
            for name, path in fonts_map.items():
                if path and os.path.isfile(path) and path.lower().endswith((".ttf", ".otf")):
                    font_path = path
                    break

        if font_path:
            try:
                with dpg.font_registry():
                    font = dpg.add_font(font_path, 15)
                    if hasattr(dpg, "add_font_range"):
                        for start_cp, end_cp in (
                            (0x00A0, 0x00FF),  # Latin-1 Supplement (°, ±, ×, ÷, ², ³)
                            (0x0100, 0x024F),  # Latin Extended
                            (0x0370, 0x03FF),  # Greek (α, β, γ, θ, π, Ω)
                            (0x2000, 0x206F),  # General Punctuation (—, …)
                            (0x2190, 0x21FF),  # Arrows (←, ↑, →, ↓, ↔)
                            (0x2200, 0x22FF),  # Mathematical Operators (≤, ≥, ≠, ≈, ∞, √)
                            (0x25A0, 0x25FF),  # Geometric Shapes
                            (0x2600, 0x27BF),  # Misc Symbols & Dingbats
                        ):
                            try:
                                dpg.add_font_range(start_cp, end_cp, parent=font)
                            except Exception:
                                pass
                    dpg.bind_font(font)
                    self._loaded_font = font
            except Exception as e:
                print(f"[WARN] Failed to load system font {font_path}: {e}")


__all__ = ["FontsMixin"]
