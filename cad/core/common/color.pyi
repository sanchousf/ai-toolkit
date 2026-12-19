from __future__ import annotations
from typing import Any, Optional, Tuple

def normalize_color(
    c: Optional[Any],
    default: Optional[Tuple[int, int, int, int]] = ...,
) -> Optional[Tuple[int, int, int, int]]: ...

def color_to_hex(
    color: Optional[Any],
    default: Tuple[int, int, int, int] = ...,
    include_alpha: bool = ...,
) -> str: ...

def hex_to_rgba(
    hex_str: Optional[str],
    default: Optional[Tuple[int, int, int, int]] = ...,
) -> Optional[Tuple[int, int, int, int]]: ...

def rgba_to_quantity_color(color: Optional[Any]) -> Optional[Any]: ...

def quantity_color_to_rgba(
    qcol: Optional[Any],
    default: Optional[Tuple[int, int, int, int]] = ...,
) -> Optional[Tuple[int, int, int, int]]: ...
