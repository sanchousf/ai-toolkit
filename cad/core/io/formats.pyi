from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

@dataclass(frozen=True)
class CADFormatSpec:
    id: str
    label: str
    description: str
    extensions: Tuple[str, ...]
    category: str
    can_import: bool = ...
    can_export: bool = ...
    capability: Optional[str] = ...
    color: Tuple[int, int, int, int] = ...
    @property
    def primary_extension(self) -> str: ...
    @property
    def dialog_label(self) -> str: ...

SUPPORTED_FORMATS: Tuple[CADFormatSpec, ...]

def is_format_available(spec: CADFormatSpec) -> bool: ...
def get_supported_formats(
    available_only: bool = ...,
    can_import: Optional[bool] = ...,
    can_export: Optional[bool] = ...,
    categories: Optional[Sequence[str]] = ...,
) -> List[CADFormatSpec]: ...
def get_supported_extensions(
    available_only: bool = ...,
    can_import: Optional[bool] = ...,
    can_export: Optional[bool] = ...,
    categories: Optional[Sequence[str]] = ...,
    include_dot: bool = ...,
) -> List[str]: ...
def get_format_by_extension(ext: str) -> Optional[CADFormatSpec]: ...

__all__: Sequence[str]
