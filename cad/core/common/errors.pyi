from __future__ import annotations
from typing import Any, Dict, Optional, Sequence

class CADDomainError(Exception):
    code: int
    title: str
    message: str
    location: Optional[str]
    hint: Optional[str]
    original_exc: Optional[Exception]
    def __init__(
        self,
        *args: Any,
        code: Optional[int] = ...,
        title: Optional[str] = ...,
        message: Optional[str] = ...,
        location: Optional[str] = ...,
        hint: Optional[str] = ...,
        original_exc: Optional[Exception] = ...,
    ) -> None: ...
    @property
    def category(self) -> str: ...
    def format_diagnostic(self, show_traceback: bool = ...) -> str: ...
    def to_dict(self) -> Dict[str, Any]: ...

class CADSceneError(CADDomainError): ...
class CADGeometryError(CADDomainError): ...
class CADUIError(CADDomainError): ...
class CADAssemblyError(CADDomainError): ...
class CADExportError(CADDomainError): ...

def extract_location_from_exc(exc: BaseException) -> Optional[str]: ...

__all__: Sequence[str]

