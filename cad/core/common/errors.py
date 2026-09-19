"""
Domain-Level CAD Diagnostic Errors & Exceptions.
Provides structured error codes, scene-centric messages, location tracking,
and actionable hints to make the CAD toolkit intuitive when operated as a black box.
"""

from __future__ import annotations
import sys
import traceback
from typing import Optional, Dict, Any


class CADDomainError(Exception):
    """
    Base domain error for all CAD engine operations.
    
    Attributes:
        code: Integer error code (e.g. 101, 202, 402).
        title: Short title classifying the failure.
        message: Detailed explanation of the error.
        location: File path and line number where the failure originated.
        hint: Actionable advice on how to resolve or prevent the error.
        original_exc: Underlying exception if wrapped from a lower-level library.
    """

    def __init__(
        self,
        code: Any = 100,
        title: str = "CAD Domain Error",
        message: Optional[str] = None,
        location: Optional[str] = None,
        hint: Optional[str] = None,
        original_exc: Optional[Exception] = None,
        **kwargs,
    ):
        # Support CADDomainError("message", code=101, title="title")
        # OR CADDomainError(101, "title", "message")
        if isinstance(code, str) and message is None:
            message = code
            code = kwargs.get("code", 100)
            if "title" in kwargs:
                title = kwargs["title"]
        elif message is None:
            message = ""

        try:
            self.code = int(code)
        except (ValueError, TypeError):
            self.code = 100

        self.title = str(title)
        self.message = str(message)
        self.location = location
        self.hint = hint
        self.original_exc = original_exc
        super().__init__(self.format_diagnostic(show_traceback=False))

    @property
    def category(self) -> str:
        name = self.__class__.__name__
        if name.startswith("CAD") and name.endswith("Error"):
            cat = name[3:-5]
            return cat if cat else "General"
        return "General"

    def to_dict(self) -> Dict[str, Any]:
        """Convert domain error to a structured JSON-serializable dictionary."""
        tb_str = None
        if self.original_exc is not None and getattr(self.original_exc, "__traceback__", None):
            tb_str = "".join(traceback.format_tb(self.original_exc.__traceback__))
        elif self.__traceback__:
            tb_str = "".join(traceback.format_tb(self.__traceback__))

        return {
            "code": self.code,
            "category": self.category,
            "title": self.title,
            "message": self.message,
            "location": self.location,
            "hint": self.hint,
            "traceback": tb_str,
        }

    def format_diagnostic(self, show_traceback: bool = False) -> str:
        """Format an actionable, scene-centric diagnostic report."""
        lines = [f"[CAD Error {self.code}] [{self.category}] {self.title}: {self.message}"]
        if self.location:
            lines.append(f"  Location: {self.location}")
        if self.hint:
            lines.append(f"  Hint: {self.hint}")
        if show_traceback:
            tb = None
            if self.original_exc is not None:
                tb = "".join(traceback.format_exception(self.original_exc))
            elif self.__traceback__:
                tb = "".join(traceback.format_exception(self))
            if tb:
                lines.append("  Call Stack:\n" + "".join(f"    {l}" for l in tb.splitlines(keepends=True)))
        return "\n".join(lines)


class CADSceneError(CADDomainError):
    """Errors related to scene loading, instantiation, parameter registration, or life-cycle (Codes 100-199)."""

    def __init__(
        self,
        code: Any = 101,
        title: str = "Scene Loading / Evaluation Failed",
        message: Optional[str] = None,
        location: Optional[str] = None,
        hint: Optional[str] = "Ensure the scene inherits from BaseScene and define construct_model() or get_model().",
        original_exc: Optional[Exception] = None,
        **kwargs,
    ):
        super().__init__(code=code, title=title, message=message, location=location, hint=hint, original_exc=original_exc, **kwargs)


class CADGeometryError(CADDomainError):
    """Errors related to CSG booleans, invalid dimensions, mesh triangulation, or manifold topology (Codes 200-299)."""

    def __init__(
        self,
        code: Any = 201,
        title: str = "Geometry Operation Failed",
        message: Optional[str] = None,
        location: Optional[str] = None,
        hint: Optional[str] = "Check that operand meshes are 2-manifold, watertight, and do not have zero-thickness boundaries.",
        original_exc: Optional[Exception] = None,
        **kwargs,
    ):
        super().__init__(code=code, title=title, message=message, location=location, hint=hint, original_exc=original_exc, **kwargs)


class CADUIError(CADDomainError):
    """Errors related to DearPyGui widget hierarchy, missing parents, or UI registration (Codes 300-399)."""

    def __init__(
        self,
        code: Any = 301,
        title: str = "UI Layout Registration Failed",
        message: Optional[str] = None,
        location: Optional[str] = None,
        hint: Optional[str] = "Ensure widgets are attached only to the provided parent_tag or wrapped in headless_ui().",
        original_exc: Optional[Exception] = None,
        **kwargs,
    ):
        super().__init__(code=code, title=title, message=message, location=location, hint=hint, original_exc=original_exc, **kwargs)


class CADAssemblyError(CADDomainError):
    """Errors related to assembly hierarchies, missing parent groups, or kinematic constraints (Codes 400-499)."""

    def __init__(
        self,
        code: Any = 402,
        title: str = "Scene Hierarchy / Assembly Constraint Failed",
        message: Optional[str] = None,
        location: Optional[str] = None,
        hint: Optional[str] = "Ensure parent groups are added to the scene root before appending child parts.",
        original_exc: Optional[Exception] = None,
        **kwargs,
    ):
        super().__init__(code=code, title=title, message=message, location=location, hint=hint, original_exc=original_exc, **kwargs)


class CADExportError(CADDomainError):
    """Errors related to file export, unsupported formats, or 3D print envelope violations (Codes 500-599)."""

    def __init__(
        self,
        code: Any = 501,
        title: str = "Export / Slicing Validation Failed",
        message: Optional[str] = None,
        location: Optional[str] = None,
        hint: Optional[str] = "Verify the model has valid geometry and fits within the target printer bed envelope.",
        original_exc: Optional[Exception] = None,
        **kwargs,
    ):
        super().__init__(code=code, title=title, message=message, location=location, hint=hint, original_exc=original_exc, **kwargs)


def extract_location_from_exc(exc: Exception) -> Optional[str]:
    """Extract innermost user-script file and line number from an exception traceback."""
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return None
    frames = traceback.extract_tb(tb)
    for frame in reversed(frames):
        # Exclude standard library and cad core files if possible to find user scene line
        if "cad" not in frame.filename.lower() or "scenes" in frame.filename.lower():
            return f"{frame.filename}: line {frame.lineno}"
    if frames:
        last = frames[-1]
        return f"{last.filename}: line {last.lineno}"
    return None

