"""
AI-Toolkit manager package.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sanchousf-ai-toolkit")
except PackageNotFoundError:
    try:
        from version import __version__  # type: ignore[no-redef]
    except ImportError:
        __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
