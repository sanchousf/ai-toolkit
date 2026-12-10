"""Runtime bootstrap & patch-compatible proxies for DearPyGui and viewer helpers.

Ensures:
1. Windows AppUserModelID and default desktop attachment run before GLFW/DPG init.
2. DearPyGui C-level segfault guard for ``does_item_exist`` before ``create_context()`` is installed once.
3. Unit tests that ``unittest.mock.patch("cad.view.dpg", ...)``,
   ``patch("cad.view.analyze_printability", ...)``, or
   ``patch("cad.view.load_scene_from_file", ...)`` transparently intercept calls
   made from every submodule inside :mod:`cad.viewer`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT: Path = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
_parent_root = WORKSPACE_ROOT.parent
if str(_parent_root) not in sys.path:
    sys.path.insert(0, str(_parent_root))

# On Windows, set explicit AppUserModelID and attach to interactive Default desktop
# BEFORE GLFW or Dear PyGui initialize any window/COM hooks so the taskbar uses our custom icon.
if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("sanchousf.ai_toolkit.cad")
        _user32 = ctypes.windll.user32
        _h_default = _user32.OpenDesktopW("default", 0, False, 0x1FF)
        if _h_default:
            _user32.SetThreadDesktop(_h_default)
    except Exception:
        pass

import dearpygui.dearpygui as _real_dpg
import dearpygui._dearpygui as _internal_dpg

# Guard against DearPyGui C-level segfaults when does_item_exist is called before create_context()
if not getattr(_internal_dpg, "_context_guard_installed", False):
    _dpg_orig_create_context = _internal_dpg.create_context
    _dpg_orig_destroy_context = _internal_dpg.destroy_context
    _dpg_orig_does_item_exist = _internal_dpg.does_item_exist
    _dpg_context_active = False

    def _safe_create_context(*args: Any, **kwargs: Any) -> Any:
        global _dpg_context_active
        res = _dpg_orig_create_context(*args, **kwargs)
        _dpg_context_active = True
        return res

    def _safe_destroy_context(*args: Any, **kwargs: Any) -> Any:
        global _dpg_context_active
        _dpg_context_active = False
        return _dpg_orig_destroy_context(*args, **kwargs)

    def _safe_does_item_exist(item: Any, **kwargs: Any) -> bool:
        if not _dpg_context_active:
            return False
        try:
            return _dpg_orig_does_item_exist(item, **kwargs)
        except Exception:
            return False

    _internal_dpg.create_context = _safe_create_context
    _internal_dpg.destroy_context = _safe_destroy_context
    _internal_dpg.does_item_exist = _safe_does_item_exist
    _real_dpg.create_context = _safe_create_context
    _real_dpg.destroy_context = _safe_destroy_context
    _real_dpg.does_item_exist = _safe_does_item_exist
    _internal_dpg._context_guard_installed = True


class _DpgProxy:
    """Delegates attribute access to ``cad.view.dpg`` when loaded, else ``dearpygui.dearpygui``."""

    def _target(self) -> Any:
        view_mod = sys.modules.get("cad.view")
        if view_mod is not None:
            candidate = getattr(view_mod, "dpg", None)
            if candidate is not None and candidate is not self:
                return candidate
        return _real_dpg

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)


dpg: Any = _DpgProxy()


def analyze_printability(*args: Any, **kwargs: Any) -> Any:
    """Call ``cad.view.analyze_printability`` if patched, else the real implementation."""
    view_mod = sys.modules.get("cad.view")
    if view_mod is not None:
        fn = getattr(view_mod, "analyze_printability", None)
        if fn is not None and fn is not analyze_printability:
            return fn(*args, **kwargs)
    from cad.core.analysis import analyze_printability as _real_analyze_printability

    return _real_analyze_printability(*args, **kwargs)


def load_scene_from_file(*args: Any, **kwargs: Any) -> Any:
    """Call ``cad.view.load_scene_from_file`` if patched, else the real implementation."""
    view_mod = sys.modules.get("cad.view")
    if view_mod is not None:
        fn = getattr(view_mod, "load_scene_from_file", None)
        if fn is not None and fn is not load_scene_from_file:
            return fn(*args, **kwargs)
    from cad.scene import load_scene_from_file as _real_load_scene_from_file

    return _real_load_scene_from_file(*args, **kwargs)


__all__ = [
    "WORKSPACE_ROOT",
    "_real_dpg",
    "dpg",
    "analyze_printability",
    "load_scene_from_file",
]
