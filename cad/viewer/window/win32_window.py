"""Windows Win32 taskbar/window icon and foreground focus helpers."""

from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import WORKSPACE_ROOT


class Win32WindowMixin:
    """Windows Win32 taskbar/window icon and foreground focus helpers."""

    def _apply_win32_window_icon_and_focus(self, icon_file: Path) -> None:
        """Bind Win32 titlebar/taskbar icons (including MSIX IPropertyStore) and foreground window."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
            user32.FindWindowW.restype = wintypes.HWND
            hwnd = user32.FindWindowW(None, "3D CAD & Scene Viewer")

            # Fallback: locate visible top-level window owned by current PID via EnumWindows
            if not hwnd:
                pid_self = os.getpid()
                found_hwnds: List[int] = []
                WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

                def _enum_cb(h: int, _lparam: int) -> bool:
                    if user32.IsWindowVisible(h):
                        proc_id = wintypes.DWORD()
                        user32.GetWindowThreadProcessId(h, ctypes.byref(proc_id))
                        if proc_id.value == pid_self:
                            found_hwnds.append(h)
                            return False
                    return True

                user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
                if found_hwnds:
                    hwnd = found_hwnds[0]

            if not hwnd:
                return

            # Explicitly bind .ico to both titlebar (ICON_SMALL) and Windows taskbar / Alt+Tab (ICON_BIG)
            if icon_file.is_file():
                IMAGE_ICON = 1
                LR_LOADFROMFILE = 0x0010
                LR_DEFAULTSIZE = 0x0040
                WM_SETICON = 0x0080
                ICON_SMALL = 0
                ICON_BIG = 1
                GCLP_HICON = -14
                GCLP_HICONSM = -34
                SM_CXSMICON = 49
                SM_CYSMICON = 50
                SWP_NOMOVE = 0x0002
                SWP_NOSIZE = 0x0001
                SWP_NOZORDER = 0x0004
                SWP_FRAMECHANGED = 0x0020

                user32.LoadImageW.argtypes = [
                    wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                    ctypes.c_int, ctypes.c_int, wintypes.UINT,
                ]
                user32.LoadImageW.restype = wintypes.HANDLE
                user32.SendMessageW.argtypes = [
                    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                ]
                user32.SendMessageW.restype = ctypes.c_ssize_t

                sm_w = user32.GetSystemMetrics(SM_CXSMICON) or 16
                sm_h = user32.GetSystemMetrics(SM_CYSMICON) or 16
                hicon_big = user32.LoadImageW(None, str(icon_file), IMAGE_ICON, 0, 0, LR_LOADFROMFILE | LR_DEFAULTSIZE)
                hicon_small = user32.LoadImageW(None, str(icon_file), IMAGE_ICON, sm_w, sm_h, LR_LOADFROMFILE)
                self._win32_icon_handles = (hicon_big, hicon_small)
                if hicon_big:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
                if hicon_small:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
                try:
                    set_class_ptr = getattr(user32, "SetClassLongPtrW", user32.SetClassLongW)
                    set_class_ptr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                    set_class_ptr.restype = ctypes.c_void_p
                    if hicon_big:
                        set_class_ptr(hwnd, GCLP_HICON, hicon_big)
                    if hicon_small:
                        set_class_ptr(hwnd, GCLP_HICONSM, hicon_small)
                except Exception:
                    pass
                # Override per-window IPropertyStore (required for Microsoft Store / MSIX Python on Windows 11
                # so Explorer displays our .ico in the taskbar instead of the Store Python package icon)
                try:
                    class _GUID(ctypes.Structure):
                        _fields_ = [
                            ("Data1", wintypes.DWORD),
                            ("Data2", wintypes.WORD),
                            ("Data3", wintypes.WORD),
                            ("Data4", ctypes.c_ubyte * 8),
                        ]

                    class _PROPERTYKEY(ctypes.Structure):
                        _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]

                    class _PROPVARIANT(ctypes.Structure):
                        _fields_ = [
                            ("vt", wintypes.WORD),
                            ("wReserved1", wintypes.WORD),
                            ("wReserved2", wintypes.WORD),
                            ("wReserved3", wintypes.WORD),
                            ("pwszVal", wintypes.LPWSTR),
                            ("_pad", ctypes.c_void_p),
                        ]

                    IID_IPropertyStore = _GUID(
                        0x886D8EEB, 0x8CF2, 0x4446,
                        (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99),
                    )
                    FMTID_AppUserModel = _GUID(
                        0x9F4C2855, 0x9F79, 0x4B39,
                        (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3),
                    )
                    PKEY_ID = _PROPERTYKEY(FMTID_AppUserModel, 5)
                    PKEY_RelaunchIcon = _PROPERTYKEY(FMTID_AppUserModel, 3)
                    PKEY_RelaunchName = _PROPERTYKEY(FMTID_AppUserModel, 4)
                    VT_LPWSTR = 31

                    shell32 = ctypes.windll.shell32
                    shell32.SHGetPropertyStoreForWindow.argtypes = [
                        wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
                    ]
                    shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long

                    pstore = ctypes.c_void_p()
                    hr = shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(IID_IPropertyStore), ctypes.byref(pstore))
                    if hr == 0 and pstore.value:
                        vtbl = ctypes.cast(pstore, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                        # IPropertyStore vtable: 0=QI, 1=AddRef, 2=Release, 3=GetCount, 4=GetAt, 5=GetValue, 6=SetValue, 7=Commit
                        fn_release = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])
                        fn_set_val = ctypes.WINFUNCTYPE(
                            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT)
                        )(vtbl[6])
                        fn_commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
                        for pkey, text_val in (
                            (PKEY_ID, "sanchousf.ai_toolkit.cad"),
                            (PKEY_RelaunchIcon, str(icon_file)),
                            (PKEY_RelaunchName, "3D CAD & Scene Viewer"),
                        ):
                            pv = _PROPVARIANT()
                            pv.vt = VT_LPWSTR
                            pv.pwszVal = text_val
                            fn_set_val(pstore, ctypes.byref(pkey), ctypes.byref(pv))
                        fn_commit(pstore)
                        fn_release(pstore)
                except Exception:
                    pass

                # Notify Windows Shell / Explorer to refresh the titlebar & taskbar icon immediately
                user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED)

            SW_RESTORE = 9
            SW_SHOW = 5
            user32.ShowWindow(hwnd, SW_RESTORE)
            user32.ShowWindow(hwnd, SW_SHOW)
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


__all__ = ["Win32WindowMixin"]
