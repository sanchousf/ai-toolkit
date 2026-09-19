"""
Headless Mock UI Framework for CAD Scene Validation & Parameter Control.
Allows DearPyGui widgets to be registered, inspected, and manipulated headlessly
without requiring a GUI window, X11/Wayland display, or initialized DearPyGui context.
"""

from __future__ import annotations
import sys
import contextlib
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Callable, List, Tuple, Union


@dataclass
class UIControlRecord:
    """Represents a mock DearPyGui parameter control widget."""
    tag: str
    label: str
    control_type: str
    value: Any
    default_value: Any
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    callback: Optional[Callable] = None
    parent: Optional[str] = None
    items: Optional[List[str]] = None
    user_data: Any = None


class MockItemContext(str):
    """
    Acts both as a string tag identifier AND as a Python context manager
    for constructs like 'with dpg.group(...):' or 'with dpg.collapsing_header(...):'.
    """

    def __new__(cls, tag: str, mock_dpg: MockDearPyGui):
        obj = super().__new__(cls, tag)
        obj.tag = tag
        obj.mock_dpg = mock_dpg
        return obj

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockDearPyGui:
    """Drop-in mock for dearpygui.dearpygui when running headlessly."""

    def __init__(self):
        self.controls: Dict[str, UIControlRecord] = {}
        self._tag_seq: int = 1000

    def _next_tag(self, tag: Optional[Union[str, int]] = None, label: str = "") -> str:
        if tag is not None:
            return str(tag)
        self._tag_seq += 1
        return f"mock_{label}_{self._tag_seq}" if label else f"mock_tag_{self._tag_seq}"

    def add_slider_float(
        self,
        label: str = "",
        default_value: float = 0.0,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="slider_float",
            value=float(default_value),
            default_value=float(default_value),
            min_value=float(min_value) if min_value is not None else None,
            max_value=float(max_value) if max_value is not None else None,
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_slider_int(
        self,
        label: str = "",
        default_value: int = 0,
        min_value: Optional[int] = None,
        max_value: Optional[int] = None,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="slider_int",
            value=int(default_value),
            default_value=int(default_value),
            min_value=float(min_value) if min_value is not None else None,
            max_value=float(max_value) if max_value is not None else None,
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_checkbox(
        self,
        label: str = "",
        default_value: bool = False,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="checkbox",
            value=bool(default_value),
            default_value=bool(default_value),
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_combo(
        self,
        items: Optional[List[str]] = None,
        label: str = "",
        default_value: str = "",
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        items_list = list(items or [])
        val = default_value or (items_list[0] if items_list else "")
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="combo",
            value=val,
            default_value=val,
            callback=callback,
            parent=parent,
            items=items_list,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_input_float(
        self,
        label: str = "",
        default_value: float = 0.0,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="input_float",
            value=float(default_value),
            default_value=float(default_value),
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_input_int(
        self,
        label: str = "",
        default_value: int = 0,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="input_int",
            value=int(default_value),
            default_value=int(default_value),
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_input_text(
        self,
        label: str = "",
        default_value: str = "",
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="input_text",
            value=str(default_value),
            default_value=str(default_value),
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_button(
        self,
        label: str = "",
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="button",
            value=None,
            default_value=None,
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_drag_float(
        self,
        label: str = "",
        default_value: float = 0.0,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="drag_float",
            value=float(default_value),
            default_value=float(default_value),
            min_value=float(min_value) if min_value is not None else None,
            max_value=float(max_value) if max_value is not None else None,
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_drag_int(
        self,
        label: str = "",
        default_value: int = 0,
        min_value: Optional[int] = None,
        max_value: Optional[int] = None,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="drag_int",
            value=int(default_value),
            default_value=int(default_value),
            min_value=float(min_value) if min_value is not None else None,
            max_value=float(max_value) if max_value is not None else None,
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_radio_button(
        self,
        items: Optional[List[str]] = None,
        label: str = "",
        default_value: str = "",
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        items_list = list(items or [])
        val = default_value or (items_list[0] if items_list else "")
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="radio_button",
            value=val,
            default_value=val,
            callback=callback,
            parent=parent,
            items=items_list,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_color_edit(
        self,
        label: str = "",
        default_value: Any = None,
        callback: Optional[Callable] = None,
        tag: Optional[Union[str, int]] = None,
        parent: Optional[str] = None,
        user_data: Any = None,
        **kwargs
    ) -> str:
        t = self._next_tag(tag, label)
        val = default_value if default_value is not None else [1.0, 1.0, 1.0, 1.0]
        record = UIControlRecord(
            tag=t,
            label=label,
            control_type="color_edit",
            value=val,
            default_value=val,
            callback=callback,
            parent=parent,
            user_data=user_data,
        )
        self.controls[t] = record
        return t

    def add_text(self, text: str = "", tag: Optional[Union[str, int]] = None, **kwargs) -> str:
        return self._next_tag(tag, "text")

    def add_separator(self, **kwargs) -> str:
        return self._next_tag(None, "separator")

    def group(self, tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, "group"), self)

    def add_group(self, tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, "group"), self)

    def child_window(self, tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, "child_window"), self)

    def add_child_window(self, tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, "child_window"), self)

    def collapsing_header(self, label: str = "", tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, label or "header"), self)

    def add_collapsing_header(self, label: str = "", tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, label or "header"), self)

    def tab_bar(self, tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, "tab_bar"), self)

    def add_tab_bar(self, tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, "tab_bar"), self)

    def tab(self, label: str = "", tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, label or "tab"), self)

    def add_tab(self, label: str = "", tag: Optional[Union[str, int]] = None, **kwargs) -> MockItemContext:
        return MockItemContext(self._next_tag(tag, label or "tab"), self)

    def handler_registry(self, **kwargs) -> MockItemContext:
        return MockItemContext("mock_handler_registry", self)

    def theme(self, **kwargs) -> MockItemContext:
        return MockItemContext("mock_theme", self)

    def theme_component(self, **kwargs) -> MockItemContext:
        return MockItemContext("mock_theme_component", self)

    def set_value(self, tag: Union[str, int], value: Any, trigger_callback: bool = False) -> None:
        t = str(tag)
        if t in self.controls:
            ctrl = self.controls[t]
            ctrl.value = value
            if trigger_callback and ctrl.callback:
                user_data = getattr(ctrl, "user_data", None)
                try:
                    ctrl.callback(t, value, user_data)
                except TypeError:
                    try:
                        ctrl.callback(t, value)
                    except TypeError:
                        ctrl.callback()

    def get_value(self, tag: Union[str, int]) -> Any:
        t = str(tag)
        if t in self.controls:
            return self.controls[t].value
        return None

    def get_item_user_data(self, tag: Union[str, int]) -> Any:
        t = str(tag)
        if t in self.controls:
            return getattr(self.controls[t], "user_data", None)
        return None

    def set_item_user_data(self, tag: Union[str, int], user_data: Any) -> None:
        t = str(tag)
        if t in self.controls:
            self.controls[t].user_data = user_data

    def get_item_label(self, tag: Union[str, int]) -> str:
        t = str(tag)
        if t in self.controls:
            return getattr(self.controls[t], "label", "")
        return ""

    def set_item_label(self, tag: Union[str, int], label: str) -> None:
        t = str(tag)
        if t in self.controls:
            self.controls[t].label = label

    def does_item_exist(self, tag: Union[str, int]) -> bool:
        return True

    def delete_item(self, tag: Union[str, int], children_only: bool = False) -> None:
        if not children_only:
            self.controls.pop(str(tag), None)

    def create_context(self) -> None:
        pass

    def destroy_context(self) -> None:
        pass

    def setup_dearpygui(self) -> None:
        pass

    def is_dearpygui_running(self) -> bool:
        return False

    def render_dearpygui_frame(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def __getattr__(self, name: str) -> Any:
        """Gracefully handle any unmodeled DearPyGui functions as callable context managers."""
        def dummy_fn(*args, **kwargs):
            return MockItemContext(self._next_tag(None, name), self)
        return dummy_fn


@contextlib.contextmanager
def headless_ui(scene=None):
    """
    Context manager that temporarily patches dearpygui with MockDearPyGui.
    Enables calling scene.setup_ui() and scene parameter mutations safely headlessly.
    """
    mock_dpg = MockDearPyGui()

    class _MockModule:
        dearpygui = mock_dpg
        def __getattr__(self, name):
            return getattr(mock_dpg, name)

    orig_dpg = sys.modules.get("dearpygui")
    orig_dpg_dpg = sys.modules.get("dearpygui.dearpygui")

    sys.modules["dearpygui"] = _MockModule()
    sys.modules["dearpygui.dearpygui"] = mock_dpg

    # If scene module is already loaded, override its module-level 'dpg' reference
    orig_scene_dpg = None
    target_mod = None
    if scene is not None:
        mod_name = getattr(scene, "__module__", None)
        if mod_name and mod_name in sys.modules:
            target_mod = sys.modules[mod_name]
            if hasattr(target_mod, "dpg"):
                orig_scene_dpg = getattr(target_mod, "dpg")
                target_mod.dpg = mock_dpg

    try:
        yield mock_dpg
    finally:
        if target_mod is not None:
            if orig_scene_dpg is not None:
                target_mod.dpg = orig_scene_dpg
            else:
                try:
                    delattr(target_mod, "dpg")
                except Exception:
                    pass

        if orig_dpg is not None:
            sys.modules["dearpygui"] = orig_dpg
        else:
            sys.modules.pop("dearpygui", None)

        if orig_dpg_dpg is not None:
            sys.modules["dearpygui.dearpygui"] = orig_dpg_dpg
        else:
            sys.modules.pop("dearpygui.dearpygui", None)

