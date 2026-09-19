"""
Type stub for Headless Mock UI Framework (mock_ui.py).
"""

from __future__ import annotations
import contextlib
from dataclasses import dataclass
from typing import Dict, Any, Optional, Callable, List, Tuple, Union, Iterator
from .base import BaseScene

@dataclass
class UIControlRecord:
    tag: str
    label: str
    control_type: str
    value: Any
    default_value: Any
    min_value: Optional[float] = ...
    max_value: Optional[float] = ...
    callback: Optional[Callable[..., Any]] = ...
    parent: Optional[str] = ...
    items: Optional[List[str]] = ...
    user_data: Any = ...

class MockItemContext(str):
    tag: str
    mock_dpg: MockDearPyGui
    def __new__(cls, tag: str, mock_dpg: MockDearPyGui) -> MockItemContext: ...
    def __enter__(self) -> MockItemContext: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...

class MockDearPyGui:
    controls: Dict[str, UIControlRecord]
    def __init__(self) -> None: ...
    def _next_tag(self, tag: Optional[Union[str, int]] = ..., label: str = ...) -> str: ...
    def add_slider_float(
        self,
        label: str = ...,
        default_value: float = ...,
        min_value: Optional[float] = ...,
        max_value: Optional[float] = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_slider_int(
        self,
        label: str = ...,
        default_value: int = ...,
        min_value: Optional[int] = ...,
        max_value: Optional[int] = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_checkbox(
        self,
        label: str = ...,
        default_value: bool = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_combo(
        self,
        items: List[str] = ...,
        label: str = ...,
        default_value: str = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_input_float(
        self,
        label: str = ...,
        default_value: float = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_input_int(
        self,
        label: str = ...,
        default_value: int = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_input_text(
        self,
        label: str = ...,
        default_value: str = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_button(
        self,
        label: str = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_drag_float(
        self,
        label: str = ...,
        default_value: float = ...,
        min_value: Optional[float] = ...,
        max_value: Optional[float] = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_drag_int(
        self,
        label: str = ...,
        default_value: int = ...,
        min_value: Optional[int] = ...,
        max_value: Optional[int] = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_radio_button(
        self,
        items: List[str] = ...,
        label: str = ...,
        default_value: str = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_color_edit(
        self,
        label: str = ...,
        default_value: Any = ...,
        callback: Optional[Callable[..., Any]] = ...,
        tag: Optional[Union[str, int]] = ...,
        parent: Optional[str] = ...,
        user_data: Any = ...,
        **kwargs: Any,
    ) -> str: ...
    def add_text(self, text: str = ..., tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> str: ...
    def add_separator(self, **kwargs: Any) -> str: ...
    def group(self, tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def add_group(self, tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def child_window(self, tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def add_child_window(self, tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def collapsing_header(self, label: str = ..., tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def add_collapsing_header(self, label: str = ..., tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def tab_bar(self, tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def add_tab_bar(self, tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def tab(self, label: str = ..., tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def add_tab(self, label: str = ..., tag: Optional[Union[str, int]] = ..., **kwargs: Any) -> MockItemContext: ...
    def handler_registry(self, **kwargs: Any) -> MockItemContext: ...
    def theme(self, **kwargs: Any) -> MockItemContext: ...
    def theme_component(self, **kwargs: Any) -> MockItemContext: ...
    def set_value(self, tag: Union[str, int], value: Any, trigger_callback: bool = ...) -> None: ...
    def get_value(self, tag: Union[str, int]) -> Any: ...
    def get_item_user_data(self, tag: Union[str, int]) -> Any: ...
    def set_item_user_data(self, tag: Union[str, int], user_data: Any) -> None: ...
    def get_item_label(self, tag: Union[str, int]) -> str: ...
    def set_item_label(self, tag: Union[str, int], label: str) -> None: ...
    def does_item_exist(self, tag: Union[str, int]) -> bool: ...
    def delete_item(self, tag: Union[str, int], children_only: bool = ...) -> None: ...
    def create_context(self) -> None: ...
    def destroy_context(self) -> None: ...
    def setup_dearpygui(self) -> None: ...
    def is_dearpygui_running(self) -> bool: ...
    def render_dearpygui_frame(self) -> None: ...
    def __enter__(self) -> MockDearPyGui: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
    def __getattr__(self, name: str) -> Any: ...

@contextlib.contextmanager
def headless_ui(scene: Optional[BaseScene] = ...) -> Iterator[MockDearPyGui]: ...

