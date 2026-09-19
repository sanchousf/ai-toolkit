from __future__ import annotations
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, TypeVar, Union

T = TypeVar("T")
HAS_RICH: bool

ProgressCallback = Callable[[str, float, float, str], None]

class ItemCountColumn:
    def render(self, task: Any) -> Any: ...

class TaskMessageColumn:
    def render(self, task: Any) -> Any: ...

class ProgressManager:
    enabled: bool
    use_rich: bool
    def __init__(
        self,
        enabled: bool = ...,
        use_rich: bool = ...,
        callback: Optional[ProgressCallback] = ...,
    ) -> None: ...
    @classmethod
    def get_current(cls) -> Optional[ProgressManager]: ...
    def start_task(self, description: str, total: Optional[float] = ...) -> int: ...
    def update(
        self,
        task_id: Optional[int] = ...,
        advance: float = ...,
        completed: Optional[float] = ...,
        total: Optional[float] = ...,
        description: Optional[str] = ...,
        message: Optional[str] = ...,
    ) -> None: ...
    def set_stage(self, stage_name: str, total: Optional[float] = ..., unit: str = ...) -> None: ...
    def finish_task(self, task_id: Optional[int] = ..., message: str = ...) -> None: ...
    def track(self, iterable: Iterable[T], description: str = ..., total: Optional[float] = ...) -> Iterable[T]: ...
    def close(self) -> None: ...
    def __enter__(self) -> ProgressManager: ...
    def __exit__(self, *args: Any) -> None: ...

class NullProgress(ProgressManager):
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

__all__: Sequence[str]

