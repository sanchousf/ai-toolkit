"""
Unified Progress Management Module for OfficePlan.

Provides multi-stage progress tracking across scripts, SDF meshing,
file exporting, and rendering with Rich progress bars, ASCII console fallbacks,
and GUI callback hooks.
"""

from __future__ import annotations
import sys
import time
from typing import Optional, Callable, Iterable, Any, TypeVar, Union, Dict, List

try:
    from rich.progress import (
        Progress,
        ProgressColumn,
        TextColumn,
        BarColumn,
        TaskProgressColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
        SpinnerColumn,
        Task,
    )
    from rich.text import Text
    from rich.console import Console
    HAS_RICH = True

    class ItemCountColumn(ProgressColumn):
        """Displays (completed/total [unit]) count in addition to the percentage."""
        def render(self, task: Task) -> Text:
            unit = task.fields.get("unit", "")
            unit_str = f" {unit}" if unit else ""
            if task.total is None or task.total <= 0:
                return Text(f"({int(task.completed)}{unit_str})", style="green")
            return Text(f"({int(task.completed)}/{int(task.total)}{unit_str})", style="green")

    class TaskMessageColumn(ProgressColumn):
        """Displays optional secondary status message."""
        def render(self, task: Task) -> Text:
            msg = task.fields.get("message", "")
            if not msg:
                return Text("")
            return Text(f" - {msg}", style="dim yellow")

except ImportError:
    HAS_RICH = False

    class ItemCountColumn:  # type: ignore[no-redef]
        """Fallback placeholder when rich is not installed."""
        def render(self, task: Any) -> Any:
            return ""

    class TaskMessageColumn:  # type: ignore[no-redef]
        """Fallback placeholder when rich is not installed."""
        def render(self, task: Any) -> Any:
            return ""

T = TypeVar("T")

ProgressCallback = Callable[[float, Optional[float], str, str], None]
# Callback signature: (current: float, total: Optional[float], stage: str, message: str)


class ProgressManager:
    """
    Multi-stage Progress Tracker and Visualizer.
    
    Supports:
    - Rich live progress bars with time elapsed, ETA, percentage, and item/block counts (M/N).
    - Clean console/ASCII fallback for non-TTY, pipe, or headless environments.
    - Custom callback notification for DearPyGui or external GUIs.
    - Nested / multi-phase subtask orchestration.
    """

    _current_manager: Optional[ProgressManager] = None

    def __init__(
        self,
        description: str = "Processing",
        total: Optional[float] = None,
        unit: Optional[str] = None,
        enabled: bool = True,
        use_rich: bool = True,
        callback: Optional[ProgressCallback] = None,
        console: Optional[Any] = None,
    ):
        self.description = description
        self.total = float(total) if total is not None else None
        self.unit = unit
        self.current = 0.0
        self.stage = description
        self.message = ""
        self.enabled = enabled
        self.callback = callback
        self._closed = False
        self._start_time = time.time()
        self._last_print_time = 0.0

        self.use_rich = bool(HAS_RICH and use_rich and enabled and sys.stdout.isatty())
        self._rich_progress: Optional[Any] = None
        self._main_task_id: Optional[int] = None
        self._subtasks: Dict[int, Any] = {}

        if self.use_rich:
            try:
                self._rich_progress = Progress(
                    SpinnerColumn(),
                    TextColumn("[bold cyan]{task.description}"),
                    BarColumn(bar_width=32),
                    TaskProgressColumn(),
                    ItemCountColumn(),
                    TextColumn("•"),
                    TimeElapsedColumn(),
                    TextColumn("•"),
                    TimeRemainingColumn(),
                    TaskMessageColumn(),
                    console=console or Console(highlight=False),
                    transient=False,
                )
                self._rich_progress.start()
                self._main_task_id = self._rich_progress.add_task(
                    self.description, total=self.total, completed=0, unit=self.unit, message=""
                )
            except Exception:
                self.use_rich = False
                self._rich_progress = None

    @classmethod
    def get_current(cls) -> Optional[ProgressManager]:
        """Get currently active ambient ProgressManager instance."""
        return cls._current_manager

    def set_as_current(self) -> None:
        """Register this manager as the ambient active instance."""
        ProgressManager._current_manager = self

    def __enter__(self) -> ProgressManager:
        self.set_as_current()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
        if ProgressManager._current_manager is self:
            ProgressManager._current_manager = None

    def start_task(self, description: str, total: Optional[float] = None, unit: Optional[str] = None) -> int:
        """Start a new named subtask or phase."""
        self.stage = description
        self.message = ""
        effective_unit = unit if unit is not None else self.unit
        if self.use_rich and self._rich_progress:
            task_id = self._rich_progress.add_task(
                description, total=total, completed=0, unit=effective_unit, message=""
            )
            self._subtasks[task_id] = {"total": total, "completed": 0, "desc": description, "unit": effective_unit}
            return task_id
        else:
            task_id = len(self._subtasks) + 1
            self._subtasks[task_id] = {"total": total, "completed": 0, "desc": description, "unit": effective_unit}
            if self.enabled:
                print(f"[PROGRESS] {description}...", flush=True)
            return task_id

    def update(
        self,
        advance: float = 1.0,
        completed: Optional[float] = None,
        task_id: Optional[int] = None,
        description: Optional[str] = None,
        message: str = "",
        unit: Optional[str] = None,
    ) -> None:
        """Update progress on the main task or a designated subtask."""
        if not self.enabled:
            return

        if description:
            self.stage = description
        if message:
            self.message = message
        if unit is not None:
            self.unit = unit

        target_id = task_id if task_id is not None else self._main_task_id

        if self.use_rich and self._rich_progress and target_id is not None:
            kwargs: Dict[str, Any] = {}
            if description:
                kwargs["description"] = description
            if message:
                kwargs["message"] = message
            if unit is not None:
                kwargs["unit"] = unit
            if completed is not None:
                kwargs["completed"] = completed
                self.current = completed
            else:
                kwargs["advance"] = advance
                self.current += advance
            self._rich_progress.update(target_id, **kwargs)
        else:
            if completed is not None:
                self.current = completed
            else:
                self.current += advance

            # Periodic console output (every 0.5s or on completion)
            now = time.time()
            is_complete = self.total is not None and self.current >= self.total
            if now - self._last_print_time >= 0.5 or is_complete:
                self._last_print_time = now
                effective_unit = unit if unit is not None else self.unit
                unit_str = f" {effective_unit}" if effective_unit else ""
                if self.total and self.total > 0:
                    pct = min(100.0, (self.current / self.total) * 100.0)
                    msg_suffix = f" - {message}" if message else ""
                    print(f"[{self.stage}] {pct:5.1f}% ({int(self.current)}/{int(self.total)}{unit_str}){msg_suffix}", flush=True)
                elif self.current > 0:
                    msg_suffix = f" - {message}" if message else ""
                    print(f"[{self.stage}] ({int(self.current)}{unit_str}){msg_suffix}", flush=True)

        if self.callback:
            try:
                self.callback(self.current, self.total, self.stage, self.message)
            except Exception:
                pass

    def set_stage(self, stage_name: str, total: Optional[float] = None, unit: Optional[str] = None) -> None:
        """Set or update current operational stage description, optional total, and optional unit."""
        self.stage = stage_name
        self.current = 0.0
        self.message = ""
        if total is not None:
            self.total = float(total)
        if unit is not None:
            self.unit = unit

        if self.use_rich and self._rich_progress and self._main_task_id is not None:
            kwargs: Dict[str, Any] = {"description": stage_name, "completed": 0, "message": ""}
            if total is not None:
                kwargs["total"] = total
            if unit is not None:
                kwargs["unit"] = unit
            self._rich_progress.update(self._main_task_id, **kwargs)
        elif self.enabled:
            print(f"[PROGRESS] Stage: {stage_name}", flush=True)

        if self.callback:
            try:
                self.callback(self.current, self.total, self.stage, self.message)
            except Exception:
                pass

    def finish_task(self, task_id: Optional[int] = None, message: str = "") -> None:
        """Mark a subtask as complete."""
        target_id = task_id if task_id is not None else self._main_task_id
        if self.use_rich and self._rich_progress and target_id is not None:
            task = self._rich_progress._tasks.get(target_id)
            if task and task.total:
                self._rich_progress.update(target_id, completed=task.total)
        if message and self.enabled:
            print(f"[PROGRESS] {self.stage}: {message}", flush=True)

    def track(
        self,
        iterable: Iterable[T],
        description: str = "Processing",
        total: Optional[int] = None,
        unit: Optional[str] = None,
    ) -> Iterable[T]:
        """Wrap an iterable to automatically update progress per item."""
        if total is None:
            try:
                total = len(iterable)  # type: ignore
            except (TypeError, AttributeError):
                total = None

        task_id = self.start_task(description, total=float(total) if total is not None else None, unit=unit)
        try:
            for item in iterable:
                yield item
                self.update(advance=1.0, task_id=task_id, unit=unit)
        finally:
            self.finish_task(task_id)

    def close(self) -> None:
        """Finalize and close the progress displays."""
        if self._closed:
            return
        self._closed = True
        if self.use_rich and self._rich_progress:
            try:
                self._rich_progress.stop()
            except Exception:
                pass
            self._rich_progress = None


class NullProgress(ProgressManager):
    """Silent, zero-overhead progress manager for when tracking is disabled."""

    def __init__(self, *args, **kwargs):
        super().__init__(enabled=False, use_rich=False)

    def start_task(self, description: str, total: Optional[float] = None) -> int:
        return 0

    def update(self, *args, **kwargs) -> None:
        pass

    def set_stage(self, stage_name: str, total: Optional[float] = None) -> None:
        pass

    def finish_task(self, task_id: Optional[int] = None, message: str = "") -> None:
        pass

    def track(self, iterable: Iterable[T], *args, **kwargs) -> Iterable[T]:
        return iterable

    def close(self) -> None:
        pass


__all__ = [
    "ProgressManager",
    "NullProgress",
    "ProgressCallback",
    "HAS_RICH",
    "ItemCountColumn",
    "TaskMessageColumn",
]

