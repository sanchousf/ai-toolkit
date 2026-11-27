"""
Global Undo / Redo History Manager for CAD Viewport & Scene Editing.
Supports reversible commands across transforms, bone poses, object properties,
visibility toggles, SDF operators, scratchpad strokes, measurements, and orbit pivots,
with automatic time-window coalescing for continuous slider drags.
"""

from __future__ import annotations
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Optional


@dataclass
class UndoEntry:
    """Single reversible action recorded on the global undo/redo stack."""

    label: str
    undo_fn: Callable[[], None]
    redo_fn: Callable[[], None]
    merge_key: Optional[str] = None
    timestamp: float = field(default_factory=time.monotonic)


class UndoManager:
    """
    Bounded command-based Undo/Redo stack with re-entrancy protection and
    coalescing support for continuous UI slider drags.
    """

    def __init__(self, max_history: int = 200) -> None:
        self.max_history: int = max(1, int(max_history))
        self._undo_stack: List[UndoEntry] = []
        self._redo_stack: List[UndoEntry] = []
        self._suspend_depth: int = 0
        self.on_change: Optional[Callable[[], None]] = None

    @property
    def is_suspended(self) -> bool:
        """True while replaying undo/redo or inside a ``suspend()`` block."""
        return self._suspend_depth > 0

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    @property
    def undo_count(self) -> int:
        return len(self._undo_stack)

    @property
    def redo_count(self) -> int:
        return len(self._redo_stack)

    @property
    def undo_label(self) -> Optional[str]:
        return self._undo_stack[-1].label if self._undo_stack else None

    @property
    def redo_label(self) -> Optional[str]:
        return self._redo_stack[-1].label if self._redo_stack else None

    @contextmanager
    def suspend(self) -> Iterator[None]:
        """Temporarily suppress recording new history entries (re-entrant safe)."""
        self._suspend_depth += 1
        try:
            yield
        finally:
            self._suspend_depth = max(0, self._suspend_depth - 1)

    def _notify_change(self) -> None:
        cb = self.on_change
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def record(
        self,
        label: str,
        undo_fn: Callable[[], None],
        redo_fn: Callable[[], None],
        *,
        merge_key: Optional[str] = None,
        merge_window_sec: float = 0.6,
    ) -> bool:
        """
        Record a reversible action on the undo stack.

        If ``merge_key`` matches the top entry and was recorded within ``merge_window_sec``,
        the top entry is updated in place (preserving its original ``undo_fn`` and updating
        its ``redo_fn``), so continuous slider drags coalesce into a single undo step.

        Returns True if recorded/coalesced, False if suppressed while suspended.
        """
        if self.is_suspended:
            return False

        now = time.monotonic()
        if (
            merge_key is not None
            and self._undo_stack
            and self._undo_stack[-1].merge_key == merge_key
            and (now - self._undo_stack[-1].timestamp) <= merge_window_sec
        ):
            top = self._undo_stack[-1]
            top.label = label
            top.redo_fn = redo_fn
            top.timestamp = now
        else:
            self._undo_stack.append(
                UndoEntry(
                    label=label,
                    undo_fn=undo_fn,
                    redo_fn=redo_fn,
                    merge_key=merge_key,
                    timestamp=now,
                )
            )
            if len(self._undo_stack) > self.max_history:
                del self._undo_stack[: len(self._undo_stack) - self.max_history]

        self._redo_stack.clear()
        self._notify_change()
        return True

    def undo(self) -> Optional[str]:
        """Undo the most recent action and move it to the redo stack. Returns its label or None."""
        if not self._undo_stack:
            return None
        entry = self._undo_stack.pop()
        with self.suspend():
            entry.undo_fn()
        self._redo_stack.append(entry)
        self._notify_change()
        return entry.label

    def redo(self) -> Optional[str]:
        """Redo the most recently undone action and move it back to the undo stack. Returns its label or None."""
        if not self._redo_stack:
            return None
        entry = self._redo_stack.pop()
        with self.suspend():
            entry.redo_fn()
        self._undo_stack.append(entry)
        self._notify_change()
        return entry.label

    def clear(self) -> None:
        """Clear both undo and redo history stacks."""
        if not self._undo_stack and not self._redo_stack:
            return
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._notify_change()


__all__ = ["UndoEntry", "UndoManager"]
