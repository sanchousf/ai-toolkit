"""Thread-safe terminal progress bar for single-file and batch video operations."""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Optional, TextIO

_PERCENT_RE = re.compile(r"(\d{1,3})%")
_FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")


def parse_progress_line(
    line: str,
    duration_seconds: Optional[float] = None,
) -> Optional[int]:
    """Extract a 0..100 completion percentage from mkvmerge/mkvextract/ffmpeg output."""
    match = _PERCENT_RE.search(line)
    if match:
        pct = int(match.group(1))
        if 0 <= pct <= 100:
            return pct

    if duration_seconds and duration_seconds > 0:
        t_match = _FFMPEG_TIME_RE.search(line)
        if t_match:
            h, m, s = int(t_match.group(1)), int(t_match.group(2)), float(t_match.group(3))
            elapsed = h * 3600 + m * 60 + s
            return max(0, min(99, int((elapsed / duration_seconds) * 100)))
    return None


class BatchProgress:
    """Thread-safe progress renderer showing overall and current-file progress."""

    def __init__(
        self,
        total: int,
        enabled: bool = True,
        stream: Optional[TextIO] = None,
        bar_width: int = 24,
    ) -> None:
        self.total = max(1, total)
        self.enabled = enabled and total > 0
        self.stream = stream or sys.stderr
        self.bar_width = bar_width
        self._lock = threading.Lock()
        self._completed = 0
        self._active: dict[str, int] = {}
        self._current_label = ""
        self._last_len = 0
        self._start_time = time.monotonic()
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())

    def start_file(self, path: Path) -> None:
        """Mark a file as actively processing at 0%."""
        if not self.enabled:
            return
        with self._lock:
            self._active[path.name] = 0
            self._current_label = path.name
            self._render_locked()

    def update_file(self, path: Path, percent: int) -> None:
        """Update the current file's percentage (0..100)."""
        if not self.enabled:
            return
        clamped = max(0, min(100, percent))
        with self._lock:
            self._active[path.name] = clamped
            self._current_label = path.name
            self._render_locked()

    def finish_file(self, path: Path) -> None:
        """Mark a file as 100% completed."""
        if not self.enabled:
            return
        with self._lock:
            self._active.pop(path.name, None)
            self._completed += 1
            self._current_label = path.name
            self._render_locked(force_line=not self._is_tty)

    def finish(self) -> None:
        """Finalize the progress display with a newline."""
        if not self.enabled:
            return
        with self._lock:
            self._render_locked(done=True, force_line=not self._is_tty)
            if self._is_tty:
                self.stream.write("\n")
                self.stream.flush()

    def _overall_percent_locked(self) -> int:
        active_sum = sum(self._active.values())
        total_pct = (self._completed * 100 + active_sum) / self.total
        return max(0, min(100, int(total_pct)))

    def format_line(self, done: bool = False) -> str:
        """Format the current progress line (safe to call under lock)."""
        overall_pct = 100 if done else self._overall_percent_locked()
        filled = int(self.bar_width * overall_pct / 100)
        bar = "=" * filled + ("-" * (self.bar_width - filled))
        shown_idx = min(self.total, self._completed + (0 if done or not self._active else 1))
        elapsed = time.monotonic() - self._start_time

        if done:
            detail = f"Done in {elapsed:.1f}s"
        elif self._current_label:
            name = self._current_label
            if len(name) > 36:
                name = f"...{name[-33:]}"
            cur_pct = self._active.get(self._current_label, 100)
            detail = f"{name} ({cur_pct}%)"
        else:
            detail = "Working..."

        return f"[{bar}] {shown_idx}/{self.total} ({overall_pct:3d}%) | {detail}"

    def _render_locked(self, done: bool = False, force_line: bool = False) -> None:
        line = self.format_line(done=done)
        if self._is_tty:
            pad = max(0, self._last_len - len(line))
            self.stream.write(f"\r{line}{' ' * pad}")
            self._last_len = len(line)
            self.stream.flush()
        elif force_line:
            self.stream.write(f"{line}\n")
            self.stream.flush()
