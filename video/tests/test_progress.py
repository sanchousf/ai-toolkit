"""Tests for video/core/progress.py and streaming progress parsing."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from video.core.backends import run_subprocess
from video.core.progress import BatchProgress, parse_progress_line


def test_parse_progress_line() -> None:
    assert parse_progress_line("Progress: 42%") == 42
    assert parse_progress_line("Progression : 75%") == 75
    assert parse_progress_line("frame= 100 time=00:00:30.00 bitrate=1000kbits/s", duration_seconds=60.0) == 50
    assert parse_progress_line("no numbers here") is None


def test_batch_progress_rendering() -> None:
    buf = io.StringIO()
    bar = BatchProgress(total=2, enabled=True, stream=buf, bar_width=10)
    f1 = Path("Episode_01.mkv")
    f2 = Path("Episode_02.mkv")

    bar.start_file(f1)
    bar.update_file(f1, 50)
    line = bar.format_line()
    assert "1/2" in line
    assert "25%" in line
    assert "Episode_01.mkv (50%)" in line
    assert "elapsed " in line
    assert "ETA " in line

    bar.finish_file(f1)
    bar.start_file(f2)
    bar.update_file(f2, 50)
    line2 = bar.format_line()
    assert "2/2" in line2
    assert "75%" in line2
    assert "Episode_02.mkv (50%)" in line2

    bar.finish_file(f2)
    bar.finish()
    rendered = buf.getvalue()
    assert "100%" in rendered
    assert "Done in" in rendered


def test_run_subprocess_streams_progress() -> None:
    seen: list[int] = []
    script = (
        "import sys; "
        "sys.stdout.write('Progression : 10%\\r'); sys.stdout.flush(); "
        "sys.stdout.write('Progression : 60%\\r'); sys.stdout.flush(); "
        "sys.stdout.write('Progression : 100%\\n'); sys.stdout.flush()"
    )
    run_subprocess([sys.executable, "-c", script], on_progress=seen.append)
    assert seen == [10, 60, 100]
