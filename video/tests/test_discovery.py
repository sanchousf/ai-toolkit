"""Tests for video/core/discovery.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from video.core.discovery import (
    discover_videos,
    find_sidecar_tracks,
    find_tools,
    normalize_language,
    parse_sidecar_metadata,
)


def test_normalize_language() -> None:
    assert normalize_language("en") == "eng"
    assert normalize_language("ES") == "spa"
    assert normalize_language("eng") == "eng"
    assert normalize_language(None) is None


def test_discover_videos_file_and_dir(tmp_path: Path) -> None:
    v1 = tmp_path / "a.mkv"
    v2 = tmp_path / "b.mp4"
    sub = tmp_path / "nested"
    sub.mkdir()
    v3 = sub / "c.mkv"
    ignored = tmp_path / "notes.txt"
    for p in (v1, v2, v3, ignored):
        p.write_bytes(b"data")

    assert discover_videos(v1) == [v1]
    assert discover_videos(tmp_path, recursive=False) == [v1, v2]
    assert discover_videos(tmp_path, recursive=True) == [v1, v2, v3]
    assert discover_videos(tmp_path, recursive=True, extensions=[".mp4"]) == [v2]

    with pytest.raises(FileNotFoundError):
        discover_videos(tmp_path / "missing.mkv")


def test_parse_sidecar_metadata() -> None:
    video = Path("Movie (2024).mkv")
    assert parse_sidecar_metadata(video, Path("Movie (2024).srt")) == (None, False, None)
    assert parse_sidecar_metadata(video, Path("Movie (2024).en.srt")) == ("eng", False, None)
    assert parse_sidecar_metadata(video, Path("Movie (2024).spa.forced.ass")) == ("spa", True, None)
    assert parse_sidecar_metadata(video, Path("Movie (2024).eng.Commentary.ac3")) == (
        "eng",
        False,
        "Commentary",
    )


def test_find_sidecar_tracks(tmp_path: Path) -> None:
    video = tmp_path / "Episode01.mkv"
    video.write_bytes(b"v")
    s1 = tmp_path / "Episode01.en.srt"
    s2 = tmp_path / "Episode01.jpn.forced.ass"
    other = tmp_path / "Episode02.en.srt"
    for p in (s1, s2, other):
        p.write_bytes(b"s")

    found = find_sidecar_tracks(video)
    assert [t.path for t in found] == [s1, s2]
    assert found[0].language == "eng"
    assert found[0].forced is None
    assert found[1].language == "jpn"
    assert found[1].forced is True


def test_find_tools_custom_dir(tmp_path: Path) -> None:
    mkv_dir = tmp_path / "mkv"
    mkv_dir.mkdir()
    ff_dir = tmp_path / "ff"
    ff_dir.mkdir()
    for name in ("mkvmerge", "mkvextract", "mkvpropedit"):
        (mkv_dir / (f"{name}.exe" if __import__("os").name == "nt" else name)).write_bytes(b"")
    for name in ("ffmpeg", "ffprobe"):
        (ff_dir / (f"{name}.exe" if __import__("os").name == "nt" else name)).write_bytes(b"")

    tools = find_tools(mkvtoolnix_dir=mkv_dir, ffmpeg_dir=ff_dir)
    assert tools.has_mkvtoolnix
    assert tools.has_ffmpeg
    assert tools.mkvpropedit is not None
