"""Tests for video/core/operations.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from video.core.models import MediaInfo, ToolPaths, TrackAddition, TrackInfo
from video.core.operations import (
    add_tracks,
    extract_tracks,
    inspect_target,
    remove_tracks,
    sample_audio,
    set_track_flags,
)


def _mock_tools() -> ToolPaths:
    return ToolPaths(
        mkvmerge=Path("/usr/bin/mkvmerge"),
        mkvextract=Path("/usr/bin/mkvextract"),
        mkvpropedit=Path("/usr/bin/mkvpropedit"),
        ffmpeg=Path("/usr/bin/ffmpeg"),
        ffprobe=Path("/usr/bin/ffprobe"),
    )


def _sample_info(path: Path) -> MediaInfo:
    return MediaInfo(
        path=path,
        container="Matroska",
        tracks=[
            TrackInfo(id=0, type="video", codec="HEVC"),
            TrackInfo(id=1, type="audio", codec="AC3", language="eng", codec_id="A_AC3"),
            TrackInfo(id=2, type="subtitles", codec="SRT", language="eng", codec_id="S_TEXT/UTF8"),
        ],
    )


def test_add_tracks_dry_run_and_auto_sidecars(tmp_path: Path) -> None:
    vid = tmp_path / "film.mkv"
    sub = tmp_path / "film.spa.srt"
    vid.write_bytes(b"video")
    sub.write_bytes(b"sub")

    res = add_tracks(
        tmp_path,
        auto_sidecars=True,
        in_place=True,
        dry_run=True,
        tools=_mock_tools(),
    )
    assert len(res) == 1
    assert res[0].dry_run is True
    assert res[0].output == vid
    assert str(sub) in res[0].command


def test_add_tracks_in_place_replaces_file(tmp_path: Path) -> None:
    vid = tmp_path / "film.mkv"
    sub = tmp_path / "film.en.srt"
    vid.write_bytes(b"old-video")
    sub.write_bytes(b"sub")

    def fake_run(cmd: list[str]) -> None:
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"new-video")

    with patch("video.core.operations.run_subprocess", side_effect=fake_run):
        res = add_tracks(
            vid,
            tracks=[TrackAddition(path=sub, language="eng")],
            in_place=True,
            tools=_mock_tools(),
        )
    assert len(res) == 1
    assert res[0].success is True
    assert vid.read_bytes() == b"new-video"


def test_extract_and_remove_tracks_dry_run(tmp_path: Path) -> None:
    vid = tmp_path / "show.mkv"
    vid.write_bytes(b"video")
    info = _sample_info(vid)

    with patch("video.core.backends.MkvToolNixBackend.inspect", return_value=info):
        ext_res = extract_tracks(
            vid,
            track_types={"subtitles"},
            output_dir=tmp_path / "subs",
            dry_run=True,
            tools=_mock_tools(),
        )
        assert len(ext_res) == 1
        assert ext_res[0].extracted_files == [tmp_path / "subs" / "show.track2.eng.srt"]

        rem_res = remove_tracks(
            vid,
            remove_types={"subtitles"},
            dry_run=True,
            tools=_mock_tools(),
        )
        assert len(rem_res) == 1
        assert "--no-subtitles" in rem_res[0].command

        with pytest.raises(RuntimeError, match="Refusing to remove all tracks"):
            remove_tracks(
                vid,
                remove_ids={0, 1, 2},
                dry_run=True,
                tools=_mock_tools(),
            )


def test_inspect_and_set_flags_dry_run(tmp_path: Path) -> None:
    vid = tmp_path / "doc.mkv"
    vid.write_bytes(b"video")
    info = _sample_info(vid)

    with patch("video.core.backends.MkvToolNixBackend.inspect", return_value=info):
        infos = inspect_target(vid, tools=_mock_tools())
        assert len(infos) == 1
        assert len(infos[0].tracks) == 3

    res = set_track_flags(vid, track_id=1, language="eng", default=True, dry_run=True, tools=_mock_tools())
    assert len(res) == 1
    assert "track:2" in res[0].command

    sample_res = sample_audio(
        vid,
        track_id=1,
        start="00:01:00",
        duration_seconds=30,
        output=tmp_path / "clip.mka",
        dry_run=True,
        tools=_mock_tools(),
    )
    assert sample_res.output == tmp_path / "clip.mka"
    assert "--split" in sample_res.command
    assert "parts:00:01:00-00:01:30" in sample_res.command
