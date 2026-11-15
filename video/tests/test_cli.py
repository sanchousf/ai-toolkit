"""Tests for video/tracks.py CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from video.core.models import MediaInfo, ToolPaths, TrackInfo
from video.tracks import main


def _mock_tools() -> ToolPaths:
    return ToolPaths(
        mkvmerge=Path("/usr/bin/mkvmerge"),
        mkvextract=Path("/usr/bin/mkvextract"),
        mkvpropedit=Path("/usr/bin/mkvpropedit"),
    )


def test_cli_info_json(tmp_path: Path, capsys) -> None:
    vid = tmp_path / "clip.mkv"
    vid.write_bytes(b"v")
    info = MediaInfo(
        path=vid,
        container="Matroska",
        duration_seconds=10.0,
        tracks=[TrackInfo(id=0, type="video", codec="HEVC")],
    )
    with (
        patch("video.tracks.find_tools", return_value=_mock_tools()),
        patch("video.tracks.inspect_target", return_value=[info]),
    ):
        rc = main(["info", str(vid), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["container"] == "Matroska"
    assert data[0]["tracks"][0]["codec"] == "HEVC"


def test_cli_add_extract_remove_set_flags_dry_run(tmp_path: Path, capsys) -> None:
    vid = tmp_path / "clip.mkv"
    sub = tmp_path / "clip.en.srt"
    vid.write_bytes(b"v")
    sub.write_bytes(b"s")
    info = MediaInfo(
        path=vid,
        container="Matroska",
        tracks=[
            TrackInfo(id=0, type="video", codec="HEVC"),
            TrackInfo(id=1, type="audio", codec="AC3", language="eng"),
            TrackInfo(id=2, type="subtitles", codec="SRT", language="eng", codec_id="S_TEXT/UTF8"),
        ],
    )

    with (
        patch("video.tracks.find_tools", return_value=_mock_tools()),
        patch("video.core.backends.MkvToolNixBackend.inspect", return_value=info),
    ):
        assert main(["add", str(vid), "--track", str(sub), "--lang", "eng", "--dry-run"]) == 0
        assert main(["add", str(vid), "--auto-sidecars", "--sidecar-rule", ".srt:lang=eng,name=Subs,default=yes", "--dry-run"]) == 0
        assert main(["extract", str(vid), "--type", "subtitles", "--dry-run"]) == 0
        assert main(["remove", str(vid), "--no-subtitles", "--dry-run"]) == 0
        assert main(["set-flags", str(vid), "--id", "1", "--lang", "eng", "--default", "--dry-run"]) == 0
        assert main(["set-flags", str(vid), "--spec", "1:lang=eng,default=yes", "--spec", "2:lang=rus,name=Russian", "--dry-run"]) == 0
        assert main(["sample", str(vid), "--id", "1", "--start", "00:00:30", "--duration", "20", "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
