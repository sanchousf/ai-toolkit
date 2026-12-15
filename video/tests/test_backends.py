"""Tests for video/core/backends.py."""

from __future__ import annotations

from pathlib import Path

from video.core.backends import (
    FFmpegBackend,
    MkvToolNixBackend,
    compute_kept_tracks,
    extension_for_track,
)
from video.core.models import MediaInfo, ToolPaths, TrackAddition, TrackInfo


def _dummy_tools() -> ToolPaths:
    return ToolPaths(
        mkvmerge=Path("/usr/bin/mkvmerge"),
        mkvextract=Path("/usr/bin/mkvextract"),
        mkvpropedit=Path("/usr/bin/mkvpropedit"),
        ffmpeg=Path("/usr/bin/ffmpeg"),
        ffprobe=Path("/usr/bin/ffprobe"),
    )


def test_parse_mkvmerge_json() -> None:
    sample = {
        "container": {"type": "Matroska", "properties": {"duration": 120_500_000_000}},
        "tracks": [
            {
                "id": 0,
                "type": "video",
                "codec": "HEVC/H.265/MPEG-H",
                "properties": {"language": "und", "default_track": True, "codec_id": "V_MPEGH/ISO/HEVC"},
            },
            {
                "id": 1,
                "type": "audio",
                "codec": "AC-3",
                "properties": {
                    "language": "eng",
                    "track_name": "English 5.1",
                    "default_track": True,
                    "audio_channels": 6,
                    "codec_id": "A_AC3",
                },
            },
            {
                "id": 2,
                "type": "subtitles",
                "codec": "SubRip/SRT",
                "properties": {"language": "spa", "forced_track": True, "codec_id": "S_TEXT/UTF8"},
            },
        ],
    }
    info = MkvToolNixBackend.parse_mkvmerge_json(Path("movie.mkv"), sample)
    assert info.container == "Matroska"
    assert info.duration_seconds == 120.5
    assert len(info.tracks) == 3
    assert info.tracks[1].channels == 6
    assert info.tracks[2].forced is True
    assert extension_for_track(info.tracks[1]) == ".ac3"
    assert extension_for_track(info.tracks[2]) == ".srt"


def test_mkv_build_add_command_with_sub_charset() -> None:
    tools = ToolPaths(mkvmerge=Path("/usr/bin/mkvmerge"), mkvextract=Path("/usr/bin/mkvextract"))
    be = MkvToolNixBackend(tools)
    cmd = be.build_add_command(
        Path("ep.mkv"),
        Path("out.mkv"),
        [TrackAddition(path=Path("ep.srt"), language="rus", name="Russian [MC-Ent]", default=False, charset="cp1251")],
    )
    assert "--sub-charset" in cmd
    idx = cmd.index("--sub-charset")
    assert cmd[idx + 1] == "0:cp1251"


def test_parse_ffprobe_json() -> None:
    sample = {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "60.25"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "h264", "disposition": {"default": 1}},
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "tags": {"language": "eng", "title": "Stereo"},
                "disposition": {"default": 1, "forced": 0},
            },
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "fre"},
                "disposition": {"default": 0, "forced": 1},
            },
        ],
    }
    info = FFmpegBackend.parse_ffprobe_json(Path("clip.mp4"), sample)
    assert info.duration_seconds == 60.25
    assert [t.type for t in info.tracks] == ["video", "audio", "subtitles"]
    assert info.tracks[1].name == "Stereo"
    assert info.tracks[2].forced is True


def test_mkvtoolnix_commands() -> None:
    be = MkvToolNixBackend(_dummy_tools())
    info = MediaInfo(
        path=Path("in.mkv"),
        container="Matroska",
        tracks=[
            TrackInfo(id=0, type="video", codec="HEVC"),
            TrackInfo(id=1, type="audio", codec="AC3", language="eng"),
            TrackInfo(id=2, type="audio", codec="AC3", language="rus"),
            TrackInfo(id=3, type="subtitles", codec="SRT", language="eng", codec_id="S_TEXT/UTF8"),
        ],
    )

    add_cmd = be.build_add_command(
        Path("in.mkv"),
        Path("out.mkv"),
        [TrackAddition(path=Path("sub.srt"), language="en", name="English", default=True, forced=False, delay_ms=250)],
    )
    assert "--language" in add_cmd and "0:eng" in add_cmd
    assert "--sync" in add_cmd and "0:250" in add_cmd
    assert add_cmd[-1] == "sub.srt"

    ext_cmd = be.build_extract_command(Path("in.mkv"), [(info.tracks[3], Path("out.srt"))])
    assert ext_cmd[-2:] == ["tracks", "3:out.srt"]

    kept = compute_kept_tracks(info, remove_langs={"rus"}, remove_types={"subtitles"})
    rem_cmd = be.build_remove_command(Path("in.mkv"), Path("out.mkv"), info, kept)
    assert "--audio-tracks" in rem_cmd and "1" in rem_cmd
    assert "--no-subtitles" in rem_cmd

    flags_cmd = be.build_set_flags_command(
        Path("in.mkv"), track_id=1, language="en", name="Main", default=True, forced=False
    )
    assert "--edit" in flags_cmd and "track:2" in flags_cmd
    assert "flag-default=1" in flags_cmd
    assert "flag-forced=0" in flags_cmd


def test_ffmpeg_commands_use_stream_copy() -> None:
    be = FFmpegBackend(_dummy_tools())
    info = MediaInfo(
        path=Path("in.mp4"),
        container="mp4",
        tracks=[
            TrackInfo(id=0, type="video", codec="h264"),
            TrackInfo(id=1, type="audio", codec="aac", language="eng"),
        ],
    )
    add_cmd = be.build_add_command(
        Path("in.mp4"),
        Path("out.mp4"),
        [TrackAddition(path=Path("sub.srt"), language="es", default=True)],
        existing_info=info,
    )
    assert "-c" in add_cmd and "copy" in add_cmd
    assert "language=spa" in add_cmd

    rem_cmd = be.build_remove_command(Path("in.mp4"), Path("out.mp4"), [info.tracks[0]])
    assert "-map" in rem_cmd and "0:0" in rem_cmd and "-c" in rem_cmd and "copy" in rem_cmd
