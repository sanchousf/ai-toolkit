"""Lossless (zero-reencode) backends wrapping MKVToolNix and FFmpeg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable, Optional

from video.core.discovery import normalize_language
from video.core.models import (
    MediaInfo,
    ToolPaths,
    TrackAddition,
    TrackFlagEdit,
    TrackInfo,
    normalize_track_type,
)
from video.core.progress import parse_progress_line

MKV_EXTENSIONS: frozenset[str] = frozenset({".mkv", ".mka", ".mks", ".mk3d", ".webm"})

_CODEC_EXT_MAP: dict[str, str] = {
    # Subtitles
    "s_text/utf8": ".srt",
    "subrip": ".srt",
    "srt": ".srt",
    "s_text/ass": ".ass",
    "ass": ".ass",
    "s_text/ssa": ".ssa",
    "ssa": ".ssa",
    "s_text/webvtt": ".vtt",
    "webvtt": ".vtt",
    "s_hdmv/pgs": ".sup",
    "hdmv_pgs_subtitle": ".sup",
    "s_vobsub": ".sub",
    "dvd_subtitle": ".sub",
    # Audio
    "a_aac": ".aac",
    "aac": ".aac",
    "a_ac3": ".ac3",
    "ac3": ".ac3",
    "a_eac3": ".eac3",
    "eac3": ".eac3",
    "a_dts": ".dts",
    "dts": ".dts",
    "a_truehd": ".thd",
    "truehd": ".thd",
    "a_flac": ".flac",
    "flac": ".flac",
    "a_mpeg/l3": ".mp3",
    "mp3": ".mp3",
    "a_opus": ".opus",
    "opus": ".opus",
    "a_vorbis": ".ogg",
    "vorbis": ".ogg",
    "pcm_s16le": ".wav",
    "pcm_s24le": ".wav",
    "pcm_s32le": ".wav",
}


def extension_for_track(track: TrackInfo) -> str:
    """Choose an appropriate elementary/container file extension for extracting a track."""
    candidates = [
        (track.codec_id or "").lower(),
        track.codec.lower(),
    ]
    for key in candidates:
        if key in _CODEC_EXT_MAP:
            return _CODEC_EXT_MAP[key]
        if key.startswith("a_aac"):
            return ".aac"
        if key.startswith("a_dts"):
            return ".dts"
        if key.startswith("a_pcm"):
            return ".wav"
    if track.type == "subtitles":
        return ".mks"
    if track.type == "audio":
        return ".mka"
    return ".mkv"


def run_subprocess(
    cmd: list[str],
    on_progress: Optional[Callable[[int], None]] = None,
    duration_seconds: Optional[float] = None,
) -> subprocess.CompletedProcess[str]:
    """Run an external tool command and raise RuntimeError on non-zero exit.

    When `on_progress` is provided, streams stdout/stderr in real time and invokes
    `on_progress(percent)` whenever a 0..100 progress update is parsed.
    """
    if on_progress is None:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n{detail}")
        return proc

    popen = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    collected: list[str] = []
    last_pct = -1
    buf: list[str] = []
    assert popen.stdout is not None
    while True:
        ch = popen.stdout.read(1)
        if ch == "":
            break
        if ch in ("\r", "\n"):
            line = "".join(buf)
            buf.clear()
            if line:
                collected.append(line)
                pct = parse_progress_line(line, duration_seconds=duration_seconds)
                if pct is not None and pct > last_pct:
                    last_pct = pct
                    on_progress(pct)
        else:
            buf.append(ch)
    if buf:
        line = "".join(buf)
        collected.append(line)
        pct = parse_progress_line(line, duration_seconds=duration_seconds)
        if pct is not None and pct > last_pct:
            last_pct = pct
            on_progress(pct)

    rc = popen.wait()
    output_text = "\n".join(collected)
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}\n{output_text.strip()}")
    if last_pct < 100:
        on_progress(100)
    return subprocess.CompletedProcess(cmd, rc, stdout=output_text, stderr="")


def compute_kept_tracks(
    info: MediaInfo,
    remove_ids: Optional[set[int]] = None,
    remove_types: Optional[set[str]] = None,
    remove_langs: Optional[set[str]] = None,
    keep_langs: Optional[set[str]] = None,
) -> list[TrackInfo]:
    """Return tracks from `info` that survive the given removal filters."""
    r_ids = remove_ids or set()
    r_types = {normalize_track_type(t) for t in (remove_types or set())}
    r_langs = {normalize_language(l) or l.lower() for l in (remove_langs or set())}
    k_langs = {normalize_language(l) or l.lower() for l in (keep_langs or set())}

    kept: list[TrackInfo] = []
    for track in info.tracks:
        if track.id in r_ids:
            continue
        if track.type in r_types:
            continue
        t_lang = normalize_language(track.language) or (track.language.lower() if track.language else None)
        if r_langs and t_lang in r_langs:
            continue
        # keep_langs filters audio/subtitle tracks while preserving video tracks
        if k_langs and track.type in {"audio", "subtitles"} and t_lang not in k_langs:
            continue
        kept.append(track)
    return kept


class MkvToolNixBackend:
    """Lossless Matroska backend using mkvmerge, mkvextract, and mkvpropedit."""

    name = "mkvtoolnix"

    def __init__(self, tools: ToolPaths) -> None:
        self.tools = tools

    def inspect(self, path: Path) -> MediaInfo:
        """Inspect a media file using `mkvmerge -J`."""
        if not self.tools.mkvmerge:
            raise RuntimeError("mkvmerge binary not found.")
        proc = run_subprocess([str(self.tools.mkvmerge), "-J", str(path)])
        data = json.loads(proc.stdout)
        return self.parse_mkvmerge_json(path, data)

    @staticmethod
    def parse_mkvmerge_json(path: Path, data: dict) -> MediaInfo:
        """Parse `mkvmerge -J` JSON output into a `MediaInfo` object."""
        container_data = data.get("container", {})
        c_props = container_data.get("properties", {})
        duration_ns = c_props.get("duration")
        duration_s = float(duration_ns) / 1e9 if duration_ns is not None else None

        type_counts: dict[str, int] = {}
        tracks: list[TrackInfo] = []
        for raw in data.get("tracks", []):
            t_type = normalize_track_type(raw.get("type", "other"))
            t_idx = type_counts.get(t_type, 0)
            type_counts[t_type] = t_idx + 1
            props = raw.get("properties", {})
            tracks.append(
                TrackInfo(
                    id=int(raw["id"]),
                    type=t_type,
                    codec=str(raw.get("codec", "unknown")),
                    language=props.get("language"),
                    name=props.get("track_name"),
                    default=bool(props.get("default_track", False)),
                    forced=bool(props.get("forced_track", False)),
                    channels=props.get("audio_channels"),
                    uid=props.get("uid"),
                    codec_id=props.get("codec_id"),
                    type_index=t_idx,
                )
            )
        return MediaInfo(
            path=path,
            container=str(container_data.get("type", "Matroska")),
            tracks=tracks,
            duration_seconds=duration_s,
        )

    def build_add_command(
        self,
        source: Path,
        output: Path,
        additions: list[TrackAddition],
    ) -> list[str]:
        """Build an `mkvmerge` command to losslessly mux external tracks into `output`."""
        if not self.tools.mkvmerge:
            raise RuntimeError("mkvmerge binary not found.")
        cmd = [str(self.tools.mkvmerge), "-o", str(output), str(source)]
        for add in additions:
            if add.language:
                lang = normalize_language(add.language) or add.language
                cmd.extend(["--language", f"0:{lang}"])
            if add.name:
                cmd.extend(["--track-name", f"0:{add.name}"])
            if add.default is not None:
                cmd.extend(["--default-track-flag", f"0:{'yes' if add.default else 'no'}"])
            if add.forced is not None:
                cmd.extend(["--forced-display-flag", f"0:{'yes' if add.forced else 'no'}"])
            if add.delay_ms:
                cmd.extend(["--sync", f"0:{add.delay_ms}"])
            if add.charset:
                cmd.extend(["--sub-charset", f"0:{add.charset}"])
            cmd.append(str(add.path))
        return cmd

    def build_extract_command(
        self,
        source: Path,
        track_outputs: list[tuple[TrackInfo, Path]],
    ) -> list[str]:
        """Build an `mkvextract tracks` command."""
        if not self.tools.mkvextract:
            raise RuntimeError("mkvextract binary not found.")
        cmd = [str(self.tools.mkvextract), str(source), "tracks"]
        for track, out_path in track_outputs:
            cmd.append(f"{track.id}:{out_path}")
        return cmd

    def build_remove_command(
        self,
        source: Path,
        output: Path,
        info: MediaInfo,
        kept_tracks: list[TrackInfo],
    ) -> list[str]:
        """Build an `mkvmerge` command keeping only `kept_tracks`."""
        if not self.tools.mkvmerge:
            raise RuntimeError("mkvmerge binary not found.")
        cmd = [str(self.tools.mkvmerge), "-o", str(output)]

        kept_ids_by_type: dict[str, list[int]] = {"video": [], "audio": [], "subtitles": []}
        orig_counts: dict[str, int] = {"video": 0, "audio": 0, "subtitles": 0}
        for t in info.tracks:
            if t.type in orig_counts:
                orig_counts[t.type] += 1
        for t in kept_tracks:
            if t.type in kept_ids_by_type:
                kept_ids_by_type[t.type].append(t.id)

        if orig_counts["video"] > 0 and len(kept_ids_by_type["video"]) < orig_counts["video"]:
            if not kept_ids_by_type["video"]:
                cmd.append("--no-video")
            else:
                cmd.extend(["--video-tracks", ",".join(str(i) for i in kept_ids_by_type["video"])])

        if orig_counts["audio"] > 0 and len(kept_ids_by_type["audio"]) < orig_counts["audio"]:
            if not kept_ids_by_type["audio"]:
                cmd.append("--no-audio")
            else:
                cmd.extend(["--audio-tracks", ",".join(str(i) for i in kept_ids_by_type["audio"])])

        if orig_counts["subtitles"] > 0 and len(kept_ids_by_type["subtitles"]) < orig_counts["subtitles"]:
            if not kept_ids_by_type["subtitles"]:
                cmd.append("--no-subtitles")
            else:
                cmd.extend(
                    ["--subtitle-tracks", ",".join(str(i) for i in kept_ids_by_type["subtitles"])]
                )

        cmd.append(str(source))
        return cmd

    def build_set_flags_command(
        self,
        source: Path,
        track_id: int,
        language: Optional[str] = None,
        name: Optional[str] = None,
        default: Optional[bool] = None,
        forced: Optional[bool] = None,
    ) -> list[str]:
        """Build an `mkvpropedit` command for instant in-place header/flag updates."""
        return self.build_multi_set_flags_command(
            source,
            [
                TrackFlagEdit(
                    track_id=track_id,
                    language=language,
                    name=name,
                    default=default,
                    forced=forced,
                )
            ],
        )

    def build_multi_set_flags_command(
        self,
        source: Path,
        edits: list[TrackFlagEdit],
    ) -> list[str]:
        """Build a single `mkvpropedit` command updating multiple tracks in-place."""
        if not self.tools.mkvpropedit:
            raise RuntimeError("mkvpropedit binary not found.")
        if not edits:
            raise ValueError("At least one track edit is required.")
        cmd = [str(self.tools.mkvpropedit), str(source)]
        for edit in edits:
            cmd.extend(["--edit", f"track:{edit.track_id + 1}"])
            if edit.language is not None:
                lang = normalize_language(edit.language) or edit.language
                cmd.extend(["--set", f"language={lang}"])
            if edit.name is not None:
                if edit.name == "":
                    cmd.extend(["--delete", "name"])
                else:
                    cmd.extend(["--set", f"name={edit.name}"])
            if edit.default is not None:
                cmd.extend(["--set", f"flag-default={'1' if edit.default else '0'}"])
            if edit.forced is not None:
                cmd.extend(["--set", f"flag-forced={'1' if edit.forced else '0'}"])
        return cmd

    def build_sample_audio_command(
        self,
        source: Path,
        output: Path,
        track_id: Optional[int] = None,
        start: str = "00:01:00",
        end: str = "00:01:45",
    ) -> list[str]:
        """Build an `mkvmerge` command to cut a short audio-only `.mka` sample."""
        if not self.tools.mkvmerge:
            raise RuntimeError("mkvmerge binary not found.")
        cmd = [str(self.tools.mkvmerge), "-o", str(output), "--no-video", "--no-subtitles"]
        if track_id is not None:
            cmd.extend(["--audio-tracks", str(track_id)])
        cmd.extend(["--split", f"parts:{start}-{end}", str(source)])
        return cmd


class FFmpegBackend:
    """Lossless universal container backend using `ffmpeg -c copy` and `ffprobe`."""

    name = "ffmpeg"

    def __init__(self, tools: ToolPaths) -> None:
        self.tools = tools

    def inspect(self, path: Path) -> MediaInfo:
        """Inspect a media file using `ffprobe -of json`."""
        if not self.tools.ffprobe:
            raise RuntimeError("ffprobe binary not found.")
        cmd = [
            str(self.tools.ffprobe),
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
        proc = run_subprocess(cmd)
        data = json.loads(proc.stdout)
        return self.parse_ffprobe_json(path, data)

    @staticmethod
    def parse_ffprobe_json(path: Path, data: dict) -> MediaInfo:
        """Parse `ffprobe` JSON output into a `MediaInfo` object."""
        fmt = data.get("format", {})
        dur_raw = fmt.get("duration")
        duration_s = float(dur_raw) if dur_raw is not None else None

        type_counts: dict[str, int] = {}
        tracks: list[TrackInfo] = []
        for stream in data.get("streams", []):
            t_type = normalize_track_type(stream.get("codec_type", "other"))
            t_idx = type_counts.get(t_type, 0)
            type_counts[t_type] = t_idx + 1
            tags = stream.get("tags", {}) or {}
            disp = stream.get("disposition", {}) or {}
            tracks.append(
                TrackInfo(
                    id=int(stream["index"]),
                    type=t_type,
                    codec=str(stream.get("codec_name", "unknown")),
                    language=tags.get("language"),
                    name=tags.get("title"),
                    default=bool(disp.get("default", 0)),
                    forced=bool(disp.get("forced", 0)),
                    channels=stream.get("channels"),
                    type_index=t_idx,
                )
            )
        return MediaInfo(
            path=path,
            container=str(fmt.get("format_name", path.suffix.lstrip("."))),
            tracks=tracks,
            duration_seconds=duration_s,
        )

    def build_add_command(
        self,
        source: Path,
        output: Path,
        additions: list[TrackAddition],
        existing_info: Optional[MediaInfo] = None,
    ) -> list[str]:
        """Build an `ffmpeg -c copy` command to mux external tracks without re-encoding."""
        if not self.tools.ffmpeg:
            raise RuntimeError("ffmpeg binary not found.")
        cmd = [str(self.tools.ffmpeg), "-y", "-i", str(source)]
        for add in additions:
            if add.delay_ms:
                cmd.extend(["-itsoffset", f"{add.delay_ms / 1000.0:.3f}"])
            if add.charset:
                cmd.extend(["-sub_charenc", add.charset])
            cmd.extend(["-i", str(add.path)])

        cmd.extend(["-map", "0"])
        for idx in range(1, len(additions) + 1):
            cmd.extend(["-map", str(idx)])
        cmd.extend(["-c", "copy"])

        base_count = len(existing_info.tracks) if existing_info else 0
        for idx, add in enumerate(additions):
            stream_idx = base_count + idx
            if add.language:
                lang = normalize_language(add.language) or add.language
                cmd.extend([f"-metadata:s:{stream_idx}", f"language={lang}"])
            if add.name:
                cmd.extend([f"-metadata:s:{stream_idx}", f"title={add.name}"])
            dispositions: list[str] = []
            if add.default:
                dispositions.append("default")
            if add.forced:
                dispositions.append("forced")
            if dispositions:
                cmd.extend([f"-disposition:{stream_idx}", "+".join(dispositions)])
            elif add.default is False or add.forced is False:
                cmd.extend([f"-disposition:{stream_idx}", "0"])

        cmd.append(str(output))
        return cmd

    def build_extract_command(
        self,
        source: Path,
        track_outputs: list[tuple[TrackInfo, Path]],
    ) -> list[str]:
        """Build an `ffmpeg -c copy` command to extract selected streams."""
        if not self.tools.ffmpeg:
            raise RuntimeError("ffmpeg binary not found.")
        cmd = [str(self.tools.ffmpeg), "-y", "-i", str(source)]
        for track, out_path in track_outputs:
            cmd.extend(["-map", f"0:{track.id}", "-c", "copy", str(out_path)])
        return cmd

    def build_remove_command(
        self,
        source: Path,
        output: Path,
        kept_tracks: list[TrackInfo],
    ) -> list[str]:
        """Build an `ffmpeg -c copy` command mapping only `kept_tracks`."""
        if not self.tools.ffmpeg:
            raise RuntimeError("ffmpeg binary not found.")
        cmd = [str(self.tools.ffmpeg), "-y", "-i", str(source)]
        for track in kept_tracks:
            cmd.extend(["-map", f"0:{track.id}"])
        cmd.extend(["-c", "copy", str(output)])
        return cmd

    def build_sample_audio_command(
        self,
        source: Path,
        output: Path,
        track_id: Optional[int] = None,
        start: str = "00:01:00",
        duration_seconds: int = 45,
    ) -> list[str]:
        """Build an `ffmpeg -c copy` command to cut a short audio-only sample."""
        if not self.tools.ffmpeg:
            raise RuntimeError("ffmpeg binary not found.")
        cmd = [str(self.tools.ffmpeg), "-y", "-ss", start, "-t", str(duration_seconds), "-i", str(source)]
        if track_id is not None:
            cmd.extend(["-map", f"0:{track_id}"])
        else:
            cmd.extend(["-map", "0:a:0"])
        cmd.extend(["-vn", "-sn", "-c", "copy", str(output)])
        return cmd
