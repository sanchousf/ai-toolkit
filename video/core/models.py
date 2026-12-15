"""Data models for video container inspection and lossless track operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class TrackInfo:
    """Metadata for a single elementary stream/track inside a media container."""

    id: int
    type: str  # "video", "audio", "subtitles", or "other"
    codec: str
    language: Optional[str] = None
    name: Optional[str] = None
    default: bool = False
    forced: bool = False
    channels: Optional[int] = None
    uid: Optional[int] = None
    codec_id: Optional[str] = None
    type_index: Optional[int] = None


@dataclass(frozen=True)
class MediaInfo:
    """Container-level metadata and track listing for a media file."""

    path: Path
    container: str
    tracks: list[TrackInfo] = field(default_factory=list)
    duration_seconds: Optional[float] = None

    def tracks_of_type(self, track_type: str) -> list[TrackInfo]:
        """Return all tracks matching the given normalized track type."""
        norm = normalize_track_type(track_type)
        return [t for t in self.tracks if t.type == norm]


@dataclass(frozen=True)
class ToolPaths:
    """Discovered external binary paths for MKVToolNix and FFmpeg."""

    mkvmerge: Optional[Path] = None
    mkvextract: Optional[Path] = None
    mkvpropedit: Optional[Path] = None
    ffmpeg: Optional[Path] = None
    ffprobe: Optional[Path] = None

    @property
    def has_mkvtoolnix(self) -> bool:
        """True if core MKVToolNix muxing/demuxing binaries are available."""
        return self.mkvmerge is not None and self.mkvextract is not None

    @property
    def has_ffmpeg(self) -> bool:
        """True if both ffmpeg and ffprobe are available."""
        return self.ffmpeg is not None and self.ffprobe is not None


@dataclass(frozen=True)
class TrackAddition:
    """Specification for an external audio or subtitle track to mux into a video."""

    path: Path
    language: Optional[str] = None
    name: Optional[str] = None
    default: Optional[bool] = None
    forced: Optional[bool] = None
    delay_ms: int = 0
    charset: Optional[str] = None


@dataclass(frozen=True)
class SidecarRule:
    """Default metadata overrides applied to auto-discovered sidecars by extension or path pattern."""

    extension: str  # e.g. ".ass", ".mka"
    language: Optional[str] = None
    name: Optional[str] = None
    default: Optional[bool] = None
    forced: Optional[bool] = None
    delay_ms: int = 0
    pattern: Optional[str] = None  # e.g. "[AniMedia]/*.mka", "*/RUS Subs/*.ass"
    charset: Optional[str] = None


@dataclass(frozen=True)
class TrackFlagEdit:
    """Metadata/flag update specification for a single track ID."""

    track_id: int
    language: Optional[str] = None
    name: Optional[str] = None
    default: Optional[bool] = None
    forced: Optional[bool] = None


@dataclass
class OperationResult:
    """Outcome of a single file operation (or dry-run preview)."""

    source: Path
    output: Optional[Path]
    backend: str
    command: list[str]
    success: bool
    dry_run: bool = False
    message: str = ""
    extracted_files: list[Path] = field(default_factory=list)


def normalize_track_type(track_type: str) -> str:
    """Normalize track type aliases (e.g. 'sub', 'subtitle', 's' -> 'subtitles')."""
    val = track_type.strip().lower()
    if val in {"v", "vid", "video"}:
        return "video"
    if val in {"a", "aud", "audio"}:
        return "audio"
    if val in {"s", "sub", "subs", "subtitle", "subtitles"}:
        return "subtitles"
    return val
