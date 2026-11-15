"""Discovery of external media tools, video files, and sidecar tracks."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable, Optional

from video.core.models import ToolPaths, TrackAddition

DEFAULT_VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mkv",
    ".mp4",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".ts",
    ".m2ts",
)

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mka", ".aac", ".ac3", ".eac3", ".dts", ".dtshd", ".flac", ".mp3", ".ogg", ".opus", ".wav"}
)
SUBTITLE_EXTENSIONS: frozenset[str] = frozenset(
    {".srt", ".ass", ".ssa", ".sup", ".sub", ".idx", ".vtt", ".mks"}
)
SIDECAR_EXTENSIONS: frozenset[str] = AUDIO_EXTENSIONS | SUBTITLE_EXTENSIONS

# Common ISO 639-1 (2-letter) -> ISO 639-2/B (3-letter) codes used by MKVToolNix
ISO2_TO_ISO3: dict[str, str] = {
    "ar": "ara",
    "cs": "cze",
    "da": "dan",
    "de": "ger",
    "el": "gre",
    "en": "eng",
    "es": "spa",
    "fi": "fin",
    "fr": "fre",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "nl": "dut",
    "no": "nor",
    "pl": "pol",
    "pt": "por",
    "ro": "rum",
    "ru": "rus",
    "sv": "swe",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "vi": "vie",
    "zh": "chi",
}
KNOWN_ISO3: frozenset[str] = frozenset(ISO2_TO_ISO3.values()) | frozenset(
    {"und", "zxx", "eng", "spa", "fra", "deu", "jpn", "kor", "zho", "rus", "ita", "por"}
)


def _find_binary(name: str, extra_dirs: Iterable[Path]) -> Optional[Path]:
    """Locate an executable by checking extra directories first, then PATH."""
    exe_names = [f"{name}.exe", name] if os.name == "nt" else [name]
    for directory in extra_dirs:
        if not directory.is_dir():
            continue
        for exe in exe_names:
            candidate = directory / exe
            if candidate.is_file():
                return candidate
    found = shutil.which(name)
    return Path(found) if found else None


def find_tools(
    mkvtoolnix_dir: Optional[Path] = None,
    ffmpeg_dir: Optional[Path] = None,
) -> ToolPaths:
    """Discover installed MKVToolNix and FFmpeg binaries."""
    mkv_dirs: list[Path] = []
    if mkvtoolnix_dir:
        mkv_dirs.append(Path(mkvtoolnix_dir))
    if env_mkv := os.environ.get("MKVTOOLNIX_HOME"):
        mkv_dirs.append(Path(env_mkv))
    if os.name == "nt":
        mkv_dirs.extend(
            [
                Path(r"C:\Program Files\MKVToolNix"),
                Path(r"C:\Program Files (x86)\MKVToolNix"),
            ]
        )
    else:
        mkv_dirs.extend([Path("/usr/bin"), Path("/usr/local/bin"), Path("/opt/homebrew/bin")])

    ff_dirs: list[Path] = []
    if ffmpeg_dir:
        ff_dirs.append(Path(ffmpeg_dir))
    if env_ff := os.environ.get("FFMPEG_HOME"):
        ff_dirs.append(Path(env_ff))
        ff_dirs.append(Path(env_ff) / "bin")
    if os.name == "nt":
        ff_dirs.extend(
            [
                Path(r"C:\Program Files\ffmpeg\bin"),
                Path(r"C:\ffmpeg\bin"),
            ]
        )
    else:
        ff_dirs.extend([Path("/usr/bin"), Path("/usr/local/bin"), Path("/opt/homebrew/bin")])

    return ToolPaths(
        mkvmerge=_find_binary("mkvmerge", mkv_dirs),
        mkvextract=_find_binary("mkvextract", mkv_dirs),
        mkvpropedit=_find_binary("mkvpropedit", mkv_dirs),
        ffmpeg=_find_binary("ffmpeg", ff_dirs),
        ffprobe=_find_binary("ffprobe", ff_dirs),
    )


def normalize_language(lang: Optional[str]) -> Optional[str]:
    """Normalize a 2-letter or 3-letter language tag to ISO 639-2 when known."""
    if not lang:
        return None
    cleaned = lang.strip().lower()
    if len(cleaned) == 2 and cleaned in ISO2_TO_ISO3:
        return ISO2_TO_ISO3[cleaned]
    return cleaned


def discover_videos(
    target: Path,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
) -> list[Path]:
    """Return a sorted list of video files from a single file path or directory."""
    target = Path(target)
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    if target.is_file():
        return [target]

    if not target.is_dir():
        raise ValueError(f"Target path is neither a file nor a directory: {target}")

    ext_set = {
        (e.lower() if e.startswith(".") else f".{e.lower()}")
        for e in (extensions if extensions is not None else DEFAULT_VIDEO_EXTENSIONS)
    }
    iterator = target.rglob("*") if recursive else target.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in ext_set]
    return sorted(files)


def parse_sidecar_metadata(
    video_path: Path,
    sidecar_path: Path,
) -> tuple[Optional[str], bool, Optional[str]]:
    """Infer (language, forced, track_name) from a sidecar filename relative to the video.

    Examples for video `Movie.mkv`:
    - `Movie.en.srt` -> ("eng", False, None)
    - `Movie.spa.forced.srt` -> ("spa", True, None)
    - `Movie.eng.Commentary.ac3` -> ("eng", False, "Commentary")
    """
    stem = video_path.stem
    sidecar_stem = sidecar_path.stem
    if sidecar_stem == stem:
        return None, False, None

    remainder = sidecar_stem[len(stem) :]
    if remainder.startswith("."):
        remainder = remainder[1:]
    tokens = [tok for tok in remainder.split(".") if tok]

    language: Optional[str] = None
    forced = False
    name_parts: list[str] = []

    for tok in tokens:
        low = tok.lower()
        if low == "forced":
            forced = True
        elif language is None and (low in ISO2_TO_ISO3 or low in KNOWN_ISO3):
            language = normalize_language(low)
        else:
            name_parts.append(tok)

    track_name = " ".join(name_parts) if name_parts else None
    return language, forced, track_name


def find_sidecar_tracks(
    video_path: Path,
    search_dir: Optional[Path] = None,
) -> list[TrackAddition]:
    """Find sidecar audio/subtitle files matching `<video_stem>.*` in `search_dir`."""
    directory = Path(search_dir) if search_dir else video_path.parent
    if not directory.is_dir():
        return []

    stem = video_path.stem
    matches: list[TrackAddition] = []
    for candidate in sorted(directory.iterdir()):
        if not candidate.is_file() or candidate == video_path:
            continue
        if candidate.suffix.lower() not in SIDECAR_EXTENSIONS:
            continue
        c_stem = candidate.stem
        if c_stem == stem or c_stem.startswith(f"{stem}."):
            lang, forced, name = parse_sidecar_metadata(video_path, candidate)
            matches.append(
                TrackAddition(
                    path=candidate,
                    language=lang,
                    name=name,
                    forced=True if forced else None,
                )
            )
    return matches
