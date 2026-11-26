"""High-level single-file and batch folder operations for lossless track editing."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Optional, TypeVar

from video.core.backends import (
    MKV_EXTENSIONS,
    FFmpegBackend,
    MkvToolNixBackend,
    compute_kept_tracks,
    extension_for_track,
    run_subprocess,
)
from video.core.discovery import (
    discover_videos,
    find_sidecar_tracks,
    find_tools,
    normalize_language,
)
from video.core.models import (
    MediaInfo,
    OperationResult,
    SidecarRule,
    ToolPaths,
    TrackAddition,
    TrackFlagEdit,
    TrackInfo,
    normalize_track_type,
)
from video.core.progress import BatchProgress

T = TypeVar("T")


def _select_backend(
    tools: ToolPaths,
    backend_pref: str,
    target_path: Path,
    for_inspect: bool = False,
) -> MkvToolNixBackend | FFmpegBackend:
    """Select an available backend according to preference and container type."""
    pref = backend_pref.lower()
    if pref == "mkvtoolnix":
        if not tools.mkvmerge:
            raise RuntimeError("MKVToolNix requested, but `mkvmerge` was not found.")
        return MkvToolNixBackend(tools)
    if pref == "ffmpeg":
        if not (tools.ffprobe if for_inspect else tools.has_ffmpeg):
            raise RuntimeError("FFmpeg requested, but `ffmpeg`/`ffprobe` were not found.")
        return FFmpegBackend(tools)
    if pref != "auto":
        raise ValueError(f"Unknown backend: {backend_pref}")

    is_mkv = target_path.suffix.lower() in MKV_EXTENSIONS
    if for_inspect:
        if (is_mkv and tools.mkvmerge) or (tools.mkvmerge and not tools.ffprobe):
            return MkvToolNixBackend(tools)
        if tools.ffprobe:
            return FFmpegBackend(tools)
        if tools.mkvmerge:
            return MkvToolNixBackend(tools)
    else:
        if is_mkv and tools.has_mkvtoolnix:
            return MkvToolNixBackend(tools)
        if tools.has_ffmpeg and not is_mkv:
            return FFmpegBackend(tools)
        if tools.has_mkvtoolnix:
            return MkvToolNixBackend(tools)
        if tools.has_ffmpeg:
            return FFmpegBackend(tools)

    raise RuntimeError(
        "No supported backend found. Install MKVToolNix (mkvmerge/mkvextract) or FFmpeg."
    )


def _resolve_output_path(
    source: Path,
    output: Optional[Path],
    output_dir: Optional[Path],
    in_place: bool,
    backend_name: str,
) -> tuple[Path, Optional[Path]]:
    """Return `(final_output_path, temp_path_if_in_place)`."""
    desired_ext = ".mkv" if (backend_name == "mkvtoolnix" and source.suffix.lower() not in MKV_EXTENSIONS) else source.suffix

    if in_place:
        if backend_name == "mkvtoolnix" and source.suffix.lower() not in MKV_EXTENSIONS:
            raise ValueError(
                f"Cannot edit {source.name} in-place with MKVToolNix (output must be .mkv). "
                "Use --output/--output-dir or --backend ffmpeg."
            )
        tmp_path = source.with_name(f".{source.stem}.tmp.{os.getpid()}{source.suffix}")
        return source, tmp_path

    if output is not None:
        return Path(output), None

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{source.stem}{desired_ext}", None

    return source.with_name(f"{source.stem}.edited{desired_ext}"), None


def _run_batch(items: list[Path], fn: Callable[[Path], T], jobs: int = 1) -> list[T]:
    """Run `fn` over `items`, optionally in parallel."""
    if jobs <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(fn, items))


def _execute_mux(
    source: Path,
    final_output: Path,
    temp_output: Optional[Path],
    cmd: list[str],
    backend_name: str,
    dry_run: bool,
    message: str,
    on_progress: Optional[Callable[[int], None]] = None,
    duration_seconds: Optional[float] = None,
) -> OperationResult:
    """Execute a mux/remux command, handling dry-run and atomic in-place replacement."""
    if dry_run:
        return OperationResult(
            source=source,
            output=final_output,
            backend=backend_name,
            command=cmd,
            success=True,
            dry_run=True,
            message=message,
        )

    write_target = temp_output if temp_output is not None else final_output
    write_target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if on_progress is not None:
            run_subprocess(cmd, on_progress=on_progress, duration_seconds=duration_seconds)
        else:
            run_subprocess(cmd)
        if temp_output is not None:
            os.replace(temp_output, final_output)
        return OperationResult(
            source=source,
            output=final_output,
            backend=backend_name,
            command=cmd,
            success=True,
            dry_run=False,
            message=message,
        )
    except Exception:
        if temp_output is not None and temp_output.exists():
            temp_output.unlink(missing_ok=True)
        raise


def inspect_target(
    target: Path,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
    backend: str = "auto",
    tools: Optional[ToolPaths] = None,
) -> list[MediaInfo]:
    """Inspect one video file or all video files in a directory."""
    resolved_tools = tools or find_tools()
    files = discover_videos(target, recursive=recursive, extensions=extensions)
    results: list[MediaInfo] = []
    for video in files:
        be = _select_backend(resolved_tools, backend, video, for_inspect=True)
        results.append(be.inspect(video))
    return results


def add_tracks(
    target: Path,
    tracks: Optional[list[TrackAddition]] = None,
    auto_sidecars: bool = False,
    sidecar_dir: Optional[Path] = None,
    sidecar_dirs: Optional[Iterable[Path]] = None,
    sidecar_recursive: bool = False,
    sidecar_rules: Optional[list[SidecarRule]] = None,
    output: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    in_place: bool = False,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
    backend: str = "auto",
    dry_run: bool = False,
    jobs: int = 1,
    progress: bool = False,
    tools: Optional[ToolPaths] = None,
) -> list[OperationResult]:
    """Losslessly add audio/subtitle tracks (explicit or auto-discovered sidecars)."""
    resolved_tools = tools or find_tools()
    files = discover_videos(target, recursive=recursive, extensions=extensions)
    if output is not None and len(files) > 1:
        raise ValueError("--output can only be used with a single input file; use --output-dir for folders.")

    bar = BatchProgress(len(files), enabled=progress and not dry_run)

    def _process(video: Path) -> OperationResult:
        bar.start_file(video)
        try:
            additions = list(tracks or [])
            if auto_sidecars:
                additions.extend(
                    find_sidecar_tracks(
                        video,
                        search_dir=sidecar_dir,
                        search_dirs=sidecar_dirs,
                        recursive=sidecar_recursive,
                        rules=sidecar_rules,
                    )
                )
            if not additions:
                return OperationResult(
                    source=video,
                    output=None,
                    backend="none",
                    command=[],
                    success=True,
                    dry_run=dry_run,
                    message="No matching tracks to add; skipped.",
                )

            be = _select_backend(resolved_tools, backend, video, for_inspect=False)
            final_out, temp_out = _resolve_output_path(video, output, output_dir, in_place, be.name)
            write_target = temp_out if temp_out is not None else final_out

            duration_s: Optional[float] = None
            if isinstance(be, MkvToolNixBackend):
                cmd = be.build_add_command(video, write_target, additions)
            else:
                info = be.inspect(video)
                duration_s = info.duration_seconds
                cmd = be.build_add_command(video, write_target, additions, existing_info=info)

            cb = (lambda pct: bar.update_file(video, pct)) if bar.enabled else None
            return _execute_mux(
                source=video,
                final_output=final_out,
                temp_output=temp_out,
                cmd=cmd,
                backend_name=be.name,
                dry_run=dry_run,
                message=f"Added {len(additions)} track(s).",
                on_progress=cb,
                duration_seconds=duration_s,
            )
        finally:
            bar.finish_file(video)

    try:
        return _run_batch(files, _process, jobs=jobs)
    finally:
        bar.finish()


def _select_tracks_for_extract(
    info: MediaInfo,
    track_ids: Optional[set[int]],
    track_types: Optional[set[str]],
    languages: Optional[set[str]],
) -> list[TrackInfo]:
    """Filter tracks in `info` matching the extraction criteria."""
    norm_types = {normalize_track_type(t) for t in track_types} if track_types else None
    norm_langs = {normalize_language(l) or l.lower() for l in languages} if languages else None

    selected: list[TrackInfo] = []
    for track in info.tracks:
        if track_ids is not None and track.id not in track_ids:
            continue
        if norm_types is not None and track.type not in norm_types:
            continue
        t_lang = normalize_language(track.language) or (track.language.lower() if track.language else None)
        if norm_langs is not None and t_lang not in norm_langs:
            continue
        # Default when no filter is specified: extract audio and subtitles (skip raw video)
        if track_ids is None and norm_types is None and norm_langs is None:
            if track.type not in {"audio", "subtitles"}:
                continue
        selected.append(track)
    return selected


def extract_tracks(
    target: Path,
    track_ids: Optional[set[int]] = None,
    track_types: Optional[set[str]] = None,
    languages: Optional[set[str]] = None,
    output_dir: Optional[Path] = None,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
    backend: str = "auto",
    dry_run: bool = False,
    jobs: int = 1,
    progress: bool = False,
    tools: Optional[ToolPaths] = None,
) -> list[OperationResult]:
    """Losslessly extract audio, subtitle, or selected tracks from video file(s)."""
    resolved_tools = tools or find_tools()
    files = discover_videos(target, recursive=recursive, extensions=extensions)
    bar = BatchProgress(len(files), enabled=progress and not dry_run)

    def _process(video: Path) -> OperationResult:
        bar.start_file(video)
        try:
            inspect_be = _select_backend(resolved_tools, backend, video, for_inspect=True)
            info = inspect_be.inspect(video)
            selected = _select_tracks_for_extract(info, track_ids, track_types, languages)
            if not selected:
                return OperationResult(
                    source=video,
                    output=None,
                    backend=inspect_be.name,
                    command=[],
                    success=True,
                    dry_run=dry_run,
                    message="No matching tracks to extract; skipped.",
                )

            out_root = Path(output_dir) if output_dir else video.parent
            track_outputs: list[tuple[TrackInfo, Path]] = []
            for track in selected:
                lang_part = f".{track.language}" if track.language else ""
                ext = extension_for_track(track)
                out_file = out_root / f"{video.stem}.track{track.id}{lang_part}{ext}"
                track_outputs.append((track, out_file))

            be = _select_backend(resolved_tools, backend, video, for_inspect=False)
            cmd = be.build_extract_command(video, track_outputs)
            if not dry_run:
                out_root.mkdir(parents=True, exist_ok=True)
                if bar.enabled:
                    run_subprocess(
                        cmd,
                        on_progress=lambda pct: bar.update_file(video, pct),
                        duration_seconds=info.duration_seconds,
                    )
                else:
                    run_subprocess(cmd)

            return OperationResult(
                source=video,
                output=out_root,
                backend=be.name,
                command=cmd,
                success=True,
                dry_run=dry_run,
                message=f"Extracted {len(track_outputs)} track(s).",
                extracted_files=[p for _, p in track_outputs],
            )
        finally:
            bar.finish_file(video)

    try:
        return _run_batch(files, _process, jobs=jobs)
    finally:
        bar.finish()


def remove_tracks(
    target: Path,
    remove_ids: Optional[set[int]] = None,
    remove_types: Optional[set[str]] = None,
    remove_langs: Optional[set[str]] = None,
    keep_langs: Optional[set[str]] = None,
    output: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    in_place: bool = False,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
    backend: str = "auto",
    dry_run: bool = False,
    jobs: int = 1,
    progress: bool = False,
    tools: Optional[ToolPaths] = None,
) -> list[OperationResult]:
    """Losslessly remove tracks by ID, type, or language without re-encoding."""
    resolved_tools = tools or find_tools()
    files = discover_videos(target, recursive=recursive, extensions=extensions)
    if output is not None and len(files) > 1:
        raise ValueError("--output can only be used with a single input file; use --output-dir for folders.")

    bar = BatchProgress(len(files), enabled=progress and not dry_run)

    def _process(video: Path) -> OperationResult:
        bar.start_file(video)
        try:
            inspect_be = _select_backend(resolved_tools, backend, video, for_inspect=True)
            info = inspect_be.inspect(video)
            kept = compute_kept_tracks(
                info,
                remove_ids=remove_ids,
                remove_types=remove_types,
                remove_langs=remove_langs,
                keep_langs=keep_langs,
            )
            if len(kept) == len(info.tracks):
                return OperationResult(
                    source=video,
                    output=None,
                    backend=inspect_be.name,
                    command=[],
                    success=True,
                    dry_run=dry_run,
                    message="No matching tracks to remove; skipped.",
                )
            if not kept:
                raise RuntimeError(f"Refusing to remove all tracks from {video.name}.")

            be = _select_backend(resolved_tools, backend, video, for_inspect=False)
            final_out, temp_out = _resolve_output_path(video, output, output_dir, in_place, be.name)
            write_target = temp_out if temp_out is not None else final_out

            if isinstance(be, MkvToolNixBackend):
                cmd = be.build_remove_command(video, write_target, info, kept)
            else:
                cmd = be.build_remove_command(video, write_target, kept)

            removed_count = len(info.tracks) - len(kept)
            cb = (lambda pct: bar.update_file(video, pct)) if bar.enabled else None
            return _execute_mux(
                source=video,
                final_output=final_out,
                temp_output=temp_out,
                cmd=cmd,
                backend_name=be.name,
                dry_run=dry_run,
                message=f"Removed {removed_count} track(s).",
                on_progress=cb,
                duration_seconds=info.duration_seconds,
            )
        finally:
            bar.finish_file(video)

    try:
        return _run_batch(files, _process, jobs=jobs)
    finally:
        bar.finish()


def set_track_flags(
    target: Path,
    track_id: Optional[int] = None,
    language: Optional[str] = None,
    name: Optional[str] = None,
    default: Optional[bool] = None,
    forced: Optional[bool] = None,
    edits: Optional[list[TrackFlagEdit]] = None,
    recursive: bool = False,
    extensions: Optional[Iterable[str]] = None,
    dry_run: bool = False,
    progress: bool = False,
    tools: Optional[ToolPaths] = None,
) -> list[OperationResult]:
    """Update track metadata/flags in-place on Matroska files using `mkvpropedit`."""
    resolved_tools = tools or find_tools()
    if not resolved_tools.mkvpropedit:
        raise RuntimeError("`mkvpropedit` (MKVToolNix) is required for in-place track flag edits.")

    effective_edits: list[TrackFlagEdit] = list(edits or [])
    if track_id is not None:
        if language is None and name is None and default is None and forced is None:
            raise ValueError("Specify at least one of language, name, default, or forced.")
        effective_edits.append(
            TrackFlagEdit(
                track_id=track_id,
                language=language,
                name=name,
                default=default,
                forced=forced,
            )
        )
    if not effective_edits:
        raise ValueError("Specify --id with flags or at least one --spec.")

    be = MkvToolNixBackend(resolved_tools)
    files = discover_videos(target, recursive=recursive, extensions=extensions)
    bar = BatchProgress(len(files), enabled=progress and not dry_run)
    results: list[OperationResult] = []
    try:
        for video in files:
            bar.start_file(video)
            try:
                if video.suffix.lower() not in MKV_EXTENSIONS:
                    raise ValueError(f"In-place mkvpropedit only supports Matroska files, got: {video.name}")
                cmd = be.build_multi_set_flags_command(source=video, edits=effective_edits)
                if not dry_run:
                    run_subprocess(cmd)
                ids_str = ",".join(str(e.track_id) for e in effective_edits)
                results.append(
                    OperationResult(
                        source=video,
                        output=video,
                        backend=be.name,
                        command=cmd,
                        success=True,
                        dry_run=dry_run,
                        message=f"Updated track(s) {ids_str} flags in-place.",
                    )
                )
            finally:
                bar.finish_file(video)
    finally:
        bar.finish()
    return results


def _seconds_to_hms(total_seconds: int) -> str:
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _parse_hms_to_seconds(ts: str) -> int:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def sample_audio(
    target: Path,
    track_id: Optional[int] = None,
    start: str = "00:01:00",
    duration_seconds: int = 45,
    output: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    backend: str = "auto",
    dry_run: bool = False,
    tools: Optional[ToolPaths] = None,
) -> OperationResult:
    """Cut a short lossless audio-only sample (`.mka`) for language verification."""
    resolved_tools = tools or find_tools()
    source = Path(target)
    if not source.is_file():
        raise FileNotFoundError(f"Audio sampling requires a single file, got: {source}")

    be = _select_backend(resolved_tools, backend, source, for_inspect=False)
    if output is not None:
        out_path = Path(output)
    else:
        out_root = Path(output_dir) if output_dir else source.parent
        track_part = f".track{track_id}" if track_id is not None else ""
        ext = ".mka" if isinstance(be, MkvToolNixBackend) else ".mka"
        out_path = out_root / f"{source.stem}{track_part}.sample{ext}"

    if isinstance(be, MkvToolNixBackend):
        end_ts = _seconds_to_hms(_parse_hms_to_seconds(start) + duration_seconds)
        cmd = be.build_sample_audio_command(
            source=source,
            output=out_path,
            track_id=track_id,
            start=start,
            end=end_ts,
        )
    else:
        cmd = be.build_sample_audio_command(
            source=source,
            output=out_path,
            track_id=track_id,
            start=start,
            duration_seconds=duration_seconds,
        )

    return _execute_mux(
        source=source,
        final_output=out_path,
        temp_output=None,
        cmd=cmd,
        backend_name=be.name,
        dry_run=dry_run,
        message=f"Created {duration_seconds}s audio sample starting at {start}.",
    )
