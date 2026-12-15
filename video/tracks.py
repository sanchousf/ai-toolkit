"""CLI for fast, lossless (zero-reencode) video track & subtitle manipulation."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Optional

# Allow running directly as `python video/tracks.py` without `pip install -e .`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from video.core.discovery import (
    detect_subtitle_charset,
    find_tools,
    parse_sidecar_rule,
    parse_track_flag_edit,
)
from video.core.models import MediaInfo, OperationResult, ToolPaths, TrackAddition
from video.core.operations import (
    add_tracks,
    extract_tracks,
    inspect_target,
    remove_tracks,
    sample_audio,
    set_track_flags,
)


def _split_csv(values: Optional[list[str]]) -> Optional[set[str]]:
    if not values:
        return None
    items: set[str] = set()
    for val in values:
        for part in val.split(","):
            cleaned = part.strip()
            if cleaned:
                items.add(cleaned)
    return items or None


def _split_csv_ints(values: Optional[list[str]]) -> Optional[set[int]]:
    raw = _split_csv(values)
    if not raw:
        return None
    return {int(v) for v in raw}


def _add_common_discovery_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("target", type=Path, help="Video file or directory containing video files.")
    parser.add_argument("-r", "--recursive", action="store_true", help="Scan directories recursively.")
    parser.add_argument(
        "--ext",
        action="append",
        help="Comma-separated video extensions to include (default: .mkv,.mp4,.mov,.avi,.webm,.m4v,.ts,.m2ts).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "mkvtoolnix", "ffmpeg"),
        default="auto",
        help="Container engine to use (default: auto).",
    )
    parser.add_argument("--mkvtoolnix-dir", type=Path, help="Custom path to MKVToolNix binaries.")
    parser.add_argument("--ffmpeg-dir", type=Path, help="Custom path to FFmpeg binaries.")
    parser.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar.")


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    out_group = parser.add_mutually_exclusive_group()
    out_group.add_argument("-o", "--output", type=Path, help="Output file path (single-file mode).")
    out_group.add_argument("--output-dir", type=Path, help="Directory for output files.")
    out_group.add_argument(
        "--in-place",
        action="store_true",
        help="Atomically replace input file(s) after successful remux.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without modifying files.")
    parser.add_argument("-j", "--jobs", type=int, default=1, help="Parallel worker count for folders (default: 1).")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for `video-tracks`."""
    parser = argparse.ArgumentParser(
        prog="video-tracks",
        description="Fast, lossless (zero-reencode) audio/subtitle track editor using MKVToolNix or FFmpeg.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # info
    p_info = sub.add_parser("info", help="List video, audio, and subtitle tracks in file(s).")
    _add_common_discovery_args(p_info)
    p_info.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # add
    p_add = sub.add_parser("add", help="Losslessly add audio or subtitle track(s).")
    _add_common_discovery_args(p_add)
    _add_output_args(p_add)
    p_add.add_argument(
        "-t",
        "--track",
        action="append",
        type=Path,
        dest="tracks",
        help="External audio or subtitle file to add (repeatable).",
    )
    p_add.add_argument("--lang", help="Language code (e.g. eng, spa, en) for added --track.")
    p_add.add_argument("--name", help="Track title/name for added --track.")
    p_add.add_argument("--default", action="store_true", default=None, help="Mark added track as default.")
    p_add.add_argument("--forced", action="store_true", default=None, help="Mark added track as forced.")
    p_add.add_argument("--delay-ms", type=int, default=0, help="Sync offset in milliseconds for added track.")
    p_add.add_argument(
        "--sub-charset",
        help="Character encoding for added subtitle --track (e.g. cp1251, utf-8). Auto-detected if omitted.",
    )
    p_add.add_argument(
        "--auto-sidecars",
        action="store_true",
        help="Automatically match sidecar files (<video_stem>*.srt/.ass/.mka/...) next to each video.",
    )
    p_add.add_argument(
        "--sidecar-dir",
        action="append",
        type=Path,
        dest="sidecar_dirs",
        help="Directory to search for --auto-sidecars (repeatable; relative paths also check video's folder).",
    )
    p_add.add_argument(
        "--sidecar-recursive",
        action="store_true",
        help="Recursively scan sidecar directories (or video folder) for --auto-sidecars.",
    )
    p_add.add_argument(
        "--sidecar-rule",
        action="append",
        dest="sidecar_rules",
        metavar="EXT|GLOB:KEY=VAL,...",
        help=(
            "Metadata override for --auto-sidecars by extension or path glob "
            "(e.g. '.ass:lang=rus,name=Russian (ASS),default=yes' or "
            "'[AniMedia]/*.mka:lang=rus,name=Russian ({parent})')."
        ),
    )

    # extract
    p_ext = sub.add_parser("extract", help="Losslessly extract audio/subtitle tracks.")
    _add_common_discovery_args(p_ext)
    p_ext.add_argument("--id", action="append", dest="ids", help="Track ID(s) to extract (comma-separated).")
    p_ext.add_argument(
        "--type",
        action="append",
        dest="types",
        help="Track type(s) to extract: audio, subtitles, video (default: audio+subtitles).",
    )
    p_ext.add_argument("--lang", action="append", dest="langs", help="Language(s) to extract (comma-separated).")
    p_ext.add_argument("--output-dir", type=Path, help="Directory for extracted track files.")
    p_ext.add_argument("--dry-run", action="store_true", help="Print planned commands without writing files.")
    p_ext.add_argument("-j", "--jobs", type=int, default=1, help="Parallel worker count for folders (default: 1).")

    # remove
    p_rem = sub.add_parser("remove", help="Losslessly remove audio/subtitle tracks.")
    _add_common_discovery_args(p_rem)
    _add_output_args(p_rem)
    p_rem.add_argument("--id", action="append", dest="ids", help="Track ID(s) to remove (comma-separated).")
    p_rem.add_argument("--type", action="append", dest="types", help="Track type(s) to remove (audio, subtitles).")
    p_rem.add_argument("--no-audio", action="store_true", help="Remove all audio tracks.")
    p_rem.add_argument("--no-subtitles", action="store_true", help="Remove all subtitle tracks.")
    p_rem.add_argument("--lang", action="append", dest="langs", help="Remove tracks matching language(s).")
    p_rem.add_argument(
        "--keep-lang",
        action="append",
        dest="keep_langs",
        help="Keep only audio/subtitle tracks matching these language(s).",
    )

    # set-flags
    p_flags = sub.add_parser("set-flags", help="Edit track language, name, or default/forced flags in-place (MKV).")
    _add_common_discovery_args(p_flags)
    p_flags.add_argument("--id", type=int, default=None, help="Track ID to modify.")
    p_flags.add_argument("--lang", help="Set track language (e.g. eng, spa).")
    p_flags.add_argument("--name", help="Set track name (pass empty string '' to clear).")
    p_flags.add_argument("--default", dest="default", action="store_true", default=None, help="Set default flag.")
    p_flags.add_argument("--no-default", dest="default", action="store_false", help="Clear default flag.")
    p_flags.add_argument("--forced", dest="forced", action="store_true", default=None, help="Set forced flag.")
    p_flags.add_argument("--no-forced", dest="forced", action="store_false", help="Clear forced flag.")
    p_flags.add_argument(
        "--spec",
        action="append",
        dest="specs",
        metavar="ID:KEY=VAL,...",
        help="Multi-track edit spec (repeatable, e.g. '1:lang=jpn,name=Japanese,default=yes').",
    )
    p_flags.add_argument("--dry-run", action="store_true", help="Print planned commands without modifying files.")

    # sample
    p_sample = sub.add_parser("sample", help="Cut a short audio-only .mka sample for language verification.")
    _add_common_discovery_args(p_sample)
    p_sample.add_argument("--id", type=int, default=None, help="Audio track ID to sample (optional).")
    p_sample.add_argument("--start", default="00:01:00", help="Start timestamp HH:MM:SS (default: 00:01:00).")
    p_sample.add_argument("--duration", type=int, default=45, help="Sample length in seconds (default: 45).")
    p_sample.add_argument("-o", "--output", type=Path, help="Output sample .mka file path.")
    p_sample.add_argument("--output-dir", type=Path, help="Directory for output sample file.")
    p_sample.add_argument("--dry-run", action="store_true", help="Print planned command without writing file.")

    return parser


def _print_media_info(items: list[MediaInfo], as_json: bool) -> None:
    if as_json:
        payload = [
            {
                "path": str(item.path),
                "container": item.container,
                "duration_seconds": item.duration_seconds,
                "tracks": [
                    {
                        "id": t.id,
                        "type": t.type,
                        "codec": t.codec,
                        "language": t.language,
                        "name": t.name,
                        "default": t.default,
                        "forced": t.forced,
                        "channels": t.channels,
                    }
                    for t in item.tracks
                ],
            }
            for item in items
        ]
        print(json.dumps(payload, indent=2))
        return

    for item in items:
        dur = f" ({item.duration_seconds:.1f}s)" if item.duration_seconds is not None else ""
        print(f"{item.path} [{item.container}{dur}]")
        for t in item.tracks:
            flags = []
            if t.default:
                flags.append("default")
            if t.forced:
                flags.append("forced")
            flag_str = f" [{','.join(flags)}]" if flags else ""
            lang_str = t.language or "und"
            ch_str = f" {t.channels}ch" if t.channels else ""
            name_str = f" \"{t.name}\"" if t.name else ""
            print(f"  #{t.id:<2} {t.type:<9} {t.codec:<14} lang={lang_str}{ch_str}{name_str}{flag_str}")


def _print_results(results: list[OperationResult]) -> None:
    for res in results:
        prefix = "[DRY-RUN]" if res.dry_run else "[OK]"
        out_str = f" -> {res.output}" if res.output else ""
        print(f"{prefix} {res.source.name}{out_str}: {res.message}")
        if res.dry_run and res.command:
            print(f"  $ {shlex.join(res.command)}")
        if res.extracted_files:
            for ef in res.extracted_files:
                print(f"  - {ef}")


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    tools: ToolPaths = find_tools(mkvtoolnix_dir=args.mkvtoolnix_dir, ffmpeg_dir=args.ffmpeg_dir)
    extensions = _split_csv(args.ext)

    try:
        if args.command == "info":
            items = inspect_target(
                args.target,
                recursive=args.recursive,
                extensions=extensions,
                backend=args.backend,
                tools=tools,
            )
            _print_media_info(items, as_json=args.as_json)
            return 0

        if args.command == "add":
            track_objs = [
                TrackAddition(
                    path=p,
                    language=args.lang,
                    name=args.name,
                    default=args.default,
                    forced=args.forced,
                    delay_ms=args.delay_ms,
                    charset=args.sub_charset or detect_subtitle_charset(p),
                )
                for p in (args.tracks or [])
            ]
            if not track_objs and not args.auto_sidecars:
                parser.error("Provide at least one --track or pass --auto-sidecars.")
            parsed_rules = [parse_sidecar_rule(r) for r in (args.sidecar_rules or [])]
            results = add_tracks(
                args.target,
                tracks=track_objs,
                auto_sidecars=args.auto_sidecars,
                sidecar_dirs=args.sidecar_dirs,
                sidecar_recursive=args.sidecar_recursive,
                sidecar_rules=parsed_rules or None,
                output=args.output,
                output_dir=args.output_dir,
                in_place=args.in_place,
                recursive=args.recursive,
                extensions=extensions,
                backend=args.backend,
                dry_run=args.dry_run,
                jobs=args.jobs,
                progress=not args.no_progress,
                tools=tools,
            )
            _print_results(results)
            return 0

        if args.command == "extract":
            results = extract_tracks(
                args.target,
                track_ids=_split_csv_ints(args.ids),
                track_types=_split_csv(args.types),
                languages=_split_csv(args.langs),
                output_dir=args.output_dir,
                recursive=args.recursive,
                extensions=extensions,
                backend=args.backend,
                dry_run=args.dry_run,
                jobs=args.jobs,
                progress=not args.no_progress,
                tools=tools,
            )
            _print_results(results)
            return 0

        if args.command == "remove":
            r_types = _split_csv(args.types) or set()
            if args.no_audio:
                r_types.add("audio")
            if args.no_subtitles:
                r_types.add("subtitles")
            r_ids = _split_csv_ints(args.ids)
            r_langs = _split_csv(args.langs)
            k_langs = _split_csv(args.keep_langs)
            if not (r_types or r_ids or r_langs or k_langs):
                parser.error("Specify at least one filter: --id, --type, --no-audio, --no-subtitles, --lang, or --keep-lang.")
            results = remove_tracks(
                args.target,
                remove_ids=r_ids,
                remove_types=r_types or None,
                remove_langs=r_langs,
                keep_langs=k_langs,
                output=args.output,
                output_dir=args.output_dir,
                in_place=args.in_place,
                recursive=args.recursive,
                extensions=extensions,
                backend=args.backend,
                dry_run=args.dry_run,
                jobs=args.jobs,
                progress=not args.no_progress,
                tools=tools,
            )
            _print_results(results)
            return 0

        if args.command == "set-flags":
            parsed_specs = [parse_track_flag_edit(s) for s in (args.specs or [])]
            if args.id is None and not parsed_specs:
                parser.error("Provide --id or at least one --spec.")
            results = set_track_flags(
                args.target,
                track_id=args.id,
                language=args.lang,
                name=args.name,
                default=args.default,
                forced=args.forced,
                edits=parsed_specs or None,
                recursive=args.recursive,
                extensions=extensions,
                dry_run=args.dry_run,
                progress=not args.no_progress,
                tools=tools,
            )
            _print_results(results)
            return 0

        if args.command == "sample":
            res = sample_audio(
                args.target,
                track_id=args.id,
                start=args.start,
                duration_seconds=args.duration,
                output=args.output,
                output_dir=args.output_dir,
                backend=args.backend,
                dry_run=args.dry_run,
                tools=tools,
            )
            _print_results([res])
            return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
