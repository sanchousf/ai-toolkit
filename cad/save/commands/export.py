"""Headless 3D mesh & B-rep CAD export command (STL, OBJ, 3MF, GLB, GLTF, PLY, FBX, STEP, IGES, BREP, DXF, SVG, BLEND)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from cad.core.common import CADExportError, extract_location_from_exc
from cad.core.io import CADExporter
from cad.core.io.formats import get_supported_formats

from .base import ModelSaveCommand, SaveContext

_EXPORT_IDS = tuple(spec.id for spec in get_supported_formats(available_only=False, can_export=True))
_EXPORT_EXTS_DOT = ", ".join(f".{ext}" for ext in _EXPORT_IDS)
_EXPORT_EXTS_QUOTED = ", ".join(f"'{ext}'" for ext in _EXPORT_IDS)
_EXPORT_EXTS_PIPE = "|".join(_EXPORT_IDS)


class ExportCommand(ModelSaveCommand):
    name = "export"
    aliases = ("mesh", "stl")
    category = "Export"
    usage = f"export -o <file.{_EXPORT_EXTS_PIPE}> | --memory [--format FMT]"
    help = "Export a CAD scene to a 3D mesh/B-rep CAD file or in-memory bytes"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "-o",
            "-e",
            "--output",
            "--export",
            dest="export_path",
            type=str,
            default=None,
            help=(
                "Output file path to export scene model, or '-' to stream to stdout without writing to disk. "
                f"Format is auto-detected from file extension ({_EXPORT_EXTS_DOT})."
            ),
        )
        parser.add_argument(
            "--memory",
            "--bytes",
            "--to-bytes",
            dest="in_memory",
            action="store_true",
            default=False,
            help="Save CAD model in memory and return/stream serialized bytes without writing to disk.",
        )
        parser.add_argument(
            "--stdout",
            dest="stdout",
            action="store_true",
            default=False,
            help="Stream saved CAD model bytes to standard output without writing to disk (alias for -o -).",
        )
        parser.add_argument(
            "--ascii",
            "--ascii-stl",
            dest="ascii_stl",
            action="store_true",
            help="Export STL in ASCII format instead of default binary.",
        )
        parser.add_argument(
            "--cleanup",
            dest="cleanup",
            action="store_true",
            default=False,
            help="Run post-boolean STL cleanup (prune small disconnected sliver shells and unpinch duplicate-coordinate vertices).",
        )
        parser.add_argument(
            "--unpinch",
            dest="unpinch",
            action="store_true",
            default=False,
            help="Separate pinched duplicate-coordinate vertices so binary STL export stays 2-manifold in slicers.",
        )
        parser.add_argument(
            "--prune-slivers",
            dest="prune_slivers",
            action="store_true",
            default=False,
            help="Decompose connected shells and prune disconnected boolean slivers below --min-volume.",
        )
        parser.add_argument(
            "--min-volume",
            dest="min_volume",
            type=float,
            default=1.0,
            help="Minimum shell volume in mm³ to keep when --cleanup or --prune-slivers is enabled (default: 1.0).",
        )
        parser.add_argument(
            "--unpinch-offset",
            dest="unpinch_offset",
            type=float,
            default=2e-3,
            help="Maximum inward displacement in mm when unpinching duplicate vertices (default: 0.002).",
        )
        parser.add_argument(
            "--format",
            type=str,
            default=None,
            help=f"Target format override for export ({_EXPORT_EXTS_QUOTED}).",
        )

    def execute(self, args: argparse.Namespace, ctx: SaveContext) -> Any:
        model = ctx.model
        target_export = getattr(args, "export_path", None) or getattr(args, "stl_path", None)
        in_memory_export = bool(
            getattr(args, "in_memory", False)
            or getattr(args, "stdout", False)
            or target_export == "-"
        )

        # Explicit subcommand `cad-save export` without -o defaults to in-memory export
        if not in_memory_export and not target_export:
            in_memory_export = True

        cleanup_kwargs = {
            "cleanup": bool(getattr(args, "cleanup", False)),
            "unpinch": bool(getattr(args, "unpinch", False)),
            "prune_slivers": bool(getattr(args, "prune_slivers", False)),
            "min_volume": float(getattr(args, "min_volume", 1.0)),
            "unpinch_offset": float(getattr(args, "unpinch_offset", 2e-3)),
        }

        if in_memory_export:
            fmt = (
                getattr(args, "format", None)
                or (Path(target_export).suffix.lower().lstrip(".") if target_export and target_export != "-" else "stl")
            ).lower().strip().lstrip(".")
            fmt_desc = f"{fmt.upper()} (ASCII)" if (fmt == "stl" and args.ascii_stl) else fmt.upper()
            try:
                exported_bytes = CADExporter.export_to_bytes(
                    model,
                    file_format=fmt,
                    ascii=bool(getattr(args, "ascii_stl", False)),
                    **cleanup_kwargs,
                )
                ctx.exported_bytes = exported_bytes
                ctx.in_memory_export = True
                ctx.export_format = fmt
                ctx.did_save_action = True
                if not args.json and not (getattr(args, "stdout", False) or target_export == "-"):
                    print(
                        f"[SUCCESS] Saved CAD model in memory: {len(exported_bytes):,} bytes "
                        f"({fmt_desc}) without writing to disk."
                    )
                elif getattr(args, "stdout", False) or target_export == "-":
                    if not args.json:
                        if ctx.orig_stdout is not None:
                            sys.stdout = ctx.orig_stdout
                        try:
                            sys.stdout.buffer.write(exported_bytes)
                            sys.stdout.buffer.flush()
                        except Exception:
                            sys.stdout.write(exported_bytes.decode("utf-8", errors="replace"))
                            sys.stdout.flush()
                return exported_bytes
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADExportError(
                    code=501 if fmt == "stl" else 502,
                    title=f"{fmt.upper()} In-Memory Export Failed",
                    message=f"Failed to export CAD model in memory: {e}",
                    location=loc,
                    hint="Check model geometry and target format compatibility.",
                    original_exc=e,
                )
                if args.json:
                    print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
                else:
                    print(cad_err.format_diagnostic(show_traceback=ctx.is_debug), file=sys.stderr)
                sys.exit(1)

        export_target = Path(target_export).resolve()
        fmt = getattr(args, "format", None) or export_target.suffix.lower().lstrip(".") or "stl"
        fmt_desc = f"{fmt.upper()} (ASCII)" if (fmt == "stl" and args.ascii_stl) else fmt.upper()
        try:
            if ctx.progress is not None:
                ctx.progress.set_stage(f"Exporting CAD ({fmt_desc})", total=1, unit="files")
            if not args.json:
                print(f"[INFO] Exporting CAD to: {export_target} ({fmt_desc})...")
            CADExporter.export(
                model,
                export_target,
                file_format=getattr(args, "format", None),
                ascii=bool(getattr(args, "ascii_stl", False)),
                **cleanup_kwargs,
            )
            if ctx.progress is not None:
                ctx.progress.update(completed=1, message="Exported CAD file", unit="files")
            size_kb = os.path.getsize(export_target) / 1024.0
            if not args.json:
                print(f"[SUCCESS] Exported CAD file: {export_target} ({size_kb:.1f} KB)")
            ctx.did_save_action = True
            ctx.export_format = fmt
            p_str = str(export_target)
            ctx.exports["cad"] = p_str
            if str(target_export).lower().endswith(".stl"):
                ctx.exports["stl"] = p_str
            return export_target
        except Exception as e:
            loc = extract_location_from_exc(e)
            cad_err = CADExportError(
                code=501 if fmt == "stl" else 502,
                title=f"{fmt.upper()} Export Failed",
                message=f"Failed to export CAD file '{export_target}': {e}",
                location=loc,
                hint="Check file path, target format compatibility, write permissions, and disk space.",
                original_exc=e,
            )
            if args.json:
                print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
            else:
                print(cad_err.format_diagnostic(show_traceback=ctx.is_debug), file=sys.stderr)
            sys.exit(1)
