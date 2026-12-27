"""Sweep cross-sections across the active mesh to discover limb transitions, pinches, and islands."""

from __future__ import annotations

import argparse
import json
import urllib.parse
from typing import Any, Dict

from .base import BridgeCommand, CommandContext


class ScanSectionsCommand(BridgeCommand):
    name = "scan-sections"
    aliases = ("anatomy-scan",)
    category = "Analysis & Operations"
    usage = "scan-sections [axis] [slices]"
    help = "Sweep mesh cross-sections to find limb transitions, pinches, islands, and materials"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--axis",
            dest="axis",
            type=str,
            default="Z",
            choices=["X", "Y", "Z"],
            help="Cross-section scan axis (default: Z)",
        )
        parser.add_argument(
            "--min-z",
            "--min-coord",
            dest="min_coord",
            type=float,
            default=None,
            help="Lower cutoff coordinate in mm",
        )
        parser.add_argument(
            "--max-z",
            "--max-coord",
            dest="max_coord",
            type=float,
            default=None,
            help="Upper cutoff coordinate in mm",
        )
        parser.add_argument(
            "--origin",
            dest="origin",
            type=str,
            default=None,
            help="Optional 3D origin 'x,y,z' for oblique scan-sections limb isolation",
        )
        parser.add_argument(
            "--radius",
            dest="radius",
            type=float,
            default=None,
            help="Optional cylindrical filter radius in mm for scan-sections with --origin",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        tgt = args.target
        is_axis_spec = bool(
            tgt
            and (
                tgt.upper().lstrip("+-") in ("X", "Y", "Z")
                or ("," in tgt and len([p for p in tgt.split(",") if p.strip()]) == 3)
            )
        )
        axis = tgt if is_axis_spec else (getattr(args, "axis", "Z") or "Z")
        params: Dict[str, Any] = {"axis": axis}
        if args.value is not None:
            params["slices"] = int(args.value)
        elif tgt and tgt.isdigit():
            params["slices"] = int(tgt)
        elif tgt and not is_axis_spec:
            params["target"] = tgt

        if getattr(args, "min_coord", None) is not None:
            params["min_coord"] = args.min_coord
        if getattr(args, "max_coord", None) is not None:
            params["max_coord"] = args.max_coord
        if getattr(args, "origin", None):
            params["origin"] = str(args.origin)
        if getattr(args, "radius", None) is not None:
            params["radius"] = float(args.radius)

        qs = urllib.parse.urlencode(params)
        res = ctx.get_json(f"analysis/scan_sections?{qs}", timeout=120.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if "error" in res:
                print(f"Error: {res['error']}")
            else:
                from ...analysis.anatomy import AnatomyScanReport

                fields = {
                    k: v
                    for k, v in res.items()
                    if k in getattr(AnatomyScanReport, "__dataclass_fields__", {})
                }
                print(AnatomyScanReport(**fields).summary_text())
        return res
