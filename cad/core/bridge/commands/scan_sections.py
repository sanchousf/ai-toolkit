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
        res = ctx.get_json(f"analysis/scan_sections?{qs}", timeout=15.0)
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
