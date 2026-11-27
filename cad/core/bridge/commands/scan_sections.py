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
        axis = args.target if args.target and args.target.upper() in ("X", "Y", "Z") else (getattr(args, "axis", "Z") or "Z")
        params: Dict[str, Any] = {"axis": axis}
        if args.value is not None:
            params["slices"] = int(args.value)
        elif args.target and args.target.isdigit():
            params["slices"] = int(args.target)
        elif args.target and args.target.upper() not in ("X", "Y", "Z"):
            params["target"] = args.target

        if getattr(args, "min_coord", None) is not None:
            params["min_coord"] = args.min_coord
        if getattr(args, "max_coord", None) is not None:
            params["max_coord"] = args.max_coord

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
