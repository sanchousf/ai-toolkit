"""Run quantitative skeletal bone containment, symmetry, and skinning weight diagnostics."""

from __future__ import annotations

import argparse
import json
import urllib.parse
from typing import Any

from .base import BridgeCommand, CommandContext


class RigCheckCommand(BridgeCommand):
    name = "rig-check"
    aliases = ("verify-rig",)
    category = "Analysis & Operations"
    usage = "rig-check [target]"
    help = "Validate bone placement inside mesh, L/R symmetry, and skinning weights"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target_qs = f"?target={urllib.parse.quote(args.target)}" if args.target else ""
        res = ctx.get_json(f"analysis/rig_check{target_qs}", timeout=15.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if "error" in res:
                print(f"Error: {res['error']}")
            else:
                from ...analysis.anatomy import RigVerificationReport

                fields = {
                    k: v
                    for k, v in res.items()
                    if k in getattr(RigVerificationReport, "__dataclass_fields__", {})
                }
                print(RigVerificationReport(**fields).summary_text())
        return res
