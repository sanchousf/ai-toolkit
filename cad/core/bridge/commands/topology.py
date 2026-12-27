"""Run deep topology & defect diagnostics on active model or named object."""

from __future__ import annotations

import argparse
import json
import urllib.parse
from typing import Any

from .base import BridgeCommand, CommandContext


class TopologyCommand(BridgeCommand):
    name = "topology"
    aliases = ("inspect-topology",)
    category = "Analysis & Operations"
    usage = "topology [target]"
    help = "Deep topology & defect diagnostics (Euler, genus, shells, debris)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target_str = f"?target={urllib.parse.quote(args.target)}" if args.target else ""
        res = ctx.get_json(f"analysis/topology{target_str}", timeout=120.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            summary_str = res.get("summary")
            if summary_str:
                print("\n" + summary_str + "\n")
            else:
                from ...analysis.topology import TopologyReport

                rep_fields = {
                    k: v
                    for k, v in res.items()
                    if k in getattr(TopologyReport, "__dataclass_fields__", {})
                }
                rep = TopologyReport(**rep_fields)
                print("\n" + rep.summary_text() + "\n")
        return res
