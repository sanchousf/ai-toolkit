"""Extract pose-agnostic geodesic curve-skeleton, tips, junctions, and bend joints from the active mesh."""

from __future__ import annotations

import argparse
import json
import urllib.parse
from typing import Any, Dict

from .base import BridgeCommand, CommandContext


class SkeletonGraphCommand(BridgeCommand):
    name = "skeleton-graph"
    aliases = ("curve-skeleton", "auto-joints")
    category = "Analysis & Operations"
    usage = "skeleton-graph [bands|target] [bands]"
    help = "Extract pose-agnostic geodesic tips, branch junctions, bend joints, and limb centerlines"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--min-branch-ratio",
            dest="min_branch_ratio",
            type=float,
            default=None,
            help="Minimum geodesic branch length ratio (0..1) for skeleton-graph extremity detection",
        )
        parser.add_argument(
            "--bend-angle",
            dest="bend_angle",
            type=float,
            default=None,
            help="Minimum turning angle in degrees for skeleton-graph bend joint detection",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        params: Dict[str, Any] = {}
        if args.target:
            if str(args.target).isdigit():
                params["bands"] = int(args.target)
            else:
                params["target"] = str(args.target)
        if args.value is not None:
            params["bands"] = int(args.value)
        if getattr(args, "min_branch_ratio", None) is not None:
            params["min_branch_ratio"] = float(args.min_branch_ratio)
        if getattr(args, "bend_angle", None) is not None:
            params["bend_angle"] = float(args.bend_angle)

        qs = urllib.parse.urlencode(params)
        url = f"analysis/skeleton_graph?{qs}" if qs else "analysis/skeleton_graph"
        res = ctx.get_json(url, timeout=30.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if "error" in res:
                print(f"Error: {res['error']}")
            else:
                from ...analysis.anatomy import SkeletonGraphReport

                fields = {
                    k: v
                    for k, v in res.items()
                    if k in getattr(SkeletonGraphReport, "__dataclass_fields__", {})
                }
                print(SkeletonGraphReport(**fields).summary_text())
        return res
