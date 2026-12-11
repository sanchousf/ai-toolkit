"""Project a 3D surface/query point to the interior cross-section centroid of the active mesh."""

from __future__ import annotations

import argparse
import json
from typing import Any, List, Union

from .base import BridgeCommand, CommandContext


def _parse_point_arg(raw: str) -> List[float]:
    parts = [p.strip() for p in str(raw).replace(";", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3D point 'x,y,z', got: {raw!r}")
    return [float(p) for p in parts]


def _parse_normal_arg(raw: Any, fallback_axis: str = "Z") -> Union[str, List[float]]:
    if raw is None:
        return fallback_axis
    s = str(raw).strip()
    if s.lower() in ("x", "+x", "-x", "y", "+y", "-y", "z", "+z", "-z"):
        return s
    parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
    if len(parts) == 3:
        return [float(p) for p in parts]
    raise ValueError(f"Expected normal axis ('X'/'Y'/'Z') or 'nx,ny,nz', got: {raw!r}")


class SliceCenterCommand(BridgeCommand):
    name = "slice-center"
    aliases = ("center-point",)
    category = "Analysis & Operations"
    usage = "slice-center <x,y,z> [normal]"
    help = "Find interior cross-section centroid for a 3D surface point (e.g. 'slice-center 10,5,80 Z --json')"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--axis",
            dest="axis",
            type=str,
            default="Z",
            choices=["X", "Y", "Z"],
            help="Fallback slicing axis (default: Z)",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            raise ValueError("Usage: cad-bridge slice-center <x,y,z> [X|Y|Z|nx,ny,nz] [--json]")

        point = _parse_point_arg(args.target)
        normal = _parse_normal_arg(args.value, fallback_axis=getattr(args, "axis", "Z") or "Z")
        res = ctx.send_command("analysis/slice_center", {"point": point, "normal": normal})

        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if "error" in res:
                print(f"Error: {res['error']}")
            else:
                from ...analysis.slice import SliceCenterResult

                fields = {
                    k: v
                    for k, v in res.items()
                    if k in getattr(SliceCenterResult, "__dataclass_fields__", {})
                }
                print(SliceCenterResult(**fields).summary_text())
        return res
