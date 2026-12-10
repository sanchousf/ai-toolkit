"""Inspect, auto-detect, edit, or clear interactive Auto-Rig Guide Pins."""

from __future__ import annotations

import argparse
import json
from typing import Any, List

from .base import BridgeCommand, CommandContext


def _parse_vec3(val: str) -> List[float]:
    parts = [float(p.strip()) for p in val.strip("[]() ").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 coordinates 'x,y,z', got '{val}'")
    return parts


class RigGuidesCommand(BridgeCommand):
    name = "rig-guides"
    aliases = ("guides",)
    category = "Analysis & Operations"
    usage = "rig-guides [auto|clear|<pin_name> <x,y,z>]"
    help = "Inspect, auto-detect, move, or clear collaborative Auto-Rig Guide Pins"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument("--clear", action="store_true", help="Clear all Auto-Rig guide pins")

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target = getattr(args, "target", None)
        value = getattr(args, "value", None)

        if getattr(args, "clear", False) or (target and target.lower() == "clear"):
            res = ctx.send_command("rig/guides", {"action": "clear"})
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target and target.lower() in ("auto", "detect", "auto-detect"):
            res = ctx.send_command("rig/guides", {"action": "auto_detect", "target": value})
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target and value is not None:
            pos = _parse_vec3(str(value))
            res = ctx.send_command(
                "rig/guides",
                {"action": "set_pin", "pin": str(target), "position": pos, "mirror": True},
            )
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        # Default: GET active guides
        res = ctx.get_json("rig/guides", timeout=15.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if not res.get("active"):
                print(res.get("message", "No active rig guides."))
            else:
                pins = res.get("pins", {})
                print(f"Active Auto-Rig Guides ({len(pins)} pins, symmetry_x={res.get('symmetry_center', 0.0):.2f}):")
                for k, v in sorted(pins.items()):
                    print(f"  {k:<12} [{v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}]")
        return res
