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
        parser.add_argument(
            "--template",
            default=None,
            help="Built-in RigTemplate name (e.g. 'humanoid', 'quadruped', 'horse', 'arachnid', 'scorpion', 'wyvern', 'chimera', 'centaur')",
        )
        parser.add_argument(
            "--template-code",
            default=None,
            help="Python template builder code executed inside the OS sandbox (receives `templates`, returns a RigTemplate)",
        )
        parser.add_argument(
            "--fill-missing",
            action="store_true",
            help="Incorporate missing template guides on top of an existing skeleton",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target = getattr(args, "target", None)
        value = getattr(args, "value", None)

        if getattr(args, "clear", False) or (target and target.lower() == "clear"):
            res = ctx.send_command("rig/guides", {"action": "clear"})
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target and target.lower() in ("auto", "detect", "auto-detect"):
            payload = {
                "action": "auto_detect",
                "target": value,
                "fill_missing_guides": bool(getattr(args, "fill_missing", False)),
            }
            if getattr(args, "template", None):
                payload["template"] = str(args.template)
            if getattr(args, "template_code", None):
                payload["template_code"] = str(args.template_code)
            res = ctx.send_command("rig/guides", payload)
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
