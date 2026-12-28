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
    usage = (
        "rig-guides [auto|clear|attach|add-child|add-parent|remove|mirror|copy|paste|symmetry|<pin> <x,y,z>]"
    )
    help = "Inspect, auto-detect, attach template parts, add, remove, mirror, copy/paste, move, or clear Auto-Rig Guide Pins"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument("--clear", action="store_true", help="Clear all Auto-Rig guide pins")
        parser.add_argument(
            "--template",
            default=None,
            help="Built-in RigTemplate name (e.g. 'humanoid', 'humanoid_fingers', 'humanoid_full', 'quadruped', 'arachnid', 'scorpion', 'wyvern', 'chimera', 'centaur')",
        )
        parser.add_argument(
            "--template-code",
            default=None,
            help="Python template builder code executed inside the active scene's OS sandbox (receives `templates`, `scene`, returns a RigTemplate)",
        )
        parser.add_argument(
            "--fill-missing",
            action="store_true",
            help="Incorporate missing template guides on top of an existing skeleton",
        )
        parser.add_argument("--pin", default=None, help="Target guide pin name (for add-child, add-parent, remove, mirror, copy, paste)")
        parser.add_argument("--name", dest="pin_name", default=None, help="Optional custom name for newly added guide pin")
        parser.add_argument("--pos", default=None, help="3D position 'x,y,z' for add-child / add-parent / set-pin")
        parser.add_argument("--mirror", action="store_true", help="Mirror L<->R when adding, removing, or pasting guide pins")
        parser.add_argument("--recursive", action="store_true", help="Operate on the entire descendant branch (for remove / mirror)")
        parser.add_argument("--symmetry-axis", default=None, help="Symmetry axis ('X', 'Y', or 'Z') for symmetry command")
        parser.add_argument("--prefix", default="", help="Optional name prefix when attaching a template body part")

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

        target_low = target.lower() if target else ""

        if target_low in ("attach", "attach-part", "attach_part", "attach-template", "attach_template"):
            parent = getattr(args, "pin", None) or value
            tpl = getattr(args, "template", None)
            tpl_code = getattr(args, "template_code", None)
            if not parent or (not tpl and not tpl_code):
                raise ValueError(
                    "attach requires --pin <pin_or_bone> and --template <name> (or --template-code <code>)."
                )
            payload = {
                "action": "attach_part",
                "pin": str(parent),
                "prefix": str(getattr(args, "prefix", "") or ""),
                "mirror": bool(getattr(args, "mirror", False)),
                "auto_detect": True,
            }
            if tpl:
                payload["template"] = str(tpl)
            if tpl_code:
                payload["template_code"] = str(tpl_code)
            res = ctx.send_command("rig/guides", payload)
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("add-child", "add_child"):
            anchor = getattr(args, "pin", None) or value
            pos_raw = getattr(args, "pos", None) or (value if getattr(args, "pin", None) else None)
            if not anchor or not pos_raw:
                raise ValueError("add-child requires --pin <parent_pin> --pos <x,y,z>.")
            payload = {
                "action": "add_child",
                "parent": str(anchor),
                "position": _parse_vec3(str(pos_raw)),
                "pin_name": getattr(args, "pin_name", None),
                "mirror": bool(getattr(args, "mirror", False)),
            }
            res = ctx.send_command("rig/guides", payload)
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("add-parent", "add_parent"):
            anchor = getattr(args, "pin", None) or value
            pos_raw = getattr(args, "pos", None) or (value if getattr(args, "pin", None) else None)
            if not anchor or not pos_raw:
                raise ValueError("add-parent requires --pin <child_pin> --pos <x,y,z>.")
            payload = {
                "action": "add_parent",
                "child": str(anchor),
                "position": _parse_vec3(str(pos_raw)),
                "pin_name": getattr(args, "pin_name", None),
                "mirror": bool(getattr(args, "mirror", False)),
            }
            res = ctx.send_command("rig/guides", payload)
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("remove", "delete", "remove-pin", "remove_pin"):
            pin = getattr(args, "pin", None) or value
            if not pin:
                raise ValueError("remove requires a pin name (e.g. `rig-guides remove elbow_l`).")
            payload = {
                "action": "remove_pin",
                "pin": str(pin),
                "recursive": bool(getattr(args, "recursive", False)),
                "mirror": bool(getattr(args, "mirror", False)),
            }
            res = ctx.send_command("rig/guides", payload)
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("mirror", "mirror-pin", "mirror_pin", "mirror-branch", "mirror_branch"):
            pin = getattr(args, "pin", None) or value
            if not pin:
                raise ValueError("mirror requires a pin name (e.g. `rig-guides mirror shoulder_l --recursive`).")
            payload = {
                "action": "mirror_pin",
                "pin": str(pin),
                "recursive": bool(getattr(args, "recursive", False)) or ("branch" in target_low),
            }
            res = ctx.send_command("rig/guides", payload)
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("copy", "copy-branch", "copy_branch"):
            pin = getattr(args, "pin", None) or value
            if not pin:
                raise ValueError("copy requires a pin name (e.g. `rig-guides copy shoulder_l`).")
            res = ctx.send_command("rig/guides", {"action": "copy_branch", "pin": str(pin)})
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("paste", "paste-branch", "paste_branch", "paste-mirrored", "paste_mirrored"):
            pin = getattr(args, "pin", None) or value
            if not pin:
                raise ValueError("paste requires a target parent pin name (e.g. `rig-guides paste spine --mirror`).")
            do_mirror = bool(getattr(args, "mirror", False)) or ("mirror" in target_low)
            res = ctx.send_command("rig/guides", {"action": "paste_branch", "pin": str(pin), "mirror": do_mirror})
            print(json.dumps(res, indent=2) if getattr(args, "json", False) else f"Result: {res}")
            return res

        if target_low in ("symmetry", "symmetry-axis", "symmetry_axis"):
            axis = getattr(args, "symmetry_axis", None) or value
            if axis is None:
                raise ValueError("symmetry requires an axis ('X', 'Y', or 'Z').")
            res = ctx.send_command("rig/guides", {"action": "set_symmetry_axis", "axis": str(axis).upper()})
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
