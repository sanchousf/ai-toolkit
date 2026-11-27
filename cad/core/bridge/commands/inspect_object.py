"""Inspect detailed geometry bounds and properties for a named object."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class InspectObjectCommand(BridgeCommand):
    name = "get"
    aliases = ("inspect",)
    category = "Status & Diagnostics"
    usage = "get, inspect <obj>"
    help = "Inspect detailed geometry bounds and properties for an object"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            print("Error: Specify object name, e.g.: python bridge.py get core_central_elevators")
            sys.exit(1)
        res = ctx.query_object(args.target)
        if "error" in res:
            print(f"Error: {res.get('error')}")
            sys.exit(1)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            obj = res.get("object", {})
            print(f"Object: {obj.get('name')} | Type: {obj.get('type', obj.get('class'))} | Parent: {obj.get('parent')}")
            pos = obj.get("position", [0, 0, 0])
            size = obj.get("size", [0, 0, 0])
            print(f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] mm")
            print(f"Size (dx, dy, dz): {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} mm")
            bmin = obj.get("min_xyz", [0, 0, 0])
            bmax = obj.get("max_xyz", [0, 0, 0])
            print(f"Bounding Box: [{bmin[0]:.2f}, {bmin[1]:.2f}, {bmin[2]:.2f}] to [{bmax[0]:.2f}, {bmax[1]:.2f}, {bmax[2]:.2f}]")
            if "floor_zone" in obj:
                fz = obj["floor_zone"]
                print(
                    f"Floor Zone UV: U={fz.get('u'):.3f}, V={fz.get('v'):.3f}, "
                    f"Width={fz.get('width_du'):.3f}, Height={fz.get('height_dv'):.3f}"
                )
            props = obj.get("properties", {})
            if props:
                print(f"Properties: {json.dumps(props, indent=2)}")
        return res
