"""List or clear 3D scratchpad drawn strokes."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class DrawingsCommand(BridgeCommand):
    name = "drawings"
    aliases = ("annotations",)
    category = "3D Scratchpad & Annotations"
    usage = "drawings"
    help = "List 3D drawn strokes, endpoints, points, bounds, lengths, and colors"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        as_json = bool(getattr(args, "json", False))

        if args.target in ("clear", "reset"):
            res = ctx.send_command("drawings/clear", {})
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Result: {res}")
            return res

        res = ctx.query_status()
        drawings = res.get("drawings", {"stroke_count": 0, "strokes": []})
        if as_json:
            print(json.dumps(drawings, indent=2))
            return drawings

        cnt = drawings.get("stroke_count", 0)
        if cnt == 0:
            print("(No scratchpad drawings currently on scene. Hold Ctrl+LMouse in viewer to draw.)")
        else:
            print(f"=== Scratchpad Annotations ({cnt} strokes) ===")
            for s in drawings.get("strokes", []):
                sid = s.get("stroke_id")
                pts = s.get("point_count")
                length = s.get("length_mm")
                bounds = s.get("bounds_3d", {})
                size = bounds.get("size_mm", [0, 0, 0])
                centroid = s.get("centroid_3d", [0, 0, 0])
                start_pt = s.get("start_point")
                end_pt = s.get("end_point")
                uv = s.get("floor_uv", {})
                zones = s.get("intersected_zones", [])
                closed_str = " (closed loop)" if s.get("closed") else ""
                col_name = s.get("color_name") or "yellow"
                col_hex = s.get("color_hex") or "#FFD700"
                print(f"Stroke #{sid} [{col_name} {col_hex}]{closed_str}:")
                print(f"  Points: {pts} | Length: {length} mm")
                print(f"  Size (dx, dy): {size[0]} x {size[1]} mm")
                print(f"  Centroid (3D): X={centroid[0]}, Y={centroid[1]}, Z={centroid[2]} mm")
                if start_pt and end_pt:
                    print(
                        f"  Start -> End (3D): [{start_pt[0]}, {start_pt[1]}, {start_pt[2]}] "
                        f"-> [{end_pt[0]}, {end_pt[1]}, {end_pt[2]}] mm"
                    )
                if uv:
                    print(
                        f"  Floor UV: U=[{uv.get('u_min')}..{uv.get('u_max')}], "
                        f"V=[{uv.get('v_min')}..{uv.get('v_max')}], "
                        f"Centroid=[{uv.get('u_centroid')}, {uv.get('v_centroid')}]"
                    )
                if zones:
                    print(f"  Intersected/Enclosed Floor Zones: {', '.join(zones)}")
                print()
        return drawings
