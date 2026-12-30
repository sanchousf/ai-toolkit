"""Render a single-view or multi-view PNG snapshot (with optional X-ray bone gizmos) from the viewer."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from .base import BridgeCommand, CommandContext


class ScreenshotCommand(BridgeCommand):
    name = "screenshot"
    aliases = ("snapshot",)
    category = "Analysis & Operations"
    usage = "snapshot|screenshot <out.png> [live|front|side|iso|views]"
    help = "Grab an instant viewport snapshot (live framebuffer or named views) from the running viewer"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--show-bones",
            dest="show_bones",
            action="store_true",
            help="Render Bone gizmos in screenshot output",
        )
        parser.add_argument(
            "--xray-bones",
            dest="xray_bones",
            action="store_true",
            help="Render translucent mesh with X-ray Bone gizmos in screenshot output",
        )
        parser.add_argument(
            "--bone-labels",
            dest="bone_labels",
            action="store_true",
            help="Draw bone name labels in screenshot output",
        )
        parser.add_argument(
            "--bone-axes",
            dest="bone_axes",
            action="store_true",
            help="Draw local RGB hinge (+X Red), dorsal (+Y Green), and shaft (+Z Blue) axes on each bone",
        )
        parser.add_argument(
            "--show-guides",
            dest="show_guides",
            action="store_true",
            help="Render active Auto-Rig Guide Pins and edges in screenshot output",
        )
        parser.add_argument(
            "--xray-guides",
            dest="xray_guides",
            action="store_true",
            help="Render translucent mesh with X-ray Auto-Rig Guide Pins and edges in screenshot output",
        )
        parser.add_argument(
            "--guide-labels",
            dest="guide_labels",
            action="store_true",
            help="Draw Auto-Rig Guide Pin name labels in screenshot output",
        )
        parser.add_argument(
            "--views",
            dest="views",
            type=str,
            default=None,
            help="Comma-separated views for multi-view screenshot contact sheet (e.g. 'front,side,iso')",
        )
        parser.add_argument(
            "--focus",
            dest="focus",
            type=str,
            default=None,
            help="Object or bone name to frame tightly in screenshot output",
        )
        parser.add_argument(
            "--rulers",
            "--grid-overlay",
            dest="show_rulers",
            action="store_true",
            help="Draw world-space millimeter coordinate grid and edge rulers in screenshot output",
        )
        parser.add_argument(
            "--ruler-step",
            dest="ruler_step",
            type=float,
            default=None,
            help="Optional millimeter ruler spacing for --rulers screenshots",
        )
        parser.add_argument(
            "--live",
            dest="live",
            action="store_true",
            help="Grab the live viewport framebuffer directly from the running viewer (instant snapshot)",
        )
        parser.add_argument(
            "--resolution",
            dest="resolution",
            type=str,
            default=None,
            help="Image resolution WxH for snapshot/screenshot (e.g. '1280x720')",
        )
        parser.add_argument(
            "--width",
            dest="width",
            type=int,
            default=None,
            help="Image width in pixels for snapshot/screenshot",
        )
        parser.add_argument(
            "--height",
            dest="height",
            type=int,
            default=None,
            help="Image height in pixels for snapshot/screenshot",
        )
        parser.add_argument(
            "--render-mode",
            dest="render_mode",
            type=str,
            default=None,
            help="Render mode for snapshot/screenshot (e.g. 'Shaded', 'Wireframe', 'Shaded + Wireframe')",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            raise ValueError(
                "Usage: cad-bridge snapshot <output.png> [live|front|side|iso|front,side,iso] "
                "[--live] [--resolution WxH] [--xray-bones] [--focus <name>] [--json]"
            )

        payload: Dict[str, Any] = {"filepath": args.target}
        views_arg = getattr(args, "views", None)
        if views_arg:
            payload["views"] = views_arg
        elif args.value:
            if "," in str(args.value):
                payload["views"] = str(args.value)
            else:
                payload["view"] = str(args.value)

        if getattr(args, "live", False):
            payload["live"] = True
        resolution = getattr(args, "resolution", None)
        if resolution and "x" in str(resolution).lower():
            parts = str(resolution).lower().split("x", 1)
            payload["width"] = int(parts[0].strip())
            payload["height"] = int(parts[1].strip())
        if getattr(args, "width", None) is not None:
            payload["width"] = int(args.width)
        if getattr(args, "height", None) is not None:
            payload["height"] = int(args.height)
        if getattr(args, "render_mode", None):
            payload["render_mode"] = str(args.render_mode)

        if getattr(args, "show_bones", False):
            payload["show_bones"] = True
        if getattr(args, "xray_bones", False):
            payload["xray_bones"] = True
        if getattr(args, "bone_labels", False):
            payload["bone_labels"] = True
        if getattr(args, "bone_axes", False):
            payload["bone_axes"] = True
        if getattr(args, "show_guides", False):
            payload["show_guides"] = True
        if getattr(args, "xray_guides", False):
            payload["xray_guides"] = True
        if getattr(args, "guide_labels", False):
            payload["guide_labels"] = True
        if getattr(args, "focus", None):
            payload["focus"] = str(args.focus)
        if getattr(args, "show_rulers", False):
            payload["show_rulers"] = True
        if getattr(args, "ruler_step", None) is not None:
            payload["ruler_step"] = float(args.ruler_step)

        res = ctx.send_command("screenshot", payload)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if "error" in res:
                print(f"Error: {res['error']}")
            else:
                src = res.get("source", "render")
                guide_info = (
                    f", guides={res.get('guide_count', 0)}"
                    if (res.get("show_guides") or res.get("xray_guides"))
                    else ""
                )
                print(
                    f"[SUCCESS] Saved snapshot: {res.get('filepath')} "
                    f"({res.get('width')}x{res.get('height')}, source={src}, views={res.get('views')}, "
                    f"bones={res.get('bone_count', 0)}, xray={res.get('xray_bones', False) or res.get('xray_guides', False)}"
                    f"{guide_info})"
                )
        return res
