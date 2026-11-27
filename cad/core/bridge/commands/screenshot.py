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
    usage = "screenshot <out.png> [view|views]"
    help = "Render PNG preview with optional --xray-bones, --views front,side,iso, and --focus <name>"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            raise ValueError(
                "Usage: cad-bridge screenshot <output.png> [front|side|iso|front,side,iso] "
                "[--xray-bones] [--focus <name>] [--json]"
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

        if getattr(args, "show_bones", False):
            payload["show_bones"] = True
        if getattr(args, "xray_bones", False):
            payload["xray_bones"] = True
        if getattr(args, "bone_labels", False):
            payload["bone_labels"] = True
        if getattr(args, "bone_axes", False):
            payload["bone_axes"] = True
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
                print(
                    f"[SUCCESS] Saved screenshot: {res.get('filepath')} "
                    f"({res.get('width')}x{res.get('height')}, views={res.get('views')}, "
                    f"bones={res.get('bone_count', 0)}, xray={res.get('xray_bones', False)})"
                )
        return res
