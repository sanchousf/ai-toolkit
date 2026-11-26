"""Inspect hierarchical scene graph / object tree."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional

from .base import BridgeCommand, CommandContext


class TreeCommand(BridgeCommand):
    name = "tree"
    category = "Scene & In-Memory Code Management"
    help = "Inspect hierarchical scene graph / object tree"

    @staticmethod
    def _print_tree(node: Optional[Dict[str, Any]], depth: int = 0) -> None:
        if not node:
            return
        indent = "  " * depth
        n = node.get("name", "Unnamed")
        t = node.get("type", node.get("class", ""))
        f = node.get("face_count", 0)
        dims = node.get("dimensions_mm", [0, 0, 0])
        dim_str = f" [{dims[0]} x {dims[1]} x {dims[2]} mm]" if any(dims) else ""
        print(f"{indent}- {n} ({t}, {f} faces){dim_str}")
        for child in node.get("children", []):
            TreeCommand._print_tree(child, depth + 1)

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.get_json("scene/tree", timeout=10.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            print(f"=== Scene Graph: {res.get('active_scene')} ===")
            self._print_tree(res.get("tree"))
        return res
