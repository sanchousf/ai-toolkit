"""Inspect currently selected object in the viewer."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class SelectedCommand(BridgeCommand):
    name = "selected"
    category = "Status & Diagnostics"
    help = "Inspect currently selected object"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.query_status()
        sel = res.get("selected_object")
        if getattr(args, "json", False):
            print(json.dumps(sel, indent=2))
        elif sel:
            print(f"Selected Object: {sel.get('name')} | Type: {sel.get('type', sel.get('class'))}")
            print(f"Position: {sel.get('position')} mm")
            print(f"Size: {sel.get('size')} mm")
            print(f"Properties: {json.dumps(sel.get('properties', {}), indent=2)}")
        else:
            print("(No object currently selected)")
        return sel
