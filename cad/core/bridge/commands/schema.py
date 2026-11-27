"""Inspect CAD primitive and operation introspection schemas."""

from __future__ import annotations

import argparse
import json
import urllib.parse
from typing import Any

from .base import BridgeCommand, CommandContext


class SchemaCommand(BridgeCommand):
    name = "schema"
    category = "Status & Diagnostics"
    usage = "schema [type]"
    help = "Inspect available CAD primitive and operation schemas"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        path = "schema"
        if args.target:
            path += f"?type={urllib.parse.quote(args.target)}"
        res = ctx.get_json(path, timeout=10.0)
        print(json.dumps(res, indent=2))
        return res
