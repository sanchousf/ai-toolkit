"""Fetch Python source code of the active scene."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class CodeCommand(BridgeCommand):
    name = "code"
    aliases = ("get-code",)
    category = "Scene & In-Memory Code Management"
    usage = "code, get-code"
    help = "Fetch Python source code of the active scene"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.get_json("scene/code", timeout=10.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            code_text = res.get("code")
            if code_text:
                try:
                    print(code_text)
                except UnicodeEncodeError:
                    enc = sys.stdout.encoding or "utf-8"
                    print(code_text.encode(enc, errors="replace").decode(enc, errors="replace"))
            else:
                print(f"(No code available for scene '{res.get('name')}')")
        return res
