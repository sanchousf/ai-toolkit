"""Inspect installed optional CAD capabilities (Blender, Remesh/PyVista, etc.)."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from .base import CheckCommand, CheckContext


class CapabilitiesCommand(CheckCommand):
    name = "capabilities"
    aliases = ("caps",)
    category = "Environment"
    usage = "capabilities [--json]"
    help = "Display installed optional CAD capabilities (e.g. Blender, Remesh)"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--capabilities",
            "--caps",
            action="store_true",
            help="Display installed optional capabilities (e.g. Blender, Remesh) and exit.",
        )

    def execute(self, args: argparse.Namespace, ctx: CheckContext) -> Dict[str, Any]:
        from cad.core.common import get_installed_capabilities

        caps = get_installed_capabilities()
        if args.json:
            print(json.dumps(caps, indent=2))
        else:
            if not caps:
                print("No optional capabilities installed.")
            else:
                print("=== Installed Optional Capabilities ===")
                for name, info in caps.items():
                    backend = info.get("backend") or "available"
                    ver = f" v{info['version']}" if info.get("version") else ""
                    print(f"  * {name.capitalize()}: {backend}{ver} - {info.get('description', '')}")
        ctx.exit_code = 0
        return caps
