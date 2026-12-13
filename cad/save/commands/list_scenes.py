"""Discover and list available CAD scenes."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from .base import SaveCommand, SaveContext


class ListScenesCommand(SaveCommand):
    name = "scenes"
    aliases = ("list", "list-scenes")
    category = "Discovery"
    usage = "scenes [--scenes-dir DIR] [--json]"
    help = "List all discovered CAD scenes in the configured scenes directories"
    requires_model = False

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "-l",
            "--list-scenes",
            action="store_true",
            help="List all discovered scenes and exit.",
        )

    def execute(self, args: argparse.Namespace, ctx: SaveContext) -> List[Dict[str, Any]]:
        scene_list = [
            {
                "key": e.key,
                "name": e.display_name,
                "stem": e.stem,
                "file": str(e.file_path) if e.file_path else None,
            }
            for e in ctx.scene_entries.values()
        ]
        if getattr(args, "json", False):
            print(json.dumps(scene_list, indent=2))
        else:
            dirs_display = ", ".join(str(d) for d in ctx.scenes_dirs)
            print(f"\nAvailable Scenes in {dirs_display}:")
            for name in ctx.scene_entries:
                print(f"  * {name}")
            print()
        ctx.did_save_action = True
        return scene_list
