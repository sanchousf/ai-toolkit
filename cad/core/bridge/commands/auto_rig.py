"""Run collaborative Guide-Pin Auto-Rigging + Weight Binding on the active model."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from .base import BridgeCommand, CommandContext

_VALID_METHODS = ("voxel", "heat", "geodesic", "distance")


class AutoRigCommand(BridgeCommand):
    name = "auto-rig"
    aliases = ("autorig",)
    category = "Analysis & Operations"
    usage = "auto-rig [voxel|heat|geodesic|distance] [target]"
    help = "Build oriented humanoid skeleton & bind skinning weights from Guide Pins"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target = getattr(args, "target", None)
        value = getattr(args, "value", None)

        method = "voxel"
        target_obj = None
        if target:
            if target.lower() in _VALID_METHODS:
                method = target.lower()
                target_obj = value
            else:
                target_obj = target
                if value and value.lower() in _VALID_METHODS:
                    method = value.lower()

        payload: Dict[str, Any] = {
            "weight_method": method,
            "target": target_obj,
            "include_fingers": True,
        }
        res = ctx.send_command("rig/auto_rig", payload)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            print(f"Auto-Rig queued (method={method}, target={target_obj or 'active'}): {res}")
        return res
