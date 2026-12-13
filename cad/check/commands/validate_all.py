"""Batch-validate all CAD scenes discovered in a workspace or scenes directory."""

from __future__ import annotations

import argparse
from typing import Any, List

from ..validator import SceneValidationResult, validate_all_scenes
from .base import CheckContext, ValidationCheckCommand


class ValidateAllCommand(ValidationCheckCommand):
    name = "all"
    aliases = ("validate-all",)
    category = "Validation"
    usage = "all [--scenes-dir DIR] [--strict] [--cavities] [--json]"
    help = "Validate all CAD scenes in the configured workspace scenes directory"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "-a",
            "--all",
            action="store_true",
            help="Validate all scenes in workspace scenes directory.",
        )

    def execute(self, args: argparse.Namespace, ctx: CheckContext) -> List[SceneValidationResult]:
        results = validate_all_scenes(
            scenes_dir=args.scenes_dir,
            bed_spec=args.bed,
            config_dir=args.config_dir,
            config_file=args.config,
            debug=ctx.is_debug,
            check_cavities=args.cavities,
            cavity_min_vol=args.cavity_min_vol,
            cavity_axis=args.cavity_axis,
            cavity_algorithm=args.cavity_algorithm,
            cavity_auto_cap=args.cavity_auto_cap,
            cavity_max_coord=args.cavity_max_coord,
            cavity_min_coord=args.cavity_min_coord,
            cavity_step=args.cavity_step,
            details=args.details,
        )
        ctx.results = results
        return results
