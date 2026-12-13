"""Validate a single CAD scene file, scene name, directory, or inline Python code."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, List

from cad.scene import load_scene_from_code

from ..validator import SceneValidationResult, validate_all_scenes, validate_scene
from .base import CheckContext, ValidationCheckCommand


class ValidateCommand(ValidationCheckCommand):
    name = "validate"
    aliases = ("scene",)
    category = "Validation"
    usage = "validate [target] [--code CODE] [--bed BED] [--cavities] [--details]"
    help = "Validate a single CAD scene file, scene name, or inline Python code"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--code",
            type=str,
            default=None,
            help="In-memory Python scene code string, or '-' to read from standard input.",
        )

    def execute(self, args: argparse.Namespace, ctx: CheckContext) -> List[SceneValidationResult]:
        common_kwargs = dict(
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

        if args.code or args.target == "-":
            code_input = args.code if args.code else args.target
            code_str = sys.stdin.read() if code_input == "-" else code_input
            try:
                entry = load_scene_from_code(code_str, name="in_memory_scene")
                results = [validate_scene(entry, params_override=ctx.params_override, **common_kwargs)]
            except Exception as e:
                results = [
                    SceneValidationResult(
                        scene_name="in_memory_scene",
                        file_path=None,
                        success=False,
                        import_ok=False,
                        instantiation_ok=False,
                        model_eval_ok=False,
                        ui_eval_ok=False,
                        errors=[f"In-memory scene compilation failed: {e}"],
                    )
                ]
        elif args.target:
            target_path = Path(args.target).expanduser().resolve()
            if target_path.is_dir():
                results = validate_all_scenes(scenes_dir=target_path, **common_kwargs)
            else:
                results = [
                    validate_scene(args.target, params_override=ctx.params_override, **common_kwargs)
                ]
        else:
            results = validate_all_scenes(scenes_dir=args.scenes_dir, **common_kwargs)

        ctx.results = results
        return results
