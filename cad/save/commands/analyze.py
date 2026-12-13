"""Headless 3D printability analysis command."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from cad.core.analysis import analyze_printability

from .base import SaveCommand, SaveContext


class AnalyzeCommand(SaveCommand):
    name = "analyze"
    aliases = ("print-check", "analyze-print")
    category = "Analysis"
    usage = "analyze [-s SCENE | --code CODE] [--printer-bed BED] [--json]"
    help = "Run comprehensive 3D printability diagnostics (watertightness, overhangs, bed fit)"
    requires_model = True

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--analyze-print",
            "--print-check",
            action="store_true",
            help="Run comprehensive 3D printability analysis (watertight, overhang support volume, bed envelope).",
        )

    def execute(self, args: argparse.Namespace, ctx: SaveContext) -> Dict[str, Any]:
        report = analyze_printability(ctx.model, bed_spec=ctx.target_printer_bed)
        report_dict = report.to_dict()
        if getattr(args, "json", False):
            print(json.dumps(report_dict, indent=2))
        else:
            print("\n" + report.summary_text() + "\n")
        ctx.did_save_action = True
        ctx.extra["print_report"] = report_dict
        return report_dict
