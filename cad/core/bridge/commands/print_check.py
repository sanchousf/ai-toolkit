"""Run 3D printability analysis on the current scene model."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class PrintCheckCommand(BridgeCommand):
    name = "print-check"
    category = "Analysis & Operations"
    usage = "print-check [bed]"
    help = "Run 3D printability analysis on current scene model"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--details",
            "--detailed",
            dest="details",
            action="store_true",
            help="Include exact defect edge coordinates/bounds and shell breakdown",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        bed = args.target or "bambu"
        details = getattr(args, "details", False)
        qs = f"bed={bed}&details=true" if details else f"bed={bed}"
        res = ctx.get_json(f"analysis/print_check?{qs}", timeout=120.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            from ...analysis import PrintabilityReport, PrinterBedSpec

            spec = PrinterBedSpec(
                name=res["bed_spec"]["name"],
                size_x=res["bed_spec"]["dimensions"][0],
                size_y=res["bed_spec"]["dimensions"][1],
                size_z=res["bed_spec"]["dimensions"][2],
            )
            rep = PrintabilityReport(
                part_name=res["part_name"],
                is_watertight=res["is_watertight"],
                is_manifold=res["is_manifold"],
                euler_number=res["euler_number"],
                dimensions_mm=tuple(res["dimensions_mm"]),
                bed_spec=spec,
                fits_bed=res["fits_bed"],
                total_surface_area_mm2=res["total_surface_area_mm2"],
                overhang_angle_threshold_deg=res["overhang_angle_threshold_deg"],
                overhang_area_mm2=res["overhang_area_mm2"],
                overhang_percentage=res["overhang_percentage"],
                overhang_faces_count=res["overhang_faces_count"],
                estimated_support_volume_mm3=res["estimated_support_volume_mm3"],
                bed_contact_area_mm2=res["bed_contact_area_mm2"],
                min_wall_thickness_mm=res["min_wall_thickness_mm"],
                has_thin_walls=res["has_thin_walls"],
                non_manifold_edges_count=res.get("non_manifold_edges_count", 0),
                component_count=res.get("component_count", 1),
                warnings=res.get("warnings", []),
                defect_details=res.get("defect_details"),
            )
            print("\n" + rep.summary_text() + "\n")
        return res
