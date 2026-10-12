#!/usr/bin/env python3
"""
inspect_visuals.py: Headless visual inspection script that renders cross-sections
and orthographic views to audit 3D CAD models for internal voids and defects.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

try:
    import trimesh
    from PIL import Image, ImageDraw
except ImportError:
    trimesh = None
    Image = None


def render_cross_section_svg(mesh: "trimesh.Trimesh", axis: str = "Z", offset: float = 0.0, out_path: Path = None) -> dict:
    """Generate 2D cross-section planar cut and export SVG contour."""
    axis_lower = str(axis).lower()
    if "x" in axis_lower:
        normal = [1.0, 0.0, 0.0]
        origin = [float(offset), 0.0, 0.0]
    elif "y" in axis_lower:
        normal = [0.0, 1.0, 0.0]
        origin = [0.0, float(offset), 0.0]
    else:
        normal = [0.0, 0.0, 1.0]
        origin = [0.0, 0.0, float(offset)]

    slice_2d = mesh.section(plane_origin=origin, plane_normal=normal)
    if slice_2d is None:
        return {"status": "empty", "offset": offset, "holes_count": 0}

    planar, _ = slice_2d.to_planar()
    polygons = planar.polygons_full
    hole_count = sum(len(p.interiors) for p in polygons)

    if out_path:
        svg_str = planar.export(file_type="svg")
        out_path.write_text(svg_str, encoding="utf-8")

    return {
        "status": "ok",
        "axis": axis,
        "offset": offset,
        "exterior_polygons": len(polygons),
        "interior_holes": hole_count,
        "is_solid": (hole_count == 0),
        "svg_file": str(out_path) if out_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Headless visual inspection and cross-section slicer.")
    parser.add_argument("--input", "-i", required=True, help="Input mesh file (.stl, .obj, .ply)")
    parser.add_argument("--output-dir", "-o", default="./cad_inspection", help="Directory to save inspection outputs")
    parser.add_argument("--section-axis", default="Z", help="Cross-section axis (X, Y, or Z)")
    parser.add_argument("--section-offsets", default="", help="Comma-separated offsets in mm (e.g. 2.0,5.0,10.0)")
    parser.add_argument("--json", action="store_true", help="Print JSON report of visual audit")

    args = parser.parse_args()

    if trimesh is None:
        sys.stderr.write("Error: trimesh is required for visual inspection.\n")
        sys.exit(1)

    inp = Path(args.input)
    if not inp.exists():
        sys.stderr.write(f"Error: {inp} does not exist.\n")
        sys.exit(2)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(str(inp), force="mesh")
    bounds = mesh.bounds
    z_min, z_max = float(bounds[0][2]), float(bounds[1][2])

    # Determine slice offsets
    if args.section_offsets:
        offsets = [float(x.strip()) for x in args.section_offsets.split(",") if x.strip()]
    else:
        # Default to 25%, 50%, 75% height
        offsets = [
            z_min + (z_max - z_min) * 0.25,
            z_min + (z_max - z_min) * 0.50,
            z_min + (z_max - z_min) * 0.75,
        ]

    slice_reports = []
    for idx, off in enumerate(offsets):
        svg_file = out_dir / f"section_{args.section_axis}_{off:.2f}mm.svg"
        rep = render_cross_section_svg(mesh, axis=args.section_axis, offset=off, out_path=svg_file)
        slice_reports.append(rep)

    summary = {
        "mesh": str(inp),
        "bounds": bounds.tolist(),
        "dimensions_mm": (bounds[1] - bounds[0]).tolist(),
        "is_watertight": bool(mesh.is_watertight),
        "slice_sections": slice_reports,
        "all_sections_solid": all(s.get("is_solid", False) for s in slice_reports),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"=== Visual CAD Inspection: {inp.name} ===")
        print(f"Dimensions: {summary['dimensions_mm'][0]:.1f} x {summary['dimensions_mm'][1]:.1f} x {summary['dimensions_mm'][2]:.1f} mm")
        for s in slice_reports:
            status = "SOLID" if s.get("is_solid") else f"HOLLOW ({s.get('interior_holes')} holes)"
            print(f"  * Cut {s.get('axis')} = {s.get('offset'):.2f} mm -> [{status}] -> {s.get('svg_file')}")


if __name__ == "__main__":
    main()
