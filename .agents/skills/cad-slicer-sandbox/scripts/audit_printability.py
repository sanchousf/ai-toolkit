#!/usr/bin/env python3
"""
audit_printability.py: Headless slicer simulation and printability auditor.
Detects trapped internal walls, hollow cavities, bed contact area, overhang violations,
and exports cross-section slice contours to SVG for blackbox CAD inspection.
Operates completely without rtree dependencies using Shapely containment analysis.
"""

from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

try:
    import trimesh
    from shapely.geometry import Polygon
except ImportError:
    trimesh = None


def resolve_layer_solid_polygons(polys: list["Polygon"]) -> list["Polygon"]:
    """
    Given closed 2D polygon boundaries from a mesh slice, determine containment hierarchy
    to construct true solid polygons with interior holes (without requiring rtree).
    """
    if polys is None or len(polys) == 0:
        return []
    if len(polys) == 1:
        return [polys[0]]

    # Sort descending by area
    sorted_polys = sorted(polys, key=lambda p: p.area, reverse=True)
    parents = [None] * len(sorted_polys)

    for i, p_child in enumerate(sorted_polys):
        rep_pt = p_child.representative_point()
        # Find smallest enclosing polygon
        for j in range(i - 1, -1, -1):
            if sorted_polys[j].contains(rep_pt):
                parents[i] = j
                break

    # Calculate depth for each polygon
    depths = [0] * len(sorted_polys)
    for i in range(len(sorted_polys)):
        p = parents[i]
        d = 0
        while p is not None:
            d += 1
            p = parents[p]
        depths[i] = d

    # Even depth = Solid outer boundaries, Odd depth = Holes in their immediate parent
    solid_polys = []
    for i, p in enumerate(sorted_polys):
        if depths[i] % 2 == 0:
            # Gather all immediate children (depth == depths[i] + 1)
            hole_rings = [
                sorted_polys[child_idx].exterior.coords
                for child_idx in range(len(sorted_polys))
                if parents[child_idx] == i
            ]
            solid_polys.append(Polygon(p.exterior.coords, hole_rings))

    return solid_polys


def audit_mesh_printability(
    mesh: "trimesh.Trimesh",
    layer_height: float = 0.2,
    max_overhang_deg: float = 45.0,
    detect_internal_walls: bool = True,
    scan_z_min: float | None = None,
    scan_z_max: float | None = None,
    slice_z: float | None = None,
    export_svg: str | None = None,
) -> dict:
    bounds = mesh.bounds
    z_min, z_max = float(bounds[0][2]), float(bounds[1][2])
    total_height = z_max - z_min

    # 1. Base Bed Contact Footprint
    bed_z = z_min + 0.05
    bed_section = mesh.section(plane_origin=[0, 0, bed_z], plane_normal=[0, 0, 1])
    bed_area = 0.0
    if bed_section is not None:
        planar, _ = bed_section.to_planar()
        bed_area = float(planar.area)

    # 2. Overhang Analysis
    normals = mesh.face_normals
    downward_dot = -normals[:, 2]
    overhang_mask = downward_dot > np.sin(np.radians(max_overhang_deg))
    overhang_areas = mesh.area_faces[overhang_mask]
    total_overhang_area = float(np.sum(overhang_areas))

    # 3. Layer-by-layer internal perimeter audit
    internal_cavity_layers = 0
    total_checked_layers = 0
    layer_details = []

    check_z_min = z_min + layer_height if scan_z_min is None else scan_z_min
    check_z_max = z_max - layer_height if scan_z_max is None else scan_z_max

    if detect_internal_walls and (check_z_max - check_z_min) > 0.1:
        step = max(layer_height, (check_z_max - check_z_min) / 50.0)
        sample_zs = np.arange(check_z_min, check_z_max, step)
        total_checked_layers = len(sample_zs)

        for z in sample_zs:
            sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            if sec is not None:
                planar, _ = sec.to_planar()
                closed = planar.polygons_closed
                solids = resolve_layer_solid_polygons(closed)
                holes_in_layer = sum(len(p.interiors) for p in solids)
                if holes_in_layer > 0:
                    internal_cavity_layers += 1
                    layer_details.append({
                        "z_mm": round(float(z), 3),
                        "interior_holes": holes_in_layer,
                        "polygons": len(solids),
                    })

    # 4. Specific slice inspection & SVG export if requested
    slice_info = None
    if slice_z is not None:
        sec = mesh.section(plane_origin=[0, 0, slice_z], plane_normal=[0, 0, 1])
        if sec is not None:
            planar, _ = sec.to_planar()
            closed = planar.polygons_closed
            solids = resolve_layer_solid_polygons(closed)
            total_holes = sum(len(p.interiors) for p in solids)
            slice_info = {
                "z_mm": round(slice_z, 3),
                "exterior_loops": len(solids),
                "interior_hole_loops": total_holes,
                "is_solid_at_level": (total_holes == 0),
                "total_area_mm2": round(float(planar.area), 2),
            }
            if export_svg:
                svg_data = planar.to_svg()
                Path(export_svg).write_text(svg_data, encoding="utf-8")
                slice_info["svg_exported"] = export_svg

    is_solid = (internal_cavity_layers == 0)

    report = {
        "is_watertight": bool(mesh.is_watertight),
        "total_height_mm": round(total_height, 2),
        "bed_contact_area_mm2": round(bed_area, 2),
        "good_bed_adhesion": bool(bed_area > 25.0),
        "overhang_area_mm2": round(total_overhang_area, 2),
        "layers_audited": total_checked_layers,
        "layers_with_internal_cavities": internal_cavity_layers,
        "is_solid_throughout": is_solid,
        "printability_verdict": "READY" if (mesh.is_watertight and is_solid and bed_area > 25.0) else "NEEDS_FIX",
    }
    if layer_details:
        report["sample_leaking_layers"] = layer_details[:10]
    if slice_info:
        report["target_slice"] = slice_info

    return report


def main():
    parser = argparse.ArgumentParser(description="Headless 3D printability and slicer toolpath auditor.")
    parser.add_argument("input_pos", nargs="?", default=None, help="Input 3D mesh (.stl, .obj, .3mf)")
    parser.add_argument("--input", "-i", default=None, help="Input 3D mesh (.stl, .obj, .3mf)")
    parser.add_argument("--layer-height", type=float, default=0.2, help="Layer slice height in mm (default: 0.2)")
    parser.add_argument("--max-overhang", type=float, default=45.0, help="Max self-supporting overhang deg (default: 45.0)")
    parser.add_argument("--scan-z-min", type=float, default=None, help="Lower Z bound in mm for layer cavity scanning")
    parser.add_argument("--scan-z-max", type=float, default=None, help="Upper Z bound in mm for layer cavity scanning")
    parser.add_argument("--slice-z", type=float, default=None, help="Specific Z level in mm to inspect cross-section")
    parser.add_argument("--export-svg", type=str, default=None, help="Path to export cross-section slice as SVG")
    parser.add_argument("--json", action="store_true", help="Output JSON results")

    args = parser.parse_args()

    input_file = args.input or args.input_pos
    if not input_file:
        parser.error("Input mesh file must be specified (either as positional argument or with --input/-i).")

    if trimesh is None:
        sys.stderr.write("Error: trimesh is required for printability audit.\n")
        sys.exit(1)

    inp = Path(input_file)
    if not inp.exists():
        sys.stderr.write(f"Error: {inp} not found.\n")
        sys.exit(2)

    mesh = trimesh.load(str(inp), force="mesh")
    res = audit_mesh_printability(
        mesh,
        layer_height=args.layer_height,
        max_overhang_deg=args.max_overhang,
        scan_z_min=args.scan_z_min,
        scan_z_max=args.scan_z_max,
        slice_z=args.slice_z,
        export_svg=args.export_svg,
    )

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== Printability Audit: {inp.name} [{res['printability_verdict']}] ===")
        print(f"  * Watertight / Manifold: {res['is_watertight']}")
        print(f"  * Solid Throughout (No Internal Walls): {res['is_solid_throughout']}")
        print(f"  * Bed Contact Footprint: {res['bed_contact_area_mm2']} mm² (Good Adhesion: {res['good_bed_adhesion']})")
        print(f"  * Overhang Requiring Support: {res['overhang_area_mm2']} mm²")
        if res["layers_with_internal_cavities"] > 0:
            print(f"  [WARNING] {res['layers_with_internal_cavities']} layers contain internal trapped hollow perimeters!")
        if "target_slice" in res:
            ts = res["target_slice"]
            print(f"  * Target Slice Z={ts['z_mm']} mm: {ts['exterior_loops']} loops, {ts['interior_hole_loops']} holes (Solid: {ts['is_solid_at_level']})")
            if "svg_exported" in ts:
                print(f"    Exported SVG: {ts['svg_exported']}")


if __name__ == "__main__":
    main()
