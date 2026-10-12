#!/usr/bin/env python3
"""
audit_printability.py: Headless slicer simulation and printability auditor.
Detects trapped internal walls, hollow cavities, bed contact area, and overhang violations.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

try:
    import trimesh
except ImportError:
    trimesh = None


def audit_mesh_printability(
    mesh: "trimesh.Trimesh",
    layer_height: float = 0.2,
    max_overhang_deg: float = 45.0,
    detect_internal_walls: bool = True,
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
    # Angle with -Z axis: dot(n, [0, 0, -1])
    downward_dot = -normals[:, 2]
    # Overhang angle from horizontal: arcsin(downward_dot)
    overhang_mask = downward_dot > np.sin(np.radians(max_overhang_deg))
    overhang_areas = mesh.area_faces[overhang_mask]
    total_overhang_area = float(np.sum(overhang_areas))

    # 3. Layer-by-layer internal perimeter audit
    internal_cavity_layers = 0
    total_checked_layers = 0
    if detect_internal_walls and total_height > 0.5:
        # Check up to 50 sample layers evenly distributed
        step = max(layer_height, total_height / 50.0)
        sample_zs = np.arange(z_min + layer_height, z_max - layer_height, step)
        total_checked_layers = len(sample_zs)

        for z in sample_zs:
            sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            if sec is not None:
                planar, _ = sec.to_planar()
                for p in planar.polygons_full:
                    if len(p.interiors) > 0:
                        internal_cavity_layers += 1
                        break

    is_solid = (internal_cavity_layers == 0)

    return {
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


def main():
    parser = argparse.ArgumentParser(description="Headless 3D printability and slicer toolpath auditor.")
    parser.add_argument("--input", "-i", required=True, help="Input 3D mesh (.stl, .obj, .3mf)")
    parser.add_argument("--layer-height", type=float, default=0.2, help="Layer slice height in mm (default: 0.2)")
    parser.add_argument("--max-overhang", type=float, default=45.0, help="Max self-supporting overhang deg (default: 45.0)")
    parser.add_argument("--json", action="store_true", help="Output JSON results")

    args = parser.parse_args()

    if trimesh is None:
        sys.stderr.write("Error: trimesh is required for printability audit.\n")
        sys.exit(1)

    inp = Path(args.input)
    if not inp.exists():
        sys.stderr.write(f"Error: {inp} not found.\n")
        sys.exit(2)

    mesh = trimesh.load(str(inp), force="mesh")
    res = audit_mesh_printability(mesh, layer_height=args.layer_height, max_overhang_deg=args.max_overhang)

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== Printability Audit: {inp.name} [{res['printability_verdict']}] ===")
        print(f"  * Watertight / Manifold: {res['is_watertight']}")
        print(f"  * Solid Throughout (No Internal Walls): {res['is_solid_throughout']}")
        print(f"  * Bed Contact Footprint: {res['bed_contact_area_mm2']} mm² (Good Adhesion: {res['good_bed_adhesion']})")
        print(f"  * Overhang Requiring Support: {res['overhang_area_mm2']} mm²")
        if res["layers_with_internal_cavities"] > 0:
            print(f"  ⚠️ Warning: {res['layers_with_internal_cavities']} layers contain internal trapped hollow perimeters!")


if __name__ == "__main__":
    main()
