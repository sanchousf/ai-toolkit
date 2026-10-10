#!/usr/bin/env python3
"""
repair_mesh.py: Sidecar utility for repairing meshes, pruning floating debris,
buffering mating surfaces, and extracting cavity plugs outside of closed-source CAD engines.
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


def prune_debris(mesh: "trimesh.Trimesh", min_volume_mm3: float = 1.0, min_ratio: float = 0.001) -> "trimesh.Trimesh":
    """Decompose mesh into disconnected shells and discard floating slivers/debris."""
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        return mesh

    vols = []
    for c in components:
        try:
            vols.append(float(abs(c.volume)) if c.is_watertight else 0.0)
        except Exception:
            vols.append(0.0)

    max_v = max(vols) if vols else 0.0
    thresh = max(min_volume_mm3, max_v * min_ratio)

    keep = []
    discarded = 0
    for c, v in zip(components, vols):
        if v >= thresh:
            keep.append(c)
        else:
            discarded += 1

    if not keep:
        keep = [components[int(np.argmax(vols))]]

    print(f"[mesh-surgery] Kept {len(keep)} shells; discarded {discarded} floating sliver components.")
    return trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]


def micro_buffer(mesh: "trimesh.Trimesh", offset_mm: float = 0.05) -> "trimesh.Trimesh":
    """Dilate vertices outward along vertex normals to ensure penetrating CSG booleans."""
    m = mesh.copy()
    m.vertices += m.vertex_normals * float(offset_mm)
    return m


def main():
    parser = argparse.ArgumentParser(description="Standalone sidecar mesh surgery and repair utility.")
    parser.add_argument("--input", "-i", required=True, help="Input mesh file path (.stl, .obj, .ply, .3mf)")
    parser.add_argument("--output", "-o", help="Output repaired mesh file path")
    parser.add_argument("--prune-debris", action="store_true", help="Remove detached floating debris & slivers")
    parser.add_argument("--min-volume", type=float, default=1.0, help="Minimum component volume to keep in mm³ (default: 1.0)")
    parser.add_argument("--buffer", type=float, default=0.0, help="Micro-offset along normals in mm to avoid coincident seams")
    parser.add_argument("--json", action="store_true", help="Print machine-readable diagnostic JSON")

    args = parser.parse_args()

    if trimesh is None:
        sys.stderr.write("Error: trimesh is required. Install via `pip install trimesh scipy`.\n")
        sys.exit(1)

    inp = Path(args.input)
    if not inp.exists():
        sys.stderr.write(f"Error: input file {inp} not found.\n")
        sys.exit(2)

    mesh = trimesh.load(str(inp), force="mesh")
    initial_shells = len(mesh.split(only_watertight=False))
    initial_watertight = bool(mesh.is_watertight)

    if args.prune_debris:
        mesh = prune_debris(mesh, min_volume_mm3=args.min_volume)

    if abs(args.buffer) > 1e-5:
        mesh = micro_buffer(mesh, offset_mm=args.buffer)

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_p))
        print(f"[mesh-surgery] Repaired mesh saved to {out_p}")

    telemetry = {
        "input": str(inp),
        "output": str(args.output) if args.output else None,
        "initial_shells": initial_shells,
        "final_shells": len(mesh.split(only_watertight=False)),
        "is_watertight": bool(mesh.is_watertight),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
    }

    if args.json:
        print(json.dumps(telemetry, indent=2))


if __name__ == "__main__":
    main()
