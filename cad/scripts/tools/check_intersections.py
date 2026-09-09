#!/usr/bin/env python3
"""
Broadphase Bounding Box Intersection Testing Tool.

Constructs a scene, queries objects where user_data has check_overlap=True,
runs broadphase AABB intersection tests between all candidate pairs,
and outputs all intersecting pairs with spatial bounding box coordinates to the console.
"""

from __future__ import annotations
import sys
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Add project roots to path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scenes.gsp03s import GSP03SScene
from utils.object import MeshObject, ObjectGroup


def collect_overlap_candidates(node: MeshObject) -> List[MeshObject]:
    """
    Traverse scene graph and collect objects designated for overlap testing.
    If a node has user_data with check_overlap=True, it is collected as the
    atomic testing unit and its children are not recursively added.
    """
    candidates: List[MeshObject] = []

    def traverse(obj: MeshObject) -> None:
        ud = getattr(obj, "user_data", None)
        if isinstance(ud, dict) and ud.get("check_overlap", False):
            candidates.append(obj)
            return

        if hasattr(obj, "children"):
            for child in obj.children:
                traverse(child)

    traverse(node)
    return candidates


def run_intersection_test(
    scene_name: str = "gsp03s",
    mode: str = "2d",
    tolerance: float = 0.05,
    verbose: bool = False
) -> int:
    """
    Construct scene, collect candidates, run broadphase bounding box test,
    and output results to console. Returns exit code (0 for pass, 1 for collisions).
    """
    print("=" * 65)
    print(f"BROADPHASE BOUNDING BOX INTERSECTION TEST")
    print(f"Scene: {scene_name} | Mode: {mode.upper()} | Clearance Tolerance: {tolerance:.3f} mm")
    print("=" * 65)

    # 1. Construct Scene
    if scene_name.lower() in ("gsp03s", "office"):
        scene = GSP03SScene()
    else:
        try:
            from view import discover_scenes
            factories = discover_scenes()
            if scene_name in factories:
                scene = factories[scene_name]()
            else:
                print(f"[ERROR] Scene '{scene_name}' not found. Available scenes: {list(factories.keys())}")
                return 1
        except Exception as e:
            print(f"[ERROR] Failed to discover/load scene '{scene_name}': {e}")
            return 1

    model = scene.get_model()
    scene_min, scene_max, scene_size = model.bounding_box
    print(f"[SCENE] Face count: {model.face_count:,} | Direct children: {len(model.children)}")
    print(f"[SCENE] Dimensions: {scene_size[0]:.1f} x {scene_size[1]:.1f} x {scene_size[2]:.1f} mm")
    print(f"[SCENE] Bounding Box: Min={scene_min.round(1).tolist()} Max={scene_max.round(1).tolist()}")

    # 2. Collect Accounted Objects
    candidates = collect_overlap_candidates(model)
    print(f"\n[BROADPHASE] Accounted Objects with check_overlap=True: {len(candidates)}")

    if verbose:
        print("\n--- Accounted Objects List ---")
        for idx, obj in enumerate(candidates, 1):
            ud = getattr(obj, "user_data", {}) or {}
            obj_name = ud.get("name", getattr(obj, "name", "Unnamed"))
            cat = ud.get("category", "generic")
            bmin, bmax, bsize = obj.bounding_box
            print(f"  {idx:3d}. [{cat:16s}] '{obj_name}' ({bsize[0]:.1f}x{bsize[1]:.1f}x{bsize[2]:.1f} mm)")

    # 3. Pairwise Broadphase AABB Collision Test
    num_candidates = len(candidates)
    num_pairs = num_candidates * (num_candidates - 1) // 2
    print(f"[BROADPHASE] Testing {num_pairs:,} unique object pairs for bounding box intersection...\n")

    collisions: List[Dict[str, Any]] = []

    for i in range(num_candidates):
        obj_a = candidates[i]
        ud_a = getattr(obj_a, "user_data", {}) or {}
        name_a = ud_a.get("name", getattr(obj_a, "name", f"Object_{i}"))
        cat_a = ud_a.get("category", "generic")
        min_a, max_a, size_a = obj_a.bounding_box

        for j in range(i + 1, num_candidates):
            obj_b = candidates[j]
            ud_b = getattr(obj_b, "user_data", {}) or {}
            name_b = ud_b.get("name", getattr(obj_b, "name", f"Object_{j}"))
            cat_b = ud_b.get("category", "generic")
            min_b, max_b, size_b = obj_b.bounding_box

            # Overlap along each Cartesian axis
            ox = min(max_a[0], max_b[0]) - max(min_a[0], min_b[0])
            oy = min(max_a[1], max_b[1]) - max(min_a[1], min_b[1])
            oz = min(max_a[2], max_b[2]) - max(min_a[2], min_b[2])

            is_colliding = False
            if mode == "2d":
                if ox > tolerance and oy > tolerance:
                    is_colliding = True
            else: # 3d
                if ox > tolerance and oy > tolerance and oz > tolerance:
                    is_colliding = True

            if is_colliding:
                collisions.append({
                    "obj_a": {"name": name_a, "category": cat_a, "min": min_a, "max": max_a, "size": size_a},
                    "obj_b": {"name": name_b, "category": cat_b, "min": min_b, "max": max_b, "size": size_b},
                    "overlap": (ox, oy, oz),
                    "area_2d": ox * oy,
                    "vol_3d": ox * oy * oz if oz > 0 else 0.0
                })

    # 4. Output Results
    if collisions:
        print(f"[FAILURE] Detected {len(collisions)} intersecting object pair(s):")
        print("-" * 65)
        for idx, col in enumerate(collisions, 1):
            oa = col["obj_a"]
            ob = col["obj_b"]
            ox, oy, oz = col["overlap"]
            print(f"[COLLISION #{idx}]")
            print(f"  Object A: '{oa['name']}' ({oa['category']})")
            print(f"    Min: [{oa['min'][0]:.2f}, {oa['min'][1]:.2f}, {oa['min'][2]:.2f}]")
            print(f"    Max: [{oa['max'][0]:.2f}, {oa['max'][1]:.2f}, {oa['max'][2]:.2f}]")
            print(f"  Object B: '{ob['name']}' ({ob['category']})")
            print(f"    Min: [{ob['min'][0]:.2f}, {ob['min'][1]:.2f}, {ob['min'][2]:.2f}]")
            print(f"    Max: [{ob['max'][0]:.2f}, {ob['max'][1]:.2f}, {ob['max'][2]:.2f}]")
            print(f"  Penetration: dx={ox:.3f} mm, dy={oy:.3f} mm, dz={oz:.3f} mm")
            print(f"  Footprint Overlap Area: {col['area_2d']:.2f} mm^2")
            print("-" * 65)
        print(f"\nRESULT: FAILED ({len(collisions)} collisions found)")
        return 1
    else:
        print("=" * 65)
        print(f"[SUCCESS] 0 intersecting pairs detected across {len(candidates)} accounted objects.")
        print(f"All broadphase bounding box intersection tests PASSED (Tolerance: {tolerance:.3f} mm).")
        print("=" * 65)
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construct scene and test for broadphase bounding box intersections."
    )
    parser.add_argument(
        "--scene", "-s",
        type=str,
        default="gsp03s",
        help="Scene name to construct and test (default: gsp03s)"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["2d", "3d"],
        default="2d",
        help="Collision mode: '2d' tests X/Y footprint overlap; '3d' tests X/Y/Z volume overlap (default: 2d)"
    )
    parser.add_argument(
        "--tolerance", "-t",
        type=float,
        default=0.05,
        help="Clearance tolerance in mm to ignore touching faces (default: 0.05 mm)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print list of all accounted objects and their bounding boxes"
    )

    args = parser.parse_args()
    code = run_intersection_test(
        scene_name=args.scene,
        mode=args.mode,
        tolerance=args.tolerance,
        verbose=args.verbose
    )
    sys.exit(code)


if __name__ == "__main__":
    main()

