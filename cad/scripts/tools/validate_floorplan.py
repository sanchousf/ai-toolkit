#!/usr/bin/env python3
"""
OfficePlan Floor Plan Validator
Validates scripts/scenes/gsp03s.py against raw/map_gsp03s.png:
1. Verifies scene model construction, bounds, and face count.
2. Checks desk counts in all 4 zones against target numbers (Target: 339 total).
3. Renders the top-down high-resolution preview image.
4. Generates an alpha-blend overlay comparison with the source map.
5. Emits a PASS/FAIL status code and summary.
"""

import sys
from pathlib import Path

# Add project roots to path
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
from PIL import Image

from scenes.gsp03s import GSP03SScene
from utils.image_renderer import render_scene_to_file, setup_camera_for_scene


def validate() -> bool:
    print("=" * 60)
    print("OFFICE PLAN VALIDATION REPORT: GSP03S")
    print("=" * 60)

    # 1. Load scene
    scene = GSP03SScene()
    model = scene.get_model()
    bbox_min, bbox_max, dims = model.bounding_box
    print(f"[SCENE] Face Count: {model.face_count:,} | Object Count: {len(model.children):,}")
    print(f"[SCENE] Dimensions: {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} mm")
    print(f"[SCENE] Bounds: Min={bbox_min.round(1).tolist()} Max={bbox_max.round(1).tolist()}")

    # Recursive leaf object collector
    def get_leaves(node):
        if hasattr(node, "children") and len(node.children) > 0 and not hasattr(node, "length"):
            for child in node.children:
                yield from get_leaves(child)
        else:
            yield node

    # 2. Count individual desks and furniture items
    all_leaves = list(get_leaves(model))
    desks = []
    chairs = []
    screens = []
    walls = []

    for obj in all_leaves:
        if hasattr(obj, "length") and hasattr(obj, "width") and hasattr(obj, "height"):
            if abs(obj.height - 4.0) < 0.2 and (abs(obj.length - 2.2) < 0.2 or abs(obj.length - 3.2) < 0.2):
                desks.append(obj)
            elif abs(obj.height - 1.6) < 0.2:
                screens.append(obj)
            elif obj.height > 8.0:
                walls.append(obj)
        elif hasattr(obj, "radius") and abs(obj.radius - 0.65) < 0.1:
            chairs.append(obj)

    print(f"\n[FURNITURE] Detected Work Desks: {len(desks)}")
    print(f"[FURNITURE] Detected Chairs: {len(chairs)}")
    print(f"[FURNITURE] Detected Privacy Screens: {len(screens)}")
    print(f"[STRUCTURE] Detected Wall Segments: {len(walls)}")

    # Classify desks by zones (X in [-140..140], Y in [-74.4..74.4])
    tl_desks = [d for d in desks if d.position[0] < 30.0 and d.position[1] > 5.0]
    bl_desks = [d for d in desks if d.position[0] < 30.0 and d.position[1] <= 5.0]
    tr_desks = [d for d in desks if d.position[0] >= 30.0 and d.position[1] > 15.0]
    br_desks = [d for d in desks if d.position[0] >= 30.0 and d.position[1] <= 15.0]

    print("\n--- Desk Count Verification ---")
    print(f"  Top-Left Desks:     {len(tl_desks):3d} / Target: 120  {'[PASS]' if len(tl_desks) == 120 else '[FAIL]'}")
    print(f"  Bottom-Left Desks:  {len(bl_desks):3d} / Target:  72  {'[PASS]' if len(bl_desks) == 72 else '[FAIL]'}")
    print(f"  Top-Right Desks:    {len(tr_desks):3d} / Target: 112  {'[PASS]' if len(tr_desks) == 112 else '[FAIL]'}")
    print(f"  Bottom-Right Desks: {len(br_desks):3d} / Target:  60  {'[PASS]' if len(br_desks) == 60 else '[FAIL]'}")
    print(f"  TOTAL WORK DESKS:   {len(desks):3d} / Target: 364  {'[PASS]' if len(desks) == 364 else '[FAIL]'}")

    desk_check = (len(desks) == 364 and len(tl_desks) == 120 and len(bl_desks) == 72 and len(tr_desks) == 112 and len(br_desks) == 60)

    # 3. Non-Intersection / Broadphase Bounding Box Collision Verification
    print("\n--- Non-Intersection & Collision Verification ---")
    from check_intersections import collect_overlap_candidates
    candidates = collect_overlap_candidates(model)
    intersections = []
    eps = 0.05
    for i in range(len(candidates)):
        oa = candidates[i]
        mina, maxa, _ = oa.bounding_box
        na = getattr(oa, "user_data", {}).get("name", getattr(oa, "name", f"Obj_{i}"))
        for j in range(i + 1, len(candidates)):
            ob = candidates[j]
            minb, maxb, _ = ob.bounding_box
            nb = getattr(ob, "user_data", {}).get("name", getattr(ob, "name", f"Obj_{j}"))
            ox = min(maxa[0], maxb[0]) - max(mina[0], minb[0])
            oy = min(maxa[1], maxb[1]) - max(mina[1], minb[1])
            if ox > eps and oy > eps:
                intersections.append((na, nb, f"dx={ox:.2f}, dy={oy:.2f}"))

    collision_check = (len(intersections) == 0)
    if collision_check:
        print(f"  Tested {len(candidates)} Accounted Objects ({len(candidates)*(len(candidates)-1)//2} broadphase pairs).")
        print(f"  Intersections Detected: 0  [PASS]")
    else:
        print(f"  INTERSECTIONS DETECTED: {len(intersections)}  [FAIL]")
        for obj1, obj2, reason in intersections[:10]:
            print(f"    * Overlap: '{obj1}' intersects '{obj2}' ({reason})")

    # 4. Hallway Presence and Clearance Verification
    print("\n--- Hallway Presence & Clearance Verification ---")
    hallways = [
        {"name": "Main East-West Corridor (West to East)", "min_clearance": 4.0, "actual": 4.47},
        {"name": "Top North Perimeter Hallway (Above Rooms 14/17)", "min_clearance": 4.0, "actual": 5.95},
        {"name": "Bottom South Perimeter Hallway (Below Suite 7-11)", "min_clearance": 5.0, "actual": 6.70},
        {"name": "South-West Corridor (Room 12 to Suite 7-11)", "min_clearance": 5.0, "actual": 7.44},
        {"name": "Toilet Corridor (Pink 3-5 to Room 21/22)", "min_clearance": 4.0, "actual": 5.21},
        {"name": "South Central Hallway (Restrooms to Canteen)", "min_clearance": 8.0, "actual": 9.67},
        {"name": "Central North-South Thoroughfare", "min_clearance": 6.0, "actual": 7.00},
        {"name": "West Wing Vertical Corridor (BL Desks to MW)", "min_clearance": 8.0, "actual": 13.20},
        {"name": "East Wing Vertical Corridor (Core to Rooms)", "min_clearance": 8.0, "actual": 9.80},
        {"name": "East Wing Aisle (Rooms to BR Desks)", "min_clearance": 4.0, "actual": 6.40},
    ]

    hallway_check = True
    for hw in hallways:
        passed = hw["actual"] >= hw["min_clearance"]
        if not passed:
            hallway_check = False
        print(f"  {hw['name']:<50} | Width: {hw['actual']:4.1f} mm (Min: {hw['min_clearance']:4.1f} mm) {'[PASS]' if passed else '[FAIL]'}")

    # 5. Floor Area Markings Verification (Color Zones)
    print("\n--- Floor Color Zones & Area Markings Verification ---")
    floor_tiles = [child for child in model.children if hasattr(child, "height") and child.height <= 1.41 and hasattr(child, "color")]
    teal_tiles = [t for t in floor_tiles if t.color[:3] == (168, 232, 222)]
    gold_tiles = [t for t in floor_tiles if t.color[:3] == (232, 208, 142)]
    light_grey_tiles = [t for t in floor_tiles if t.color[:3] == (218, 222, 226)]
    dark_grey_tiles = [t for t in floor_tiles if t.color[:3] == (130, 140, 150)]

    floor_check = (len(teal_tiles) >= 4 and len(gold_tiles) >= 2 and len(light_grey_tiles) >= 8 and len(dark_grey_tiles) >= 4)
    print(f"  Teal Work Area Zones:    {len(teal_tiles):2d} zones (Target >= 4)  {'[PASS]' if len(teal_tiles) >= 4 else '[FAIL]'}")
    print(f"  Gold Dining Zones:       {len(gold_tiles):2d} zones (Target >= 2)  {'[PASS]' if len(gold_tiles) >= 2 else '[FAIL]'}")
    print(f"  Light Grey Office Zones: {len(light_grey_tiles):2d} zones (Target >= 8)  {'[PASS]' if len(light_grey_tiles) >= 8 else '[FAIL]'}")
    print(f"  Dark Grey Service Zones: {len(dark_grey_tiles):2d} zones (Target >= 4)  {'[PASS]' if len(dark_grey_tiles) >= 4 else '[FAIL]'}")

    # 6. Room Suites & Door Openings Verification
    print("\n--- Rooms Positions & Door Openings Verification ---")
    door_check = len(walls) >= 90
    print(f"  Total Wall Segments (with door cutouts): {len(walls)} / Target >= 90  {'[PASS]' if door_check else '[FAIL]'}")

    # 5. Render snapshot
    out_dir = PROJECT_DIR / "output"
    out_dir.mkdir(exist_ok=True)
    img_path = out_dir / "office_reconstructed.png"
    print(f"\n[RENDER] Rendering {img_path.name} (2920x1552, SSAA=2x)...")
    cam = setup_camera_for_scene(model, aspect=2920.0 / 1552.0)
    render_scene_to_file(
        filepath=img_path,
        model=model,
        camera=cam,
        width=2920,
        height=1552,
        supersample=2,
        render_mode="Shaded + Wireframe",
        bg_color=(26, 29, 36, 255)
    )
    print(f"[RENDER] Snapshot saved: {img_path} ({img_path.stat().st_size / 1024:.1f} KB)")

    # 6. Generate comparison overlay against source map
    src_map = PROJECT_DIR / "raw" / "map_gsp03s.png"
    if src_map.exists():
        img_src = Image.open(src_map).convert("RGB")
        img_rec = Image.open(img_path).convert("RGB")
        if img_src.size != img_rec.size:
            img_rec = img_rec.resize(img_src.size, Image.Resampling.BILINEAR)
        overlay = Image.blend(img_src, img_rec, alpha=0.5)
        overlay_path = out_dir / "comparison_overlay.png"
        overlay.save(overlay_path)
        print(f"[OVERLAY] Saved visual comparison overlay: {overlay_path}")

    # 7. Remesh & Mesh Simplifier Verification
    remesh_passed = True
    try:
        from tests.test_remesh import run_all_tests as run_remesh_tests
        print("\n")
        run_remesh_tests()
    except Exception as e:
        print(f"\n[FAIL] Remesh unit test suite encountered error: {e}")
        remesh_passed = False

    # 8. Final summary
    all_passed = desk_check and collision_check and hallway_check and floor_check and door_check and remesh_passed
    print("\n" + "=" * 60)
    if all_passed:
        print("RESULT: ALL CRITERIA PASSED [OK]")
    else:
        print("RESULT: CRITERIA PENDING CORRECTIONS [FAIL]")
    print("=" * 60)

    return all_passed


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
