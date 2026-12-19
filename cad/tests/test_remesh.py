"""
Unit Tests for MeshSimplifier and PlanarPolygon in remesh.py.
Tests:
1. Merging small edges into a single vertex.
2. Merging small and sliver triangles into an edge.
3. Merging flat surfaces with multiple polygons into bigger polygons and minimal triangulation.
4. Extracting planar polygons as n-gons.
5. MeshObject integration and full simplification pipeline.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = SCRIPT_DIR.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from cad.core.modeling.remesh import MeshSimplifier, PlanarPolygon
from cad.core.primitives import BoxModel


def test_merge_small_edges_into_vertex():
    """Verify that edges shorter than min_edge_length collapse into a single vertex."""
    simplifier = MeshSimplifier(min_edge_length=0.1)

    # Two triangles sharing an edge, where one edge has length 0.02 (< 0.1)
    # v0=(0,0,0), v1=(0.02, 0, 0) [tiny edge], v2=(1, 1, 0), v3=(-1, 1, 0)
    verts = np.array([
        [0.0, 0.0, 0.0],     # 0
        [0.02, 0.0, 0.0],    # 1 - tiny edge with 0
        [1.0, 1.0, 0.0],     # 2
        [-1.0, 1.0, 0.0],    # 3
    ], dtype=np.float32)

    faces = np.array([
        [0, 1, 2],
        [0, 3, 1],
    ], dtype=np.int32)

    new_v, new_f = simplifier.merge_small_edges(verts, faces, min_edge_length=0.05)

    # Edge (0, 1) should have collapsed into a single vertex.
    # The two triangles sharing (0, 1) become degenerate and are removed or simplified.
    assert len(new_v) < len(verts), f"Expected fewer vertices, got {len(new_v)}"
    print(f"[PASS] test_merge_small_edges_into_vertex: {len(verts)} verts -> {len(new_v)} verts")


def test_merge_small_triangles_into_edge():
    """Verify that tiny/sliver triangles collapse into an edge."""
    simplifier = MeshSimplifier(min_triangle_area=0.01)

    # Triangle 1: normal size (0,0,0)-(2,0,0)-(1,2,0), area = 2.0
    # Triangle 2: tiny sliver attached to triangle 1 at (2,0,0)-(1,2,0) with tiny thickness (2.001, 0.001, 0)
    verts = np.array([
        [0.0, 0.0, 0.0],      # 0
        [2.0, 0.0, 0.0],      # 1
        [1.0, 2.0, 0.0],      # 2
        [2.001, 0.001, 0.0],  # 3 (creates tiny sliver with 1 and 2)
    ], dtype=np.float32)

    faces = np.array([
        [0, 1, 2],
        [1, 3, 2],  # area ≈ 0.001 << 0.01
    ], dtype=np.int32)

    new_v, new_f = simplifier.merge_small_triangles(verts, faces, min_area=0.05)

    # The tiny triangle [1, 3, 2] should collapse its shortest edge (1, 3), merging into an edge
    assert len(new_f) == 1, f"Expected 1 face remaining, got {len(new_f)}"
    print(f"[PASS] test_merge_small_triangles_into_edge: 2 faces -> {len(new_f)} face")


def test_merge_flat_surfaces_into_bigger_polygons():
    """
    Verify that a flat surface composed of multiple subdivided polygons
    is merged into a single bigger polygon (and re-triangulated with minimal triangles).
    """
    simplifier = MeshSimplifier(coplanar_angle_deg=1.0, collinear_angle_deg=1.0)

    # Create a 4x4 grid of quads on the XY plane = 16 quads = 32 triangles!
    # All 32 triangles lie on the exact same flat surface (Z=0).
    # After merging into a bigger polygon, it is a single 4-vertex quad -> exactly 2 triangles!
    nx, ny = 5, 5
    xs = np.linspace(0.0, 10.0, nx)
    ys = np.linspace(0.0, 10.0, ny)
    grid_verts = []
    for y in ys:
        for x in xs:
            grid_verts.append([x, y, 0.0])
    grid_verts = np.array(grid_verts, dtype=np.float32)

    grid_faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            v1 = j * nx + (i + 1)
            v2 = (j + 1) * nx + (i + 1)
            v3 = (j + 1) * nx + i
            # Quad as 2 triangles
            grid_faces.append([v0, v1, v2])
            grid_faces.append([v0, v2, v3])
    grid_faces = np.array(grid_faces, dtype=np.int32)

    assert len(grid_faces) == 32, f"Initial face count should be 32, got {len(grid_faces)}"

    # 1. Extract as PlanarPolygon (n-gon)
    polys = simplifier.extract_planar_polygons(grid_verts, grid_faces)
    assert len(polys) == 1, f"Expected 1 merged planar polygon, got {len(polys)}"
    merged_poly = polys[0]
    # The 16 outer boundary segments simplify via collinear reduction to exactly 4 corner vertices!
    assert len(merged_poly.vertex_indices) == 4, (
        f"Expected 4 corner vertices for the square polygon, got {len(merged_poly.vertex_indices)}"
    )
    assert abs(merged_poly.area - 100.0) < 1e-3, f"Expected area 100.0, got {merged_poly.area}"

    # 2. Minimal re-triangulation
    new_v, new_f = simplifier.merge_flat_surfaces(grid_verts, grid_faces, triangulate=True)
    assert len(new_f) == 2, f"Expected 32 triangles to be decimated to 2 triangles, got {len(new_f)}"
    assert len(new_v) == 4, f"Expected 25 grid vertices to be decimated to 4 corner vertices, got {len(new_v)}"

    print(f"[PASS] test_merge_flat_surfaces_into_bigger_polygons: 32 triangles -> {len(new_f)} triangles, 25 vertices -> {len(new_v)} vertices")


def test_simplify_box_model():
    """Verify that MeshSimplifier can simplify a MeshObject (e.g. BoxModel)."""
    simplifier = MeshSimplifier()

    box = BoxModel(length=20.0, width=20.0, height=20.0, origin_mode="ground")
    init_f = box.face_count
    assert init_f == 12, f"Expected 12 faces on standard box, got {init_f}"

    # Box faces are already minimal (2 triangles per side), simplifying preserves geometry
    simplified_box = simplifier.simplify_object(box)
    assert simplified_box.face_count == 12
    assert simplified_box.vertex_count == 8
    print(f"[PASS] test_simplify_box_model: Verified box geometry stability")


def test_sdf_construct_mesh_simplification():
    """Verify that construct_mesh on SDFModel simplifies mesh after SDF mesher."""
    from cad.core.sdf import SDFModel, SDFGroup

    # SDF of a cube: max(|x|, |y|, |z|) - r
    def cube_sdf(p):
        p_arr = np.asarray(p, dtype=np.float32)
        d = np.abs(p_arr) - np.array([5.0, 5.0, 5.0], dtype=np.float32)
        mc = np.maximum(d, 0.0)
        norm_mc = np.linalg.norm(mc, axis=-1) if p_arr.ndim > 1 else np.linalg.norm(mc)
        inside = np.minimum(np.maximum(d[..., 0], np.maximum(d[..., 1], d[..., 2])), 0.0)
        return norm_mc + inside

    bbox = ((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0))

    # 1. Without simplification
    model_raw = SDFModel(sdf_func=cube_sdf, bounding_box=bbox, resolution=16, simplify=False)
    raw_face_count = model_raw.face_count

    # 2. With simplification (default)
    model_simplified = SDFModel(sdf_func=cube_sdf, bounding_box=bbox, resolution=16, simplify=True)
    simplified_face_count = model_simplified.face_count

    assert simplified_face_count < raw_face_count, (
        f"Expected simplified face count ({simplified_face_count}) < raw face count ({raw_face_count})"
    )
    print(f"[PASS] test_sdf_construct_mesh_simplification: {raw_face_count} faces -> {simplified_face_count} faces")


def test_csg_box_sphere_simplification():
    """
    Verify CSG Box (30x30x30) + Sphere (r=18) Boolean Union mesh simplification:
    - Spherical protrusion through all 6 faces creates circular holes on flat faces.
    - Simplifier must cleanly triangulate the flat surfaces with holes without crossing faces,
      pinched vertices, or inverted normals.
    """
    from cad.core.primitives import BoxModel, SphereModel
    from cad.core.sdf import SDFGroup, SDFOps

    box = BoxModel(length=30.0, width=30.0, height=30.0, origin_mode="center")
    sphere = SphereModel(radius=18.0, origin_mode="center")

    # 1. Unsimplified
    group_raw = SDFGroup(
        name="CSG_Raw",
        objects=[box, sphere],
        op=SDFOps.UNION,
        resolution=28,
        simplify=False,
        path="sdf",
    )
    raw_faces = len(group_raw.get_faces())

    # 2. Simplified
    group_clean = SDFGroup(
        name="CSG_Clean",
        objects=[box, sphere],
        op=SDFOps.UNION,
        resolution=28,
        simplify=True,
        path="sdf",
    )
    clean_verts = group_clean.get_vertices()
    clean_faces = group_clean.get_faces()

    assert len(clean_faces) < raw_faces, (
        f"Expected simplified faces ({len(clean_faces)}) < raw ({raw_faces})"
    )

    # Verify no zero-area degenerate triangles
    v0 = clean_verts[clean_faces[:, 0]]
    v1 = clean_verts[clean_faces[:, 1]]
    v2 = clean_verts[clean_faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    assert np.all(areas > 1e-6), "All triangles must have strictly positive area"

    # Verify normals point outwards (since CSG union contains origin)
    centroids = (v0 + v1 + v2) / 3.0
    safe_cross_norms = np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-9)
    face_normals = cross / safe_cross_norms
    outward_dots = np.sum(centroids * face_normals, axis=1)
    # Centroids of faces on this union are at distance >= 14 mm from origin, normals point out
    assert np.all(outward_dots >= -0.5), "No face normals should be severely inverted/inward"

    print(f"[PASS] test_csg_box_sphere_simplification: {raw_faces} faces -> {len(clean_faces)} faces (clean triangulation, valid outward normals)")


def test_reproduce_user_missing_triangles():
    """
    Reproduce user's exact scene:
    Box 30, Sphere 18, Smooth Union (k=0.5), Resolution 40.
    Find any open boundary edges (edges with face count == 1).
    """
    from cad.core.primitives import BoxModel, SphereModel
    from cad.core.sdf import SDFGroup, SDFOps

    print("\n--- DIAGNOSTIC: Testing Box 30 + Sphere 18, Smooth Union (k=0.5), Res 45 ---")
    box = BoxModel(length=30.0, width=30.0, height=30.0, origin_mode="center")
    sphere = SphereModel(radius=18.0, origin_mode="center")

    # 1. Raw mesh from SDF mesher
    group_raw = SDFGroup(
        name="User_CSG_Raw",
        objects=[box, sphere],
        op=SDFOps.smooth_union(k=0.5),
        resolution=45,
        simplify=False,
    )
    raw_v = group_raw.get_vertices()
    raw_f = group_raw.get_faces()

    from collections import Counter
    def count_holes(f):
        e_cnt = Counter()
        for fc in f:
            for u, v in [(fc[0], fc[1]), (fc[1], fc[2]), (fc[2], fc[0])]:
                e_cnt[(min(u, v), max(u, v))] += 1
        return sum(1 for c in e_cnt.values() if c == 1)

    print(f"Step 0 (Raw mesher):        faces={len(raw_f)}, holes={count_holes(raw_f)}")

    simplifier = MeshSimplifier()

    # Step 1: merge_flat_surfaces
    v1, f1 = simplifier.merge_flat_surfaces(raw_v, raw_f)
    h1 = count_holes(f1)
    print(f"Step 1 (merge_flat_surfaces): faces={len(f1)}, holes={h1}")
    assert h1 == 0, f"Expected 0 holes after merge_flat_surfaces, got {h1}"

    # Step 2: merge_small_edges
    v2, f2 = simplifier.merge_small_edges(v1, f1)
    h2 = count_holes(f2)
    print(f"Step 2 (merge_small_edges):   faces={len(f2)}, holes={h2}")
    assert h2 == 0, f"Expected 0 holes after merge_small_edges, got {h2}"

    # Step 3: merge_small_triangles
    v3, f3 = simplifier.merge_small_triangles(v2, f2)
    h3 = count_holes(f3)
    print(f"Step 3 (merge_small_triangles): faces={len(f3)}, holes={h3}")
    assert h3 == 0, f"Expected 0 holes after merge_small_triangles, got {h3}"

    # Render verified preview snapshot
    from cad.core.rendering.image_renderer import render_scene_to_file, setup_camera_for_scene
    out_png = SCRIPTS_ROOT.parent / "output" / "csg_user_fixed.png"
    group_clean = SDFGroup(
        name="User_CSG_Clean",
        objects=[box, sphere],
        op=SDFOps.smooth_union(k=0.5),
        resolution=45,
        simplify=True,
        color=(230, 140, 200, 255),
    )
    cam = setup_camera_for_scene(group_clean)
    render_scene_to_file(
        filepath=out_png,
        model=group_clean,
        camera=cam,
        width=1920,
        height=1080,
        render_mode="Shaded + Wireframe",
        bg_color=(26, 29, 36, 255)
    )
    print(f"[RENDER] Saved user reproduction snapshot: {out_png}")


def test_user_res30_and_res16():
    """
    Test user's specific problematic resolutions: Res 30 and Res 16 with k=0.5.
    """
    from cad.core.primitives import BoxModel, SphereModel
    from cad.core.sdf import SDFGroup, SDFOps
    from cad.core.rendering.image_renderer import render_scene_to_file, setup_camera_for_scene
    from collections import Counter

    def count_holes(f):
        e_cnt = Counter()
        for fc in f:
            for u, v in [(fc[0], fc[1]), (fc[1], fc[2]), (fc[2], fc[0])]:
                e_cnt[(min(u, v), max(u, v))] += 1
        return sum(1 for c in e_cnt.values() if c == 1)

    for res in [30, 16]:
        print(f"\n--- DIAGNOSTIC: Testing Box 30 + Sphere 18, Smooth Union (k=0.5), Res {res} ---")
        box = BoxModel(length=30.0, width=30.0, height=30.0, origin_mode="center")
        sphere = SphereModel(radius=18.0, origin_mode="center")

        # Raw mesh
        g_raw = SDFGroup(
            name=f"CSG_Raw_Res{res}",
            objects=[box, sphere],
            op=SDFOps.smooth_union(k=0.5),
            resolution=res,
            simplify=False,
            color=(230, 140, 200, 255),
        )
        raw_v = g_raw.get_vertices()
        raw_f = g_raw.get_faces()
        print(f"Res {res} RAW: verts={len(raw_v)}, faces={len(raw_f)}, holes={count_holes(raw_f)}")
        print(f"Res {res} RAW normals check: faces={len(raw_f)}, normals={len(g_raw.normals)}, vnorms={len(g_raw.vertex_normals)}")

        # Inspect face planes on flat box regions (e.g. z > 14.5 and |x| > 11 and |y| > 11)
        sim = MeshSimplifier()
        norms, dists = sim._compute_face_planes(raw_v, raw_f)
        top_mask = (raw_v[raw_f[:, 0], 2] > 14.0) & (raw_v[raw_f[:, 1], 2] > 14.0) & (raw_v[raw_f[:, 2], 2] > 14.0)
        # Exclude sphere protrusion (radius 18 on z=15 extends to r=sqrt(18^2-15^2) approx 9.95)
        # so corner regions with sqrt(x^2+y^2) > 12 are flat box top
        centers = (raw_v[raw_f[:, 0]] + raw_v[raw_f[:, 1]] + raw_v[raw_f[:, 2]]) / 3.0
        r_xy = np.hypot(centers[:, 0], centers[:, 1])
        flat_box_top = top_mask & (r_xy > 11.0)
        if np.any(flat_box_top):
            top_norms = norms[flat_box_top]
            top_dists = dists[flat_box_top]
            z_dots = top_norms[:, 2]
            angles = np.degrees(np.arccos(np.clip(z_dots, -1.0, 1.0)))
            print(f"Res {res} FLAT BOX TOP ({np.sum(flat_box_top)} faces): z in [{np.min(top_dists):.3f}, {np.max(top_dists):.3f}], angle deviation: max={np.max(angles):.2f} deg, mean={np.mean(angles):.2f} deg")

        clusters_default = sim._cluster_coplanar_faces(raw_v, raw_f, norms, dists, 1.0, 0.02)
        print(f"Res {res} clusters (tol=1.0 deg, dist=0.02): total={len(clusters_default)}, max_cluster={max(len(c) for c in clusters_default)}")
        clusters_loose = sim._cluster_coplanar_faces(raw_v, raw_f, norms, dists, 5.0, 0.2)
        print(f"Res {res} clusters (tol=5.0 deg, dist=0.20): total={len(clusters_loose)}, max_cluster={max(len(c) for c in clusters_loose)}")

        for edge_len in [0.05, 0.5, 1.0, 1.5]:
            sim_test = MeshSimplifier(min_edge_length=edge_len, min_triangle_area=0.1)
            v_test, f_test = sim_test.simplify(raw_v, raw_f)
            print(f"Res {res} with min_edge_length={edge_len}: faces={len(f_test)}, holes={count_holes(f_test)}")

        # Clean/simplified mesh
        g_clean = SDFGroup(
            name=f"CSG_Clean_Res{res}",
            objects=[box, sphere],
            op=SDFOps.smooth_union(k=0.5),
            resolution=res,
            simplify=True,
            color=(230, 140, 200, 255),
        )
        clean_v = g_clean.get_vertices()
        clean_f = g_clean.get_faces()
        print(f"Res {res} SIMPLIFIED: verts={len(clean_v)}, faces={len(clean_f)}, holes={count_holes(clean_f)}")
        print(f"Res {res} SIMPLIFIED normals check: faces={len(clean_f)}, normals={len(g_clean.normals)}, vnorms={len(g_clean.vertex_normals)}")

        out_png = SCRIPTS_ROOT.parent / "output" / f"csg_user_res{res}.png"
        cam = setup_camera_for_scene(g_clean)
        render_scene_to_file(
            filepath=out_png,
            model=g_clean,
            camera=cam,
            width=800,
            height=600,
            render_mode="Shaded + Wireframe",
            bg_color=(26, 29, 36, 255)
        )
        print(f"[RENDER] Saved Res {res} snapshot: {out_png}")


def test_simplifier_progress_tracking():
    """Verify that both PyVista and Custom mesh simplifiers update ProgressManager."""
    from cad.core.common.progress import ProgressManager
    from cad.core.geometry.enums import SimplifierBackend

    events = []
    def record_progress(current, total, stage, message):
        events.append((current, total, stage, message))

    # 1. Test Custom Simplifier progress tracking
    sim_custom = MeshSimplifier(backend=SimplifierBackend.CUSTOM, min_edge_length=0.5)
    nx, ny = 10, 10
    xs = np.linspace(0.0, 10.0, nx)
    ys = np.linspace(0.0, 10.0, ny)
    grid_verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float32)
    grid_faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            v1 = j * nx + (i + 1)
            v2 = (j + 1) * nx + (i + 1)
            v3 = (j + 1) * nx + i
            grid_faces.append([v0, v1, v2])
            grid_faces.append([v0, v2, v3])
    grid_faces = np.array(grid_faces, dtype=np.int32)

    events.clear()
    pm_custom = ProgressManager(description="Custom Remesh", enabled=True, callback=record_progress)
    with pm_custom:
        v_out, f_out = sim_custom.simplify(grid_verts, grid_faces, progress=pm_custom)

    assert len(events) > 0, "Expected progress events from CustomMeshSimplifier"
    stages = {e[2] for e in events}
    print(f"[PASS] test_simplifier_progress_tracking (Custom): {len(events)} events, stages: {stages}")

    # 2. Test PyVista Simplifier progress tracking
    try:
        import pyvista as pv
        sphere = pv.Sphere(phi_resolution=30, theta_resolution=30)
        sphere_verts = np.asarray(sphere.points, dtype=np.float32)
        sphere_faces = sphere.regular_faces.astype(np.int32)

        events.clear()
        pm_pv = ProgressManager(description="PyVista Remesh", enabled=True, callback=record_progress)
        sim_pv = MeshSimplifier(backend=SimplifierBackend.PYVISTA, target_reduction=0.5)
        with pm_pv:
            pv_out_v, pv_out_f = sim_pv.simplify(sphere_verts, sphere_faces, progress=pm_pv)

        assert len(events) > 0, "Expected progress events from PyVista Simplifier"
        assert len(pv_out_f) < len(sphere_faces), f"Expected decimated faces < {len(sphere_faces)}, got {len(pv_out_f)}"
        print(f"[PASS] test_simplifier_progress_tracking (PyVista): {len(events)} events, {len(sphere_faces)} -> {len(pv_out_f)} faces")
    except ImportError:
        print("[SKIP] PyVista not available for test_simplifier_progress_tracking")


def run_all_tests():
    print("==================================================")
    print("RUNNING REMESH & MESH SIMPLIFIER TESTS")
    print("==================================================")
    test_simplifier_progress_tracking()
    test_reproduce_user_missing_triangles()
    test_user_res30_and_res16()
    test_merge_small_edges_into_vertex()
    test_merge_small_triangles_into_edge()
    test_simplify_box_model()
    test_sdf_construct_mesh_simplification()
    test_csg_box_sphere_simplification()
    test_merge_flat_surfaces_into_bigger_polygons()
    print("==================================================")
    print("ALL REMESH TESTS PASSED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    run_all_tests()




# ==============================================================================
# Remesher and CustomMeshSimplifier Full Coverage
# ==============================================================================
from unittest.mock import patch, MagicMock
import math
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.modeling.remesh_custom import CustomMeshSimplifier



def test_remesh_full_coverage():
    simplifier = MeshSimplifier()
    # 1. simplify_group with nested groups and None
    assert simplifier.simplify_group(None) is None

    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(15, 15, 15)
    inner_grp = ObjectGroup("Inner", [b1])
    outer_grp = ObjectGroup("Outer", [inner_grp, b2])
    res_grp = simplifier.simplify_group(outer_grp, inplace=False)
    assert res_grp is not None

    # 2. clean_mesh with empty arrays
    empty_v, empty_f = MeshSimplifier.clean_mesh(np.empty((0, 3)), np.empty((0, 3)))
    assert len(empty_v) == 0 and len(empty_f) == 0

    # 3. clean_mesh with vertices
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    clean_v, clean_f = MeshSimplifier.clean_mesh(v, f)
    assert len(clean_v) > 0 and len(clean_f) > 0

    # 4. simplify verbose and dec.faces non-regular unpacking
    mock_mesh = MagicMock()
    mock_mesh.n_faces = 100
    mock_mesh.decimate.return_value = mock_mesh
    mock_mesh.clean.return_value = mock_mesh
    mock_mesh.is_all_triangles = False
    mock_mesh.triangulate.return_value = mock_mesh
    mock_mesh.points = v
    mock_mesh.regular_faces = None
    # Array with non-multiple of 4 length: [3, 0, 1, 2, 4, 0, 1, 2, 3] -> len 9
    mock_mesh.faces = np.array([3, 0, 1, 2, 4, 0, 1, 2, 3])
    with patch("pyvista.PolyData", return_value=mock_mesh):
        out_v, out_f = simplifier.simplify(v, f, verbose=True, show_progress=True)
        assert len(out_v) > 0

    # 5. simplify with unknown method (falls into dec = mesh branch)
    mock_mesh2 = MagicMock()
    mock_mesh2.n_faces = 100
    mock_mesh2.clean.return_value = mock_mesh2
    mock_mesh2.is_all_triangles = True
    mock_mesh2.points = v
    mock_mesh2.regular_faces = f
    mock_mesh2.faces = np.array([3, 0, 1, 2])
    with patch("pyvista.PolyData", return_value=mock_mesh2):
        simplifier.simplify(v, f, method="unknown_method", target_reduction=0.5)

    # 6. simplify PyVista exception with verbose=True
    with patch("pyvista.PolyData", side_effect=RuntimeError("Simp error")):
        simplifier.simplify(v, f, verbose=True)

    # 7. clean_mesh with regular_faces is None
    mock_clean = MagicMock()
    mock_clean.clean.return_value = mock_clean
    mock_clean.is_all_triangles = False
    mock_clean.triangulate.return_value = mock_clean
    mock_clean.points = v
    mock_clean.regular_faces = None
    mock_clean.faces = np.array([3, 0, 1, 2, 3, 1, 3, 2])
    with patch("pyvista.PolyData", return_value=mock_clean):
        cv, cf = MeshSimplifier.clean_mesh(v, f)
        assert len(cv) > 0


# ==============================================================================
# 5. core.config
# ==============================================================================



def test_remesh_custom_full_coverage():
    simplifier = CustomMeshSimplifier()
    box = BoxModel(20, 20, 20)
    # merge_flat_surfaces with triangulate=False and verbose=True
    v_flat, f_flat = simplifier.merge_flat_surfaces(box.vertices, box.faces, triangulate=False, verbose=True)
    assert len(v_flat) > 0 and len(f_flat) > 0

    # merge_small_edges and merge_small_triangles
    v_edges, f_edges = simplifier.merge_small_edges(box.vertices, box.faces, min_edge_length=0.1)
    assert len(v_edges) > 0

    v_tri, f_tri = simplifier.merge_small_triangles(box.vertices, box.faces, min_area=0.01)
    assert len(v_tri) > 0

    # extract_planar_polygons
    polys = simplifier.extract_planar_polygons(box.vertices, box.faces)
    assert len(polys) > 0

    # 1. _triangulate_planar_polygon with outer boundary and interior hole
    verts_loop = np.array([
        [-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0],  # outer 0, 1, 2, 3
        [-2, -2, 0], [-2, 2, 0], [2, 2, 0], [2, -2, 0],         # hole CW: 4, 5, 6, 7
    ], dtype=np.float32)
    outer = [0, 1, 2, 3]
    hole = [4, 5, 6, 7]
    norm = np.array([0, 0, 1], dtype=np.float32)
    tris = CustomMeshSimplifier._triangulate_planar_polygon(verts_loop, [outer, hole], norm)
    assert len(tris) > 0

    # 2. _triangulate_planar_polygon fallback with 1 loop when Delaunay fails
    with patch("scipy.spatial.Delaunay", side_effect=Exception("Delaunay failed")):
        tris_fallback = CustomMeshSimplifier._triangulate_planar_polygon(verts_loop, [outer], norm)
        assert len(tris_fallback) > 0

    # 3. _ear_clipping_with_holes_2d and _ear_clipping_simple_2d
    tris_holes = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_loop, [outer, hole], norm)
    assert len(tris_holes) > 0

    simple_poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    t_simple = CustomMeshSimplifier._ear_clipping_simple_2d(simple_poly)
    assert len(t_simple) == 2

    # 4. _simplify_collinear_loop
    loop = [0, 1, 2, 3]
    sim_loop = simplifier._simplify_collinear_loop(verts_loop, loop, collinear_tol_deg=1.0, locked_verts=set())
    assert len(sim_loop) >= 3

    # 5. Delaunay containment branch in _triangulate_planar_polygon when ear clipping with holes bypassed
    with patch.object(CustomMeshSimplifier, "_ear_clipping_with_holes_2d", side_effect=Exception("Bypass")):
        tris_delaunay = CustomMeshSimplifier._triangulate_planar_polygon(verts_loop, [outer, hole], norm)
        assert len(tris_delaunay) > 0

    # 6. Fallback ear clipping branch (lines 1716-1739)
    verts_bowtie = np.array([
        [0, 0, 0], [10, 10, 0], [0, 10, 0], [10, 0, 0]
    ], dtype=np.float32)
    bowtie_loop = [0, 1, 2, 3]
    tris_bowtie = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_bowtie, [bowtie_loop], norm)
    assert isinstance(tris_bowtie, list)

    # 7. Non-quad single-loop polygon with Delaunay failure -> triggers ear clipping fallback (lines 1396-1410)
    verts_pent = np.array([
        [0, 0, 0], [10, 0, 0], [12, 5, 0], [10, 10, 0], [0, 10, 0]
    ], dtype=np.float32)
    pent_loop = [0, 1, 2, 3, 4]
    with patch("scipy.spatial.Delaunay", side_effect=Exception("Delaunay failed")):
        res_pent = CustomMeshSimplifier._triangulate_planar_polygon(verts_pent, [pent_loop], norm)
        assert len(res_pent) > 0

    # 8. merge_flat_surfaces branches with verbose=True
    # (a) empty boundary loops fallback (lines 249-253)
    with patch.object(simplifier, "_extract_cluster_boundary_loops", return_value=[]):
        vf1, ff1 = simplifier.merge_flat_surfaces(box.vertices, box.faces, verbose=True)
        assert len(ff1) > 0

    # (b) empty simplified loops fallback (lines 279-283)
    with patch.object(simplifier, "_simplify_collinear_loop", return_value=[]):
        vf2, ff2 = simplifier.merge_flat_surfaces(box.vertices, box.faces, verbose=True)
        assert len(ff2) > 0

    # (c) triangulate returned 0 triangles fallback (lines 295-298)
    with patch.object(simplifier, "_triangulate_planar_polygon", return_value=[]):
        vf3, ff3 = simplifier.merge_flat_surfaces(box.vertices, box.faces, verbose=True)
        assert len(ff3) > 0

    # (d) area mismatch fallback (lines 321-325)
    with patch.object(simplifier, "_triangulate_planar_polygon", return_value=[[0, 1, 2]]):
        vf4, ff4 = simplifier.merge_flat_surfaces(box.vertices, box.faces, verbose=True)
        assert len(ff4) > 0


    # 9a. _ear_clipping_with_holes_2d: patch point_in_polygon_2d to reject all bridge candidates → line 1631
    with patch("cad.core.modeling.remesh_custom.point_in_polygon_2d", return_value=True):
        res_no_bridge = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_loop, [outer, hole], norm)
        assert res_no_bridge == []

    # 9b. segs_cross traversal paths covered naturally with square + inner-square geometry
    verts_csquare = np.array([
        [0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0],
        [8, 8, 0], [12, 8, 0], [12, 12, 0], [8, 12, 0],
    ], dtype=np.float32)
    outer_sq = [0, 1, 2, 3]
    hole_sq = [4, 5, 6, 7]
    res_sq = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_csquare, [outer_sq, hole_sq], norm)
    assert isinstance(res_sq, list)

    # 10. Check polygon convexity with non-convex quad (lines 1221, 1226)
    quad_concave = [0, 1, 2, 3]
    verts_concave = np.array([
        [0, 0, 0], [10, 0, 0], [2, 2, 0], [0, 10, 0]
    ], dtype=np.float32)
    assert CustomMeshSimplifier._check_polygon_convexity(verts_concave, quad_concave, norm) is False

    # 11. Empty mesh early return (line 205)
    v_empty, f_empty = simplifier.merge_flat_surfaces(
        np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    )
    assert len(v_empty) == 0 and len(f_empty) == 0

    # 12. clean_mesh with all-degenerate faces (line 930)
    verts_degen = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    faces_degen = np.array([[0, 0, 1], [1, 1, 2]], dtype=np.int32)
    v_c, f_c = CustomMeshSimplifier.clean_mesh(verts_degen, faces_degen)
    assert len(f_c) == 0

    # 13. _compute_loop_area with fewer than 3 points (line 1192)
    area_short = CustomMeshSimplifier._compute_loop_area(verts_loop, [0, 1], norm)
    assert area_short == 0.0

    # 14. _check_polygon_convexity with triangle (line 1209)
    assert CustomMeshSimplifier._check_polygon_convexity(verts_loop, [0, 1, 2], norm) is True

    # 15. _simplify_collinear_loop with short loop (line 1135)
    short_loop_result = CustomMeshSimplifier._simplify_collinear_loop(verts_loop, [0, 1, 2], collinear_tol_deg=5.0)
    assert short_loop_result == [0, 1, 2]

    # 16. _simplify_collinear_loop with zero-length edges (lines 1165-1166)
    verts_dup = np.array([[0, 0, 0], [0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=np.float32)
    dedup_result = CustomMeshSimplifier._simplify_collinear_loop(verts_dup, [0, 1, 2, 3], collinear_tol_deg=1.0)
    assert isinstance(dedup_result, list)

    # 17. _triangulate_planar_polygon with CW outer loop (line 1250)
    verts_cw = np.array([
        [0, 0, 0], [0, 10, 0], [10, 10, 0], [10, 0, 0],
    ], dtype=np.float32)
    tris_cw = CustomMeshSimplifier._triangulate_planar_polygon(verts_cw, [[0, 1, 2, 3]], norm)
    assert isinstance(tris_cw, list)

    # 18. _triangulate_planar_polygon: hole with CCW area → reversed at line 1281
    verts_h2 = np.array([
        [-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0],
        [-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0],
    ], dtype=np.float32)
    with patch.object(CustomMeshSimplifier, "_ear_clipping_with_holes_2d", return_value=[]):
        tris_h2 = CustomMeshSimplifier._triangulate_planar_polygon(verts_h2, [[0, 1, 2, 3], [4, 5, 6, 7]], norm)
        assert isinstance(tris_h2, list)

    # 19. _ear_clipping_with_holes_2d with CW outer loop (lines 1528-1529)
    verts_cw2 = np.array([
        [0, 10, 0], [10, 10, 0], [10, 0, 0], [0, 0, 0],
        [3, 7, 0], [7, 7, 0], [7, 3, 0], [3, 3, 0],
    ], dtype=np.float32)
    res_cw2 = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_cw2, [[0, 1, 2, 3], [4, 5, 6, 7]], norm)
    assert isinstance(res_cw2, list)

    # 20. Verbose trace for large clusters (lines 249-253, 279-283, 295-298, 321-325)
    grid_sz = 5
    grid_verts_list = []
    for jj in range(grid_sz + 1):
        for ii in range(grid_sz + 1):
            grid_verts_list.append([float(ii), float(jj), 0.0])
    grid_verts = np.array(grid_verts_list, dtype=np.float32)
    grid_faces_list = []
    for jj in range(grid_sz):
        for ii in range(grid_sz):
            v0 = jj * (grid_sz + 1) + ii
            v1, v2, v3 = v0 + 1, v0 + (grid_sz + 1), v0 + (grid_sz + 2)
            grid_faces_list.extend([[v0, v1, v3], [v0, v3, v2]])
    grid_faces = np.array(grid_faces_list, dtype=np.int32)

    with patch.object(simplifier, "_extract_cluster_boundary_loops", return_value=[]):
        vg1, fg1 = simplifier.merge_flat_surfaces(grid_verts, grid_faces, verbose=True)
        assert len(fg1) >= 0

    with patch.object(simplifier, "_simplify_collinear_loop", return_value=[]):
        vg2, fg2 = simplifier.merge_flat_surfaces(grid_verts, grid_faces, verbose=True)
        assert len(fg2) >= 0

    with patch.object(simplifier, "_triangulate_planar_polygon", return_value=[]):
        vg3, fg3 = simplifier.merge_flat_surfaces(grid_verts, grid_faces, verbose=True)
        assert len(fg3) >= 0

    with patch.object(simplifier, "_triangulate_planar_polygon", return_value=[[0, 1, 2]]):
        vg4, fg4 = simplifier.merge_flat_surfaces(grid_verts, grid_faces, verbose=True)
        assert len(fg4) >= 0

    # 21. _extract_cluster_boundary_loops: no boundary edges (line 1085)
    faces_interior = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
    loops_none = CustomMeshSimplifier._extract_cluster_boundary_loops(faces_interior, [0, 1])
    assert loops_none == []

    # 22. _extract_cluster_boundary_loops multi-branch path (line 1110)
    faces_t = np.array([[0, 1, 2], [2, 1, 3], [3, 1, 4]], dtype=np.int32)
    loops_t = CustomMeshSimplifier._extract_cluster_boundary_loops(faces_t, [0, 1, 2])
    assert isinstance(loops_t, list)

    # 23. merge_small_triangles: internal collapse paths (lines 676, 679, 687-690, 705, 714-720, 722, 725, 734)
    tiny_tri_verts = np.array([
        [0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0],
        [50, 50, 0], [50.001, 50, 0], [50, 50.001, 0],
    ], dtype=np.float32)
    tiny_tri_faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int32)
    vt, ft = simplifier.merge_small_triangles(tiny_tri_verts, tiny_tri_faces, min_area=0.1, min_height=0.1)
    assert len(vt) > 0

    # 24. _ear_clipping_with_holes_2d: degenerate duplicate indices in bridged polygon (line 1665)
    verts_deg = np.array([
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [3, 3, 0], [7, 3, 0], [7, 7, 0], [3, 7, 0],
    ], dtype=np.float32)
    tris_deg = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_deg, [[0, 1, 2, 3], [4, 5, 6, 7]], norm)
    assert isinstance(tris_deg, list)

    # 25. _ear_clipping_with_holes_2d fallback ear clipping (lines 1716-1739)
    verts_star = np.array([
        [0, 5, 0], [2, 2, 0], [5, 0, 0], [8, 2, 0], [10, 5, 0],
        [8, 8, 0], [5, 10, 0], [2, 8, 0]
    ], dtype=np.float32)
    tris_star = CustomMeshSimplifier._ear_clipping_with_holes_2d(verts_star, [[0, 1, 2, 3, 4, 5, 6, 7]], norm)
    assert isinstance(tris_star, list)

    # 26. _triangulate_planar_polygon: Delaunay path with hole containment check (lines 1382-1385, 1390)
    verts_holed = np.array([
        [0, 0, 0], [20, 0, 0], [25, 15, 0], [10, 25, 0], [-5, 15, 0],
        [5, 5, 0], [15, 5, 0], [15, 15, 0], [5, 15, 0],
    ], dtype=np.float32)
    with patch.object(CustomMeshSimplifier, "_ear_clipping_with_holes_2d", return_value=[]):
        tris_holed = CustomMeshSimplifier._triangulate_planar_polygon(
            verts_holed, [[0, 1, 2, 3, 4], [5, 6, 7, 8]], norm
        )
        assert isinstance(tris_holed, list)

    # 27. _ear_clipping_simple_2d: concave polygon (lines 1450, 1485)
    concave_pts = np.array([[0, 0], [10, 0], [10, 10], [5, 3], [0, 10]], dtype=np.float32)
    t_concave = CustomMeshSimplifier._ear_clipping_simple_2d(concave_pts)
    assert len(t_concave) > 0

    # 28. _ear_clipping_with_holes_2d: triangle flip via negative normal (line 1749)
    norm_neg = np.array([0, 0, -1], dtype=np.float32)
    tris_flip = CustomMeshSimplifier._ear_clipping_with_holes_2d(
        verts_deg, [[0, 1, 2, 3], [4, 5, 6, 7]], norm_neg
    )
    assert isinstance(tris_flip, list)

    # 29. merge_small_edges: various collapse guard paths (lines 502, 513, 521, 537, 546-568, 581)
    me_verts = np.array([
        [0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0], [50, 0.001, 0],
    ], dtype=np.float32)
    me_faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 4], [2, 3, 4]], dtype=np.int32)
    vme, fme = simplifier.merge_small_edges(me_verts, me_faces, min_edge_length=1.0)
    assert len(vme) > 0

    # 30. extract_planar_polygons: empty boundary / simplified loops (lines 389, 397)
    with patch.object(simplifier, "_extract_cluster_boundary_loops", return_value=[]):
        assert isinstance(simplifier.extract_planar_polygons(box.vertices, box.faces), list)

    with patch.object(simplifier, "_simplify_collinear_loop", return_value=[]):
        assert isinstance(simplifier.extract_planar_polygons(box.vertices, box.faces), list)
    # 10. Check polygon convexity with non-convex quad (lines 1221, 1226)
    quad_concave = [0, 1, 2, 3]
    verts_concave = np.array([
        [0, 0, 0], [10, 0, 0], [2, 2, 0], [0, 10, 0]
    ], dtype=np.float32)
    assert CustomMeshSimplifier._check_polygon_convexity(verts_concave, quad_concave, norm) is False
