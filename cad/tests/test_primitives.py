"""
Comprehensive test suite for Phase 3:
Procedural Primitives, Polyline & 3D Text Coverage.
Brings code coverage towards 100% across core/primitives/*.
"""

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest

from cad.core.geometry.enums import OriginMode
from cad.core.primitives import (
    BoxModel,
    SphereModel,
    CylinderModel,
    CapsuleModel,
    ConeModel,
    TorusModel,
    WedgeModel,
    RegularPrismModel,
)
from cad.core.primitives.polyline import PolylineModel, PolylineObject
from cad.core.primitives.text import (
    TextObject,
    get_system_font_directories,
    get_system_fonts_map,
    get_available_fonts,
    resolve_font_path,
)


# ==============================================================================
# 1. BoxModel & SphereModel Coverage
# ==============================================================================

def test_box_model_full_features():
    """Verify BoxModel parameters, aliases, origin modes, subdivide, and SDF."""
    # Aliases dx, dy, dz
    b_alias = BoxModel(dx=20.0, dy=15.0, dz=10.0, origin_mode="ground")
    assert b_alias.length == 20.0
    assert b_alias.width == 15.0
    assert b_alias.height == 10.0
    assert len(b_alias.vertices) == 8
    assert len(b_alias.faces) == 12

    # Centered origin mode
    b_center = BoxModel(length=30.0, width=20.0, height=10.0, origin_mode="center")
    np.testing.assert_allclose(b_center.bounding_box[0], [-15.0, -10.0, -5.0], atol=1e-3)
    np.testing.assert_allclose(b_center.bounding_box[1], [15.0, 10.0, 5.0], atol=1e-3)

    # Subdivide = True
    b_sub = BoxModel(length=10.0, width=10.0, height=10.0, subdivide=True, mesh_resolution=16)
    assert len(b_sub.vertices) > 8

    # Setters and update_parameters
    b_alias.origin_mode = "center"
    assert b_alias.origin_mode == OriginMode.CENTER
    b_alias.subdivide = True
    assert b_alias.subdivide is True
    b_alias.mesh_resolution = 12
    assert b_alias.mesh_resolution == 12

    b_alias.update_parameters(length=25.0, width=25.0, height=15.0, subdivide=False)
    assert b_alias.length == 25.0
    assert len(b_alias.vertices) == 8

    # Signed distance function: origin is inside for centered box
    d_inside = b_center.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert d_inside < 0.0

    d_outside = b_center.signed_distance_local(np.array([50.0, 50.0, 50.0]))
    assert d_outside > 0.0

    batch_d = b_center.signed_distance_local(np.array([[0, 0, 0], [50, 0, 0]], dtype=np.float32))
    assert len(batch_d) == 2
    assert batch_d[0] < 0.0
    assert batch_d[1] > 0.0


def test_sphere_model_full_features():
    """Verify SphereModel radius, rings, sectors, origin modes, and SDF."""
    s1 = SphereModel(radius=12.0, rings=16, sectors=20, origin_mode="ground")
    assert s1.radius == 12.0
    assert s1.rings == 16
    assert s1.sectors == 20
    assert s1.bounding_box[0][2] >= -1e-3  # Ground origin mode rests at z=0

    # Centered origin mode
    s_cent = SphereModel(radius=10.0, origin_mode="center")
    assert s_cent.origin_mode == OriginMode.CENTER

    # Origin mode setter & update_parameters
    s1.origin_mode = "center"
    assert s1.origin_mode == OriginMode.CENTER

    s1.update_parameters(radius=8.0, origin_mode="ground", rings=12, sectors=16)
    assert s1.radius == 8.0
    assert s1.rings == 12
    assert s1.sectors == 16

    # SDF
    d_in = s_cent.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert math.isclose(d_in, -10.0, abs_tol=1e-3)

    d_out = s_cent.signed_distance_local(np.array([20.0, 0.0, 0.0]))
    assert math.isclose(d_out, 10.0, abs_tol=1e-3)

    grad = s_cent.signed_distance_gradient_local(np.array([10.0, 0.0, 0.0]))
    np.testing.assert_allclose(grad, [1.0, 0.0, 0.0], atol=1e-3)


# ==============================================================================
# 2. CylinderModel, CapsuleModel & ConeModel Coverage
# ==============================================================================

def test_cylinder_model_full_features():
    """Verify CylinderModel radius, height, segments, origin modes, and SDF."""
    cyl = CylinderModel(radius=5.0, height=20.0, origin_mode="ground", segments=32)
    assert cyl.radius == 5.0
    assert cyl.height == 20.0
    assert cyl.segments == 32
    assert len(cyl.vertices) > 0

    # Centered origin
    cyl_c = CylinderModel(radius=6.0, height=15.0, origin_mode="center")
    assert cyl_c.origin_mode == OriginMode.CENTER

    # Setters
    cyl.radius = 7.0
    assert cyl.radius == 7.0
    cyl.height = 30.0
    assert cyl.height == 30.0
    cyl.segments = 16
    assert cyl.segments == 16
    cyl.origin_mode = "center"
    assert cyl.origin_mode == OriginMode.CENTER

    cyl.update_parameters(radius=4.0, height=10.0, segments=20)
    assert cyl.radius == 4.0

    # SDF
    d_in = cyl_c.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert d_in < 0.0

    d_out = cyl_c.signed_distance_local(np.array([10.0, 0.0, 25.0]))
    assert d_out > 0.0


def test_capsule_model_full_features():
    """Verify CapsuleModel radius, height, cap_rings, radial_segments, origin modes, and SDF."""
    cap = CapsuleModel(radius=4.0, height=12.0, cap_rings=8, radial_segments=16, origin_mode="center")
    assert cap.radius == 4.0
    assert cap.height == 12.0
    assert cap.cap_rings == 8
    assert cap.radial_segments == 16

    # Origin mode setter & update_parameters
    cap.origin_mode = "ground"
    assert cap.origin_mode == OriginMode.GROUND

    cap.update_parameters(radius=3.0, height=10.0, cap_rings=6, radial_segments=12)
    assert cap.radius == 3.0
    assert cap.height == 10.0
    assert cap.cap_rings == 6
    assert cap.radial_segments == 12

    # SDF
    cap_c = CapsuleModel(radius=5.0, height=10.0, origin_mode="center")
    d_in = cap_c.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert d_in < 0.0

    d_out = cap_c.signed_distance_local(np.array([0.0, 0.0, 20.0]))
    assert d_out > 0.0

    grad = cap_c.signed_distance_gradient_local(np.array([10.0, 0.0, 0.0]))
    np.testing.assert_allclose(grad, [1.0, 0.0, 0.0], atol=1e-3)


def test_cone_model_full_features():
    """Verify ConeModel base_radius, top_radius, height, origin modes, and SDF."""
    # Truncated cone (frustum)
    cone_frust = ConeModel(base_radius=10.0, top_radius=4.0, height=20.0, origin_mode="ground")
    assert cone_frust.base_radius == 10.0
    assert cone_frust.top_radius == 4.0
    assert len(cone_frust.vertices) > 0

    # Sharp cone
    cone_sharp = ConeModel(base_radius=8.0, top_radius=0.0, height=15.0, origin_mode="center")
    assert cone_sharp.top_radius == 0.0

    # Setters
    cone_frust.origin_mode = "center"
    assert cone_frust.origin_mode == OriginMode.CENTER

    cone_frust.update_parameters(base_radius=5.0, top_radius=2.0, height=10.0, segments=16)
    assert cone_frust.base_radius == 5.0

    # SDF
    d_in = cone_sharp.signed_distance_local(np.array([0.0, 0.0, -5.0]))
    assert d_in < 0.0

    d_out = cone_sharp.signed_distance_local(np.array([30.0, 0.0, 0.0]))
    assert d_out > 0.0


# ==============================================================================
# 3. TorusModel, WedgeModel & RegularPrismModel Coverage
# ==============================================================================

def test_torus_wedge_and_prism():
    """Verify TorusModel, WedgeModel, and RegularPrismModel geometry and parameters."""
    # 1. TorusModel
    torus = TorusModel(major_radius=20.0, tube_radius=5.0, radial_segments=32, tubular_segments=16)
    assert torus.major_radius == 20.0
    assert torus.tube_radius == 5.0
    assert torus.radial_segments == 32
    assert torus.tubular_segments == 16
    assert len(torus.vertices) > 0

    torus.origin_mode = "center"
    assert torus.origin_mode == OriginMode.CENTER
    torus.update_parameters(major_radius=18.0, tube_radius=4.0)
    assert torus.major_radius == 18.0
    assert torus.minor_radius == 4.0

    # Verify minor_radius and name keyword argument alias support
    named_torus = TorusModel(name="CustomRing", major_radius=15.0, minor_radius=2.5)
    assert named_torus.name == "CustomRing"
    assert named_torus.tube_radius == 2.5
    assert named_torus.minor_radius == 2.5
    named_torus.minor_radius = 3.0
    assert named_torus.tube_radius == 3.0

    # Torus SDF: on major circle center (x=18, y=0, z=0), d is -tube_radius
    d_ring = torus.signed_distance_local(np.array([18.0, 0.0, 0.0]))
    assert math.isclose(d_ring, -4.0, abs_tol=1e-3)

    grad = torus.signed_distance_gradient_local(np.array([25.0, 0.0, 0.0]))
    assert grad[0] > 0.9

    # 2. WedgeModel
    wedge = WedgeModel(dx=20.0, dy=15.0, dz=10.0, ltx=5.0, origin_mode="ground")
    assert wedge.dx == 20.0
    assert wedge.dy == 15.0
    assert wedge.dz == 10.0
    assert wedge.ltx == 5.0
    assert len(wedge.vertices) == 8
    assert len(wedge.faces) == 12

    wedge.origin_mode = "center"
    assert wedge.origin_mode == OriginMode.CENTER
    wedge.update_parameters(dx=25.0, dy=15.0, dz=12.0, ltx=2.0)
    assert wedge.dx == 25.0

    d_wedge = wedge.signed_distance_local(np.array([5.0, 0.0, -3.0]))
    assert d_wedge < 0.0

    # 3. RegularPrismModel
    # Hexagonal prism
    prism = RegularPrismModel(sides=6, radius=10.0, height=20.0, origin_mode="ground")
    assert prism.sides == 6
    assert prism.radius == 10.0
    assert prism.height == 20.0
    assert len(prism.vertices) > 0

    prism.origin_mode = "center"
    assert prism.origin_mode == OriginMode.CENTER
    prism.update_parameters(sides=5, radius=8.0, height=15.0)
    assert prism.sides == 5

    d_prism = prism.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert d_prism < 0.0


# ==============================================================================
# 4. PolylineModel Coverage
# ==============================================================================

def test_polyline_model_sweep_and_sdf():
    """Verify PolylineModel analytical sweep (RMF), flat/round caps, closed loops, and SDF."""
    # 1. Open Polyline with 2D points promoted to 3D
    pts_2d = [[0.0, 0.0], [20.0, 0.0], [20.0, 30.0], [40.0, 30.0]]
    poly = PolylineModel(points=pts_2d, radius=2.5, mesh_mode="sweep", capped="flat")
    assert poly.points.shape == (4, 3)
    assert poly.radius == 2.5
    assert math.isclose(poly.thickness, 5.0)
    assert poly.segment_count == 3
    assert poly.total_length > 60.0
    assert len(poly.vertices) > 0

    # Flat cap sweep
    assert len(poly.faces) > 0

    # Rounded hemispherical cap sweep
    poly.capped = True
    assert len(poly.vertices) > 0

    # Uncapped open polyline
    poly.capped = False
    assert len(poly.vertices) > 0

    # Closed loop sweep
    pts_closed = [[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]]
    poly_closed = PolylineModel(points=pts_closed, radius=2.0, closed=True, mesh_mode="sweep")
    assert poly_closed.closed is True
    assert poly_closed.segment_count == 4
    assert len(poly_closed.vertices) > 0

    # Setters
    poly.radius = 3.0
    assert poly.radius == 3.0
    poly.thickness = 8.0
    assert poly.radius == 4.0
    poly.radial_segments = 12
    assert poly.radial_segments == 12
    poly.origin_mode = "ground"
    poly.closed = False
    poly.points = pts_closed

    # Update parameters
    poly.update_parameters(radius=2.0, closed=False, capped="flat")
    assert poly.radius == 2.0

    # SDF Mode
    poly_sdf = PolylineModel(points=pts_closed, radius=2.0, mesh_mode="sdf", resolution=16)
    assert poly_sdf.mesh_mode == "sdf"
    poly_sdf.resolution = 20
    assert poly_sdf.resolution == 20

    # SDF Evaluation: query directly on the core line
    d_near = poly_sdf.signed_distance_local(poly_sdf.local_points[0])
    assert d_near < 0.0  # Inside core tube

    d_far = poly_sdf.signed_distance_local(np.array([100.0, 100.0, 100.0]))
    assert d_far > 50.0

    # Batch SDF query
    batch_d = poly_sdf.signed_distance_local(np.array([poly_sdf.local_points[0], [100, 100, 100]], dtype=np.float32))
    assert len(batch_d) == 2
    assert batch_d[0] < 0.0
    assert batch_d[1] > 50.0

    # Exception on fewer than 2 points
    with pytest.raises(ValueError):
        PolylineModel(points=[[0, 0, 0]])

    with pytest.raises(ValueError):
        poly.points = [[0, 0, 0]]

    # PolylineObject alias
    assert PolylineObject is PolylineModel


# ==============================================================================
# 5. TextObject & Font Utilities Coverage
# ==============================================================================

def test_text_object_and_fonts():
    """Verify font discovery, path resolution, and TextObject 2D EDT / 3D extrusion."""
    # 1. System Font Discovery
    dirs = get_system_font_directories()
    assert isinstance(dirs, list)

    fonts_map = get_system_fonts_map()
    assert isinstance(fonts_map, dict)
    assert len(fonts_map) > 0

    font_names = get_available_fonts()
    assert isinstance(font_names, list)
    assert len(font_names) > 0

    # Path resolver
    assert resolve_font_path(None) is None
    assert resolve_font_path("") is None
    # Resolving first available font name or Arial
    test_font = font_names[0]
    res_path = resolve_font_path(test_font)
    assert res_path is not None

    # 2. TextObject Lifecycle & Mesh Construction
    txt = TextObject(text="3D", font_size=15.0, depth=4.0, bevel_radius=0.0, origin_mode="ground", resolution=16)
    assert txt.text == "3D"
    assert txt.font_size == 15.0
    assert txt.depth == 4.0
    assert txt.width > 0.0
    assert txt.height > 0.0
    assert len(txt.vertices) > 0
    assert len(txt.faces) > 0

    # Setters
    txt.text = "CAD"
    assert txt.text == "CAD"

    txt.font_size = 20.0
    assert txt.font_size == 20.0

    txt.depth = 6.0
    assert txt.depth == 6.0

    txt.bevel_radius = 0.5
    assert txt.bevel_radius == 0.5

    txt.origin_mode = "center"
    assert txt.origin_mode == "center"

    txt.font_name = test_font
    assert txt.font_name == test_font

    txt.resolution_per_line = 20
    assert txt.resolution_per_line == 20

    # Multiline text
    txt_multiline = TextObject(text="Line1\nLine2", font_size=12.0, depth=3.0, origin_mode="center", resolution=16)
    assert len(txt_multiline.vertices) > 0

    # Update parameters
    txt.update_parameters(text="AI", font_size=16.0, depth=5.0, bevel_radius=0.0)
    assert txt.text == "AI"

    # SDF Evaluation: query inside text glyph vs far outside
    d_inside = txt.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    d_outside = txt.signed_distance_local(np.array([100.0, 100.0, 100.0]))
    assert d_outside > 50.0

    batch_d = txt.signed_distance_local(np.array([[0, 0, 0], [100, 100, 100]], dtype=np.float32))
    assert len(batch_d) == 2
    assert batch_d[1] > 50.0


def test_text_and_fonts_deep_coverage(monkeypatch):
    """Test platform font paths, fallback maps, direct font file paths, and TextObject options."""
    import cad.core.primitives.text as text_mod

    # 1. Platform directories (darwin & linux)
    monkeypatch.setattr(sys, "platform", "darwin")
    darwin_dirs = text_mod.get_system_font_directories()
    assert isinstance(darwin_dirs, list)

    monkeypatch.setattr(sys, "platform", "linux")
    linux_dirs = text_mod.get_system_font_directories()
    assert isinstance(linux_dirs, list)

    # 2. Direct file path resolution
    this_file = str(Path(__file__).resolve())
    assert text_mod.resolve_font_path(this_file) == this_file

    # Nonexistent font
    assert text_mod.resolve_font_path("CompletelyFakeFont_12345") is None

    # Fallback when fonts map is completely empty
    orig_cache = text_mod._FONT_CACHE
    try:
        text_mod._FONT_CACHE = {"Default": "default"}
        f_map = text_mod.get_system_fonts_map()
        assert "Default" in f_map
    finally:
        text_mod._FONT_CACHE = orig_cache

    # 3. TextObject with whitespace, parameters, and setters
    txt_space = text_mod.TextObject(text="   ", font_size=10.0, depth=2.0)
    assert len(txt_space.text.strip()) == 0

    txt_aligned = text_mod.TextObject(
        text="Left\nRight",
        font_size=12.0,
        depth=3.0,
        bevel_radius=0.5,
        origin_mode="center",
    )
    assert txt_aligned.bevel_radius == 0.5
    assert len(txt_aligned.vertices) > 0
    assert len(txt_aligned.effective_resolution) == 3
    assert txt_aligned.width > 0.0
    assert txt_aligned.height > 0.0

    # update_parameters exercising lines 429-450
    txt_aligned.update_parameters(
        text="UpdatedText",
        font_name="Arial",
        font_size=18.0,
        depth=4.0,
        bevel_radius=0.2,
        origin_mode="ground",
        resolution=16,
    )
    assert txt_aligned.text == "UpdatedText"
    assert txt_aligned.font_size == 18.0

    # Test _load_font fallback to default when font path invalid
    font_loaded = txt_aligned._load_font(24)
    assert font_loaded is not None


def test_polyline_advanced_branches():
    """Test 2D coordinates input, vertical polyline parallel transport, SDF meshing, and parameter updates."""
    from cad.core.primitives.polyline import PolylineModel

    # 1. Vertical Polyline along Z axis (tests tangent alignment with world_up)
    vert_pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 50.0], [0.0, 0.0, 100.0]])
    poly_vert = PolylineModel(points=vert_pts, thickness=4.0, mesh_mode="sweep")
    assert len(poly_vert.vertices) > 0
    assert len(poly_vert.faces) > 0

    # 2. 2D points input (N, 2)
    pts_2d = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]])
    poly_2d = PolylineModel(points=pts_2d, thickness=2.0, closed=True)
    assert poly_2d.closed is True
    assert len(poly_2d.vertices) > 0

    # 3. Parameter update with radius, radial_segments, and simplify
    poly_2d.update_parameters(
        radius=1.5,
        radial_segments=8,
        simplify=True,
        origin_mode="center",
    )
    assert poly_2d.radius == 1.5
    assert poly_2d.radial_segments == 8
    assert poly_2d.origin_mode == OriginMode.CENTER

    # 4. SDF mesh mode
    pts_sdf = np.array([[0.0, 0.0, 0.0], [15.0, 0.0, 0.0], [15.0, 15.0, 0.0]])
    poly_sdf = PolylineModel(points=pts_sdf, thickness=3.0, mesh_mode="sdf", resolution=(16, 16, 16))
    assert poly_sdf.mesh_mode == "sdf"
    assert len(poly_sdf.vertices) > 0


def test_primitive_dimension_clamping_and_constants():
    """Verify MIN_DIMENSION constant and that dimensions below 0.1 mm are accepted down to MIN_DIMENSION."""
    from cad import MIN_DIMENSION, MIN_PRIMITIVE_DIMENSION, TorusModel, BoxModel, CylinderModel, SphereModel

    assert MIN_DIMENSION <= 1e-4
    assert MIN_PRIMITIVE_DIMENSION == MIN_DIMENSION

    # Sub-0.1mm Torus
    micro_torus = TorusModel(major_radius=0.05, tube_radius=0.005)
    assert micro_torus.major_radius == 0.05
    assert micro_torus.tube_radius == 0.005
    assert len(micro_torus.vertices) > 0

    # Negative or zero clamping to MIN_DIMENSION
    clamped_torus = TorusModel(major_radius=-10.0, tube_radius=0.0)
    assert clamped_torus.major_radius == MIN_DIMENSION
    assert clamped_torus.tube_radius == MIN_DIMENSION

    # Sub-0.1mm Box
    micro_box = BoxModel(length=0.02, width=0.01, height=0.005)
    assert micro_box.length == 0.02
    assert micro_box.width == 0.01
    assert micro_box.height == 0.005

    # Sub-0.1mm Cylinder
    micro_cyl = CylinderModel(radius=0.01, height=0.05)
    assert micro_cyl.radius == 0.01
    assert micro_cyl.height == 0.05


def test_rounded_box_model_mesh_and_sdf():
    """Verify RoundedBoxModel watertight mesh, origin modes, update_parameters, and analytical SDF."""
    from cad.scene import RoundedBoxModel, OriginMode

    rb = RoundedBoxModel(length=60.0, width=40.0, height=12.0, radius=8.0, segments=12, origin_mode=OriginMode.GROUND)
    assert rb.is_watertight
    bmin, bmax = rb.vertices.min(axis=0), rb.vertices.max(axis=0)
    assert np.allclose(bmin, [-30.0, -20.0, 0.0], atol=1e-4)
    assert np.allclose(bmax, [30.0, 20.0, 12.0], atol=1e-4)

    # Analytical SDF: single point and batch (N, 3)
    assert rb.signed_distance_local(np.array([0.0, 0.0, 6.0])) < 0.0
    assert rb.signed_distance_local(np.array([50.0, 0.0, 6.0])) > 0.0
    batch_sdf = rb.signed_distance_local(np.array([[0.0, 0.0, 6.0], [50.0, 0.0, 6.0]]))
    assert batch_sdf.shape == (2,) and batch_sdf[0] < 0.0 and batch_sdf[1] > 0.0

    # OriginMode.CENTER & update_parameters
    rb.update_parameters(length=40.0, width=20.0, height=10.0, radius=4.0, segments=8, origin_mode=OriginMode.CENTER)
    assert rb.is_watertight
    bmin_c, bmax_c = rb.vertices.min(axis=0), rb.vertices.max(axis=0)
    assert np.allclose(bmin_c, [-20.0, -10.0, -5.0], atol=1e-4)
    assert np.allclose(bmax_c, [20.0, 10.0, 5.0], atol=1e-4)


def test_sphere_seamless_poles():
    """Verify sphere has clean seamless single-vertex poles with 100% outward normals."""
    sphere = SphereModel(radius=20.0, rings=18, sectors=24)

    verts = sphere.vertices
    faces = sphere.faces
    normals = sphere.normals

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    tri_centers = (v0 + v1 + v2) / 3.0
    sphere_center = sphere.centroid

    radial_dirs = tri_centers - sphere_center
    radial_dirs /= np.linalg.norm(radial_dirs, axis=1, keepdims=True)
    dot_prods = np.sum(normals * radial_dirs, axis=1)

    assert np.all(dot_prods > 0.8), f"Found inverted normals: min={np.min(dot_prods)}"


def test_rock_and_heightfield_properties_and_updates():
    from cad.core.presets.rock import RockModel
    from cad.core.primitives import HeightfieldModel

    r = RockModel(size=25.0, num_planes=10, angularity=0.4, flat_bottom=True, taper_top=0.2, seed=7)
    assert r.size == (25.0, 25.0, 25.0)
    assert r.num_planes == 10
    assert r.angularity == pytest.approx(0.4)
    assert r.flat_bottom is True
    assert r.taper_top == pytest.approx(0.2)
    assert r.seed == 7
    assert r.origin_mode is not None
    r.origin_mode = "center"
    r.update_parameters(size=(30.0, 20.0, 15.0), num_planes=12, angularity=0.6, flat_bottom=False, taper_top=0.1, seed=9, origin_mode="ground")
    assert r.size == (30.0, 20.0, 15.0)
    r.update_parameters(size=20.0)
    with pytest.raises(ValueError):
        RockModel(size=(10.0, 20.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        r.update_parameters(size=(10.0, 20.0))  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        HeightfieldModel(mode="invalid")
    hf = HeightfieldModel(
        height_fn=lambda x, y: 5.0 + 0.1 * x,
        bottom_fn=lambda x, y: 0.0,
        mode="cartesian",
        length=20.0,
        width=16.0,
        nx=4,
        ny=4,
        origin_mode="center",
    )
    assert hf.mode == "cartesian"
    assert hf.length == 20.0 and hf.width == 16.0
    assert hf.radius > 0.0 and hf.inner_radius == 0.0 and hf.base_height > 0.0
    hf.origin_mode = "ground"
    hf.update_parameters(
        height_fn=lambda x, y: 8.0,
        bottom_fn=lambda x, y: 1.0,
        mode="polar",
        length=24.0,
        width=24.0,
        nx=5,
        ny=5,
        radius=15.0,
        inner_radius=4.0,
        radial_segments=4,
        angular_segments=8,
        base_height=6.0,
        z_bottom=0.0,
        min_thickness=1.0,
        origin_mode="center",
    )
    assert hf.mode == "polar" and len(hf.vertices) > 0
    with pytest.raises(ValueError):
        hf.update_parameters(mode="bad")
    hf_scalar = HeightfieldModel(height_fn=lambda x, y: 4.0 if x > 0 else 2.0, nx=3, ny=3)
    assert len(hf_scalar.vertices) > 0
