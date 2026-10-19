"""
Boundary Conditions & Defensive Fallback Test Suite:
Exhaustive verification of mathematical boundary conditions, zero-norm singularities,
degenerate geometries, fallback error handling, and robust exception recovery across:
- core/modeling (operations, features, remesh, engineering, modifiers, assembly)
- core/geometry & primitives (object, polyline, text, primitives, stl_helper)
- core/rendering & spatial (camera, grid, measure, exporter, gl_preview, raycast, sdf)
All tests execute strictly headless without OpenGL contexts or GUI windows.
"""

from __future__ import annotations
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

CAD_DIR = Path(__file__).resolve().parent.parent
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

from cad.core.geometry.object import MeshObject, ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.geometry.enums import OriginMode
from cad.core.primitives.primitives import BoxModel
from cad.core.modeling.sketch import Sketch2D
from cad.core.modeling.operations import ExtrusionModel, RevolveModel, SweepModel, LoftModel
from cad.core.modeling.features import Feature, CutFeature, AddFeature
from cad.core.rendering.gl_preview import OpenGLOffscreenRenderer
from cad.core.modeling.remesh import MeshSimplifier, HAS_PYVISTA
from shapely.geometry import Polygon


# ==============================================================================
# 1. Operations Edge Cases
# ==============================================================================

def test_operations_edge_cases():
    s = Sketch2D.rectangle(20, 20)
    ext = ExtrusionModel(sketch=s, height=10)

    # update_parameters
    ext.update_parameters(sketch=s, height=15, taper_angle=5.0, both_directions=True, origin_mode="center")
    assert ext.height == 15.0

    # Extrusion with empty/invalid polygon list
    empty_sketch = Sketch2D()
    empty_ext = ExtrusionModel(sketch=empty_sketch, height=10)
    assert len(empty_ext.vertices) == 0

    # Extrusion with invalid polygon that buffers to empty
    bad_poly = Polygon()
    bad_sketch = Sketch2D()
    bad_sketch._polygons = [bad_poly]
    bad_ext = ExtrusionModel(sketch=bad_sketch, height=10)
    assert len(bad_ext.vertices) == 0

    # Revolve with degenerate geometry causing trimesh revolve failure
    rev_sketch = Sketch2D()
    rev_sketch._polygons = [Polygon([(0, 0), (1, 1), (0, 0)])]  # Degenerate line polygon
    rev = RevolveModel(sketch=rev_sketch, angle_deg=360, axis="X")
    assert len(rev.vertices) == 0

    # SweepModel with path object having .points or .points_3d
    class PathObj:
        points = np.array([[0, 0, 0], [0, 0, 10], [0, 10, 10]], dtype=np.float32)
    sw = SweepModel(sketch=s, path=PathObj())
    assert len(sw.vertices) > 0

    class Path3DObj:
        points_3d = np.array([[0, 0, 0], [10, 0, 0]], dtype=np.float32)
    sw2 = SweepModel(sketch=s, path=Path3DObj())
    assert len(sw2.vertices) > 0

    # SweepModel path setter and empty path
    sw2.path = np.array([[0, 0, 0]], dtype=np.float32)  # < 2 points
    assert len(sw2.vertices) == 0

    # LoftModel negative volume face inversion
    s1 = Sketch2D.circle(radius=10.0)
    s2 = Sketch2D.circle(radius=5.0)
    loft = LoftModel(sections=[s1, s2], heights=[0.0, 10.0])
    assert len(loft.vertices) > 0
    assert len(loft.faces) > 0


# ==============================================================================
# 2. Features Edge Cases
# ==============================================================================

def test_features_edge_cases():
    class DummyFeature(Feature):
        def apply(self, current_body):
            return current_body

    # Feature.to_dict with numpy array and custom object
    feat = DummyFeature(
        name="CustomFeat",
        feature_type="Custom",
        parameters={"arr": np.array([1, 2, 3]), "obj": object(), "val": 42}
    )
    d = feat.to_dict()
    assert d["parameters"]["arr"] == [1, 2, 3]
    assert isinstance(d["parameters"]["obj"], str)
    assert d["parameters"]["val"] == 42

    # CutFeature with None body and None tool
    cut = CutFeature(name="CutTest", tool=None)
    res_none = cut.apply(None)
    assert isinstance(res_none, CADPart)

    box = BoxModel(length=20, width=20, height=20)
    res_same = cut.apply(box)
    assert res_same is box

    # CutFeature with tool raising exception on update_parameters
    class BadTool(BoxModel):
        def update_parameters(self, **kwargs):
            raise RuntimeError("Update failure")
        @property
        def bad_attr(self):
            raise RuntimeError("Attr failure")

    bad_tool = BadTool(length=5, width=5, height=5)
    cut_bad = CutFeature(name="CutBad", tool=bad_tool, custom_param=123)
    res_cut = cut_bad.apply(box)
    assert res_cut is not None

    # AddFeature with None body and None tool
    add = AddFeature(name="AddTest", tool=None)
    res_add_none = add.apply(None)
    assert isinstance(res_add_none, CADPart)
    res_add_same = add.apply(box)
    assert res_add_same is box

    # AddFeature with bad tool
    add_bad = AddFeature(name="AddBad", tool=bad_tool, custom_param=456)
    res_add = add_bad.apply(box)
    assert res_add is not None


# ==============================================================================
# 3. Geometry & MeshObject Edge Cases
# ==============================================================================

def test_geometry_object_edge_cases():
    obj = MeshObject(name="EdgeObj")

    # 1. is_watertight exception safety
    with patch("trimesh.Trimesh", side_effect=RuntimeError("Trimesh error")):
        assert obj.is_watertight is False

    # 2. Rotation setter with 4-element quaternion
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    obj.rotation = quat
    assert obj.quaternion is not None
    assert obj.rotation_quaternion is not None
    obj.rotation_quaternion = quat

    # 3. surface_area and volume on empty object
    assert obj.surface_area == 0.0
    assert obj.volume == 0.0

    # 4. signed_distance_local with 1D point
    assert obj.signed_distance_local(np.array([1.0, 2.0, 3.0])) == 0.0

    # 5. get_vertices, get_normals, get_vertex_normals with parent_transform
    box = BoxModel(length=10, width=10, height=10)
    T = np.eye(4, dtype=np.float32)
    v = box.get_vertices(parent_transform=T)
    n = box.get_normals(parent_transform=T)
    vn = box.get_vertex_normals(parent_transform=T)
    assert len(v) > 0 and len(n) > 0 and len(vn) > 0

    # 6. ObjectGroup.add child with old parent whose remove throws exception
    p1 = ObjectGroup("Parent1")
    p2 = ObjectGroup("Parent2")
    child = BoxModel(length=5, width=5, height=5)
    p1.add(child)
    with patch.object(p1, "remove", side_effect=RuntimeError("Remove error")):
        p2.add(child)
    assert child in p2.children

    # 7. ObjectGroup with None child in children list
    grp = ObjectGroup("NoneGroup")
    grp.children.append(None)
    assert len(grp.get_vertices()) == 0
    assert len(grp.get_normals()) == 0
    assert len(grp.get_vertex_normals()) == 0

    # Cached normals and vertex normals
    grp.add(box)
    _ = grp.get_normals()
    assert grp.get_normals() is not None  # Cached path
    _ = grp.get_vertex_normals()
    assert grp.get_vertex_normals() is not None  # Cached path

    # 8. CADPart.rebuild with body attachments
    part = CADPart(name="RebuildPart")
    res_mock = MagicMock()
    res_mock.vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    res_mock.faces = np.array([[0, 1, 2]], dtype=np.int32)
    mock_base = MagicMock()
    res_mock.base_object = mock_base

    part._feature_tree = MagicMock()
    part._feature_tree.__len__.return_value = 1
    part._feature_tree.evaluate.return_value = res_mock
    part.rebuild()
    assert part.base_object is mock_base


# ==============================================================================
# 4. GL Preview Edge Cases
# ==============================================================================

def test_gl_preview_edge_cases():
    gl = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl._lock = MagicMock()
    gl.width = 400
    gl.height = 300
    gl._cached_model_ref = None
    gl.window = None

    # 1. update_geometry edge cases
    ld = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    gl.update_geometry(None, ld)  # model is None
    assert gl._cached_model_ref is None

    class BadGeomModel:
        @property
        def vertices(self):
            raise RuntimeError("Vertices boom")
    gl.update_geometry(BadGeomModel(), ld)

    class EmptyGeomModel:
        vertices = np.empty((0, 3))
        faces = np.empty((0, 3))
        normals = np.empty((0, 3))
    gl.update_geometry(EmptyGeomModel(), ld)

    class InvalidFacesModel:
        vertices = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 999]], dtype=np.int32)  # Index 999 >= 2
        normals = None
        color = (255, 0, 0, 255)
    gl.update_geometry(InvalidFacesModel(), ld)

    # Normal model without normals and without face_colors
    class NoNormalsModel:
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        normals = None
        color = (200, 100, 50, 255)
    gl.update_geometry(NoNormalsModel(), ld)
    assert gl._vertex_count == 3

    # 2. draw_bounding_box edge cases
    gl.draw_bounding_box(None)  # None check

    class BadBBoxModel:
        @property
        def bounding_box(self):
            raise RuntimeError("Bbox boom")
    gl.draw_bounding_box(BadBBoxModel())

    class NoneBBoxModel:
        bounding_box = None
    gl.draw_bounding_box(NoneBBoxModel())

    class NanBBoxModel:
        bounding_box = (np.array([np.nan, 0, 0]), np.array([0, 0, 0]), np.array([0, 0, 0]))
    gl.draw_bounding_box(NanBBoxModel())

    class ZeroBBoxModel:
        bounding_box = (np.array([0, 0, 0]), np.array([0, 0, 0]), np.array([0, 0, 0]))
    gl.draw_bounding_box(ZeroBBoxModel())

    # 3. cleanup exception safety
    gl.window = MagicMock()
    gl.fbo = 1
    gl.color_tex = 2
    gl.depth_rbo = 3
    with patch("cad.core.rendering.gl_preview.glfw.make_context_current", side_effect=RuntimeError("GLFW err")):
        with patch("cad.core.rendering.gl_preview.glDeleteFramebuffers") as mock_fbo, \
             patch("cad.core.rendering.gl_preview.glDeleteTextures") as mock_tex, \
             patch("cad.core.rendering.gl_preview.glDeleteRenderbuffers") as mock_rbo, \
             patch("cad.core.rendering.gl_preview.glDeleteBuffers") as mock_vbo:
            gl.cleanup()
            assert not mock_fbo.called
            assert not mock_tex.called
            assert not mock_rbo.called
            assert not mock_vbo.called
    assert gl.window is None


# ==============================================================================
# 5. Remesh Edge Cases
# ==============================================================================

def test_remesh_remaining_edge_cases():
    import cad.core.modeling.remesh as remesh_mod

    # 1. _VTKProgressMonitor
    if hasattr(remesh_mod, "_VTKProgressMonitor"):
        pm_mock = MagicMock()
        pm_mock.enabled = True
        caller_mock = MagicMock()
        caller_mock.GetProgress.return_value = 0.5
        algo_mock = MagicMock()
        algo_mock.AddObserver.return_value = 123

        mon = remesh_mod._VTKProgressMonitor(algo_mock)
        mon.pm = pm_mock
        mon.__enter__()
        # Trigger progress callback
        cb = algo_mock.AddObserver.call_args[0][1]
        cb(caller_mock, None)
        assert mon._last_pct == 50

        # Caller error
        caller_bad = MagicMock()
        caller_bad.GetProgress.side_effect = RuntimeError("Prog error")
        cb(caller_bad, None)

        # AddObserver error
        algo_err = MagicMock()
        algo_err.AddObserver.side_effect = RuntimeError("Observer error")
        mon2 = remesh_mod._VTKProgressMonitor(algo_err)
        mon2.__enter__()

        # RemoveObserver error
        algo_rem_err = MagicMock()
        algo_rem_err.RemoveObserver.side_effect = RuntimeError("Remove error")
        mon._tag = 999
        mon.algorithm = algo_rem_err
        mon.__exit__()

    # 2. clean_mesh edge cases
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    out_v, out_f = MeshSimplifier.clean_mesh(v, f)
    assert len(out_v) > 0 and len(out_f) > 0

    # PyVista clean_mesh exception fallback to CustomMeshSimplifier.clean_mesh
    if HAS_PYVISTA:
        with patch("pyvista.PolyData", side_effect=RuntimeError("PV clean fail")):
            cv, cf = MeshSimplifier.clean_mesh(v, f)
            assert len(cv) > 0

    # 3. Static delegation methods
    dup_f = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    res_f = MeshSimplifier._remove_duplicate_faces(dup_f)
    assert len(res_f) == 1

    normals, d = MeshSimplifier._compute_face_planes(v, f)
    assert len(normals) == len(f)

    clusters = MeshSimplifier._cluster_coplanar_faces(v, f, normals, d, 5.0, 0.01)
    assert len(clusters) > 0

    # 4. simplify reduction <= 0 or faces <= 12
    s = MeshSimplifier()
    sv, sf = s.simplify(v, f, target_reduction=0.0)
    assert len(sv) == len(v)

    # 5. simplify with method not DECIMATE or DECIMATE_PRO
    sv2, sf2 = s.simplify(v, f, target_reduction=0.5, method="unknown")
    assert len(sv2) > 0


# ==============================================================================
# 6. Primitives Remaining Edge Cases
# ==============================================================================

def test_primitives_remaining_edge_cases():
    from cad.core.primitives.primitives import ConeModel, WedgeModel, RegularPrismModel

    # 1. BoxModel subdivide with 3-tuple resolution and 0 resolution
    b = BoxModel(length=10, width=10, height=10, subdivide=True, mesh_resolution=(2, 3, 4))
    assert len(b.vertices) > 8
    b.update_parameters(subdivide=True, mesh_resolution=0)
    assert len(b.vertices) > 8

    # 2. ConeModel height and segments property getters
    cone = ConeModel(base_radius=5.0, height=12.0, segments=18)
    assert cone.height == 12.0
    assert cone.segments == 18

    # 3. WedgeModel update_parameters origin_mode
    wedge = WedgeModel(dx=10, dy=10, dz=10)
    wedge.update_parameters(origin_mode="ground")
    assert wedge.origin_mode.value == "ground"

    # 4. RegularPrismModel update_parameters origin_mode
    prism = RegularPrismModel(sides=5, radius=5, height=10)
    prism.update_parameters(origin_mode="ground")
    assert prism.origin_mode.value == "ground"


# ==============================================================================
# 7. Grid and Camera Remaining Edge Cases
# ==============================================================================

def test_grid_and_camera_remaining_edge_cases():
    from cad.core.rendering.grid import ViewportGrid
    from cad.core.rendering.camera import FlyingCamera

    # 1. Grid with invalid plane
    grid = ViewportGrid()
    grid.plane = "INVALID"
    cam = FlyingCamera()
    # render should hit if not lines: return
    grid.render(camera=cam, view_width=800, view_height=600, drawlist_tag="tag")

    # 2. FlyingCamera.up when forward and right cross norm <= 1e-6
    cam.world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    with patch.object(FlyingCamera, "right", new_callable=lambda: property(lambda self: np.zeros(3, dtype=np.float32))):
        u = cam.up
        assert np.allclose(u, cam.world_up)

    # 3. FlyingCamera.reset_view with center=None
    cam.reset_view(center=None, extent=25.0)
    assert np.allclose(cam.target, [0.0, 0.0, 10.0])

    # 4. screen_point_to_ray when world_dir norm <= 1e-8
    with patch.object(FlyingCamera, "forward", new_callable=lambda: property(lambda self: np.zeros(3, dtype=np.float32))):
        with patch.object(FlyingCamera, "right", new_callable=lambda: property(lambda self: np.zeros(3, dtype=np.float32))):
            with patch.object(FlyingCamera, "up", new_callable=lambda: property(lambda self: np.zeros(3, dtype=np.float32))):
                _, w_dir = cam.screen_point_to_ray(0, 0, 800, 600)
                assert np.allclose(w_dir, [0, 0, 0])


# ==============================================================================
# 8. Measure and Exporter Remaining Edge Cases
# ==============================================================================

def test_measure_and_exporter_remaining_edge_cases(tmp_path):
    import io
    from cad.core.rendering.measure import Measurement, MeasurementTool
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.io.exporter import CADExporter
    from cad.core.geometry.object import MeshObject

    # 1. Measurement point2 and full_label
    p1 = np.array([0, 0, 0], dtype=np.float32)
    p2 = np.array([10, 20, 30], dtype=np.float32)
    m = Measurement(p1, p2)
    assert np.allclose(m.point2, p2)
    assert "ΔX:10.0" in m.full_label

    # 2. MeasurementTool snap_to_vertex edge cases
    tool = MeasurementTool()
    cam = FlyingCamera()
    # Empty vertices child
    empty_obj = MeshObject(name="Empty")
    pt, snapped = tool.snap_to_vertex((100, 100), cam, 800, 600, model=empty_obj)
    assert not snapped

    # Vertices too far from screen_pos
    box = BoxModel(length=2, width=2, height=2)
    pt2, snapped2 = tool.snap_to_vertex((-9999, -9999), cam, 800, 600, model=box, pixel_threshold=1.0)
    assert not snapped2 and pt2 is None

    # 3. CADExporter edge cases
    # 2D export with bytes data
    sketch = Sketch2D.rectangle(10, 10)
    out_dxf = tmp_path / "test.dxf"
    with patch.object(CADExporter, "_export_2d", return_value=b"fake_dxf_bytes"):
        res_p = CADExporter.export(sketch, out_dxf, file_format="dxf")
        assert res_p.read_bytes() == b"fake_dxf_bytes"

    # 3D export with file-like data
    out_obj = tmp_path / "test.obj"
    with patch("trimesh.Trimesh.export", return_value=io.BytesIO(b"obj_data")):
        CADExporter.export(box, out_obj, file_format="obj")
        assert out_obj.read_bytes() == b"obj_data"

    # export_to_bytes with custom object falling back to bytes(res)
    with patch("trimesh.Trimesh.export", return_value=bytearray(b"raw_bytes")):
        b_res = CADExporter.export_to_bytes(box, file_format="stl")
        assert b_res == b"raw_bytes"

    # _export_2d with section having neither to_2D nor to_planar
    class DummySection:
        def export(self, file_type):
            return b"dummy_section"
    with patch("trimesh.Trimesh.section", return_value=DummySection()):
        s_res = CADExporter._export_2d(box, fmt="dxf", slice_z=0.0)
        assert s_res == b"dummy_section"


# ==============================================================================
# 9. Engineering and Modifiers Remaining Edge Cases
# ==============================================================================

def test_engineering_and_modifiers_remaining_edge_cases():
    from cad.core.modeling.engineering import _align_vector_transform, create_hole_tool, create_shell
    from cad.core.modeling.modifiers import circular_pattern, align_objects

    # 1. _align_vector_transform with zero source or target vector
    T1 = _align_vector_transform([0, 0, 0], [1, 0, 0], [0, 0, 0])
    assert T1.shape == (3, 4)
    T2 = _align_vector_transform([1, 0, 0], [0, 0, 0], [0, 0, 0])
    assert T2.shape == (3, 4)

    # 2. create_hole_tool with explicit diameter
    hole = create_hole_tool(diameter=6.0, depth=10.0)
    assert len(hole.vertices) > 0

    # 3. create_shell with open_face_dir zero norm
    b = BoxModel(length=10, width=10, height=10)
    shell = create_shell(b, thickness=1.0, open_face_dir=(0, 0, 0))
    assert len(shell.vertices) > 0

    # 4. circular_pattern with axis="x" and rotate_children=True
    grp = circular_pattern(b, count=3, radius=10.0, axis="x", rotate_children=True)
    assert len(grp.children) == 3

    # 5. align_objects with "max" and unknown mode
    b1 = BoxModel(length=10, width=10, height=10)
    b2 = BoxModel(length=5, width=5, height=5)
    delta = align_objects(b1, b2, align_x="max", align_y="unknown")
    assert delta is not None


# ==============================================================================
# 10. Assembly Remaining Edge Cases
# ==============================================================================

def test_assembly_remaining_edge_cases():
    from cad.core.modeling.assembly import Assembly, ParallelMate

    # 1. ParallelMate non-collinear angle (dot between -1 and 1)
    b1 = BoxModel(length=10, width=10, height=10)
    b2 = BoxModel(length=10, width=10, height=10)
    mate = ParallelMate(
        part_a=b1,
        part_b=b2,
        dir_a=(1.0, 0.0, 0.0),
        dir_b=(0.7071, 0.7071, 0.0),
    )
    rot, trans = mate.solve_relative_transform()
    assert rot.shape == (3, 3)

    # 2. Assembly solve_constraints with grounded_part=None
    asm = Assembly("AsmTest")
    asm.add_part(b1)
    asm.add_part(b2)
    asm.grounded_part = None
    asm.solve_constraints()
    assert asm.grounded_part is b1

    # 3. _compute_default_explode_vectors with empty parts
    empty_asm = Assembly("EmptyAsm")
    empty_asm._compute_default_explode_vectors()

    # 4. _compute_default_explode_vectors with bbox None and centroid overlap
    b_empty = MeshObject("EmptyMesh")
    asm2 = Assembly("Asm2")
    asm2.add_part(b1)
    asm2.add_part(b_empty)
    asm2._compute_default_explode_vectors()
    assert b_empty.name in asm2._explode_vectors

    # 5. set_exploded_ratio with part not in _solved_poses
    b3 = BoxModel(length=5, width=5, height=5)
    asm.add_part(b3)
    asm.set_exploded_ratio(0.5)
    assert b3.name in asm._solved_poses


# ==============================================================================
# 11. Polyline and Text Remaining Edge Cases
# ==============================================================================

def test_polyline_and_text_remaining_edge_cases():
    from cad.core.primitives.polyline import PolylineModel
    from cad.core.primitives.text import TextModel, get_system_fonts_map, resolve_font_path

    # 1. PolylineModel 1D points and 2D Nx2 points setter
    poly_1d = PolylineModel(points=np.array([0, 0, 0, 10, 0, 0], dtype=np.float32))
    assert len(poly_1d.local_points) == 2
    poly_1d.points = np.array([[0, 0], [10, 10]], dtype=np.float32)
    assert poly_1d.capped in (True, "round")
    poly_1d.mesh_mode = "sdf"
    assert poly_1d.mesh_mode == "sdf"

    # 2. total_length with empty vecs
    poly_empty = PolylineModel.__new__(PolylineModel)
    poly_empty._segment_vecs = np.empty((0, 3), dtype=np.float32)
    assert poly_empty.total_length == 0.0

    # 3. distance_to_core and signed_distance_local with empty segments
    poly_empty._segment_starts = np.empty((0, 3), dtype=np.float32)
    assert poly_empty.distance_to_core(np.array([0, 0, 0])) == 0.0
    poly_empty._closed = False
    poly_empty._capped = "flat"
    poly_empty._local_points = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    poly_empty._radius = 1.0
    assert poly_empty.signed_distance_local(np.array([0, 0, 0])) == 0.0

    # 4. signed_distance_gradient_local with is_flat=True and point on core
    poly_flat = PolylineModel(points=[[0, 0, 0], [10, 0, 0]], capped="flat", closed=False)
    grad_flat = poly_flat.signed_distance_gradient_local(np.array([5.0, 1.0, 0.0]))
    assert len(grad_flat) == 3
    # Point directly on core line
    poly_round = PolylineModel(points=[[0, 0, 0], [10, 0, 0]], capped="round")
    grad_on_core = poly_round.signed_distance_gradient_local(np.array([5.0, 0.0, 0.0]))
    assert np.allclose(grad_on_core, [0.0, 0.0, 1.0])

    # 5. TextModel get_system_fonts_map entry with non-existent fname
    class MockFontEntry:
        name = "FakeFont"
        fname = "C:\\non_existent_path\\fake.ttf"
    with patch("matplotlib.font_manager.fontManager.ttflist", [MockFontEntry()]):
        fonts = get_system_fonts_map()
        assert isinstance(fonts, dict)

    # 6. resolve_font_path with findfont returning valid file
    with patch("matplotlib.font_manager.findfont", return_value=__file__):
        p = resolve_font_path("UniqueCustomFont")
        assert p == __file__

    # 7. TextModel signed_distance_local when grid is None
    txt = TextModel("CAD", font_size=10)
    txt._sdf_2d_grid = None
    assert txt.signed_distance_local(np.array([0, 0, 0])) == 0.0

    # 8. TextModel construct_mesh with simplifier failure
    txt_s = TextModel("A", font_size=10)
    with patch("cad.core.modeling.remesh.MeshSimplifier.simplify", side_effect=RuntimeError("Simp error")):
        txt_s.construct_mesh(simplify=True)
    assert len(txt_s.vertices) > 0


# ==============================================================================
# 12. Printability and Scratchpad Remaining Edge Cases
# ==============================================================================

def test_printability_and_scratchpad_remaining_edge_cases():
    from cad.core.analysis.printability import PrinterBedSpec, PRINTER_PRESETS, analyze_printability, find_optimal_print_orientation
    from cad.core.scratchpad.scratchpad import SceneScratchpad, DrawStroke
    import trimesh

    # 1. PrinterBedSpec invalid from_name_or_dimensions falls back to first preset
    default_preset = next(iter(PRINTER_PRESETS.values()))
    spec = PrinterBedSpec.from_name_or_dimensions("bad_string_format")
    assert spec.size_x == default_preset.size_x
    spec2 = PrinterBedSpec.from_name_or_dimensions("badxbadxbad")
    assert spec2.size_x == default_preset.size_x

    # 2. analyze_printability non-watertight mesh and thin wall
    open_mesh = trimesh.creation.box(extents=[10, 10, 0.5])
    open_mesh.faces = open_mesh.faces[:-1]
    rep = analyze_printability(open_mesh, min_wall_thickness=1.5)
    assert not rep.is_watertight
    assert any("NOT watertight" in w for w in rep.warnings)

    # 3. find_optimal_print_orientation exception in candidate rotations
    b = BoxModel(length=10, width=10, height=10)
    with patch("cad.core.analysis.printability.Rotation.from_rotvec", side_effect=RuntimeError("Rot error")):
        _, opt_part, _ = find_optimal_print_orientation(b)
        assert opt_part is not None

    # 4. SceneScratchpad edge cases
    pad = SceneScratchpad()
    pad.is_enabled = True

    # Empty stroke in annotations summary
    empty_stroke = DrawStroke(1, (255, 0, 0, 255), 2.0)
    pad.strokes.append(empty_stroke)

    # Stroke with 4 points for SVD normal calculation and custom annotations hook
    s4 = DrawStroke(2, (255, 255, 0, 255), 2.0)
    s4.add_point((0, 0), np.array([0, 0, 0], dtype=np.float32))
    s4.add_point((10, 0), np.array([10, 0, 0], dtype=np.float32))
    s4.add_point((10, 10), np.array([10, 10, 0], dtype=np.float32))
    s4.add_point((0, 10), np.array([0, 10, 0], dtype=np.float32))
    pad.strokes.append(s4)

    class MockScene:
        def get_semantic_annotations(self, stroke):
            raise RuntimeError("Annotation hook err")
    summary = pad.get_annotations_summary(active_scene=MockScene())
    assert len(summary["strokes"]) == 1

    # on_mouse_drag and on_mouse_up when not drawing
    pad.is_drawing = False
    assert pad.on_mouse_drag((10, 10), None, 800, 600) is False
    pad.on_mouse_up()  # No-op

    # render when dpg item does not exist
    with patch("cad.core.scratchpad.scratchpad.dpg.does_item_exist", return_value=False):
        pad.render(camera=MagicMock(), view_width=800, view_height=600, drawlist_tag="non_existent")


# ==============================================================================
# 13. SDF and Raycast Remaining Edge Cases
# ==============================================================================

def test_sdf_and_raycast_remaining_edge_cases():
    from cad.core.spatial.raycast import collect_leaf_mesh_objects, raycast_camera_plane
    from cad.core.sdf.sdf import SDFGroup, merge_to_sdf_group
    from cad.core.primitives.primitives import SphereModel
    from cad.core.rendering.camera import FlyingCamera

    # 1. raycast collect_leaf_mesh_objects with construct_mesh failure & child without get_child_transform
    class BadConstructNode(MeshObject):
        def construct_mesh(self):
            raise RuntimeError("Construct boom")
    bad_node = BadConstructNode("BadNode")
    leaves = collect_leaf_mesh_objects(bad_node)
    assert len(leaves) == 1

    class CustomGroup:
        children = [None, BoxModel(length=5, width=5, height=5)]
        transform_matrix = np.eye(4, dtype=np.float32)
    grp_leaves = collect_leaf_mesh_objects(CustomGroup())
    assert len(grp_leaves) == 1

    # 2. raycast_camera_plane t < near_clip
    cam = FlyingCamera()
    cam.eye = np.array([0.0, 0.0, 100.0], dtype=np.float32)
    cam.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cam.near_clip = 10.0
    hit_pt = raycast_camera_plane(
        ray_origin=np.array([0.0, 0.0, 100.0], dtype=np.float32),
        ray_dir=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        camera=cam,
        ref_point=np.array([0.0, 0.0, 95.0], dtype=np.float32),
    )
    assert hit_pt is not None

    # 3. SDFGroup ground origin mode child transform & signed_distance_local
    b1 = BoxModel(length=10, width=10, height=10)
    sdf_grp = SDFGroup("SDFGround", objects=[b1], origin_mode=OriginMode.GROUND)
    sdf_grp._z_ground_offset = 5.0
    M = sdf_grp.get_child_transform()
    assert M[2, 3] != 0.0
    dist = sdf_grp.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert isinstance(dist, float)

    # 4. mesh_resolution / resolution property setters and getters
    sdf_grp._init_done = True
    sdf_grp.mesh_resolution = 32
    assert sdf_grp.resolution == 32
    sdf_grp.resolution = 40
    assert sdf_grp.mesh_resolution == 40
    sdf_grp.origin_mode = OriginMode.CENTER
    assert sdf_grp.origin_mode == OriginMode.CENTER

    # 5. SDFGroupChunkEvaluator with > 4 children and chunk_bbox
    spheres = [SphereModel(radius=8.0) for _ in range(6)]
    multi_sdf = SDFGroup("Multi", objects=spheres, resolution=16)
    multi_sdf.construct_mesh()
    assert len(multi_sdf.vertices) > 0

    # 6. to_mesh_object when not cached
    multi_sdf._mesh_cached = False
    m_obj = multi_sdf.to_mesh_object()
    assert m_obj.vertex_count > 0

    # 7. merge_to_sdf_group with custom callable, empty leaves, voxel_size
    empty_obj = MeshObject("Empty")
    res_sdf = merge_to_sdf_group(empty_obj, op=lambda d: d[0] if d else 0.0, voxel_size=2.0)
    assert res_sdf is not None


# ==============================================================================
# 14. GL Preview Full Edge Cases
# ==============================================================================

def test_gl_preview_full_edge_cases():
    import cad.core.rendering.gl_preview as gl_mod
    from cad.core.rendering.camera import FlyingCamera

    # 1. HAS_OPENGL=False
    with patch.object(gl_mod, "HAS_OPENGL", False):
        with pytest.raises(RuntimeError, match="PyOpenGL and glfw must be installed"):
            gl_mod.OpenGLOffscreenRenderer()

    # 2. _init_gl failures
    with patch("cad.core.rendering.gl_preview.glfw.init", return_value=False):
        with pytest.raises(RuntimeError, match="Failed to initialize GLFW"):
            r = gl_mod.OpenGLOffscreenRenderer.__new__(gl_mod.OpenGLOffscreenRenderer)
            r._init_gl()

    with patch("cad.core.rendering.gl_preview.glfw.init", return_value=True):
        with patch("cad.core.rendering.gl_preview.glfw.window_hint"):
            with patch("cad.core.rendering.gl_preview.glfw.create_window", return_value=None):
                with pytest.raises(RuntimeError, match="Failed to create offscreen GLFW"):
                    r = gl_mod.OpenGLOffscreenRenderer.__new__(gl_mod.OpenGLOffscreenRenderer)
                    r._init_gl()

    # 3. resize with same dimensions and with exception
    gl = gl_mod.OpenGLOffscreenRenderer.__new__(gl_mod.OpenGLOffscreenRenderer)
    gl._lock = MagicMock()
    gl.width, gl.height = 200, 200
    gl.window = None
    gl.resize(200, 200)  # No-op

    gl.window = MagicMock()
    gl.fbo = 1
    with patch("cad.core.rendering.gl_preview.glfw.make_context_current", side_effect=RuntimeError("Resize boom")):
        gl.resize(300, 300)

    # 4. render when window is None
    gl.window = None
    cam = FlyingCamera()
    assert gl.render(camera=cam, model=None) is None

    # 5. render with exception
    gl.window = MagicMock()
    gl.fbo = 1
    with patch("cad.core.rendering.gl_preview.glfw.make_context_current", side_effect=RuntimeError("Render boom")):
        with patch("cad.core.rendering.gl_preview.glBindFramebuffer"):
            assert gl.render(camera=cam, model=None) is None

    # 6. cleanup with valid GL handles
    gl.window = MagicMock()
    gl.fbo = 10
    gl.color_tex = 20
    gl.depth_rbo = 30
    with patch("cad.core.rendering.gl_preview.glfw.make_context_current"):
        with patch("cad.core.rendering.gl_preview.glDeleteFramebuffers"):
            with patch("cad.core.rendering.gl_preview.glDeleteTextures"):
                with patch("cad.core.rendering.gl_preview.glDeleteRenderbuffers"):
                    with patch("cad.core.rendering.gl_preview.glfw.destroy_window"):
                        gl.cleanup()
    assert gl.window is None
    assert gl.fbo is None


# ==============================================================================
# 15. STL Helper & Progress Remaining Edge Cases
# ==============================================================================

def test_stl_helper_and_progress_remaining_edge_cases(tmp_path):
    from cad.core.geometry.stl_helper import STLHelper
    from cad.core.common.progress import ProgressManager

    # 1. STLHelper binary export with os.fsync OSError
    box = BoxModel(length=10, width=10, height=10)
    stl_file = tmp_path / "test_sync.stl"
    with patch("os.fsync", side_effect=OSError("Not supported")):
        STLHelper.save_stl(stl_file, box.vertices, box.faces, binary=True)
    assert stl_file.exists()

    # 2. ProgressManager with rich progress start error
    with patch("cad.core.common.progress.Progress.start", side_effect=RuntimeError("Rich start err")):
        pm = ProgressManager(enabled=True, use_rich=True)
        assert pm.use_rich is False

    # 3. ProgressManager update description and unit without total
    pm2 = ProgressManager(enabled=True, use_rich=False, total=None)
    pm2.current = 10
    pm2.update(description="Phase 2", unit="items", message="running")

    # 4. ProgressManager rich stop exception
    pm3 = ProgressManager(enabled=True, use_rich=True)
    if pm3._rich_progress:
        with patch.object(pm3._rich_progress, "stop", side_effect=RuntimeError("Stop err")):
            pm3.close()


# ==============================================================================
# 16. GL Preview VBO and Context Restoration Edge Cases
# ==============================================================================

def test_gl_preview_vbo_and_context_restoration_edge_cases():
    import sys
    import OpenGL
    import cad.core.rendering.gl_preview as gl_mod
    from cad.core.primitives.primitives import BoxModel
    from cad.core.rendering.camera import FlyingCamera

    # 1. _get_current_native_context
    mock_glx = MagicMock()
    mock_glx.glXGetCurrentContext.return_value = 123
    mock_glx.glXGetCurrentDisplay.return_value = 1
    mock_glx.glXGetCurrentDrawable.return_value = 2

    mock_wgl = MagicMock()
    mock_wgl.wglGetCurrentContext.return_value = 456
    mock_wgl.wglGetCurrentDC.return_value = 3

    mock_egl = MagicMock()
    mock_egl.eglGetCurrentContext.return_value = 789
    mock_egl.eglGetCurrentDisplay.return_value = 4
    mock_egl.eglGetCurrentSurface.side_effect = [5, 6]
    mock_egl.EGL_DRAW = 10
    mock_egl.EGL_READ = 11

    with patch.dict(sys.modules, {"OpenGL.GLX": mock_glx, "OpenGL.WGL": mock_wgl, "OpenGL.EGL": mock_egl}):
        with patch.object(OpenGL, "GLX", mock_glx, create=True):
            assert gl_mod._get_current_native_context() == ("GLX", 1, 2, 123)

        mock_glx.glXGetCurrentContext.return_value = None
        with patch.object(OpenGL, "GLX", mock_glx, create=True), patch.object(OpenGL, "WGL", mock_wgl, create=True):
            assert gl_mod._get_current_native_context() == ("WGL", 3, 456)

        mock_wgl.wglGetCurrentContext.return_value = None
        with patch.object(OpenGL, "GLX", mock_glx, create=True), patch.object(OpenGL, "WGL", mock_wgl, create=True), patch.object(OpenGL, "EGL", mock_egl, create=True):
            assert gl_mod._get_current_native_context() == ("EGL", 4, 5, 6, 789)

        # All None or exceptions
        mock_glx.glXGetCurrentContext.side_effect = RuntimeError("glx boom")
        with patch.object(OpenGL, "GLX", mock_glx, create=True), patch.object(OpenGL, "WGL", None, create=True), patch.object(OpenGL, "EGL", None, create=True):
            assert gl_mod._get_current_native_context() is None

    # 2. _restore_native_context
    with patch("cad.core.rendering.gl_preview.glfw.make_context_current") as mock_glfw_current:
        # GLX
        with patch.dict(sys.modules, {"OpenGL.GLX": mock_glx}), patch.object(OpenGL, "GLX", mock_glx, create=True):
            mock_glx.glXGetCurrentContext.side_effect = None
            gl_mod._restore_native_context(("GLX", 1, 2, 123))
            mock_glx.glXMakeCurrent.assert_called_with(1, 2, 123)

        # WGL
        with patch.dict(sys.modules, {"OpenGL.WGL": mock_wgl}), patch.object(OpenGL, "WGL", mock_wgl, create=True):
            gl_mod._restore_native_context(("WGL", 3, 456))
            mock_wgl.wglMakeCurrent.assert_called_with(3, 456)

        # EGL
        with patch.dict(sys.modules, {"OpenGL.EGL": mock_egl}), patch.object(OpenGL, "EGL", mock_egl, create=True):
            gl_mod._restore_native_context(("EGL", 4, 5, 6, 789))
            mock_egl.eglMakeCurrent.assert_called_with(4, 5, 6, 789)

        # prev_glfw_win when saved is None
        win_dummy = MagicMock()
        gl_mod._restore_native_context(None, prev_glfw_win=win_dummy)
        mock_glfw_current.assert_any_call(win_dummy)

        # Exception in restore
        mock_glx.glXMakeCurrent.side_effect = RuntimeError("glx make current boom")
        with patch.dict(sys.modules, {"OpenGL.GLX": mock_glx}), patch.object(OpenGL, "GLX", mock_glx, create=True):
            gl_mod._restore_native_context(("GLX", 1, 2, 123))

    # 3. OpenGLOffscreenRenderer: _delete_vbos and invalidate_geometry
    gl = gl_mod.OpenGLOffscreenRenderer.__new__(gl_mod.OpenGLOffscreenRenderer)
    gl._lock = MagicMock()
    gl.width, gl.height = 100, 100
    gl.window = MagicMock()
    gl.fbo = 1
    gl.color_tex = 2
    gl.depth_rbo = 3
    gl._pixel_buffer = np.empty((100, 100, 4), dtype=np.float32)
    gl._cached_model_ref = None
    gl._vbo_supported = True
    gl._vbo_verts = 10
    gl._vbo_fill_colors = 11
    gl._vbo_wire_colors = 12
    gl._vbo_pure_wire_colors = 13
    gl._vbos_dirty = False

    with patch("cad.core.rendering.gl_preview.glDeleteBuffers") as mock_del:
        gl._delete_vbos()
        assert mock_del.call_count == 4
        assert gl._vbo_verts is None

    gl._vbo_verts = 10
    with patch("cad.core.rendering.gl_preview.glDeleteBuffers", side_effect=Exception("Del err")):
        gl._delete_vbos()
        assert gl._vbo_verts is None

    gl.invalidate_geometry()
    assert gl._vbos_dirty is True
    assert gl._cached_model_ref is None

    # 4. update_geometry with VBO creation and upload
    box = BoxModel(length=10, width=10, height=10)
    gl._vbo_supported = True
    with patch("cad.core.rendering.gl_preview.glGenBuffers", side_effect=[1, 2, 3, 4]):
        with patch("cad.core.rendering.gl_preview.glBindBuffer"):
            with patch("cad.core.rendering.gl_preview.glBufferData"):
                with patch("cad.core.rendering.gl_preview.glDeleteBuffers"):
                    gl.update_geometry(box, np.array([0, 0, 1], dtype=np.float32))
                    assert gl._vbo_verts == 1
                    assert gl._vbo_fill_colors == 2

    # VBO upload exception fallback (mock glDeleteBuffers to prevent macOS segfault when context is absent)
    gl._vbo_verts = None
    with patch("cad.core.rendering.gl_preview.glGenBuffers", return_value=1):
        with patch("cad.core.rendering.gl_preview.glBindBuffer"):
            with patch("cad.core.rendering.gl_preview.glBufferData", side_effect=Exception("Buffer err")):
                with patch("cad.core.rendering.gl_preview.glDeleteBuffers") as mock_del_fallback:
                    gl.update_geometry(box, np.array([0, 0, 1], dtype=np.float32))
                    assert gl._vbo_supported is False
                    assert mock_del_fallback.called

    # 5. render() passes: VBO vs client arrays across all modes
    cam = FlyingCamera()
    render_patches = {
        "glfw.make_context_current": MagicMock(),
        "cad.core.rendering.gl_preview.glBindFramebuffer": MagicMock(),
        "cad.core.rendering.gl_preview.glViewport": MagicMock(),
        "cad.core.rendering.gl_preview.glClearColor": MagicMock(),
        "cad.core.rendering.gl_preview.glClear": MagicMock(),
        "cad.core.rendering.gl_preview.glMatrixMode": MagicMock(),
        "cad.core.rendering.gl_preview.glLoadIdentity": MagicMock(),
        "cad.core.rendering.gl_preview.gluPerspective": MagicMock(),
        "cad.core.rendering.gl_preview.gluLookAt": MagicMock(),
        "cad.core.rendering.gl_preview.glEnable": MagicMock(),
        "cad.core.rendering.gl_preview.glDisable": MagicMock(),
        "cad.core.rendering.gl_preview.glCullFace": MagicMock(),
        "cad.core.rendering.gl_preview.glFrontFace": MagicMock(),
        "cad.core.rendering.gl_preview.glEnableClientState": MagicMock(),
        "cad.core.rendering.gl_preview.glDisableClientState": MagicMock(),
        "cad.core.rendering.gl_preview.glBindBuffer": MagicMock(),
        "cad.core.rendering.gl_preview.glVertexPointer": MagicMock(),
        "cad.core.rendering.gl_preview.glColorPointer": MagicMock(),
        "cad.core.rendering.gl_preview.glPolygonOffset": MagicMock(),
        "cad.core.rendering.gl_preview.glPolygonMode": MagicMock(),
        "cad.core.rendering.gl_preview.glLineWidth": MagicMock(),
        "cad.core.rendering.gl_preview.glDrawArrays": MagicMock(),
        "cad.core.rendering.gl_preview.glReadPixels": MagicMock(),
        "cad.core.rendering.gl_preview.glDeleteBuffers": MagicMock(),
        "cad.core.rendering.gl_preview.glGenBuffers": MagicMock(side_effect=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        "cad.core.rendering.gl_preview.glBufferData": MagicMock(),
        "cad.core.rendering.gl_preview.glDepthMask": MagicMock(),
        "cad.core.rendering.gl_preview.glBegin": MagicMock(),
        "cad.core.rendering.gl_preview.glEnd": MagicMock(),
        "cad.core.rendering.gl_preview.glColor4f": MagicMock(),
        "cad.core.rendering.gl_preview.glVertex3f": MagicMock(),
        "cad.core.rendering.gl_preview.glVertex3fv": MagicMock(),
    }

    render_cms = [patch(target, mock_obj) for target, mock_obj in render_patches.items()]
    for cm in render_cms:
        cm.__enter__()

    try:
        # Test lazy dirty VBO deletion
        gl._vbos_dirty = True
        gl._vbo_verts = 99
        gl._vbo_fill_colors = 100
        gl._vbo_wire_colors = 101
        gl._vbo_pure_wire_colors = 102
        gl._vbo_supported = True
        gl.update_geometry(box, np.array([0, 0, 1], dtype=np.float32))

        # Mode 1: Shaded + Wireframe with VBOs
        img = gl.render(camera=cam, model=box, render_mode="Shaded + Wireframe", backface_culling=True, light_dir=None, show_bbox=True, show_grid=True, show_axes=True)
        assert img is not None
        assert gl._vbos_dirty is False

        # Mode 2: Shaded only with VBOs
        img = gl.render(camera=cam, model=box, render_mode="Shaded", backface_culling=False)
        assert img is not None

        # Mode 3: Pure Wireframe with VBOs
        img = gl.render(camera=cam, model=box, render_mode="Wireframe")
        assert img is not None

        # Non-VBO fallbacks (client arrays)
        gl._vbo_supported = False
        img = gl.render(camera=cam, model=box, render_mode="Shaded + Wireframe")
        assert img is not None

        img = gl.render(camera=cam, model=box, render_mode="Shaded")
        assert img is not None

        img = gl.render(camera=cam, model=box, render_mode="Wireframe")
        assert img is not None
    finally:
        for cm in reversed(render_cms):
            cm.__exit__(None, None, None)

    # 6. resize() context restoration branches
    gl.width, gl.height = 100, 100
    with patch("cad.core.rendering.gl_preview._get_current_native_context", return_value=("GLX", 1, 2, 3)):
        with patch("cad.core.rendering.gl_preview._restore_native_context") as mock_restore:
            with patch("cad.core.rendering.gl_preview.glfw.make_context_current"):
                with patch("cad.core.rendering.gl_preview.glBindFramebuffer"):
                    with patch("cad.core.rendering.gl_preview.glBindTexture"):
                        with patch("cad.core.rendering.gl_preview.glTexImage2D"):
                            with patch("cad.core.rendering.gl_preview.glBindRenderbuffer"):
                                with patch("cad.core.rendering.gl_preview.glRenderbufferStorage"):
                                    gl.resize(150, 150)
                                    assert mock_restore.called

    # 7. _init_gl() FBO status error and native context restoration
    with patch("cad.core.rendering.gl_preview.glfw.init", return_value=True):
        with patch("cad.core.rendering.gl_preview.glfw.window_hint"):
            with patch("cad.core.rendering.gl_preview.glfw.create_window", return_value=MagicMock()):
                with patch("cad.core.rendering.gl_preview.glfw.make_context_current"):
                    with patch("cad.core.rendering.gl_preview.glEnable"):
                        with patch("cad.core.rendering.gl_preview.glDepthFunc"):
                            with patch("cad.core.rendering.gl_preview.glBlendFunc"):
                                with patch("cad.core.rendering.gl_preview.glGenFramebuffers", return_value=1):
                                    with patch("cad.core.rendering.gl_preview.glBindFramebuffer"):
                                        with patch("cad.core.rendering.gl_preview.glGenTextures", return_value=2):
                                            with patch("cad.core.rendering.gl_preview.glBindTexture"):
                                                with patch("cad.core.rendering.gl_preview.glTexParameteri"):
                                                    with patch("cad.core.rendering.gl_preview.glTexImage2D"):
                                                        with patch("cad.core.rendering.gl_preview.glFramebufferTexture2D"):
                                                            with patch("cad.core.rendering.gl_preview.glGenRenderbuffers", return_value=3):
                                                                with patch("cad.core.rendering.gl_preview.glBindRenderbuffer"):
                                                                    with patch("cad.core.rendering.gl_preview.glRenderbufferStorage"):
                                                                        with patch("cad.core.rendering.gl_preview.glFramebufferRenderbuffer"):
                                                                            with patch("cad.core.rendering.gl_preview.glCheckFramebufferStatus", return_value=0):
                                                                                r = gl_mod.OpenGLOffscreenRenderer.__new__(gl_mod.OpenGLOffscreenRenderer)
                                                                                r.width, r.height = 100, 100
                                                                                with pytest.raises(RuntimeError, match="FBO initialization failed"):
                                                                                    r._init_gl()



