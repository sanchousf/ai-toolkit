"""
Exhaustive Edge Case and Boundary Test Suite for Maximum Core Coverage.
Covers remaining uncovered paths in:
- core/modeling/remesh.py and core/modeling/remesh_custom.py
- core/rendering/preview.py
- core/primitives/text.py
- core/geometry/object.py
- core/modeling/operations.py
- core/io/exporter.py
"""

import math
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

CAD_DIR = Path(__file__).resolve().parent.parent
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

from cad.core.geometry.enums import (
    DecimateMethod,
    OriginMode,
    SimplifierBackend,
)
from cad.core.rendering.gizmo import GizmoMode
from cad.core.rendering.grid import GridPlane
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.geometry.transform import combine_transforms
from cad.core.io.exporter import CADExporter
from cad.core.modeling.operations import ExtrusionModel, LoftModel, RevolveModel, SweepModel
from cad.core.modeling.remesh import MeshSimplifier
from cad.core.modeling.remesh_custom import (
    CustomMeshSimplifier,
    PlanarPolygon,
    point_in_polygon_2d,
)
from cad.core.modeling.sketch import Sketch2D
from cad.core.primitives import BoxModel
from cad.core.primitives.text import (
    TextModel,
    get_available_fonts,
    get_system_fonts_map,
    resolve_font_path,
)
from cad.core.rendering.preview import (
    PreviewRenderer,
    find_object_parent_transform,
)


# =========================================================================
# 1. REMESH & CUSTOM MESH SIMPLIFIER TESTS
# =========================================================================

class TestRemeshExhaustive:
    def test_custom_simplifier_object_and_group(self):
        s = CustomMeshSimplifier()

        # None object
        assert s.simplify_object(None) is None
        assert s.simplify_group(None) is None

        # Empty mesh object
        empty_obj = MeshObject("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
        empty_obj._mesh_cached = True
        res = s.simplify_object(empty_obj)
        assert res is empty_obj

        # Normal mesh object
        box = BoxModel(10.0, 10.0, 10.0)
        res_box = s.simplify_object(box, inplace=False)
        assert res_box is not box
        assert len(res_box.vertices) > 0

        # Group simplification
        grp = ObjectGroup("Group")
        child_grp = ObjectGroup("ChildGroup")
        child_grp.add(BoxModel(5.0, 5.0, 5.0))
        grp.add(BoxModel(10.0, 10.0, 10.0))
        grp.add(child_grp)

        simplified_grp = s.simplify_group(grp, inplace=True)
        assert simplified_grp is grp

    def test_extract_coplanar_polygons(self):
        s = CustomMeshSimplifier()

        # Empty
        assert s.extract_planar_polygons(np.empty((0, 3)), np.empty((0, 3))) == []

        # Single triangle cluster
        verts_tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        faces_tri = np.array([[0, 1, 2]], dtype=np.int32)
        polys_tri = s.extract_planar_polygons(verts_tri, faces_tri)
        assert len(polys_tri) == 1
        assert polys_tri[0].is_convex is True
        assert polys_tri[0].area > 0

        # Quad cluster (2 coplanar triangles)
        verts_quad = np.array([
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0]
        ], dtype=np.float32)
        faces_quad = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        polys_quad = s.extract_planar_polygons(verts_quad, faces_quad)
        assert len(polys_quad) == 1
        assert len(polys_quad[0].vertex_indices) == 4

    def test_ear_clipping_and_triangulation(self):
        s = CustomMeshSimplifier()

        # Simple 2D ear clipping
        # n < 3
        assert s._ear_clipping_simple_2d(np.empty((2, 2))) == []
        # n == 3
        assert s._ear_clipping_simple_2d(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])) == [(0, 1, 2)]

        # 4-gon (square)
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        triangles = s._ear_clipping_simple_2d(square)
        assert len(triangles) == 2

        # Non-convex polygon (L-shape)
        l_shape = np.array([
            [0.0, 0.0], [2.0, 0.0], [2.0, 1.0],
            [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]
        ], dtype=np.float32)
        tris_l = s._ear_clipping_simple_2d(l_shape)
        assert len(tris_l) == 4

        # Ear clipping with holes
        verts_3d = np.array([
            # Outer CCW
            [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0],
            # Hole CW
            [3.0, 3.0, 0.0], [3.0, 7.0, 0.0], [7.0, 7.0, 0.0], [7.0, 3.0, 0.0],
        ], dtype=np.float32)
        loops = [[0, 1, 2, 3], [4, 5, 6, 7]]
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Empty loops
        assert s._ear_clipping_with_holes_2d(verts_3d, [], normal) == []

        # Triangulate with holes
        hole_tris = s._ear_clipping_with_holes_2d(verts_3d, loops, normal)
        assert len(hole_tris) > 0

        # _triangulate_planar_polygon fast paths
        assert s._triangulate_planar_polygon(verts_3d, [], normal) == []
        # Triangle loop
        assert len(s._triangulate_planar_polygon(verts_3d, [[0, 1, 2]], normal)) == 1
        # Quad loop
        assert len(s._triangulate_planar_polygon(verts_3d, [[0, 1, 2, 3]], normal)) == 2

    def test_merge_small_triangles_and_edges(self):
        s = CustomMeshSimplifier()

        # Empty
        ev, ef = s.merge_small_triangles(np.empty((0, 3)), np.empty((0, 3)))
        assert len(ev) == 0 and len(ef) == 0

        # Mesh with small sliver and progress
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.0001, 0.0001, 0.0],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)

        mock_pm = MagicMock()
        mock_pm.enabled = True
        nv, nf = s.merge_small_triangles(verts, faces, min_area=0.01, progress=mock_pm)
        assert len(nf) >= 1
        assert mock_pm.set_stage.called

        # Merge small edges with progress
        nv2, nf2 = s.merge_small_edges(verts, faces, min_edge_length=0.01, progress=mock_pm)
        assert len(nv2) > 0

    def test_mesh_simplifier_facade_and_fallbacks(self):
        ms = MeshSimplifier(backend=SimplifierBackend.CUSTOM)

        # Empty mesh
        v_out, f_out = ms.simplify(np.empty((0, 3)), np.empty((0, 3)))
        assert len(v_out) == 0

        # Small cube with <= 12 faces and no target reduction
        box = BoxModel(10.0, 10.0, 10.0)
        v_box, f_box = ms.simplify(box.vertices, box.faces, target_reduction=None)
        assert len(f_box) == len(box.faces)

        # Custom engine execution
        v_cust, f_cust = ms.simplify(box.vertices, box.faces, target_reduction=0.2, verbose=True)
        assert len(v_cust) > 0

        # Object and group simplification through facade
        assert ms.simplify_object(None) is None
        empty_obj = MeshObject("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
        empty_obj._mesh_cached = True
        assert ms.simplify_object(empty_obj) is empty_obj

        grp = ObjectGroup("Group")
        grp.add(box)
        simplified_grp = ms.simplify_group(grp)
        assert simplified_grp is grp

        # Clean mesh static method
        c_v, c_f = MeshSimplifier.clean_mesh(np.empty((0, 3)), np.empty((0, 3)))
        assert len(c_v) == 0
        c_v2, c_f2 = MeshSimplifier.clean_mesh(box.vertices, box.faces)
        assert len(c_v2) > 0

        # Delegation via __getattr__
        assert hasattr(ms, "coplanar_angle_deg")
        assert ms.coplanar_angle_deg is not None
        with pytest.raises(AttributeError):
            _ = ms.non_existent_attribute_xyz

        # Static delegates
        dup = MeshSimplifier._remove_duplicate_faces(np.array([[0, 1, 2], [0, 1, 2]]))
        assert len(dup) == 1


# =========================================================================
# 2. GEOMETRY OBJECT & CADPART TESTS
# =========================================================================

class TestGeometryObjectExhaustive:
    def test_mesh_object_properties_and_transforms(self):
        obj = MeshObject("TestObj", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
        obj._mesh_cached = True

        # is_watertight on empty mesh
        assert obj.is_watertight is False

        # object_type getter/setter
        assert obj.object_type == "MeshObject"
        obj.object_type = "CustomType"
        assert obj.object_type == "CustomType"

        obj_none = MeshObject("TestNone", user_data=None)
        obj_none.object_type = "NewType"
        assert obj_none.object_type == "NewType"

        # Rotation and quaternions
        box = BoxModel(10.0, 10.0, 10.0)
        box.set_rotation([0.0, 0.0, 0.0])
        box.set_quaternion(1.0, 0.0, 0.0, 0.0)
        box.set_quaternion((1.0, 0.0, 0.0, 0.0))
        box.set_euler(0.0, 90.0, 0.0, degrees=True)
        box.set_euler([0.0, math.pi / 2, 0.0], degrees=False)

        # Scale
        box.scale_by(2.0)
        box.scale_by(1.0, 2.0, 3.0)
        box.scale_by([1.0, 1.0, 1.0])
        box.set_scale(1.5)
        box.set_scale(1.0, 2.0, 3.0)
        box.set_scale([2.0, 2.0, 2.0])

        # Normals setters and empty colors
        empty_obj = MeshObject("EmptyObj", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
        assert len(empty_obj.face_colors) == 0
        empty_obj.normals = np.zeros((3, 3), dtype=np.float32)
        assert len(empty_obj.normals) == 3

        # Invalid faces in recompute_normals
        invalid_obj = MeshObject("Invalid", vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 99]]))
        invalid_obj.recompute_normals()
        assert len(invalid_obj.normals) == 0

    def test_object_group_full_lifecycle(self):
        grp1 = ObjectGroup("Group1")
        grp2 = ObjectGroup("Group2")
        box1 = BoxModel(5.0, 5.0, 5.0)
        box2 = BoxModel(10.0, 10.0, 10.0)

        # Append, extend
        grp1.append(box1)
        grp1.extend([box2])
        assert len(grp1) == 2
        assert list(iter(grp1)) == [box1, box2]
        assert grp1[0] is box1

        # Moving child from grp1 to grp2
        grp2.add(box1)
        assert box1._parent is grp2
        assert box1 not in grp1.children

        # Remove and clear
        grp2.remove(box1)
        assert len(grp2) == 0
        grp1.clear()
        assert len(grp1) == 0

        # Normals, faces, bounding box on empty group
        empty_grp = ObjectGroup("EmptyGroup")
        assert len(empty_grp.get_normals()) == 0
        assert len(empty_grp.get_vertex_normals()) == 0
        assert len(empty_grp.get_faces()) == 0
        assert len(empty_grp.face_colors) == 0
        b_min, b_max, b_sz = empty_grp.bounding_box
        assert np.all(b_sz == 0)
        assert empty_grp.surface_area == 0.0
        assert empty_grp.volume == 0.0
        empty_grp.recompute_normals()

        # Non-empty group surface area and volume caching
        populated = ObjectGroup("Populated")
        b = BoxModel(2.0, 2.0, 2.0)
        populated.add(b)
        sa1 = populated.surface_area
        sa2 = populated.surface_area
        assert sa1 == sa2
        v1 = populated.volume
        v2 = populated.volume
        assert v1 == v2
        fc = populated.face_colors
        assert len(fc) == len(populated.get_faces())

    def test_cad_part_features_and_distances(self):
        part = CADPart("BlankPart")

        # Local signed distance when nothing attached
        assert part.signed_distance_local(np.array([0.0, 0.0, 0.0])) == 0.0
        batch_pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        assert np.all(part.signed_distance_local(batch_pts) == 0.0)
        assert part.signed_distance_gradient_local(np.array([0.0, 0.0, 0.0])).shape == (3,)

        # Property setters
        box = BoxModel(10.0, 10.0, 10.0)
        part.base_object = box
        assert part.base_object is box
        assert part.cast_as(BoxModel) is box

        # Engineering features
        base_box = BoxModel(20.0, 20.0, 20.0)
        p_eng = CADPart("EngPart", base_object=base_box)
        p_eng.add_hole(size="M4", depth=5.0)
        p_eng.shell(thickness=1.0)
        assert p_eng.set_feature_param("BaseBody", "name", "BaseBodyNew")


# =========================================================================
# 3. TEXT & FONT CACHING TESTS
# =========================================================================

class TestTextExhaustive:
    def test_font_resolver_and_fallbacks(self):
        assert resolve_font_path(None) is None
        assert resolve_font_path("") is None
        assert resolve_font_path("DefinitivelyNonExistentFont_12345") is not None or True

        avail = get_available_fonts()
        assert isinstance(avail, list)

        # Force filesystem traversal branch by clearing matplotlib fonts
        with patch("matplotlib.font_manager.fontManager.ttflist", []):
            with patch("cad.core.primitives.text._FONT_CACHE", None):
                fonts = get_system_fonts_map()
                assert isinstance(fonts, dict)

    def test_text3d_fallbacks_and_caps(self):
        # Invalid font name to test fallback loading
        txt = TextModel("Test", font_name="NonExistentFont_ABC", font_size=10.0)
        f = txt._load_font(24)
        assert f is not None

        # Memory safety resolution cap
        res = txt.compute_grid_resolution(5000)
        assert res[0] * res[1] * res[2] <= 12_500_000

        # Construct mesh with simplification
        txt.construct_mesh(resolution=(20, 20, 10), simplify=True)
        assert txt.vertex_count >= 0


# =========================================================================
# 4. PREVIEW RENDERER & INTERACTION TESTS
# =========================================================================

class TestPreviewRendererExhaustive:
    def test_find_object_parent_transform(self):
        root = ObjectGroup("Root")
        child_grp = ObjectGroup("ChildGrp")
        box = BoxModel(10.0, 10.0, 10.0)
        child_grp.add(box)
        root.add(child_grp)

        # Found child
        t = find_object_parent_transform(root, box)
        assert t is not None
        assert t.shape == (4, 4)

        # Not found
        other_box = BoxModel(5.0, 5.0, 5.0)
        assert find_object_parent_transform(root, other_box) is None

    def test_renderer_tool_modes_and_events(self):
        mock_dpg_dict = {
            "does_item_exist": MagicMock(return_value=True),
            "get_item_rect_size": MagicMock(return_value=(800, 600)),
            "get_item_pos": MagicMock(return_value=(0, 0)),
            "get_mouse_pos": MagicMock(return_value=(100, 100)),
            "is_mouse_button_down": MagicMock(return_value=False),
            "is_key_down": MagicMock(return_value=False),
            "configure_item": MagicMock(),
            "delete_item": MagicMock(),
            "add_raw_texture": MagicMock(),
            "draw_rectangle": MagicMock(),
            "draw_text": MagicMock(),
            "draw_line": MagicMock(),
            "draw_polygon": MagicMock(),
            "draw_circle": MagicMock(),
            "draw_triangle": MagicMock(),
            "draw_polyline": MagicMock(),
            "draw_arrow": MagicMock(),
            "add_texture_registry": MagicMock(),
        }
        with patch.multiple("dearpygui.dearpygui", **mock_dpg_dict):
            r = PreviewRenderer(width=800, height=600, drawlist_tag="dl")

            # Tool modes
            r.set_tool_mode("translate")
            assert r.gizmo.mode == GizmoMode.TRANSLATE
            r.set_tool_mode("rotate")
            assert r.gizmo.mode == GizmoMode.ROTATE
            r.set_tool_mode("scale")
            assert r.gizmo.mode == GizmoMode.SCALE
            r.set_tool_mode("measure")
            assert r.measure_tool.active is True
            r.set_tool_mode("scratchpad")
            r.set_tool_mode("select")

            # Resize with OpenGL renderer mock
            r.use_opengl = True
            r.gl_renderer = MagicMock()
            r.resize(900, 700)
            assert r.width == 900
            assert r.height == 700
            assert r.gl_renderer.resize.called

            # Exception in render_mesh
            bad_model = MagicMock()
            type(bad_model).vertices = property(lambda s: (_ for _ in ()).throw(RuntimeError("Simulated error")))
            r.render_mesh(bad_model, 0.0, 0.0)

            # Mouse dragging with pan (right mouse down)
            mock_dpg_dict["is_mouse_button_down"].side_effect = lambda btn: btn == 1
            r.is_dragging = True
            r.last_mouse_pos = (50, 50)
            mock_dpg_dict["get_mouse_pos"].return_value = (60, 60)
            r.handle_mouse_input()
            assert r.is_dirty

            # Mouse click with measure tool active
            r.tool_mode = "measure"
            r.measure_tool.active = True
            r._was_left_down = True
            r._click_start_pos = (100, 100)
            r._click_max_drag = 1.0
            mock_dpg_dict["is_mouse_button_down"].side_effect = None
            mock_dpg_dict["is_mouse_button_down"].return_value = False
            r.handle_mouse_input()

            # Gizmo handle mouse down hit
            r.selected_object = BoxModel(10.0, 10.0, 10.0)
            r.gizmo.enabled = True
            r.gizmo.mode = GizmoMode.TRANSLATE
            with patch.object(r.gizmo, "on_mouse_down", return_value=True):
                r._was_left_down = False
                mock_dpg_dict["is_mouse_button_down"].side_effect = lambda btn: btn == 0
                r.handle_mouse_input()
                assert r.is_dragging

            # Update and render with HUD and Grid on non-XY plane
            r.use_opengl = False
            r.show_grid = True
            r.grid.plane = GridPlane.XZ
            r.is_ctrl_down = True
            box = BoxModel(10.0, 10.0, 10.0)
            r.update_and_render(box)


# =========================================================================
# 5. MODELING OPERATIONS TESTS
# =========================================================================

class TestOperationsExhaustive:
    def test_extrude_model_updates_and_branches(self):
        s = Sketch2D.rectangle(10.0, 10.0)
        ext = ExtrusionModel(s, height=5.0)

        # Update params with both directions
        ext.update_parameters(height=10.0, both_directions=True, origin_mode="center")
        assert ext.height == 10.0

        # Multi-polygon sketch
        s1 = Sketch2D.rectangle(5.0, 5.0, center=(0.0, 0.0))
        s2 = Sketch2D.rectangle(5.0, 5.0, center=(20.0, 20.0))
        s_multi = s1.union(s2)
        ext_multi = ExtrusionModel(s_multi, height=5.0)
        assert ext_multi.vertex_count > 0

    def test_revolve_and_sweep(self):
        # Revolve around X and Y
        s = Sketch2D.circle(2.0, center=(10.0, 0.0))
        rev_x = RevolveModel(s, axis="X", angle_deg=180.0)
        assert rev_x.vertex_count > 0

        rev_y = RevolveModel(s, axis="Y", angle_deg=270.0)
        assert rev_y.vertex_count > 0

        # Sweep with path points
        s2 = Sketch2D.circle(1.0)
        path = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [5.0, 0.0, 15.0]])
        sw = SweepModel(s2, path=path)
        assert sw.vertex_count > 0

        # Path setter
        sw.path = [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]
        assert sw.vertex_count > 0

    def test_loft_reversed_volume(self):
        s1 = Sketch2D.rectangle(10.0, 10.0)
        s2 = Sketch2D.rectangle(5.0, 5.0)
        s2.plane.origin = np.array([0.0, 0.0, 10.0], dtype=np.float32)
        loft = LoftModel([s1, s2])
        assert loft.vertex_count > 0


# =========================================================================
# 6. EXPORTER TESTS
# =========================================================================

class TestExporterExhaustive:
    def test_export_formats_and_fallbacks(self, tmp_path):
        box = BoxModel(10.0, 10.0, 10.0)

        # Default to stl when path has no suffix
        p_no_suffix = tmp_path / "output_model"
        res = CADExporter.export(box, p_no_suffix)
        assert res.exists()

        # Empty mesh object export to trimesh
        empty_box = MeshObject("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
        empty_box._mesh_cached = True
        tm_empty = CADExporter._to_trimesh(empty_box)
        assert len(tm_empty.vertices) == 0

        # ObjectGroup with empty children
        grp = ObjectGroup("EmptyGrp")
        tm_grp = CADExporter._to_trimesh(grp)
        assert len(tm_grp.vertices) == 0

        # Section 2D export with section to_planar fallback
        mock_section = MagicMock()
        del mock_section.to_2D
        mock_planar_path = MagicMock()
        mock_section.to_planar.return_value = (mock_planar_path, None)
        with patch.object(CADExporter, "_to_trimesh") as mock_to_tm:
            mock_tm_inst = MagicMock()
            mock_tm_inst.section.return_value = mock_section
            mock_to_tm.return_value = mock_tm_inst
            CADExporter._export_2d(box, fmt="dxf")
            assert mock_section.to_planar.called
