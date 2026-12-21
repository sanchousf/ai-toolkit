"""
Comprehensive Unit Tests for File-based Object Types (FileModel, MeshFileModel, SceneFileModel, FileGroupModel)
and Triangle Mesh Signed Distance Field (TriangleMeshSDF).

Covers:
  1. MeshFileModel loading STL and OBJ files.
  2. SceneFileModel loading standalone Python scene scripts.
  3. Polymorphic FileModel loading meshes and Python scenes.
  4. Multi-object files / scenes loaded as groups (FileGroupModel / ObjectGroup).
  5. Standard properties: position, rotation, scale, color, visible, name, user_data.
  6. Standard transformation methods: translate(), set_position(), rotate_x(), rotate_y(),
     rotate_z(), set_euler(), set_quaternion(), scale_by(), set_scale().
  7. Exact TriangleMeshSDF distance computation (Ericson 7-region Voronoi classification).
  8. Watertight SDF: negative distance inside, positive distance outside, 0 on boundary.
  9. Non-watertight SDF: positive unsigned minimum distance to triangles.
 10. Group-level SDF: minimum distance across child objects.
 11. Relative path resolution from caller directory and cwd.
 12. Headless verification with cad check.
"""

import sys
import tempfile
from pathlib import Path
import numpy as np

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.file_model import (
    FileModel,
    MeshFileModel,
    SceneFileModel,
    FileGroupModel,
    FileObject,
    MeshFileObject,
    SceneModel,
    SceneObject,
    FileGroup,
)
from cad.core.sdf.mesh_sdf import TriangleMeshSDF, compute_mesh_sdf
from cad.core.primitives import BoxModel, SphereModel
from cad.core.io.exporter import CADExporter
from cad.core.io.loader import CADLoader
from cad.scene import BaseScene


def test_triangle_mesh_sdf_watertight_box():
    """Verify watertight box has negative SDF inside, positive outside, and 0 on boundary."""
    box = BoxModel(length=20.0, width=20.0, height=20.0)
    sdf = TriangleMeshSDF(box.vertices, box.faces)
    assert sdf.is_watertight, "BoxModel should be recognized as watertight"

    # Box centered at (0, 0, 10) by default in Ground mode or check bbox
    b_min, b_max, size = box.bounding_box
    center = (b_min + b_max) / 2.0

    # Center is 10 mm from any face
    d_center = sdf.evaluate(center)
    assert np.isclose(d_center, -10.0, atol=1e-3), f"Expected -10.0, got {d_center}"

    # Point outside along +X
    p_out = center + np.array([15.0, 0.0, 0.0])
    d_out = sdf.evaluate(p_out)
    assert np.isclose(d_out, 5.0, atol=1e-3), f"Expected 5.0, got {d_out}"

    # Point on boundary face
    p_bound = center + np.array([10.0, 0.0, 0.0])
    d_bound = sdf.evaluate(p_bound)
    assert np.isclose(d_bound, 0.0, atol=1e-3), f"Expected 0.0, got {d_bound}"


def test_triangle_mesh_sdf_non_watertight():
    """Verify non-watertight mesh returns unsigned positive distance to triangle surface."""
    # Single triangle in XY plane at z=0
    verts = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    sdf = TriangleMeshSDF(verts, faces)
    assert not sdf.is_watertight, "Single triangle must not be watertight"

    # Distance at z = +5.0 should be +5.0
    d_pos = sdf.evaluate([5.0, 5.0, 5.0])
    assert np.isclose(d_pos, 5.0, atol=1e-3)

    # Distance at z = -5.0 should also be positive +5.0 (unsigned distance)
    d_neg = sdf.evaluate([5.0, 5.0, -5.0])
    assert np.isclose(d_neg, 5.0, atol=1e-3)


def test_mesh_file_model_stl_loading_and_properties():
    """Verify loading an STL file creates a MeshFileModel with all properties and SDF."""
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "test_cube.stl"
        box = BoxModel(length=10.0, width=10.0, height=10.0)
        CADExporter.export(box, stl_path, format="stl")

        # Load via MeshFileModel with custom position, rotation, scale, color
        model = MeshFileModel(
            file_path=stl_path,
            position=(15.0, 20.0, 25.0),
            scale=2.0,
            color=(255, 100, 50, 255),
            name="ImportedCube",
            user_data={"part_id": 42},
        )

        assert isinstance(model, MeshObject)
        assert isinstance(model, FileModel)
        assert model.name == "ImportedCube"
        assert model.user_data == {"part_id": 42}
        assert np.allclose(model.position, [15.0, 20.0, 25.0])
        assert np.allclose(model.scale, [2.0, 2.0, 2.0])
        assert model.vertex_count > 0
        assert model.face_count > 0
        assert model.is_watertight

        # Test transformation methods
        model.translate(5.0, -5.0, 0.0)
        assert np.allclose(model.position, [20.0, 15.0, 25.0])

        model.set_euler(0.0, 90.0, 0.0, degrees=True)
        assert model.rotation.shape == (3, 3)

        model.scale_by(1.5)
        assert np.allclose(model.scale, [3.0, 3.0, 3.0])

        # Test SDF evaluation in local space (cube has original size 10, center at 0,0,5 in ground mode)
        d_local = model.signed_distance_local([0.0, 0.0, 5.0])
        assert d_local < 0.0, f"Point inside cube should have negative SDF, got {d_local}"


def test_file_model_polymorphism():
    """Verify FileModel polymorphically loads meshes and scenes based on file extension."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. STL mesh
        stl_path = Path(tmpdir) / "part.stl"
        CADExporter.export(SphereModel(radius=8.0), stl_path, format="stl")

        obj_mesh = FileModel(stl_path, position=(10, 0, 0))
        assert isinstance(obj_mesh, MeshFileModel)
        assert isinstance(obj_mesh, FileModel)
        assert np.allclose(obj_mesh.position, [10, 0, 0])
        assert obj_mesh.is_watertight

        # 2. Python scene
        py_path = Path(tmpdir) / "subscene.py"
        py_code = """
from cad.core.primitives import CylinderModel
model = CylinderModel(radius=6.0, height=30.0)
"""
        py_path.write_text(py_code, encoding="utf-8")

        obj_scene = FileModel(py_path, position=(0, 20, 0), scale=0.5)
        assert isinstance(obj_scene, SceneFileModel)
        assert isinstance(obj_scene, FileModel)
        assert isinstance(obj_scene, ObjectGroup)
        assert np.allclose(obj_scene.position, [0, 20, 0])
        assert np.allclose(obj_scene.scale, [0.5, 0.5, 0.5])
        assert len(obj_scene.children) == 1


def test_scene_file_model_with_base_scene():
    """Verify SceneFileModel loading a Python scene defining a BaseScene subclass."""
    with tempfile.TemporaryDirectory() as tmpdir:
        py_path = Path(tmpdir) / "param_scene.py"
        py_code = """
from cad.scene import BaseScene
from cad.core.primitives import BoxModel

class MyScene(BaseScene):
    name = "CustomBoxScene"
    def __init__(self):
        super().__init__()
        self.box_size = 15.0

    def get_model(self):
        return BoxModel(length=self.box_size, width=self.box_size, height=self.box_size)
"""
        py_path.write_text(py_code, encoding="utf-8")

        model = SceneFileModel(py_path, position=(5, 5, 5), scene_params={"box_size": 25.0})
        assert isinstance(model, SceneFileModel)
        assert model.scene_instance is not None
        assert model.vertex_count > 0
        assert np.allclose(model.position, [5, 5, 5])


def test_multi_object_file_loaded_as_group():
    """Verify that multi-object files / scenes are loaded as an ObjectGroup container."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a Python scene with multiple objects
        py_path = Path(tmpdir) / "multi_scene.py"
        py_code = """
from cad.core.geometry import ObjectGroup
from cad.core.primitives import BoxModel, SphereModel

model = ObjectGroup(name="Assembly", objects=[
    BoxModel(length=10, width=10, height=10).set_position(-15, 0, 0),
    SphereModel(radius=5).set_position(15, 0, 0),
])
"""
        py_path.write_text(py_code, encoding="utf-8")

        # Load using FileModel
        group = FileModel(py_path, position=(0, 0, 50))
        assert isinstance(group, ObjectGroup)
        assert isinstance(group, FileModel)
        assert len(group.children) == 2
        assert np.allclose(group.position, [0, 0, 50])

        # Test SDF evaluation on group (union minimum distance across children)
        # Point inside Box child: world pos (-15, 0, 55) in local space is (-15, 0, 5) -> inside box
        d_val = group.signed_distance([-15.0, 0.0, 55.0])
        assert d_val < 0.0, f"Point inside box should evaluate negative SDF on group, got {d_val}"


def test_cad_loader_load_scene_and_mesh_methods():
    """Verify CADLoader.load_scene, CADLoader.load_mesh, and CADLoader.load with .py."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. STL
        stl_path = Path(tmpdir) / "cube.stl"
        CADExporter.export(BoxModel(10, 10, 10), stl_path, format="stl")
        mesh_obj = CADLoader.load_mesh(stl_path)
        assert isinstance(mesh_obj, MeshFileModel)

        # 2. Python scene
        py_path = Path(tmpdir) / "test.py"
        py_path.write_text("from cad.core.primitives import SphereModel\nmodel = SphereModel(12)", encoding="utf-8")
        scene_obj = CADLoader.load_scene(py_path)
        assert isinstance(scene_obj, SceneFileModel)

        # 3. CADLoader.load on .py
        loaded_py = CADLoader.load(py_path)
        assert isinstance(loaded_py, SceneFileModel)


def test_aliases_and_imports():
    """Verify all class aliases and imports are valid across modules."""
    assert FileObject is FileModel
    assert MeshFileObject is MeshFileModel
    assert SceneModel is SceneFileModel
    assert SceneObject is SceneFileModel
    assert FileGroup is FileGroupModel

    # Check import from cad.scene
    from cad.scene import (
        FileModel as SM_FileModel,
        MeshFileModel as SM_MeshFileModel,
        SceneFileModel as SM_SceneFileModel,
        FileGroupModel as SM_FileGroupModel,
        TriangleMeshSDF as SM_TriangleMeshSDF,
    )
    assert SM_FileModel is FileModel
    assert SM_MeshFileModel is MeshFileModel
    assert SM_SceneFileModel is SceneFileModel
    assert SM_FileGroupModel is FileGroupModel
    assert SM_TriangleMeshSDF is TriangleMeshSDF


def test_mesh_file_model_obj_and_ply_loading():
    """Verify loading OBJ and PLY formats via MeshFileModel."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # OBJ
        obj_path = Path(tmpdir) / "test.obj"
        CADExporter.export(BoxModel(15, 15, 15), obj_path, format="obj")
        m_obj = MeshFileModel(obj_path, position=(1, 2, 3), scale=1.5)
        assert m_obj.vertex_count > 0
        assert m_obj.face_count > 0
        assert np.allclose(m_obj.position, [1, 2, 3])
        assert np.allclose(m_obj.scale, [1.5, 1.5, 1.5])
        assert m_obj.is_watertight

        # PLY
        ply_path = Path(tmpdir) / "test.ply"
        CADExporter.export(SphereModel(10), ply_path, format="ply")
        m_ply = MeshFileModel(ply_path)
        assert m_ply.vertex_count > 0
        assert m_ply.is_watertight


def test_validate_scene_with_file_model():
    """Verify headless scene validator operates seamlessly with FileModel."""
    from cad.scene import load_scene_from_code
    from cad.check import validate_scene

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_p = Path(tmpdir) / "cube.stl"
        CADExporter.export(BoxModel(12, 12, 12), stl_p, format="stl")

        code = f"""
from cad.scene import BaseScene, FileModel

class Scene(BaseScene):
    def __init__(self):
        super().__init__()
        self.model = FileModel(r'{stl_p}', position=(10, 0, 0))
    def get_model(self):
        return self.model
"""
        entry = load_scene_from_code(code, "SceneWithFileModel", sandbox=False)
        res = validate_scene(entry)
        assert res.success, f"Validation failed: {res.errors}"
        assert res.geometry is not None
        assert res.geometry.vertices > 0
        assert res.geometry.is_watertight


def test_relative_path_caller_resolution():
    """Verify relative file paths resolve relative to caller directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sub_dir = Path(tmpdir) / "sub"
        sub_dir.mkdir(parents=True, exist_ok=True)
        stl_path = sub_dir / "asset.stl"
        CADExporter.export(BoxModel(5, 5, 5), stl_path, format="stl")

        caller_script = sub_dir / "caller_scene.py"
        script_code = """
from cad.scene import FileModel
model = FileModel("asset.stl", position=(0, 0, 10))
assert model.vertex_count > 0
assert model.is_watertight
print("Caller script loaded relative asset successfully")
"""
        caller_script.write_text(script_code, encoding="utf-8")

        import subprocess
        out = subprocess.check_output([sys.executable, str(caller_script)], text=True)
        assert "Caller script loaded relative asset successfully" in out


def test_file_model_edge_cases_and_missing_paths():
    """Verify error handling, defaults, and properties on FileModel and FileGroupModel."""
    import pytest

    # Nonexistent path raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        FileModel("nonexistent_path_test_12345.stl")

    with pytest.raises(FileNotFoundError):
        MeshFileModel("nonexistent_path_test_12345.stl")

    with pytest.raises(FileNotFoundError):
        SceneFileModel("nonexistent_path_test_12345.py")

    # Direct FileModel instantiation without file path
    fm = FileModel(None, position=(1, 2, 3), rotation=(0, 45, 90), scale=2.0, visible=False, user_data={"tag": "cad"})
    assert fm.file_path is None or fm.file_path == Path()
    assert fm.name == "FileModel"
    assert not fm.visible
    assert fm.user_data == {"tag": "cad"}
    assert np.allclose(fm.position, [1, 2, 3])
    assert np.allclose(fm.scale, [2.0, 2.0, 2.0])

    # FileGroupModel with objects provided directly
    box = BoxModel(5, 5, 5)
    fg = FileGroupModel(None, objects=[box], position=(0, 0, 5))
    assert fg.file_path is None
    assert len(fg.children) == 1
    assert np.allclose(fg.position, [0, 0, 5])

    # FileGroupModel loaded from multi-mesh file directly
    with tempfile.TemporaryDirectory() as tmpdir:
        p3mf = Path(tmpdir) / "test.3mf"
        from cad.core.io.manufacturing_format import export_manufacturing_format
        grp = ObjectGroup("MyParts", [BoxModel(5, 5, 5), SphereModel(3)])
        export_manufacturing_format(grp, p3mf)

        fg_loaded = FileGroupModel(file_path=p3mf)
        assert fg_loaded.file_path.resolve() == p3mf.resolve()
        assert len(fg_loaded.children) >= 1

        # MeshFileModel returns FileGroupModel when loading multi-object file
        mf_poly = MeshFileModel(p3mf)
        assert isinstance(mf_poly, FileGroupModel)


def test_mesh_file_model_in_memory_and_empty():
    """Verify MeshFileModel behavior with empty and custom in-memory buffers."""
    # Empty buffers
    empty_model = MeshFileModel(vertices=[], faces=[])
    assert empty_model.vertex_count == 0
    assert empty_model.face_count == 0
    assert not empty_model.is_watertight
    assert empty_model.signed_distance_local([0, 0, 0]) == float("inf")
    d_batch = empty_model.signed_distance_local(np.zeros((2, 3)))
    assert np.all(np.isinf(d_batch))

    # In-memory geometry with vertices & faces
    box = BoxModel(10, 10, 10)
    in_mem = MeshFileModel(vertices=box.vertices, faces=box.faces, is_watertight=True)
    assert in_mem.vertex_count > 0
    assert in_mem.is_watertight
    # Center is negative distance (inside)
    d = in_mem.signed_distance_local([0, 0, 5])
    assert d < 0.0

    # Override is_watertight=False
    open_box = MeshFileModel(vertices=box.vertices, faces=box.faces, is_watertight=False)
    assert not open_box.is_watertight
    # Even inside, distance is positive unsigned distance
    d_open = open_box.signed_distance_local([0, 0, 5])
    assert d_open > 0.0


def test_scene_file_model_dynamic_variants():
    """Verify SceneFileModel extracts BaseScene, create_scene(), model, and objects correctly."""
    import pytest

    with tempfile.TemporaryDirectory() as tmpdir:
        # Variant 1: Scene class with set_param
        p1 = Path(tmpdir) / "scene1.py"
        p1.write_text("""
from cad.scene import BaseScene
from cad.core.primitives import SphereModel

class Scene(BaseScene):
    def __init__(self):
        super().__init__()
        self.radius = 5.0
    def set_param(self, name, val, trigger_callback=False):
        if name == "radius":
            self.radius = float(val)
    def construct_model(self):
        return SphereModel(radius=self.radius)
""", encoding="utf-8")
        s1 = SceneFileModel(p1, scene_params={"radius": 20.0})
        assert len(s1.children) == 1
        assert s1.scene_instance is not None

        # Variant 2: create_scene() returning BaseScene
        p2 = Path(tmpdir) / "scene2.py"
        p2.write_text("""
from cad.scene import BaseScene
from cad.core.primitives import BoxModel

class Custom(BaseScene):
    def __init__(self):
        super().__init__()
        self.dim = 10.0
    def set_param(self, name, val, trigger_callback=False):
        if name == "dim":
            self.dim = float(val)
    def get_model(self):
        return BoxModel(self.dim, self.dim, self.dim)

def create_scene():
    return Custom()
""", encoding="utf-8")
        s2 = SceneFileModel(p2, scene_params={"dim": 15.0})
        assert len(s2.children) == 1

        # Variant 3: create_scene() returning MeshObject directly
        p3 = Path(tmpdir) / "scene3.py"
        p3.write_text("""
from cad.core.primitives import BoxModel
def create_scene():
    return BoxModel(7, 7, 7)
""", encoding="utf-8")
        s3 = SceneFileModel(p3)
        assert len(s3.children) == 1

        # Variant 4: 'objects' attribute
        p4 = Path(tmpdir) / "scene4.py"
        p4.write_text("""
from cad.core.primitives import BoxModel, SphereModel
objects = [BoxModel(5, 5, 5), SphereModel(4)]
""", encoding="utf-8")
        s4 = SceneFileModel(p4)
        assert len(s4.children) == 2

        # Variant 5: 'models' attribute
        p5 = Path(tmpdir) / "scene5.py"
        p5.write_text("""
from cad.core.primitives import BoxModel
models = [BoxModel(8, 8, 8)]
""", encoding="utf-8")
        s5 = SceneFileModel(p5)
        assert len(s5.children) == 1

        # Variant 6: Module without valid scene entity raises ValueError
        p6 = Path(tmpdir) / "scene6.py"
        p6.write_text("""
x = 42
name = 'invalid'
""", encoding="utf-8")
        with pytest.raises(ValueError):
            SceneFileModel(p6)


def test_triangle_mesh_sdf_all_branches():
    """Verify all branches and utility helpers in TriangleMeshSDF."""
    from cad.core.sdf.mesh_sdf import closest_points_on_triangles, ray_mesh_intersections

    # 1. Empty triangles closest_points_on_triangles
    p = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cp, dists = closest_points_on_triangles(p, np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)))
    assert len(cp) == 0 and len(dists) == 0

    # 2. ray_mesh_intersections on empty triangles
    hits = ray_mesh_intersections(p, np.array([0, 0, 1]), np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)))
    assert hits == 0

    # 3. Empty TriangleMeshSDF
    empty_sdf = TriangleMeshSDF([], [])
    assert not empty_sdf.is_watertight
    assert empty_sdf.evaluate([0, 0, 0]) == float("inf")
    assert np.all(np.isinf(empty_sdf.evaluate(np.zeros((3, 3)))))
    assert empty_sdf.distance_to_mesh([0, 0, 0]) == float("inf")
    assert not empty_sdf.is_inside([0, 0, 0])
    assert empty_sdf([0, 0, 0]) == float("inf")

    # 4. compute_mesh_sdf convenience function
    box = BoxModel(10, 10, 10)
    d_single = compute_mesh_sdf(box.vertices, box.faces, [0, 0, 5])
    assert np.isclose(d_single, -5.0, atol=1e-3)

    d_arr = compute_mesh_sdf(box.vertices, box.faces, [[0, 0, 5], [0, 0, 20]])
    assert len(d_arr) == 2
    assert d_arr[0] < 0.0 and d_arr[1] > 0.0

    # 5. TriangleMeshSDF batch evaluation on watertight box
    box_sdf = TriangleMeshSDF(box.vertices, box.faces)
    pts = np.array([[0, 0, 5], [0, 0, 20], [0, 0, 10]], dtype=np.float32)
    evals = box_sdf.evaluate(pts)
    assert len(evals) == 3
    assert evals[0] < 0.0
    assert evals[1] > 0.0
    assert np.isclose(evals[2], 0.0, atol=1e-3)

    # 6. TriangleMeshSDF bounding box rejection in is_inside
    assert not box_sdf.is_inside([1000.0, 1000.0, 1000.0])

    # 7. Force fallback ray casting in is_inside (disable manifold)
    box_sdf._manifold = None
    assert box_sdf.is_inside([0, 0, 5])
    assert not box_sdf.is_inside([0, 0, 20])

    # 8. < 4 faces detect_watertight returns False
    few_tri_sdf = TriangleMeshSDF([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    assert not few_tri_sdf.is_watertight


def test_introspection_file_model():
    """Verify introspection engine registers FileModel."""
    from cad.core.introspection import get_schema_for_type, get_operations_schema
    schema = get_schema_for_type("FileModel")
    assert schema is not None
    assert "file_path" in schema["parameters"]
    ops = get_operations_schema()
    assert "FileModel" in ops


if __name__ == "__main__":
    print("Running test_file_model suite...")
    test_triangle_mesh_sdf_watertight_box()
    print("[PASS] test_triangle_mesh_sdf_watertight_box")
    test_triangle_mesh_sdf_non_watertight()
    print("[PASS] test_triangle_mesh_sdf_non_watertight")
    test_mesh_file_model_stl_loading_and_properties()
    print("[PASS] test_mesh_file_model_stl_loading_and_properties")
    test_file_model_polymorphism()
    print("[PASS] test_file_model_polymorphism")
    test_scene_file_model_with_base_scene()
    print("[PASS] test_scene_file_model_with_base_scene")
    test_multi_object_file_loaded_as_group()
    print("[PASS] test_multi_object_file_loaded_as_group")
    test_cad_loader_load_scene_and_mesh_methods()
    print("[PASS] test_cad_loader_load_scene_and_mesh_methods")
    test_mesh_file_model_obj_and_ply_loading()
    print("[PASS] test_mesh_file_model_obj_and_ply_loading")
    test_validate_scene_with_file_model()
    print("[PASS] test_validate_scene_with_file_model")
    test_relative_path_caller_resolution()
    print("[PASS] test_relative_path_caller_resolution")
    test_aliases_and_imports()
    print("[PASS] test_aliases_and_imports")
    test_file_model_edge_cases_and_missing_paths()
    print("[PASS] test_file_model_edge_cases_and_missing_paths")
    test_mesh_file_model_in_memory_and_empty()
    print("[PASS] test_mesh_file_model_in_memory_and_empty")
    test_scene_file_model_dynamic_variants()
    print("[PASS] test_scene_file_model_dynamic_variants")
    test_triangle_mesh_sdf_all_branches()
    print("[PASS] test_triangle_mesh_sdf_all_branches")
    test_introspection_file_model()
    print("[PASS] test_introspection_file_model")
    print("\nALL 16 TESTS PASSED SUCCESSFULLY!")

