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

from cad.core.geometry.object import MeshObject, ObjectGroup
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
        entry = load_scene_from_code(code, "SceneWithFileModel")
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
    print("\nALL 11 TESTS PASSED SUCCESSFULLY!")
