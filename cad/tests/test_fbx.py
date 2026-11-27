"""
Comprehensive unit and integration tests for Autodesk FBX (.fbx) export and import.
Tests Binary FBX 7.4, ASCII FBX, in-memory bytes, assemblies/transforms, colors,
units, FileModel/SceneLoader, trimesh integration, and optional Blender bpy interop.
"""

from __future__ import annotations
import io
from pathlib import Path
import numpy as np
import pytest
import trimesh

from cad.core import (
    BoxModel,
    SphereModel,
    MeshObject,
    ObjectGroup,
    CADPart,
    Bone,
    SkinBinding,
    FileModel,
)
from cad.core.io import (
    CADExporter,
    CADLoader,
    export_fbx,
    export_fbx_to_bytes,
    load_fbx,
    load_fbx_from_bytes,
    is_fbx_file,
)
from cad.core.io.fbx import (
    FBX_BINARY_MAGIC,
    _triangulate_polygon_vertex_index,
)
from cad.core.common.capabilities import get_available_formats
from cad.core.common.errors import CADDomainError
from cad.core.introspection import inspect_mesh_file
from cad.scene import load_scene_from_file


def test_fbx_in_supported_formats():
    assert "fbx" in CADExporter.supported_formats()
    assert "fbx" in CADLoader.supported_formats()
    assert "FBX" in get_available_formats()


def test_single_mesh_binary_roundtrip(tmp_path: Path):
    box = BoxModel(20, 30, 40, name="Bracket", color=(255, 100, 50, 255))
    out_file = tmp_path / "bracket.fbx"

    exported_path = CADExporter.export(box, out_file)
    assert exported_path == out_file.resolve()
    assert out_file.is_file()
    assert out_file.read_bytes().startswith(FBX_BINARY_MAGIC)
    assert is_fbx_file(out_file) is True

    loaded = CADLoader.load(out_file)
    assert isinstance(loaded, MeshObject)
    assert loaded.name == "Bracket"
    assert loaded.vertex_count == box.vertex_count
    assert loaded.face_count == box.face_count
    assert loaded.color == (255, 100, 50, 255)
    np.testing.assert_allclose(loaded.vertices.min(axis=0), box.vertices.min(axis=0), atol=1e-4)
    np.testing.assert_allclose(loaded.vertices.max(axis=0), box.vertices.max(axis=0), atol=1e-4)


def test_single_mesh_ascii_roundtrip(tmp_path: Path):
    box = BoxModel(10, 15, 25, name="AsciiBox", color=(80, 200, 120, 255))
    out_file = tmp_path / "ascii_box.fbx"

    CADExporter.export(box, out_file, file_format="fbx_ascii")
    raw = out_file.read_bytes()
    assert not raw.startswith(FBX_BINARY_MAGIC)
    assert b"FBXHeaderExtension:" in raw
    assert is_fbx_file(out_file) is True
    assert is_fbx_file(raw) is True

    loaded = CADLoader.load_fbx(out_file)
    assert isinstance(loaded, MeshObject)
    assert loaded.name == "AsciiBox"
    assert loaded.vertex_count == box.vertex_count
    assert loaded.face_count == box.face_count
    assert loaded.color == (80, 200, 120, 255)
    np.testing.assert_allclose(loaded.vertices.min(axis=0), box.vertices.min(axis=0), atol=1e-4)
    np.testing.assert_allclose(loaded.vertices.max(axis=0), box.vertices.max(axis=0), atol=1e-4)


def test_assembly_hierarchy_transforms_and_colors(tmp_path: Path):
    b1 = BoxModel(10, 10, 10, name="LeftBlock", color=(255, 0, 0, 255))
    b1.position = (-20.0, 0.0, 0.0)

    b2 = BoxModel(10, 10, 10, name="RightBlock", color=(0, 255, 0, 200))
    b2.position = (20.0, 5.0, 0.0)
    b2.rotation = (0.0, 0.0, 45.0)

    grp = ObjectGroup(name="DualAssembly", objects=[b1, b2])

    for ascii_mode in (False, True):
        out_file = tmp_path / f"assembly_{'ascii' if ascii_mode else 'bin'}.fbx"
        export_fbx(grp, out_file, ascii=ascii_mode)
        loaded = load_fbx(out_file)
        assert isinstance(loaded, ObjectGroup)
        assert loaded.name == "DualAssembly"
        assert len(loaded.children) == 2

        c1, c2 = loaded.children[0], loaded.children[1]
        assert c1.name == "LeftBlock"
        assert c2.name == "RightBlock"
        assert c1.color == (255, 0, 0, 255)
        assert c2.color == (0, 255, 0, 200)

        # Verify world-space bounding centers reflect transforms
        np.testing.assert_allclose(c1.get_vertices().mean(axis=0), [-20.0, 0.0, 5.0], atol=1e-3)
        np.testing.assert_allclose(c2.get_vertices().mean(axis=0), [20.0, 5.0, 5.0], atol=1e-3)


def test_nested_object_group_hierarchy_roundtrip(tmp_path: Path):
    leaf_a = BoxModel(10, 10, 10, name="LeafA", color=(255, 50, 50, 255))
    leaf_a.position = (5.0, 0.0, 0.0)
    leaf_b = BoxModel(10, 10, 10, name="LeafB", color=(50, 50, 255, 255))
    leaf_b.position = (-5.0, 0.0, 0.0)

    sub_group = ObjectGroup(name="SubArm", objects=[leaf_a, leaf_b])
    sub_group.position = (0.0, 10.0, 0.0)

    root_group = ObjectGroup(name="RobotRoot", objects=[sub_group])
    root_group.position = (100.0, 0.0, 0.0)
    # Trigger world-space vertex caching (as the 3D viewer does) before exporting
    _ = root_group.get_vertices()

    out_file = tmp_path / "nested_hierarchy.fbx"
    export_fbx(root_group, out_file)

    loaded = load_fbx(out_file)
    assert isinstance(loaded, ObjectGroup)
    assert loaded.name == "RobotRoot"
    np.testing.assert_allclose(loaded.position, [100.0, 0.0, 0.0], atol=1e-4)
    assert len(loaded.children) == 1

    loaded_sub = loaded.children[0]
    assert isinstance(loaded_sub, ObjectGroup)
    assert loaded_sub.name == "SubArm"
    np.testing.assert_allclose(loaded_sub.position, [0.0, 10.0, 0.0], atol=1e-4)
    assert len(loaded_sub.children) == 2

    la, lb = loaded_sub.children
    assert la.name == "LeafA"
    assert lb.name == "LeafB"
    # World-space centers propagate RobotRoot (100,0,0) + SubArm (0,10,0) + Leaf (+/-5,0,5)
    sub_world_tf = loaded_sub.get_child_transform(loaded.transform_matrix)
    np.testing.assert_allclose(la.get_vertices(sub_world_tf).mean(axis=0), [105.0, 10.0, 5.0], atol=1e-3)
    np.testing.assert_allclose(lb.get_vertices(sub_world_tf).mean(axis=0), [95.0, 10.0, 5.0], atol=1e-3)

    from cad.core.io.blender import has_bpy
    if has_bpy():
        import bpy
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(out_file))
        obj_map = {o.name: o for o in bpy.data.objects}
        assert "RobotRoot" in obj_map and obj_map["RobotRoot"].type == "EMPTY"
        assert "SubArm" in obj_map and obj_map["SubArm"].parent == obj_map["RobotRoot"]
        assert "LeafA" in obj_map and obj_map["LeafA"].parent == obj_map["SubArm"]
        assert "LeafB" in obj_map and obj_map["LeafB"].parent == obj_map["SubArm"]


def test_in_memory_bytes_roundtrip():
    sph = SphereModel(radius=12.0, name="Ball", color=(100, 150, 250, 255))
    data = CADExporter.export_to_bytes(sph, file_format="fbx")
    assert data.startswith(FBX_BINARY_MAGIC)
    assert is_fbx_file(data) is True
    assert is_fbx_file(io.BytesIO(data)) is True

    loaded = CADLoader.load_from_bytes(data, file_format="fbx", name="Ball")
    assert isinstance(loaded, MeshObject)
    assert loaded.vertex_count == sph.vertex_count
    assert loaded.face_count == sph.face_count


def test_unit_scaling_roundtrip(tmp_path: Path):
    box = BoxModel(20, 20, 20, name="UnitBox")
    out_cm = tmp_path / "unit_cm.fbx"
    export_fbx(box, out_cm, unit="cm")
    loaded = load_fbx(out_cm)
    assert isinstance(loaded, MeshObject)
    # 20 units in cm -> 200 mm after unit conversion on load
    extents = loaded.vertices.max(axis=0) - loaded.vertices.min(axis=0)
    np.testing.assert_allclose(extents, [200.0, 200.0, 200.0], atol=1e-3)


def test_trimesh_integration_and_introspection(tmp_path: Path):
    tm = trimesh.creation.box(extents=[10.0, 20.0, 30.0])
    fbx_bytes = tm.export(file_type="fbx")
    assert isinstance(fbx_bytes, (bytes, bytearray))
    assert bytes(fbx_bytes).startswith(FBX_BINARY_MAGIC)

    loaded_tm = trimesh.load(io.BytesIO(fbx_bytes), file_type="fbx", force="mesh")
    assert isinstance(loaded_tm, trimesh.Trimesh)
    assert len(loaded_tm.faces) == len(tm.faces)
    np.testing.assert_allclose(loaded_tm.extents, [10.0, 20.0, 30.0], atol=1e-3)

    p = tmp_path / "inspect_box.fbx"
    p.write_bytes(fbx_bytes)
    info = inspect_mesh_file(p)
    assert info["format"] == "fbx"
    assert info["triangles"] == len(tm.faces)


def test_file_model_and_scene_loader(tmp_path: Path):
    box = BoxModel(15, 15, 15, name="SceneBox")
    fbx_path = tmp_path / "scene_box.fbx"
    export_fbx(box, fbx_path)

    fm = FileModel(fbx_path)
    assert fm.face_count == box.face_count

    entry = load_scene_from_file(fbx_path)
    assert entry.stem == "scene_box"
    scene_inst = entry.factory()
    model = scene_inst.get_model()
    assert model.face_count == box.face_count


def test_ngon_triangulation():
    # One quad (0,1,2,~3) and one pentagon (4,5,6,7,~8)
    poly_idx = np.array([0, 1, 2, -4, 4, 5, 6, 7, -9], dtype=np.int32)
    tris = _triangulate_polygon_vertex_index(poly_idx)
    assert tris.shape == (5, 3)
    assert tris[0].tolist() == [0, 1, 2]
    assert tris[1].tolist() == [0, 2, 3]
    assert tris[2].tolist() == [4, 5, 6]
    assert tris[3].tolist() == [4, 6, 7]
    assert tris[4].tolist() == [4, 7, 8]


def test_fbx_error_handling_and_detection(tmp_path: Path):
    with pytest.raises(CADDomainError):
        load_fbx_from_bytes(b"")
    with pytest.raises(CADDomainError):
        load_fbx_from_bytes(b"NOT_AN_FBX_FILE")
    with pytest.raises(FileNotFoundError):
        load_fbx(tmp_path / "missing.fbx")

    bad_file = tmp_path / "not_fbx.txt"
    bad_file.write_text("hello world", encoding="utf-8")
    assert is_fbx_file(bad_file) is False
    assert is_fbx_file(b"hello world") is False


def test_bones_and_skinning_roundtrip(tmp_path: Path):
    root_bone = Bone(name="RootBone", length=20.0)
    tip_bone = Bone(name="TipBone", length=15.0)
    tip_bone.position = (0.0, 0.0, 20.0)
    root_bone.add(tip_bone)

    box = BoxModel(10, 10, 30, name="ArmMesh")
    skinned = MeshObject(
        name="ArmMesh",
        vertices=box.vertices.copy(),
        faces=box.faces.copy(),
        color=(200, 160, 120, 255),
    )
    n_verts = len(skinned.vertices)
    weights = np.zeros((n_verts, 2), dtype=np.float32)
    for i, v in enumerate(skinned.vertices):
        if v[2] < 15.0:
            weights[i] = [1.0, 0.0]
        else:
            weights[i] = [0.25, 0.75]
    skinned.skin_binding = SkinBinding(
        bones=[root_bone, tip_bone],
        target_mesh=skinned,
        weights=weights,
        skin_method="classic_linear",
    )

    rig_group = ObjectGroup(name="CharacterRig", objects=[root_bone, skinned])

    for ascii_mode in (False, True):
        out_file = tmp_path / f"rig_{'ascii' if ascii_mode else 'bin'}.fbx"
        export_fbx(rig_group, out_file, ascii=ascii_mode)

        loaded = load_fbx(out_file)
        assert isinstance(loaded, ObjectGroup)
        assert loaded.name == "CharacterRig"
        assert len(loaded.children) == 2

        loaded_root_bone, loaded_mesh = loaded.children
        assert isinstance(loaded_root_bone, Bone)
        assert loaded_root_bone.name == "RootBone"
        assert np.isclose(loaded_root_bone.length, 20.0, atol=1e-3)
        assert len(loaded_root_bone.child_bones) == 1

        loaded_tip_bone = loaded_root_bone.child_bones[0]
        assert loaded_tip_bone.name == "TipBone"
        assert np.isclose(loaded_tip_bone.length, 15.0, atol=1e-3)
        np.testing.assert_allclose(loaded_tip_bone.position, [0.0, 0.0, 20.0], atol=1e-3)

        assert isinstance(loaded_mesh, MeshObject)
        assert loaded_mesh.skin_binding is not None
        assert loaded_mesh.skin_binding.num_bones == 2
        assert [b.name for b in loaded_mesh.skin_binding.bones] == ["RootBone", "TipBone"]
        np.testing.assert_allclose(loaded_mesh.skin_binding.weights, weights, atol=1e-4)

    from cad.core.io.blender import has_bpy
    if has_bpy():
        import bpy
        bin_file = tmp_path / "rig_bin.fbx"
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(bin_file))
        armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        assert len(armatures) == 1
        bone_names = {b.name for b in armatures[0].data.bones}
        assert {"RootBone", "TipBone"}.issubset(bone_names)
        # Bones must point along +Z in Blender/FBX (not perpendicular along +Y)
        b_map = {b.name: b for b in armatures[0].data.bones}
        np.testing.assert_allclose(list(b_map["RootBone"].head_local), [0.0, 0.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(list(b_map["RootBone"].tail_local), [0.0, 0.0, 20.0], atol=1e-3)
        np.testing.assert_allclose(list(b_map["TipBone"].head_local), [0.0, 0.0, 20.0], atol=1e-3)
        tip_dir = np.array(b_map["TipBone"].tail_local) - np.array(b_map["TipBone"].head_local)
        assert np.allclose(tip_dir[:2], [0.0, 0.0], atol=1e-3) and tip_dir[2] > 0.0
        assert len(meshes) == 1
        vg_names = {vg.name for vg in meshes[0].vertex_groups}
        assert {"RootBone", "TipBone"}.issubset(vg_names)


def test_transform_weights_skinning_export(tmp_path: Path):
    root_bone = Bone(name="WristBone", length=20.0)
    tip_bone = Bone(name="HandBone", length=15.0)
    tip_bone.position = (0.0, 0.0, 20.0)
    root_bone.add(tip_bone)

    box = BoxModel(4, 4, 4, name="WatchModule")
    box.position = (5.0, 0.0, 20.0)
    box.skin_binding = SkinBinding(
        bones=[root_bone, tip_bone],
        target_mesh=box,
        transform_weights=[0.5, 0.5],
        skin_method="dual_quaternion",
    )
    rig = ObjectGroup(name="WristRig", objects=[root_bone, box])
    out_file = tmp_path / "transform_weights_rig.fbx"
    export_fbx(rig, out_file)

    loaded = load_fbx(out_file)
    assert isinstance(loaded, ObjectGroup)
    loaded_watch = loaded.children[1]
    assert loaded_watch.skin_binding is not None
    assert [b.name for b in loaded_watch.skin_binding.bones] == ["WristBone", "HandBone"]
    np.testing.assert_allclose(loaded_watch.skin_binding.weights, 0.5, atol=1e-4)


def test_bpy_fbx_interoperability(tmp_path: Path):
    from cad.core.io.blender import has_bpy
    if not has_bpy():
        pytest.skip("bpy not installed in this environment")
    import bpy

    box = BoxModel(20, 30, 40, name="InteropBox")
    cad_fbx = tmp_path / "cad_out.fbx"
    export_fbx(box, cad_fbx)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(cad_fbx))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(meshes) == 1
    assert meshes[0].name == "InteropBox"
    np.testing.assert_allclose(list(meshes[0].dimensions), [0.02, 0.03, 0.04], atol=1e-4)

    blender_fbx = tmp_path / "blender_out.fbx"
    bpy.ops.export_scene.fbx(filepath=str(blender_fbx))
    loaded = load_fbx(blender_fbx)
    assert isinstance(loaded, MeshObject)
    assert loaded.vertex_count == 8
    assert loaded.face_count == 12


def _make_multi_material_ascii_fbx() -> str:
    """Build a minimal valid ASCII FBX containing 1 mesh with 2 ByPolygon materials (Skin & Eyeballs)."""
    return """\
; FBX 7.4.0 project file
FBXHeaderExtension:  {
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}
GlobalSettings:  {
    Version: 1000
    Properties70:  {
        P: "UnitScaleFactor", "double", "Number", "", 0.1
    }
}
Objects:  {
    Geometry: 100, "Geometry::CharGeo", "Mesh" {
        Vertices: *24 {
            a: 0,0,0, 10,0,0, 10,10,0, 0,10,0, 20,0,50, 24,0,50, 24,4,50, 20,4,50
        }
        PolygonVertexIndex: *8 {
            a: 0,1,2,-4, 4,5,6,-8
        }
        LayerElementMaterial: 0 {
            Version: 101
            Name: ""
            MappingInformationType: "ByPolygon"
            ReferenceInformationType: "IndexToDirect"
            Materials: *2 {
                a: 0,1
            }
        }
    }
    Model: 200, "Model::CharacterMesh", "Mesh" {
        Version: 232
        Properties70:  {
            P: "Lcl Translation", "Lcl Translation", "", "A", 0, 0, 0
            P: "Lcl Rotation", "Lcl Rotation", "", "A", 0, 0, 0
            P: "Lcl Scaling", "Lcl Scaling", "", "A", 1, 1, 1
        }
    }
    Material: 301, "Material::Skin", "" {
        Version: 102
        Properties70:  {
            P: "DiffuseColor", "Color", "", "A", 0.9, 0.7, 0.6
        }
    }
    Material: 302, "Material::Eyeballs", "" {
        Version: 102
        Properties70:  {
            P: "DiffuseColor", "Color", "", "A", 1.0, 1.0, 1.0
        }
    }
}
Connections:  {
    C: "OO", 100, 200
    C: "OO", 301, 200
    C: "OO", 302, 200
    C: "OO", 200, 0
}
"""


def test_fbx_material_groups_and_split_by_material(tmp_path: Path):
    """FBX loader exposes ByPolygon material groups and optional split_by_material=True."""
    from cad.core.geometry.file_model import FileModel

    fbx_path = tmp_path / "character_mats.fbx"
    fbx_path.write_text(_make_multi_material_ascii_fbx(), encoding="utf-8")

    # 1. Default load preserves single mesh + exposes material_groups & vertex masks
    mesh = FileModel(fbx_path)
    assert isinstance(mesh, MeshObject)
    assert set(mesh.material_groups.keys()) == {"Skin", "Eyeballs"}
    assert mesh.material_groups["Skin"]["face_count"] == 2
    assert mesh.material_groups["Eyeballs"]["face_count"] == 2

    eye_mask = mesh.get_material_vertex_mask("eyeball")
    assert eye_mask.shape == (8,)
    assert int(eye_mask.sum()) == 4
    assert np.all(eye_mask[4:])
    assert not np.any(eye_mask[:4])
    assert int(mesh.get_material_vertex_mask("eyeball", exact=True).sum()) == 0
    assert int(mesh.get_material_vertex_mask("Eyeballs", exact=True).sum()) == 4

    # 2. split_by_material=True produces an ObjectGroup of compact per-material meshes
    split_grp = FileModel(fbx_path, split_by_material=True)
    assert isinstance(split_grp, ObjectGroup)
    child_names = {c.name for c in split_grp.children}
    assert "CharacterMesh_Skin" in child_names
    assert "CharacterMesh_Eyeballs" in child_names
    for child in split_grp.children:
        assert child.vertex_count == 4
        assert child.face_count == 2


def test_mesh_split_islands_and_info():
    """MeshObject.split_islands and get_islands_info separate disconnected shells largest-first."""
    body = BoxModel(40.0, 20.0, 80.0, name="Body")
    eye_l = BoxModel(4.0, 4.0, 4.0, name="EyeL").translate(-8.0, -10.0, 70.0)
    eye_r = BoxModel(4.0, 4.0, 4.0, name="EyeR").translate(8.0, -10.0, 70.0)

    v_list = [body.get_vertices(), eye_l.get_vertices(), eye_r.get_vertices()]
    f_list = []
    offset = 0
    for m, v in zip([body, eye_l, eye_r], v_list):
        f_list.append(m.get_faces() + offset)
        offset += len(v)
    merged = MeshObject(name="MergedChar", vertices=np.vstack(v_list), faces=np.vstack(f_list))

    infos = merged.get_islands_info()
    assert len(infos) == 3
    islands = merged.split_islands()
    assert len(islands) == 3
    for isl in islands:
        assert isl.vertex_count == 8
        assert isl.face_count == 12
        assert "source_vertex_indices" in isl.user_data


def test_inspect_mesh_file_multi_mesh_fbx_and_cli(tmp_path: Path, capsys):
    """cad info --mesh handles multi-mesh & rigged FBX without 'Scene object is not iterable'."""
    import json
    import trimesh
    from cad.core.geometry.bone import Bone
    from cad.core.introspection import inspect_mesh_file, run_introspection_cli

    body = BoxModel(30.0, 20.0, 60.0, name="Doug_Body")
    hair = BoxModel(22.0, 22.0, 12.0, name="Doug_Hair").translate(0.0, 0.0, 62.0)
    root = Bone("Pelvis", length=20.0)
    spine = Bone("Spine", length=25.0)
    root.add_child_bone(spine, position=[0.0, 0.0, 20.0])
    root.skin(body, skin_method="dual_quaternion")

    grp = ObjectGroup("DougScene", [body, hair, root])
    fbx_path = tmp_path / "doug_multi.fbx"
    export_fbx(grp, fbx_path)

    # 1. Direct trimesh.load(..., force="mesh") must not fail with 'Scene object is not iterable'
    tm_loaded = trimesh.load(str(fbx_path), force="mesh")
    assert len(tm_loaded.faces) == body.face_count + hair.face_count

    # 2. inspect_mesh_file reports per-object details, islands, and bones
    info = inspect_mesh_file(fbx_path)
    assert info["format"] == "fbx"
    assert len(info["objects"]) == 2
    assert {o["name"] for o in info["objects"]} == {"Doug_Body", "Doug_Hair"}
    assert len(info["bones"]) == 2
    assert [b["name"] for b in info["bones"]] == ["Pelvis", "Spine"]

    # 3. CLI --json and human-readable modes both succeed with exit code 0
    assert run_introspection_cli(["info", "--mesh", str(fbx_path), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["format"] == "fbx"
    assert len(parsed["objects"]) == 2

    assert run_introspection_cli(["info", "--mesh", str(fbx_path)]) == 0
    text_out = capsys.readouterr().out
    assert "Doug_Body" in text_out
    assert "Bones: 2" in text_out
