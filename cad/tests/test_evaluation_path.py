import pytest
import numpy as np
from cad.core.geometry.enums import EvaluationPath, BooleanPath, CSGOperation
from cad.core.geometry.object import MeshObject
from cad.core.primitives import BoxModel, CylinderModel
from cad.core.sdf import (
    SDFModel,
    SDFGroup,
    DifferenceOp,
    UnionOp,
    IntersectionOp,
    SmoothUnionOp,
    resolve_evaluation_path,
    is_sdf_object,
)
from cad.core.modeling.features import mesh_boolean


def test_evaluation_path_enum():
    assert EvaluationPath.AUTO == "auto"
    assert EvaluationPath.CSG == "csg"
    assert EvaluationPath.SDF == "sdf"
    assert BooleanPath == EvaluationPath

    assert EvaluationPath.from_value("CSG") == EvaluationPath.CSG
    assert EvaluationPath.from_value("sdf") == EvaluationPath.SDF
    assert EvaluationPath.from_value("auto") == EvaluationPath.AUTO


def test_auto_path_with_meshes_chooses_csg():
    # Two small meshes (< 2000 vertices)
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    assert not is_sdf_object(b1)
    assert not is_sdf_object(c1)
    assert b1.get_result_type() is BoxModel

    # AUTO resolution with DifferenceOp on meshes -> MUST BE CSG
    path = resolve_evaluation_path(DifferenceOp(), [b1, c1], EvaluationPath.AUTO)
    assert path == EvaluationPath.CSG

    # SDFGroup with AUTO -> evaluates via CSG
    grp = SDFGroup("MeshDiff", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.AUTO)
    assert grp.path == EvaluationPath.AUTO
    assert grp.get_result_type() is MeshObject
    assert not grp.is_sdf_object
    assert len(grp.faces) > 0


def test_auto_path_with_sdf_operand_chooses_sdf():
    b1 = BoxModel(10, 10, 10)
    sdf_obj = SDFModel(lambda p: np.linalg.norm(p, axis=-1) - 5.0, bounding_box=((-5, -5, -5), (5, 5, 5)))

    assert is_sdf_object(sdf_obj)
    assert sdf_obj.get_result_type() is SDFModel

    # AUTO resolution with one SDF operand -> MUST BE SDF
    path = resolve_evaluation_path(DifferenceOp(), [b1, sdf_obj], EvaluationPath.AUTO)
    assert path == EvaluationPath.SDF

    grp = SDFGroup("MixedDiff", objects=[b1, sdf_obj], op=DifferenceOp(), path=EvaluationPath.AUTO)
    assert grp.get_result_type() is SDFModel
    assert grp.is_sdf_object


def test_auto_path_with_smooth_op_chooses_sdf():
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    # SmoothUnionOp requires continuous SDF -> MUST BE SDF even with two meshes
    path = resolve_evaluation_path(SmoothUnionOp(k=2.0), [b1, c1], EvaluationPath.AUTO)
    assert path == EvaluationPath.SDF

    grp = SDFGroup("SmoothUnion", objects=[b1, c1], op=SmoothUnionOp(k=2.0), path=EvaluationPath.AUTO)
    assert grp.get_result_type() is SDFModel
    assert grp.is_sdf_object


def test_explicit_path_overrides():
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    # Explicitly force SDF path on meshes
    grp_sdf = SDFGroup("ForceSDF", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.SDF)
    assert grp_sdf.get_result_type() is SDFModel
    assert grp_sdf.is_sdf_object

    # Explicitly force CSG path
    grp_csg = SDFGroup("ForceCSG", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.CSG)
    assert grp_csg.get_result_type() is MeshObject
    assert not grp_csg.is_sdf_object


def test_mesh_boolean_returns_sdf_object_when_sdf_path_chosen():
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    # When CSG path chosen (default for meshes)
    part_csg = mesh_boolean("cut", b1, c1, path=EvaluationPath.CSG)
    assert part_csg.get_result_type() is MeshObject
    assert not part_csg.is_sdf_object

    # When SDF path explicitly chosen
    part_sdf = mesh_boolean("cut", b1, c1, path=EvaluationPath.SDF)
    assert part_sdf.get_result_type() is SDFModel
    assert part_sdf.is_sdf_object
    assert isinstance(part_sdf, SDFGroup)


def test_stand_subtraction_with_auto_path(tmp_path):
    """
    Verify auto-evaluation path with a multi-part 3MF FileModel and transformed primitive.
    Ensures polygonal file models under DifferenceOp with AUTO path automatically select
    the exact Manifold3D CSG path without falling back to SDF voxelization.
    """
    import trimesh
    from cad.scene import FileModel, OriginMode

    # Generate a lightweight multi-part 3MF model on-the-fly
    p_3mf = tmp_path / "test_stand.3mf"
    base_box = trimesh.creation.box(extents=(40.0, 40.0, 20.0))
    bracket = trimesh.creation.box(extents=(20.0, 30.0, 10.0))
    controller_part_mesh = trimesh.creation.box(extents=(30.0, 30.0, 30.0))
    scene_3mf = trimesh.Scene([base_box, bracket, controller_part_mesh])
    scene_3mf.export(str(p_3mf), file_type="3mf")

    # Load 3MF via FileModel
    stand = FileModel(p_3mf)
    assert len(stand.children) >= 3

    controller_part = stand.children[2]
    controller_part.rotation = (90.0, 0.0, -90.0)
    controller_part.position = (0.0, 0.0, 10.0)

    slot_cylinder = CylinderModel(radius=8.0, height=40.0, segments=32, origin_mode=OriginMode.CENTER)
    slot_cylinder.position = (0.0, 0.0, 10.0)

    # Use regular DifferenceOp with AUTO path
    sdf_stand = SDFGroup(
        name="OutlineControllerStand",
        objects=[controller_part, slot_cylinder],
        op=DifferenceOp(),
        path=EvaluationPath.AUTO,
    )

    assert sdf_stand.get_result_type() is MeshObject
    assert not sdf_stand.is_sdf_object
    assert len(sdf_stand.faces) > 0
    assert len(sdf_stand.vertices) > 0
