import pytest
import numpy as np
from cad.core.geometry.enums import EvaluationPath, BooleanPath, CSGOperation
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
    assert b1.get_result_type() == "mesh"

    # AUTO resolution with DifferenceOp on meshes -> MUST BE CSG
    path = resolve_evaluation_path(DifferenceOp(), [b1, c1], EvaluationPath.AUTO)
    assert path == EvaluationPath.CSG

    # SDFGroup with AUTO -> evaluates via CSG
    grp = SDFGroup("MeshDiff", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.AUTO)
    assert grp.path == EvaluationPath.AUTO
    assert grp.get_result_type() == "csg"
    assert not grp.is_sdf_object
    assert len(grp.faces) > 0


def test_auto_path_with_sdf_operand_chooses_sdf():
    b1 = BoxModel(10, 10, 10)
    sdf_obj = SDFModel(lambda p: np.linalg.norm(p, axis=-1) - 5.0, bounding_box=((-5, -5, -5), (5, 5, 5)))

    assert is_sdf_object(sdf_obj)
    assert sdf_obj.get_result_type() == "sdf"

    # AUTO resolution with one SDF operand -> MUST BE SDF
    path = resolve_evaluation_path(DifferenceOp(), [b1, sdf_obj], EvaluationPath.AUTO)
    assert path == EvaluationPath.SDF

    grp = SDFGroup("MixedDiff", objects=[b1, sdf_obj], op=DifferenceOp(), path=EvaluationPath.AUTO)
    assert grp.get_result_type() == "sdf"
    assert grp.is_sdf_object


def test_auto_path_with_smooth_op_chooses_sdf():
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    # SmoothUnionOp requires continuous SDF -> MUST BE SDF even with two meshes
    path = resolve_evaluation_path(SmoothUnionOp(k=2.0), [b1, c1], EvaluationPath.AUTO)
    assert path == EvaluationPath.SDF

    grp = SDFGroup("SmoothUnion", objects=[b1, c1], op=SmoothUnionOp(k=2.0), path=EvaluationPath.AUTO)
    assert grp.get_result_type() == "sdf"
    assert grp.is_sdf_object


def test_explicit_path_overrides():
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    # Explicitly force SDF path on meshes
    grp_sdf = SDFGroup("ForceSDF", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.SDF)
    assert grp_sdf.get_result_type() == "sdf"
    assert grp_sdf.is_sdf_object

    # Explicitly force CSG path
    grp_csg = SDFGroup("ForceCSG", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.CSG)
    assert grp_csg.get_result_type() == "csg"
    assert not grp_csg.is_sdf_object


def test_mesh_boolean_returns_sdf_object_when_sdf_path_chosen():
    b1 = BoxModel(10, 10, 10)
    c1 = CylinderModel(3, 15)

    # When CSG path chosen (default for meshes)
    part_csg = mesh_boolean("cut", b1, c1, path=EvaluationPath.CSG)
    assert part_csg.get_result_type() == "csg"
    assert not part_csg.is_sdf_object

    # When SDF path explicitly chosen
    part_sdf = mesh_boolean("cut", b1, c1, path=EvaluationPath.SDF)
    assert part_sdf.get_result_type() == "sdf"
    assert part_sdf.is_sdf_object
    assert isinstance(part_sdf, SDFGroup)


def test_stand_subtraction_with_auto_path():
    # Verify the actual scenario
    from cad.scene import FileModel, OriginMode
    stand_path = r"G:\Mon disque\3D Printing\Headset stand with or without controller holder\Headset_Stand.3mf"
    stand = FileModel(stand_path)
    controller_part = stand.children[2]
    controller_part.rotation = (90.0, 0.0, -90.0)
    controller_part.position = (24.0, 112.70, 196.46)

    slot_cylinder = CylinderModel(radius=13.65, height=1.43, segments=64, origin_mode=OriginMode.GROUND)
    slot_cylinder.position = (-0.30, -38.10, 43.74)
    slot_cylinder.rotation = (78.0, 0.0, 0.0)

    # Use regular DifferenceOp with AUTO path (no CompositeOp needed!)
    sdf_stand = SDFGroup(
        name="OutlineControllerStand",
        objects=[controller_part, slot_cylinder],
        op=DifferenceOp(),
        path=EvaluationPath.AUTO,
    )

    assert sdf_stand.get_result_type() == "csg"
    assert not sdf_stand.is_sdf_object
    # Should have exact CSG face count (1016 faces, 510 vertices)
    assert len(sdf_stand.faces) == 1016
    assert len(sdf_stand.vertices) == 510
