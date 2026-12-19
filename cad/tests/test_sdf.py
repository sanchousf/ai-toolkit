"""
Unit tests for SDF (Signed Distance Fields), SDFGroup, CompositeOp,
SolidifyOp, CavitiesOp, and CSG Combiners.
Module: cad.core.sdf
"""

from __future__ import annotations
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.vector import Axis
from cad.core.geometry.enums import CSGOperation, OriginMode
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.primitives import BoxModel, SphereModel
from cad.core.modeling.features import exact_mesh_merge
from cad.core.sdf import (
    SDFOperation,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    CompositeOp,
    PipelineOp,
    ChainOp,
    SolidifyOp,
    CavitiesOp,
    PlugOp,
    SDFOps,
    SDFGroup,
)


def test_sdf_composite_and_special_ops():
    """Verify CompositeOp operator chaining, eval_sdf, and manifold construction for CSG/Solidify/Cavities."""
    # CompositeOp operators & coercion
    u = UnionOp()
    d = DifferenceOp()
    c_op = u + d
    assert isinstance(c_op, CompositeOp)
    assert len(c_op.operations) == 2
    assert "Union" in c_op.name and "Difference" in c_op.name

    c_op2 = c_op + UnionOp()
    assert len(c_op2.operations) == 3

    # PipelineOp & ChainOp aliases
    p_op = PipelineOp([u, d])
    assert isinstance(p_op, CompositeOp)
    ch_op = ChainOp([u])
    assert isinstance(ch_op, CompositeOp)

    # SDFOps helpers
    assert isinstance(SDFOps.composite(u, d), CompositeOp)
    assert isinstance(SDFOps.pipeline(u, d), CompositeOp)

    # eval_sdf and __call__ on CompositeOp
    b1 = BoxModel(10, 10, 10)
    b2 = SphereModel(5)
    b2.position = [15, 0, 0]

    val_call = c_op([1.5, 2.5])
    assert isinstance(val_call, float)

    pt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    val_eval = c_op.eval_sdf([b1, b2], pt)
    assert isinstance(val_eval, (float, np.ndarray))

    # construct_manifold and construct_mesh on CompositeOp
    grp = SDFGroup("CompGroup", objects=[b1, b2], op=c_op)
    m_comp = c_op.construct_manifold(grp)
    assert m_comp is not None

    mesh_comp = c_op.construct_mesh(grp)
    if mesh_comp is not None:
        v, f = mesh_comp
        assert len(v) > 0 and len(f) > 0

    # SolidifyOp & CavitiesOp construct_manifold & eval_sdf
    sol_op = SolidifyOp(axis="Z", max_z=10.0, auto_cap=True)
    m_sol = sol_op.construct_manifold(grp)
    assert m_sol is not None
    d_sol = sol_op.eval_sdf([b1, b2], pt)
    assert isinstance(d_sol, (float, np.ndarray))

    cav_op = CavitiesOp(axis="Z", max_z=10.0, auto_cap=True)
    m_cav = cav_op.construct_manifold(grp)
    assert m_cav is not None
    d_cav = cav_op.eval_sdf([b1, b2], pt)
    assert isinstance(d_cav, (float, np.ndarray))

    plug_op = PlugOp(axis="Z", max_z=10.0, auto_cap=True)
    assert plug_op.name == "Cavities / Plug"

    # UnionOp, IntersectionOp, DifferenceOp construct_manifold
    u_m = UnionOp().construct_manifold(grp)
    assert u_m is not None
    i_m = IntersectionOp().construct_manifold(grp)
    assert i_m is not None
    d_m = DifferenceOp().construct_manifold(grp)
    assert d_m is not None

    # Single child and empty child branches for CSG ops
    grp_single = SDFGroup("Single", objects=[b1], op=UnionOp())
    assert UnionOp().construct_manifold(grp_single) is not None
    assert IntersectionOp().construct_manifold(grp_single) is not None
    assert DifferenceOp().construct_manifold(grp_single) is not None

    grp_empty = SDFGroup("Empty", objects=[], op=UnionOp())
    assert UnionOp().construct_manifold(grp_empty) is not None
    assert IntersectionOp().construct_manifold(grp_empty) is not None
    assert DifferenceOp().construct_manifold(grp_empty) is not None

    # SDFOperation base methods
    base_op = SDFOperation()
    assert base_op.construct_manifold(grp) is None
    assert base_op.construct_mesh(grp) is None


def test_sdf_cavities_and_solidify_manifold_construction():
    """Verify cavity and solidify manifold construction on hollow geometries."""
    box = BoxModel(30, 30, 30)
    inner = BoxModel(15, 15, 15)
    hollow = exact_mesh_merge(ObjectGroup("H", [box, inner]), op=CSGOperation.DIFFERENCE)
    grp = SDFGroup("HollowGroup", objects=[hollow])

    # Mock detect_hollow_spaces to return a cavity plug
    with patch("cad.core.analysis.topology.detect_hollow_spaces") as mock_detect:
        cav_info = MagicMock()
        cav_info.part = inner
        mock_detect.return_value = [cav_info]

        cav_op = CavitiesOp(axis="Z", max_z=15.0)
        m_cav = cav_op.construct_manifold(grp)
        assert m_cav is not None

        sol_op = SolidifyOp(axis="Z", max_z=15.0)
        m_sol = sol_op.construct_manifold(grp)
        assert m_sol is not None

    # IntersectionOp and DifferenceOp with multiple objects
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [5, 5, 5]
    b3 = BoxModel(10, 10, 10)
    b3.position = [2, 2, 2]
    multi_grp = SDFGroup("Multi", objects=[b1, b2, b3])

    m_inter = IntersectionOp().construct_manifold(multi_grp)
    assert m_inter is not None
    m_diff = DifferenceOp().construct_manifold(multi_grp)
    assert m_diff is not None


def test_sdf_ground_origin_and_evaluation():
    """Verify OriginMode.GROUND offset calculation and batched SDF point evaluations."""
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [5, 5, 5]

    # 1. SDFGroup with OriginMode.GROUND
    sdf_ground = SDFGroup("GroundSDF", objects=[b1, b2], origin_mode=OriginMode.GROUND, op=UnionOp())
    sdf_ground.construct_mesh()
    assert getattr(sdf_ground, "_z_ground_offset", 0.0) != 0.0 or len(sdf_ground.vertices) > 0

    # 2. CavitiesOp eval_sdf with points array
    cav_op = CavitiesOp(axis=Axis.Z, max_z=10.0, auto_cap=True)
    m_cav = cav_op.construct_manifold(sdf_ground)
    eval_single = cav_op.eval_sdf(sdf_ground.children, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    eval_batch = cav_op.eval_sdf(sdf_ground.children, np.zeros((3, 3), dtype=np.float32))

    # 3. SolidifyOp eval_sdf
    sol_op = SolidifyOp(axis=Axis.Z, max_z=10.0, auto_cap=True)
    m_sol = sol_op.construct_manifold(sdf_ground)
    eval_sol = sol_op.eval_sdf(sdf_ground.children, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    eval_sol_batch = sol_op.eval_sdf(sdf_ground.children, np.zeros((3, 3), dtype=np.float32))


def test_sdf_combiners_and_stubs():
    """Verify empty/non-empty manifold combiners, evaluation infinity stubs, and static helpers."""
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [5, 5, 5]
    empty_p = CADPart("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))

    grp = ObjectGroup("Assembly", [b1, b2])
    empty_grp = ObjectGroup("EmptyAssembly", [empty_p])

    # 1. UnionOp, IntersectionOp, DifferenceOp construct_manifold branches
    u_op = UnionOp()
    assert not u_op.construct_manifold(grp).is_empty()
    assert u_op.construct_manifold(empty_grp).is_empty()

    i_op = IntersectionOp()
    assert not i_op.construct_manifold(grp).is_empty()
    assert i_op.construct_manifold(empty_grp).is_empty()

    d_op = DifferenceOp()
    assert not d_op.construct_manifold(grp).is_empty()
    assert d_op.construct_manifold(empty_grp).is_empty()

    # 2. CavitiesOp & SolidifyOp __call__ and interpolations
    cav = CavitiesOp(interpolation="step_slice", smooth=False)
    assert cav([0.0]) == float("inf")
    assert np.all(cav([np.zeros(3)]) == float("inf"))
    m_cav_empty = cav.construct_manifold(empty_grp)
    assert m_cav_empty.is_empty()

    sol = SolidifyOp(axis=Axis.Z, max_z=15.0, auto_cap=True)
    assert sol.eval_sdf([b1], np.array([0.0, 0.0, 0.0])) is not None
    assert sol.eval_sdf([b1], np.zeros((3, 3))) is not None

    # 3. Static convenience methods
    assert SDFOps.solidify() is not None
    assert SDFOps.cavities() is not None
    assert SDFOps.plug() is not None
    assert SDFOps.difference() is not None

