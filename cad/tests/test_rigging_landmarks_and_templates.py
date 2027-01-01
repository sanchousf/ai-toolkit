"""Unit tests for rigging landmark detectors and RigTemplate composition/mirroring."""

from __future__ import annotations

import numpy as np
import pytest

from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.primitives import BoxModel, SphereModel
from cad.core.rigging.landmarks._scan_cache import get_biped_z_analysis
from cad.core.rigging.landmarks.animal_head import AnimalHeadLandmarkDetector
from cad.core.rigging.landmarks.base import (
    LANDMARK_DETECTORS,
    BaseLandmarkDetector,
    CompositeLandmarkDetector,
    LandmarkContext,
    register_landmark_detector,
)
from cad.core.rigging.landmarks.biped_arm import (
    BipedArmLandmarkDetector,
    _partition_stacked_arm_verts,
)
from cad.core.rigging.landmarks.hand_fingers import HandFingersLandmarkDetector
from cad.core.rigging.landmarks.humanoid_head import HumanoidHeadLandmarkDetector
from cad.core.rigging.templates import RIG_TEMPLATES, RigTemplate, RigTemplateNode


def _make_ctx(mesh, tpl, *, target_nodes=(), existing_landmarks=None, detect_eyes=False, detect_fingers=False):
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces
    bmin = np.min(v, axis=0)
    bmax = np.max(v, axis=0)
    return LandmarkContext(
        mesh_or_group=mesh,
        meshes=[mesh],
        primary_mesh=mesh,
        all_v=v,
        all_f=f,
        bbox_min=bmin,
        bbox_max=bmax,
        height_mm=float(bmax[2] - bmin[2]),
        symmetry_axis=0,
        symmetry_center=float(0.5 * (bmin[0] + bmax[0])),
        detect_eyes=detect_eyes,
        detect_fingers=detect_fingers,
        template=tpl,
        target_nodes=tuple(target_nodes),
        existing_landmarks=dict(existing_landmarks or {}),
    )


def test_landmark_base_registration_and_composite():
    with pytest.raises(ValueError):
        register_landmark_detector("", lambda ctx: {})

    class _DummySub(BaseLandmarkDetector):
        profile = ""

        def detect(self, ctx: LandmarkContext):
            return {"pin_a": np.array([1.0, 2.0, 3.0])}

    register_landmark_detector("_test_dummy_sub", _DummySub)
    assert "_test_dummy_sub" in LANDMARK_DETECTORS

    class _TestComp(CompositeLandmarkDetector):
        profile = ""
        parts = ("_nonexistent_part_xyz", "_test_dummy_sub")

    tpl = RigTemplate(name="t", nodes={"pin_a": RigTemplateNode("pin_a")})
    box = BoxModel(10.0, 10.0, 10.0)
    ctx = _make_ctx(box, tpl)
    res = _TestComp().detect(ctx)
    assert "pin_a" in res
    LANDMARK_DETECTORS.pop("_test_dummy_sub", None)


def test_biped_arm_partition_and_multi_arm_detection():
    pts = np.array([[10.0, 0.0, 100.0], [10.0, 0.0, 100.0]], dtype=np.float64)
    assert len(_partition_stacked_arm_verts(pts, 1)) == 1
    assert len(_partition_stacked_arm_verts(pts, 2)) == 2

    flat_z = np.array([[10.0, 0.0, 50.0], [30.0, 0.0, 50.0]], dtype=np.float64)
    assert len(_partition_stacked_arm_verts(flat_z, 2)) == 2

    xs = np.linspace(15.0, 55.0, 20)
    up = np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, 100.0)])
    lo = np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, 70.0)])
    bands = _partition_stacked_arm_verts(np.vstack([up, lo]), 2)
    assert len(bands) == 2 and len(bands[0]) > 0 and len(bands[1]) > 0

    torso = BoxModel(20.0, 16.0, 120.0, origin_mode="ground")
    up_l = BoxModel(45.0, 8.0, 8.0, origin_mode="center").translate(32.0, 0.0, 95.0)
    lo_l = BoxModel(45.0, 8.0, 8.0, origin_mode="center").translate(32.0, 0.0, 70.0)
    up_r = BoxModel(45.0, 8.0, 8.0, origin_mode="center").translate(-32.0, 0.0, 95.0)
    lo_r = BoxModel(45.0, 8.0, 8.0, origin_mode="center").translate(-32.0, 0.0, 70.0)
    grp = ObjectGroup("FourArm", [torso, up_l, lo_l, up_r, lo_r])

    tpl = RigTemplate(name="four_arm_det")
    tpl.add_node(RigTemplateNode("spine"))
    tpl.add_node(RigTemplateNode("chest"), parent="spine")
    for pref, parent in (("", "chest"), ("lower_", "spine")):
        tpl.add_node(RigTemplateNode(f"{pref}shoulder_l", side="l"), parent=parent)
        tpl.add_node(RigTemplateNode(f"{pref}elbow_l", side="l"), parent=f"{pref}shoulder_l")
        tpl.add_node(RigTemplateNode(f"{pref}wrist_l", side="l"), parent=f"{pref}elbow_l")
        tpl.add_node(RigTemplateNode(f"{pref}hand_l", side="l"), parent=f"{pref}wrist_l")

    ctx = _make_ctx(
        grp,
        tpl,
        target_nodes=tuple(tpl.nodes.keys()),
        existing_landmarks={
            "spine": np.array([0.0, 0.0, 70.0]),
            "chest": np.array([0.0, 0.0, 95.0]),
            "neck": np.array([0.0, 0.0, 110.0]),
        },
    )
    det = BipedArmLandmarkDetector()
    pins = det.detect(ctx)
    assert "shoulder_l" in pins and "lower_shoulder_l" in pins
    assert "hand_l" in pins and "lower_hand_l" in pins

    # Direct _detect_single_arm(..., multi_arm=True)
    ctx_single = _make_ctx(
        BoxModel(20.0, 16.0, 140.0, origin_mode="ground"),
        RIG_TEMPLATES["humanoid"],
        target_nodes=("shoulder_l", "elbow_l", "wrist_l", "hand_l"),
        existing_landmarks={"chest": np.array([0.0, 0.0, 100.0]), "neck": np.array([0.0, 0.0, 120.0])},
    )
    info = get_biped_z_analysis(ctx_single)
    sh, el, wr, ha = det._detect_single_arm(
        ctx_single, info, bands[0], z_anchor=100.0, y_anchor=0.0, z_neck=120.0, multi_arm=True
    )
    assert sh.shape == (3,) and el.shape == (3,) and wr.shape == (3,) and ha.shape == (3,)

    # Empty arm_verts fallback branch (no vertices outside torso)
    ctx_no_arms = _make_ctx(
        torso,
        RigTemplate(name="one_arm", nodes={"shoulder_l": RigTemplateNode("shoulder_l")}),
        target_nodes=("shoulder_l",),
        existing_landmarks={"chest": np.array([0.0, 0.0, 95.0])},
    )
    pins_fallback = det.detect(ctx_no_arms)
    assert "elbow_l" in pins_fallback and "wrist_l" in pins_fallback


def test_humanoid_head_animal_head_and_hand_fingers_detectors():
    body = BoxModel(30.0, 20.0, 150.0, origin_mode="ground")
    eye_l = SphereModel(2.5, origin_mode="center").translate(4.0, -10.0, 140.0)
    eye_r = SphereModel(2.5, origin_mode="center").translate(-4.0, -10.0, 140.0)
    v_all = np.vstack([body.vertices, eye_l.vertices, eye_r.vertices]).astype(np.float32)
    o1 = len(body.vertices)
    o2 = o1 + len(eye_l.vertices)
    f_all = np.vstack([body.faces, eye_l.faces + o1, eye_r.faces + o2]).astype(np.int32)
    combined = MeshObject("HeadWithEyes", vertices=v_all, faces=f_all)

    ctx = _make_ctx(
        combined,
        RIG_TEMPLATES["humanoid"],
        detect_eyes=True,
        existing_landmarks={"neck": np.array([0.0, 0.0, 125.0])},
    )
    pins = HumanoidHeadLandmarkDetector().detect(ctx)
    assert "chin" in pins and "head_top" in pins and "eye_l" in pins and "eye_r" in pins

    ctx_no_neck = _make_ctx(
        body,
        RIG_TEMPLATES["humanoid"],
        detect_eyes=False,
        existing_landmarks={"neck": np.array([0.0, 0.0, 200.0])},
    )
    pins2 = HumanoidHeadLandmarkDetector().detect(ctx_no_neck)
    assert "chin" in pins2 and "head_top" in pins2

    # AnimalHeadLandmarkDetector fallback when head_v / ear_v are empty
    tiny = BoxModel(10.0, 10.0, 10.0, origin_mode="ground")
    ctx_ah = _make_ctx(tiny, RIG_TEMPLATES["quadruped"])
    ah_pins = AnimalHeadLandmarkDetector().detect(ctx_ah)
    assert "chin" in ah_pins and "ear_l" in ah_pins

    # HandFingersLandmarkDetector disabled, missing wrist/hand, and degenerate hand length
    hf_det = HandFingersLandmarkDetector()
    assert hf_det.detect(ctx_no_neck) == {}
    ctx_f = _make_ctx(
        body,
        RIG_TEMPLATES["humanoid"],
        detect_fingers=True,
        existing_landmarks={"wrist_l": np.array([40.0, 0.0, 100.0]), "hand_l": np.array([40.0, 0.0, 100.0])},
    )
    assert hf_det.detect(ctx_f) == {}


def test_rig_template_base_mirror_attach_remove_mod_and_errors():
    arm = RigTemplate(name="arm_branch", landmark_profile="branch_guided")
    arm.add_node(
        RigTemplateNode(
            "shoulder_l",
            side="l",
            bone_name="UpperArm_L",
            bridge_bone_name="Clavicle_L",
            hinge_group="arm_l",
            rel_offset=(0.15, 0.0, 0.0),
            bend_direction=(0.0, 1.0, 0.0),
        )
    )
    arm.add_node(
        RigTemplateNode(
            "hand_l",
            side="l",
            tip_name="hand_tip_l",
            bone_name="Hand_L",
            rel_offset=(0.25, 0.0, 0.0),
        ),
        parent="shoulder_l",
    )

    arm_r = arm.mirror("l", "r")
    assert "shoulder_r" in arm_r.nodes and "hand_r" in arm_r.nodes
    sh_r = arm_r.nodes["shoulder_r"]
    assert sh_r.bone_name == "UpperArm_R"
    assert sh_r.bridge_bone_name == "Clavicle_R"
    assert sh_r.hinge_group == "arm_r"
    assert sh_r.rel_offset is not None and sh_r.rel_offset[0] < 0.0
    assert arm_r.nodes["hand_r"].tip_name == "hand_tip_r"

    arm_back = arm_r.mirror("l", "r")
    assert "shoulder_l" in arm_back.nodes

    with pytest.raises(TypeError):
        arm._coerce_template(123)  # type: ignore[arg-type]

    root_tpl = RigTemplate(name="base", nodes={"spine": RigTemplateNode("spine")}, root="spine")
    with pytest.raises(KeyError):
        root_tpl.attach("nonexistent", arm)
    root_tpl.attach("spine", arm)
    root_tpl.attach("spine", arm)
    assert "shoulder_2_l" in root_tpl.nodes

    with pytest.raises(KeyError):
        root_tpl.remove("missing_node")
    root_tpl.remove("shoulder_l", stitch=True)
    assert "shoulder_l" not in root_tpl.nodes
    assert ("spine", "hand_l") in root_tpl.edges

    root_tpl.remove("shoulder_2_l", stitch=False)
    assert "shoulder_2_l" not in root_tpl.nodes and "hand_2_l" not in root_tpl.nodes

    with pytest.raises(KeyError):
        root_tpl.mod("missing_node", arm_r)
    root_tpl.mod("hand_l", arm_r, prefix="new_")
    assert "new_shoulder_r" in root_tpl.nodes

    solo = RigTemplate(name="solo", nodes={"a": RigTemplateNode("a")}, root="a")
    solo.mod("a", arm)
    assert solo.root == "shoulder_l"

    specs = root_tpl.export_build_specs()
    assert isinstance(specs, dict) and len(specs) > 0
