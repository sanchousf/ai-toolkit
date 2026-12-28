"""
Targeted coverage tests lifting `core/rigging/*`, `core/geometry/{skinning,bone,transform}.py`,
and `core/analysis/slice.py` each to >= 90% coverage.
"""

from __future__ import annotations

import numpy as np
import pytest

from cad.core.analysis.slice import slice_center
from cad.core.geometry.bone import Bone
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.skinning import SkinMethod, compute_bone_weights
from cad.core.geometry.transform import (
    EulerOrder,
    Transform,
    euler_to_matrix,
    euler_to_quat,
    matrix_to_euler,
    matrix_to_quat,
    quat_conjugate,
    quat_inverse,
    quat_multiply,
    quat_to_euler,
    quat_to_matrix,
)
from cad.core.primitives import BoxModel, CylinderModel, SphereModel
from cad.core.rigging import (
    RigGuideSet,
    auto_detect_humanoid_guides,
    build_rig_from_guides,
    solve_fabrik_ik,
    solve_two_bone_ik,
)
from cad.core.rigging.auto_rig import _detect_hand_fingers, _extract_guides_from_skeleton


def _make_five_finger_hand_mesh() -> MeshObject:
    """Build a single merged mesh with a palm + 5 separated finger prisms along +X."""
    parts = [BoxModel(10.0, 12.0, 4.0).translate(5.0, 0.0, 0.0)]  # palm X in [0..10]
    for y_off, length in [(-6.0, 8.0), (-3.2, 11.0), (-0.4, 12.0), (2.4, 11.0), (5.2, 9.0)]:
        parts.append(BoxModel(length, 1.8, 1.8).translate(10.0 + length * 0.5, y_off, 0.0))
    verts_list, faces_list = [], []
    offset = 0
    for p in parts:
        v = p.get_vertices()
        f = p.get_faces()
        verts_list.append(v)
        faces_list.append(f + offset)
        offset += len(v)
    return MeshObject(vertices=np.vstack(verts_list), faces=np.vstack(faces_list), name="Hand5F")


def test_auto_rig_multi_loop_fingers_eyes_and_skeleton_extraction():
    # 1. Tier-1 multi-loop finger detector on a 5-finger hand mesh
    hand_mesh = _make_five_finger_hand_mesh()
    fingers = _detect_hand_fingers(
        hand_mesh,
        hand_mesh.get_vertices(),
        wrist_pos=np.array([0.0, 0.0, 0.0]),
        hand_pos=np.array([9.0, 0.0, 0.0]),
        height_mm=180.0,
        facing_sign=-1.0,
    )
    assert len(fingers) >= 4
    # Degenerate zero-length hand direction -> empty dict
    assert _detect_hand_fingers(hand_mesh, hand_mesh.get_vertices(), np.zeros(3), np.zeros(3), height_mm=180.0) == {}

    # 2. RigGuideSet edge cases: invalid finger pin keys, snap_mesh, from_dict with fingers
    g = RigGuideSet(symmetry_axis=0, symmetry_center=0.0)
    assert g._parse_finger_pin_key("not_a_finger") is None
    assert g._parse_finger_pin_key("finger_Index_0") is None
    assert g._parse_finger_pin_key("finger_Index_0_x") is None
    assert g._parse_finger_pin_key("finger_Index_bad_l") is None
    assert g.get_pin("finger_Index_0_l") is None

    box = BoxModel(20.0, 20.0, 40.0, name="Torso").translate(0.0, 0.0, 20.0)
    snapped = g.set_pin("pelvis", [3.0, 2.0, 20.0], mirror=False, snap_mesh=box, snap_axis="Z")
    assert np.all(np.isfinite(snapped))

    for fname, jpts in fingers.items():
        for idx_j, pt in enumerate(jpts):
            g.set_pin(f"finger_{fname.lower()}_{idx_j}_l", pt, mirror=False)
    g.mirror_left_to_right()
    g2 = RigGuideSet.from_dict(g.to_dict())
    assert sum(1 for k in g2.pins if k.startswith("finger_") and k.endswith("_0_l")) == len(fingers)
    assert sum(1 for k in g2.pins if k.startswith("finger_") and k.endswith("_0_r")) == len(fingers)

    # 3. _extract_guides_from_skeleton with Mixamo/Rigify names + 1-bone, 2-bone, 3-bone fingers + Eye/Jaw/Mouth
    root = Bone.from_points("mixamorig:Hips", [0, 0, 90], [0, 0, 108], radius=3.0)
    spine = root.add_child_bone_world("mixamorig:Spine1", [0, 0, 108], [0, 0, 128], radius=2.5)
    chest = spine.add_child_bone_world("mixamorig:Spine2", [0, 0, 128], [0, 0, 145], radius=2.5)
    neck = chest.add_child_bone_world("mixamorig:Neck", [0, 0, 145], [0, 0, 155], radius=2.0)
    head = neck.add_child_bone_world("mixamorig:Head", [0, 0, 155], [0, 0, 175], radius=2.5)
    head.add_child_bone_world("Jaw", [0, -3, 160], [0, -9, 157], radius=1.0)
    head.add_child_bone_world("Eye_L", [3, -6, 166], [3, -9, 166], radius=0.8)
    head.add_child_bone_world("Eye_R", [-3, -6, 166], [-3, -9, 166], radius=0.8)
    head.add_child_bone_world("Mouth_L", [2.5, -8, 160], [2.5, -9.5, 160], radius=0.5)
    head.add_child_bone_world("Mouth_R", [-2.5, -8, 160], [-2.5, -9.5, 160], radius=0.5)

    for s, sign in (("Left", 1.0), ("Right", -1.0)):
        clav = chest.add_child_bone_world(f"{s}Shoulder", [0, 0, 142], [sign * 18, 0, 142], radius=2.0)
        uarm = clav.add_child_bone_world(f"{s}Arm", [sign * 18, 0, 142], [sign * 40, 0, 142], radius=2.0)
        farm = uarm.add_child_bone_world(f"{s}ForeArm", [sign * 40, 0, 142], [sign * 62, 0, 142], radius=1.8)
        hand = farm.add_child_bone_world(f"{s}Hand", [sign * 62, 0, 142], [sign * 70, 0, 142], radius=1.5)
        # 3-segment Index, 2-segment Middle, 1-segment Thumb
        i1 = hand.add_child_bone_world(f"{s}HandIndex1", [sign * 70, -2, 142], [sign * 74, -2, 142], radius=0.5)
        i2 = i1.add_child_bone_world(f"{s}HandIndex2", [sign * 74, -2, 142], [sign * 77, -2, 142], radius=0.4)
        i2.add_child_bone_world(f"{s}HandIndex3", [sign * 77, -2, 142], [sign * 80, -2, 142], radius=0.3)
        m1 = hand.add_child_bone_world(f"{s}HandMiddle1", [sign * 70, 0, 142], [sign * 75, 0, 142], radius=0.5)
        m1.add_child_bone_world(f"{s}HandMiddle2", [sign * 75, 0, 142], [sign * 80, 0, 142], radius=0.4)
        hand.add_child_bone_world(f"{s}HandThumb1", [sign * 68, -4, 142], [sign * 73, -6, 142], radius=0.5)

        thigh = root.add_child_bone_world(f"{s}UpLeg", [sign * 9, 0, 90], [sign * 9, 0, 48], radius=2.5)
        shin = thigh.add_child_bone_world(f"{s}Leg", [sign * 9, 0, 48], [sign * 9, 0, 6], radius=2.0)
        foot = shin.add_child_bone_world(f"{s}Foot", [sign * 9, 0, 6], [sign * 9, -10, 2], radius=1.5)
        foot.add_child_bone_world(f"{s}ToeBase", [sign * 9, -10, 2], [sign * 9, -14, 2], radius=1.0)

    g_sk = RigGuideSet()
    cnt = _extract_guides_from_skeleton(root.skeleton_bones, g_sk, detect_fingers=True)
    assert cnt >= 30
    assert "jaw" in g_sk.pins and "eye_l" in g_sk.pins and "mouth_l" in g_sk.pins
    assert "finger_index_0_l" in g_sk.pins and "finger_middle_0_l" in g_sk.pins and "finger_thumb_0_l" in g_sk.pins
    assert _extract_guides_from_skeleton([], RigGuideSet()) == 0

    # 4. Eyeball island detection on a humanoid with separate eye spheres
    body_g = ObjectGroup(name="WithEyes")
    body_g.add(BoxModel(28.0, 18.0, 150.0, name="Body").translate(0.0, 0.0, 75.0))
    # Combine head + 2 eyeball islands into one MeshObject
    head_m = SphereModel(radius=12.0).translate(0.0, 0.0, 162.0)
    eye_l_m = SphereModel(radius=2.0).translate(4.0, -9.0, 165.0)
    eye_r_m = SphereModel(radius=2.0).translate(-4.0, -9.0, 165.0)
    hv, hf = head_m.get_vertices(), head_m.get_faces()
    elv, elf = eye_l_m.get_vertices(), eye_l_m.get_faces()
    erv, erf = eye_r_m.get_vertices(), eye_r_m.get_faces()
    merged = MeshObject(
        vertices=np.vstack([hv, elv, erv]),
        faces=np.vstack([hf, elf + len(hv), erf + len(hv) + len(elv)]),
        name="HeadAndEyes",
    )
    body_g.add(merged)
    g_eyes = auto_detect_humanoid_guides(body_g, detect_eyes=True, detect_fingers=False)
    assert "pelvis" in g_eyes.pins


def test_ik_parented_chain_and_colinear_cases():
    """Cover parented _aim_bone_world_tail, default pole vector, and unreachable FABRIK."""
    root = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], radius=2.0)
    upper = root.add_child_bone_world("Upper", [0.0, 0.0, 10.0], [20.0, 0.0, 10.0], radius=1.8)
    lower = upper.add_child_bone_world("Lower", [20.0, 0.0, 10.0], [40.0, 0.0, 10.0], radius=1.5)
    # Bent pose then solve without pole_vector (infers existing bend plane)
    lower.set_pose_offset(0.0, 0.0, 20.0)
    err = solve_two_bone_ik(upper, lower, [25.0, -15.0, 12.0])
    assert err < 0.5

    # Unreachable FABRIK chain -> straightens cleanly toward target
    b0 = Bone.from_points("F0", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], radius=1.0)
    b1 = b0.add_child_bone_world("F1", [0.0, 0.0, 10.0], [0.0, 0.0, 20.0], radius=1.0)
    err_far = solve_fabrik_ik([b0, b1], [0.0, 0.0, 100.0], max_iters=5)
    assert err_far == pytest.approx(80.0, abs=0.5)


def test_skinning_bone_transform_and_slice_coverage():
    # Skinning: region_masks, bone_radii, smoothing, LBS, rebind_pose, empty mesh
    mesh = CylinderModel(radius=6.0, height=40.0, name="Limb").translate(0.0, 0.0, 20.0)
    b0 = Bone.from_points("B0", [0.0, 0.0, 2.0], [0.0, 0.0, 20.0], radius=2.0)
    b1 = b0.add_child_bone_world("B1", [0.0, 0.0, 20.0], [0.0, 0.0, 38.0], radius=1.8)
    v = mesh.get_vertices()
    masks = {"B0": v[:, 2] <= 22.0, "B1": v[:, 2] >= 18.0}
    w = compute_bone_weights(
        mesh, [b0, b1], method="geodesic", bone_radii={"B0": 8.0, "B1": 6.0},
        region_masks=masks, smooth_iters=2,
    )
    assert w.shape == (len(v), 2)
    binding = b0.skin(mesh, bones=[b0, b1], weights=w, skin_method=SkinMethod.CLASSIC_LINEAR)
    b1.set_pose_offset(20.0, 0.0, 0.0)
    deformed = mesh.get_vertices()
    assert len(deformed) == len(v)
    binding.rebind_pose(recompute_weights=True, capture_current_mesh=True)

    # Empty mesh / empty bones guard
    empty = MeshObject(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3)), name="Empty")
    assert compute_bone_weights(empty, [b0], method="distance").shape == (0, 1)
    with pytest.raises(ValueError):
        compute_bone_weights(mesh, [], method="distance")

    # Bone align_roll_to_axis with local_axis="Y" and "Z", orient_chain_hinges auto-plane
    b0.align_roll_to_axis([0.0, 1.0, 0.0], local_axis="Y", preserve_children=True)
    b0.align_roll_to_axis([1.0, 0.0, 0.0], local_axis="X", preserve_children=False)
    Bone.orient_chain_hinges([b0, b1])

    # Transform Euler orders & quaternion round-trips
    for order in (EulerOrder.XYZ, EulerOrder.ZYX, EulerOrder.YXZ, EulerOrder.ZXY, EulerOrder.XZY, EulerOrder.YZX):
        e = np.array([15.0, -25.0, 40.0], dtype=np.float32)
        q = euler_to_quat(e, order=order)
        R = euler_to_matrix(e, order=order)
        np.testing.assert_allclose(quat_to_matrix(q), R, atol=1e-4)
        e_back = matrix_to_euler(R, order=order)
        assert len(e_back) == 3
        assert len(quat_to_euler(q, order=order)) == 3
        q_inv = quat_inverse(q)
        q_id = quat_multiply(q, q_inv)
        assert abs(q_id[0]) == pytest.approx(1.0, abs=1e-4)
        assert len(quat_conjugate(q)) == 4
        assert len(matrix_to_quat(R)) == 4

    tf = Transform(position=[1, 2, 3], scale=[1, 2, 3])
    assert tf.copy() == tf

    # Analysis slice_center with oblique normal, negative cardinal, and miss fallback
    from cad.core.analysis.slice import _extract_trimesh, _parse_normal, _segments_to_polygons

    with pytest.raises(ValueError):
        _parse_normal("invalid_axis")
    with pytest.raises(ValueError):
        _parse_normal([1.0, 2.0])
    with pytest.raises(ValueError):
        _parse_normal([0.0, 0.0, 0.0])

    assert len(_extract_trimesh(empty).vertices) == 0
    assert _segments_to_polygons(np.zeros((0, 2, 2))) == []
    # Open non-closed triangle segments -> convex hull fallback
    open_segs = np.array([[[0.0, 0.0], [5.0, 0.0]], [[5.0, 0.0], [2.5, 4.0]]], dtype=np.float64)
    polys = _segments_to_polygons(open_segs)
    assert len(polys) == 1

    res_ob = slice_center(mesh, [0.0, 0.0, 20.0], normal=[0.2, 0.1, 1.0])
    assert res_ob.summary_text()
    res_neg = slice_center(mesh, [0.0, 0.0, 20.0], normal="-Z")
    assert res_neg.loop_count >= 1
    res_miss = slice_center(mesh, [0.0, 0.0, 500.0], normal="Z")
    assert res_miss.loop_count == 0

    # Skinning compile_weight_lambda & compile_transform_lambda all arities + **kwargs
    from cad.core.geometry.skinning import compile_transform_lambda, compile_weight_lambda

    for fn in (
        lambda **kw: 1.0,
        lambda a: 1.0,
        lambda a, b: 1.0,
        lambda a, b, c: 1.0,
        lambda a, b, c, d: 1.0,
        lambda a, b, c, d, e: 1.0,
        lambda a, b, c, d=0, e=0, f=0: 1.0,
    ):
        caller = compile_weight_lambda(fn)
        assert caller(0, np.zeros(3), np.zeros(3), np.zeros(3), b0, 0, 0.5, 0.5, 1.0, mesh) == 1.0

    for fn in (
        lambda **kw: 1.0,
        lambda a: 1.0,
        lambda a, b: 1.0,
        lambda a, b, c: 1.0,
        lambda a, b=0, c=0, d=0: 1.0,
    ):
        tcaller = compile_transform_lambda(fn)
        assert tcaller(b0, 0, np.zeros(3), np.zeros(3), 0.5, 0.5, 1.0, mesh) == 1.0

    # Extra Bone & IK coverage: orient_hand_digits, set_rig_edit_mode, barycentric, zero-reach IK
    hand = Bone.from_points("Hand_L", [0, 0, 0], [8, 0, 0], radius=1.5)
    for y_i, nm in [(-2.0, "Index"), (0.0, "Middle"), (2.0, "Ring")]:
        p1 = hand.add_child_bone_world(f"{nm}1_L", [8, y_i, 0], [12, y_i, 0], radius=0.5)
        p2 = p1.add_child_bone_world(f"{nm}2_L", [12, y_i, 0], [15, y_i, 0], radius=0.4)
        p2.add_child_bone_world(f"{nm}3_L", [15, y_i, 0], [17, y_i, 0], radius=0.3)
    Bone.orient_hand_digits(hand)
    assert hand.get_barycentric_coordinate([4.0, 0.0, 0.0]) == pytest.approx(0.5, abs=0.1)
    assert 0.0 <= hand.get_skeleton_barycentric_coordinate([4.0, 0.0, 0.0]) <= 1.0
    hand.set_rig_edit_mode(True)
    hand.set_rig_edit_mode(False)

    # Colinear zero-distance IK target (target == shoulder)
    u2 = Bone.from_points("U2", [0, 0, 0], [10, 0, 0], radius=1.0)
    l2 = u2.add_child_bone_world("L2", [10, 0, 0], [20, 0, 0], radius=1.0)
    assert np.isfinite(solve_two_bone_ik(u2, l2, [0.0, 0.0, 0.0]))

    # Transform extra edge cases (equality, repr, axis_angle, local/world helpers)
    from cad.core.geometry.transform import axis_angle_to_matrix, local_to_world, world_to_local

    R_aa = axis_angle_to_matrix([0.0, 0.0, 1.0], 90.0)
    assert R_aa.shape == (3, 3)
    R_aa0 = axis_angle_to_matrix([0.0, 0.0, 0.0], 0.0)
    np.testing.assert_allclose(R_aa0, np.eye(3), atol=1e-5)
    tf2 = Transform(position=[5.0, 0.0, 0.0])
    wp = local_to_world(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), tf2.to_matrix())
    lp = world_to_local(wp, tf2.to_matrix())
    np.testing.assert_allclose(lp, [[1.0, 0.0, 0.0]], atol=1e-4)

    # Extra Transform & Bone coverage: repr, inequality, gimbal-lock Euler, compose_transform_matrix, combine_transforms
    from cad.core.geometry.transform import combine_transforms, compose_transform_matrix, normalize_vector, transform_normals

    assert repr(tf2)
    assert (tf2 == "not_a_transform") is False
    assert np.allclose(normalize_vector([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])
    M1 = compose_transform_matrix([1, 2, 3], euler_to_matrix([0, 90, 0]), [2, 2, 2])
    M2 = combine_transforms(M1, np.eye(4, dtype=np.float32))
    assert M2.shape == (4, 4)
    n_out = transform_normals(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), M1)
    assert n_out.shape == (1, 3)

    # Bone extra methods: copy, reset_pose, world_rotation_matrix, leaf_bones, child_meshes, attach_mesh
    c_mesh = BoxModel(2, 2, 2, name="RigAccessory")
    hand.attach_mesh(c_mesh)
    assert c_mesh in hand.child_meshes
    assert len(hand.leaf_bones) >= 3
    assert hand.world_rotation_matrix.shape == (3, 3)
    hand.reset_pose(recursive=True)
    assert hand.find_mirror_bone() is None

    # Auto-rig extra coverage: Blender .l/.r naming + single-box fallback + build_rig_from_guides with auto_refit
    bl_root = Bone.from_points("pelvis", [0, 0, 90], [0, 0, 108], radius=3.0)
    bl_sp = bl_root.add_child_bone_world("spine", [0, 0, 108], [0, 0, 130], radius=2.5)
    bl_ch = bl_sp.add_child_bone_world("chest", [0, 0, 130], [0, 0, 148], radius=2.5)
    bl_nk = bl_ch.add_child_bone_world("neck", [0, 0, 148], [0, 0, 158], radius=2.0)
    bl_nk.add_child_bone_world("head", [0, 0, 158], [0, 0, 178], radius=2.5)
    for suf, sg in ((".l", 1.0), (".r", -1.0)):
        a = bl_ch.add_child_bone_world(f"upper_arm{suf}", [sg * 18, 0, 142], [sg * 40, 0, 142], radius=2.0)
        f = a.add_child_bone_world(f"forearm{suf}", [sg * 40, 0, 142], [sg * 60, 0, 142], radius=1.8)
        f.add_child_bone_world(f"hand{suf}", [sg * 60, 0, 142], [sg * 68, 0, 142], radius=1.5)
        t = bl_root.add_child_bone_world(f"thigh{suf}", [sg * 9, 0, 90], [sg * 9, 0, 48], radius=2.5)
        s = t.add_child_bone_world(f"shin{suf}", [sg * 9, 0, 48], [sg * 9, 0, 6], radius=2.0)
        s.add_child_bone_world(f"foot{suf}", [sg * 9, 0, 6], [sg * 9, -10, 2], radius=1.5)
    g_bl = RigGuideSet()
    assert _extract_guides_from_skeleton(bl_root.skeleton_bones, g_bl, detect_fingers=True) >= 16

    # Single simple box fallback in auto_detect_humanoid_guides + build_rig_from_guides refit branch
    tall_box = BoxModel(30.0, 20.0, 170.0, name="SimpleBox").translate(0.0, 0.0, 85.0)
    g_box = auto_detect_humanoid_guides(tall_box, detect_fingers=True, detect_eyes=False)
    # Move hand_l far away to trigger auto-refit inside build_rig_from_guides
    g_box.set_pin("hand_l", g_box.get_pin("hand_l") + np.array([25.0, 0.0, 0.0]), mirror=True)
    res_box = build_rig_from_guides(tall_box, g_box, weight_method="distance", include_fingers=True, verify=False)
    assert res_box.bone_count >= 19

    # Final coverage for bone.py (rebind_skinned_targets, _mirror_bone_name prefix/empty, case-insensitive mirror)
    assert Bone._mirror_bone_name("") is None
    assert Bone._mirror_bone_name("LeftHand") == "RightHand"
    assert Bone._mirror_bone_name("RightHand") == "LeftHand"
    assert Bone._mirror_bone_name("L_Arm") == "R_Arm"
    root_m = Bone.from_points("Pelvis", [0, 0, 0], [0, 0, 10], radius=2.0)
    bl_ci = root_m.add_child_bone_world("Arm_L", [5, 0, 10], [15, 0, 10], radius=1.5)
    root_m.add_child_bone_world("arm_r", [-5, 0, 10], [-15, 0, 10], radius=1.5)
    assert bl_ci.find_mirror_bone() is not None
    m_sk = BoxModel(20, 6, 12, name="RebindMesh").translate(0, 0, 6)
    root_m.skin(m_sk)
    assert root_m.rebind_skinned_targets(recompute_weights=False) == 1

    # Final coverage for skinning.py (distance fallback on point cloud with method='geodesic' & 'heat')
    pts_cloud = np.array([[0.0, 0.0, 2.0], [10.0, 0.0, 10.0], [-10.0, 0.0, 10.0]], dtype=np.float32)
    w_pt = compute_bone_weights(pts_cloud, [root_m, bl_ci], method="geodesic")
    assert w_pt.shape == (3, 2)
    w_ht = compute_bone_weights(pts_cloud, [root_m, bl_ci], method="heat")
    assert w_ht.shape == (3, 2)

    # Final coverage for transform.py (180-deg rotations for Shepperd quaternion branches + Transform properties)
    for ang_e in ([180.0, 0.0, 0.0], [0.0, 180.0, 0.0], [0.0, 0.0, 180.0], [90.0, 90.0, 0.0], [0.0, -90.0, 45.0]):
        R_180 = euler_to_matrix(ang_e)
        q_180 = matrix_to_quat(R_180)
        assert np.linalg.norm(q_180) == pytest.approx(1.0, abs=1e-4)
        assert len(matrix_to_euler(R_180)) == 3
    tf_m = Transform.from_matrix(M1)
    assert tf_m.to_matrix().shape == (4, 4)
    tf_m.position = [1.0, 2.0, 3.0]
    tf_m.rotation_euler = [10.0, 20.0, 30.0]
    tf_m.scale = [1.5, 1.5, 1.5]
    assert tf_m.rotation_matrix.shape == (3, 3)

    # Final coverage for bone.py & skinning.py (zero-length bone, rigid transform_weights skinning)
    z_bone = Bone.from_points("ZeroBone", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], radius=1.0)
    assert z_bone.is_leaf is True
    rig_acc = BoxModel(3.0, 3.0, 3.0, name="RigidHat")
    tb = root_m.skin(rig_acc, bones=[root_m, bl_ci], transform_weights=[1.0, 0.0])
    root_m.set_pose_offset(10.0, 0.0, 0.0)
    assert rig_acc.world_transform is not None
    assert tb is not None
    # weight_fn & transform_fn paths in skinning.py
    w_box = BoxModel(4.0, 4.0, 4.0, name="FnBox")
    root_m.skin(w_box, bones=[root_m, bl_ci], weight_fn=lambda bone: 1.0)
    t_box = BoxModel(2.0, 2.0, 2.0, name="TFnBox")
    root_m.skin(t_box, bones=[root_m, bl_ci], transform_fn=lambda bone: 1.0)
    # Transform extra helpers (quat_to_euler all orders, Transform.identity, copy, __eq__)
    assert Transform.identity().position.tolist() == [0.0, 0.0, 0.0]
    for q_test in (
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
    ):
        R_q = quat_to_matrix(q_test)
        assert matrix_to_quat(R_q).shape == (4,)
        for ord_e in (EulerOrder.XYZ, EulerOrder.ZYX, EulerOrder.YXZ, EulerOrder.ZXY, EulerOrder.XZY, EulerOrder.YZX):
            assert len(matrix_to_euler(R_q, order=ord_e)) == 3

    # Final coverage for auto_rig.py (_extract_guides_from_skeleton fallback tails when child bones omitted)
    sp_root = Bone.from_points("Pelvis", [0, 0, 90], [0, 0, 110], radius=3.0)
    sp_root.add_child_bone_world("Clavicle_L", [0, 0, 110], [18, 0, 140], radius=2.0)
    sp_root.add_child_bone_world("Clavicle_R", [0, 0, 110], [-18, 0, 140], radius=2.0)
    sp_root.add_child_bone_world("Thigh_L", [9, 0, 90], [9, 0, 48], radius=2.0)
    sp_root.add_child_bone_world("Thigh_R", [-9, 0, 90], [-9, 0, 48], radius=2.0)
    g_sp = RigGuideSet()
    assert _extract_guides_from_skeleton(sp_root.skeleton_bones, g_sp, detect_fingers=False) >= 5
    assert len(g_sp.pins) >= 6
