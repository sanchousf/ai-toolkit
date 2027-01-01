"""
Comprehensive unit & integration tests for the Collaborative Auto-Rigging Pipeline:
- Bone Heat Diffusion (method="heat") & Geodesic Voxel Binding (method="voxel")
- Editable Guide-Pin Auto-Rigger (RigGuideSet, auto_detect_humanoid_guides, build_rig_from_guides, auto_rig_humanoid)
- Cross-platform 2-Bone Analytical IK & Multi-Bone FABRIK IK
- Interactive PreviewRenderer Guide Pin workflow
- CollabBridge rig-guides & auto-rig endpoints/CLI commands
"""

from __future__ import annotations

import numpy as np
import pytest

from cad.core.geometry.bone import Bone
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.skinning import compute_bone_weights
from cad.core.primitives import BoxModel, SphereModel
from cad.core.rigging import (
    AutoRigResult,
    RigGuideSet,
    auto_detect_humanoid_guides,
    auto_rig_humanoid,
    build_rig_from_guides,
    solve_fabrik_ik,
    solve_two_bone_ik,
)


def _make_synthetic_humanoid() -> ObjectGroup:
    """Build a clean, watertight multi-part humanoid (~175 mm tall, Z-up, facing -Y)."""
    pelvis = BoxModel(28.0, 18.0, 22.0, name="Pelvis").translate(0.0, 0.0, 88.0)
    chest = BoxModel(34.0, 20.0, 44.0, name="Chest").translate(0.0, 0.0, 121.0)
    neck = BoxModel(10.0, 10.0, 14.0, name="Neck").translate(0.0, 0.0, 148.0)
    head = SphereModel(radius=12.0, name="Head").translate(0.0, 0.0, 163.0)

    # Legs (X = +/- 9.5, Z from 0 to 82)
    leg_l = BoxModel(11.0, 12.0, 82.0, name="Leg_L").translate(9.5, 0.0, 41.0)
    leg_r = BoxModel(11.0, 12.0, 82.0, name="Leg_R").translate(-9.5, 0.0, 41.0)
    foot_l = BoxModel(10.0, 22.0, 8.0, name="Foot_L").translate(9.5, -5.0, 4.0)
    foot_r = BoxModel(10.0, 22.0, 8.0, name="Foot_R").translate(-9.5, -5.0, 4.0)

    # Arms (T-pose along +/- X at Z=136, X from 17 to 82)
    arm_l = BoxModel(65.0, 9.0, 9.0, name="Arm_L").translate(49.5, 0.0, 136.0)
    arm_r = BoxModel(65.0, 9.0, 9.0, name="Arm_R").translate(-49.5, 0.0, 136.0)

    grp = ObjectGroup(name="SyntheticHumanoid")
    for part in (pelvis, chest, neck, head, leg_l, leg_r, foot_l, foot_r, arm_l, arm_r):
        grp.add(part)
    return grp


# ---------------------------------------------------------------------------
# 1. Bone Heat Diffusion & Geodesic Voxel Skinning Solvers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["heat", "voxel"])
def test_advanced_skinning_weights_properties_and_side_isolation(method: str):
    """Heat and Voxel weights must be non-negative, unit-sum, and cleanly isolate L/R limbs."""
    leg_l = BoxModel(10.0, 10.0, 60.0, name="Leg_L").translate(7.0, 0.0, 30.0)
    leg_r = BoxModel(10.0, 10.0, 60.0, name="Leg_R").translate(-7.0, 0.0, 30.0)
    v_l, f_l = leg_l.get_vertices(), leg_l.get_faces()
    v_r, f_r = leg_r.get_vertices(), leg_r.get_faces()
    v_all = np.vstack([v_l, v_r])
    f_all = np.vstack([f_l, f_r + len(v_l)])
    mesh_obj = MeshObject(vertices=v_all, faces=f_all, name="TwoLegs")

    root = Bone("Pelvis", length=10.0, radius=3.0)
    root.transform.position = (0.0, 0.0, 58.0)
    b_l = Bone.from_points("Thigh_L", [7.0, 0.0, 56.0], [7.0, 0.0, 4.0], radius=2.5, parent=root)
    b_r = Bone.from_points("Thigh_R", [-7.0, 0.0, 56.0], [-7.0, 0.0, 4.0], radius=2.5, parent=root)

    bones = [b_l, b_r]
    weights = compute_bone_weights(mesh_obj, bones, method=method, max_influences=4, voxel_res=40)

    assert weights.shape == (len(v_all), 2)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= -1e-9)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-5)

    # Left leg vertices (X > 0) should be dominated by Thigh_L (col 0)
    left_mask = v_all[:, 0] > 0.0
    right_mask = v_all[:, 0] < 0.0
    assert float(np.mean(weights[left_mask, 0])) > 0.85
    assert float(np.mean(weights[right_mask, 1])) > 0.85


def test_bone_skin_accepts_heat_and_voxel():
    """Bone.skin(...) should work seamlessly with weights from method='heat' and method='voxel'."""
    for method in ("heat", "voxel"):
        arm = BoxModel(40.0, 8.0, 8.0, name="Arm").translate(20.0, 0.0, 0.0)
        b1 = Bone.from_points("UpperArm", [2.0, 0.0, 0.0], [20.0, 0.0, 0.0], radius=2.0)
        b2 = Bone.from_points("Forearm", [20.0, 0.0, 0.0], [38.0, 0.0, 0.0], radius=1.8, parent=b1)
        w = compute_bone_weights(arm, [b1, b2], method=method)
        binding = b1.skin(arm, bones=[b1, b2], weights=w)
        assert binding.weights.shape == (len(arm.get_vertices()), 2)
        np.testing.assert_allclose(binding.weights.sum(axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Collaborative Guide-Pin Auto-Rigger
# ---------------------------------------------------------------------------


def test_rig_guide_set_mirroring_and_serialization():
    """RigGuideSet.set_pin should auto-mirror L <-> R and round-trip cleanly via dict."""
    guides = RigGuideSet(symmetry_axis=0, symmetry_center=0.0)
    guides.set_pin("shoulder_l", [20.0, 5.0, 140.0], mirror=True)
    assert "shoulder_r" in guides.pins
    np.testing.assert_allclose(guides.pins["shoulder_r"], [-20.0, 5.0, 140.0])

    # Midline pin stays at its exact coordinates
    guides.set_pin("pelvis", [0.0, 2.0, 90.0], mirror=True)
    np.testing.assert_allclose(guides.pins["pelvis"], [0.0, 2.0, 90.0])

    # Round-trip JSON dict
    d = guides.to_dict()
    restored = RigGuideSet.from_dict(d)
    assert restored.symmetry_center == pytest.approx(0.0)
    np.testing.assert_allclose(restored.pins["shoulder_l"], [20.0, 5.0, 140.0])
    np.testing.assert_allclose(restored.pins["shoulder_r"], [-20.0, 5.0, 140.0])


def test_auto_detect_and_build_humanoid_rig():
    """Full end-to-end auto-detect -> editable pin tweak -> build_rig_from_guides -> verify_rig."""
    humanoid = _make_synthetic_humanoid()
    guides = auto_detect_humanoid_guides(humanoid, detect_eyes=False)

    for required in (
        "pelvis", "spine", "chest", "neck", "head_top",
        "jaw", "jaw_tip", "mouth_l", "mouth_r",
        "shoulder_l", "elbow_l", "wrist_l", "hip_l", "knee_l", "ankle_l",
    ):
        assert required in guides.pins, f"Missing detected guide pin: {required}"

    # Anatomical ordering sanity checks
    assert guides.pins["head_top"][2] > guides.pins["neck"][2] > guides.pins["chest"][2] > guides.pins["pelvis"][2]
    assert guides.pins["hip_l"][2] > guides.pins["knee_l"][2] > guides.pins["ankle_l"][2]
    assert guides.pins["wrist_l"][0] > guides.pins["elbow_l"][0] > guides.pins["shoulder_l"][0] > 0.0
    assert guides.pins["shoulder_r"][0] < 0.0

    # Collaborative tweak: move shoulder_l slightly with mirror=True
    orig_sh = guides.pins["shoulder_l"].copy()
    guides.set_pin("shoulder_l", orig_sh + np.array([0.0, 0.0, 1.5]), mirror=True)
    assert guides.pins["shoulder_r"][2] == pytest.approx(orig_sh[2] + 1.5)

    # Build & skin with Geodesic Voxel weights
    result = build_rig_from_guides(
        humanoid,
        guides,
        weight_method="voxel",
        include_fingers=True,
        voxel_res=36,
        verify=True,
    )
    assert isinstance(result, AutoRigResult)
    assert result.bone_count >= 19
    assert result.root_bone.name == "Pelvis"
    assert len(result.bindings) == len(humanoid.children)
    assert result.verification is not None
    assert result.verification.symmetry_warnings == []

    # Verify DQS deformation runs cleanly when posing an arm bone
    upper_arm_l = result.bones.get("UpperArm_L")
    assert upper_arm_l is not None
    upper_arm_l.set_pose_offset(0.0, 0.0, 25.0)
    arm_mesh = humanoid.children[-2]  # Arm_L
    deformed_v = arm_mesh.get_vertices()
    assert len(deformed_v) > 0
    assert np.all(np.isfinite(deformed_v))


def test_auto_rig_humanoid_one_shot_with_heat():
    """One-shot auto_rig_humanoid(..., weight_method='heat') should succeed end-to-end."""
    humanoid = _make_synthetic_humanoid()
    result = auto_rig_humanoid(
        humanoid,
        weight_method="heat",
        include_fingers=False,
        verify=True,
    )
    assert result.bone_count >= 19
    assert result.weight_method == "heat"
    assert result.to_dict()["bone_count"] == result.bone_count


# ---------------------------------------------------------------------------
# 3. Cross-Platform 2-Bone Analytical IK & FABRIK IK
# ---------------------------------------------------------------------------


def test_two_bone_analytical_ik_reaches_target_and_respects_pole():
    """2-bone IK should move end effector onto target within < 0.5 mm and bend toward pole."""
    upper = Bone.from_points("UpperArm_L", [0.0, 0.0, 0.0], [30.0, 0.0, 0.0], radius=2.0)
    lower = Bone.from_points("Forearm_L", [30.0, 0.0, 0.0], [60.0, 0.0, 0.0], radius=1.8, parent=upper)

    target = np.array([35.0, -25.0, 5.0], dtype=np.float64)
    pole = np.array([15.0, 40.0, 0.0], dtype=np.float64)  # Bend elbow toward +Y

    err = solve_two_bone_ik(upper, lower, target, pole_vector=pole)
    assert err < 0.5
    np.testing.assert_allclose(lower.world_tail, target, atol=0.5)
    # Elbow (lower head) should bend toward +Y pole
    assert lower.world_head[1] > 0.0


def test_fabrik_ik_multi_bone_chain_reaches_target():
    """FABRIK IK should solve a 3-bone chain to a 3D target while preserving bone lengths."""
    b0 = Bone.from_points("Seg0", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0], radius=1.5)
    b1 = Bone.from_points("Seg1", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0], radius=1.3, parent=b0)
    b2 = Bone.from_points("Seg2", [0.0, 0.0, 40.0], [0.0, 0.0, 60.0], radius=1.0, parent=b1)

    target = np.array([25.0, 15.0, 35.0], dtype=np.float64)
    err = solve_fabrik_ik([b0, b1, b2], target, tol_mm=0.2, max_iters=40)
    assert err < 0.5
    np.testing.assert_allclose(b2.world_tail, target, atol=0.5)
    np.testing.assert_allclose(b0.world_head, [0.0, 0.0, 0.0], atol=1e-4)


# ---------------------------------------------------------------------------
# 4. PreviewRenderer Interactive Guide Pins & Bridge Discovery
# ---------------------------------------------------------------------------


def test_preview_renderer_guide_pin_workflow():
    """PreviewRenderer should support auto-detect, tweak, build, and clear without a GUI."""
    from cad.core.rendering.preview import PreviewRenderer

    renderer = PreviewRenderer(width=320, height=240, use_opengl=False)
    humanoid = _make_synthetic_humanoid()
    renderer._current_model = humanoid

    guides = renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)
    assert renderer.rig_guides is guides
    assert len(renderer._guide_pin_handles) == len(guides.iter_all_pins())

    renderer.set_rig_guide_pin("shoulder_l", [19.0, 1.0, 138.0], mirror=True)
    np.testing.assert_allclose(renderer.rig_guides.pins["shoulder_r"], [-19.0, 1.0, 138.0])

    # Verify screen-space picking & TransformGizmo dragging of a Guide Pin
    sh_pos = np.asarray(renderer.rig_guides.pins["shoulder_l"], dtype=np.float64).reshape(1, 3)
    renderer.camera.reset_view(center=np.array([0.0, 0.0, 100.0], dtype=np.float32), extent=120.0)
    sc, _, valid = renderer.camera.project_points(sh_pos, view_width=renderer.width, view_height=renderer.height)
    assert bool(valid[0])
    picked = renderer.pick_at_screen(float(sc[0, 0]), float(sc[0, 1]))
    assert picked is not None
    assert getattr(picked, "object_type", "") == "GuidePin"
    assert getattr(picked, "pin_name", "") == "shoulder_l"

    # Simulate gizmo translate drag on the picked Guide Pin with live X-mirror
    from cad.core.rendering.gizmo import GizmoMode
    renderer.rig_mirror_x = True
    renderer.gizmo.mode = GizmoMode.TRANSLATE
    assert renderer.gizmo.on_mouse_down((float(sc[0, 0]), float(sc[0, 1])), picked, renderer.camera, renderer.width, renderer.height)
    renderer.gizmo.on_mouse_drag((float(sc[0, 0]) + 12.0, float(sc[0, 1]) - 10.0), picked, renderer.camera, renderer.width, renderer.height)
    renderer.rig_guides.set_pin(picked.pin_name, picked.position, mirror=True)
    renderer.gizmo.on_mouse_up()
    assert not np.allclose(renderer.rig_guides.pins["shoulder_l"], [19.0, 1.0, 138.0])
    assert renderer.rig_guides.pins["shoulder_r"][0] == pytest.approx(-renderer.rig_guides.pins["shoulder_l"][0])

    # Verify finger joint pins are also selectable, draggable, and live-mirrored
    assert "finger_index_0_l" in renderer._guide_pin_handles
    f_handle = renderer._guide_pin_handles["finger_index_0_l"]
    f_orig = f_handle.position.copy()
    f_handle.position = f_orig + np.array([1.5, -0.5, 0.5], dtype=np.float32)
    np.testing.assert_allclose(renderer.rig_guides.get_pin("finger_index_0_l"), f_orig + [1.5, -0.5, 0.5], atol=1e-3)
    assert renderer.rig_guides.get_pin("finger_index_0_r")[0] == pytest.approx(-(f_orig[0] + 1.5), abs=1e-3)

    # Verify Mirror Bone (single pin) and Mirror Branch (whole arm + all 5 fingers) with Undo/Redo
    renderer.rig_mirror_x = False
    renderer.set_rig_guide_pin("elbow_l", [42.0, -3.0, 134.0], mirror=False)
    renderer.set_rig_guide_pin("finger_middle_3_l", [85.0, 0.0, 136.0], mirror=False)
    mirrored_branch = renderer.mirror_guide_pin("shoulder_l", recursive=True)
    assert "elbow_r" in mirrored_branch
    assert "finger_middle_3_r" in mirrored_branch
    assert len(mirrored_branch) >= 24  # 4 arm pins + 20 finger pins
    np.testing.assert_allclose(renderer.rig_guides.get_pin("elbow_r"), [-42.0, -3.0, 134.0], atol=1e-3)
    np.testing.assert_allclose(renderer.rig_guides.get_pin("finger_middle_3_r"), [-85.0, 0.0, 136.0], atol=1e-3)

    # Verify entry/exit surface midpoint placement on a solid limb (Leg_L centered at [9.5, 0.0, 41.0])
    renderer.rig_mirror_x = True
    knee_handle = renderer._guide_pin_handles["knee_l"]
    renderer.select_object(knee_handle, knee_handle.name, {"name": knee_handle.name}, np.eye(4, dtype=np.float32))
    leg_center = np.array([[9.5, 0.0, 41.0]], dtype=np.float64)
    sc_leg, _, valid_leg = renderer.camera.project_points(leg_center, view_width=renderer.width, view_height=renderer.height)
    assert bool(valid_leg[0])
    snap_hit = renderer.place_selected_pin_at_surface_midpoint(float(sc_leg[0, 0]), float(sc_leg[0, 1]))
    assert snap_hit is not None
    assert snap_hit["thickness_mm"] > 5.0
    assert snap_hit["sample_count"] >= 1
    placed_knee = renderer.rig_guides.get_pin("knee_l")
    # Pin must land strictly inside Leg_L's volume (X in [4, 15], Y in [-6, 6], Z near 41)
    assert 4.0 < placed_knee[0] < 15.0
    assert -6.0 < placed_knee[1] < 6.0
    assert abs(placed_knee[2] - 41.0) < 4.0
    # And live-mirrored onto knee_r!
    assert renderer.rig_guides.get_pin("knee_r")[0] == pytest.approx(-placed_knee[0], abs=1e-3)

    res = renderer.build_rig_from_active_guides(humanoid, weight_method="distance", include_fingers=False)
    assert res.bone_count >= 19
    assert renderer.rig_guides is None
    assert any(isinstance(c, Bone) for c in humanoid.children)

    # Now re-running Auto Guides on the already-rigged model should seed pins from existing bones!
    seeded = renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)
    assert seeded.metadata.get("source") == "existing_skeleton"
    assert seeded.metadata.get("extracted_bone_pins", 0) >= 12
    np.testing.assert_allclose(
        seeded.get_pin("shoulder_l"),
        res.bones["UpperArm_L"].world_head,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        seeded.get_pin("knee_l"),
        res.bones["Shin_L"].world_head,
        atol=1e-2,
    )


def test_bridge_discovers_rig_guides_and_auto_rig():
    """CollabBridge should auto-discover rig-guides & auto-rig commands, requests, and actions."""
    from cad.core.bridge.actions import get_action_map
    from cad.core.bridge.commands import get_command_map
    from cad.core.bridge.requests import get_request_router

    cmd_map = get_command_map(refresh=True)
    assert "rig-guides" in cmd_map
    assert "guides" in cmd_map
    assert "auto-rig" in cmd_map
    assert "autorig" in cmd_map

    action_map = get_action_map(refresh=True)
    assert "rig_guides" in action_map
    assert "auto_rig" in action_map

    router = get_request_router(refresh=True)
    assert router.resolve("GET", "/rig/guides") is not None
    assert router.resolve("POST", "/rig/guides") is not None
    assert router.resolve("POST", "/rig/auto_rig") is not None


def test_bridge_rig_guides_and_auto_rig_execution_end_to_end():
    """Exercise HTTP requests, CLI commands, and main-thread actions for rig-guides & auto-rig."""
    import argparse
    from http import HTTPStatus
    from unittest.mock import MagicMock

    from cad.core.bridge.actions.auto_rig import AutoRigAction
    from cad.core.bridge.actions.rig_guides import RigGuidesAction
    from cad.core.bridge.commands.auto_rig import AutoRigCommand
    from cad.core.bridge.commands.base import CommandContext
    from cad.core.bridge.commands.rig_guides import RigGuidesCommand
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.get_rig_guides import GetRigGuidesRequest
    from cad.core.bridge.requests.post_auto_rig import PostAutoRigRequest
    from cad.core.bridge.requests.post_rig_guides import PostRigGuidesRequest
    from cad.core.rendering.preview import PreviewRenderer

    humanoid = _make_synthetic_humanoid()
    renderer = PreviewRenderer(width=320, height=240, use_opengl=False)
    renderer._current_model = humanoid

    app = MagicMock()
    app.renderer = renderer
    app.active_scene.get_model.return_value = humanoid

    bridge = MagicMock()
    bridge.app = app
    bridge.get_active_model.return_value = humanoid
    bridge._find_object_by_name.return_value = humanoid

    # 1. GET /rig/guides when none active, then with ?auto=1
    status, body = GetRigGuidesRequest().handle(
        RequestContext(bridge=bridge, method="GET", path="/rig/guides", raw_path="/rig/guides", query={})
    )
    assert status == HTTPStatus.OK and body["active"] is False

    status, body = GetRigGuidesRequest().handle(
        RequestContext(bridge=bridge, method="GET", path="/rig/guides", raw_path="/rig/guides?auto=1", query={"auto": ["1"]})
    )
    assert status == HTTPStatus.OK and body["active"] is True and "pelvis" in body["pins"]

    # 2. POST /rig/guides + RigGuidesAction (auto_detect -> set_pin -> set_pins -> clear)
    status, body = PostRigGuidesRequest().handle(
        RequestContext(bridge=bridge, method="POST", path="/rig/guides", raw_path="/rig/guides", data={"action": "auto_detect"})
    )
    assert status == HTTPStatus.OK and body["status"] == "queued"

    action = RigGuidesAction()
    action.execute(bridge, {"op": "auto_detect", "detect_eyes": False})
    assert renderer.rig_guides is not None

    action.execute(bridge, {"op": "set_pin", "pin": "shoulder_l", "position": [18.0, 1.0, 137.0], "mirror": True})
    np.testing.assert_allclose(renderer.rig_guides.get_pin("shoulder_r"), [-18.0, 1.0, 137.0], atol=1e-3)

    action.execute(bridge, {"op": "set_pins", "pins": {"pelvis": [0.0, 0.0, 90.0]}})
    np.testing.assert_allclose(renderer.rig_guides.get_pin("pelvis"), [0.0, 0.0, 90.0], atol=1e-3)

    # GET /rig/guides now returns active guides
    status, body = GetRigGuidesRequest().handle(
        RequestContext(bridge=bridge, method="GET", path="/rig/guides", raw_path="/rig/guides", query={})
    )
    assert status == HTTPStatus.OK and body["active"] is True

    # 3. POST /rig/auto_rig (invalid + valid) + AutoRigAction
    status, body = PostAutoRigRequest().handle(
        RequestContext(bridge=bridge, method="POST", path="/rig/auto_rig", raw_path="/rig/auto_rig", data={"weight_method": "bogus"})
    )
    assert status == HTTPStatus.BAD_REQUEST

    status, body = PostAutoRigRequest().handle(
        RequestContext(bridge=bridge, method="POST", path="/rig/auto_rig", raw_path="/rig/auto_rig", data={"weight_method": "distance", "include_fingers": False})
    )
    assert status == HTTPStatus.OK and body["status"] == "queued"

    AutoRigAction().execute(bridge, {"weight_method": "distance", "include_fingers": False, "clear_guides": True})
    assert renderer.rig_guides is None
    assert any(isinstance(c, Bone) for c in humanoid.children)

    action.execute(bridge, {"op": "clear"})
    assert renderer.rig_guides is None

    # 4. CLI Commands (RigGuidesCommand & AutoRigCommand)
    sent = []
    ctx = MagicMock()
    ctx.port = 8765
    ctx.get_json = lambda ep, timeout=10.0: {"active": True, "symmetry_center": 0.0, "pins": {"pelvis": [0.0, 0.0, 90.0]}}
    ctx.send_command = lambda ep, data=None: (sent.append((ep, data)) or {"status": "queued"})
    cmd_g = RigGuidesCommand()
    cmd_g.execute(argparse.Namespace(target=None, value=None, clear=False, json=False), ctx)
    cmd_g.execute(argparse.Namespace(target="auto", value=None, clear=False, json=False), ctx)
    cmd_g.execute(argparse.Namespace(target="shoulder_l", value="20,5,145", clear=False, json=False), ctx)
    cmd_g.execute(argparse.Namespace(target="clear", value=None, clear=False, json=False), ctx)

    cmd_a = AutoRigCommand()
    cmd_a.execute(argparse.Namespace(target="voxel", value="Hero", json=False), ctx)
    cmd_a.execute(argparse.Namespace(target="Hero", value="heat", json=True), ctx)
    assert any(ep == "rig/auto_rig" and d["weight_method"] == "voxel" for ep, d in sent)
    assert any(ep == "rig/auto_rig" and d["weight_method"] == "heat" for ep, d in sent)


def test_ik_edge_cases_unreachable_and_single_bone():
    """Verify 2-bone IK unreachable clamping, default pole inference, and 1-bone/empty FABRIK."""
    upper = Bone.from_points("UpperArm_L", [0.0, 0.0, 0.0], [20.0, 0.0, 0.0], radius=2.0)
    lower = Bone.from_points("Forearm_L", [20.0, 0.0, 0.0], [40.0, 0.0, 0.0], radius=1.8, parent=upper)

    # Beyond max reach (40 mm) -> clamps smoothly toward target without NaNs
    err = solve_two_bone_ik(upper, lower, [100.0, 0.0, 0.0])
    assert np.isfinite(err)
    assert err == pytest.approx(60.0, abs=1.0)

    # Empty & 1-bone FABRIK edge cases
    assert solve_fabrik_ik([], [10.0, 0.0, 0.0]) == 0.0
    single = Bone.from_points("Single", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0], radius=1.5)
    err1 = solve_fabrik_ik([single], [20.0, 0.0, 0.0])
    assert err1 < 0.5
    np.testing.assert_allclose(single.world_tail, [20.0, 0.0, 0.0], atol=0.5)


def test_guide_add_child_and_parent_pins_and_build():
    """RigGuideSet.add_child_pin / add_parent_pin should manage edges, mirroring, round-trip, and build bones."""
    humanoid = _make_synthetic_humanoid()
    guides = auto_detect_humanoid_guides(humanoid, detect_eyes=False)

    # 1. Add a 2-segment midline tail chain under pelvis
    c1 = guides.add_child_pin("pelvis", [0.0, 15.0, 82.0], mirror=False)
    assert c1 == ["pelvis_child_1"]
    c2 = guides.add_child_pin("pelvis_child_1", [0.0, 30.0, 86.0], mirror=False)
    assert c2 == ["pelvis_child_2"]
    edges = guides.get_all_edges()
    assert ("pelvis", "pelvis_child_1") in edges
    assert ("pelvis_child_1", "pelvis_child_2") in edges

    # 2. Add mirrored off-center child pins under midline head_top (like ears)
    ears = guides.add_child_pin("head_top", [10.0, 0.0, 182.0], mirror=True)
    assert len(ears) == 2
    assert ears[0].endswith("_l") and ears[1].endswith("_r")
    assert guides.get_pin(ears[1])[0] == pytest.approx(-10.0, abs=1e-3)

    # 3. Insert a parent pin above elbow_l with mirror=True -> splits (shoulder_l, elbow_l) and (shoulder_r, elbow_r)
    p_ins = guides.add_parent_pin("elbow_l", [26.0, 0.0, 134.0], mirror=True)
    assert len(p_ins) == 2
    edges_after = guides.get_all_edges()
    assert ("shoulder_l", "elbow_l") not in edges_after
    assert ("shoulder_l", p_ins[0]) in edges_after
    assert (p_ins[0], "elbow_l") in edges_after
    assert ("shoulder_r", "elbow_r") not in edges_after
    assert ("shoulder_r", p_ins[1]) in edges_after
    assert (p_ins[1], "elbow_r") in edges_after

    # 4. Round-trip via to_dict / from_dict preserves custom_edges & removed_edges
    restored = RigGuideSet.from_dict(guides.to_dict())
    assert restored.custom_edges == guides.custom_edges
    assert restored.removed_edges == guides.removed_edges

    # 5. Building the rig creates real hierarchical Bone chains for the custom tail & ear pins
    res = build_rig_from_guides(humanoid, restored, weight_method="distance", include_fingers=False, verify=False)
    assert "Pelvis_Child_1" in res.bones
    assert "Pelvis_Child_2" in res.bones
    assert res.bones["Pelvis_Child_1"].parent_bone is res.bones["Pelvis"]
    assert res.bones["Pelvis_Child_2"].parent_bone is res.bones["Pelvis_Child_1"]


def test_renderer_add_child_and_parent_pin_at_surface_midpoint_with_undo():
    """PreviewRenderer.add_guide_pin_at_surface_midpoint should add child/parent pins, auto-select, mirror, and undo/redo."""
    from cad.core.rendering.preview import PreviewRenderer

    humanoid = _make_synthetic_humanoid()
    renderer = PreviewRenderer(width=640, height=480)
    renderer._current_model = humanoid
    renderer.camera.reset_view(center=np.array([0.0, 0.0, 100.0], dtype=np.float32), extent=120.0)
    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)
    renderer.rig_mirror_x = True

    # Select knee_l and add a child pin at Leg_L surface midpoint
    knee_handle = renderer._guide_pin_handles["knee_l"]
    renderer.select_object(knee_handle, knee_handle.name, {"name": knee_handle.name}, np.eye(4, dtype=np.float32))
    target_pt = np.array([[9.5, 0.0, 41.0]], dtype=np.float64)
    sc, _, valid = renderer.camera.project_points(target_pt, view_width=renderer.width, view_height=renderer.height)
    assert bool(valid[0])

    child_hit = renderer.add_guide_pin_at_surface_midpoint(float(sc[0, 0]), float(sc[0, 1]), relation="child")
    assert child_hit is not None
    assert len(child_hit["created_pins"]) == 2  # mirrored L + R
    new_child_l, new_child_r = child_hit["created_pins"]
    assert renderer.selected_object.pin_name == new_child_l
    assert new_child_l in renderer.rig_guides.pins and new_child_r in renderer.rig_guides.pins

    # Insert a parent pin above the newly selected child pin
    parent_target = np.array([[9.5, 0.0, 48.0]], dtype=np.float64)
    sc_p, _, valid_p = renderer.camera.project_points(parent_target, view_width=renderer.width, view_height=renderer.height)
    assert bool(valid_p[0])
    parent_hit = renderer.add_guide_pin_at_surface_midpoint(float(sc_p[0, 0]), float(sc_p[0, 1]), relation="parent")
    assert parent_hit is not None
    new_parent_l = parent_hit["created_pins"][0]
    assert renderer.selected_object.pin_name == new_parent_l
    assert (new_parent_l, new_child_l) in renderer.rig_guides.get_all_edges()

    # Undo removes parent pin and restores selection to new_child_l
    assert renderer.undo_manager.undo() is not None
    assert new_parent_l not in renderer.rig_guides.pins
    assert renderer.selected_object.pin_name == new_child_l

    # Redo restores parent pin and re-selects it
    assert renderer.undo_manager.redo() is not None
    assert new_parent_l in renderer.rig_guides.pins
    assert renderer.selected_object.pin_name == new_parent_l


def test_copy_and_paste_guide_and_bone_hierarchies_with_mirror_and_undo():
    """Copy/paste (and mirrored paste) should attach branches as children for GuidePins, Bones, and cross-type with Undo/Redo."""
    from cad.core.rendering.preview import PreviewRenderer

    humanoid = _make_synthetic_humanoid()
    renderer = PreviewRenderer(width=640, height=480)
    renderer._current_model = humanoid
    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)

    # 1. Copy shoulder_l guide branch (4 arm pins + 20 unified finger pins = 24 nodes)
    assert ("hand_l", "finger_index_0_l") in renderer.rig_guides.get_all_edges()
    sh_handle = renderer._guide_pin_handles["shoulder_l"]
    renderer.select_object(sh_handle, sh_handle.name, {"name": sh_handle.name}, np.eye(4, dtype=np.float32))
    clip = renderer.copy_selected_rig_hierarchy()
    assert clip is not None
    assert clip["kind"] == "guide_subtree"
    assert clip["count"] == 24
    assert clip["root"] == "shoulder_l"

    # 2. Paste unmirrored + mirrored onto spine -> creates 2 extra arms (with all 5 fingers!) as children of spine
    spine_handle = renderer._guide_pin_handles["spine"]
    renderer.select_object(spine_handle, spine_handle.name, {"name": spine_handle.name}, np.eye(4, dtype=np.float32))
    res_l = renderer.paste_rig_hierarchy(mirror=False)
    assert res_l is not None and len(res_l["created"]) == 24
    pasted_root_l = res_l["created"][0]
    assert pasted_root_l.endswith("_l")
    assert ("spine", pasted_root_l) in renderer.rig_guides.get_all_edges()

    # Re-select spine and paste mirrored copy
    renderer.select_object(spine_handle, spine_handle.name, {"name": spine_handle.name}, np.eye(4, dtype=np.float32))
    res_r = renderer.paste_rig_hierarchy(mirror=True)
    assert res_r is not None and len(res_r["created"]) == 24
    pasted_root_r = res_r["created"][0]
    assert pasted_root_r.endswith("_r")
    assert ("spine", pasted_root_r) in renderer.rig_guides.get_all_edges()
    # Mirrored shoulder X should be opposite sign of unmirrored pasted shoulder X
    pos_l = renderer.rig_guides.get_pin(pasted_root_l)
    pos_r = renderer.rig_guides.get_pin(pasted_root_r)
    assert pos_r[0] == pytest.approx(-pos_l[0], abs=1e-2)
    assert pos_r[2] == pytest.approx(pos_l[2], abs=1e-2)

    # Undo/Redo on guide paste
    assert renderer.undo_manager.undo() is not None
    assert pasted_root_r not in renderer.rig_guides.pins
    assert renderer.undo_manager.redo() is not None
    assert pasted_root_r in renderer.rig_guides.pins

    # 3. Build rig from guides -> extra pasted arm branches become real bones under Spine!
    rig_res = renderer.build_rig_from_active_guides(humanoid, weight_method="distance", include_fingers=False)
    assert rig_res.bone_count >= 25

    # 4. Copy a real Bone branch (UpperArm_L) and paste mirrored onto Spine (with Undo/Redo)
    uarm_l = rig_res.bones["UpperArm_L"]
    spine_b = rig_res.bones["Spine"]
    renderer.select_object(uarm_l, uarm_l.name, {"name": uarm_l.name}, np.eye(4, dtype=np.float32))
    bclip = renderer.copy_selected_rig_hierarchy()
    assert bclip is not None
    assert bclip["kind"] == "bone_subtree"
    assert bclip["count"] >= 3

    renderer.select_object(spine_b, spine_b.name, {"name": spine_b.name}, np.eye(4, dtype=np.float32))
    before_children = len(spine_b.child_bones)
    bres = renderer.paste_rig_hierarchy(mirror=True)
    assert bres is not None
    assert bres["target_type"] == "Bone"
    assert len(spine_b.child_bones) == before_children + 1
    assert bres["created"][0].endswith("_R")

    # Undo removes pasted bone branch; redo restores it
    assert renderer.undo_manager.undo() is not None
    assert len(spine_b.child_bones) == before_children
    assert renderer.undo_manager.redo() is not None
    assert len(spine_b.child_bones) == before_children + 1


def test_remove_guide_pin_single_recursive_finger_and_undo():
    """Removing a guide pin should reconnect parent->children, support recursive branch delete, mirror, and Undo/Redo."""
    from cad.core.rendering.preview import PreviewRenderer

    humanoid = _make_synthetic_humanoid()
    renderer = PreviewRenderer(width=640, height=480)
    renderer._current_model = humanoid
    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False, detect_fingers=True)
    renderer.rig_mirror_x = True

    # 1. Single-pin removal of elbow_l (mirrored -> removes elbow_l & elbow_r, reconnects shoulder -> wrist)
    el_handle = renderer._guide_pin_handles["elbow_l"]
    renderer.select_object(el_handle, el_handle.name, {"name": el_handle.name}, np.eye(4, dtype=np.float32))
    removed = renderer.remove_selected_guide_pin(recursive=False)
    assert removed is not None
    assert "elbow_l" in removed and "elbow_r" in removed
    assert "elbow_l" not in renderer.rig_guides.pins and "elbow_r" not in renderer.rig_guides.pins
    assert ("shoulder_l", "wrist_l") in renderer.rig_guides.get_all_edges()
    assert renderer.selected_object.pin_name == "shoulder_l"

    # Undo restores elbow_l & elbow_r
    assert renderer.undo_manager.undo() is not None
    assert "elbow_l" in renderer.rig_guides.pins and "elbow_r" in renderer.rig_guides.pins

    # 2. Finger branch removal (finger_pinky_0_l with mirror -> removes Pinky on both L and R)
    fp_handle = renderer._guide_pin_handles["finger_pinky_0_l"]
    renderer.select_object(fp_handle, fp_handle.name, {"name": fp_handle.name}, np.eye(4, dtype=np.float32))
    rem_f = renderer.remove_selected_guide_pin(recursive=True)
    assert rem_f is not None
    assert "finger_pinky_0_l" not in renderer.rig_guides.pins
    assert "finger_pinky_0_r" not in renderer.rig_guides.pins

    # 3. Recursive branch removal of shoulder_l (unmirrored) removes arm + remaining fingers on L only
    renderer.rig_mirror_x = False
    sh_handle = renderer._guide_pin_handles["shoulder_l"]
    renderer.select_object(sh_handle, sh_handle.name, {"name": sh_handle.name}, np.eye(4, dtype=np.float32))
    rem_branch = renderer.remove_selected_guide_pin(recursive=True)
    assert rem_branch is not None
    assert "shoulder_l" not in renderer.rig_guides.pins
    assert "hand_l" not in renderer.rig_guides.pins
    assert not any(k.startswith("finger_") and k.endswith("_l") for k in renderer.rig_guides.pins)
    assert "shoulder_r" in renderer.rig_guides.pins


def test_auto_guides_exact_skeleton_vs_fill_missing_guides():
    """Default Auto Guides should match existing skeleton 1:1 (including extra bones like tails/ears), while fill_missing_guides adds missing standard guides."""
    from cad.scenes.bipedal_rig import BipedalRigScene

    fox = BipedalRigScene()

    # Exact mode (default): matches existing fox skeleton 1:1 — includes Tail & Ears, no hallucinated fingers/mouth
    g_exact = auto_detect_humanoid_guides(fox.model, detect_fingers=True, fill_missing_guides=False)
    assert g_exact.metadata.get("source") == "existing_skeleton"
    assert "tail_01" in g_exact.pins and "tail_04_tip" in g_exact.pins
    assert "ear_l" in g_exact.pins and "ear_tip_l" in g_exact.pins
    assert "ear_r" in g_exact.pins and "ear_tip_r" in g_exact.pins
    assert "mouth_l" not in g_exact.pins
    assert not any(k.startswith("finger_") for k in g_exact.pins)
    assert "toe_l_1" not in g_exact.pins

    # Fill missing mode: keeps existing skeleton pins (including clavicles & spine_upper) AND fills in missing mouth & 5 fingers
    g_fill = auto_detect_humanoid_guides(fox.model, detect_fingers=True, fill_missing_guides=True)
    assert "clavicle_l" in g_fill.pins and "clavicle_r" in g_fill.pins
    assert ("chest", "clavicle_l") in g_fill.get_all_edges()
    assert ("clavicle_l", "shoulder_l") in g_fill.get_all_edges()
    assert ("chest", "shoulder_l") not in g_fill.get_all_edges()
    assert "tail_01" in g_fill.pins and "ear_l" in g_fill.pins
    assert "mouth_l" in g_fill.pins
    assert sum(1 for k in g_fill.pins if k.startswith("finger_") and k.endswith("_0_l")) == 5


def test_auto_guides_non_humanoid_spider_skeleton_1_to_1():
    """Auto Guides should extract arbitrary non-humanoid skeletons (e.g. spider) 1:1 using bone names."""
    body = BoxModel(20.0, 30.0, 12.0, name="SpiderBody")
    cephalothorax = Bone.from_points("Cephalothorax", [0.0, -5.0, 10.0], [0.0, 5.0, 10.0], radius=3.0)
    abdomen = cephalothorax.add_child_bone_world("Abdomen", [0.0, 5.0, 10.0], [0.0, 22.0, 12.0], radius=4.0)
    for idx in range(1, 5):
        y_off = -6.0 + idx * 3.0
        for side, s in (("L", 1.0), ("R", -1.0)):
            coxa = cephalothorax.add_child_bone_world(
                f"Leg{idx}_Coxa_{side}", [s * 8.0, y_off, 10.0], [s * 18.0, y_off, 14.0], radius=1.2
            )
            coxa.add_child_bone_world(
                f"Leg{idx}_Tarsus_{side}", [s * 18.0, y_off, 14.0], [s * 26.0, y_off, 0.0], radius=1.0
            )
    spider = ObjectGroup(name="Spider", objects=[body, cephalothorax])

    guides = auto_detect_humanoid_guides(spider, detect_fingers=False, fill_missing_guides=False)
    assert guides.metadata.get("source") == "existing_skeleton"
    edges = guides.get_all_edges()
    assert "cephalothorax" in guides.pins
    assert "abdomen" in guides.pins and "abdomen_tip" in guides.pins
    assert ("cephalothorax", "abdomen") in edges
    assert ("abdomen", "abdomen_tip") in edges
    for idx in range(1, 5):
        for side in ("l", "r"):
            assert f"leg{idx}_coxa_{side}" in guides.pins
            assert f"leg{idx}_tarsus_{side}" in guides.pins
            assert f"leg{idx}_tarsus_tip_{side}" in guides.pins
            assert ("cephalothorax", f"leg{idx}_coxa_{side}") in edges
            assert (f"leg{idx}_coxa_{side}", f"leg{idx}_tarsus_{side}") in edges
            assert (f"leg{idx}_tarsus_{side}", f"leg{idx}_tarsus_tip_{side}") in edges
    # No hallucinated humanoid pins
    assert "pelvis" not in guides.pins
    assert "shoulder_l" not in guides.pins


def test_auto_guides_leaf_foot_without_toe_preserves_knee_ankle_toe_hierarchy():
    """When Foot_L/R is a leaf bone (no separate Toe_L/R bone), knee->ankle->toe must stay intact."""
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    scene = AutoRigShowcaseScene()
    scene.character = "Dragon Wyvern (Winged Biped)"
    scene.rig_state = "Fully Rigged"
    model = scene.construct_model()

    guides = auto_detect_humanoid_guides(model, detect_fingers=False, fill_missing_guides=False)
    edges = set(guides.get_all_edges())
    for side in ("l", "r"):
        assert (f"hip_{side}", f"knee_{side}") in edges
        assert (f"knee_{side}", f"ankle_{side}") in edges
        assert (f"ankle_{side}", f"toe_{side}") in edges
        assert (f"knee_{side}", f"toe_{side}") not in edges
        assert (f"knee_{side}", f"ankle_{side}") not in guides.removed_edges


def test_composable_rig_template_fluent_and_pythonic_api():
    """Templates compose from body parts via fluent .mod()/.remove() and indexing t['k'] = ... without mutating registry."""
    from cad.core.rigging.templates import RIG_TEMPLATES, RigTemplate

    # Fluent centaur + scorpion tail - left forearm
    hybrid = (
        RIG_TEMPLATES["horse"]
        .mod("neck", RIG_TEMPLATES["humanoid"].get("chest"))
        .mod("tail", RIG_TEMPLATES["scorpion"].get("tail_01"))
        .remove("forearm_l")
    )
    assert "pelvis" in hybrid.nodes
    assert "frontupper_l" in hybrid.nodes and "backupper_r" in hybrid.nodes
    assert "chest" in hybrid.nodes
    assert "shoulder_l" in hybrid.nodes
    assert "elbow_l" not in hybrid.nodes and "wrist_l" not in hybrid.nodes
    assert "elbow_r" in hybrid.nodes and "wrist_r" in hybrid.nodes
    assert "stinger" in hybrid.nodes
    assert ("pelvis", "tail_01") in hybrid.edges
    assert ("tail_04", "stinger") in hybrid.edges

    # Imperative Python indexing syntax produces equivalent structure
    t2 = RIG_TEMPLATES["horse"]
    t2["neck"] = RIG_TEMPLATES["humanoid"]["chest"]
    t2["tail_01"] = RIG_TEMPLATES["scorpion"]["tail_01"]
    t2.remove("forearm_l")
    assert set(t2.nodes.keys()) == set(hybrid.nodes.keys())

    # Global registry must remain unmutated
    fresh_horse = RIG_TEMPLATES["horse"]
    assert "stinger" not in fresh_horse.nodes
    assert "shoulder_l" not in fresh_horse.nodes

    # JSON round-trip preserves full graph
    restored = RigTemplate.from_dict(hybrid.to_dict())
    assert set(restored.nodes.keys()) == set(hybrid.nodes.keys())
    assert restored.edges == hybrid.edges


def test_graph_matching_before_between_after_and_fill_missing_splicing():
    """Graph matching preserves extra bones before/between/after template nodes and splices missing nodes when fill=True."""
    body = BoxModel(30.0, 20.0, 120.0, name="Body")
    # Extra root BEFORE pelvis, Pelvis -> Chest (missing Spine in between!), Chest -> ExtraCollar -> UpperArm_L -> ExtraWristTip
    world_root = Bone.from_points("WorldRoot", [0.0, 0.0, 0.0], [0.0, 0.0, 60.0], radius=2.0)
    pelvis = world_root.add_child_bone_world("Pelvis", [0.0, 0.0, 60.0], [0.0, 0.0, 75.0], radius=3.0)
    chest = pelvis.add_child_bone_world("Chest", [0.0, 0.0, 75.0], [0.0, 0.0, 100.0], radius=3.0)
    extra_mid = chest.add_child_bone_world("ShoulderPad_L", [4.0, 0.0, 98.0], [12.0, 0.0, 98.0], radius=1.5)
    uarm = extra_mid.add_child_bone_world("UpperArm_L", [12.0, 0.0, 98.0], [28.0, 0.0, 90.0], radius=2.0)
    uarm.add_child_bone_world("BladeTip_L", [28.0, 0.0, 90.0], [42.0, 0.0, 82.0], radius=1.2)
    grp = ObjectGroup(name="CustomChar", objects=[body, world_root])

    # 1. Exact mode: preserves before (worldroot), between (shoulderpad_l), after (bladetip_l + tip)
    g_exact = auto_detect_humanoid_guides(grp, detect_fingers=False, fill_missing_guides=False)
    e_exact = set(g_exact.get_all_edges())
    assert ("worldroot", "pelvis") in e_exact
    assert ("pelvis", "chest") in e_exact
    assert ("chest", "shoulderpad_l") in e_exact
    assert ("shoulderpad_l", "shoulder_l") in e_exact
    assert ("shoulder_l", "bladetip_l") in e_exact
    assert ("bladetip_l", "bladetip_tip_l") in e_exact
    assert "spine" not in g_exact.pins

    # 2. Fill-missing mode: splices missing `spine` cleanly between pelvis and chest!
    g_fill = auto_detect_humanoid_guides(grp, detect_fingers=False, fill_missing_guides=True)
    e_fill = set(g_fill.get_all_edges())
    assert "spine" in g_fill.pins
    assert ("pelvis", "spine") in e_fill
    assert ("spine", "chest") in e_fill
    assert ("pelvis", "chest") not in e_fill
    # Still preserves extra bones!
    assert ("worldroot", "pelvis") in e_fill
    assert ("chest", "shoulderpad_l") in e_fill
    assert ("shoulderpad_l", "shoulder_l") in e_fill


def test_partial_spider_with_arachnid_template_fills_missing_legs():
    """Partially rigged spider + template='arachnid' + fill_missing_guides=True fills all 8 legs."""
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    scene = AutoRigShowcaseScene()
    scene.character = "Arachnid Spider (8-Legged)"
    scene.rig_state = "Partially Rigged"
    model = scene.construct_model()

    g_exact = auto_detect_humanoid_guides(model, template="arachnid", detect_fingers=False, fill_missing_guides=False)
    assert "leg1_femur_l" in g_exact.pins
    assert "leg4_femur_r" not in g_exact.pins

    g_fill = auto_detect_humanoid_guides(model, template="arachnid", detect_fingers=False, fill_missing_guides=True)
    for idx in range(1, 5):
        for side in ("l", "r"):
            assert f"leg{idx}_coxa_{side}" in g_fill.pins
            assert f"leg{idx}_femur_{side}" in g_fill.pins
            assert f"leg{idx}_tibia_{side}" in g_fill.pins


def test_sandboxed_rig_template_code_evaluation():
    """eval_rig_template_sandboxed executes Python template code in the OS sandbox and blocks unsafe ops."""
    from cad.scene.sandbox.runner import SandboxSceneError, eval_rig_template_sandboxed

    # 1. Imperative block with return statement (including optional outer braces)
    code_block = """
{
    template = templates["horse"]
    template["neck"] = templates["humanoid"]["chest"]
    template["tail_01"] = templates["scorpion"]["tail_01"]
    template.remove("forearm_l")
    return template
}
"""
    tpl_dict = eval_rig_template_sandboxed(code_block, timeout=15.0)
    assert isinstance(tpl_dict, dict)
    assert "stinger" in tpl_dict["nodes"]
    assert "shoulder_l" in tpl_dict["nodes"]
    assert "elbow_l" not in tpl_dict["nodes"]
    assert "elbow_r" in tpl_dict["nodes"]

    # 2. Single fluent expression
    expr = 'templates["humanoid"].attach("chest", templates["wing_l"]).attach("chest", templates["wing_r"])'
    winged_dict = eval_rig_template_sandboxed(expr, timeout=15.0)
    assert "wingupper_l" in winged_dict["nodes"] and "wingupper_r" in winged_dict["nodes"]

    # 3. End-to-end: apply sandboxed custom template to an unrigged mesh
    box = BoxModel(40.0, 80.0, 120.0, name="CentaurBody")
    guides = auto_detect_humanoid_guides(box, template=tpl_dict, detect_fingers=False)
    assert "stinger" in guides.pins
    assert "elbow_r" in guides.pins
    assert "elbow_l" not in guides.pins

    # 4. Security: subprocess execution must be blocked inside the sandbox
    with pytest.raises(SandboxSceneError):
        eval_rig_template_sandboxed("import subprocess; subprocess.Popen(['cmd']); return templates['humanoid']", timeout=10.0)


def test_humanoid_vs_fingers_vs_full_fingers_and_toes_templates():
    """Template graph directly owns finger and toe nodes (and allows removing individual fingers)."""
    from cad.core.rigging.templates import RIG_TEMPLATES

    humanoid = _make_synthetic_humanoid()

    g_basic = auto_detect_humanoid_guides(humanoid, template="humanoid")
    assert not any(k.startswith("finger_") for k in g_basic.pins)
    assert "bigtoe_l" not in g_basic.pins

    g_fingers = auto_detect_humanoid_guides(humanoid, template="humanoid_fingers")
    assert sum(1 for k in g_fingers.pins if k.startswith("finger_") and k.endswith("_0_l")) == 5
    assert sum(1 for k in g_fingers.pins if k.startswith("finger_") and k.endswith("_0_r")) == 5
    assert ("hand_l", "finger_index_0_l") in g_fingers.get_all_edges()
    assert "bigtoe_l" not in g_fingers.pins

    # Removing a single finger directly on the template graph produces a 4-fingered left hand
    four_finger_tpl = RIG_TEMPLATES["humanoid_fingers"].remove("finger_pinky_0_l")
    g_four = auto_detect_humanoid_guides(humanoid, template=four_finger_tpl)
    assert "finger_pinky_0_l" not in g_four.pins
    assert "finger_pinky_0_r" in g_four.pins
    assert sum(1 for k in g_four.pins if k.startswith("finger_") and k.endswith("_0_l")) == 4

    g_full = auto_detect_humanoid_guides(humanoid, template="humanoid_full")
    assert sum(1 for k in g_full.pins if k.startswith("finger_") and k.endswith("_0_l")) == 5
    assert sum(1 for k in g_full.pins if k.startswith("finger_") and k.endswith("_0_r")) == 5
    edges = set(g_full.get_all_edges())
    for side in ("l", "r"):
        for toe in ("bigtoe", "indextoe", "middletoe", "ringtoe", "pinkytoe"):
            assert f"{toe}_{side}" in g_full.pins
            assert f"{toe}_tip_{side}" in g_full.pins
            assert (f"toe_{side}", f"{toe}_{side}") in edges
            assert (f"{toe}_{side}", f"{toe}_tip_{side}") in edges


def test_bridge_rig_guides_custom_template_in_scene_sandbox(tmp_path):
    """Bridge rig-guides runs template_code inside the active scene's sandbox with access to scene files."""
    import argparse
    import json
    from http import HTTPStatus
    from types import SimpleNamespace

    from cad.core.bridge.actions.rig_guides import RigGuidesAction
    from cad.core.bridge.commands.rig_guides import RigGuidesCommand
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.post_rig_guides import PostRigGuidesRequest
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rigging.templates import RIG_TEMPLATES
    from cad.scene.sandbox import SandboxPolicy, SandboxSceneProxy, SceneSandboxRunner

    # Create a tiny scene project directory with a custom JSON template asset
    scene_file = tmp_path / "custom_creature_scene.py"
    scene_file.write_text(
        "from cad.scene import BaseScene, BoxModel\n"
        "class CustomCreatureScene(BaseScene):\n"
        "    name = 'CustomCreature'\n"
        "    custom_tag = 'scorpion_hybrid'\n"
        "    def construct_model(self):\n"
        "        self.model = BoxModel(40.0, 80.0, 120.0, name='CreatureBody')\n"
        "        return self.model\n",
        encoding="utf-8",
    )
    custom_tpl = (
        RIG_TEMPLATES["horse"]
        .mod("neck", RIG_TEMPLATES["humanoid"]["chest"])
        .mod("tail_01", RIG_TEMPLATES["scorpion"]["tail_01"])
        .remove("forearm_l")
    )
    asset_file = tmp_path / "kentaurus_template.json"
    asset_file.write_text(json.dumps(custom_tpl.to_dict()), encoding="utf-8")

    # 1. Verify CLI command forwards --template-code and --fill-missing
    sent = {}

    class _FakeCtx:
        def send_command(self, path, payload):
            sent["path"] = path
            sent["payload"] = payload
            return {"status": "queued"}

    cmd = RigGuidesCommand()
    args = argparse.Namespace(
        target="auto",
        value=None,
        clear=False,
        template=None,
        template_code="templates['centaur']",
        fill_missing=True,
        json=True,
    )
    cmd.execute(args, _FakeCtx())
    assert sent["path"] == "rig/guides"
    assert sent["payload"]["template_code"] == "templates['centaur']"
    assert sent["payload"]["fill_missing_guides"] is True

    # 2. Verify POST /rig/guides queues template_code & fill_missing_guides
    queued = []
    req_ctx = RequestContext(
        bridge=SimpleNamespace(queue_action=lambda p: queued.append(p)),
        method="POST",
        path="/rig/guides",
        raw_path="/rig/guides",
        query={},
        data=sent["payload"],
    )
    status, _resp = PostRigGuidesRequest().handle(req_ctx)
    assert status == HTTPStatus.OK
    assert queued[0]["template_code"] == "templates['centaur']"
    assert queued[0]["fill_missing_guides"] is True

    # 3. Verify RigGuidesAction executes template_code inside the active scene's sandbox
    #    reading kentaurus_template.json from the scene's own directory AND inspecting `scene`!
    policy = SandboxPolicy(
        tier="trusted_project",
        read_only_dirs=(tmp_path,),
        project_root=tmp_path,
        timeout_s=15.0,
    )
    runner = SceneSandboxRunner(policy=policy)
    init_data = runner.init_scene(mode="file", scene_name="CustomCreature", file_path=scene_file)
    proxy = SandboxSceneProxy(runner, init_data, source_path=scene_file)
    try:
        renderer = PreviewRenderer(width=320, height=240, use_opengl=False)
        renderer._current_model = proxy.get_model()
        fake_bridge = SimpleNamespace(
            app=SimpleNamespace(renderer=renderer, active_scene=proxy),
            get_active_model=lambda: proxy.get_model(),
            _find_object_by_name=lambda m, n: m,
        )
        code = (
            "import json\n"
            "from pathlib import Path\n"
            "assert scene is not None and scene.custom_tag == 'scorpion_hybrid'\n"
            f"data = json.loads(Path({str(asset_file)!r}).read_text(encoding='utf-8'))\n"
            "return RigTemplate.from_dict(data)\n"
        )
        RigGuidesAction().execute(
            fake_bridge,
            {"op": "auto_detect", "template_code": code, "fill_missing_guides": False},
        )
        assert renderer.rig_guides is not None
        assert "stinger" in renderer.rig_guides.pins
        assert "elbow_r" in renderer.rig_guides.pins
        assert "elbow_l" not in renderer.rig_guides.pins
    finally:
        proxy.close()


def test_bridge_all_guide_operations_end_to_end():
    """Verify add-child, add-parent, remove, mirror, copy, paste, paste-mirrored, and symmetry work over the bridge."""
    import argparse
    from http import HTTPStatus
    from types import SimpleNamespace

    from cad.core.bridge.actions.rig_guides import RigGuidesAction
    from cad.core.bridge.commands.rig_guides import RigGuidesCommand
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.post_rig_guides import PostRigGuidesRequest
    from cad.core.rendering.preview import PreviewRenderer

    humanoid = _make_synthetic_humanoid()
    renderer = PreviewRenderer(width=320, height=240, use_opengl=False)
    renderer._current_model = humanoid
    fake_bridge = SimpleNamespace(
        app=SimpleNamespace(renderer=renderer, active_scene=SimpleNamespace(get_model=lambda: humanoid)),
        get_active_model=lambda: humanoid,
        _find_object_by_name=lambda m, n: m,
    )

    def _run_cli(**kwargs):
        sent = {}

        class _Ctx:
            def send_command(self, path, payload):
                sent["payload"] = payload
                return {"status": "queued"}

        defaults = dict(
            target=None, value=None, clear=False, template=None, template_code=None,
            fill_missing=False, pin=None, pin_name=None, pos=None, mirror=False,
            recursive=False, axis=None, json=True,
        )
        defaults.update(kwargs)
        RigGuidesCommand().execute(argparse.Namespace(**defaults), _Ctx())
        queued = []
        req_ctx = RequestContext(
            bridge=SimpleNamespace(queue_action=lambda p: queued.append(p)),
            method="POST",
            path="/rig/guides",
            raw_path="/rig/guides",
            query={},
            data=sent["payload"],
        )
        status, _ = PostRigGuidesRequest().handle(req_ctx)
        assert status == HTTPStatus.OK
        RigGuidesAction().execute(fake_bridge, queued[0])

    # 1. Auto-detect humanoid
    _run_cli(target="auto", template="humanoid")
    assert "pelvis" in renderer.rig_guides.pins

    # 2. Symmetry axis change -> Y -> back to X
    _run_cli(target="symmetry", value="Y")
    assert renderer.rig_symmetry_axis == 1
    assert renderer.rig_guides.symmetry_axis == 1
    _run_cli(target="symmetry", value="X")
    assert renderer.rig_symmetry_axis == 0

    # 3. Add child pin (tail under pelvis) + mirrored pair under head_top (ears)
    _run_cli(target="add-child", pin="pelvis", pos="0,25,85", pin_name="tail_base")
    assert "tail_base" in renderer.rig_guides.pins
    assert ("pelvis", "tail_base") in renderer.rig_guides.get_all_edges()

    _run_cli(target="add-child", pin="head_top", pos="10,0,185", pin_name="ear_l", mirror=True)
    assert "ear_l" in renderer.rig_guides.pins and "ear_r" in renderer.rig_guides.pins

    # 4. Add parent pin (insert collar above elbow_l with mirror)
    _run_cli(target="add-parent", pin="elbow_l", pos="26,0,134", pin_name="bicep_l", mirror=True)
    assert "bicep_l" in renderer.rig_guides.pins and "bicep_r" in renderer.rig_guides.pins
    edges = set(renderer.rig_guides.get_all_edges())
    assert ("shoulder_l", "bicep_l") in edges and ("bicep_l", "elbow_l") in edges

    # 5. Copy branch (shoulder_l) & paste + paste-mirrored onto spine
    _run_cli(target="copy", value="shoulder_l")
    pins_before = set(renderer.rig_guides.pins.keys())
    _run_cli(target="paste", value="spine", mirror=False)
    added_l = set(renderer.rig_guides.pins.keys()) - pins_before
    assert len(added_l) >= 4
    pins_mid = set(renderer.rig_guides.pins.keys())
    _run_cli(target="paste", value="spine", mirror=True)
    added_r = set(renderer.rig_guides.pins.keys()) - pins_mid
    assert len(added_r) == len(added_l)

    # 6. Mirror pin branch (move elbow_l, then mirror shoulder_l branch to R)
    renderer.set_rig_guide_pin("elbow_l", [44.0, -2.0, 132.0], mirror=False)
    _run_cli(target="mirror", value="shoulder_l", recursive=True)
    np.testing.assert_allclose(renderer.rig_guides.get_pin("elbow_r"), [-44.0, -2.0, 132.0], atol=1e-3)

    # 7. Remove single pin (bicep_l with mirror -> reconnects shoulder->elbow) & recursive branch (tail_base)
    _run_cli(target="remove", value="bicep_l", recursive=False, mirror=True)
    assert "bicep_l" not in renderer.rig_guides.pins and "bicep_r" not in renderer.rig_guides.pins
    assert ("shoulder_l", "elbow_l") in renderer.rig_guides.get_all_edges()

    _run_cli(target="remove", value="tail_base", recursive=True)
    assert "tail_base" not in renderer.rig_guides.pins

    # 8. Clear guides
    _run_cli(target="clear")
    assert renderer.rig_guides is None


def test_bridge_attach_template_part_by_bone_name_and_auto_detect():
    """Bridge attach auto-detects guides from an existing skeleton, resolves bone names, and attaches mirrored parts."""
    import argparse
    from http import HTTPStatus
    from types import SimpleNamespace

    from cad.core.bridge.actions.rig_guides import RigGuidesAction
    from cad.core.bridge.commands.rig_guides import RigGuidesCommand
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.post_rig_guides import PostRigGuidesRequest
    from cad.core.rendering.preview import PreviewRenderer
    from cad.scenes.bipedal_rig import BipedalRigScene

    fox = BipedalRigScene()
    renderer = PreviewRenderer(width=320, height=240, use_opengl=False)
    renderer._current_model = fox.model
    assert renderer.rig_guides is None

    fake_bridge = SimpleNamespace(
        app=SimpleNamespace(renderer=renderer, active_scene=SimpleNamespace(get_model=lambda: fox.model)),
        get_active_model=lambda: fox.model,
        _find_object_by_name=lambda m, n: m,
    )

    def _run_attach(**kwargs):
        sent = {}

        class _Ctx:
            def send_command(self, path, payload):
                sent["payload"] = payload
                return {"status": "queued"}

        defaults = dict(
            target="attach", value=None, clear=False, template=None, template_code=None,
            fill_missing=False, pin=None, pin_name=None, pos=None, mirror=False,
            recursive=False, symmetry_axis=None, prefix="", json=True,
        )
        defaults.update(kwargs)
        RigGuidesCommand().execute(argparse.Namespace(**defaults), _Ctx())
        queued = []
        req_ctx = RequestContext(
            bridge=SimpleNamespace(queue_action=lambda p: queued.append(p)),
            method="POST",
            path="/rig/guides",
            raw_path="/rig/guides",
            query={},
            data=sent["payload"],
        )
        status, _ = PostRigGuidesRequest().handle(req_ctx)
        assert status == HTTPStatus.OK
        RigGuidesAction().execute(fake_bridge, queued[0])

    # 1. Guides aren't active yet -> attach wings to bone name "Chest" with mirror=True
    _run_attach(pin="Chest", template="wing_l", mirror=True)
    assert renderer.rig_guides is not None
    assert renderer.rig_guides.metadata["bone_to_pin"]["UpperArm_L"] == "shoulder_l"
    edges = set(renderer.rig_guides.get_all_edges())
    assert "wingupper_l" in renderer.rig_guides.pins and "wingupper_r" in renderer.rig_guides.pins
    assert "wingtip_tip_l" in renderer.rig_guides.pins and "wingtip_tip_r" in renderer.rig_guides.pins
    assert ("chest", "wingupper_l") in edges and ("chest", "wingupper_r") in edges
    assert ("wingupper_l", "wingtip_l") in edges and ("wingtip_l", "wingtip_tip_l") in edges

    # 2. Undo removes the attached wings cleanly
    assert renderer.undo_manager.undo() is not None
    assert "wingupper_l" not in renderer.rig_guides.pins

    # 3. Attach a custom part via sandboxed template_code onto bone name "Spine_Upper"
    _run_attach(pin="Spine_Upper", template_code="templates['scorpion']['tail_01']", prefix="back_")
    assert "back_tail_01" in renderer.rig_guides.pins
    assert "back_stinger" in renderer.rig_guides.pins
    assert ("spine_upper", "back_tail_01") in renderer.rig_guides.get_all_edges()


def test_custom_and_sandboxed_scene_landmark_detectors(tmp_path):
    """Custom landmark detectors work via register_landmark_detector AND from inside a sandboxed BaseScene."""
    from cad.core.rigging.auto_rig import LANDMARK_DETECTORS, register_landmark_detector
    from cad.core.rigging.templates import RIG_TEMPLATES
    from cad.scene.sandbox import SandboxPolicy, SandboxSceneProxy, SceneSandboxRunner

    # 1. Global pluggable detector for a custom profile
    tpl = RIG_TEMPLATES["arachnid"].set_landmark_profile("test_custom_spider")

    def _custom_spider_detector(ctx):
        cx = float(ctx.symmetry_center)
        return {
            "cephalothorax": [cx, -12.0, 22.0],
            "abdomen": [cx, 18.0, 26.0],
            "abdomen_tip": [cx, 40.0, 24.0],
        }

    try:
        register_landmark_detector("test_custom_spider", _custom_spider_detector)
        box = BoxModel(80.0, 100.0, 40.0, name="SpiderMesh").translate(0.0, 0.0, 20.0)
        g = auto_detect_humanoid_guides(box, template=tpl)
        np.testing.assert_allclose(g.get_pin("cephalothorax"), [0.0, -12.0, 22.0], atol=1e-3)
        np.testing.assert_allclose(g.get_pin("abdomen"), [0.0, 18.0, 26.0], atol=1e-3)
        np.testing.assert_allclose(g.get_pin("abdomen_tip"), [0.0, 40.0, 24.0], atol=1e-3)
    finally:
        LANDMARK_DETECTORS.pop("test_custom_spider", None)

    # 2. Scene-registered landmark detector running inside the OS sandbox
    scene_file = tmp_path / "detector_scene.py"
    scene_file.write_text(
        "from cad.scene import BaseScene, BoxModel\n"
        "class DetectorScene(BaseScene):\n"
        "    name = 'DetectorScene'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.register_landmark_detector('scene_arachnid', self._detect_landmarks)\n"
        "        self.model = self.construct_model()\n"
        "    def _detect_landmarks(self, ctx):\n"
        "        return {\n"
        "            'cephalothorax': [0.0, -15.0, 25.0],\n"
        "            'abdomen': [0.0, 20.0, 28.0],\n"
        "        }\n"
        "    def construct_model(self):\n"
        "        self.model = BoxModel(80.0, 100.0, 40.0, name='SpiderBody').translate(0.0, 0.0, 20.0)\n"
        "        return self.model\n",
        encoding="utf-8",
    )
    policy = SandboxPolicy(
        tier="trusted_project",
        read_only_dirs=(tmp_path,),
        project_root=tmp_path,
        timeout_s=15.0,
    )
    runner = SceneSandboxRunner(policy=policy)
    init_data = runner.init_scene(mode="file", scene_name="DetectorScene", file_path=scene_file)
    proxy = SandboxSceneProxy(runner, init_data, source_path=scene_file)
    try:
        tpl_sbx = RIG_TEMPLATES["arachnid"].set_landmark_profile("scene_arachnid")
        g_sbx = auto_detect_humanoid_guides(proxy.get_model(), template=tpl_sbx, scene=proxy)
        np.testing.assert_allclose(g_sbx.get_pin("cephalothorax"), [0.0, -15.0, 25.0], atol=1e-3)
        np.testing.assert_allclose(g_sbx.get_pin("abdomen"), [0.0, 20.0, 28.0], atol=1e-3)
    finally:
        proxy.close()


def test_modular_landmark_detectors_auto_register_and_mixed_template():
    """Built-in detectors auto-register by module, and mixed templates (e.g. Centaur) run all constituent detectors."""
    from cad.core.rigging.landmarks import LANDMARK_DETECTORS, BaseLandmarkDetector
    from cad.core.rigging.templates import RIG_TEMPLATES

    # 1. Built-in specialized, universal branch_guided, & composite modules auto-discovered and self-registered
    for prof in (
        "branch_guided",
        "biped",
        "biped_torso",
        "humanoid_head",
        "biped_arm",
        "biped_leg",
        "hand_fingers",
        "quadruped",
        "quadruped_torso",
        "animal_head",
        "arachnid",
        "arachnid_body",
    ):
        assert prof in LANDMARK_DETECTORS
        assert isinstance(LANDMARK_DETECTORS[prof], BaseLandmarkDetector)

    # 2. Composed templates automatically inherit part-level profiles in topological order
    humanoid_f = RIG_TEMPLATES["humanoid_fingers"]
    hp = humanoid_f.landmark_profiles()
    assert hp.index("biped_torso") < hp.index("biped_arm") < hp.index("hand_fingers")
    assert "humanoid_head" in hp and "biped_leg" in hp

    # Centaur mixes quadruped lower body + humanoid upper torso + branch_guided legs/tail
    centaur = RIG_TEMPLATES["centaur"]
    cp = centaur.landmark_profiles()
    assert cp[0] == "quadruped_torso"
    assert "branch_guided" in cp
    assert cp.index("quadruped_torso") < cp.index("biped_torso") < cp.index("biped_arm")
    assert "humanoid_head" in cp

    # 3. Subclassing BaseLandmarkDetector self-registers and mixed templates invoke every profile's detector
    called_profiles = []

    class _LowerTestDetector(BaseLandmarkDetector):
        profile = "mix_lower_test"
        priority = 10

        def detect(self, ctx):
            called_profiles.append(("lower", set(ctx.target_nodes)))
            return {
                "pelvis": np.array([0.0, 10.0, 40.0]),
                "chest": np.array([0.0, -20.0, 42.0]),
            }

    class _UpperTestDetector(BaseLandmarkDetector):
        profile = "mix_upper_test"
        priority = 20

        def detect(self, ctx):
            called_profiles.append(("upper", set(ctx.target_nodes)))
            assert "pelvis" in ctx.existing_landmarks
            return {
                "neck": np.array([0.0, -20.0, 75.0]),
                "chin": np.array([0.0, -20.0, 90.0]),
                "shoulder_l": np.array([15.0, -20.0, 70.0]),
                "shoulder_r": np.array([-15.0, -20.0, 70.0]),
            }

    try:
        lower_tpl = RIG_TEMPLATES["horse"].set_landmark_profile("mix_lower_test")
        upper_tpl = RIG_TEMPLATES["humanoid"].set_landmark_profile("mix_upper_test")["chest"]
        mixed = lower_tpl.mod("neck", upper_tpl)
        assert mixed.landmark_profiles() == ["mix_lower_test", "mix_upper_test"]

        box = BoxModel(40.0, 80.0, 110.0, name="MixedCreature")
        g = auto_detect_humanoid_guides(box, template=mixed)
        assert [p for p, _ in called_profiles] == ["lower", "upper"]
        np.testing.assert_allclose(g.get_pin("pelvis"), [0.0, 10.0, 40.0], atol=1e-3)
        np.testing.assert_allclose(g.get_pin("neck"), [0.0, -20.0, 75.0], atol=1e-3)
        np.testing.assert_allclose(g.get_pin("shoulder_l"), [15.0, -20.0, 70.0], atol=1e-3)
    finally:
        LANDMARK_DETECTORS.pop("mix_lower_test", None)
        LANDMARK_DETECTORS.pop("mix_upper_test", None)


def test_universal_build_rig_from_guides_spider_and_quadruped():
    """build_rig_from_guides builds exact 1:1 non-humanoid skeletons (Spider, Quadruped) with zero hallucinated humanoid bones."""
    from cad.core.rigging import auto_detect_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    # 1. Arachnid Spider (Unrigged) -> auto_detect_guides + build_rig_from_guides
    sc_sp = AutoRigShowcaseScene()
    sc_sp.character = "Arachnid Spider (8-Legged)"
    sc_sp.rig_state = "Unrigged"
    spider_m = sc_sp.construct_model()
    g_sp = auto_detect_guides(spider_m, template="arachnid")
    res_sp = build_rig_from_guides(spider_m, g_sp, weight_method="distance", verify=False)
    assert res_sp.root_bone.name == "Cephalothorax"
    assert "Abdomen" in res_sp.bones
    assert "Leg1_Coxa_L" in res_sp.bones and "Leg4_Tibia_R" in res_sp.bones
    assert "Pelvis" not in res_sp.bones
    assert "UpperArm_L" not in res_sp.bones

    # 2. Quadruped Fox (Unrigged) -> auto_detect_guides + build_rig_from_guides
    sc_fox = AutoRigShowcaseScene()
    sc_fox.character = "Quadruped Fox (Animal)"
    sc_fox.rig_state = "Unrigged"
    fox_m = sc_fox.construct_model()
    g_fox = auto_detect_guides(fox_m, template="quadruped")
    res_fox = build_rig_from_guides(fox_m, g_fox, weight_method="distance", verify=False)
    assert res_fox.root_bone.name == "Pelvis"
    assert "Frontupper_L" in res_fox.bones and "Backpaw_R" in res_fox.bones
    assert "Tail_01" in res_fox.bones
    assert "Clavicle_L" not in res_fox.bones
    assert "UpperArm_L" not in res_fox.bones


def test_hybrid_templates_build_end_to_end_with_template_node_specs():
    """Hybrid composed templates (Four-Armed Biped, Scorpion-Centaur) preserve bone names & hinge groups end-to-end."""
    from cad.core.rigging import RIG_TEMPLATES, auto_detect_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    # 1. Four-Armed Biped (prefixed lower arms detected independently & keep distinct bone names)
    sc4 = AutoRigShowcaseScene()
    sc4.character = "Four-Armed Biped (Hybrid)"
    sc4.rig_state = "Unrigged"
    m4 = sc4.construct_model()
    g4 = auto_detect_guides(m4, template="four_armed_biped")
    # Upper & lower arms must both track their own geometry (lower arm strictly below upper arm, reaching out to hand)
    assert g4.get_pin("shoulder_l")[2] > g4.get_pin("lower_shoulder_l")[2] + 12.0
    assert g4.get_pin("elbow_l")[2] > g4.get_pin("lower_elbow_l")[2] + 15.0
    assert g4.get_pin("wrist_l")[2] > g4.get_pin("lower_wrist_l")[2] + 15.0
    assert g4.get_pin("lower_hand_l")[0] > 42.0 and 62.0 <= g4.get_pin("lower_hand_l")[2] <= 82.0
    assert g4.get_pin("hand_l")[0] > 42.0 and 92.0 <= g4.get_pin("hand_l")[2] <= 115.0
    res4 = build_rig_from_guides(m4, g4, weight_method="distance", verify=False)
    assert "UpperArm_L" in res4.bones and "Forearm_L" in res4.bones
    assert "Lower_UpperArm_L" in res4.bones and "Lower_Forearm_L" in res4.bones
    assert "Lower_UpperArm_R" in res4.bones and "Lower_Forearm_R" in res4.bones

    # 2. Custom Scorpion-Centaur without left forearm (horse + human upper + scorpion tail - forearm_l)
    hybrid_tpl = (
        RIG_TEMPLATES["horse"]
        .mod("neck", RIG_TEMPLATES["humanoid"]["chest"])
        .mod("tail_01", RIG_TEMPLATES["scorpion"]["tail_01"])
        .remove("forearm_l")
    )
    box = BoxModel(50.0, 120.0, 140.0, name="ScorpionCentaur").translate(0.0, 0.0, 70.0)
    g_hyb = auto_detect_guides(box, template=hybrid_tpl)
    res_hyb = build_rig_from_guides(box, g_hyb, weight_method="distance", verify=False)
    assert "Pelvis" in res_hyb.bones
    assert "Frontupper_L" in res_hyb.bones and "Backupper_R" in res_hyb.bones
    assert "UpperArm_R" in res_hyb.bones and "Forearm_R" in res_hyb.bones and "Hand_R" in res_hyb.bones
    assert "Forearm_L" not in res_hyb.bones and "Hand_L" not in res_hyb.bones
    assert "Stinger" in res_hyb.bones


def test_branch_guided_detector_ball_of_arms_and_sprouting_limbs():
    """Geodesic Reeb-graph branch matcher handles radial 'ball of arms' and recursive sprouting limbs (Nico Robin style)."""
    from cad.core import CylinderModel, ObjectGroup, SphereModel
    from cad.core.rigging import RigTemplate, RigTemplateNode, auto_detect_guides, build_rig_from_guides

    # --- Case 1: 6-Arm Radial "Ball of Arms" (+X, -X, +Y, -Y, +Z, -Z) ---
    dirs = [
        ("px", np.array([1.0, 0.0, 0.0])),
        ("nx", np.array([-1.0, 0.0, 0.0])),
        ("py", np.array([0.0, 1.0, 0.0])),
        ("ny", np.array([0.0, -1.0, 0.0])),
        ("pz", np.array([0.0, 0.0, 1.0])),
        ("nz", np.array([0.0, 0.0, -1.0])),
    ]
    def _centered_bar(name: str, p0: np.ndarray, p1: np.ndarray, thick: float = 9.0):
        vec = p1 - p0
        ctr = 0.5 * (p0 + p1)
        dims = np.maximum(np.abs(vec), thick)
        b = BoxModel(float(dims[0]), float(dims[1]), float(dims[2]), name=name)
        return b.translate(float(ctr[0]), float(ctr[1]), float(ctr[2] - 0.5 * dims[2]))

    core = SphereModel(radius=14.0, name="Core").translate(0.0, 0.0, -14.0)
    ball_objs = [core]
    ball_tpl = RigTemplate(name="ball_of_arms")
    ball_tpl.add_node(RigTemplateNode("core"))
    for tag, d in dirs:
        ball_objs.append(_centered_bar(f"Arm_{tag}", d * 10.0, d * 56.0, thick=9.0))

        # Rough directional hint
        hint = tuple(float(x) * 0.25 for x in d)
        ball_tpl.add_node(RigTemplateNode(f"arm_{tag}_base", rel_offset=hint), parent="core")
        ball_tpl.add_node(
            RigTemplateNode(f"arm_{tag}_mid", tip_name=f"arm_{tag}_tip", rel_offset=hint),
            parent=f"arm_{tag}_base",
        )
    ball_tpl.set_landmark_profile("branch_guided")

    ball_group = ObjectGroup(name="BallOfArms", objects=ball_objs)
    g_ball = auto_detect_guides(ball_group, template=ball_tpl)
    assert np.linalg.norm(g_ball.get_pin("core")) < 8.0
    for tag, d in dirs:
        tip = g_ball.get_pin(f"arm_{tag}_tip")
        # Each detected tip must point cleanly along its own radial arm near r ~ 50..56 mm
        proj = float(np.dot(tip, d))
        perp = float(np.linalg.norm(tip - proj * d))
        assert proj > 44.0, f"Arm {tag} tip {tip} did not reach outward along {d}"
        assert perp < 8.0, f"Arm {tag} tip {tip} drifted off axis {d}"

    res_ball = build_rig_from_guides(ball_group, g_ball, weight_method="distance", verify=False)
    assert res_ball.root_bone.name == "Core"
    assert len(res_ball.bones) >= 13

    # --- Case 2: Recursive Sprouting Limb (arm going +X, with secondary arm sprouting +Z from its elbow) ---
    body = SphereModel(radius=14.0, name="Body").translate(0.0, 0.0, -14.0)
    sprout_objs = [
        body,
        _centered_bar("MainArm", np.array([10.0, 0.0, 0.0]), np.array([70.0, 0.0, 0.0]), thick=9.0),
        _centered_bar("SproutArm", np.array([38.0, 0.0, 0.0]), np.array([38.0, 0.0, 44.0]), thick=8.0),
    ]
    sprout_tpl = RigTemplate(name="nico_robin_sprout")
    sprout_tpl.add_node(RigTemplateNode("body"))
    sprout_tpl.add_node(RigTemplateNode("arm_upper", rel_offset=(0.25, 0.0, 0.0)), parent="body")
    sprout_tpl.add_node(RigTemplateNode("arm_elbow", rel_offset=(0.25, 0.0, 0.0)), parent="arm_upper")
    sprout_tpl.add_node(RigTemplateNode("arm_wrist", tip_name="arm_tip", rel_offset=(0.25, 0.0, 0.0)), parent="arm_elbow")
    sprout_tpl.add_node(RigTemplateNode("sprout_upper", rel_offset=(0.0, 0.0, 0.25)), parent="arm_elbow")
    sprout_tpl.add_node(RigTemplateNode("sprout_wrist", tip_name="sprout_tip", rel_offset=(0.0, 0.0, 0.25)), parent="sprout_upper")
    sprout_tpl.set_landmark_profile("branch_guided")

    sprout_group = ObjectGroup(name="SproutCreature", objects=sprout_objs)
    g_sp = auto_detect_guides(sprout_group, template=sprout_tpl)
    arm_tip = g_sp.get_pin("arm_tip")
    sprout_tip = g_sp.get_pin("sprout_tip")
    assert arm_tip[0] > 55.0 and abs(arm_tip[2]) < 12.0, f"Unexpected main arm tip: {arm_tip}"
    assert sprout_tip[2] > 32.0 and 25.0 <= sprout_tip[0] <= 50.0, f"Unexpected sprouted arm tip: {sprout_tip}"


def test_unrigged_predefined_creatures_inside_mesh_and_accurate():
    """All 6 predefined unrigged showcase creatures place 0 pins outside the mesh and match real limb geometry."""
    from scipy import ndimage
    from cad.core.rigging import auto_detect_guides
    from cad.core.rigging.auto_rig import _combine_mesh_geometry
    from cad.core.rigging.branch_tree import _rasterize_mesh_to_voxels
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    cases = [
        ("Stylized Humanoid", "humanoid", 10.0),
        ("Four-Armed Biped (Hybrid)", "four_armed_biped", 10.0),
        ("Quadruped Fox (Animal)", "quadruped", 5.0),
        ("Arachnid Spider (8-Legged)", "arachnid", 18.0),
        ("Winged Chimera (Multi-Head)", "chimera", 18.0),
        ("Dragon Wyvern (Winged Biped)", "wyvern", 20.0),
    ]

    for char, tpl, max_med_err in cases:
        sc_u = AutoRigShowcaseScene()
        sc_u.character = char
        sc_u.rig_state = "Unrigged"
        m_u = sc_u.construct_model()
        g_u = auto_detect_guides(m_u, template=tpl)

        # 1. Hard invariant: EVERY placed guide pin must be inside (or on the boundary of) the mesh
        _, all_v, all_f = _combine_mesh_geometry(m_u)
        occ, origin, pitch = _rasterize_mesh_to_voxels(all_v, all_f, resolution=56)
        edt_out = ndimage.distance_transform_edt(~occ) * pitch
        dims = np.array(occ.shape)

        outside = []
        for k, p in g_u.pins.items():
            pa = np.asarray(p, dtype=np.float64)
            ijk = np.floor((pa - origin) / pitch).astype(int)
            if np.any(ijk < 0) or np.any(ijk >= dims):
                d_out = 999.0
            else:
                d_out = float(edt_out[ijk[0], ijk[1], ijk[2]])
            if d_out > pitch * 1.15:
                outside.append((k, round(d_out, 1)))
        assert not outside, f"{char} ({tpl}) had pins outside mesh: {outside}"

        # 2. Ground-truth comparison against the Fully Rigged skeleton of the exact same creature
        sc_r = AutoRigShowcaseScene()
        sc_r.character = char
        sc_r.rig_state = "Fully Rigged"
        m_r = sc_r.construct_model()
        g_gt = auto_detect_guides(m_r, template=tpl, fill_missing_guides=False)

        common = sorted(set(g_u.pins) & set(g_gt.pins))
        assert len(common) >= 12
        errs = [
            float(np.linalg.norm(np.asarray(g_u.pins[k]) - np.asarray(g_gt.pins[k])))
            for k in common
        ]
        # Spider ground-truth bones use 3-bone naming (Femur/Tibia/Tarsus) vs 4-node template (Coxa/Femur/Tibia/Tip),
        # so verify all 8 spider leg tips directly against their true floor tips below.
        if tpl != "arachnid":
            med_err = float(np.median(errs))
            assert med_err <= max_med_err, f"{char} ({tpl}) median joint error {med_err:.1f}mm > {max_med_err}mm"
            if tpl == "humanoid":
                # Head chin & head_top must stay centered in the skull, NOT squished onto the front nose
                assert abs(float(g_u.get_pin("chin")[1])) < 5.0
                assert abs(float(g_u.get_pin("head_top")[1])) < 5.0
            elif tpl == "quadruped":
                assert max(errs) < 13.0, f"Quadruped Fox max joint error {max(errs):.1f}mm >= 13mm"
        else:
            # Verify all 8 spider legs reach their actual 4 left & 4 right floor tips AND have
            # disjoint leg bases (never collapsed into the abdomen or a neighboring leg).
            expected_l_tips = [
                np.array([49.8, -56.0, 1.5]),
                np.array([66.1, -27.1, 1.5]),
                np.array([66.1, 7.2, 1.5]),
                np.array([49.8, 36.4, 1.5]),
            ]
            coxas_l = []
            for idx, exp_l in enumerate(expected_l_tips, start=1):
                got_l = np.asarray(g_u.get_pin(f"leg{idx}_tibia_tip_l"), dtype=np.float64)
                got_r = np.asarray(g_u.get_pin(f"leg{idx}_tibia_tip_r"), dtype=np.float64)
                exp_r = exp_l.copy()
                exp_r[0] = -exp_r[0]
                assert float(np.linalg.norm(got_l - exp_l)) < 8.0, f"Spider leg{idx}_l tip {got_l} vs {exp_l}"
                assert float(np.linalg.norm(got_r - exp_r)) < 8.0, f"Spider leg{idx}_r tip {got_r} vs {exp_r}"
                cx_l = np.asarray(g_u.get_pin(f"leg{idx}_coxa_l"), dtype=np.float64)
                assert cx_l[0] > 8.0, f"Spider leg{idx}_coxa_l {cx_l} collapsed into midline body/abdomen"
                coxas_l.append(cx_l)
            for i in range(len(coxas_l)):
                for j in range(i + 1, len(coxas_l)):
                    assert float(np.linalg.norm(coxas_l[i] - coxas_l[j])) > 3.5, (
                        f"Spider leg{i + 1}_coxa_l and leg{j + 1}_coxa_l overlapped: {coxas_l[i]} vs {coxas_l[j]}"
                    )


def test_four_armed_biped_composed_and_disjoint_branch_claiming():
    """
    1. Composing regular ``humanoid`` + 2 extra lower arms detects both upper & lower arms accurately with 0 outside pins.
    2. Pre-claiming already-placed limbs in ``GeodesicBranchTree`` marks their exclusive medial branches as owned so
       remaining ``branch_guided`` arms claim ONLY the remaining unclaimed branches and never jump across limbs.
    """
    from cad.core import ObjectGroup, SphereModel
    from cad.core.rigging import (
        RIG_TEMPLATES,
        RigTemplate,
        RigTemplateNode,
        auto_detect_guides,
        build_geodesic_branch_tree,
        match_template_to_branch_tree,
    )
    from cad.core.rigging.auto_rig import _combine_mesh_geometry
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    # --- Part 1: Test the actual built-in `four_armed_biped` template on Four-Armed Biped showcase mesh ---
    sc = AutoRigShowcaseScene()
    sc.character = "Four-Armed Biped (Hybrid)"
    sc.rig_state = "Unrigged"
    m4 = sc.construct_model()
    g4 = auto_detect_guides(m4, template="four_armed_biped")

    # Every joint of the upper arm must sit cleanly on the upper arm (~130..103) and strictly above lower arm (~108..71)
    for j in ("shoulder", "elbow", "wrist", "hand"):
        up_l = np.asarray(g4.get_pin(f"{j}_l"), dtype=np.float64)
        lo_l = np.asarray(g4.get_pin(f"lower_{j}_l"), dtype=np.float64)
        up_r = np.asarray(g4.get_pin(f"{j}_r"), dtype=np.float64)
        lo_r = np.asarray(g4.get_pin(f"lower_{j}_r"), dtype=np.float64)
        assert up_l[2] > lo_l[2] + 10.0, f"Upper {j}_l {up_l} not cleanly above lower_{j}_l {lo_l}"
        assert up_r[2] > lo_r[2] + 10.0, f"Upper {j}_r {up_r} not cleanly above lower_{j}_r {lo_r}"

    # --- Part 2: Explicit branch-claiming & no-jump test on a 4-armed torso ---
    def _bar(name: str, p0: np.ndarray, p1: np.ndarray, thick: float = 8.0):
        vec = p1 - p0
        ctr = 0.5 * (p0 + p1)
        dims = np.maximum(np.abs(vec), thick)
        b = BoxModel(float(dims[0]), float(dims[1]), float(dims[2]), name=name)
        return b.translate(float(ctr[0]), float(ctr[1]), float(ctr[2] - 0.5 * dims[2]))

    # Torso from z=60..140, upper arms at z=125 (extending to x=+-55), lower arms at z=85 (extending to x=+-55)
    torso = _bar("Torso", np.array([0.0, 0.0, 60.0]), np.array([0.0, 0.0, 140.0]), thick=18.0)
    up_arm_l = _bar("UpperArm_L", np.array([6.0, 0.0, 125.0]), np.array([56.0, 0.0, 125.0]), thick=8.0)
    up_arm_r = _bar("UpperArm_R", np.array([-6.0, 0.0, 125.0]), np.array([-56.0, 0.0, 125.0]), thick=8.0)
    lo_arm_l = _bar("LowerArm_L", np.array([6.0, 0.0, 85.0]), np.array([56.0, 0.0, 85.0]), thick=8.0)
    lo_arm_r = _bar("LowerArm_R", np.array([-6.0, 0.0, 85.0]), np.array([-56.0, 0.0, 85.0]), thick=8.0)
    grp = ObjectGroup(name="FourArmTorso", objects=[torso, up_arm_l, up_arm_r, lo_arm_l, lo_arm_r])

    tpl = RigTemplate(name="four_arm_branch_test")
    tpl.add_node(RigTemplateNode("spine"))
    tpl.add_node(RigTemplateNode("chest", rel_offset=(0.0, 0.0, 0.35)), parent="spine")
    for s, sx in (("l", 1.0), ("r", -1.0)):
        tpl.add_node(RigTemplateNode(f"shoulder_{s}", side=s, rel_offset=(sx * 0.2, 0.0, 0.0)), parent="chest")
        tpl.add_node(RigTemplateNode(f"hand_{s}", side=s, rel_offset=(sx * 0.3, 0.0, 0.0)), parent=f"shoulder_{s}")
        tpl.add_node(RigTemplateNode(f"lower_shoulder_{s}", side=s, rel_offset=(sx * 0.2, 0.0, -0.05)), parent="spine")
        tpl.add_node(RigTemplateNode(f"lower_hand_{s}", side=s, rel_offset=(sx * 0.3, 0.0, -0.05)), parent=f"lower_shoulder_{s}")

    # Simulate regular biped already placing spine, chest, and upper arms -> branch_guided claims remaining lower arms
    existing = {
        "spine": np.array([0.0, 0.0, 85.0]),
        "chest": np.array([0.0, 0.0, 125.0]),
        "shoulder_l": np.array([20.0, 0.0, 125.0]),
        "hand_l": np.array([54.0, 0.0, 125.0]),
        "shoulder_r": np.array([-20.0, 0.0, 125.0]),
        "hand_r": np.array([-54.0, 0.0, 125.0]),
    }
    _, all_v, all_f = _combine_mesh_geometry(grp)
    tree = build_geodesic_branch_tree(all_v, all_f, root_point=existing["spine"], resolution=48)
    claims = {}
    res = match_template_to_branch_tree(
        tpl,
        tree,
        existing_landmarks=existing,
        height_mm=80.0,
        branch_claims_out=claims,
    )

    # Lower arms must claim the z=85 branches (NOT jump to the already-claimed z=125 upper arms!)
    assert abs(res["lower_hand_l"][2] - 85.0) < 8.0 and res["lower_hand_l"][0] > 42.0
    assert abs(res["lower_hand_r"][2] - 85.0) < 8.0 and res["lower_hand_r"][0] < -42.0
    assert abs(res["lower_shoulder_l"][2] - 85.0) < 8.0
    assert abs(res["lower_shoulder_r"][2] - 85.0) < 8.0

    # Verify disjoint ownership: upper-arm owners and lower-arm owners claim distinct medial nodes
    owners = set(claims.values())
    assert "hand_l" in owners and "hand_r" in owners
    assert "lower_hand_l" in owners and "lower_hand_r" in owners
    upper_nodes = {nid for nid, o in claims.items() if o in ("hand_l", "hand_r")}
    lower_nodes = {nid for nid, o in claims.items() if o in ("lower_hand_l", "lower_hand_r")}
    assert upper_nodes.isdisjoint(lower_nodes)
    assert all(tree.nodes[nid].center[2] > 110.0 for nid in upper_nodes)
    assert all(tree.nodes[nid].center[2] < 100.0 for nid in lower_nodes)

    # --- Part 3: Verify SandboxSceneProxy (exact live-viewer path) matches direct auto_detect_guides ---
    from pathlib import Path
    from cad.scene.sandbox import SandboxPolicy, SandboxSceneProxy, SceneSandboxRunner

    sc_path = Path(__file__).resolve().parent.parent / "scenes" / "autorig_showcase.py"
    pol = SandboxPolicy(tier="trusted_project", read_only_dirs=(sc_path.parent,), project_root=sc_path.parent, timeout_s=15.0)
    runner = SceneSandboxRunner(policy=pol)
    init_d = runner.init_scene(mode="file", scene_name="Auto-Rig Creature Showcase", file_path=sc_path)
    proxy = SandboxSceneProxy(runner, init_d, source_path=sc_path)
    try:
        proxy.set_param("character", "Four-Armed Biped (Hybrid)")
        proxy.set_param("rig_state", "Unrigged")
        proxy.construct_model()
        g_sbx = auto_detect_guides(proxy.get_model(), template="four_armed_biped", scene=proxy)
        for j in ("shoulder", "elbow", "wrist", "hand"):
            np.testing.assert_allclose(g_sbx.get_pin(f"{j}_l"), g4.get_pin(f"{j}_l"), atol=1e-2)
            np.testing.assert_allclose(g_sbx.get_pin(f"lower_{j}_l"), g4.get_pin(f"lower_{j}_l"), atol=1e-2)
    finally:
        proxy.close()


def test_quadruped_fox_end_to_end_built_bones_match_ground_truth():
    """End-to-end auto-rig (auto_detect_guides + build_rig_from_guides) on unrigged Quadruped Fox matches built bone world_head/world_tail to the proper skeleton."""
    from cad.core import Bone
    from cad.core.rigging import auto_detect_guides, build_rig_from_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    sc_u = AutoRigShowcaseScene()
    sc_u.character = "Quadruped Fox (Animal)"
    sc_u.rig_state = "Unrigged"
    m_u = sc_u.construct_model()
    guides = auto_detect_guides(m_u, template="quadruped")
    built = build_rig_from_guides(m_u, guides, weight_method="distance", verify=False)

    sc_r = AutoRigShowcaseScene()
    sc_r.character = "Quadruped Fox (Animal)"
    sc_r.rig_state = "Fully Rigged"
    m_r = sc_r.construct_model()
    gt_root = next(o for o in m_r.children if isinstance(o, Bone))
    gt_bones = {b.name: b for b in gt_root.get_all_bones()}

    bone_map = {
        "Pelvis": "Pelvis",
        "Spine": "Spine",
        "Chest": "Chest",
        "Neck": "Neck",
        "Head": "Head",
        "Ear_L": "Ear_L",
        "Ear_R": "Ear_R",
        "Tail_01": "Tail_01",
        "Tail_02": "Tail_02",
        "Tail_03": "Tail_03",
        "Frontupper_L": "FrontUpper_L",
        "Frontlower_L": "FrontLower_L",
        "Frontpaw_L": "FrontPaw_L",
        "Frontupper_R": "FrontUpper_R",
        "Frontlower_R": "FrontLower_R",
        "Frontpaw_R": "FrontPaw_R",
        "Backupper_L": "HindUpper_L",
        "Backlower_L": "HindLower_L",
        "Backpaw_L": "HindPaw_L",
        "Backupper_R": "HindUpper_R",
        "Backlower_R": "HindLower_R",
        "Backpaw_R": "HindPaw_R",
    }

    head_errs = []
    tail_errs = []
    for built_name, gt_name in bone_map.items():
        assert built_name in built.bones, f"Missing built bone '{built_name}'"
        bb = built.bones[built_name]
        gb = gt_bones[gt_name]
        he = float(np.linalg.norm(bb.world_head - gb.world_head))
        te = float(np.linalg.norm(bb.world_tail - gb.world_tail))
        head_errs.append(he)
        tail_errs.append(te)
        assert he < 14.0, f"{built_name} world_head error {he:.1f}mm ({bb.world_head} vs {gb.world_head})"
        assert te < 12.0, f"{built_name} world_tail error {te:.1f}mm ({bb.world_tail} vs {gb.world_tail})"

    assert float(np.median(head_errs)) <= 5.0
    assert float(np.median(tail_errs)) <= 5.0


def test_arachnid_spider_end_to_end_built_bones_match_ground_truth():
    """End-to-end auto-rig (auto_detect_guides + build_rig_from_guides) on unrigged Arachnid Spider matches all 26 built bones (body + 8x3 leg segments) to the proper skeleton."""
    from cad.core import Bone
    from cad.core.rigging import auto_detect_guides, build_rig_from_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    sc_u = AutoRigShowcaseScene()
    sc_u.character = "Arachnid Spider (8-Legged)"
    sc_u.rig_state = "Unrigged"
    m_u = sc_u.construct_model()
    guides = auto_detect_guides(m_u, template="arachnid")
    built = build_rig_from_guides(m_u, guides, weight_method="distance", verify=False)

    sc_r = AutoRigShowcaseScene()
    sc_r.character = "Arachnid Spider (8-Legged)"
    sc_r.rig_state = "Fully Rigged"
    m_r = sc_r.construct_model()
    gt_root = next(o for o in m_r.children if isinstance(o, Bone))
    gt_bones = {b.name: b for b in gt_root.get_all_bones()}

    bone_map = {
        "Cephalothorax": "Cephalothorax",
        "Abdomen": "Abdomen",
    }
    for side in ("L", "R"):
        for idx in range(1, 5):
            bone_map[f"Leg{idx}_Coxa_{side}"] = f"Leg{idx}_Femur_{side}"
            bone_map[f"Leg{idx}_Femur_{side}"] = f"Leg{idx}_Tibia_{side}"
            bone_map[f"Leg{idx}_Tibia_{side}"] = f"Leg{idx}_Tarsus_{side}"

    head_errs = []
    tail_errs = []
    for built_name, gt_name in bone_map.items():
        assert built_name in built.bones, f"Missing built bone '{built_name}'"
        bb = built.bones[built_name]
        gb = gt_bones[gt_name]
        he = float(np.linalg.norm(bb.world_head - gb.world_head))
        te = float(np.linalg.norm(bb.world_tail - gb.world_tail))
        head_errs.append(he)
        tail_errs.append(te)
        assert he < 12.0, f"{built_name} world_head error {he:.1f}mm ({bb.world_head} vs {gb.world_head})"
        assert te < 12.0, f"{built_name} world_tail error {te:.1f}mm ({bb.world_tail} vs {gb.world_tail})"

    assert float(np.median(head_errs)) <= 4.0
    assert float(np.median(tail_errs)) <= 4.0


def test_dragon_wyvern_end_to_end_built_bones_match_ground_truth():
    """End-to-end auto-rig (auto_detect_guides + build_rig_from_guides) on unrigged Dragon Wyvern matches all 17 ground-truth bones (trunk, head, wings, tail, legs)."""
    from cad.core import Bone
    from cad.core.rigging import auto_detect_guides, build_rig_from_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    sc_u = AutoRigShowcaseScene()
    sc_u.character = "Dragon Wyvern (Winged Biped)"
    sc_u.rig_state = "Unrigged"
    m_u = sc_u.construct_model()
    guides = auto_detect_guides(m_u, template="wyvern")
    built = build_rig_from_guides(m_u, guides, weight_method="distance", verify=False)

    sc_r = AutoRigShowcaseScene()
    sc_r.character = "Dragon Wyvern (Winged Biped)"
    sc_r.rig_state = "Fully Rigged"
    m_r = sc_r.construct_model()
    gt_root = next(o for o in m_r.children if isinstance(o, Bone))
    gt_bones = {b.name: b for b in gt_root.get_all_bones()}

    bone_map = {
        "Pelvis": "Pelvis",
        "Chest": "Chest",
        "Neck": "Neck",
        "Head": "Head",
        "Tail_01": "Tail_01",
        "Tail_02": "Tail_02",
        "Tail_03": "Tail_03",
    }
    for side in ("L", "R"):
        bone_map[f"Wingupper_{side}"] = f"WingUpper_{side}"
        bone_map[f"Wingtip_{side}"] = f"WingTip_{side}"
        bone_map[f"Thigh_{side}"] = f"Thigh_{side}"
        bone_map[f"Shin_{side}"] = f"Shin_{side}"
        bone_map[f"Foot_{side}"] = f"Foot_{side}"

    head_errs = []
    tail_errs = []
    for built_name, gt_name in bone_map.items():
        assert built_name in built.bones, f"Missing built bone '{built_name}'"
        bb = built.bones[built_name]
        gb = gt_bones[gt_name]
        he = float(np.linalg.norm(bb.world_head - gb.world_head))
        te = float(np.linalg.norm(bb.world_tail - gb.world_tail))
        head_errs.append(he)
        tail_errs.append(te)
        assert he < 12.0, f"{built_name} world_head error {he:.1f}mm ({bb.world_head} vs {gb.world_head})"
        # Pelvis tail connects to the extra Spine bone in the wyvern template
        max_te = 16.0 if built_name == "Pelvis" else 12.0
        assert te < max_te, f"{built_name} world_tail error {te:.1f}mm ({bb.world_tail} vs {gb.world_tail})"

    assert float(np.median(head_errs)) <= 6.0
    assert float(np.median(tail_errs)) <= 5.0


def test_winged_chimera_end_to_end_built_bones_match_ground_truth():
    """End-to-end auto-rig (auto_detect_guides + build_rig_from_guides) on unrigged Winged Chimera matches all 22 ground-truth bones (spine, lion head, dorsal goat head, wings, serpent tail, 4 legs)."""
    from cad.core import Bone
    from cad.core.rigging import auto_detect_guides, build_rig_from_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    sc_u = AutoRigShowcaseScene()
    sc_u.character = "Winged Chimera (Multi-Head)"
    sc_u.rig_state = "Unrigged"
    m_u = sc_u.construct_model()
    guides = auto_detect_guides(m_u, template="chimera")
    built = build_rig_from_guides(m_u, guides, weight_method="distance", verify=False)

    sc_r = AutoRigShowcaseScene()
    sc_r.character = "Winged Chimera (Multi-Head)"
    sc_r.rig_state = "Fully Rigged"
    m_r = sc_r.construct_model()
    gt_root = next(o for o in m_r.children if isinstance(o, Bone))
    gt_bones = {b.name: b for b in gt_root.get_all_bones()}

    bone_map = {
        "Pelvis": "Pelvis",
        "Spine": "Spine",
        "Chest": "Chest",
        "Neck": "LionNeck",
        "Head": "LionHead",
        "Goatneck": "GoatNeck",
        "Goathead": "GoatHead",
        "Tail_01": "SerpentTail_01",
        "Tail_02": "SerpentTail_02",
        "Tail_03": "SerpentHead",
    }
    for side in ("L", "R"):
        bone_map[f"Wingupper_{side}"] = f"WingRoot_{side}"
        bone_map[f"Wingtip_{side}"] = f"WingTip_{side}"
        bone_map[f"Frontupper_{side}"] = f"FrontUpper_{side}"
        bone_map[f"Frontlower_{side}"] = f"FrontLower_{side}"
        bone_map[f"Backupper_{side}"] = f"HindUpper_{side}"
        bone_map[f"Backlower_{side}"] = f"HindLower_{side}"

    head_errs = []
    tail_errs = []
    for built_name, gt_name in bone_map.items():
        assert built_name in built.bones, f"Missing built bone '{built_name}'"
        bb = built.bones[built_name]
        gb = gt_bones[gt_name]
        he = float(np.linalg.norm(bb.world_head - gb.world_head))
        te = float(np.linalg.norm(bb.world_tail - gb.world_tail))
        head_errs.append(he)
        tail_errs.append(te)
        assert he < 14.0, f"{built_name} world_head error {he:.1f}mm ({bb.world_head} vs {gb.world_head})"
        assert te < 14.0, f"{built_name} world_tail error {te:.1f}mm ({bb.world_tail} vs {gb.world_tail})"

    assert float(np.median(head_errs)) <= 8.5
    assert float(np.median(tail_errs)) <= 7.5


def test_build_rig_from_guides_progress_callback_monotonic():
    """Verify build_rig_from_guides emits monotonic [0..1] progress updates across skeleton, skinning, and verification."""
    from cad.core.rigging import auto_detect_guides, build_rig_from_guides
    from cad.scenes.autorig_showcase import AutoRigShowcaseScene

    sc = AutoRigShowcaseScene()
    sc.character = "Quadruped Fox (Animal)"
    sc.rig_state = "Unrigged"
    model = sc.construct_model()
    guides = auto_detect_guides(model, template="quadruped")

    events = []
    res = build_rig_from_guides(
        model,
        guides,
        weight_method="voxel",
        voxel_res=24,
        verify=True,
        progress_cb=lambda frac, stage: events.append((frac, stage)),
    )
    assert res.bone_count > 0
    assert len(events) >= 10
    fracs = [f for f, _ in events]
    assert fracs[0] <= 0.05
    assert fracs[-1] == 1.0
    assert all(fracs[i] <= fracs[i + 1] + 1e-9 for i in range(len(fracs) - 1))
    assert any("Skinning" in s for _, s in events)
    assert any("Verifying" in s for _, s in events)


def test_branch_tree_sdf_field_and_ridge_centering():
    """Verify GeodesicBranchTree.sdf_field and center_point_on_sdf_ridge center off-axis points without sliding along the limb or jumping across air gaps."""
    from cad.core import CylinderModel, ObjectGroup
    from cad.core.rigging import build_geodesic_branch_tree
    from cad.core.rigging.auto_rig import _combine_mesh_geometry

    # 1. Single vertical cylinder centered at (0, 0, z), radius 12mm, height 80mm
    cyl = CylinderModel(radius=12.0, height=80.0, segments=24, name="LimbCyl")
    _, v, f = _combine_mesh_geometry(cyl)
    tree = build_geodesic_branch_tree(v, f, root_point=np.array([0.0, 0.0, 40.0]), resolution=40)

    sdf = tree.sdf_field
    assert sdf is not None
    assert tree.sdf_field is sdf  # cached instance
    assert float(sdf.sample(np.array([0.0, 0.0, 40.0]))) < -8.0
    assert float(sdf.sample(np.array([25.0, 0.0, 40.0]))) > 1.0

    # Off-center point inside the cylinder should snap tightly to (0, 0, 40) without sliding in Z
    off_pt = np.array([6.5, -4.5, 40.0], dtype=np.float64)
    assert tree.is_inside(off_pt)
    centered = tree.center_point_on_sdf_ridge(
        off_pt,
        tangent=np.array([0.0, 0.0, 1.0]),
        max_travel_mm=10.0,
    )
    assert tree.is_inside(centered)
    assert float(np.linalg.norm(centered[:2])) < 1.5
    assert abs(float(centered[2]) - 40.0) < 1e-6
    assert float(sdf.sample(centered, sigma=0.0)) < float(sdf.sample(off_pt, sigma=0.0))

    # Outside point is returned unchanged
    out_pt = np.array([30.0, 0.0, 40.0], dtype=np.float64)
    np.testing.assert_allclose(tree.center_point_on_sdf_ridge(out_pt), out_pt)

    # 2. Two parallel limbs separated by a clear air gap: centering in the thinner limb
    # must stay strictly inside that limb and never jump across air into the thicker limb.
    thin_limb = CylinderModel(radius=6.0, height=70.0, segments=20, name="ThinLimb").translate(-18.0, 0.0, 0.0)
    thick_limb = CylinderModel(radius=14.0, height=70.0, segments=20, name="ThickLimb").translate(16.0, 0.0, 0.0)
    pair = ObjectGroup(name="AdjacentLimbs", objects=[thin_limb, thick_limb])
    _, v2, f2 = _combine_mesh_geometry(pair)
    tree2 = build_geodesic_branch_tree(v2, f2, root_point=np.array([-18.0, 0.0, 35.0]), resolution=44)

    # Start on the inner edge of the thin limb (facing the thicker limb)
    edge_pt = np.array([-14.5, 1.5, 35.0], dtype=np.float64)
    assert tree2.is_inside(edge_pt)
    centered2 = tree2.center_point_on_sdf_ridge(
        edge_pt,
        tangent=np.array([0.0, 0.0, 1.0]),
        max_travel_mm=8.0,
    )
    assert tree2.is_inside(centered2)
    assert abs(float(centered2[0]) - (-18.0)) < 2.0
    assert abs(float(centered2[1])) < 2.0
    assert abs(float(centered2[2]) - 35.0) < 1e-6


def test_branch_tree_hessian_shape_classification_coherence_and_bend_normal():
    """Verify Stage 2 Hessian shape classification (SPHERE/CYLINDER/PLANE), path coherence, and wing/slab bend-normal estimation."""
    from cad.core import CylinderModel, SphereModel
    from cad.core.math import ShapeType
    from cad.core.rigging import build_geodesic_branch_tree
    from cad.core.rigging.auto_rig import _combine_mesh_geometry

    # 1. Sphere (sits on Z=0 build plate, centered at [0, 0, 18]) -> SPHERE (+1)
    sph = SphereModel(radius=18.0, name="CoreSphere")
    _, vs, fs = _combine_mesh_geometry(sph)
    t_sph = build_geodesic_branch_tree(vs, fs, root_point=np.array([0.0, 0.0, 18.0]), resolution=32)
    s_info = t_sph.classify_point_shape(np.array([0.0, 0.0, 18.0]))
    assert s_info.shape_type == ShapeType.SPHERE
    assert s_info.curvature_sign == 1
    assert s_info.symmetry_ratio > 0.75

    # 2. Vertical cylinder -> CYLINDER (+1) aligned with Z, high path coherence, isotropic (bend_normal=None)
    cyl = CylinderModel(radius=10.0, height=80.0, segments=24, name="VerticalLimb")
    _, vc, fc = _combine_mesh_geometry(cyl)
    t_cyl = build_geodesic_branch_tree(vc, fc, root_point=np.array([0.0, 0.0, 10.0]), resolution=40)
    c_info = t_cyl.classify_point_shape(np.array([0.0, 0.0, 40.0]))
    assert c_info.shape_type == ShapeType.CYLINDER
    assert c_info.curvature_sign == 1
    assert c_info.primary_axis is not None
    assert abs(float(np.dot(c_info.primary_axis, [0.0, 0.0, 1.0]))) > 0.95

    # Longest root-to-leaf path along the cylinder has high shape coherence
    leaves = [nid for nid, nd in t_cyl.nodes.items() if not nd.children]
    far_leaf = max(leaves, key=lambda lid: t_cyl.nodes[lid].dist_mm)
    cyl_path = t_cyl.path_between(t_cyl.root_id, far_leaf)
    assert len(cyl_path) >= 4
    assert t_cyl.path_shape_coherence(cyl_path) > 0.80
    assert t_cyl.estimate_branch_bend_normal(cyl_path) is None

    # 3. Flat wing slab (60 x 8 x 40, thin along Y) -> PLANE (+1) with Y bend normal
    slab = BoxModel(60.0, 8.0, 40.0, name="WingSlab")
    _, vw, fw = _combine_mesh_geometry(slab)
    t_wing = build_geodesic_branch_tree(vw, fw, root_point=np.array([-20.0, 0.0, 20.0]), resolution=40)
    w_info = t_wing.classify_point_shape(np.array([0.0, 0.0, 20.0]))
    assert w_info.shape_type == ShapeType.PLANE
    assert w_info.curvature_sign == 1
    assert w_info.plane_normal is not None
    assert abs(float(np.dot(w_info.plane_normal, [0.0, 1.0, 0.0]))) > 0.95

    w_leaves = [nid for nid, nd in t_wing.nodes.items() if not nd.children]
    w_far = max(w_leaves, key=lambda lid: t_wing.nodes[lid].dist_mm)
    w_path = t_wing.path_between(t_wing.root_id, w_far)
    bend_n = t_wing.estimate_branch_bend_normal(w_path)
    assert bend_n is not None
    assert abs(float(np.dot(bend_n, [0.0, 1.0, 0.0]))) > 0.90


def test_auto_rig_multi_loop_fingers_eyes_and_skeleton_extraction():
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object import MeshObject
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel, SphereModel
    from cad.core.rigging import RigGuideSet, auto_detect_humanoid_guides, build_rig_from_guides
    from cad.core.rigging.auto_rig import _detect_hand_fingers, _extract_guides_from_skeleton

    # Build a single merged mesh with a palm + 5 separated finger prisms along +X
    parts = [BoxModel(10.0, 12.0, 4.0).translate(5.0, 0.0, 0.0)]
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
    hand_mesh = MeshObject(vertices=np.vstack(verts_list), faces=np.vstack(faces_list), name="Hand5F")

    fingers = _detect_hand_fingers(
        hand_mesh,
        hand_mesh.get_vertices(),
        wrist_pos=np.array([0.0, 0.0, 0.0]),
        hand_pos=np.array([9.0, 0.0, 0.0]),
        height_mm=180.0,
        facing_sign=-1.0,
    )
    assert len(fingers) >= 4
    assert _detect_hand_fingers(hand_mesh, hand_mesh.get_vertices(), np.zeros(3), np.zeros(3), height_mm=180.0) == {}

    # RigGuideSet edge cases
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

    # _extract_guides_from_skeleton with Mixamo/Rigify names + Blender .l/.r + fallback tails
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
    assert _extract_guides_from_skeleton(bl_root.skeleton_bones, RigGuideSet(), detect_fingers=True) >= 16

    sp_root = Bone.from_points("Pelvis", [0, 0, 90], [0, 0, 110], radius=3.0)
    sp_root.add_child_bone_world("Clavicle_L", [0, 0, 110], [18, 0, 140], radius=2.0)
    sp_root.add_child_bone_world("Clavicle_R", [0, 0, 110], [-18, 0, 140], radius=2.0)
    sp_root.add_child_bone_world("Thigh_L", [9, 0, 90], [9, 0, 48], radius=2.0)
    sp_root.add_child_bone_world("Thigh_R", [-9, 0, 90], [-9, 0, 48], radius=2.0)
    g_sp = RigGuideSet()
    assert _extract_guides_from_skeleton(sp_root.skeleton_bones, g_sp, detect_fingers=False) >= 5
    assert len(g_sp.pins) >= 6

    # Eyeball island detection + single-box fallback & auto-refit
    body_g = ObjectGroup(name="WithEyes")
    body_g.add(BoxModel(28.0, 18.0, 150.0, name="Body").translate(0.0, 0.0, 75.0))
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

    tall_box = BoxModel(30.0, 20.0, 170.0, name="SimpleBox").translate(0.0, 0.0, 85.0)
    g_box = auto_detect_humanoid_guides(tall_box, detect_fingers=True, detect_eyes=False)
    g_box.set_pin("hand_l", g_box.get_pin("hand_l") + np.array([25.0, 0.0, 0.0]), mirror=True)
    res_box = build_rig_from_guides(tall_box, g_box, weight_method="distance", include_fingers=True, verify=False)
    assert res_box.bone_count >= 19


def test_ik_parented_chain_and_colinear_cases():
    """Cover parented _aim_bone_world_tail, default pole vector, zero-distance target, and unreachable FABRIK."""
    from cad.core.geometry.bone import Bone
    from cad.core.rigging import solve_fabrik_ik, solve_two_bone_ik

    root = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], radius=2.0)
    upper = root.add_child_bone_world("Upper", [0.0, 0.0, 10.0], [20.0, 0.0, 10.0], radius=1.8)
    lower = upper.add_child_bone_world("Lower", [20.0, 0.0, 10.0], [40.0, 0.0, 10.0], radius=1.5)
    lower.set_pose_offset(0.0, 0.0, 20.0)
    err = solve_two_bone_ik(upper, lower, [25.0, -15.0, 12.0])
    assert err < 0.5

    u2 = Bone.from_points("U2", [0, 0, 0], [10, 0, 0], radius=1.0)
    l2 = u2.add_child_bone_world("L2", [10, 0, 0], [20, 0, 0], radius=1.0)
    assert np.isfinite(solve_two_bone_ik(u2, l2, [0.0, 0.0, 0.0]))

    b0 = Bone.from_points("F0", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], radius=1.0)
    b1 = b0.add_child_bone_world("F1", [0.0, 0.0, 10.0], [0.0, 0.0, 20.0], radius=1.0)
    err_far = solve_fabrik_ik([b0, b1], [0.0, 0.0, 100.0], max_iters=5)
    assert err_far == pytest.approx(80.0, abs=0.5)
