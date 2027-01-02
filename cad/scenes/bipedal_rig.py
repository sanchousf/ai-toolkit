"""
Anthropomorphic Fox Character & Bipedal Rig Scene.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple
import numpy as np

from cad.core.geometry.transform import Transform
from cad.scene import (
    BaseScene,
    Bone,
    MeshObject,
    ObjectGroup,
    SDFGroup,
    SceneUI,
    compute_bone_weights,
)

# Stylized Red Fox color palette (RGBA 0-255)
FUR_ORANGE = (224, 108, 42, 255)
FUR_ORANGE_DARK = (196, 86, 30, 255)
FUR_CREAM = (248, 240, 224, 255)
FUR_CHARCOAL = (48, 40, 38, 255)
EAR_PINK = (218, 138, 132, 255)
EYE_WHITE = (250, 248, 244, 255)
EYE_AMBER = (232, 168, 42, 255)
EYE_PUPIL = (22, 18, 18, 255)
NOSE_DARK = (32, 26, 26, 255)


def _make_ellipsoid(
    name: str,
    center: Sequence[float],
    radii: Sequence[float],
    color: Tuple[int, int, int, int],
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_segs: int = 24,
    v_segs: int = 16,
) -> MeshObject:
    """Create a smooth watertight ellipsoid mesh in world space."""
    rx, ry, rz = [float(v) for v in radii]
    tf = Transform(position=center, rotation=rot_deg)

    verts: List[List[float]] = []
    verts.append([0.0, 0.0, rz])
    for iv in range(1, v_segs):
        phi = math.pi * iv / v_segs
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(u_segs):
            th = 2.0 * math.pi * iu / u_segs
            verts.append([rx * sp * math.cos(th), ry * sp * math.sin(th), rz * cp])
    verts.append([0.0, 0.0, -rz])

    v_arr = tf.transform_point(np.asarray(verts, dtype=np.float32))

    faces: List[List[int]] = []
    for iu in range(u_segs):
        nxt = (iu + 1) % u_segs
        faces.append([0, 1 + iu, 1 + nxt])
    for iv in range(v_segs - 2):
        r0 = 1 + iv * u_segs
        r1 = 1 + (iv + 1) * u_segs
        for iu in range(u_segs):
            nxt = (iu + 1) % u_segs
            faces.append([r0 + iu, r1 + iu, r1 + nxt])
            faces.append([r0 + iu, r1 + nxt, r0 + nxt])
    bot_idx = len(verts) - 1
    last_ring = 1 + (v_segs - 2) * u_segs
    for iu in range(u_segs):
        nxt = (iu + 1) % u_segs
        faces.append([bot_idx, last_ring + nxt, last_ring + iu])

    return MeshObject(
        name=name,
        vertices=v_arr.astype(np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        color=color,
    )


def _make_tube(
    name: str,
    points: Sequence[Sequence[float]],
    radii: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int, int],
    radial_segs: int = 20,
    ref_normal: Sequence[float] = (0.0, -1.0, 0.0),
    cap_start: bool = True,
    cap_end: bool = True,
) -> MeshObject:
    """Create a smooth watertight lofted elliptical tube along a 3D polyline."""
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    assert n_pts >= 2 and len(radii) == n_pts

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    for i in range(1, n_pts - 1):
        tangents[i] = pts[i + 1] - pts[i - 1]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-8)

    ref = np.asarray(ref_normal, dtype=np.float64)
    t0 = tangents[0]
    v0 = ref - np.dot(ref, t0) * t0
    if np.linalg.norm(v0) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v0 = alt - np.dot(alt, t0) * t0
    v0 /= np.linalg.norm(v0)
    u0 = np.cross(v0, t0)
    u0 /= np.linalg.norm(u0)

    u_axes = [u0]
    v_axes = [v0]
    for i in range(1, n_pts):
        ti = tangents[i]
        vi = v_axes[-1] - np.dot(v_axes[-1], ti) * ti
        if np.linalg.norm(vi) < 1e-5:
            vi = np.cross(ti, u_axes[-1])
        vi /= np.linalg.norm(vi)
        ui = np.cross(vi, ti)
        ui /= np.linalg.norm(ui)
        u_axes.append(ui)
        v_axes.append(vi)

    verts: List[np.ndarray] = []
    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segs, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for i in range(n_pts):
        ru, rv = float(radii[i][0]), float(radii[i][1])
        c = pts[i]
        ui, vi = u_axes[i], v_axes[i]
        for j in range(radial_segs):
            verts.append(c + (ru * cos_t[j]) * ui + (rv * sin_t[j]) * vi)

    faces: List[List[int]] = []
    for i in range(n_pts - 1):
        r0 = i * radial_segs
        r1 = (i + 1) * radial_segs
        for j in range(radial_segs):
            nxt = (j + 1) % radial_segs
            faces.append([r0 + j, r0 + nxt, r1 + nxt])
            faces.append([r0 + j, r1 + nxt, r1 + j])

    if cap_start:
        start_idx = len(verts)
        verts.append(pts[0].copy())
        for j in range(radial_segs):
            nxt = (j + 1) % radial_segs
            faces.append([start_idx, nxt, j])

    if cap_end:
        end_idx = len(verts)
        verts.append(pts[-1].copy())
        last_ring = (n_pts - 1) * radial_segs
        for j in range(radial_segs):
            nxt = (j + 1) % radial_segs
            faces.append([end_idx, last_ring + j, last_ring + nxt])

    return MeshObject(
        name=name,
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        color=color,
    )


def _bind_rigid(root: Bone, mesh: MeshObject, bone: Bone) -> None:
    """Bind all vertices of a rigid part 100% to a single bone using per-vertex skinning."""
    weights = np.ones((len(mesh.vertices), 1), dtype=np.float32)
    root.skin(mesh, bones=[bone], weights=weights, skin_method="dual_quaternion")


def _make_fox_ear(side: int) -> List[MeshObject]:
    """Build a sculpted pointed fox ear (outer orange, dark tip, pink inner) for side (+1=L, -1=R)."""
    s = float(side)
    suffix = "L" if side > 0 else "R"

    base = np.array([s * 9.5, 0.5, 151.5])
    mid1 = np.array([s * 12.2, -0.5, 160.5])
    mid2 = np.array([s * 14.5, -1.2, 168.5])
    tip_start = np.array([s * 15.8, -1.5, 173.5])
    tip_end = np.array([s * 17.0, -1.7, 179.5])

    outer = _make_tube(
        f"EarOuter_{suffix}",
        [base, mid1, mid2, tip_start],
        [(6.4, 4.4), (5.5, 3.5), (3.5, 2.3), (1.9, 1.4)],
        FUR_ORANGE,
        radial_segs=18,
        ref_normal=(0.0, -1.0, 0.0),
    )

    tip = _make_tube(
        f"EarTip_{suffix}",
        [tip_start - np.array([s * 0.2, 0.0, 0.8]), tip_end],
        [(2.1, 1.5), (0.35, 0.35)],
        FUR_CHARCOAL,
        radial_segs=14,
        ref_normal=(0.0, -1.0, 0.0),
    )

    inner = _make_tube(
        f"EarInner_{suffix}",
        [
            base + np.array([s * 0.2, -2.2, 2.0]),
            mid1 + np.array([s * 0.2, -2.0, 0.5]),
            mid2 + np.array([s * 0.1, -1.4, -0.5]),
            tip_start + np.array([0.0, -0.8, -1.5]),
        ],
        [(3.7, 1.6), (3.4, 1.4), (2.0, 1.0), (0.6, 0.5)],
        EAR_PINK,
        radial_segs=14,
        ref_normal=(0.0, -1.0, 0.0),
    )

    fluff = _make_ellipsoid(
        f"EarFluff_{suffix}",
        center=[s * 9.8, -2.2, 154.5],
        radii=[2.8, 2.0, 3.2],
        color=FUR_CREAM,
        rot_deg=(0.0, s * 18.0, s * 12.0),
        u_segs=14,
        v_segs=10,
    )

    return [outer, tip, inner, fluff]


class BipedalRigScene(BaseScene):
    """Stylized anthropomorphic fox character with an interactive bipedal skeletal rig."""

    name: str = "Bipedal Rig"

    def __init__(self) -> None:
        super().__init__()
        self.pose: str = "Rest A-Pose"
        self.show_skeleton: bool = True
        self.merge_single_mesh: bool = False
        self.tail_wag: float = 0.0
        self.ear_perk: float = 0.0
        self.head_turn: float = 0.0
        self._root_bone: Bone | None = None
        self._bones: Dict[str, Bone] = {}
        self._merged_built: bool = False
        self._build_character()

    def setup_ui(self, ui: SceneUI) -> None:
        with ui.section("Pose & Animation", default_open=True):
            ui.combo(
                "pose",
                label="Pose Preset",
                items=["Rest A-Pose", "Hero Stance", "Wave Hello", "Walking Stride", "Alert"],
            )
            ui.slider_float(
                "head_turn",
                label="Head Turn",
                min=-45.0,
                max=45.0,
                format="%.1f°",
            )
            ui.slider_float(
                "tail_wag",
                label="Tail Wag",
                min=-40.0,
                max=40.0,
                format="%.1f°",
            )
            ui.slider_float(
                "ear_perk",
                label="Ear Tilt",
                min=-25.0,
                max=25.0,
                format="%.1f°",
            )
            ui.checkbox(
                "show_skeleton",
                label="Show Bones",
            )
            ui.checkbox(
                "merge_single_mesh",
                label="Merge into Single Mesh (SDFGroup)",
            )

    def _build_skeleton(self) -> Tuple[Bone, Dict[str, Bone]]:
        bones: Dict[str, Bone] = {}

        # Spine & Head
        pelvis = Bone.from_points("Pelvis", [0.0, 0.0, 74.0], [0.0, 0.0, 84.0], radius=3.5, bend_direction=[0.0, -1.0, 0.0])
        spine_l = pelvis.add_child_bone_world("Spine_Lower", [0.0, 0.0, 84.0], [0.0, 0.0, 98.0], radius=3.2, bend_direction=[0.0, -1.0, 0.0])
        spine_u = spine_l.add_child_bone_world("Spine_Upper", [0.0, 0.0, 98.0], [0.0, 0.0, 112.0], radius=3.2, bend_direction=[0.0, -1.0, 0.0])
        chest = spine_u.add_child_bone_world("Chest", [0.0, 0.0, 112.0], [0.0, 0.0, 124.0], radius=3.0, bend_direction=[0.0, -1.0, 0.0])
        neck = chest.add_child_bone_world("Neck", [0.0, 0.0, 124.0], [0.0, -0.5, 134.0], radius=2.4, bend_direction=[0.0, -1.0, 0.0])
        head = neck.add_child_bone_world("Head", [0.0, -0.5, 134.0], [0.0, -1.0, 156.0], radius=3.2, bend_direction=[0.0, -1.0, 0.0])

        bones.update({
            "Pelvis": pelvis,
            "Spine_Lower": spine_l,
            "Spine_Upper": spine_u,
            "Chest": chest,
            "Neck": neck,
            "Head": head,
        })

        # Ears & Jaw
        jaw = head.add_child_bone_world("Jaw", [0.0, -8.0, 138.0], [0.0, -24.0, 136.5], radius=1.5, bend_direction=[0.0, 0.0, -1.0])
        ear_l = head.add_child_bone_world("Ear_L", [9.5, 0.5, 152.5], [16.8, -1.6, 178.0], radius=1.8, bend_direction=[0.0, -1.0, 0.0])
        ear_r = head.add_child_bone_world("Ear_R", [-9.5, 0.5, 152.5], [-16.8, -1.6, 178.0], radius=1.8, bend_direction=[0.0, -1.0, 0.0])
        bones.update({"Jaw": jaw, "Ear_L": ear_l, "Ear_R": ear_r})

        # Tail chain (4 segments sweeping back and upward)
        t1 = pelvis.add_child_bone_world("Tail_01", [0.0, 7.5, 74.0], [0.0, 22.0, 68.0], radius=2.6, bend_direction=[0.0, 0.0, 1.0])
        t2 = t1.add_child_bone_world("Tail_02", [0.0, 22.0, 68.0], [0.0, 36.0, 70.0], radius=2.6, bend_direction=[0.0, 0.0, 1.0])
        t3 = t2.add_child_bone_world("Tail_03", [0.0, 36.0, 70.0], [0.0, 48.0, 80.0], radius=2.4, bend_direction=[0.0, 0.0, 1.0])
        t4 = t3.add_child_bone_world("Tail_04", [0.0, 48.0, 80.0], [0.0, 56.0, 94.0], radius=2.0, bend_direction=[0.0, 0.0, 1.0])
        bones.update({"Tail_01": t1, "Tail_02": t2, "Tail_03": t3, "Tail_04": t4})

        # Arms & Legs (L = +X, R = -X)
        for side, s in (("L", 1.0), ("R", -1.0)):
            clav = chest.add_child_bone_world(
                f"Clavicle_{side}", [s * 4.0, 0.0, 118.0], [s * 17.0, 0.0, 117.5], radius=2.2, bend_direction=[0.0, -1.0, 0.0]
            )
            uarm = clav.add_child_bone_world(
                f"UpperArm_{side}", [s * 17.0, 0.0, 117.5], [s * 33.5, 1.5, 97.0], radius=2.4, bend_direction=[0.0, -1.0, 0.0]
            )
            farm = uarm.add_child_bone_world(
                f"Forearm_{side}", [s * 33.5, 1.5, 97.0], [s * 46.0, -2.5, 78.0], radius=2.1, bend_direction=[0.0, -1.0, 0.0]
            )
            hand = farm.add_child_bone_world(
                f"Hand_{side}", [s * 46.0, -2.5, 78.0], [s * 52.0, -4.5, 69.0], radius=1.8, bend_direction=[0.0, -1.0, 0.0]
            )
            Bone.orient_chain_hinges([uarm, farm, hand], bend_direction=[0.0, -1.0, 0.0])

            thigh = pelvis.add_child_bone_world(
                f"Thigh_{side}", [s * 11.2, 0.0, 73.0], [s * 12.2, -1.8, 41.0], radius=2.8, bend_axis=[1.0, 0.0, 0.0]
            )
            shin = thigh.add_child_bone_world(
                f"Shin_{side}", [s * 12.2, -1.8, 41.0], [s * 12.0, 2.0, 11.0], radius=2.3, bend_axis=[1.0, 0.0, 0.0]
            )
            foot = shin.add_child_bone_world(
                f"Foot_{side}", [s * 12.0, 2.0, 11.0], [s * 12.0, -8.5, 4.5], radius=2.0, bend_axis=[1.0, 0.0, 0.0]
            )
            toe = foot.add_child_bone_world(
                f"Toe_{side}", [s * 12.0, -8.5, 4.5], [s * 12.0, -15.5, 3.0], radius=1.5, bend_axis=[1.0, 0.0, 0.0]
            )
            for lb in (thigh, shin, foot, toe):
                lb.align_roll_to_axis([1.0, 0.0, 0.0], local_axis="X", preserve_children=True)

            bones.update({
                f"Clavicle_{side}": clav,
                f"UpperArm_{side}": uarm,
                f"Forearm_{side}": farm,
                f"Hand_{side}": hand,
                f"Thigh_{side}": thigh,
                f"Shin_{side}": shin,
                f"Foot_{side}": foot,
                f"Toe_{side}": toe,
            })

        for b in bones.values():
            b.show_gizmo = self.show_skeleton

        return pelvis, bones

    def _build_character(self) -> None:
        root, bones = self._build_skeleton()
        self._root_bone = root
        self._bones = bones

        meshes: List[MeshObject] = []

        # 1. Torso & Neck (continuous sculpted mesh extending cleanly into skull base)
        torso = _make_tube(
            "Torso",
            points=[
                [0.0, 0.0, 65.0],
                [0.0, 0.5, 73.0],
                [0.0, 0.5, 83.0],
                [0.0, 0.0, 94.0],
                [0.0, -0.5, 106.0],
                [0.0, -0.5, 117.0],
                [0.0, -0.5, 123.5],
                [0.0, -0.5, 129.0],
                [0.0, -0.5, 134.5],
                [0.0, -0.5, 141.0],
            ],
            radii=[
                (11.5, 9.0),
                (16.8, 12.0),
                (14.8, 11.0),
                (12.2, 9.5),
                (15.6, 11.5),
                (17.8, 12.2),
                (12.8, 9.6),
                (7.8, 7.4),
                (7.2, 7.0),
                (7.0, 6.8),
            ],
            color=FUR_ORANGE,
            radial_segs=28,
        )
        meshes.append(torso)

        # Cream belly & chest fur patch
        belly = _make_tube(
            "ChestBellyPatch",
            points=[
                [0.0, -5.8, 71.0],
                [0.0, -7.2, 83.0],
                [0.0, -6.5, 94.0],
                [0.0, -8.2, 106.0],
                [0.0, -8.8, 116.0],
                [0.0, -6.5, 124.0],
            ],
            radii=[
                (6.5, 3.8),
                (8.5, 4.5),
                (7.8, 4.2),
                (10.5, 4.8),
                (11.0, 4.5),
                (6.5, 3.0),
            ],
            color=FUR_CREAM,
            radial_segs=20,
        )
        meshes.append(belly)

        # Fluffy chest ruff tuft
        chest_ruff = _make_ellipsoid(
            "ChestRuff", [0.0, -11.5, 116.5], [7.8, 4.2, 6.5], FUR_CREAM, rot_deg=(18.0, 0.0, 0.0), u_segs=18, v_segs=12
        )
        meshes.append(chest_ruff)

        spine_chain = [
            bones["Pelvis"],
            bones["Spine_Lower"],
            bones["Spine_Upper"],
            bones["Chest"],
            bones["Neck"],
            bones["Head"],
        ]
        for m in (torso, belly):
            W = compute_bone_weights(m, spine_chain, method="distance", power=4.0, max_influences=3, smooth_iters=2)
            root.skin(m, bones=spine_chain, weights=W, skin_method="dual_quaternion")
        _bind_rigid(root, chest_ruff, bones["Chest"])

        # 2. Fox Head, Muzzle, Cheek Fluff, Eyes, Nose, Ears
        head_bone = bones["Head"]
        cranium = _make_ellipsoid("Cranium", [0.0, -0.5, 145.0], [15.5, 14.8, 13.8], FUR_ORANGE, u_segs=28, v_segs=18)
        snout_top = _make_tube(
            "SnoutTop",
            points=[
                [0.0, -10.0, 144.5],
                [0.0, -17.0, 143.2],
                [0.0, -24.0, 141.8],
                [0.0, -28.0, 141.2],
            ],
            radii=[
                (9.2, 6.2),
                (6.8, 4.8),
                (4.4, 3.3),
                (2.4, 2.0),
            ],
            color=FUR_ORANGE,
            radial_segs=20,
            ref_normal=(0.0, 0.0, 1.0),
        )
        muzzle_cream = _make_tube(
            "MuzzleCream",
            points=[
                [0.0, -8.5, 139.2],
                [0.0, -15.5, 138.6],
                [0.0, -22.5, 138.6],
                [0.0, -26.8, 139.2],
            ],
            radii=[
                (11.5, 5.2),
                (7.6, 4.2),
                (4.8, 3.1),
                (2.2, 1.8),
            ],
            color=FUR_CREAM,
            radial_segs=20,
            ref_normal=(0.0, 0.0, 1.0),
        )
        nose = _make_ellipsoid(
            "FoxNose", [0.0, -29.2, 141.2], [2.8, 2.2, 2.1], NOSE_DARK, rot_deg=(12.0, 0.0, 0.0), u_segs=16, v_segs=12
        )

        head_parts: List[MeshObject] = [cranium, snout_top, muzzle_cream, nose]

        for side, s in (("L", 1.0), ("R", -1.0)):
            cheek_hi = _make_ellipsoid(
                f"CheekFluffUpper_{side}",
                [s * 14.8, -2.5, 141.2],
                [6.2, 4.6, 4.0],
                FUR_ORANGE,
                rot_deg=(0.0, s * -16.0, s * -22.0),
                u_segs=16,
                v_segs=12,
            )
            cheek_lo = _make_ellipsoid(
                f"CheekFluffLower_{side}",
                [s * 13.8, -4.5, 138.0],
                [6.0, 4.4, 3.6],
                FUR_CREAM,
                rot_deg=(0.0, s * -22.0, s * -18.0),
                u_segs=16,
                v_segs=12,
            )
            eye_w = _make_ellipsoid(
                f"EyeWhite_{side}",
                [s * 7.2, -12.2, 146.8],
                [3.4, 2.4, 3.8],
                EYE_WHITE,
                rot_deg=(0.0, s * -12.0, s * 22.0),
                u_segs=16,
                v_segs=12,
            )
            eye_i = _make_ellipsoid(
                f"EyeIris_{side}",
                [s * 7.6, -13.9, 146.9],
                [2.3, 1.3, 2.8],
                EYE_AMBER,
                rot_deg=(0.0, s * -12.0, s * 22.0),
                u_segs=16,
                v_segs=10,
            )
            eye_p = _make_ellipsoid(
                f"EyePupil_{side}",
                [s * 7.8, -14.8, 147.0],
                [1.1, 0.9, 1.9],
                EYE_PUPIL,
                rot_deg=(0.0, s * -12.0, s * 22.0),
                u_segs=14,
                v_segs=10,
            )
            brow = _make_ellipsoid(
                f"Brow_{side}",
                [s * 7.4, -12.8, 151.0],
                [3.6, 1.6, 1.1],
                FUR_ORANGE_DARK,
                rot_deg=(0.0, s * 10.0, s * 18.0),
                u_segs=14,
                v_segs=8,
            )
            head_parts.extend([cheek_hi, cheek_lo, eye_w, eye_i, eye_p, brow])

            ear_meshes = _make_fox_ear(int(s))
            ear_bone = bones[f"Ear_{side}"]
            for em in ear_meshes:
                _bind_rigid(root, em, ear_bone)
                meshes.append(em)

        for hp in head_parts:
            _bind_rigid(root, hp, head_bone)
            meshes.append(hp)

        # 3. Arms & Paws (L / R) with seamless deltoid shoulder caps
        for side, s in (("L", 1.0), ("R", -1.0)):
            shoulder_cap = _make_ellipsoid(
                f"ShoulderCap_{side}",
                [s * 16.5, 0.0, 117.0],
                [6.8, 6.8, 6.8],
                FUR_ORANGE,
                u_segs=18,
                v_segs=14,
            )
            uarm_mesh = _make_tube(
                f"UpperArmMesh_{side}",
                points=[
                    [s * 14.0, 0.0, 118.5],
                    [s * 20.5, 0.5, 112.5],
                    [s * 27.5, 1.1, 104.5],
                    [s * 34.5, 1.6, 95.8],
                ],
                radii=[
                    (6.6, 6.2),
                    (5.9, 5.6),
                    (5.1, 4.9),
                    (4.5, 4.4),
                ],
                color=FUR_ORANGE,
                radial_segs=18,
            )
            farm_mesh = _make_tube(
                f"ForearmMesh_{side}",
                points=[
                    [s * 32.5, 1.3, 98.2],
                    [s * 37.8, 0.1, 90.5],
                    [s * 42.2, -1.2, 84.0],
                    [s * 46.8, -2.7, 77.0],
                ],
                radii=[
                    (4.7, 4.6),
                    (4.5, 4.3),
                    (3.9, 3.7),
                    (3.4, 3.2),
                ],
                color=FUR_CHARCOAL,
                radial_segs=18,
            )

            arm_chain = [bones[f"Clavicle_{side}"], bones[f"UpperArm_{side}"], bones[f"Forearm_{side}"], bones[f"Hand_{side}"]]
            for am in (shoulder_cap, uarm_mesh, farm_mesh):
                W = compute_bone_weights(am, arm_chain, method="distance", power=4.5, max_influences=3, smooth_iters=2)
                root.skin(am, bones=arm_chain, weights=W, skin_method="dual_quaternion")
                meshes.append(am)

            hand_bone = bones[f"Hand_{side}"]
            palm = _make_ellipsoid(
                f"HandPalm_{side}",
                [s * 48.5, -3.2, 74.2],
                [4.0, 3.0, 4.6],
                FUR_CHARCOAL,
                rot_deg=(0.0, s * 32.0, 0.0),
                u_segs=16,
                v_segs=12,
            )
            thumb = _make_ellipsoid(
                f"HandThumb_{side}",
                [s * 47.0, -6.2, 73.5],
                [1.5, 2.6, 1.5],
                FUR_CHARCOAL,
                rot_deg=(20.0, s * 15.0, s * -20.0),
                u_segs=12,
                v_segs=8,
            )
            hand_parts = [palm, thumb]
            for f_idx, dy in enumerate((-2.0, 0.0, 2.0)):
                finger = _make_ellipsoid(
                    f"HandFinger{f_idx}_{side}",
                    [s * 51.8, -3.6 + dy, 69.5],
                    [1.35, 1.35, 3.2],
                    FUR_CHARCOAL,
                    rot_deg=(0.0, s * 28.0, 0.0),
                    u_segs=12,
                    v_segs=8,
                )
                hand_parts.append(finger)
            for hp in hand_parts:
                _bind_rigid(root, hp, hand_bone)
                meshes.append(hp)

        # 4. Legs & Paw Feet (L / R) with seamless hip & knee overlaps
        for side, s in (("L", 1.0), ("R", -1.0)):
            hip_cap = _make_ellipsoid(
                f"HipCap_{side}",
                [s * 10.2, 0.0, 74.0],
                [8.4, 8.6, 8.8],
                FUR_ORANGE,
                u_segs=18,
                v_segs=14,
            )
            thigh_mesh = _make_tube(
                f"ThighMesh_{side}",
                points=[
                    [s * 9.5, 0.0, 77.0],
                    [s * 11.4, -0.4, 64.0],
                    [s * 12.1, -1.3, 51.0],
                    [s * 12.2, -1.8, 38.5],
                ],
                radii=[
                    (8.4, 8.4),
                    (7.8, 8.2),
                    (6.4, 6.8),
                    (5.6, 5.7),
                ],
                color=FUR_ORANGE,
                radial_segs=20,
            )
            shin_mesh = _make_tube(
                f"ShinMesh_{side}",
                points=[
                    [s * 12.2, -1.8, 43.5],
                    [s * 12.2, -0.4, 31.0],
                    [s * 12.1, 1.2, 20.0],
                    [s * 12.0, 2.0, 9.5],
                ],
                radii=[
                    (5.7, 5.8),
                    (5.2, 5.4),
                    (4.2, 4.4),
                    (3.9, 4.1),
                ],
                color=FUR_CHARCOAL,
                radial_segs=20,
            )
            leg_chain = [bones["Pelvis"], bones[f"Thigh_{side}"], bones[f"Shin_{side}"], bones[f"Foot_{side}"]]
            for lm in (hip_cap, thigh_mesh, shin_mesh):
                W = compute_bone_weights(lm, leg_chain, method="distance", power=4.5, max_influences=3, smooth_iters=2)
                root.skin(lm, bones=leg_chain, weights=W, skin_method="dual_quaternion")
                meshes.append(lm)

            foot_bone = bones[f"Foot_{side}"]
            foot_body = _make_tube(
                f"FootBody_{side}",
                points=[
                    [s * 12.0, 4.0, 6.5],
                    [s * 12.0, -2.5, 4.6],
                    [s * 12.0, -9.5, 4.2],
                    [s * 12.0, -13.5, 3.6],
                ],
                radii=[
                    (4.8, 4.5),
                    (5.4, 4.6),
                    (5.6, 4.2),
                    (4.5, 3.4),
                ],
                color=FUR_CHARCOAL,
                radial_segs=18,
                ref_normal=(0.0, 0.0, 1.0),
            )
            foot_parts = [foot_body]
            for t_idx, dx in enumerate((-3.2, 0.0, 3.2)):
                toe_pad = _make_ellipsoid(
                    f"FootToe{t_idx}_{side}",
                    [s * 12.0 + dx, -14.8, 2.9],
                    [2.1, 3.2, 2.8],
                    FUR_CHARCOAL,
                    u_segs=12,
                    v_segs=10,
                )
                foot_parts.append(toe_pad)
            for fp in foot_parts:
                _bind_rigid(root, fp, foot_bone)
                meshes.append(fp)

        # 5. Smooth Lush Fox Tail (Orange body + Cream tip)
        tail_body = _make_tube(
            "FoxTailBody",
            points=[
                [0.0, 4.5, 74.5],
                [0.0, 10.5, 72.2],
                [0.0, 17.0, 69.5],
                [0.0, 24.0, 67.8],
                [0.0, 31.0, 68.2],
                [0.0, 38.0, 70.8],
                [0.0, 44.0, 75.5],
                [0.0, 48.0, 80.2],
            ],
            radii=[
                (5.4, 5.4),
                (7.2, 7.6),
                (9.6, 10.0),
                (11.6, 12.2),
                (12.8, 13.2),
                (12.6, 12.8),
                (11.2, 11.4),
                (9.4, 9.6),
            ],
            color=FUR_ORANGE,
            radial_segs=24,
            ref_normal=(0.0, 0.0, 1.0),
        )
        tail_tip = _make_tube(
            "FoxTailTip",
            points=[
                [0.0, 46.2, 78.0],
                [0.0, 50.2, 83.2],
                [0.0, 53.6, 88.8],
                [0.0, 56.2, 94.2],
                [0.0, 58.0, 98.5],
            ],
            radii=[
                (10.0, 10.2),
                (8.6, 8.8),
                (6.2, 6.4),
                (3.4, 3.6),
                (0.9, 0.9),
            ],
            color=FUR_CREAM,
            radial_segs=22,
            ref_normal=(0.0, 0.0, 1.0),
        )
        tail_chain = [bones["Pelvis"], bones["Tail_01"], bones["Tail_02"], bones["Tail_03"], bones["Tail_04"]]
        for tm in (tail_body, tail_tip):
            W = compute_bone_weights(tm, tail_chain, method="distance", power=4.0, max_influences=3, smooth_iters=2)
            root.skin(tm, bones=tail_chain, weights=W, skin_method="dual_quaternion")
            meshes.append(tm)

        if self.merge_single_mesh:
            for m in meshes:
                m.skin_binding = None
            merged = SDFGroup(name="BipedalFoxMesh", objects=meshes, op="union")
            all_bones = list(bones.values())
            w_all = compute_bone_weights(
                merged,
                all_bones,
                method="distance",
                power=4.0,
                max_influences=4,
                smooth_iters=2,
            )
            root.skin(merged, bones=all_bones, weights=w_all, skin_method="dual_quaternion")
            self.model = ObjectGroup(name="BipedalFoxRig", objects=[root, merged])
        else:
            self.model = ObjectGroup(name="BipedalFoxRig", objects=[root, *meshes])
        self._merged_built = bool(self.merge_single_mesh)
        self._apply_current_pose()

    def _apply_current_pose(self) -> None:
        if self._root_bone is None:
            return
        self._root_bone.reset_pose()
        b = self._bones

        for bone in b.values():
            bone.show_gizmo = bool(self.show_skeleton)

        presets: Dict[str, Dict[str, Tuple[float, float, float]]] = {
            "Rest A-Pose": {},
            "Hero Stance": {
                "Spine_Upper": (-6.0, 0.0, 0.0),
                "Chest": (-4.0, 0.0, 6.0),
                "Head": (4.0, 0.0, -8.0),
                "UpperArm_L": (12.0, -18.0, 10.0),
                "Forearm_L": (32.0, 0.0, 0.0),
                "UpperArm_R": (8.0, 16.0, -8.0),
                "Forearm_R": (25.0, 0.0, 0.0),
                "Thigh_L": (-10.0, -6.0, 0.0),
                "Shin_L": (12.0, 0.0, 0.0),
                "Thigh_R": (8.0, 6.0, 0.0),
                "Shin_R": (10.0, 0.0, 0.0),
            },
            "Wave Hello": {
                "Spine_Upper": (0.0, -6.0, 0.0),
                "Head": (-4.0, 8.0, -10.0),
                "Clavicle_L": (0.0, 0.0, 15.0),
                "UpperArm_L": (25.0, -85.0, 20.0),
                "Forearm_L": (65.0, 0.0, 0.0),
                "Hand_L": (10.0, 0.0, 0.0),
                "UpperArm_R": (8.0, 12.0, 0.0),
                "Forearm_R": (22.0, 0.0, 0.0),
            },
            "Walking Stride": {
                "Spine_Lower": (4.0, 0.0, -6.0),
                "Chest": (4.0, 0.0, 10.0),
                "Thigh_L": (-24.0, 0.0, 0.0),
                "Shin_L": (18.0, 0.0, 0.0),
                "Foot_L": (-10.0, 0.0, 0.0),
                "Thigh_R": (20.0, 0.0, 0.0),
                "Shin_R": (22.0, 0.0, 0.0),
                "UpperArm_L": (-18.0, 0.0, 0.0),
                "Forearm_L": (25.0, 0.0, 0.0),
                "UpperArm_R": (22.0, 0.0, 0.0),
                "Forearm_R": (35.0, 0.0, 0.0),
            },
            "Alert": {
                "Spine_Upper": (10.0, 0.0, 0.0),
                "Neck": (-8.0, 0.0, 0.0),
                "Head": (-6.0, 0.0, 12.0),
                "Ear_L": (14.0, 0.0, 0.0),
                "Ear_R": (14.0, 0.0, 0.0),
                "Tail_01": (12.0, 0.0, 0.0),
                "Tail_02": (12.0, 0.0, 0.0),
            },
        }

        for bone_name, (rx, ry, rz) in presets.get(self.pose, {}).items():
            if bone_name in b:
                b[bone_name].set_pose_offset(rx, ry, rz)

        if abs(self.head_turn) > 1e-3 and "Head" in b:
            cur = presets.get(self.pose, {}).get("Head", (0.0, 0.0, 0.0))
            b["Head"].set_pose_offset(cur[0], cur[1], cur[2] + float(self.head_turn))

        if abs(self.ear_perk) > 1e-3:
            for ename in ("Ear_L", "Ear_R"):
                if ename in b:
                    cur = presets.get(self.pose, {}).get(ename, (0.0, 0.0, 0.0))
                    b[ename].set_pose_offset(cur[0] + float(self.ear_perk), cur[1], cur[2])

        if abs(self.tail_wag) > 1e-3:
            for idx, tname in enumerate(("Tail_01", "Tail_02", "Tail_03", "Tail_04")):
                if tname in b:
                    cur = presets.get(self.pose, {}).get(tname, (0.0, 0.0, 0.0))
                    b[tname].set_pose_offset(cur[0], cur[1] + float(self.tail_wag) * (0.35 + 0.15 * idx), cur[2])

    def construct_model(self) -> ObjectGroup:
        if bool(self.merge_single_mesh) != self._merged_built:
            self._build_character()
        else:
            self._apply_current_pose()
        return self.model
