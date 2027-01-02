"""
Auto-Rig Creature Showcase Scene.

Interactive testbed for the Collaborative Guide-Pin Auto-Rigging pipeline featuring
unrigged, partially rigged, and fully rigged characters across multiple anatomies:
  1. Stylized Humanoid (Bipedal)
  2. Four-Armed Biped (Multi-limb Hybrid — ideal for Copy/Paste/Mirror Branch)
  3. Quadruped Fox (4-legged Animal + Tail + Ears)
  4. Arachnid Spider (8-legged Non-Humanoid)
  5. Winged Chimera (Quadruped + Wings + Serpent Tail + Twin Heads)
  6. Dragon Wyvern (Bipedal Winged Reptile + Long Tail)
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

# Color palettes (RGBA 0-255)
COL_HUMAN_SKIN = (214, 178, 152, 255)
COL_HUMAN_SUIT = (68, 118, 178, 255)
COL_HUMAN_DARK = (48, 56, 68, 255)

COL_HYBRID_ARMOR = (92, 138, 168, 255)
COL_HYBRID_ACCENT = (220, 162, 56, 255)

COL_FOX_ORANGE = (224, 108, 42, 255)
COL_FOX_CREAM = (248, 240, 224, 255)
COL_FOX_DARK = (46, 38, 36, 255)

COL_SPIDER_BODY = (52, 46, 62, 255)
COL_SPIDER_ABDOMEN = (74, 52, 86, 255)
COL_SPIDER_STRIPE = (222, 72, 68, 255)
COL_SPIDER_LEG = (64, 58, 74, 255)

COL_CHIMERA_LION = (206, 154, 72, 255)
COL_CHIMERA_MANE = (146, 86, 34, 255)
COL_CHIMERA_WING = (232, 226, 214, 255)
COL_CHIMERA_SERPENT = (72, 152, 92, 255)
COL_CHIMERA_HORN = (62, 54, 48, 255)

COL_WYVERN_SCALE = (164, 54, 54, 255)
COL_WYVERN_BELLY = (218, 184, 128, 255)
COL_WYVERN_WING = (118, 38, 46, 255)


def _make_ellipsoid(
    name: str,
    center: Sequence[float],
    radii: Sequence[float],
    color: Tuple[int, int, int, int],
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_segs: int = 20,
    v_segs: int = 14,
) -> MeshObject:
    """Create a smooth watertight ellipsoid mesh in world space."""
    rx, ry, rz = [float(v) for v in radii]
    tf = Transform(position=center, rotation=rot_deg)

    verts: List[List[float]] = [[0.0, 0.0, rz]]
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
        faces.append([0, 1 + iu, 1 + (iu + 1) % u_segs])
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
        faces.append([bot_idx, last_ring + (iu + 1) % u_segs, last_ring + iu])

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
    radial_segs: int = 16,
    ref_normal: Sequence[float] = (0.0, -1.0, 0.0),
) -> MeshObject:
    """Create a smooth watertight lofted elliptical tube along a 3D polyline."""
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    for i in range(1, n_pts - 1):
        tangents[i] = pts[i + 1] - pts[i - 1]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)

    ref = np.asarray(ref_normal, dtype=np.float64)
    v0 = ref - np.dot(ref, tangents[0]) * tangents[0]
    if np.linalg.norm(v0) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v0 = alt - np.dot(alt, tangents[0]) * tangents[0]
    v0 /= np.linalg.norm(v0)
    u0 = np.cross(v0, tangents[0])
    u0 /= np.linalg.norm(u0)

    u_axes, v_axes = [u0], [v0]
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

    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segs, endpoint=False)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    verts: List[np.ndarray] = []
    for i in range(n_pts):
        ru, rv = float(radii[i][0]), float(radii[i][1])
        for j in range(radial_segs):
            verts.append(pts[i] + (ru * cos_t[j]) * u_axes[i] + (rv * sin_t[j]) * v_axes[i])

    faces: List[List[int]] = []
    for i in range(n_pts - 1):
        r0, r1 = i * radial_segs, (i + 1) * radial_segs
        for j in range(radial_segs):
            nxt = (j + 1) % radial_segs
            faces.append([r0 + j, r0 + nxt, r1 + nxt])
            faces.append([r0 + j, r1 + nxt, r1 + j])

    si = len(verts)
    verts.append(pts[0].copy())
    for j in range(radial_segs):
        faces.append([si, (j + 1) % radial_segs, j])

    ei = len(verts)
    verts.append(pts[-1].copy())
    lr = (n_pts - 1) * radial_segs
    for j in range(radial_segs):
        faces.append([ei, lr + j, lr + (j + 1) % radial_segs])

    return MeshObject(
        name=name,
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        color=color,
    )


def _skin_meshes_to_root(root: Bone, meshes: Sequence[MeshObject]) -> None:
    """Bind all meshes smoothly to the skeleton rooted at ``root``."""
    bone_list = root.skeleton_bones
    for m in meshes:
        if len(m.vertices) == 0:
            continue
        W = compute_bone_weights(
            m,
            bone_list,
            method="distance",
            power=4.0,
            max_influences=3,
            isolate_sides=True,
            smooth_iters=1,
        )
        root.skin(m, bones=bone_list, weights=W, skin_method="dual_quaternion")


# ---------------- 1. Stylized Humanoid (Bipedal) ----------------


def _build_humanoid(rig_state: str, *, four_armed: bool = False) -> ObjectGroup:
    suit_col = COL_HYBRID_ARMOR if four_armed else COL_HUMAN_SUIT
    accent_col = COL_HYBRID_ACCENT if four_armed else COL_HUMAN_SKIN
    meshes: List[MeshObject] = []

    # Torso & Neck
    meshes.append(
        _make_tube(
            "Torso",
            [[0, 0, 74], [0, 0, 86], [0, 0, 102], [0, 0, 118], [0, 0, 132], [0, 0, 138], [0, 0, 146]],
            [(14, 10), (16, 11), (13, 10), (18, 12), (19, 12), (7.5, 7.5), (6.5, 6.5)],
            suit_col,
        )
    )
    # Head
    meshes.append(_make_ellipsoid("Head", [0, 0, 156], [11.5, 12.5, 13.5], accent_col))
    meshes.append(_make_ellipsoid("Nose", [0, -12.5, 154], [2.0, 2.5, 2.2], accent_col))

    # Upper Arms (and Lower Arms for Four-Armed Hybrid, with clean separation & wrist overlap)
    if four_armed:
        arm_rows = [
            ("Upper", 130.0, 120.0, 108.0, 104.0, 36.0, 52.0, 56.0),
            ("Lower", 108.0, 92.0, 76.0, 72.0, 34.0, 48.0, 52.0),
        ]
    else:
        arm_rows = [
            ("Upper", 129.0, 108.0, 88.0, 82.0, 34.0, 48.0, 52.0),
        ]

    for row_lbl, z_sh, z_el, z_wr, z_ha, x_el, x_wr, x_ha in arm_rows:
        for side, s in (("L", 1.0), ("R", -1.0)):
            meshes.append(_make_ellipsoid(f"Shoulder_{row_lbl}_{side}", [s * 18.5, 0, z_sh], [6.5, 6.5, 6.5], suit_col))
            meshes.append(
                _make_tube(
                    f"Arm_{row_lbl}_{side}",
                    [[s * 17, 0, z_sh], [s * x_el, 1, z_el], [s * x_wr, -2, z_wr]],
                    [(5.8, 5.6), (4.6, 4.6), (3.6, 3.4)],
                    suit_col if row_lbl == "Upper" else COL_HUMAN_DARK,
                )
            )
            meshes.append(_make_ellipsoid(f"Hand_{row_lbl}_{side}", [s * x_ha, -2.5, z_ha], [4.8, 3.4, 4.8], accent_col, rot_deg=(0, s * 25, 0)))

    # Legs & Feet
    for side, s in (("L", 1.0), ("R", -1.0)):
        meshes.append(
            _make_tube(
                f"Leg_{side}",
                [[s * 10.5, 0, 78], [s * 11, -1, 44], [s * 11, 1, 10]],
                [(8.5, 8.5), (5.8, 5.8), (4.2, 4.2)],
                COL_HUMAN_DARK,
            )
        )
        meshes.append(
            _make_tube(
                f"Foot_{side}",
                [[s * 11, 3, 5.5], [s * 11, -12, 4.0]],
                [(4.8, 4.5), (4.5, 3.2)],
                COL_HUMAN_DARK,
                ref_normal=(0, 0, 1),
            )
        )

    objects: List[MeshObject] = list(meshes)
    if rig_state != "Unrigged":
        pelvis = Bone.from_points("Pelvis", [0, 0, 78], [0, 0, 94], radius=3.5, bend_direction=[0, -1, 0])
        spine = pelvis.add_child_bone_world("Spine", [0, 0, 94], [0, 0, 114], radius=3.2, bend_direction=[0, -1, 0])
        chest = spine.add_child_bone_world("Chest", [0, 0, 114], [0, 0, 134], radius=3.0, bend_direction=[0, -1, 0])
        neck = chest.add_child_bone_world("Neck", [0, 0, 134], [0, 0, 144], radius=2.2, bend_direction=[0, -1, 0])
        neck.add_child_bone_world("Head", [0, 0, 144], [0, 0, 168], radius=3.0, bend_direction=[0, -1, 0])

        # Partially Rigged: only Spine/Head + Left upper arm & Left leg (missing Right side & lower arms)
        sides = (("L", 1.0),) if rig_state == "Partially Rigged" else (("L", 1.0), ("R", -1.0))
        for side, s in sides:
            if four_armed:
                clav = chest.add_child_bone_world(f"Clavicle_{side}", [s * 4, 0, 130], [s * 18.5, 0, 130], radius=2.0, bend_direction=[0, -1, 0])
                ua = clav.add_child_bone_world(f"UpperArm_{side}", [s * 18.5, 0, 130], [s * 36, 1, 120], radius=2.2, bend_direction=[0, -1, 0])
                fa = ua.add_child_bone_world(f"Forearm_{side}", [s * 36, 1, 120], [s * 52, -2, 108], radius=1.9, bend_direction=[0, -1, 0])
                fa.add_child_bone_world(f"Hand_{side}", [s * 52, -2, 108], [s * 57, -2.5, 103], radius=1.6, bend_direction=[0, -1, 0])
            else:
                clav = chest.add_child_bone_world(f"Clavicle_{side}", [s * 4, 0, 129], [s * 18.5, 0, 129], radius=2.0, bend_direction=[0, -1, 0])
                ua = clav.add_child_bone_world(f"UpperArm_{side}", [s * 18.5, 0, 129], [s * 34, 1, 108], radius=2.2, bend_direction=[0, -1, 0])
                fa = ua.add_child_bone_world(f"Forearm_{side}", [s * 34, 1, 108], [s * 48, -2, 88], radius=1.9, bend_direction=[0, -1, 0])
                fa.add_child_bone_world(f"Hand_{side}", [s * 48, -2, 88], [s * 53, -2.5, 81], radius=1.6, bend_direction=[0, -1, 0])

            if four_armed and rig_state == "Fully Rigged":
                l_clav = spine.add_child_bone_world(f"LowerClavicle_{side}", [s * 4, 0, 108], [s * 18.5, 0, 108], radius=1.8, bend_direction=[0, -1, 0])
                l_ua = l_clav.add_child_bone_world(f"LowerUpperArm_{side}", [s * 18.5, 0, 108], [s * 34, 1, 92], radius=2.0, bend_direction=[0, -1, 0])
                l_fa = l_ua.add_child_bone_world(f"LowerForearm_{side}", [s * 34, 1, 92], [s * 48, -2, 76], radius=1.7, bend_direction=[0, -1, 0])
                l_fa.add_child_bone_world(f"LowerHand_{side}", [s * 48, -2, 76], [s * 53, -2.5, 71], radius=1.4, bend_direction=[0, -1, 0])

            th = pelvis.add_child_bone_world(f"Thigh_{side}", [s * 10.5, 0, 78], [s * 11, -1, 44], radius=2.6, bend_axis=[1, 0, 0])
            sh = th.add_child_bone_world(f"Shin_{side}", [s * 11, -1, 44], [s * 11, 1, 10], radius=2.1, bend_axis=[1, 0, 0])
            sh.add_child_bone_world(f"Foot_{side}", [s * 11, 1, 10], [s * 11, -12, 4], radius=1.8, bend_axis=[1, 0, 0])

        _skin_meshes_to_root(pelvis, meshes)
        objects = [pelvis, *meshes]

    title = "FourArmedBiped" if four_armed else "StylizedHumanoid"
    return ObjectGroup(name=title, objects=objects)


# ---------------- 2. Quadruped Fox (Animal) ----------------


def _build_quadruped_fox(rig_state: str) -> ObjectGroup:
    meshes: List[MeshObject] = []

    # Horizontal Spine Body (-Y front, +Y back)
    meshes.append(
        _make_tube(
            "FoxBody",
            [[0, 26, 36], [0, 10, 38], [0, -10, 39], [0, -24, 42], [0, -32, 50]],
            [(11, 11), (13, 12), (12, 11.5), (13.5, 13), (8.5, 8.5)],
            COL_FOX_ORANGE,
            ref_normal=(0, 0, 1),
        )
    )
    # Head, Snout, Ears
    meshes.append(_make_ellipsoid("FoxHead", [0, -38, 56], [10.5, 11.5, 9.5], COL_FOX_ORANGE))
    meshes.append(_make_tube("FoxSnout", [[0, -44, 54], [0, -58, 52]], [(6.2, 5.0), (2.4, 2.2)], COL_FOX_CREAM, ref_normal=(0, 0, 1)))
    meshes.append(_make_ellipsoid("FoxNose", [0, -59, 52.5], [2.2, 1.8, 1.8], COL_FOX_DARK))
    for side, s in (("L", 1.0), ("R", -1.0)):
        meshes.append(_make_tube(f"Ear_{side}", [[s * 6.5, -36, 63], [s * 11, -37, 78]], [(4.0, 3.0), (0.8, 0.8)], COL_FOX_DARK))

    # 4 Legs (Front & Hind)
    for leg_lbl, y_top, y_mid, y_paw in (("Front", -19.0, -18.0, -21.0), ("Hind", 20.0, 24.0, 19.0)):
        for side, s in (("L", 1.0), ("R", -1.0)):
            meshes.append(
                _make_tube(
                    f"{leg_lbl}Leg_{side}",
                    [[s * 9.5, y_top, 36], [s * 9.5, y_mid, 20], [s * 9.5, y_paw, 4]],
                    [(5.2, 5.5), (3.8, 4.0), (3.0, 3.2)],
                    COL_FOX_DARK,
                )
            )
            meshes.append(_make_ellipsoid(f"{leg_lbl}Paw_{side}", [s * 9.5, y_paw - 3.5, 3.2], [3.5, 5.2, 3.2], COL_FOX_DARK))

    # Bushy Tail
    meshes.append(
        _make_tube(
            "TailBody",
            [[0, 26, 37], [0, 42, 34], [0, 58, 39]],
            [(5.5, 5.5), (10.5, 10.5), (8.0, 8.0)],
            COL_FOX_ORANGE,
            ref_normal=(0, 0, 1),
        )
    )
    meshes.append(
        _make_tube(
            "TailTip",
            [[0, 56, 38], [0, 72, 46]],
            [(8.5, 8.5), (1.2, 1.2)],
            COL_FOX_CREAM,
            ref_normal=(0, 0, 1),
        )
    )

    objects: List[MeshObject] = list(meshes)
    if rig_state != "Unrigged":
        pelvis = Bone.from_points("Pelvis", [0, 22, 36], [0, 4, 38], radius=3.0)
        spine = pelvis.add_child_bone_world("Spine", [0, 4, 38], [0, -16, 40], radius=2.8)
        chest = spine.add_child_bone_world("Chest", [0, -16, 40], [0, -26, 44], radius=2.8)
        neck = chest.add_child_bone_world("Neck", [0, -26, 44], [0, -35, 54], radius=2.2)
        head = neck.add_child_bone_world("Head", [0, -35, 54], [0, -56, 52], radius=2.4)

        if rig_state == "Fully Rigged":
            for side, s in (("L", 1.0), ("R", -1.0)):
                head.add_child_bone_world(f"Ear_{side}", [s * 6.5, -36, 63], [s * 11, -37, 78], radius=1.2)
            t1 = pelvis.add_child_bone_world("Tail_01", [0, 26, 37], [0, 44, 34], radius=2.2)
            t2 = t1.add_child_bone_world("Tail_02", [0, 44, 34], [0, 59, 40], radius=2.0)
            t2.add_child_bone_world("Tail_03", [0, 59, 40], [0, 72, 46], radius=1.6)

        sides = (("L", 1.0),) if rig_state == "Partially Rigged" else (("L", 1.0), ("R", -1.0))
        for side, s in sides:
            fu = chest.add_child_bone_world(f"FrontUpper_{side}", [s * 9.5, -19, 36], [s * 9.5, -18, 20], radius=1.8)
            fl = fu.add_child_bone_world(f"FrontLower_{side}", [s * 9.5, -18, 20], [s * 9.5, -21, 4], radius=1.5)
            fl.add_child_bone_world(f"FrontPaw_{side}", [s * 9.5, -21, 4], [s * 9.5, -26, 3], radius=1.2)
            hu = pelvis.add_child_bone_world(f"HindUpper_{side}", [s * 9.5, 20, 36], [s * 9.5, 24, 20], radius=1.8)
            hl = hu.add_child_bone_world(f"HindLower_{side}", [s * 9.5, 24, 20], [s * 9.5, 19, 4], radius=1.5)
            hl.add_child_bone_world(f"HindPaw_{side}", [s * 9.5, 19, 4], [s * 9.5, 14, 3], radius=1.2)

        _skin_meshes_to_root(pelvis, meshes)
        objects = [pelvis, *meshes]

    return ObjectGroup(name="QuadrupedFox", objects=objects)


# ---------------- 3. Arachnid Spider (8-Legged Non-Humanoid) ----------------


def _build_spider(rig_state: str) -> ObjectGroup:
    meshes: List[MeshObject] = []

    meshes.append(_make_ellipsoid("Cephalothorax", [0, -10, 24], [14, 16, 10], COL_SPIDER_BODY))
    meshes.append(_make_ellipsoid("Abdomen", [0, 22, 29], [20, 24, 17], COL_SPIDER_ABDOMEN))
    meshes.append(_make_ellipsoid("AbdomenMark", [0, 24, 43], [6, 10, 3.5], COL_SPIDER_STRIPE))

    # Fangs / Pedipalps
    for side, s in (("L", 1.0), ("R", -1.0)):
        meshes.append(_make_tube(f"Fang_{side}", [[s * 6, -23, 21], [s * 8, -32, 16], [s * 6, -34, 10]], [(3.0, 3.0), (2.2, 2.2), (1.0, 1.0)], COL_SPIDER_STRIPE))

    # 8 Segmented Legs (4 pairs L/R)
    leg_angles_deg = (-48.0, -16.0, 16.0, 48.0)
    leg_joints: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, ang_deg in enumerate(leg_angles_deg, start=1):
        ang = math.radians(ang_deg)
        for side, s in (("L", 1.0), ("R", -1.0)):
            dx = s * math.cos(ang)
            dy = math.sin(ang)
            p0 = np.array([s * 11.0, -10.0 + dy * 10.0, 24.0])
            p1 = p0 + np.array([dx * 24.0, dy * 22.0, 18.0])
            p2 = p1 + np.array([dx * 22.0, dy * 20.0, -14.0])
            p3 = np.array([p2[0] + dx * 12.0, p2[1] + dy * 10.0, 1.5])
            meshes.append(_make_tube(f"Leg{idx}_{side}", [p0, p1, p2, p3], [(3.2, 3.2), (2.6, 2.6), (2.0, 2.0), (1.0, 1.0)], COL_SPIDER_LEG))
            leg_joints.append((idx, side, p0, p1, p2, p3))

    objects: List[MeshObject] = list(meshes)
    if rig_state != "Unrigged":
        ceph = Bone.from_points("Cephalothorax", [0, -14, 24], [0, 2, 24], radius=3.5)
        ceph.add_child_bone_world("Abdomen", [0, 2, 24], [0, 42, 30], radius=4.0)

        for idx, side, p0, p1, p2, p3 in leg_joints:
            # Partially Rigged: only front 2 left legs (test Copy Branch + Paste Mirrored + Mirror!)
            if rig_state == "Partially Rigged" and not (side == "L" and idx <= 2):
                continue
            b1 = ceph.add_child_bone_world(f"Leg{idx}_Femur_{side}", p0, p1, radius=1.5)
            b2 = b1.add_child_bone_world(f"Leg{idx}_Tibia_{side}", p1, p2, radius=1.3)
            b2.add_child_bone_world(f"Leg{idx}_Tarsus_{side}", p2, p3, radius=1.0)

        if rig_state == "Fully Rigged":
            for side, s in (("L", 1.0), ("R", -1.0)):
                ceph.add_child_bone_world(f"Fang_{side}", [s * 6, -23, 21], [s * 6, -34, 10], radius=1.2)

        _skin_meshes_to_root(ceph, meshes)
        objects = [ceph, *meshes]

    return ObjectGroup(name="ArachnidSpider", objects=objects)


# ---------------- 4. Winged Chimera (Lion + Goat Head + Wings + Serpent Tail) ----------------


def _build_chimera(rig_state: str) -> ObjectGroup:
    meshes: List[MeshObject] = []

    # Muscular Feline Body
    meshes.append(
        _make_tube(
            "ChimeraBody",
            [[0, 32, 46], [0, 10, 48], [0, -14, 50], [0, -30, 54]],
            [(14, 14), (16, 15), (18, 17), (16, 15)],
            COL_CHIMERA_LION,
            ref_normal=(0, 0, 1),
        )
    )
    # Primary Lion Head + Mane
    meshes.append(_make_tube("LionNeck", [[0, -28, 54], [0, -40, 68]], [(11, 11), (9, 9)], COL_CHIMERA_MANE))
    meshes.append(_make_ellipsoid("LionHead", [0, -48, 72], [13, 14, 12], COL_CHIMERA_LION))
    meshes.append(_make_ellipsoid("LionMane", [0, -42, 70], [16, 12, 16], COL_CHIMERA_MANE))

    # Secondary Horned Goat Head rising from mid-back
    meshes.append(_make_tube("GoatNeck", [[0, -6, 62], [0, -12, 82]], [(6.5, 6.5), (5.5, 5.5)], COL_CHIMERA_WING))
    meshes.append(_make_ellipsoid("GoatHead", [0, -16, 86], [7.5, 10.5, 7.0], COL_CHIMERA_WING))
    for side, s in (("L", 1.0), ("R", -1.0)):
        meshes.append(_make_tube(f"GoatHorn_{side}", [[s * 4, -14, 92], [s * 9, -6, 104]], [(2.0, 2.0), (0.6, 0.6)], COL_CHIMERA_HORN))

    # 4 Legs
    for leg_lbl, y_top, y_paw in (("Front", -22.0, -25.0), ("Hind", 26.0, 24.0)):
        for side, s in (("L", 1.0), ("R", -1.0)):
            meshes.append(_make_tube(f"{leg_lbl}Leg_{side}", [[s * 13, y_top, 46], [s * 13, y_top + 2, 24], [s * 13, y_paw, 4]], [(6.8, 7.0), (5.0, 5.2), (4.2, 4.4)], COL_CHIMERA_LION))

    # Large Wings (L/R)
    for side, s in (("L", 1.0), ("R", -1.0)):
        meshes.append(
            _make_tube(
                f"Wing_{side}",
                [[s * 14, -14, 58], [s * 42, -6, 84], [s * 76, 6, 94]],
                [(4.5, 10.0), (4.0, 14.0), (2.2, 8.0)],
                COL_CHIMERA_WING,
                ref_normal=(0, 1, 0),
            )
        )

    # Serpent Tail
    meshes.append(
        _make_tube(
            "SerpentTail",
            [[0, 32, 48], [0, 52, 46], [0, 70, 58], [0, 78, 76]],
            [(5.5, 5.5), (5.0, 5.0), (4.5, 4.5), (3.8, 3.8)],
            COL_CHIMERA_SERPENT,
            ref_normal=(0, 0, 1),
        )
    )
    meshes.append(_make_ellipsoid("SerpentHead", [0, 78, 81], [5.5, 7.5, 4.5], COL_CHIMERA_SERPENT))

    objects: List[MeshObject] = list(meshes)
    if rig_state != "Unrigged":
        pelvis = Bone.from_points("Pelvis", [0, 28, 46], [0, 4, 48], radius=3.5)
        spine = pelvis.add_child_bone_world("Spine", [0, 4, 48], [0, -18, 51], radius=3.5)
        chest = spine.add_child_bone_world("Chest", [0, -18, 51], [0, -30, 55], radius=3.5)
        l_neck = chest.add_child_bone_world("LionNeck", [0, -30, 55], [0, -40, 68], radius=2.6)
        l_neck.add_child_bone_world("LionHead", [0, -40, 68], [0, -58, 72], radius=3.0)

        if rig_state == "Fully Rigged":
            g_neck = spine.add_child_bone_world("GoatNeck", [0, -6, 62], [0, -12, 82], radius=2.0)
            g_neck.add_child_bone_world("GoatHead", [0, -12, 82], [0, -24, 86], radius=2.2)

            s1 = pelvis.add_child_bone_world("SerpentTail_01", [0, 32, 48], [0, 54, 46], radius=2.0)
            s2 = s1.add_child_bone_world("SerpentTail_02", [0, 54, 46], [0, 72, 60], radius=1.8)
            s2.add_child_bone_world("SerpentHead", [0, 72, 60], [0, 78, 82], radius=2.0)

            for side, s in (("L", 1.0), ("R", -1.0)):
                w1 = chest.add_child_bone_world(f"WingRoot_{side}", [s * 14, -14, 58], [s * 42, -6, 84], radius=2.2)
                w1.add_child_bone_world(f"WingTip_{side}", [s * 42, -6, 84], [s * 76, 6, 94], radius=1.8)

        sides = (("L", 1.0),) if rig_state == "Partially Rigged" else (("L", 1.0), ("R", -1.0))
        for side, s in sides:
            fu = chest.add_child_bone_world(f"FrontUpper_{side}", [s * 13, -22, 46], [s * 13, -20, 24], radius=2.0)
            fu.add_child_bone_world(f"FrontLower_{side}", [s * 13, -20, 24], [s * 13, -25, 4], radius=1.7)
            hu = pelvis.add_child_bone_world(f"HindUpper_{side}", [s * 13, 26, 46], [s * 13, 28, 24], radius=2.0)
            hu.add_child_bone_world(f"HindLower_{side}", [s * 13, 28, 24], [s * 13, 24, 4], radius=1.7)

        _skin_meshes_to_root(pelvis, meshes)
        objects = [pelvis, *meshes]

    return ObjectGroup(name="WingedChimera", objects=objects)


# ---------------- 5. Dragon Wyvern (Bipedal Winged Reptile) ----------------


def _build_wyvern(rig_state: str) -> ObjectGroup:
    meshes: List[MeshObject] = []

    meshes.append(
        _make_tube(
            "WyvernBody",
            [[0, 12, 56], [0, 0, 74], [0, -12, 96], [0, -22, 118], [0, -34, 134]],
            [(13, 13), (17, 15), (15, 14), (8.5, 8.5), (7.0, 7.0)],
            COL_WYVERN_SCALE,
        )
    )
    meshes.append(_make_ellipsoid("WyvernHead", [0, -44, 138], [10, 16, 8.5], COL_WYVERN_SCALE))
    for side, s in (("L", 1.0), ("R", -1.0)):
        meshes.append(_make_tube(f"Horn_{side}", [[s * 6, -38, 144], [s * 12, -26, 156]], [(2.5, 2.5), (0.6, 0.6)], COL_WYVERN_BELLY))
        # Large Wyvern Wing-Arms
        meshes.append(
            _make_tube(
                f"WingArm_{side}",
                [[s * 15, -10, 96], [s * 44, -4, 118], [s * 82, 8, 126]],
                [(5.0, 11.0), (4.2, 16.0), (2.2, 10.0)],
                COL_WYVERN_WING,
                ref_normal=(0, 1, 0),
            )
        )
        # Bipedal Hind Legs
        meshes.append(
            _make_tube(
                f"WyvernLeg_{side}",
                [[s * 13, 6, 62], [s * 14, -4, 34], [s * 14, 4, 8]],
                [(8.5, 9.0), (5.5, 6.0), (4.0, 4.2)],
                COL_WYVERN_SCALE,
            )
        )
        meshes.append(_make_ellipsoid(f"WyvernFoot_{side}", [s * 14, -4, 3.5], [6.5, 11.0, 3.5], COL_WYVERN_BELLY))

    # Long Sweeping Tail
    meshes.append(
        _make_tube(
            "WyvernTail",
            [[0, 12, 56], [0, 34, 44], [0, 62, 34], [0, 92, 30]],
            [(10.5, 10.5), (7.5, 7.5), (4.5, 4.5), (1.4, 1.4)],
            COL_WYVERN_SCALE,
            ref_normal=(0, 0, 1),
        )
    )

    objects: List[MeshObject] = list(meshes)
    if rig_state != "Unrigged":
        pelvis = Bone.from_points("Pelvis", [0, 10, 58], [0, -2, 76], radius=3.5)
        chest = pelvis.add_child_bone_world("Chest", [0, -2, 76], [0, -14, 100], radius=3.2)
        neck = chest.add_child_bone_world("Neck", [0, -14, 100], [0, -32, 134], radius=2.4)
        neck.add_child_bone_world("Head", [0, -32, 134], [0, -56, 138], radius=2.6)

        if rig_state == "Fully Rigged":
            t1 = pelvis.add_child_bone_world("Tail_01", [0, 12, 56], [0, 36, 44], radius=2.5)
            t2 = t1.add_child_bone_world("Tail_02", [0, 36, 44], [0, 64, 34], radius=2.0)
            t2.add_child_bone_world("Tail_03", [0, 64, 34], [0, 92, 30], radius=1.4)

        sides = (("L", 1.0),) if rig_state == "Partially Rigged" else (("L", 1.0), ("R", -1.0))
        for side, s in sides:
            w1 = chest.add_child_bone_world(f"WingUpper_{side}", [s * 15, -10, 96], [s * 44, -4, 118], radius=2.2)
            w1.add_child_bone_world(f"WingTip_{side}", [s * 44, -4, 118], [s * 82, 8, 126], radius=1.8)
            th = pelvis.add_child_bone_world(f"Thigh_{side}", [s * 13, 6, 62], [s * 14, -4, 34], radius=2.6)
            sh = th.add_child_bone_world(f"Shin_{side}", [s * 14, -4, 34], [s * 14, 4, 8], radius=2.0)
            sh.add_child_bone_world(f"Foot_{side}", [s * 14, 4, 8], [s * 14, -12, 3.5], radius=1.8)

        _skin_meshes_to_root(pelvis, meshes)
        objects = [pelvis, *meshes]

    return ObjectGroup(name="DragonWyvern", objects=objects)


CHARACTER_CHOICES: List[str] = [
    "Stylized Humanoid",
    "Four-Armed Biped (Hybrid)",
    "Quadruped Fox (Animal)",
    "Arachnid Spider (8-Legged)",
    "Winged Chimera (Multi-Head)",
    "Dragon Wyvern (Winged Biped)",
]

RIG_STATE_CHOICES: List[str] = [
    "Unrigged",
    "Partially Rigged",
    "Fully Rigged",
]


class AutoRigShowcaseScene(BaseScene):
    """Interactive gallery of unrigged, partially rigged, and fully rigged creatures for testing Auto-Rig."""

    name: str = "Auto-Rig Creature Showcase"

    def __init__(self) -> None:
        super().__init__()
        self.character: str = "Winged Chimera (Multi-Head)"
        self.rig_state: str = "Partially Rigged"
        self.merge_single_mesh: bool = False
        self.model = self.construct_model()

    def setup_ui(self, ui: SceneUI) -> None:
        with ui.section("Auto-Rig Test Subject", default_open=True):
            ui.combo(
                "character",
                label="Creature",
                items=CHARACTER_CHOICES,
            )
            ui.combo(
                "rig_state",
                label="Initial Rig",
                items=RIG_STATE_CHOICES,
            )
            ui.checkbox(
                "merge_single_mesh",
                label="Merge into Single Mesh (SDFGroup)",
            )
            ui.text(
                "Tip: Try '1. Auto Guides' with 'Add Missing Guides' off (1:1 skeleton) vs on, "
                "or use + Child / + Parent / Copy Branch / Paste Mirrored.",
                color=(180, 210, 240, 255),
            )

    def construct_model(self) -> ObjectGroup:
        c = self.character
        rs = self.rig_state
        if c == "Stylized Humanoid":
            grp = _build_humanoid(rs, four_armed=False)
        elif c == "Four-Armed Biped (Hybrid)":
            grp = _build_humanoid(rs, four_armed=True)
        elif c == "Quadruped Fox (Animal)":
            grp = _build_quadruped_fox(rs)
        elif c == "Arachnid Spider (8-Legged)":
            grp = _build_spider(rs)
        elif c == "Winged Chimera (Multi-Head)":
            grp = _build_chimera(rs)
        elif c == "Dragon Wyvern (Winged Biped)":
            grp = _build_wyvern(rs)
        else:
            grp = _build_chimera(rs)

        if self.merge_single_mesh:
            bones_list = [o for o in grp.children if isinstance(o, Bone)]
            mesh_list = [o for o in grp.children if not isinstance(o, Bone)]
            if mesh_list:
                for m in mesh_list:
                    if hasattr(m, "skin_binding"):
                        m.skin_binding = None
                merged = SDFGroup(name=f"{grp.name}Mesh", objects=mesh_list, op="union")
                if bones_list:
                    _skin_meshes_to_root(bones_list[0], [merged])
                    grp = ObjectGroup(name=grp.name, objects=[*bones_list, merged])
                else:
                    grp = ObjectGroup(name=grp.name, objects=[merged])

        self.model = grp
        return self.model
