"""Bipedal humanoid mesh landmark detector (profile ``'biped'``)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from ...analysis.anatomy import scan_sections
from ...geometry.object import MeshObject
from .base import BaseLandmarkDetector, LandmarkContext


def _mirror_xy_dict(
    pins: Dict[str, np.ndarray],
    sym_axis: int,
    sym_center: float,
) -> Dict[str, np.ndarray]:
    out = dict(pins)
    for k, v in list(pins.items()):
        if k.endswith("_l"):
            mir = np.asarray(v, dtype=np.float64).copy()
            mir[sym_axis] = 2.0 * sym_center - mir[sym_axis]
            out[k[:-2] + "_r"] = mir
    return out


class BipedLandmarkDetector(BaseLandmarkDetector):
    """Cross-section & island-based landmark detector for bipedal humanoid meshes."""

    profile = "biped"
    aliases = ("humanoid",)
    priority = 40

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        from ..auto_rig import _detect_hand_fingers

        primary_mesh = ctx.primary_mesh
        all_v = ctx.all_v
        bmin = ctx.bbox_min
        bmax = ctx.bbox_max
        H = ctx.height_mm
        z0 = float(bmin[2])
        z1 = float(bmax[2])
        sym_x = ctx.symmetry_center
        detect_eyes = ctx.detect_eyes
        symmetry_axis = ctx.symmetry_axis

        # 1. Global Z cross-section scan
        z_report = scan_sections(primary_mesh, axis="Z", num_slices=36)
        slices = z_report.slices

        def _slices_in_z(lo_frac: float, hi_frac: float) -> List[Dict[str, Any]]:
            lo_z = z0 + lo_frac * H
            hi_z = z0 + hi_frac * H
            return [s for s in slices if lo_z <= float(s["coord_mm"]) <= hi_z and s["loop_count"] > 0]

        # 2. Detect Crotch Z (highest 2->1 leg merge transition in [0.34H, 0.56H])
        z_crotch = z0 + 0.47 * H
        for tr in z_report.transitions:
            mz = float(tr["midpoint_coord_mm"])
            if z0 + 0.34 * H <= mz <= z0 + 0.56 * H:
                if int(tr["from_loops"]) >= 2 and int(tr["to_loops"]) == 1:
                    z_crotch = mz

        # 3. Detect Neck Z (smallest total cross-section area in [0.78H, 0.90H])
        neck_band = _slices_in_z(0.78, 0.90)
        if neck_band:
            neck_slice = min(neck_band, key=lambda s: float(s["total_area_mm2"]))
            z_neck = float(neck_slice["coord_mm"])
            neck_loop = min(neck_slice["loops"], key=lambda lp: abs(float(lp["centroid"][0]) - sym_x))
            y_neck = float(neck_loop["centroid"][1])
        else:
            z_neck = z0 + 0.835 * H
            y_neck = float(0.5 * (bmin[1] + bmax[1]))

        # 4. Detect Torso width at waist (between crotch and chest) for arm isolation
        z_waist = z_crotch + 0.35 * (z_neck - z_crotch)
        waist_band = [s for s in slices if abs(float(s["coord_mm"]) - z_waist) <= 0.05 * H and s["loop_count"] > 0]
        torso_hw = 0.095 * H
        y_waist = y_neck
        if waist_band:
            ws = min(waist_band, key=lambda s: abs(float(s["coord_mm"]) - z_waist))
            mid_loops = [lp for lp in ws["loops"] if float(lp["bounds_min_mm"][0]) <= sym_x <= float(lp["bounds_max_mm"][0])]
            torso_lp = max(mid_loops, key=lambda lp: float(lp["area_mm2"])) if mid_loops else max(ws["loops"], key=lambda lp: float(lp["area_mm2"]))
            torso_hw = max(0.05 * H, 0.5 * (float(torso_lp["bounds_max_mm"][0]) - float(torso_lp["bounds_min_mm"][0])))
            y_waist = float(torso_lp["centroid"][1])

        # Determine facing direction (-Y vs +Y) from foot extension below ankle
        foot_verts = all_v[all_v[:, 2] <= z0 + 0.08 * H]
        if len(foot_verts) > 0:
            y_foot_min = float(foot_verts[:, 1].min())
            y_foot_max = float(foot_verts[:, 1].max())
            facing_sign = -1.0 if abs(y_foot_min - y_waist) >= abs(y_foot_max - y_waist) else 1.0
        else:
            facing_sign = -1.0

        # 5. Legs: Hip_L, Knee_L, Ankle_L, Toe_L
        def _left_leg_centroid(target_z: float, fallback_x: float) -> np.ndarray:
            band = [s for s in slices if abs(float(s["coord_mm"]) - target_z) <= 0.05 * H and s["loop_count"] > 0]
            if band:
                sl = min(band, key=lambda s: abs(float(s["coord_mm"]) - target_z))
                left_lps = [lp for lp in sl["loops"] if float(lp["centroid"][0]) > sym_x + 0.01 * H]
                if left_lps:
                    best = max(left_lps, key=lambda lp: float(lp["area_mm2"]))
                    return np.asarray(best["centroid"], dtype=np.float64)
            return np.array([sym_x + fallback_x, y_waist, target_z], dtype=np.float64)

        upper_thigh = _left_leg_centroid(z_crotch - 0.02 * H, 0.06 * H)
        z_hip = z_crotch + 0.032 * H
        hip_x = sym_x + (upper_thigh[0] - sym_x) * 0.92
        hip_l = np.array([hip_x, upper_thigh[1], z_hip], dtype=np.float64)
        pelvis = np.array([sym_x, upper_thigh[1] + 0.002 * H, z_hip - 0.003 * H], dtype=np.float64)

        knee_z = z0 + 0.52 * (z_crotch - z0)
        knee_l = _left_leg_centroid(knee_z, 0.065 * H)

        ankle_band = _slices_in_z(0.03, 0.09)
        if ankle_band:
            ankle_sl = min(ankle_band, key=lambda s: float(s["total_area_mm2"]))
            ankle_z = float(ankle_sl["coord_mm"])
        else:
            ankle_z = z0 + 0.048 * H
        ankle_l = _left_leg_centroid(ankle_z, 0.07 * H)

        l_foot_v = all_v[(all_v[:, 2] <= z0 + 0.06 * H) & (all_v[:, 0] > sym_x + 0.01 * H)]
        if len(l_foot_v) > 0:
            toe_y = float(l_foot_v[:, 1].min()) if facing_sign < 0 else float(l_foot_v[:, 1].max())
            toe_y_in = toe_y - facing_sign * (0.01 * H)
            toe_l = np.array([ankle_l[0], toe_y_in, z0 + 0.012 * H], dtype=np.float64)
        else:
            toe_l = np.array([ankle_l[0], ankle_l[1] + facing_sign * 0.08 * H, z0 + 0.012 * H], dtype=np.float64)

        # 6. Spine, Chest, Neck, Chin, Head_Top, Jaw, Mouth
        z_chest = z_neck - 0.055 * H
        z_spine = pelvis[2] + 0.52 * (z_chest - pelvis[2])
        chest_v = all_v[(np.abs(all_v[:, 2] - z_chest) <= 0.025 * H) & (np.abs(all_v[:, 0] - sym_x) <= torso_hw)]
        y_chest = float(np.median(chest_v[:, 1])) if len(chest_v) > 0 else y_neck
        spine_v = all_v[(np.abs(all_v[:, 2] - z_spine) <= 0.025 * H) & (np.abs(all_v[:, 0] - sym_x) <= torso_hw)]
        y_spine = float(np.median(spine_v[:, 1])) if len(spine_v) > 0 else y_waist

        spine = np.array([sym_x, y_spine, z_spine], dtype=np.float64)
        chest = np.array([sym_x, y_chest, z_chest], dtype=np.float64)
        neck = np.array([sym_x, y_neck, z_neck], dtype=np.float64)

        head_v = all_v[all_v[:, 2] >= z_neck + 0.01 * H]
        y_head_ctr = float(np.median(head_v[:, 1])) if len(head_v) > 0 else y_neck
        if len(head_v) > 0:
            y_face_front = float(np.percentile(head_v[:, 1], 5 if facing_sign < 0 else 95))
        else:
            y_face_front = y_neck + facing_sign * 0.05 * H
        chin = np.array([sym_x, y_head_ctr, z_neck + 0.045 * H], dtype=np.float64)
        head_top = np.array([sym_x, y_head_ctr, z1 - 0.006 * H], dtype=np.float64)

        head_h = max(0.06 * H, float(head_top[2] - chin[2]))
        jaw = np.array([sym_x, y_head_ctr + facing_sign * 0.012 * H, chin[2] + 0.24 * head_h], dtype=np.float64)
        jaw_tip = np.array([sym_x, y_face_front - facing_sign * 0.012 * H, chin[2] + 0.06 * head_h], dtype=np.float64)
        mouth_y = y_face_front - facing_sign * 0.014 * H
        mouth_z = chin[2] + 0.20 * head_h
        mouth_l = np.array([sym_x + 0.014 * H, mouth_y, mouth_z], dtype=np.float64)

        # 7. Arms (T-pose & A-pose agnostic)
        arm_mask = (all_v[:, 0] > sym_x + torso_hw * 0.90) & (all_v[:, 2] > z_crotch - 0.10 * H)
        arm_verts = all_v[arm_mask]

        sh_x = sym_x + torso_hw * 1.05
        sh_band = all_v[
            (all_v[:, 0] >= sym_x + torso_hw * 0.85)
            & (all_v[:, 0] <= sym_x + torso_hw * 1.35)
            & (all_v[:, 2] >= z_chest - 0.08 * H)
            & (all_v[:, 2] <= z_neck + 0.03 * H)
        ]
        if len(sh_band) > 10:
            sh_z_top = float(np.percentile(sh_band[:, 2], 95))
            sh_z_bot = float(np.percentile(sh_band[:, 2], 15))
            sh_z = sh_z_bot + 0.62 * (sh_z_top - sh_z_bot)
            sh_y = float(np.median(sh_band[:, 1]))
        else:
            sh_z = z_neck - 0.038 * H
            sh_y = y_chest
        shoulder_l = np.array([sh_x, sh_y, sh_z], dtype=np.float64)

        if len(arm_verts) > 10:
            dists_from_sh = np.linalg.norm(arm_verts - shoulder_l[None, :], axis=1)
            far_idx = int(np.argmax(dists_from_sh))
            hand_tip = arm_verts[far_idx].copy()
            arm_span = float(dists_from_sh[far_idx])
            arm_dir = (hand_tip - shoulder_l) / max(1e-6, arm_span)

            arm_scan = scan_sections(
                primary_mesh,
                axis=arm_dir,
                num_slices=12,
                min_coord=arm_span * 0.12,
                max_coord=arm_span * 0.96,
                origin=shoulder_l,
                radius_mm=0.14 * H,
            )
            valid_arm_s = [s for s in arm_scan.slices if s["loop_count"] > 0]

            def _arm_loop_near(frac: float) -> Optional[np.ndarray]:
                target_t = frac * arm_span
                if not valid_arm_s:
                    return None
                sl = min(valid_arm_s, key=lambda s: abs(float(s["coord_mm"]) - target_t))
                lp = max(sl["loops"], key=lambda x: float(x["area_mm2"]))
                return np.asarray(lp["centroid"], dtype=np.float64)

            elbow_l = _arm_loop_near(0.42)
            if elbow_l is None:
                elbow_l = shoulder_l + arm_dir * (0.42 * arm_span)

            wrist_band = [
                s for s in valid_arm_s
                if 0.70 * arm_span <= float(s["coord_mm"]) <= 0.86 * arm_span
            ]
            if wrist_band:
                w_sl = min(wrist_band, key=lambda s: float(s["total_area_mm2"]))
                w_lp = max(w_sl["loops"], key=lambda x: float(x["area_mm2"]))
                wrist_l = np.asarray(w_lp["centroid"], dtype=np.float64)
            else:
                wrist_l = _arm_loop_near(0.78)
                if wrist_l is None:
                    wrist_l = shoulder_l + arm_dir * (0.78 * arm_span)

            hand_vec = hand_tip - wrist_l
            hand_len = max(1e-3, float(np.linalg.norm(hand_vec)))
            hand_dir = hand_vec / hand_len
            hand_l = wrist_l + hand_dir * (0.35 * hand_len)
        else:
            elbow_l = shoulder_l + np.array([0.12 * H, 0.0, -0.10 * H])
            wrist_l = elbow_l + np.array([0.10 * H, facing_sign * 0.04 * H, -0.10 * H])
            hand_l = wrist_l + np.array([0.02 * H, facing_sign * 0.01 * H, -0.02 * H])

        ctx.metadata.update({
            "facing_sign_y": facing_sign,
            "crotch_z_mm": round(z_crotch, 3),
            "neck_z_mm": round(z_neck, 3),
        })

        pins: Dict[str, np.ndarray] = {
            "pelvis": pelvis,
            "spine": spine,
            "chest": chest,
            "neck": neck,
            "chin": chin,
            "head_top": head_top,
            "jaw": jaw,
            "jaw_tip": jaw_tip,
            "mouth_l": mouth_l,
            "shoulder_l": shoulder_l,
            "elbow_l": elbow_l,
            "wrist_l": wrist_l,
            "hand_l": hand_l,
            "hip_l": hip_l,
            "knee_l": knee_l,
            "ankle_l": ankle_l,
            "toe_l": toe_l,
        }

        if detect_eyes and isinstance(primary_mesh, MeshObject):
            try:
                islands = primary_mesh.get_islands_info()
                eye_cands = []
                for isl in islands:
                    ctr = np.asarray(isl["centroid_mm"], dtype=np.float64)
                    i_ext = np.asarray(isl["extents_mm"], dtype=np.float64)
                    max_e = float(np.max(i_ext))
                    min_e = float(np.min(i_ext))
                    if (
                        ctr[2] > z_neck + 0.03 * H
                        and ctr[0] > sym_x + 0.005 * H
                        and 0.008 * H <= max_e <= 0.04 * H
                        and min_e / max(1e-6, max_e) > 0.55
                    ):
                        eye_cands.append(ctr)
                if eye_cands:
                    best_eye = min(eye_cands, key=lambda c: c[1]) if facing_sign < 0 else max(eye_cands, key=lambda c: c[1])
                    pins["eye_l"] = best_eye
            except Exception:
                pass

        landmarks = _mirror_xy_dict(pins, int(symmetry_axis), sym_x)

        if ctx.detect_fingers and float(np.linalg.norm(hand_l - wrist_l)) > 0.005 * H:
            try:
                f_l = _detect_hand_fingers(
                    primary_mesh,
                    all_v,
                    wrist_l,
                    hand_l,
                    height_mm=H,
                    facing_sign=facing_sign,
                )
                ax_i = int(symmetry_axis)
                for fname, jpts in (f_l or {}).items():
                    f_low = fname.lower()
                    for idx_j, pt in enumerate(jpts):
                        p_arr = np.asarray(pt, dtype=np.float64).reshape(3)
                        landmarks[f"finger_{f_low}_{idx_j}_l"] = p_arr
                        mir = p_arr.copy()
                        mir[ax_i] = 2.0 * sym_x - mir[ax_i]
                        landmarks[f"finger_{f_low}_{idx_j}_r"] = mir
            except Exception:
                pass

        return landmarks
