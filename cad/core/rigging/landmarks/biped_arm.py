"""Bipedal arm landmark detector (profile ``'biped_arm'``)."""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np

from ...analysis.anatomy import scan_sections
from ._scan_cache import get_biped_z_analysis
from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


class BipedArmLandmarkDetector(BaseLandmarkDetector):
    """T-pose / A-pose agnostic oblique-slice landmark detector for bipedal arms."""

    profile = "biped_arm"
    priority = 40

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_biped_z_analysis(ctx)
        all_v = ctx.all_v
        primary_mesh = ctx.primary_mesh
        H = info["H"]
        sym_x = info["sym_x"]
        torso_hw = info["torso_hw"]
        facing_sign = info["facing_sign"]
        z_crotch = info["z_crotch"]

        # Anchor to existing neck/chest landmarks when present (supports hybrids like Centaur)
        if "neck" in ctx.existing_landmarks:
            z_neck = float(ctx.existing_landmarks["neck"][2])
        else:
            z_neck = info["z_neck"]

        chest_anchor = None
        for ck in ("chest_2", "chest"):
            if ck in ctx.existing_landmarks:
                chest_anchor = np.asarray(ctx.existing_landmarks[ck], dtype=np.float64)
                break
        if chest_anchor is not None:
            z_chest = float(chest_anchor[2])
            y_chest = float(chest_anchor[1])
        else:
            z_chest = z_neck - 0.055 * H
            y_chest = info["y_neck"]

        arm_z_min = max(z_crotch - 0.10 * H, z_chest - 0.35 * H)
        arm_mask = (all_v[:, 0] > sym_x + torso_hw * 0.90) & (all_v[:, 2] > arm_z_min)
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

        return mirror_side_landmarks(
            {
                "shoulder_l": shoulder_l,
                "elbow_l": elbow_l,
                "wrist_l": wrist_l,
                "hand_l": hand_l,
            },
            ctx.symmetry_axis,
            sym_x,
        )
