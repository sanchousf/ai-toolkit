"""Quadruped (4-legged animal) mesh landmark detector (profile ``'quadruped'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from .base import BaseLandmarkDetector, LandmarkContext


class QuadrupedLandmarkDetector(BaseLandmarkDetector):
    """Horizontal-body landmark detector for 4-legged quadruped meshes (-Y forward, +Z up)."""

    profile = "quadruped"
    aliases = ("horse", "fox", "canine", "feline")
    priority = 30

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        all_v = ctx.all_v
        bmin = ctx.bbox_min
        bmax = ctx.bbox_max
        ext = np.maximum(bmax - bmin, 1.0)
        sym_x = float(ctx.symmetry_center)
        ax = int(ctx.symmetry_axis)
        y0, y1 = float(bmin[1]), float(bmax[1])
        z0, z1 = float(bmin[2]), float(bmax[2])
        Ly = float(ext[1])
        Lz = float(ext[2])

        # Sample low-Z leg vertices to find front & back leg Y centers and lateral X spread
        leg_v = all_v[all_v[:, 2] <= z0 + 0.35 * Lz]
        y_mid = 0.5 * (y0 + y1)
        front_v = leg_v[leg_v[:, 1] < y_mid] if len(leg_v) else np.zeros((0, 3))
        back_v = leg_v[leg_v[:, 1] >= y_mid] if len(leg_v) else np.zeros((0, 3))

        y_front = float(np.median(front_v[:, 1])) if len(front_v) >= 6 else (y0 + 0.30 * Ly)
        y_back = float(np.median(back_v[:, 1])) if len(back_v) >= 6 else (y0 + 0.65 * Ly)

        left_leg_v = leg_v[leg_v[:, 0] > sym_x + 0.02 * ext[0]] if len(leg_v) else np.zeros((0, 3))
        leg_x = float(np.median(left_leg_v[:, 0])) if len(left_leg_v) >= 6 else (sym_x + 0.28 * ext[0])

        # Torso spine height from mid-body vertices between front & back legs
        torso_v = all_v[(all_v[:, 1] >= y_front) & (all_v[:, 1] <= y_back) & (all_v[:, 2] >= z0 + 0.30 * Lz)]
        z_body = float(np.median(torso_v[:, 2])) if len(torso_v) >= 10 else (z0 + 0.56 * Lz)

        pelvis = np.array([sym_x, y_back, z_body], dtype=np.float64)
        chest = np.array([sym_x, y_front, z_body + 0.03 * Lz], dtype=np.float64)
        spine = 0.5 * (pelvis + chest)

        # Neck & head ahead of chest (-Y)
        head_v = all_v[all_v[:, 1] <= y_front - 0.04 * Ly]
        if len(head_v) >= 6:
            z_head = float(np.percentile(head_v[:, 2], 65))
            y_head = float(np.percentile(head_v[:, 1], 45))
            y_snout = float(np.percentile(head_v[:, 1], 8))
        else:
            z_head = z0 + 0.78 * Lz
            y_head = y0 + 0.14 * Ly
            y_snout = y0 + 0.04 * Ly

        neck = np.array([sym_x, 0.5 * (y_front + y_head), 0.5 * (chest[2] + z_head)], dtype=np.float64)
        chin = np.array([sym_x, y_head, z_head], dtype=np.float64)
        head_top = np.array([sym_x, y_snout, z_head - 0.02 * Lz], dtype=np.float64)

        ear_l = np.array([sym_x + 0.22 * ext[0], y_head + 0.02 * Ly, min(z1 - 0.04 * Lz, z_head + 0.14 * Lz)], dtype=np.float64)
        ear_tip_l = np.array([sym_x + 0.26 * ext[0], y_head + 0.02 * Ly, z1 - 0.02 * Lz], dtype=np.float64)

        # Tail behind pelvis (+Y)
        tail_end_y = y1 - 0.05 * Ly
        tail_span = max(0.10 * Ly, tail_end_y - y_back)
        tail_01 = np.array([sym_x, y_back + 0.22 * tail_span, z_body], dtype=np.float64)
        tail_02 = np.array([sym_x, y_back + 0.52 * tail_span, z_body + 0.02 * Lz], dtype=np.float64)
        tail_03 = np.array([sym_x, y_back + 0.80 * tail_span, z_body + 0.05 * Lz], dtype=np.float64)
        tail_03_tip = np.array([sym_x, tail_end_y, z_body + 0.07 * Lz], dtype=np.float64)

        # Front & back legs (left side, mirrored to right)
        frontupper_l = np.array([leg_x, y_front, z_body - 0.06 * Lz], dtype=np.float64)
        frontlower_l = np.array([leg_x, y_front, z0 + 0.28 * Lz], dtype=np.float64)
        frontpaw_l = np.array([leg_x, y_front - 0.01 * Ly, z0 + 0.06 * Lz], dtype=np.float64)
        frontpaw_tip_l = np.array([leg_x, y_front - 0.05 * Ly, z0 + 0.03 * Lz], dtype=np.float64)

        backupper_l = np.array([leg_x, y_back, z_body - 0.06 * Lz], dtype=np.float64)
        backlower_l = np.array([leg_x, y_back + 0.03 * Ly, z0 + 0.28 * Lz], dtype=np.float64)
        backpaw_l = np.array([leg_x, y_back, z0 + 0.06 * Lz], dtype=np.float64)
        backpaw_tip_l = np.array([leg_x, y_back - 0.04 * Ly, z0 + 0.03 * Lz], dtype=np.float64)

        pins: Dict[str, np.ndarray] = {
            "pelvis": pelvis,
            "spine": spine,
            "chest": chest,
            "neck": neck,
            "chin": chin,
            "head_top": head_top,
            "ear_l": ear_l,
            "ear_tip_l": ear_tip_l,
            "tail_01": tail_01,
            "tail_02": tail_02,
            "tail_03": tail_03,
            "tail_03_tip": tail_03_tip,
            "frontupper_l": frontupper_l,
            "frontlower_l": frontlower_l,
            "frontpaw_l": frontpaw_l,
            "frontpaw_tip_l": frontpaw_tip_l,
            "backupper_l": backupper_l,
            "backlower_l": backlower_l,
            "backpaw_l": backpaw_l,
            "backpaw_tip_l": backpaw_tip_l,
        }
        out = dict(pins)
        for k, v in pins.items():
            if k.endswith("_l"):
                mir = v.copy()
                mir[ax] = 2.0 * sym_x - mir[ax]
                out[k[:-2] + "_r"] = mir
        return out
