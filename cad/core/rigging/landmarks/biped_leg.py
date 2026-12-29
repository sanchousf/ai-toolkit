"""Bipedal leg landmark detector (profile ``'biped_leg'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ._scan_cache import get_biped_z_analysis
from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


class BipedLegLandmarkDetector(BaseLandmarkDetector):
    """Detects bipedal leg landmarks (``hip_l/r``, ``knee_l/r``, ``ankle_l/r``, ``toe_l/r``)."""

    profile = "biped_leg"
    priority = 35

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_biped_z_analysis(ctx)
        all_v = ctx.all_v
        H = info["H"]
        z0 = info["z0"]
        sym_x = info["sym_x"]
        z_crotch = info["z_crotch"]
        facing_sign = info["facing_sign"]
        upper_thigh = info["upper_thigh"]
        left_leg_centroid = info["left_leg_centroid"]
        slices_in_z = info["slices_in_z"]

        z_hip = z_crotch + 0.032 * H
        hip_x = sym_x + (upper_thigh[0] - sym_x) * 0.92
        hip_l = np.array([hip_x, upper_thigh[1], z_hip], dtype=np.float64)

        knee_z = z0 + 0.52 * (z_crotch - z0)
        knee_l = left_leg_centroid(knee_z, 0.065 * H)

        ankle_band = slices_in_z(0.03, 0.09)
        if ankle_band:
            ankle_sl = min(ankle_band, key=lambda s: float(s["total_area_mm2"]))
            ankle_z = float(ankle_sl["coord_mm"])
        else:
            ankle_z = z0 + 0.048 * H
        ankle_l = left_leg_centroid(ankle_z, 0.07 * H)

        l_foot_v = all_v[(all_v[:, 2] <= z0 + 0.06 * H) & (all_v[:, 0] > sym_x + 0.01 * H)]
        if len(l_foot_v) > 0:
            toe_y = float(l_foot_v[:, 1].min()) if facing_sign < 0 else float(l_foot_v[:, 1].max())
            toe_y_in = toe_y - facing_sign * (0.01 * H)
            toe_l = np.array([ankle_l[0], toe_y_in, z0 + 0.012 * H], dtype=np.float64)
        else:
            toe_l = np.array([ankle_l[0], ankle_l[1] + facing_sign * 0.08 * H, z0 + 0.012 * H], dtype=np.float64)

        return mirror_side_landmarks(
            {
                "hip_l": hip_l,
                "knee_l": knee_l,
                "ankle_l": ankle_l,
                "toe_l": toe_l,
            },
            ctx.symmetry_axis,
            sym_x,
        )
