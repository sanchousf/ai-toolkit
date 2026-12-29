"""Quadruped leg landmark detector (profile ``'quadruped_leg'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ._scan_cache import get_quadruped_analysis
from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


class QuadrupedLegLandmarkDetector(BaseLandmarkDetector):
    """Detects quadruped front and back leg landmarks."""

    profile = "quadruped_leg"
    priority = 35

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_quadruped_analysis(ctx)
        sym_x = info["sym_x"]
        Ly, Lz = info["Ly"], info["Lz"]
        z0 = info["z0"]
        y_front, y_back = info["y_front"], info["y_back"]
        leg_x, z_body = info["leg_x"], info["z_body"]

        pins: Dict[str, np.ndarray] = {
            "frontupper_l": np.array([leg_x, y_front, z_body - 0.06 * Lz], dtype=np.float64),
            "frontlower_l": np.array([leg_x, y_front, z0 + 0.28 * Lz], dtype=np.float64),
            "frontpaw_l": np.array([leg_x, y_front - 0.01 * Ly, z0 + 0.06 * Lz], dtype=np.float64),
            "frontpaw_tip_l": np.array([leg_x, y_front - 0.05 * Ly, z0 + 0.03 * Lz], dtype=np.float64),
            "backupper_l": np.array([leg_x, y_back, z_body - 0.06 * Lz], dtype=np.float64),
            "backlower_l": np.array([leg_x, y_back + 0.03 * Ly, z0 + 0.28 * Lz], dtype=np.float64),
            "backpaw_l": np.array([leg_x, y_back, z0 + 0.06 * Lz], dtype=np.float64),
            "backpaw_tip_l": np.array([leg_x, y_back - 0.04 * Ly, z0 + 0.03 * Lz], dtype=np.float64),
        }
        return mirror_side_landmarks(pins, ctx.symmetry_axis, sym_x)
