"""Quadruped torso (pelvis, spine, chest, neck) landmark detector (profile ``'quadruped_torso'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ._scan_cache import get_quadruped_analysis
from .base import BaseLandmarkDetector, LandmarkContext


class QuadrupedTorsoLandmarkDetector(BaseLandmarkDetector):
    """Detects horizontal quadruped spine landmarks (``pelvis``, ``spine``, ``chest``, ``neck``)."""

    profile = "quadruped_torso"
    priority = 20

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_quadruped_analysis(ctx)
        all_v = ctx.all_v
        sym_x = info["sym_x"]
        y0, Ly = info["y0"], info["Ly"]
        z0, Lz = info["z0"], info["Lz"]
        y_front, y_back, z_body = info["y_front"], info["y_back"], info["z_body"]

        pelvis = np.array([sym_x, y_back, z_body], dtype=np.float64)
        chest = np.array([sym_x, y_front, z_body + 0.03 * Lz], dtype=np.float64)
        spine = 0.5 * (pelvis + chest)

        head_v = all_v[all_v[:, 1] <= y_front - 0.04 * Ly]
        if len(head_v) >= 6:
            z_head = float(np.percentile(head_v[:, 2], 55))
            y_head = float(np.percentile(head_v[:, 1], 70))
        else:
            z_head = z0 + 0.78 * Lz
            y_head = y0 + 0.18 * Ly

        neck = np.array([sym_x, 0.5 * (y_front + y_head), 0.5 * (chest[2] + z_head)], dtype=np.float64)
        return {
            "pelvis": pelvis,
            "spine": spine,
            "chest": chest,
            "neck": neck,
        }
