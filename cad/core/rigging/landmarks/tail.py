"""Tail chain landmark detector (profile ``'tail'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ._scan_cache import get_quadruped_analysis
from .base import BaseLandmarkDetector, LandmarkContext


class TailLandmarkDetector(BaseLandmarkDetector):
    """Detects rear tail chain landmarks anchored to ``pelvis`` in ``ctx.existing_landmarks``."""

    profile = "tail"
    priority = 45

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_quadruped_analysis(ctx)
        sym_x = info["sym_x"]
        y1, Ly, Lz = info["y1"], info["Ly"], info["Lz"]

        if "pelvis" in ctx.existing_landmarks:
            pelvis = np.asarray(ctx.existing_landmarks["pelvis"], dtype=np.float64)
            y_back = float(pelvis[1])
            z_body = float(pelvis[2])
        else:
            y_back = info["y_back"]
            z_body = info["z_body"]

        tail_end_y = y1 - 0.05 * Ly
        tail_span = max(0.10 * Ly, tail_end_y - y_back)
        return {
            "tail_01": np.array([sym_x, y_back + 0.22 * tail_span, z_body], dtype=np.float64),
            "tail_02": np.array([sym_x, y_back + 0.52 * tail_span, z_body + 0.02 * Lz], dtype=np.float64),
            "tail_03": np.array([sym_x, y_back + 0.80 * tail_span, z_body + 0.05 * Lz], dtype=np.float64),
            "tail_03_tip": np.array([sym_x, tail_end_y, z_body + 0.07 * Lz], dtype=np.float64),
        }
