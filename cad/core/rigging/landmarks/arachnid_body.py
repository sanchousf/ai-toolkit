"""Arachnid body (cephalothorax & abdomen) landmark detector (profile ``'arachnid_body'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from .base import BaseLandmarkDetector, LandmarkContext


class ArachnidBodyLandmarkDetector(BaseLandmarkDetector):
    """Detects arachnid ``cephalothorax``, ``abdomen``, and ``abdomen_tip`` landmarks."""

    profile = "arachnid_body"
    priority = 20

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        bmin = ctx.bbox_min
        bmax = ctx.bbox_max
        ext = np.maximum(bmax - bmin, 1.0)
        sym_x = float(ctx.symmetry_center)
        Ly, Lz = float(ext[1]), float(ext[2])
        y0, y1 = float(bmin[1]), float(bmax[1])
        z0 = float(bmin[2])

        z_body = z0 + 0.52 * Lz
        # Place cephalothorax at the central leg-hub region (where all 8 legs converge,
        # behind the front leg tips and ahead of the abdomen)
        y_ceph = y0 + 0.44 * Ly
        y_abd = y0 + 0.62 * Ly
        y_abd_tip = y1 - 0.06 * Ly

        return {
            "cephalothorax": np.array([sym_x, y_ceph, z_body], dtype=np.float64),
            "abdomen": np.array([sym_x, y_abd, z_body + 0.04 * Lz], dtype=np.float64),
            "abdomen_tip": np.array([sym_x, y_abd_tip, z_body + 0.06 * Lz], dtype=np.float64),
        }
