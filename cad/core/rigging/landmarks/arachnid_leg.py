"""Arachnid 8-leg radial sprawl landmark detector (profile ``'arachnid_leg'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


class ArachnidLegLandmarkDetector(BaseLandmarkDetector):
    """Detects arachnid ``leg1..4`` coxa/femur/tibia/tip landmarks anchored to ``cephalothorax``."""

    profile = "arachnid_leg"
    priority = 35

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        bmin = ctx.bbox_min
        bmax = ctx.bbox_max
        ext = np.maximum(bmax - bmin, 1.0)
        sym_x = float(ctx.symmetry_center)
        Lx, Ly, Lz = float(ext[0]), float(ext[1]), float(ext[2])
        y0 = float(bmin[1])
        z0, z1 = float(bmin[2]), float(bmax[2])

        if "cephalothorax" in ctx.existing_landmarks:
            ceph = np.asarray(ctx.existing_landmarks["cephalothorax"], dtype=np.float64)
            y_ceph = float(ceph[1])
            z_body = float(ceph[2])
        else:
            y_ceph = y0 + 0.34 * Ly
            z_body = z0 + 0.52 * Lz

        pins: Dict[str, np.ndarray] = {}
        y_fracs = (-0.24, -0.08, 0.08, 0.24)
        for idx, yf in enumerate(y_fracs, start=1):
            pins[f"leg{idx}_coxa_l"] = np.array([sym_x + 0.10 * Lx, y_ceph + yf * 0.45 * Ly, z_body], dtype=np.float64)
            pins[f"leg{idx}_femur_l"] = np.array([sym_x + 0.26 * Lx, y_ceph + yf * 1.15 * Ly, min(z1 - 0.06 * Lz, z_body + 0.36 * Lz)], dtype=np.float64)
            pins[f"leg{idx}_tibia_l"] = np.array([sym_x + 0.42 * Lx, y_ceph + yf * 1.45 * Ly, z0 + 0.28 * Lz], dtype=np.float64)
            pins[f"leg{idx}_tibia_tip_l"] = np.array([sym_x + 0.46 * Lx, y_ceph + yf * 1.55 * Ly, z0 + 0.04 * Lz], dtype=np.float64)

        return mirror_side_landmarks(pins, ctx.symmetry_axis, sym_x)
