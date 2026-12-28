"""Arachnid (8-legged spider/scorpion) mesh landmark detector (profile ``'arachnid'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from .base import BaseLandmarkDetector, LandmarkContext


class ArachnidLandmarkDetector(BaseLandmarkDetector):
    """Wide-sprawl landmark detector for 8-legged arachnid meshes (-Y forward, +Z up)."""

    profile = "arachnid"
    aliases = ("spider",)
    priority = 30

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        bmin = ctx.bbox_min
        bmax = ctx.bbox_max
        ext = np.maximum(bmax - bmin, 1.0)
        sym_x = float(ctx.symmetry_center)
        ax = int(ctx.symmetry_axis)
        Lx, Ly, Lz = float(ext[0]), float(ext[1]), float(ext[2])
        y0, y1 = float(bmin[1]), float(bmax[1])
        z0, z1 = float(bmin[2]), float(bmax[2])

        z_body = z0 + 0.52 * Lz
        y_ceph = y0 + 0.34 * Ly
        y_abd = y0 + 0.56 * Ly
        y_abd_tip = y1 - 0.06 * Ly

        pins: Dict[str, np.ndarray] = {
            "cephalothorax": np.array([sym_x, y_ceph, z_body], dtype=np.float64),
            "abdomen": np.array([sym_x, y_abd, z_body + 0.04 * Lz], dtype=np.float64),
            "abdomen_tip": np.array([sym_x, y_abd_tip, z_body + 0.06 * Lz], dtype=np.float64),
        }

        # 4 pairs of legs fanning out across the full X width & front-to-back Y span
        y_fracs = (-0.24, -0.08, 0.08, 0.24)
        for idx, yf in enumerate(y_fracs, start=1):
            coxa = np.array([sym_x + 0.10 * Lx, y_ceph + yf * 0.45 * Ly, z_body], dtype=np.float64)
            femur = np.array([sym_x + 0.26 * Lx, y_ceph + yf * 1.15 * Ly, min(z1 - 0.06 * Lz, z_body + 0.36 * Lz)], dtype=np.float64)
            tibia = np.array([sym_x + 0.42 * Lx, y_ceph + yf * 1.45 * Ly, z0 + 0.28 * Lz], dtype=np.float64)
            tip = np.array([sym_x + 0.46 * Lx, y_ceph + yf * 1.55 * Ly, z0 + 0.04 * Lz], dtype=np.float64)
            pins[f"leg{idx}_coxa_l"] = coxa
            pins[f"leg{idx}_femur_l"] = femur
            pins[f"leg{idx}_tibia_l"] = tibia
            pins[f"leg{idx}_tibia_tip_l"] = tip

        out = dict(pins)
        for k, v in pins.items():
            if k.endswith("_l"):
                mir = v.copy()
                mir[ax] = 2.0 * sym_x - mir[ax]
                out[k[:-2] + "_r"] = mir
        return out
