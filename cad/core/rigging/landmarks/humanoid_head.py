"""Humanoid head & facial landmark detector (profile ``'humanoid_head'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ...geometry.object import MeshObject
from ._scan_cache import get_biped_z_analysis
from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


class HumanoidHeadLandmarkDetector(BaseLandmarkDetector):
    """Detects ``chin``, ``head_top``, ``jaw``, ``jaw_tip``, ``mouth_l/r``, and ``eye_l/r``."""

    profile = "humanoid_head"
    priority = 40

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_biped_z_analysis(ctx)
        all_v = ctx.all_v
        H = info["H"]
        z1 = info["z1"]
        sym_x = info["sym_x"]
        facing_sign = info["facing_sign"]

        # Anchor to existing neck landmark if already placed by torso detector
        if "neck" in ctx.existing_landmarks:
            neck = np.asarray(ctx.existing_landmarks["neck"], dtype=np.float64)
            z_neck = float(neck[2])
            y_neck = float(neck[1])
        else:
            z_neck = info["z_neck"]
            y_neck = info["y_neck"]

        head_v = all_v[all_v[:, 2] >= z_neck + 0.01 * H]
        if len(head_v) > 0:
            y_p05 = float(np.percentile(head_v[:, 1], 5))
            y_p95 = float(np.percentile(head_v[:, 1], 95))
            # Use front/back span midpoint instead of vertex-count-biased median so
            # high-poly facial features (nose, eyes, lips) never pull head_top/chin forward.
            y_head_ctr = 0.5 * (y_p05 + y_p95)
            y_face_front = y_p05 if facing_sign < 0 else y_p95
        else:
            y_head_ctr = y_neck
            y_face_front = y_neck + facing_sign * 0.05 * H

        chin = np.array([sym_x, y_head_ctr, z_neck + 0.045 * H], dtype=np.float64)
        head_top = np.array([sym_x, y_head_ctr, z1 - 0.006 * H], dtype=np.float64)

        head_h = max(0.06 * H, float(head_top[2] - chin[2]))
        jaw = np.array([sym_x, y_head_ctr + facing_sign * 0.012 * H, chin[2] + 0.24 * head_h], dtype=np.float64)
        jaw_tip = np.array([sym_x, y_face_front - facing_sign * 0.012 * H, chin[2] + 0.06 * head_h], dtype=np.float64)
        mouth_y = y_face_front - facing_sign * 0.014 * H
        mouth_z = chin[2] + 0.20 * head_h
        mouth_l = np.array([sym_x + 0.014 * H, mouth_y, mouth_z], dtype=np.float64)

        pins: Dict[str, np.ndarray] = {
            "chin": chin,
            "head_top": head_top,
            "jaw": jaw,
            "jaw_tip": jaw_tip,
            "mouth_l": mouth_l,
        }

        if ctx.detect_eyes and isinstance(ctx.primary_mesh, MeshObject):
            try:
                islands = ctx.primary_mesh.get_islands_info()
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

        return mirror_side_landmarks(pins, ctx.symmetry_axis, sym_x)
