"""Animal head & ear landmark detector (profile ``'animal_head'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ._scan_cache import get_quadruped_analysis
from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


class AnimalHeadLandmarkDetector(BaseLandmarkDetector):
    """Detects animal head/snout & ear landmarks (``chin``, ``head_top``, ``ear_l/r``, ``ear_tip_l/r``)."""

    profile = "animal_head"
    priority = 40

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_quadruped_analysis(ctx)
        all_v = ctx.all_v
        ext = info["ext"]
        sym_x = info["sym_x"]
        y0, Ly = info["y0"], info["Ly"]
        z0, z1, Lz = info["z0"], info["z1"], info["Lz"]
        y_front = info["y_front"]
        z_body = info["z_body"]
        stance_half_x = info.get("stance_half_x", 6.0)

        # Restrict head scan above the torso centerline so front legs/paws never contaminate head/snout
        head_v = all_v[(all_v[:, 1] <= y_front - 0.04 * Ly) & (all_v[:, 2] >= z_body - 0.04 * Lz)]
        head_mid = head_v[np.abs(head_v[:, 0] - sym_x) <= max(4.0, 0.45 * stance_half_x)] if len(head_v) else np.zeros((0, 3))
        head_ref = head_mid if len(head_mid) >= 6 else head_v
        if len(head_ref) >= 6:
            z_head = float(np.percentile(head_ref[:, 2], 55))
            y_head = float(np.percentile(head_ref[:, 1], 82))
            y_snout = float(np.percentile(head_ref[:, 1], 5))
            snout_v = head_ref[head_ref[:, 1] <= y_snout + 0.05 * Ly]
            z_snout = float(np.median(snout_v[:, 2])) if len(snout_v) >= 3 else (z_head - 0.02 * Lz)
            # Keep snout tip slightly inside the nose volume
            y_snout = min(y_head - 0.02 * Ly, y_snout + 0.01 * Ly)
        else:
            z_head = z0 + 0.78 * Lz
            y_head = y0 + 0.18 * Ly
            y_snout = y0 + 0.04 * Ly
            z_snout = z_head - 0.02 * Lz

        # Detect actual ear vertices above the head on the +X side when present
        ear_v = head_v[(head_v[:, 0] > sym_x + 0.03 * ext[0]) & (head_v[:, 2] >= z_head + 0.06 * Lz)] if len(head_v) else np.zeros((0, 3))
        if len(ear_v) >= 4:
            ear_top_idx = int(np.argmax(ear_v[:, 2]))
            ear_tip_l = ear_v[ear_top_idx].astype(np.float64).copy()
            ear_base_v = ear_v[ear_v[:, 2] <= float(np.percentile(ear_v[:, 2], 30))]
            ear_l = np.median(ear_base_v, axis=0).astype(np.float64) if len(ear_base_v) else np.array([ear_tip_l[0] * 0.7, ear_tip_l[1], z_head + 0.08 * Lz])
        else:
            ear_l = np.array([sym_x + 0.12 * ext[0], y_head + 0.02 * Ly, min(z1 - 0.04 * Lz, z_head + 0.12 * Lz)], dtype=np.float64)
            ear_tip_l = np.array([sym_x + 0.16 * ext[0], y_head + 0.02 * Ly, z1 - 0.02 * Lz], dtype=np.float64)

        pins: Dict[str, np.ndarray] = {
            "chin": np.array([sym_x, y_head, z_head], dtype=np.float64),
            "head_top": np.array([sym_x, y_snout, z_snout], dtype=np.float64),
            "ear_l": ear_l,
            "ear_tip_l": ear_tip_l,
        }
        return mirror_side_landmarks(pins, ctx.symmetry_axis, sym_x)
