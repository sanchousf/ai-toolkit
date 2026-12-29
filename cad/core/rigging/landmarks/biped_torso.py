"""Bipedal torso (pelvis, spine, chest, neck) landmark detector (profile ``'biped_torso'``)."""

from __future__ import annotations

from typing import Dict
import numpy as np

from ._scan_cache import get_biped_z_analysis
from .base import BaseLandmarkDetector, LandmarkContext


class BipedTorsoLandmarkDetector(BaseLandmarkDetector):
    """Detects bipedal spine landmarks (``pelvis``, ``spine``, ``chest``, ``neck``)."""

    profile = "biped_torso"
    priority = 20

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_biped_z_analysis(ctx)
        all_v = ctx.all_v
        H = info["H"]
        sym_x = info["sym_x"]
        z_crotch = info["z_crotch"]
        z_neck = info["z_neck"]
        y_neck = info["y_neck"]
        y_waist = info["y_waist"]
        torso_hw = info["torso_hw"]
        upper_thigh = info["upper_thigh"]

        # Hybrid case: if pelvis isn't targeted and a parent chest/spine already exists
        # (e.g., Centaur grafting humanoid upper torso onto quadruped chest)
        if "pelvis" not in ctx.target_nodes and "chest" in ctx.existing_landmarks:
            base_chest = np.asarray(ctx.existing_landmarks["chest"], dtype=np.float64)
            z_top = float(ctx.bbox_max[2])
            span_z = max(0.15 * H, z_top - float(base_chest[2]))
            upper_chest = np.array([sym_x, float(base_chest[1]), float(base_chest[2]) + 0.35 * span_z], dtype=np.float64)
            upper_neck = np.array([sym_x, float(base_chest[1]), float(base_chest[2]) + 0.62 * span_z], dtype=np.float64)
            out: Dict[str, np.ndarray] = {"neck": upper_neck}
            for k in ctx.target_nodes:
                if k.startswith("chest"):
                    out[k] = upper_chest
            return out

        z_hip = z_crotch + 0.032 * H
        pelvis = np.array([sym_x, upper_thigh[1] + 0.002 * H, z_hip - 0.003 * H], dtype=np.float64)

        z_chest = z_neck - 0.055 * H
        z_spine = pelvis[2] + 0.52 * (z_chest - pelvis[2])

        chest_v = all_v[(np.abs(all_v[:, 2] - z_chest) <= 0.025 * H) & (np.abs(all_v[:, 0] - sym_x) <= torso_hw)]
        y_chest = float(np.median(chest_v[:, 1])) if len(chest_v) > 0 else y_neck
        spine_v = all_v[(np.abs(all_v[:, 2] - z_spine) <= 0.025 * H) & (np.abs(all_v[:, 0] - sym_x) <= torso_hw)]
        y_spine = float(np.median(spine_v[:, 1])) if len(spine_v) > 0 else y_waist

        return {
            "pelvis": pelvis,
            "spine": np.array([sym_x, y_spine, z_spine], dtype=np.float64),
            "chest": np.array([sym_x, y_chest, z_chest], dtype=np.float64),
            "neck": np.array([sym_x, y_neck, z_neck], dtype=np.float64),
        }
