"""Shared lazy mesh-analysis caches stored on ``LandmarkContext.metadata``."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from ...analysis.anatomy import scan_sections
from .base import LandmarkContext


def get_biped_z_analysis(ctx: LandmarkContext) -> Dict[str, Any]:
    """
    Lazily compute & cache the global Z cross-section scan and core biped metrics
    (crotch Z, neck Z/Y, waist Z/Y, torso half-width, facing sign) so part-level
    detectors (torso, head, leg, arm, fingers) share a single ``scan_sections`` pass.
    """
    cached = ctx.metadata.get("_biped_z_cache")
    if isinstance(cached, dict):
        return cached

    primary_mesh = ctx.primary_mesh
    all_v = ctx.all_v
    bmin = ctx.bbox_min
    bmax = ctx.bbox_max
    H = ctx.height_mm
    z0 = float(bmin[2])
    z1 = float(bmax[2])
    sym_x = float(ctx.symmetry_center)

    z_report = scan_sections(primary_mesh, axis="Z", num_slices=36)
    slices = z_report.slices

    def _slices_in_z(lo_frac: float, hi_frac: float) -> List[Dict[str, Any]]:
        lo_z = z0 + lo_frac * H
        hi_z = z0 + hi_frac * H
        return [s for s in slices if lo_z <= float(s["coord_mm"]) <= hi_z and s["loop_count"] > 0]

    # Crotch Z (highest 2->1 leg merge transition in [0.34H, 0.56H])
    z_crotch = z0 + 0.47 * H
    for tr in z_report.transitions:
        mz = float(tr["midpoint_coord_mm"])
        if z0 + 0.34 * H <= mz <= z0 + 0.56 * H:
            if int(tr["from_loops"]) >= 2 and int(tr["to_loops"]) == 1:
                z_crotch = mz

    # Neck Z (smallest total cross-section area in [0.78H, 0.90H])
    neck_band = _slices_in_z(0.78, 0.90)
    if neck_band:
        neck_slice = min(neck_band, key=lambda s: float(s["total_area_mm2"]))
        z_neck = float(neck_slice["coord_mm"])
        neck_loop = min(neck_slice["loops"], key=lambda lp: abs(float(lp["centroid"][0]) - sym_x))
        y_neck = float(neck_loop["centroid"][1])
    else:
        z_neck = z0 + 0.835 * H
        y_neck = float(0.5 * (bmin[1] + bmax[1]))

    # Torso width at waist (between crotch and chest)
    z_waist = z_crotch + 0.35 * (z_neck - z_crotch)
    waist_band = [s for s in slices if abs(float(s["coord_mm"]) - z_waist) <= 0.05 * H and s["loop_count"] > 0]
    torso_hw = 0.095 * H
    y_waist = y_neck
    if waist_band:
        ws = min(waist_band, key=lambda s: abs(float(s["coord_mm"]) - z_waist))
        mid_loops = [lp for lp in ws["loops"] if float(lp["bounds_min_mm"][0]) <= sym_x <= float(lp["bounds_max_mm"][0])]
        torso_lp = (
            max(mid_loops, key=lambda lp: float(lp["area_mm2"]))
            if mid_loops
            else max(ws["loops"], key=lambda lp: float(lp["area_mm2"]))
        )
        torso_hw = max(0.05 * H, 0.5 * (float(torso_lp["bounds_max_mm"][0]) - float(torso_lp["bounds_min_mm"][0])))
        y_waist = float(torso_lp["centroid"][1])

    # Facing direction (-Y vs +Y) from foot extension below ankle
    foot_verts = all_v[all_v[:, 2] <= z0 + 0.08 * H]
    if len(foot_verts) > 0:
        y_foot_min = float(foot_verts[:, 1].min())
        y_foot_max = float(foot_verts[:, 1].max())
        facing_sign = -1.0 if abs(y_foot_min - y_waist) >= abs(y_foot_max - y_waist) else 1.0
    else:
        facing_sign = -1.0

    # Upper-thigh Y centroid (used by both pelvis and hip_l)
    def _left_leg_centroid(target_z: float, fallback_x: float) -> np.ndarray:
        band = [s for s in slices if abs(float(s["coord_mm"]) - target_z) <= 0.05 * H and s["loop_count"] > 0]
        if band:
            sl = min(band, key=lambda s: abs(float(s["coord_mm"]) - target_z))
            left_lps = [lp for lp in sl["loops"] if float(lp["centroid"][0]) > sym_x + 0.01 * H]
            if left_lps:
                best = max(left_lps, key=lambda lp: float(lp["area_mm2"]))
                return np.asarray(best["centroid"], dtype=np.float64)
        return np.array([sym_x + fallback_x, y_waist, target_z], dtype=np.float64)

    upper_thigh = _left_leg_centroid(z_crotch - 0.02 * H, 0.06 * H)

    info = {
        "slices": slices,
        "z0": z0,
        "z1": z1,
        "H": H,
        "sym_x": sym_x,
        "z_crotch": z_crotch,
        "z_neck": z_neck,
        "y_neck": y_neck,
        "z_waist": z_waist,
        "y_waist": y_waist,
        "torso_hw": torso_hw,
        "facing_sign": facing_sign,
        "upper_thigh": upper_thigh,
        "left_leg_centroid": _left_leg_centroid,
        "slices_in_z": _slices_in_z,
    }
    ctx.metadata["_biped_z_cache"] = info
    ctx.metadata.update({
        "facing_sign_y": facing_sign,
        "crotch_z_mm": round(z_crotch, 3),
        "neck_z_mm": round(z_neck, 3),
    })
    return info


def get_quadruped_analysis(ctx: LandmarkContext) -> Dict[str, Any]:
    """Lazily compute & cache horizontal quadruped body proportions on ``ctx.metadata``."""
    cached = ctx.metadata.get("_quadruped_cache")
    if isinstance(cached, dict):
        return cached

    all_v = ctx.all_v
    bmin = ctx.bbox_min
    bmax = ctx.bbox_max
    ext = np.maximum(bmax - bmin, 1.0)
    sym_x = float(ctx.symmetry_center)
    y0, y1 = float(bmin[1]), float(bmax[1])
    z0, z1 = float(bmin[2]), float(bmax[2])
    Ly = float(ext[1])
    Lz = float(ext[2])

    # Sample leg shafts above the forward-protruding paws (0.15..0.40 Lz) so dense paw
    # geometry never pulls y_front / y_back forward.
    leg_v = all_v[(all_v[:, 2] >= z0 + 0.15 * Lz) & (all_v[:, 2] <= z0 + 0.40 * Lz)]
    if len(leg_v) < 12:
        leg_v = all_v[all_v[:, 2] <= z0 + 0.35 * Lz]
    y_mid = 0.5 * (y0 + y1)
    front_v = leg_v[leg_v[:, 1] < y_mid] if len(leg_v) else np.zeros((0, 3))
    back_v = leg_v[leg_v[:, 1] >= y_mid] if len(leg_v) else np.zeros((0, 3))

    y_front = float(np.median(front_v[:, 1])) if len(front_v) >= 6 else (y0 + 0.30 * Ly)
    y_back = float(np.median(back_v[:, 1])) if len(back_v) >= 6 else (y0 + 0.65 * Ly)

    left_leg_v = leg_v[leg_v[:, 0] > sym_x + 0.02 * ext[0]] if len(leg_v) else np.zeros((0, 3))
    leg_x = float(np.median(left_leg_v[:, 0])) if len(left_leg_v) >= 6 else (sym_x + 0.28 * ext[0])

    # Restrict torso spine height to a narrow midline strip strictly inside the inter-leg
    # corridor (scaled by leg stance width, not wingspan) over the torso Y-span so inner
    # leg shafts cannot drag z_belly downward, then isolate the lower torso barrel
    # [z_belly, z_belly + 2.6 * stance_half_x] so dense dorsal heads/wings/saddles
    # (e.g. Chimera's goat head) cannot skew percentiles upward.
    stance_half_x = max(4.0, abs(leg_x - sym_x))
    mid_half_x = min(4.0, max(2.0, 0.35 * stance_half_x))
    mid_torso_v = all_v[
        (all_v[:, 1] >= y_front)
        & (all_v[:, 1] <= y_back)
        & (np.abs(all_v[:, 0] - sym_x) <= mid_half_x)
        & (all_v[:, 2] >= z0 + 0.25 * Lz)
    ]
    if len(mid_torso_v) < 4:
        mid_half_x = min(9.0, max(4.0, 0.60 * stance_half_x))
        mid_torso_v = all_v[
            (all_v[:, 1] >= y_front)
            & (all_v[:, 1] <= y_back)
            & (np.abs(all_v[:, 0] - sym_x) <= mid_half_x)
            & (all_v[:, 2] >= z0 + 0.25 * Lz)
        ]

    def _barrel_center_z(pts: np.ndarray, fallback: float) -> float:
        if len(pts) < 4:
            return fallback
        zb = float(np.min(pts[:, 2]))
        brl = pts[pts[:, 2] <= zb + 2.6 * stance_half_x]
        if len(brl) >= 4:
            return 0.5 * (float(np.min(brl[:, 2])) + float(np.max(brl[:, 2])))
        return zb + 1.2 * stance_half_x

    if len(mid_torso_v) >= 4:
        z_body = _barrel_center_z(mid_torso_v, z0 + 0.56 * Lz)
    else:
        torso_v = all_v[(all_v[:, 1] >= y_front) & (all_v[:, 1] <= y_back) & (all_v[:, 2] >= z0 + 0.30 * Lz)]
        z_body = float(np.median(torso_v[:, 2])) if len(torso_v) >= 10 else (z0 + 0.56 * Lz)

    torso_span = max(4.0, abs(y_back - y_front))
    back_band = mid_torso_v[mid_torso_v[:, 1] >= y_back - 0.30 * torso_span] if len(mid_torso_v) else np.zeros((0, 3))
    front_band = mid_torso_v[mid_torso_v[:, 1] <= y_front + 0.30 * torso_span] if len(mid_torso_v) else np.zeros((0, 3))
    z_body_back = _barrel_center_z(back_band, z_body)
    z_body_front = _barrel_center_z(front_band, z_body + 0.03 * Lz)

    info = {
        "ext": ext,
        "sym_x": sym_x,
        "y0": y0,
        "y1": y1,
        "z0": z0,
        "z1": z1,
        "Ly": Ly,
        "Lz": Lz,
        "y_front": y_front,
        "y_back": y_back,
        "leg_x": leg_x,
        "stance_half_x": stance_half_x,
        "z_body": z_body,
        "z_body_back": z_body_back,
        "z_body_front": z_body_front,
    }
    ctx.metadata["_quadruped_cache"] = info
    return info
