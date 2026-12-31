"""
Universal Root-Outward Geodesic Branch-Guided Landmark Detector (profile ``'branch_guided'``).

Works for arbitrary branching topologies (radial "ball of arms", Nico Robin sprouting
limbs, multi-armed hybrids, tentacles, wings, scorpion tails, spider legs, hydras) by
extracting a geodesic voxel Reeb graph and matching the template outward from the root.
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np

from ..branch_tree import (
    GeodesicBranchTree,
    build_geodesic_branch_tree,
    match_template_to_branch_tree,
)
from .base import BaseLandmarkDetector, LandmarkContext


def _estimate_biped_pelvis_root(ctx: LandmarkContext) -> Optional[np.ndarray]:
    """
    When the template root has both upward trunk children (dz > 0) and downward leg
    children (dz < 0) — e.g. a wyvern, dinosaur, or biped — anchor the geodesic root
    at the midline lower-torso / leg-merge junction instead of the widest chest voxel.
    """
    tpl = ctx.template
    rkey = tpl.root
    if not rkey or rkey not in tpl.nodes:
        return None
    children = tpl.children_of(rkey)
    has_up = False
    down_legs = 0
    for c in children:
        nd_c = tpl.nodes[c]
        ro_c = nd_c.rel_offset
        if ro_c is None:
            continue
        if ro_c[2] > 0.03:
            has_up = True
        if nd_c.side in ("l", "r") and ro_c[2] < -0.01:
            down_legs += 1
    if not (has_up and down_legs >= 2):
        return None

    all_v = ctx.all_v
    if len(all_v) < 20:
        return None
    z0 = float(ctx.bbox_min[2])
    H = float(ctx.height_mm)
    Ly = max(float(ctx.bbox_max[1] - ctx.bbox_min[1]), 1.0)
    sym_x = float(ctx.symmetry_center)

    # Locate the leg Y-band from low-Z lateral vertices so a low-hanging midline tail
    # (e.g. wyvern/dinosaur tail behind the legs) cannot hijack the leg-merge crotch scan.
    low_lat = all_v[
        (all_v[:, 2] <= z0 + 0.22 * H)
        & (np.abs(all_v[:, 0] - sym_x) > max(2.0, 0.03 * H))
    ]
    if len(low_lat) >= 6:
        y_legs = float(np.median(low_lat[:, 1]))
    else:
        y_legs = float(0.5 * (ctx.bbox_min[1] + ctx.bbox_max[1]))
    y_band_tol = max(12.0, 0.18 * Ly)

    # Scan Z-bands in [0.12H, 0.58H] within the leg Y-band for the lowest Z where midline
    # vertices appear (leg merge / crotch).
    z_crotch = z0 + 0.34 * H
    n_bands = 16
    band_edges = np.linspace(z0 + 0.12 * H, z0 + 0.58 * H, n_bands + 1)
    mid_tol = max(4.0, 0.04 * H)
    for bi in range(n_bands):
        zlo, zhi = float(band_edges[bi]), float(band_edges[bi + 1])
        band = all_v[
            (all_v[:, 2] >= zlo)
            & (all_v[:, 2] <= zhi)
            & (np.abs(all_v[:, 1] - y_legs) <= y_band_tol)
        ]
        if len(band) < 4:
            continue
        mid_pts = band[np.abs(band[:, 0] - sym_x) <= mid_tol]
        if len(mid_pts) >= 2:
            z_crotch = 0.5 * (zlo + zhi)
            break

    z_pelvis = z_crotch + 0.06 * H
    pelv_band = all_v[
        (np.abs(all_v[:, 2] - z_pelvis) <= 0.06 * H)
        & (np.abs(all_v[:, 0] - sym_x) <= max(8.0, 0.08 * H))
        & (np.abs(all_v[:, 1] - y_legs) <= y_band_tol)
    ]
    if len(pelv_band) >= 4:
        y_pelvis = float(np.median(pelv_band[:, 1]))
    else:
        y_pelvis = y_legs
    return np.array([sym_x, y_pelvis, z_pelvis], dtype=np.float64)


def get_or_build_branch_tree(
    ctx: LandmarkContext,
    *,
    root_point: Optional[np.ndarray] = None,
    resolution: int = 44,
) -> GeodesicBranchTree:
    """Lazily build and cache a ``GeodesicBranchTree`` on ``ctx.metadata``."""
    tree = ctx.metadata.get("_geodesic_branch_tree")
    if isinstance(tree, GeodesicBranchTree):
        return tree

    if root_point is None:
        for rkey in ctx.template.roots():
            if rkey in ctx.existing_landmarks:
                root_point = np.asarray(ctx.existing_landmarks[rkey], dtype=np.float64)
                break
    if root_point is None:
        root_point = _estimate_biped_pelvis_root(ctx)

    tree = build_geodesic_branch_tree(
        ctx.all_v,
        ctx.all_f,
        root_point=root_point,
        resolution=resolution,
    )
    ctx.metadata["_geodesic_branch_tree"] = tree
    return tree


class BranchGuidedLandmarkDetector(BaseLandmarkDetector):
    """Pose- and direction-agnostic geodesic Reeb-graph landmark detector."""

    profile = "branch_guided"
    aliases = ("geodesic", "reeb", "auto_branch")
    priority = 50

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        tree = get_or_build_branch_tree(ctx)
        claims: Dict[int, str] = {}
        shapes: Dict[str, Dict[str, object]] = {}
        res = match_template_to_branch_tree(
            ctx.template,
            tree,
            existing_landmarks=ctx.existing_landmarks,
            height_mm=ctx.height_mm,
            symmetry_axis=ctx.symmetry_axis,
            symmetry_center=ctx.symmetry_center,
            branch_claims_out=claims,
            branch_shapes_out=shapes,
        )
        ctx.metadata["_branch_claims"] = claims
        ctx.metadata["_branch_shapes"] = shapes
        return res
