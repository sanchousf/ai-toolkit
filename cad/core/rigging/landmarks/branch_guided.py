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
        res = match_template_to_branch_tree(
            ctx.template,
            tree,
            existing_landmarks=ctx.existing_landmarks,
            height_mm=ctx.height_mm,
            symmetry_axis=ctx.symmetry_axis,
            symmetry_center=ctx.symmetry_center,
            branch_claims_out=claims,
        )
        ctx.metadata["_branch_claims"] = claims
        return res
