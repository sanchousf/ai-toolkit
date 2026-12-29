"""
Auto-discovering package of modular, composable Auto-Rig Landmark Detectors.

Every sibling ``*.py`` module (excluding ``base.py``, ``__init__.py``, and private
``_*.py`` helpers) is imported automatically on package load so any
``BaseLandmarkDetector`` subclass registers itself into ``LANDMARK_DETECTORS``.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Dict, List, Optional, Set
import numpy as np

from .base import (
    LANDMARK_DETECTORS,
    BaseLandmarkDetector,
    CompositeLandmarkDetector,
    LandmarkContext,
    LandmarkDetectorCallable,
    mirror_side_landmarks,
    register_landmark_detector,
)


def _discover_builtin_detectors() -> None:
    """Import all sibling detector modules so BaseLandmarkDetector subclasses self-register."""
    for mod_info in pkgutil.iter_modules(__path__):
        if mod_info.name.startswith("_") or mod_info.name == "base":
            continue
        importlib.import_module(f"{__name__}.{mod_info.name}")


_discover_builtin_detectors()

# Exact set of built-in profile names discovered from cad/core/rigging/landmarks/.
# Used by BaseScene.detect_rig_landmarks so built-in detectors run in the host
# process (sharing scan/branch-tree caches) while custom scene detectors run in-sandbox.
BUILTIN_LANDMARK_PROFILES: Set[str] = set(LANDMARK_DETECTORS.keys())


def detect_landmarks_for_template(
    ctx: LandmarkContext,
    *,
    scene: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """
    Run all landmark detectors required by ``ctx.template`` in **template topological
    (parent-before-child) order**, supporting both part-level composition (e.g.
    ``biped_torso`` -> ``biped_arm`` -> ``hand_fingers``) and mixed/hybrid templates
    (e.g. a Centaur combining ``quadruped_*`` lower body + ``biped_*`` upper torso).

    For each distinct profile present in ``ctx.template``:
      1. Collects the exact set of nodes (+ their ``tip_name``s) belonging to that profile.
      2. Queries ``scene.detect_rig_landmarks(profile, ...)`` first (supporting OS-sandboxed
         scenes), then falls back to ``LANDMARK_DETECTORS[profile]``.
      3. Merges ONLY the landmarks corresponding to that profile's nodes so mixed templates
         combine cleanly without overwriting each other's landmarks, while passing already
         detected parent landmarks via ``ctx.existing_landmarks``.
    """
    tpl = ctx.template

    # Partition template nodes (and their tips) by effective landmark_profile in
    # topological (parent-before-child) order so parent part detectors always run first.
    # Nodes without an explicit specialized profile default to 'branch_guided'.
    profile_nodes: Dict[str, Set[str]] = {}
    ordered_profiles: List[str] = []
    for nkey in tpl.topological_order():
        nd = tpl.nodes[nkey]
        prof = nd.landmark_profile or tpl.landmark_profile or "branch_guided"
        p_low = str(prof).strip().lower()
        if p_low not in profile_nodes:
            profile_nodes[p_low] = set()
            ordered_profiles.append(p_low)
        bucket = profile_nodes[p_low]
        bucket.add(nkey)
        if nd.tip_name:
            bucket.add(nd.tip_name)

    if not ordered_profiles:
        return {}

    # If both specialized detectors AND 'branch_guided' are present, run 'branch_guided'
    # last (unless it owns the template root) so specialized detectors pre-anchor & claim
    # their limbs before branch_guided traces the remaining branches.
    root_prof = None
    if tpl.root and tpl.root in tpl.nodes:
        root_prof = (tpl.nodes[tpl.root].landmark_profile or tpl.landmark_profile or "branch_guided").strip().lower()
    if "branch_guided" in ordered_profiles and len(ordered_profiles) > 1 and root_prof != "branch_guided":
        ordered_profiles.remove("branch_guided")
        ordered_profiles.append("branch_guided")

    merged: Dict[str, np.ndarray] = {}

    for prof in ordered_profiles:
        wanted = profile_nodes[prof]
        ctx.target_nodes = set(wanted)
        ctx.existing_landmarks = dict(merged)

        raw: Optional[Dict[str, Any]] = None
        if scene is not None and hasattr(scene, "detect_rig_landmarks"):
            try:
                raw = scene.detect_rig_landmarks(prof, ctx.to_sandbox_dict())
            except Exception:
                raw = None

        if raw is None:
            det = LANDMARK_DETECTORS.get(prof)
            if det is not None:
                raw = det(ctx)

        if not isinstance(raw, dict):
            continue

        single_profile = len(ordered_profiles) == 1
        for k, v in raw.items():
            if v is None:
                continue
            k_low = str(k).strip().lower()
            if single_profile or k_low in wanted:
                merged[k_low] = np.asarray(v, dtype=np.float64).reshape(3)

    return merged


__all__ = [
    "BUILTIN_LANDMARK_PROFILES",
    "LANDMARK_DETECTORS",
    "BaseLandmarkDetector",
    "CompositeLandmarkDetector",
    "LandmarkContext",
    "LandmarkDetectorCallable",
    "mirror_side_landmarks",
    "register_landmark_detector",
    "detect_landmarks_for_template",
]
