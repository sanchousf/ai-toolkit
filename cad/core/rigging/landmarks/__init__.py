"""
Auto-discovering package of modular Auto-Rig Landmark Detectors.

Every sibling ``*.py`` module (excluding ``base.py`` and ``__init__.py``) is imported
automatically on package load so any ``BaseLandmarkDetector`` subclass registers itself
into ``LANDMARK_DETECTORS``.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Dict, List, Optional, Set
import numpy as np

from .base import (
    LANDMARK_DETECTORS,
    BaseLandmarkDetector,
    LandmarkContext,
    LandmarkDetectorCallable,
    register_landmark_detector,
)


def _discover_builtin_detectors() -> None:
    """Import all sibling detector modules so BaseLandmarkDetector subclasses self-register."""
    for mod_info in pkgutil.iter_modules(__path__):
        if mod_info.name.startswith("_") or mod_info.name == "base":
            continue
        importlib.import_module(f"{__name__}.{mod_info.name}")


_discover_builtin_detectors()


def _detector_priority(profile: str) -> int:
    det = LANDMARK_DETECTORS.get(profile)
    return int(getattr(det, "priority", 50)) if det is not None else 50


def detect_landmarks_for_template(
    ctx: LandmarkContext,
    *,
    scene: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """
    Run all landmark detectors required by ``ctx.template`` (supporting mixed / hybrid
    templates where different body parts carry different ``landmark_profile`` values).

    For each distinct profile present in ``ctx.template``:
      1. Collects the exact set of nodes (+ their ``tip_name``s) belonging to that profile.
      2. Queries ``scene.detect_rig_landmarks(profile, ...)`` first (supporting OS-sandboxed
         scenes), then falls back to ``LANDMARK_DETECTORS[profile]``.
      3. Merges ONLY the landmarks corresponding to that profile's nodes so mixed templates
         (e.g. a Centaur combining ``quadruped`` lower body + ``biped`` upper torso) combine
         cleanly without overwriting each other's landmarks.
    """
    tpl = ctx.template

    # Partition template nodes (and their tips) by effective landmark_profile
    profile_nodes: Dict[str, Set[str]] = {}
    for nkey in tpl.topological_order():
        nd = tpl.nodes[nkey]
        prof = nd.landmark_profile or tpl.landmark_profile
        if not prof:
            continue
        p_low = str(prof).strip().lower()
        bucket = profile_nodes.setdefault(p_low, set())
        bucket.add(nkey)
        if nd.tip_name:
            bucket.add(nd.tip_name)

    if not profile_nodes:
        return {}

    # Order profiles by detector priority (base body detectors run before grafted parts)
    ordered_profiles: List[str] = sorted(profile_nodes.keys(), key=_detector_priority)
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

        # Normalize & filter to this profile's nodes (or accept all if single profile)
        single_profile = len(ordered_profiles) == 1
        for k, v in raw.items():
            if v is None:
                continue
            k_low = str(k).strip().lower()
            if single_profile or k_low in wanted:
                merged[k_low] = np.asarray(v, dtype=np.float64).reshape(3)

    return merged


__all__ = [
    "LANDMARK_DETECTORS",
    "BaseLandmarkDetector",
    "LandmarkContext",
    "LandmarkDetectorCallable",
    "register_landmark_detector",
    "detect_landmarks_for_template",
]
