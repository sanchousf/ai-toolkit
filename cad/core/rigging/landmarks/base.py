"""
Base classes, context, and self-registering registry for Auto-Rig Landmark Detectors.

To add a new built-in landmark detector, drop a new module into
``cad/core/rigging/landmarks/`` containing a subclass of ``BaseLandmarkDetector``
with a unique ``profile`` class attribute — it will be auto-discovered and
registered automatically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Set, Tuple, Union
import numpy as np

from ..templates import RigTemplate


def mirror_side_landmarks(
    pins: Dict[str, np.ndarray],
    sym_axis: int,
    sym_center: float,
) -> Dict[str, np.ndarray]:
    """Return a copy of ``pins`` with every ``*_l`` pin mirrored across ``sym_axis`` to ``*_r``."""
    out = dict(pins)
    ax = int(sym_axis)
    for k, v in list(pins.items()):
        if k.endswith("_l"):
            mir = np.asarray(v, dtype=np.float64).copy()
            mir[ax] = 2.0 * float(sym_center) - mir[ax]
            out[k[:-2] + "_r"] = mir
    return out


@dataclass
class LandmarkContext:
    """Geometry, template, and multi-profile context passed to Landmark Detectors."""

    mesh_or_group: Any
    meshes: List[Any]
    primary_mesh: Any
    all_v: np.ndarray
    all_f: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    height_mm: float
    symmetry_axis: int
    symmetry_center: float
    detect_eyes: bool
    detect_fingers: bool
    template: RigTemplate
    target_nodes: Set[str] = field(default_factory=set)
    existing_landmarks: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_sandbox_dict(self) -> Dict[str, Any]:
        """Serialize lightweight numeric metadata for sandboxed scene landmark detectors."""
        return {
            "bbox_min": [float(x) for x in self.bbox_min],
            "bbox_max": [float(x) for x in self.bbox_max],
            "height_mm": float(self.height_mm),
            "symmetry_axis": int(self.symmetry_axis),
            "symmetry_center": float(self.symmetry_center),
            "detect_eyes": bool(self.detect_eyes),
            "detect_fingers": bool(self.detect_fingers),
            "target_nodes": sorted(self.target_nodes),
            "existing_landmarks": {
                k: [round(float(x), 4) for x in v]
                for k, v in self.existing_landmarks.items()
            },
            "template": self.template.to_dict(),
        }


LandmarkDetectorCallable = Callable[[LandmarkContext], Dict[str, Any]]
LANDMARK_DETECTORS: Dict[str, Union["BaseLandmarkDetector", LandmarkDetectorCallable]] = {}


def register_landmark_detector(
    profile: str,
    detector: Union["BaseLandmarkDetector", type, LandmarkDetectorCallable],
) -> None:
    """
    Register a custom mesh landmark detector for a ``landmark_profile`` name.

    ``detector`` may be:
      - a ``BaseLandmarkDetector`` subclass (instantiated automatically),
      - a ``BaseLandmarkDetector`` instance, or
      - a plain callable ``fn(ctx: LandmarkContext) -> Dict[str, Sequence[float]]``.
    """
    key = str(profile).strip().lower()
    if not key:
        raise ValueError("Landmark detector profile name cannot be empty.")
    if isinstance(detector, type) and issubclass(detector, BaseLandmarkDetector):
        detector = detector()
    LANDMARK_DETECTORS[key] = detector


class BaseLandmarkDetector(ABC):
    """
    Abstract base class for self-registering Auto-Rig Landmark Detectors.

    Concrete subclasses that define a non-empty ``profile`` automatically register
    themselves in ``LANDMARK_DETECTORS`` on class creation.
    """

    profile: ClassVar[str] = ""
    aliases: ClassVar[Tuple[str, ...]] = ()
    priority: ClassVar[int] = 50

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        prof = str(getattr(cls, "profile", "") or "").strip().lower()
        if not prof or getattr(cls, "__abstractmethods__", None):
            return
        inst = cls()
        LANDMARK_DETECTORS[prof] = inst
        for al in getattr(cls, "aliases", ()) or ():
            al_k = str(al).strip().lower()
            if al_k:
                LANDMARK_DETECTORS[al_k] = inst

    def __call__(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        return self.detect(ctx)

    @abstractmethod
    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        """Analyze ``ctx`` and return a dict of ``{pin_name: xyz}`` landmarks."""
        raise NotImplementedError


class CompositeLandmarkDetector(BaseLandmarkDetector):
    """
    Detector that composes a sequence of part-level landmark detectors in order,
    feeding each part's output into ``ctx.existing_landmarks`` for the next part.
    """

    parts: ClassVar[Tuple[str, ...]] = ()

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        merged: Dict[str, np.ndarray] = {}
        orig_existing = dict(ctx.existing_landmarks)
        try:
            for part_prof in self.parts:
                det = LANDMARK_DETECTORS.get(part_prof)
                if det is None:
                    continue
                ctx.existing_landmarks = {**orig_existing, **merged}
                res = det(ctx)
                if isinstance(res, dict):
                    for k, v in res.items():
                        if v is not None:
                            merged[str(k).strip().lower()] = np.asarray(v, dtype=np.float64).reshape(3)
        finally:
            ctx.existing_landmarks = orig_existing
        return merged
