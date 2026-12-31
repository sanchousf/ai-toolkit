from __future__ import annotations

from typing import Sequence

from .auto_rig import (
    STANDARD_GUIDE_PINS,
    AutoRigResult,
    RigGuideSet,
    auto_detect_guides,
    auto_detect_humanoid_guides,
    auto_rig_humanoid,
    build_rig_from_guides,
    match_bones_to_template,
)
from .branch_tree import (
    GeodesicBranchTree,
    MedialNode,
    build_geodesic_branch_tree,
    match_template_to_branch_tree,
)
from .ik import solve_fabrik_ik, solve_two_bone_ik
from .landmarks import (
    LANDMARK_DETECTORS,
    BaseLandmarkDetector,
    CompositeLandmarkDetector,
    LandmarkContext,
    detect_landmarks_for_template,
    register_landmark_detector,
)
from .templates import (
    RIG_TEMPLATES,
    RigTemplate,
    RigTemplateNode,
    TemplateRegistry,
    register_template,
    resolve_template,
    templates,
)

__all__: Sequence[str]
