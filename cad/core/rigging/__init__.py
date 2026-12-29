"""Collaborative Auto-Rigging & Inverse Kinematics subpackage."""

from .auto_rig import (
    STANDARD_GUIDE_PINS,
    RigGuideSet,
    AutoRigResult,
    auto_detect_guides,
    auto_detect_humanoid_guides,
    build_rig_from_guides,
    auto_rig_humanoid,
    match_bones_to_template,
)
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
from .branch_tree import (
    GeodesicBranchTree,
    MedialNode,
    build_geodesic_branch_tree,
    match_template_to_branch_tree,
)
from .ik import solve_two_bone_ik, solve_fabrik_ik

__all__ = [
    "LANDMARK_DETECTORS",
    "BaseLandmarkDetector",
    "CompositeLandmarkDetector",
    "STANDARD_GUIDE_PINS",
    "LandmarkContext",
    "RigGuideSet",
    "AutoRigResult",
    "auto_detect_guides",
    "auto_detect_humanoid_guides",
    "build_rig_from_guides",
    "auto_rig_humanoid",
    "match_bones_to_template",
    "detect_landmarks_for_template",
    "register_landmark_detector",
    "RIG_TEMPLATES",
    "RigTemplate",
    "RigTemplateNode",
    "TemplateRegistry",
    "register_template",
    "resolve_template",
    "templates",
    "GeodesicBranchTree",
    "MedialNode",
    "build_geodesic_branch_tree",
    "match_template_to_branch_tree",
    "solve_two_bone_ik",
    "solve_fabrik_ik",
]
