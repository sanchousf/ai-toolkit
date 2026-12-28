"""Collaborative Auto-Rigging & Inverse Kinematics subpackage."""

from .auto_rig import (
    STANDARD_GUIDE_PINS,
    RigGuideSet,
    AutoRigResult,
    auto_detect_humanoid_guides,
    build_rig_from_guides,
    auto_rig_humanoid,
    match_bones_to_template,
)
from .templates import (
    RIG_TEMPLATES,
    RigTemplate,
    RigTemplateNode,
    TemplateRegistry,
    resolve_template,
    templates,
)
from .ik import solve_two_bone_ik, solve_fabrik_ik

__all__ = [
    "STANDARD_GUIDE_PINS",
    "RigGuideSet",
    "AutoRigResult",
    "auto_detect_humanoid_guides",
    "build_rig_from_guides",
    "auto_rig_humanoid",
    "match_bones_to_template",
    "RIG_TEMPLATES",
    "RigTemplate",
    "RigTemplateNode",
    "TemplateRegistry",
    "resolve_template",
    "templates",
    "solve_two_bone_ik",
    "solve_fabrik_ik",
]
