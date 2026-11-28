"""
AI-Toolkit CAD Package.
A modular, high-performance 3D CAD engine for parametric modeling, procedural generation,
signed distance fields, interactive viewport rendering, and dynamic scene authoring.
"""

from __future__ import annotations

from .version import __version__, VERSION

# Re-export subpackages
from . import core
from . import scene
from . import skills


# Base scene authoring & dynamic loader
from .scene.base import BaseScene, EmptyScene, ErrorScene
from .scene.loader import (
    SceneEntry,
    SceneLoader,
    load_scene_from_file,
    discover_scenes,
    resolve_scene,
)

# Geometry primitives & entities
from .core.geometry import (
    MeshObject,
    ObjectGroup,
    ObjectsGroup,
    CADPart,
    CADAssembly,
    Bone,
    SkinBinding,
    SkinnedMesh,
    OriginMode,
    CSGOperation,
    DecimateMethod,
    SimplifierBackend,
    STLHelper,
)
from .core.primitives import (
    BoxModel,
    SphereModel,
    CylinderModel,
    CapsuleModel,
    ConeModel,
    TorusModel,
    MIN_DIMENSION,
    MIN_PRIMITIVE_DIMENSION,
    WedgeModel,
    RegularPrismModel,
    PolylineModel,
    TextModel,
)

# Parametric modeling & operations
from .core.modeling import (
    WorkPlane,
    Sketch2D,
    ExtrusionModel,
    RevolveModel,
    SweepModel,
    LoftModel,
    linear_pattern,
    circular_pattern,
    mirror_object,
    align_objects,
    FeatureTree,
    MeshSimplifier,
    mesh_boolean,
)

# Procedural SDF & meshing
from .core.sdf import (
    SDFModel,
    SDFGroup,
    SDFOps,
    SDFMesher,
    merge_to_sdf_group,
)

# Collaborative Auto-Rigging & IK
from .core.rigging import (
    STANDARD_GUIDE_PINS,
    RigGuideSet,
    AutoRigResult,
    auto_detect_humanoid_guides,
    build_rig_from_guides,
    auto_rig_humanoid,
    solve_two_bone_ik,
    solve_fabrik_ik,
)

# In-memory & file saving tools
from .save import save_scene, save_to_memory
from .core.io import CADExporter, CADLoader

__all__ = [
    # Metadata
    "__version__",
    "VERSION",
    # Subpackages
    "core",
    "scene",
    "skills",
    # Save & Export
    "save_scene",
    "save_to_memory",
    "CADExporter",
    "CADLoader",
    # Scene interfaces & loading
    "BaseScene",
    "EmptyScene",
    "ErrorScene",
    "SceneEntry",
    "SceneLoader",
    "load_scene_from_file",
    "discover_scenes",
    "resolve_scene",
    # Geometry entities & enums
    "MeshObject",
    "ObjectGroup",
    "ObjectsGroup",
    "CADPart",
    "CADAssembly",
    "Bone",
    "SkinBinding",
    "SkinnedMesh",
    "OriginMode",
    "CSGOperation",
    "DecimateMethod",
    "SimplifierBackend",
    "STLHelper",
    # Primitives
    "BoxModel",
    "SphereModel",
    "CylinderModel",
    "CapsuleModel",
    "ConeModel",
    "TorusModel",
    "MIN_DIMENSION",
    "MIN_PRIMITIVE_DIMENSION",
    "WedgeModel",
    "RegularPrismModel",
    "PolylineModel",
    "TextModel",
    # Modeling & operations
    "WorkPlane",
    "Sketch2D",
    "ExtrusionModel",
    "RevolveModel",
    "SweepModel",
    "LoftModel",
    "linear_pattern",
    "circular_pattern",
    "mirror_object",
    "align_objects",
    "FeatureTree",
    "MeshSimplifier",
    "mesh_boolean",
    # SDF
    "SDFModel",
    "SDFGroup",
    "SDFOps",
    "SDFMesher",
    "merge_to_sdf_group",
    # Rigging & Auto-Rigging
    "STANDARD_GUIDE_PINS",
    "RigGuideSet",
    "AutoRigResult",
    "auto_detect_humanoid_guides",
    "build_rig_from_guides",
    "auto_rig_humanoid",
    "solve_two_bone_ik",
    "solve_fabrik_ik",
]

