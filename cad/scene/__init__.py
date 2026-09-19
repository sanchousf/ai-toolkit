"""
Scene Package.
Provides the BaseScene authoring interface, universal SceneLoader for loading scenes
from anywhere on disk, and public CAD modeling primitives for scene authors.
"""

from .base import BaseScene, EmptyScene, ErrorScene
from .mock_ui import MockDearPyGui, UIControlRecord, headless_ui
from .loader import (
    SceneEntry,
    SceneLoader,
    load_scene_from_file,
    discover_scenes,
    resolve_scene,
)

# Re-export primary CAD modeling entities for convenient scene authoring
try:
    from ..core.geometry import (
        MeshObject,
        ObjectGroup,
        ObjectsGroup,
        CADPart,
        CADAssembly,
        OriginMode,
        CSGOperation,
    )
    from ..core.primitives import (
        BoxModel,
        SphereModel,
        CylinderModel,
        CapsuleModel,
        ConeModel,
        TorusModel,
        WedgeModel,
        RegularPrismModel,
        PolylineModel,
        TextModel,
    )
    from ..core.modeling import (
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
        mesh_boolean,
    )
    from ..core.sdf import (
        SDFModel,
        SDFGroup,
        SDFOps,
    )
    from ..core.io import CADExporter
except (ImportError, ValueError):
    try:
        from core.geometry import (
            MeshObject,
            ObjectGroup,
            ObjectsGroup,
            CADPart,
            CADAssembly,
            OriginMode,
            CSGOperation,
        )
        from core.primitives import (
            BoxModel,
            SphereModel,
            CylinderModel,
            CapsuleModel,
            ConeModel,
            TorusModel,
            WedgeModel,
            RegularPrismModel,
            PolylineModel,
            TextModel,
        )
        from core.modeling import (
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
            mesh_boolean,
        )
        from core.sdf import (
            SDFModel,
            SDFGroup,
            SDFOps,
        )
        from core.io import CADExporter
    except ImportError:
        pass

__all__ = [
    "BaseScene",
    "EmptyScene",
    "ErrorScene",
    "MockDearPyGui",
    "UIControlRecord",
    "headless_ui",
    "SceneEntry",
    "SceneLoader",
    "load_scene_from_file",
    "discover_scenes",
    "resolve_scene",
    # Modeling entities re-exported for scene authors
    "CADExporter",
    "MeshObject",
    "ObjectGroup",
    "ObjectsGroup",
    "CADPart",
    "CADAssembly",
    "OriginMode",
    "CSGOperation",
    "BoxModel",
    "SphereModel",
    "CylinderModel",
    "CapsuleModel",
    "ConeModel",
    "TorusModel",
    "WedgeModel",
    "RegularPrismModel",
    "PolylineModel",
    "TextModel",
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
    "mesh_boolean",
    "SDFModel",
    "SDFGroup",
    "SDFOps",
]
