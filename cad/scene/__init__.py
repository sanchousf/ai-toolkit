"""
Scene Package.
Provides the BaseScene authoring interface, universal SceneLoader for loading scenes
from anywhere on disk, and public CAD modeling primitives for scene authors.
"""

from .base import BaseScene, CadScene, EmptyScene, ErrorScene, ModelWrapperScene
from .mock_ui import MockDearPyGui, UIControlRecord, headless_ui
from .cache import GeometryCache, memoize_geometry
from .loader import (
    SceneEntry,
    SceneLoader,
    load_scene_from_file,
    load_scene_from_code,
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
        CavityAlgorithm,
        Vector3,
        Axis,
        FileModel,
        MeshFileModel,
        SceneFileModel,
        FileGroupModel,
        FileObject,
        MeshFileObject,
        SceneModel,
        SceneObject,
        FileGroup,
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
        Assembly,
        CADAssembly,
    )
    from ..core.sdf import (
        SDFModel,
        SDFGroup,
        SDFOps,
        SDFOperation,
        OperationBase,
        UnionOp,
        DifferenceOp,
        IntersectionOp,
        SolidifyOp,
        SolidifyOperation,
        CavitiesOp,
        CavityOperation,
        PlugOp,
        PlugOperation,
        SmoothUnionOp,
        SmoothDifferenceOp,
        SmoothIntersectionOp,
        TriangleMeshSDF,
        compute_mesh_sdf,
    )
    from ..core.io import CADExporter
    from ..core.introspection import (
        get_primitives_schema,
        get_operations_schema,
        get_schema_for_type,
        generate_scene_template,
    )
    try:
        from ..save import save_scene, save_to_memory
    except (ImportError, ValueError):
        try:
            from save import save_scene, save_to_memory
        except ImportError:
            save_scene = None  # type: ignore
            save_to_memory = None  # type: ignore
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
            CavityAlgorithm,
            Vector3,
            Axis,
            FileModel,
            MeshFileModel,
            SceneFileModel,
            FileGroupModel,
            FileObject,
            MeshFileObject,
            SceneModel,
            SceneObject,
            FileGroup,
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
            Assembly,
            CADAssembly,
        )
        from core.sdf import (
            SDFModel,
            SDFGroup,
            SDFOps,
            SDFOperation,
            OperationBase,
            UnionOp,
            DifferenceOp,
            IntersectionOp,
            SolidifyOp,
            SolidifyOperation,
            CavitiesOp,
            CavityOperation,
            PlugOp,
            PlugOperation,
            SmoothUnionOp,
            SmoothDifferenceOp,
            SmoothIntersectionOp,
            TriangleMeshSDF,
            compute_mesh_sdf,
        )
        from core.io import CADExporter
        from core.introspection import (
            get_primitives_schema,
            get_operations_schema,
            get_schema_for_type,
            generate_scene_template,
        )
    except ImportError:
        pass

__all__ = [
    "BaseScene",
    "CadScene",
    "EmptyScene",
    "ErrorScene",
    "ModelWrapperScene",
    "MockDearPyGui",
    "UIControlRecord",
    "headless_ui",
    "SceneEntry",
    "SceneLoader",
    "load_scene_from_file",
    "load_scene_from_code",
    "discover_scenes",
    "resolve_scene",
    # Introspection
    "get_primitives_schema",
    "get_operations_schema",
    "get_schema_for_type",
    "generate_scene_template",
    # Modeling entities re-exported for scene authors
    "CADExporter",
    "MeshObject",
    "ObjectGroup",
    "ObjectsGroup",
    "CADPart",
    "Assembly",
    "CADAssembly",
    "OriginMode",
    "CSGOperation",
    "Vector3",
    "Axis",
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
    "SDFOperation",
    "OperationBase",
    "UnionOp",
    "DifferenceOp",
    "IntersectionOp",
    "SolidifyOp",
    "SolidifyOperation",
    "CavitiesOp",
    "CavityOperation",
    "PlugOp",
    "PlugOperation",
    "SmoothUnionOp",
    "SmoothDifferenceOp",
    "SmoothIntersectionOp",
    "TriangleMeshSDF",
    "compute_mesh_sdf",
    "FileModel",
    "MeshFileModel",
    "SceneFileModel",
    "FileGroupModel",
    "FileObject",
    "MeshFileObject",
    "SceneModel",
    "SceneObject",
    "FileGroup",
    # In-memory save tool
    "save_scene",
    "save_to_memory",
]
