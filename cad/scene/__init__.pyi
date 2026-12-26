from typing import Dict, Any, Optional, Type, Callable, List, Tuple, Sequence, Union
from pathlib import Path
from .base import (
    BaseScene as BaseScene,
    CadScene as CadScene,
    EmptyScene as EmptyScene,
    ErrorScene as ErrorScene,
    ModelWrapperScene as ModelWrapperScene,
    bind_scene_progress_callback as bind_scene_progress_callback,
    report_scene_progress as report_scene_progress,
)
from .ui import SceneUI as SceneUI
from .mock_ui import MockDearPyGui, UIControlRecord, headless_ui
from .cache import GeometryCache as GeometryCache, memoize_geometry as memoize_geometry
from .loader import SceneEntry, SceneLoader, load_scene_from_file, load_scene_from_code, discover_scenes, resolve_scene
from ..core.geometry.object import MeshObject
from ..core.geometry.object_group import ObjectGroup, ObjectsGroup
from ..core.geometry.part import CADPart, CADAssembly
from ..core.geometry.bone import Bone as Bone
from ..core.geometry.skinning import (
    SkinBinding as SkinBinding,
    SkinMethod as SkinMethod,
    SkinnedMesh as SkinnedMesh,
    compute_bone_weights as compute_bone_weights,
)
from ..core.geometry.enums import OriginMode, CSGOperation, EvaluationPath
from ..core.brep import (
    HAS_OCP as HAS_OCP,
    BRepObject as BRepObject,
    BRepPoint as BRepPoint,
    BRepEdge as BRepEdge,
    BRepPlane as BRepPlane,
    mesh_to_brep as mesh_to_brep,
)
from ..core.primitives import (
    BoxModel as BoxModel,
    RoundedBoxModel as RoundedBoxModel,
    SphereModel as SphereModel,
    CylinderModel as CylinderModel,
    CapsuleModel as CapsuleModel,
    ConeModel as ConeModel,
    TorusModel as TorusModel,
    WedgeModel as WedgeModel,
    RegularPrismModel as RegularPrismModel,
    PolylineModel as PolylineModel,
    TextModel as TextModel,
)
from ..core.primitives.heightfield import (
    HeightfieldModel as HeightfieldModel,
)
from ..core.presets import (
    TerrainModel as TerrainModel,
    RockModel as RockModel,
)
from ..core.noise_generator import (
    NoiseGenerator as NoiseGenerator,
    PerlinNoise as PerlinNoise,
    SimplexNoise as SimplexNoise,
    ValueNoise as ValueNoise,
    VoronoiNoise as VoronoiNoise,
    RadialVoronoiNoise as RadialVoronoiNoise,
    FBMNoise as FBMNoise,
    WhiteNoise as WhiteNoise,
    CompositeNoise as CompositeNoise,
)
from ..core.modeling.sketch import Sketch2D as Sketch2D
from ..core.modeling.operations import (
    ExtrusionModel as ExtrusionModel,
    RevolveModel as RevolveModel,
    SweepModel as SweepModel,
    LoftModel as LoftModel,
)
from ..core.modeling.displacement import (
    displace_mesh as displace_mesh,
)
from ..core.modeling.subdivide import (
    subdivide_mesh as subdivide_mesh,
    tessellate_mesh as tessellate_mesh,
)
from ..core.io.exporter import CADExporter as CADExporter
from ..core.io.loader import CADLoader as CADLoader
from ..core.geometry.file_model import (
    FileModel as FileModel,
    MeshFileModel as MeshFileModel,
    SceneFileModel as SceneFileModel,
    FileGroupModel as FileGroupModel,
    FileObject as FileObject,
    MeshFileObject as MeshFileObject,
    SceneModel as SceneModel,
    SceneObject as SceneObject,
    FileGroup as FileGroup,
)
from ..core.sdf.mesh_sdf import (
    TriangleMeshSDF as TriangleMeshSDF,
    compute_mesh_sdf as compute_mesh_sdf,
)
from ..core.introspection import (
    get_primitives_schema,
    get_operations_schema,
    get_schema_for_type,
    generate_scene_template,
)
from ..save import save_scene as save_scene, save_to_memory as save_to_memory

__all__: List[str]

