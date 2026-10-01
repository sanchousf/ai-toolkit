from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

__version__: str
VERSION: str

from . import core as core
from . import scene as scene
from . import skills as skills

from .scene.base import BaseScene as BaseScene, EmptyScene as EmptyScene, ErrorScene as ErrorScene
from .scene.loader import (
    SceneEntry as SceneEntry,
    SceneLoader as SceneLoader,
    load_scene_from_file as load_scene_from_file,
    discover_scenes as discover_scenes,
    resolve_scene as resolve_scene,
)

from .core.geometry import (
    MeshObject as MeshObject,
    ObjectGroup as ObjectGroup,
    ObjectsGroup as ObjectsGroup,
    CADPart as CADPart,
    CADAssembly as CADAssembly,
    OriginMode as OriginMode,
    CSGOperation as CSGOperation,
    DecimateMethod as DecimateMethod,
    SimplifierBackend as SimplifierBackend,
    STLHelper as STLHelper,
)
from .core.primitives import (
    BoxModel as BoxModel,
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

from .core.modeling import (
    WorkPlane as WorkPlane,
    Sketch2D as Sketch2D,
    ExtrusionModel as ExtrusionModel,
    RevolveModel as RevolveModel,
    SweepModel as SweepModel,
    LoftModel as LoftModel,
    linear_pattern as linear_pattern,
    circular_pattern as circular_pattern,
    mirror_object as mirror_object,
    align_objects as align_objects,
    FeatureTree as FeatureTree,
    MeshSimplifier as MeshSimplifier,
    mesh_boolean as mesh_boolean,
)

from .core.sdf import (
    SDFModel as SDFModel,
    SDFGroup as SDFGroup,
    SDFOps as SDFOps,
    SDFMesher as SDFMesher,
    merge_to_sdf_group as merge_to_sdf_group,
)

from .save import save_scene as save_scene, save_to_memory as save_to_memory
from .core.io import CADExporter as CADExporter, CADLoader as CADLoader

__all__: List[str]

