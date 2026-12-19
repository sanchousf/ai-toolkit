from typing import Any, Callable, Optional, Tuple, Union
import numpy as np
from ...geometry.object import MeshObject

BREP_IO_FORMATS: Tuple[str, ...]

def model_to_ocp_shape(
    model: MeshObject,
    parent_transform: Optional[np.ndarray] = ...,
    sew: bool = ...,
    tolerance: float = ...,
) -> Any: ...

def transform_to_rigid_trsf(transform: Any) -> Optional[Any]: ...
def trsf_to_matrix(trsf: Any) -> np.ndarray: ...

def add_model_to_xcaf(
    model: MeshObject,
    shape_tool: Any,
    color_tool: Any,
    parent_label: Optional[Any] = ...,
    sew: bool = ...,
    tolerance: float = ...,
    expand_compounds: bool = ...,
) -> Optional[Any]: ...

def get_label_name(label: Any) -> Optional[str]: ...

def resolve_shape_color(
    shape: Any,
    color_tool: Any,
    default_color: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]: ...

def get_label_color(
    label: Any,
    ref_label: Any,
    shape: Any,
    color_tool: Any,
    default_color: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]: ...

def decompose_ocp_shape(
    shape: Any,
    name: str,
    color: Tuple[int, int, int, int],
    mesh_resolution: Union[int, Tuple[int, int, int]],
    name_resolver: Optional[Callable[[Any], Optional[str]]] = ...,
    color_tool: Any = ...,
) -> MeshObject: ...

def read_xcaf_label(
    label: Any,
    shape_tool: Any,
    color_tool: Any,
    default_color: Tuple[int, int, int, int],
    mesh_resolution: Union[int, Tuple[int, int, int]],
    fallback_name: str,
    decompose_compounds: bool = ...,
    name_resolver: Optional[Callable[[Any], Optional[str]]] = ...,
) -> Optional[MeshObject]: ...
