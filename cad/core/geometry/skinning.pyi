from __future__ import annotations
from enum import Enum
from typing import Optional, List, Dict, Tuple, Union, Sequence, Callable, Any
import numpy as np

from .object import MeshObject
from .bone import Bone
from .transform import Transform

DEFAULT_BONE_PALETTE: List[Tuple[int, int, int]]

def heatmap_color(val: float) -> Tuple[int, int, int]: ...
def compile_weight_lambda(fn: Callable) -> Callable: ...
def compile_transform_lambda(fn: Callable) -> Callable: ...
def compute_bone_weights(
    mesh: Union[MeshObject, np.ndarray],
    bones: Sequence[Bone],
    *,
    method: str = ...,
    power: float = ...,
    max_influences: int = ...,
    isolate_sides: bool = ...,
    symmetry_axis: int = ...,
    symmetry_center: Optional[float] = ...,
    midline_margin: float = ...,
    bone_radii: Optional[Dict[str, float]] = ...,
    region_masks: Optional[Dict[str, np.ndarray]] = ...,
    smooth_iters: int = ...,
    smooth_alpha: float = ...,
    voxel_res: int = ...,
    eps: float = ...,
    progress_cb: Optional[Callable[[float], None]] = ...,
) -> np.ndarray: ...

class SkinMethod(str, Enum):
    CLASSIC_LINEAR: str
    DUAL_QUATERNION: str

class SkinBinding:
    bones: List[Bone]
    num_bones: int
    target_mesh: Optional[MeshObject]
    rest_vertices: np.ndarray
    num_vertices: int
    mesh_bind_transform: Transform
    bind_transforms: List[Transform]
    inverse_bind_transforms: List[Transform]
    weights: Optional[np.ndarray]
    transform_weights: Optional[np.ndarray]
    skin_method: SkinMethod
    paused: bool

    def __init__(
        self,
        bones: Sequence[Bone],
        target_mesh: Optional[MeshObject] = ...,
        rest_vertices: Optional[np.ndarray] = ...,
        weights: Optional[np.ndarray] = ...,
        weight_fn: Optional[Callable] = ...,
        transform_weights: Optional[Sequence[float]] = ...,
        transform_fn: Optional[Callable] = ...,
        bind_matrices: Optional[Sequence[Union[np.ndarray, Transform]]] = ...,
        mesh_bind_matrix: Optional[Union[np.ndarray, Transform]] = ...,
        skin_method: Union[str, SkinMethod] = ...,
    ) -> None: ...

    def unbind(self) -> None: ...
    def mark_dirty(self) -> None: ...
    def rebind_pose(self, recompute_weights: bool = ..., method: str = ..., capture_current_mesh: bool = ...) -> None: ...
    def set_weights(self, weights: np.ndarray) -> None: ...
    def set_transform_weights(self, weights: Sequence[float]) -> None: ...
    def compute_weights_from_lambda(self, weight_fn: Callable, target_mesh: Optional[MeshObject] = ...) -> np.ndarray: ...
    def compute_transform_weights_from_lambda(self, transform_fn: Callable, target_mesh: Optional[MeshObject] = ...) -> np.ndarray: ...
    def auto_compute_axis_weights(self, joint_positions: Sequence[float], axis: int = ..., blend_width: Optional[float] = ...) -> np.ndarray: ...
    def auto_compute_distance_weights(self, power: float = ..., normalize: bool = ...) -> np.ndarray: ...
    def get_vertex_weight_colors(self, bone_idx: Optional[int] = ...) -> np.ndarray: ...

    @property
    def bind_matrices(self) -> List[np.ndarray]: ...
    @property
    def inverse_bind_matrices(self) -> List[np.ndarray]: ...
    @property
    def mesh_bind_matrix(self) -> np.ndarray: ...
    @mesh_bind_matrix.setter
    def mesh_bind_matrix(self, val: Union[np.ndarray, Transform]) -> None: ...

    def deform_vertices(
        self,
        world_space: bool = ...,
        target_mesh: Optional[MeshObject] = ...,
        method: Optional[Union[str, SkinMethod]] = ...,
    ) -> np.ndarray: ...

    def deform_transform(
        self,
        target_mesh: Optional[MeshObject] = ...,
        method: str = ...,
    ) -> Transform: ...

    def apply(self, target_mesh: MeshObject, world_space: bool = ...) -> None: ...
    def ensure_updated(self, target_mesh: MeshObject) -> None: ...

class SkinnedMesh(MeshObject):
    def __init__(
        self,
        name: str = ...,
        vertices: Optional[np.ndarray] = ...,
        faces: Optional[np.ndarray] = ...,
        color: Optional[Tuple[int, int, int, int]] = ...,
        **kwargs: Any,
    ) -> None: ...
    def bind(
        self,
        bones: Sequence[Bone],
        weights: Optional[np.ndarray] = ...,
        bind_matrices: Optional[Sequence[np.ndarray]] = ...,
        skin_method: str = ...,
    ) -> SkinBinding: ...

