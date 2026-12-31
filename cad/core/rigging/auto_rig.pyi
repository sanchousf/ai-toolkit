from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from ..analysis.anatomy import RigVerificationReport
from ..geometry.bone import Bone
from ..geometry.skinning import SkinBinding

STANDARD_GUIDE_PINS: Tuple[str, ...]

@dataclass
class RigGuideSet:
    pins: Dict[str, List[float]] = ...
    symmetry_axis: int = ...
    symmetry_center: float = ...
    fingers_l: Dict[str, List[List[float]]] = ...
    fingers_r: Dict[str, List[List[float]]] = ...
    metadata: Dict[str, Any] = ...

    def iter_all_pins(self) -> List[Tuple[str, np.ndarray]]: ...
    def get_pin(self, name: str) -> Optional[np.ndarray]: ...
    def set_pin(
        self,
        name: str,
        point: Sequence[float],
        *,
        mirror: bool = ...,
        snap_mesh: Optional[Any] = ...,
        snap_axis: Union[str, Sequence[float]] = ...,
    ) -> np.ndarray: ...
    def mirror_left_to_right(self) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RigGuideSet: ...
    @classmethod
    def auto_detect(
        cls,
        mesh_or_group: Any,
        *,
        symmetry_axis: int = ...,
        detect_fingers: bool = ...,
        detect_eyes: bool = ...,
        prefer_existing_skeleton: bool = ...,
    ) -> RigGuideSet: ...

@dataclass
class AutoRigResult:
    root_bone: Bone
    bones: Dict[str, Bone]
    guides: RigGuideSet
    bindings: List[SkinBinding] = ...
    verification: Optional[RigVerificationReport] = ...
    weight_method: str = ...
    skin_method: str = ...
    elapsed_seconds: float = ...
    @property
    def bone_count(self) -> int: ...
    def to_dict(self) -> Dict[str, Any]: ...

def auto_detect_guides(
    mesh_or_group: Any,
    *,
    template: Union[str, Any] = ...,
    symmetry_axis: int = ...,
    detect_fingers: Optional[bool] = ...,
    detect_eyes: Optional[bool] = ...,
    prefer_existing_skeleton: bool = ...,
    fill_missing_from_mesh: bool = ...,
    scene: Optional[Any] = ...,
) -> RigGuideSet: ...

def match_bones_to_template(
    bones: Sequence[Bone],
    template: Union[str, Any],
    *,
    symmetry_axis: int = ...,
    symmetry_center: float = ...,
) -> Dict[str, Bone]: ...

def auto_detect_humanoid_guides(
    mesh_or_group: Any,
    *,
    symmetry_axis: int = ...,
    detect_fingers: bool = ...,
    detect_eyes: bool = ...,
    prefer_existing_skeleton: bool = ...,
) -> RigGuideSet: ...

def build_rig_from_guides(
    mesh_or_group: Any,
    guides: RigGuideSet,
    *,
    skin_method: str = ...,
    weight_method: str = ...,
    include_fingers: bool = ...,
    orient_hinges: bool = ...,
    verify: bool = ...,
    smooth_iters: int = ...,
    voxel_res: int = ...,
    progress_cb: Optional[Callable[[float, str], None]] = ...,
) -> AutoRigResult: ...

def auto_rig_humanoid(
    mesh_or_group: Any,
    *,
    skin_method: str = ...,
    weight_method: str = ...,
    include_fingers: bool = ...,
    detect_eyes: bool = ...,
    orient_hinges: bool = ...,
    verify: bool = ...,
) -> AutoRigResult: ...

__all__: Sequence[str]
