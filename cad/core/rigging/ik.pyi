from __future__ import annotations
from typing import Optional, Sequence
from ..geometry.bone import Bone

def solve_two_bone_ik(
    upper_bone: Bone,
    lower_bone: Bone,
    target_pos: Sequence[float],
    *,
    pole_vector: Optional[Sequence[float]] = ...,
) -> float: ...

def solve_fabrik_ik(
    chain_bones: Sequence[Bone],
    target_pos: Sequence[float],
    *,
    max_iters: int = ...,
    tol_mm: float = ...,
) -> float: ...

__all__: Sequence[str]
