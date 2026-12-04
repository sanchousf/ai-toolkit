from __future__ import annotations
from typing import Optional, Sequence
from ..geometry.object import MeshObject

def subdivide_mesh(
    source: MeshObject,
    iterations: int = ...,
    max_edge_length: Optional[float] = ...,
    method: str = ...,
    max_iterations: int = ...,
    copy_object: bool = ...,
    name: Optional[str] = ...,
) -> MeshObject: ...

tessellate_mesh = subdivide_mesh

__all__: Sequence[str]
