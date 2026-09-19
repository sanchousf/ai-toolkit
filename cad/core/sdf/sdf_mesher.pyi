from __future__ import annotations
from typing import Any, Callable, Optional, Sequence, Tuple, Union
import numpy as np

ResolutionType = Union[int, Tuple[int, int, int], Sequence[int], np.ndarray]

def normalize_resolution(
    res: Optional[ResolutionType],
    default: Tuple[int, int, int] = ...,
) -> Tuple[int, int, int]: ...

class SDFMesher:
    @staticmethod
    def create_mesh_from_sdf(
        sdf_evaluator: Callable[[np.ndarray], np.ndarray],
        bounds: Tuple[Sequence[float], Sequence[float]],
        resolution: Union[int, Tuple[int, int, int]] = ...,
        level: float = ...,
        chunk_size: Optional[int] = ...,
        workers: Optional[int] = ...,
        progress: Optional[Any] = ...,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...

__all__: Sequence[str]

