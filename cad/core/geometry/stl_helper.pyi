from __future__ import annotations
from pathlib import Path
from typing import Tuple, Union
import numpy as np
from .object import MeshObject

class STLHelper:
    @staticmethod
    def compute_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray: ...
    @classmethod
    def save_stl(
        cls,
        filepath: Union[str, Path],
        vertices: np.ndarray,
        faces: np.ndarray,
        solid_name: str = ...,
        binary: bool = ...,
    ) -> bool: ...
    @classmethod
    def save_model(
        cls,
        filepath: Union[str, Path],
        model: MeshObject,
        binary: bool = ...,
    ) -> bool: ...
    @classmethod
    def load_stl(cls, filepath: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]: ...

__all__ = ["STLHelper"]

