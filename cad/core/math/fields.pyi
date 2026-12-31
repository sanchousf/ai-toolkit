from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Sequence, Tuple, Union
import numpy as np

ArrayLike3 = Union[np.ndarray, Sequence[float]]
ScalarFn = Callable[[np.ndarray], np.ndarray]

def normalize_points_3d(points: ArrayLike3) -> Tuple[np.ndarray, bool]: ...

class ScalarField3D(ABC):
    @abstractmethod
    def sample(self, points: ArrayLike3, *, sigma: float = ...) -> Union[float, np.ndarray]: ...
    @abstractmethod
    def gradient(
        self,
        points: ArrayLike3,
        *,
        eps: float = ...,
        sigma: float = ...,
    ) -> np.ndarray: ...
    @abstractmethod
    def hessian(
        self,
        points: ArrayLike3,
        *,
        eps: float = ...,
        sigma: float = ...,
    ) -> np.ndarray: ...

class CallableScalarField(ScalarField3D):
    default_eps: float
    def __init__(self, fn: ScalarFn, *, default_eps: float = ...) -> None: ...
    def sample(self, points: ArrayLike3, *, sigma: float = ...) -> Union[float, np.ndarray]: ...
    def gradient(
        self,
        points: ArrayLike3,
        *,
        eps: float = ...,
        sigma: float = ...,
    ) -> np.ndarray: ...
    def hessian(
        self,
        points: ArrayLike3,
        *,
        eps: float = ...,
        sigma: float = ...,
    ) -> np.ndarray: ...

class GridScalarField(ScalarField3D):
    values: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    interp_order: int
    def __init__(
        self,
        values: np.ndarray,
        origin: ArrayLike3,
        spacing: Union[float, ArrayLike3],
        *,
        interp_order: int = ...,
    ) -> None: ...
    @property
    def shape(self) -> Tuple[int, int, int]: ...
    @property
    def pitch_mm(self) -> float: ...
    @classmethod
    def from_occupancy_sdf(
        cls,
        inside_mask: np.ndarray,
        origin: ArrayLike3,
        spacing: Union[float, ArrayLike3],
        *,
        interp_order: int = ...,
    ) -> GridScalarField: ...
    def world_to_index(self, points: np.ndarray) -> np.ndarray: ...
    def smoothed_grid(self, sigma: float = ...) -> np.ndarray: ...
    def sample(self, points: ArrayLike3, *, sigma: float = ...) -> Union[float, np.ndarray]: ...
    def gradient(
        self,
        points: ArrayLike3,
        *,
        eps: float = ...,
        sigma: float = ...,
    ) -> np.ndarray: ...
    def hessian(
        self,
        points: ArrayLike3,
        *,
        eps: float = ...,
        sigma: float = ...,
    ) -> np.ndarray: ...

FieldLike = Union[ScalarField3D, ScalarFn]

def as_scalar_field(field: FieldLike, *, default_eps: float = ...) -> ScalarField3D: ...

__all__: Sequence[str]
