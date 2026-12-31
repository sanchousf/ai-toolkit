from __future__ import annotations

from typing import Sequence, Union
import numpy as np

from .fields import ArrayLike3, FieldLike

def gradient(
    field: FieldLike,
    points: ArrayLike3,
    *,
    eps: float = ...,
    sigma: float = ...,
) -> np.ndarray: ...

def hessian(
    field: FieldLike,
    points: ArrayLike3,
    *,
    eps: float = ...,
    sigma: float = ...,
) -> np.ndarray: ...

def laplacian(
    field: FieldLike,
    points: ArrayLike3,
    *,
    eps: float = ...,
    sigma: float = ...,
) -> Union[float, np.ndarray]: ...

def directional_derivative(
    field: FieldLike,
    points: ArrayLike3,
    direction: ArrayLike3,
    *,
    eps: float = ...,
    sigma: float = ...,
    normalize_direction: bool = ...,
) -> Union[float, np.ndarray]: ...

__all__: Sequence[str]
