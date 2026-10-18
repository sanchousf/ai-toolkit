from __future__ import annotations
from enum import Enum
from typing import Optional, Sequence, Union

class OriginMode(str, Enum):
    GROUND: str
    CENTER: str
    RAW: str
    @classmethod
    def from_value(cls, val: Union[str, OriginMode], default: Optional[OriginMode] = ...) -> OriginMode: ...

class SimplifierBackend(str, Enum):
    PYVISTA: str
    CUSTOM: str
    AUTO: str
    @classmethod
    def from_value(cls, val: Union[str, SimplifierBackend], default: Optional[SimplifierBackend] = ...) -> SimplifierBackend: ...

class DecimateMethod(str, Enum):
    DECIMATE_PRO: str
    DECIMATE: str
    CUSTOM: str
    AUTO: str
    @classmethod
    def from_value(cls, val: Union[str, DecimateMethod], default: Optional[DecimateMethod] = ...) -> DecimateMethod: ...

class CSGOperation(str, Enum):
    UNION: str
    INTERSECTION: str
    DIFFERENCE: str
    SMOOTH_UNION: str
    SMOOTH_INTERSECTION: str
    SMOOTH_DIFFERENCE: str
    CHAMFER_UNION: str
    CHAMFER_DIFFERENCE: str
    CHAMFER_INTERSECTION: str
    BLEND: str
    ADD: str
    SUBTRACT: str
    XOR: str
    @classmethod
    def from_value(cls, val: Union[str, CSGOperation], default: Optional[CSGOperation] = ...) -> CSGOperation: ...

class EulerOrder(str, Enum):
    XYZ: str
    XZY: str
    YXZ: str
    YZX: str
    ZXY: str
    ZYX: str
    XYX: str
    XZX: str
    YXY: str
    YZY: str
    ZXZ: str
    ZYZ: str
    @classmethod
    def from_value(cls, val: Union[str, EulerOrder], default: Optional[EulerOrder] = ...) -> EulerOrder: ...

DEFAULT_EULER_ORDER: EulerOrder

__all__: Sequence[str]

