from typing import Optional, Tuple, Union, Sequence, List
import numpy as np
from ..geometry.object import MeshObject, OriginMode

class BoxModel(MeshObject):
    length: float
    width: float
    height: float
    fillet_radius: float
    origin_mode: OriginMode

    def __init__(
        self,
        length: float = 10.0,
        width: float = 10.0,
        height: float = 10.0,
        fillet_radius: float = 0.0,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: str = "Box",
        **kwargs
    ) -> None: ...

class SphereModel(MeshObject):
    radius: float
    origin_mode: OriginMode

    def __init__(
        self,
        radius: float = 10.0,
        subdivisions: int = 18,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (230, 80, 80, 255),
        name: str = "Sphere",
        **kwargs
    ) -> None: ...

class CylinderModel(MeshObject):
    radius: float
    height: float
    origin_mode: OriginMode

    def __init__(
        self,
        radius: float = 5.0,
        height: float = 20.0,
        segments: int = 32,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (80, 200, 120, 255),
        name: str = "Cylinder",
        **kwargs
    ) -> None: ...

class CapsuleModel(MeshObject):
    radius: float
    height: float
    origin_mode: OriginMode

    def __init__(
        self,
        radius: float = 5.0,
        height: float = 20.0,
        segments: int = 24,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (180, 120, 220, 255),
        name: str = "Capsule",
        **kwargs
    ) -> None: ...

class ConeModel(MeshObject):
    radius_bottom: float
    radius_top: float
    height: float
    origin_mode: OriginMode

    def __init__(
        self,
        radius_bottom: float = 10.0,
        radius_top: float = 0.0,
        height: float = 20.0,
        segments: int = 32,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (250, 180, 50, 255),
        name: str = "Cone",
        **kwargs
    ) -> None: ...

class TorusModel(MeshObject):
    major_radius: float
    minor_radius: float
    origin_mode: OriginMode

    def __init__(
        self,
        major_radius: float = 15.0,
        minor_radius: float = 4.0,
        major_segments: int = 32,
        minor_segments: int = 16,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (255, 105, 180, 255),
        name: str = "Torus",
        **kwargs
    ) -> None: ...

class WedgeModel(MeshObject):
    length: float
    width: float
    height: float
    origin_mode: OriginMode

    def __init__(
        self,
        length: float = 20.0,
        width: float = 15.0,
        height: float = 10.0,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (100, 180, 240, 255),
        name: str = "Wedge",
        **kwargs
    ) -> None: ...

class RegularPrismModel(MeshObject):
    sides: int
    radius: float
    height: float
    origin_mode: OriginMode

    def __init__(
        self,
        sides: int = 6,
        radius: float = 10.0,
        height: float = 20.0,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (140, 200, 100, 255),
        name: str = "Prism",
        **kwargs
    ) -> None: ...

class TextModel(MeshObject):
    text: str
    font_size: float
    depth: float
    origin_mode: OriginMode

    def __init__(
        self,
        text: str = "CAD",
        font_size: float = 14.0,
        depth: float = 3.0,
        font_path: Optional[str] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (240, 240, 240, 255),
        name: str = "Text",
        **kwargs
    ) -> None: ...

class PolylineModel(MeshObject):
    radius: float
    closed: bool
    origin_mode: OriginMode

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        radius: float = 2.0,
        closed: bool = False,
        caps: str = "round",
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (80, 160, 240, 255),
        name: str = "Polyline",
        **kwargs
    ) -> None: ...

