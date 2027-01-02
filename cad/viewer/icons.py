"""Emoji / symbol icons for CAD objects in the Scene Explorer."""

from __future__ import annotations

from typing import Any, Dict, Type

from cad.core.brep import BRepObject
from cad.core.geometry import (
    Bone,
    CADAssembly,
    CADPart,
    FileGroupModel,
    FileModel,
    MeshFileModel,
    MeshObject,
    ObjectGroup,
    SceneFileModel,
)
from cad.core.modeling.assembly import Assembly
from cad.core.modeling.operations import (
    ExtrusionModel,
    LoftModel,
    RevolveModel,
    SweepModel,
)
from cad.core.presets import RockModel, TerrainModel
from cad.core.primitives import (
    BoxModel,
    CapsuleModel,
    ConeModel,
    CylinderModel,
    HeightfieldModel,
    PolylineModel,
    RegularPrismModel,
    RoundedBoxModel,
    SphereModel,
    TextObject,
    TorusModel,
    WedgeModel,
)
from cad.core.sdf import SDFGroup, SDFModel


TYPE_ICONS: Dict[Type[Any], str] = {
    # Core representations & containers
    MeshObject: "🔷",
    BRepObject: "💎",
    SDFModel: "🔮",
    SDFGroup: "🔮",
    ObjectGroup: "📁",
    CADAssembly: "🗃",
    Assembly: "🗃",
    CADPart: "⚙",
    Bone: "🦴",
    # File / imported assets
    FileModel: "📄",
    MeshFileModel: "📄",
    FileGroupModel: "📦",
    SceneFileModel: "🎬",
    # Primitives
    BoxModel: "⬛",
    RoundedBoxModel: "⬛",
    SphereModel: "⚪",
    CylinderModel: "🥫",
    CapsuleModel: "💊",
    ConeModel: "🔺",
    TorusModel: "🍩",
    WedgeModel: "📐",
    RegularPrismModel: "⬡",
    PolylineModel: "✏",
    TextObject: "🔤",
    HeightfieldModel: "⛰",
    # Modeling operations
    ExtrusionModel: "🏛",
    RevolveModel: "🔄",
    SweepModel: "〰",
    LoftModel: "🏺",
    # Procedural presets
    TerrainModel: "🏔",
    RockModel: "🪨",
}


_TYPE_ICONS_BY_NAME: Dict[str, str] = {cls.__name__: ico for cls, ico in TYPE_ICONS.items()}


def get_object_type_icon(obj_type: Type[Any]) -> str:
    """Return an intuitive emoji icon for a CAD class by walking its MRO against TYPE_ICONS."""
    for cls in obj_type.__mro__:
        icon = TYPE_ICONS.get(cls)
        if icon is not None:
            return icon
    return "🔷"


def get_object_icon(obj: Any) -> str:
    """Return an intuitive emoji icon for a CAD object instance or class."""
    obj_type = obj if isinstance(obj, type) else type(obj)
    obj = obj if not isinstance(obj, type) else None

    orig_cls = getattr(obj, "_sandbox_orig_class", None) if obj is not None else None
    if isinstance(orig_cls, str) and orig_cls in _TYPE_ICONS_BY_NAME:
        icon = _TYPE_ICONS_BY_NAME[orig_cls]
    else:
        icon = get_object_type_icon(obj_type)

    if obj is not None:
        if hasattr(obj, "children") and not icon.startswith("📁"):
            icon = "📁" + icon

        if hasattr(obj, "get_result_type") and callable(obj.get_result_type):
            try:
                res_icon = get_object_type_icon(obj.get_result_type())
                if res_icon not in icon:
                    icon = icon + res_icon
            except Exception:
                pass

    return icon


__all__ = ["TYPE_ICONS", "get_object_type_icon", "get_object_icon"]
