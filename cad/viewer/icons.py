"""Emoji / symbol icons for CAD objects in the Scene Explorer."""

from __future__ import annotations

from typing import Any

from cad.core.geometry import ObjectGroup


def get_object_icon(obj: Any) -> str:
    """Return an intuitive emoji icon according to object class type."""
    cls_name = obj.__class__.__name__ if hasattr(obj, "__class__") else type(obj).__name__
    if "SDF" in cls_name:
        return "🔮"
    if isinstance(obj, ObjectGroup) or hasattr(obj, "children"):
        return "📁"
    if "Box" in cls_name:
        return "⬛"
    if "Sphere" in cls_name:
        return "⚪"
    if "Cylinder" in cls_name or "Capsule" in cls_name:
        return "🥫"
    if "Cone" in cls_name:
        return "🔺"
    if "Torus" in cls_name:
        return "🍩"
    if "Assembly" in cls_name:
        return "🗃"
    if "CADPart" in cls_name or "Part" in cls_name:
        return "⚙"
    if "Wedge" in cls_name:
        return "📐"
    if "Prism" in cls_name:
        return "⬡"
    if "Extrude" in cls_name:
        return "🏛"
    if "Revolve" in cls_name:
        return "🔄"
    if "Sweep" in cls_name:
        return "〰"
    if "Loft" in cls_name:
        return "🏺"
    return "🔷"


__all__ = ["get_object_icon"]
