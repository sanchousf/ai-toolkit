"""
Core Rendering Subpackage.
Provides viewport previews, flying camera controls, OpenGL FBO hardware rendering, and headless snapshot rendering.
"""

from .camera import FlyingCamera, distance
from .gl_preview import OpenGLOffscreenRenderer, HAS_OPENGL
from .preview import PreviewRenderer, find_object_parent_transform
from .gizmo import TransformGizmo, GizmoMode, GizmoSpace
from .grid import ViewportGrid, GridPlane
from .measure import MeasurementTool, Measurement
from .image_renderer import (
    compute_camera_fit,
    parse_orientation,
    setup_camera_for_scene,
    render_scene_to_image,
    render_scene_to_file,
    render_multiview_to_image,
    render_multiview_to_file,
)

__all__ = [
    "FlyingCamera",
    "distance",
    "OpenGLOffscreenRenderer",
    "HAS_OPENGL",
    "PreviewRenderer",
    "find_object_parent_transform",
    "TransformGizmo",
    "GizmoMode",
    "GizmoSpace",
    "ViewportGrid",
    "GridPlane",
    "MeasurementTool",
    "Measurement",
    "compute_camera_fit",
    "parse_orientation",
    "setup_camera_for_scene",
    "render_scene_to_image",
    "render_scene_to_file",
    "render_multiview_to_image",
    "render_multiview_to_file",
]


