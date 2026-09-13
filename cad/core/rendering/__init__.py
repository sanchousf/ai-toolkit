"""
Core Rendering Subpackage.
Provides viewport previews, flying camera controls, OpenGL FBO hardware rendering, and headless snapshot rendering.
"""

from .camera import FlyingCamera
from .gl_preview import OpenGLOffscreenRenderer, HAS_OPENGL
from .preview import PreviewRenderer, find_object_parent_transform
from .image_renderer import (
    compute_camera_fit,
    parse_orientation,
    setup_camera_for_scene,
    render_scene_to_file,
)

__all__ = [
    "FlyingCamera",
    "OpenGLOffscreenRenderer",
    "HAS_OPENGL",
    "PreviewRenderer",
    "find_object_parent_transform",
    "compute_camera_fit",
    "parse_orientation",
    "setup_camera_for_scene",
    "render_scene_to_file",
]

