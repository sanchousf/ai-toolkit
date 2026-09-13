"""
Base Scene Module for CAD & 3D Printing Viewers.
Defines the standard BaseScene interface for modular 3D scenes.
"""

from __future__ import annotations
from typing import Callable, Optional, Tuple, Any
import numpy as np
try:
    from core.geometry.object import MeshObject
except ImportError:
    try:
        from core import MeshObject
    except ImportError:
        from utils.object import MeshObject


class BaseScene:
    """
    Abstract Base Class for modular 3D scenes.
    Each scene manages its 3D mesh models and provides its own DearPyGui parameter controls.
    """

    name: str = "Base Scene"

    def __init__(self):
        self.status_message: str = "Ready"

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """
        Build scene-specific DearPyGui widgets (sliders, inputs, combos) inside parent_tag.
        
        Args:
            parent_tag: The DearPyGui container/group tag to populate with controls.
            on_change_callback: Function to invoke whenever parameters change to trigger viewport redraw.
        """
        pass

    def get_model(self) -> MeshObject:
        """
        Return the active 3D model (or ObjectGroup / SDFGroup) to render in the viewport.
        """
        raise NotImplementedError("Scenes must implement get_model()")

    def construct_model(self) -> MeshObject:
        """
        Construct or re-evaluate the 3D model based on current UI state.
        """
        return self.get_model()

    def cleanup_ui(self) -> None:
        """
        Optional hook called when switching away from this scene.
        """
        pass


__all__ = ["BaseScene"]

