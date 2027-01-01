"""
Procedural SDFModel Module.
"""

from __future__ import annotations
from typing import Tuple, Optional, Union, Callable, Any
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode
from ..modeling.remesh import MeshSimplifier
from .sdf_mesher import SDFMesher

class SDFModel(MeshObject):
    """
    Procedural 3D Object defined directly by a Signed Distance Function callback.
    Uses SDFMesher (Walking / Marching Cubes) to extract its canonical mesh and normals.
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    @property
    def is_sdf_object(self) -> bool:
        return True

    def __init__(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        bounding_box: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        resolution: Union[int, Tuple[int, int, int]] = 32,
        name: str = "SDFObject",
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        simplify: bool = True,
        simplifier: Optional[MeshSimplifier] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
    ):
        self.sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]] = sdf_func
        self.custom_gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = gradient_func
        self.simplify_enabled: bool = simplify
        self.simplifier: Optional[MeshSimplifier] = simplifier
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._z_ground_offset: float = 0.0
        min_p = np.array(bounding_box[0], dtype=np.float32)
        max_p = np.array(bounding_box[1], dtype=np.float32)
        self._approx_bbox: Tuple[np.ndarray, np.ndarray, np.ndarray] = (min_p, max_p, max_p - min_p)
        super().__init__(name=name, color=color, mesh_resolution=resolution)
        self.construct_mesh(resolution=resolution, simplify=simplify, simplifier=simplifier)

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: Union[OriginMode, str]) -> None:
        mode = OriginMode.from_value(val)
        if mode != self._origin_mode:
            self._origin_mode = mode
            self.construct_mesh()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Local signed distance evaluation in object local space."""
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            p = np.asarray(point, dtype=np.float32)
            p_eval = p.copy()
            p_eval[..., 2] -= self._z_ground_offset
            return self.sdf_func(p_eval)
        return self.sdf_func(point)

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Evaluate local gradient of procedural SDF."""
        if self.custom_gradient_func is not None:
            return self.custom_gradient_func(point)
        return self.compute_numerical_gradient_local(point, eps=eps)

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: Optional[bool] = None,
        simplifier: Optional[MeshSimplifier] = None,
    ) -> None:
        """
        Extract canonical procedural mesh for the SDFModel using its bounding box and SDFMesher,
        and simplify the mesh after meshing (merges small edges, sliver triangles, and flat surfaces).
        """
        res = resolution if resolution is not None else self.mesh_resolution
        do_simplify = simplify if simplify is not None else getattr(self, "simplify_enabled", True)
        active_simplifier = simplifier if simplifier is not None else getattr(self, "simplifier", None)

        mesher = SDFMesher(default_resolution=res)
        
        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=self.sdf_func,
            bounding_box=self._approx_bbox,
            resolution=res,
            gradient_func=self.custom_gradient_func
        )

        if do_simplify and MeshSimplifier is not None and len(verts) > 0 and len(faces) > 0:
            res_val = res if isinstance(res, int) else max(res)
            bbox_dim = float(np.max(self._approx_bbox[2]))
            voxel_size = bbox_dim / max(1, res_val - 1)
            s = active_simplifier if active_simplifier is not None else MeshSimplifier(
                min_edge_length=max(0.4, voxel_size * 0.75),
                min_triangle_area=max(0.01, 0.15 * (voxel_size ** 2)),
                coplanar_angle_deg=2.5,
                coplanar_dist_tol=max(0.05, voxel_size * 0.2),
            )
            verts, faces = s.simplify(
                verts,
                faces,
                min_edge_length=getattr(s, "min_edge_length", max(0.4, voxel_size * 0.75)),
                min_triangle_area=getattr(s, "min_triangle_area", max(0.01, 0.15 * (voxel_size ** 2))),
            )
            self._vertices = verts
            self._faces = faces
            self._mesh_cached = True
            self.recompute_normals()
        else:
            self._vertices = verts
            self._faces = faces
            self._vertex_normals = v_norms
            self._normals = f_norms
            self._mesh_cached = True

        if self._origin_mode == OriginMode.GROUND and len(self._vertices) > 0:
            min_z = float(np.min(self._vertices[:, 2]))
            self._vertices[:, 2] -= min_z
            self._z_ground_offset = -min_z
            self.recompute_normals()
        else:
            self._z_ground_offset = 0.0

        self.invalidate_transform_cache()

    def to_brep(
        self,
        sew: bool = True,
        tolerance: float = 1e-4,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
    ) -> Any:
        """
        Convert this SDFModel into a faceted BRepObject by meshing the SDF at the given
        (or current) resolution and wrapping the resulting watertight mesh as a B-rep.
        """
        if resolution is not None and resolution != self.mesh_resolution:
            self.construct_mesh(resolution=resolution)
        elif not self._mesh_cached or len(self._vertices) == 0:
            self.construct_mesh()
        return super().to_brep(sew=sew, tolerance=tolerance)


# Alias for naming preference
SDFObject = SDFModel


# ==============================================================================
# SDFGroup: High-Level SDF Combination & Meshing Container
# ==============================================================================

__all__ = ["SDFModel", "SDFObject"]
