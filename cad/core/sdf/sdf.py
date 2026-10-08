"""
Signed Distance Field (SDF) Models, SDF Combiner Functors, and SDFGroup Container Module.
Provides procedural SDFModel, SDFGroup (boolean/blended mesh synthesis), and CSG functors
(Union, Intersection, Difference, Smooth Union/Difference/Intersection, Blend, Add, Sub, XOR, Chamfer).
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Iterator, Dict, Any, Sequence
import numpy as np

try:
    from ..geometry.object import MeshObject, ObjectGroup
    from ..geometry.enums import OriginMode, CSGOperation
    from ..geometry.transform import combine_transforms, compose_transform_matrix
    from ..modeling.remesh import MeshSimplifier
    from ..common.progress import ProgressManager
    from ..common.constants import MIN_FEATURE_SIZE
    from .sdf_mesher import SDFMesher
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup
    from core.geometry.enums import OriginMode, CSGOperation
    from core.geometry.transform import combine_transforms, compose_transform_matrix
    from core.modeling.remesh import MeshSimplifier
    from core.common.progress import ProgressManager
    from core.common.constants import MIN_FEATURE_SIZE
    from core.sdf.sdf_mesher import SDFMesher



# ==============================================================================
# Predefined SDF Combination Functors (CSG & Blending Operators)
# ==============================================================================

class SDFOperation:
    """Base callable functor for combining multiple signed distance fields."""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        raise NotImplementedError


class UnionOp(SDFOperation):
    """Boolean Union / Minimum: d = min(d0, d1, ...)"""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if isinstance(dists[0], np.ndarray) and dists[0].ndim > 0:
            return np.minimum.reduce(dists)
        return float(min(dists))


class IntersectionOp(SDFOperation):
    """Boolean Intersection / Maximum: d = max(d0, d1, ...)"""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        if isinstance(dists[0], np.ndarray) and dists[0].ndim > 0:
            return np.maximum.reduce(dists)
        return float(max(dists))


class DifferenceOp(SDFOperation):
    """Boolean Difference / Subtraction: d = max(d0, -d1, -d2, ...)"""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        res = dists[0]
        for d in dists[1:]:
            res = np.maximum(res, -d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else max(res, -d)
        return res


class SmoothUnionOp(SDFOperation):
    """Smooth Polynomial Blend Union: Smooth min with radius k (Inigo Quilez smin)."""

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        res = dists[0]
        for d in dists[1:]:
            h = np.clip(0.5 + 0.5 * (d - res) / self.k, 0.0, 1.0)
            res = (d * (1.0 - h) + res * h) - self.k * h * (1.0 - h)
        return res


class SmoothIntersectionOp(SDFOperation):
    """Smooth Polynomial Blend Intersection: Smooth max with radius k."""

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        res = dists[0]
        for d in dists[1:]:
            h = np.clip(0.5 - 0.5 * (d - res) / self.k, 0.0, 1.0)
            res = (d * (1.0 - h) + res * h) + self.k * h * (1.0 - h)
        return res


class SmoothDifferenceOp(SDFOperation):
    """Smooth Difference / Subtraction with blend radius k."""

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        res = dists[0]
        for d in dists[1:]:
            neg_d = -d
            h = np.clip(0.5 - 0.5 * (neg_d - res) / self.k, 0.0, 1.0)
            res = (neg_d * (1.0 - h) + res * h) + self.k * h * (1.0 - h)
        return res


class AddOp(SDFOperation):
    """Linear Field Addition: d = d0 + d1 + ..."""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return 0.0
        return sum(dists)


class SubtractOp(SDFOperation):
    """Linear Field Subtraction: d = d0 - d1 - d2 - ..."""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return 0.0
        res = dists[0]
        for d in dists[1:]:
            res = res - d
        return res


class BlendOp(SDFOperation):
    """Linear Interpolation / Morph between primary (d0) and secondary (d1) shapes."""

    def __init__(self, factor: float = 0.5):
        self.factor = float(np.clip(factor, 0.0, 1.0))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        d0, d1 = dists[0], dists[1]
        return d0 * (1.0 - self.factor) + d1 * self.factor


class XorOp(SDFOperation):
    """Symmetric Difference / XOR: d = max(min(d0, d1), -max(d0, d1))"""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        d0, d1 = dists[0], dists[1]
        u = np.minimum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else min(d0, d1)
        i = np.maximum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else max(d0, d1)
        return np.maximum(u, -i) if isinstance(u, np.ndarray) or isinstance(i, np.ndarray) else max(u, -i)


class ChamferUnionOp(SDFOperation):
    """Chamfer / Bevel Union: blends sharp corners at a 45-degree angle with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        res = dists[0]
        for d in dists[1:]:
            u = np.minimum(res, d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else min(res, d)
            c = (res + d - self.r) * 0.70710678
            res = np.minimum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else min(u, c)
        return res


class ChamferDifferenceOp(SDFOperation):
    """Chamfer / Bevel Difference with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists or len(dists) == 1:
            return dists[0] if dists else float("inf")
        d0, d1 = dists[0], -dists[1]
        u = np.maximum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else max(d0, d1)
        c = (d0 + d1 + self.r) * 0.70710678
        return np.maximum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else max(u, c)


class ChamferIntersectionOp(SDFOperation):
    """Chamfer / Bevel Intersection with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        res = dists[0]
        for d in dists[1:]:
            u = np.maximum(res, d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else max(res, d)
            c = (res + d + self.r) * 0.70710678
            res = np.maximum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else max(u, c)
        return res


# ==============================================================================
# Helper Factory for SDF Combiner Functors
# ==============================================================================

class SDFOps:
    """Convenient registry of predefined SDF combination functors."""
    UNION = UnionOp()
    INTERSECTION = IntersectionOp()
    DIFFERENCE = DifferenceOp()
    XOR = XorOp()
    ADD = AddOp()
    SUBTRACT = SubtractOp()

    @staticmethod
    def union() -> UnionOp:
        return UnionOp()

    @staticmethod
    def intersection() -> IntersectionOp:
        return IntersectionOp()

    @staticmethod
    def difference() -> DifferenceOp:
        return DifferenceOp()

    @staticmethod
    def smooth_union(k: float = 4.0) -> SmoothUnionOp:
        return SmoothUnionOp(k=k)

    @staticmethod
    def smooth_intersection(k: float = 4.0) -> SmoothIntersectionOp:
        return SmoothIntersectionOp(k=k)

    @staticmethod
    def smooth_difference(k: float = 4.0) -> SmoothDifferenceOp:
        return SmoothDifferenceOp(k=k)

    @staticmethod
    def blend(factor: float = 0.5) -> BlendOp:
        return BlendOp(factor=factor)

    @staticmethod
    def chamfer_union(r: float = 4.0) -> ChamferUnionOp:
        return ChamferUnionOp(r=r)

    @staticmethod
    def chamfer_difference(r: float = 4.0) -> ChamferDifferenceOp:
        return ChamferDifferenceOp(r=r)

    @staticmethod
    def chamfer_intersection(r: float = 4.0) -> ChamferIntersectionOp:
        return ChamferIntersectionOp(r=r)

    @classmethod
    def from_name(cls, name: Union[CSGOperation, str], **kwargs) -> Callable:
        if isinstance(name, CSGOperation):
            name_clean = name.value
        else:
            name_clean = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        radius = float(kwargs.get("r", kwargs.get("k", 4.0)))
        k_val = float(kwargs.get("k", kwargs.get("r", 4.0)))
        registry: Dict[str, Callable] = {
            "union": lambda: cls.UNION,
            "min": lambda: cls.UNION,
            "intersection": lambda: cls.INTERSECTION,
            "max": lambda: cls.INTERSECTION,
            "difference": lambda: cls.DIFFERENCE,
            "subtraction": lambda: cls.DIFFERENCE,
            "subtract": lambda: cls.DIFFERENCE,
            "smooth_union": lambda: cls.smooth_union(k_val),
            "smin": lambda: cls.smooth_union(k_val),
            "smooth_intersection": lambda: cls.smooth_intersection(k_val),
            "smax": lambda: cls.smooth_intersection(k_val),
            "smooth_difference": lambda: cls.smooth_difference(k_val),
            "ssub": lambda: cls.smooth_difference(k_val),
            "add": lambda: cls.ADD,
            "blend": lambda: cls.blend(kwargs.get("factor", 0.5)),
            "morph": lambda: cls.blend(kwargs.get("factor", 0.5)),
            "xor": lambda: cls.XOR,
            "chamfer_union": lambda: cls.chamfer_union(radius),
            "chamfer_difference": lambda: cls.chamfer_difference(radius),
            "chamfer_intersection": lambda: cls.chamfer_intersection(radius),
        }
        if name_clean in registry:
            return registry[name_clean]()
        return cls.UNION


# ==============================================================================
# SDFModel: Procedural Functional SDF Object
# ==============================================================================

class SDFModel(MeshObject):
    """
    Procedural 3D Object defined directly by a Signed Distance Function callback.
    Uses SDFMesher (Walking / Marching Cubes) to extract its canonical mesh and normals.
    """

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


# Alias for naming preference
SDFObject = SDFModel


# ==============================================================================
# SDFGroup: High-Level SDF Combination & Meshing Container
# ==============================================================================

class SDFGroup(ObjectGroup):
    """
    Composite SDF Container that combines signed distance fields of multiple child objects
    using flexible combination functors (Union, Intersection, Difference, Smooth Union, Blend, etc.)
    and synthesizes a single, watertight, seamless polygonal mesh via SDFMesher.
    """

    def __init__(
        self,
        name: str = "SDFGroup",
        objects: Optional[List[MeshObject]] = None,
        op: Union[CSGOperation, str, Callable[[List[Union[float, np.ndarray]]], Union[float, np.ndarray]], SDFOperation] = CSGOperation.UNION,
        resolution: Union[int, Tuple[int, int, int]] = 32,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        simplify: bool = True,
        simplifier: Optional[MeshSimplifier] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        **op_kwargs
    ):
        self._mesh_resolution: Union[int, Tuple[int, int, int]] = resolution
        self.simplify_enabled: bool = simplify
        self.simplifier: Optional[MeshSimplifier] = simplifier
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._z_ground_offset: float = 0.0
        self._init_done: bool = False
        super().__init__(name=name, objects=objects, color=color)
        self.set_operation(op, **op_kwargs)
        self._init_done = True

    # ---------------- Hierarchical Transformation Pipeline ----------------

    def get_child_transform(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute cumulative parent transform matrix to propagate down to child objects.
        If origin_mode is GROUND, accounts for vertical ground offset so children align with the mesh.
        """
        M = combine_transforms(parent_transform, self.transform_matrix)
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            T_ground = compose_transform_matrix(
                np.array([0.0, 0.0, self._z_ground_offset], dtype=np.float32),
                np.eye(3, dtype=np.float32),
                np.array([1.0, 1.0, 1.0], dtype=np.float32),
            )
            return combine_transforms(M, T_ground)
        return M

    # ---------------- Functor & Parameter Configuration ----------------

    @property
    def mesh_resolution(self) -> Union[int, Tuple[int, int, int]]:
        return self._mesh_resolution

    @mesh_resolution.setter
    def mesh_resolution(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self._mesh_resolution = val
        if getattr(self, "_init_done", False):
            self.invalidate_cache()
            self.construct_mesh()

    @property
    def resolution(self) -> Union[int, Tuple[int, int, int]]:
        return self._mesh_resolution

    @resolution.setter
    def resolution(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self.mesh_resolution = val

    def update_parameters(self, **kwargs) -> None:
        """Update SDFGroup parameters and regenerate mesh."""
        modified = False
        if "resolution" in kwargs:
            self._mesh_resolution = kwargs["resolution"]
            modified = True
        if "mesh_resolution" in kwargs:
            self._mesh_resolution = kwargs["mesh_resolution"]
            modified = True
        if "simplify" in kwargs:
            self.simplify_enabled = bool(kwargs["simplify"])
            modified = True
        if "simplify_enabled" in kwargs:
            self.simplify_enabled = bool(kwargs["simplify_enabled"])
            modified = True
        if "origin_mode" in kwargs:
            self._origin_mode = OriginMode.from_value(kwargs["origin_mode"])
            modified = True
        if "op" in kwargs:
            self.set_operation(kwargs["op"])
            modified = True
        if modified:
            self.invalidate_cache()
            self.construct_mesh()

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: Union[OriginMode, str]) -> None:
        mode = OriginMode.from_value(val)
        if mode != self._origin_mode:
            self._origin_mode = mode
            self.invalidate_cache()
            self.construct_mesh()

    @property
    def operation(self) -> Callable:
        return self._op

    def set_operation(
        self,
        op: Union[CSGOperation, str, Callable[[List[Union[float, np.ndarray]]], Union[float, np.ndarray]], SDFOperation],
        **kwargs
    ) -> SDFGroup:
        """Set the combination functor (e.g. CSGOperation.UNION, 'difference', 'smooth_union', or a callable)."""
        if isinstance(op, (str, CSGOperation)):
            self._op = SDFOps.from_name(op, **kwargs)
        elif callable(op):
            self._op = op
        else:
            self._op = UnionOp()
        self.invalidate_cache()
        return self

    # ---------------- Signed Distance Function (SDF) ----------------

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate the combined signed distance field in local coordinates.
        Delegates to children and applies active combination functor.
        """
        if not self.children:
            p = np.asarray(point, dtype=np.float32)
            return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)

        pt = point
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            if isinstance(pt, np.ndarray):
                pt = pt.copy()
                pt[..., 2] -= self._z_ground_offset
        child_dists = [child.signed_distance(pt) for child in self.children]
        return self._op(child_dists)

    def signed_distance(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate the combined signed distance field across all children using the active functor.
        Transforms query point from world to local space, delegates to children, applies functor,
        and scales by group's scale factor.
        """
        p_loc = self.world_to_local(point)
        dist = self.signed_distance_local(p_loc)
        min_scale = float(np.min(np.abs(self._scale)))
        if isinstance(dist, np.ndarray):
            return dist * min_scale
        return float(dist) * min_scale

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """
        Evaluate gradient of combined SDFGroup in local space.
        """
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        dx = np.array([eps, 0.0, 0.0], dtype=np.float32)
        dy = np.array([0.0, eps, 0.0], dtype=np.float32)
        dz = np.array([0.0, 0.0, eps], dtype=np.float32)

        def eval_local_op(pt):
            child_dists = [child.signed_distance(pt) for child in self.children]
            return self._op(child_dists)

        d_px = np.asarray(eval_local_op(pts + dx), dtype=np.float32)
        d_nx = np.asarray(eval_local_op(pts - dx), dtype=np.float32)
        d_py = np.asarray(eval_local_op(pts + dy), dtype=np.float32)
        d_ny = np.asarray(eval_local_op(pts - dy), dtype=np.float32)
        d_pz = np.asarray(eval_local_op(pts + dz), dtype=np.float32)
        d_nz = np.asarray(eval_local_op(pts - dz), dtype=np.float32)

        gx = (d_px - d_nx) / (2.0 * eps)
        gy = (d_py - d_ny) / (2.0 * eps)
        gz = (d_pz - d_nz) / (2.0 * eps)

        grad = np.stack([gx, gy, gz], axis=-1)
        norms = np.linalg.norm(grad, axis=-1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normalized_grad = grad / safe_norms

        return normalized_grad[0] if is_single else normalized_grad

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: Optional[bool] = None,
        simplifier: Optional[MeshSimplifier] = None,
        chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
        workers: Optional[int] = None,
        progress: Optional[ProgressManager] = None,
    ) -> None:
        """
        Extract canonical mesh in SDFGroup's local coordinate frame,
        and simplify the mesh after meshing (merges small edges, sliver triangles, and flat surfaces).
        Supports chunked domain decomposition via chunk_size to mesh high resolutions without OOM.
        """
        res = resolution if resolution is not None else self.mesh_resolution
        do_simplify = simplify if simplify is not None else getattr(self, "simplify_enabled", True)
        active_simplifier = simplifier if simplifier is not None else getattr(self, "simplifier", None)
        pm = progress or ProgressManager.get_current()

        mesher = SDFMesher(default_resolution=res, chunk_size=chunk_size, workers=workers)

        if not self.children:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._vertex_normals = np.empty((0, 3), dtype=np.float32)
            self._normals = np.empty((0, 3), dtype=np.float32)
            self._mesh_cached = True
            self.invalidate_transform_cache()
            return


        # Fast-path: When combining polygonal meshes under standard sharp CSG operations (UNION, DIFFERENCE, INTERSECTION),
        # use exact manifold3d boolean directly if available. This avoids evaluating
        # marching cubes over millions of voxel queries on complex 50k+ triangle mesh geometry.
        op_k = getattr(self._op, "k", 0.0)
        op_r = getattr(self._op, "r", 0.0)
        op_name = type(self._op).__name__
        has_large_mesh = any(getattr(c, "vertex_count", 0) > 2000 for c in self.children) or any(c.__class__.__name__ == "FileModel" for c in self.children)
        is_sharp_csg = (
            chunk_size is None
            and has_large_mesh
            and (
                isinstance(self._op, CSGOperation)
                or op_name in ("UnionOp", "DifferenceOp", "IntersectionOp")
                or (hasattr(self._op, "operation") and isinstance(self._op.operation, CSGOperation))
            )
            and (op_k <= 1e-4 and op_r <= 1e-4)
        )

        if is_sharp_csg:
            try:
                import manifold3d
                from ..modeling.features import to_manifold
                op_map = {
                    "UnionOp": manifold3d.OpType.Add,
                    "DifferenceOp": manifold3d.OpType.Subtract,
                    "IntersectionOp": manifold3d.OpType.Intersect,
                    CSGOperation.UNION: manifold3d.OpType.Add,
                    CSGOperation.DIFFERENCE: manifold3d.OpType.Subtract,
                    CSGOperation.INTERSECTION: manifold3d.OpType.Intersect,
                }
                op_key = self._op if isinstance(self._op, CSGOperation) else (getattr(self._op, "operation", None) if hasattr(self._op, "operation") and isinstance(self._op.operation, CSGOperation) else op_name)
                if op_key in op_map:
                    all_manis = []
                    child_M = self.get_child_transform(None)
                    valid_children = [c for c in self.children if getattr(c, "vertex_count", 0) > 0]
                    for c in valid_children:
                        m = to_manifold(c, parent_transform=child_M)
                        if m is not None and not m.is_empty():
                            all_manis.append(m)
                    if len(all_manis) == len(valid_children) and len(all_manis) > 0:
                        m_type = op_map[op_key]
                        if op_key in (CSGOperation.UNION, "UnionOp"):
                            res_m = manifold3d.Manifold.batch_boolean(all_manis, manifold3d.OpType.Add)
                        else:
                            res_m = all_manis[0]
                            for next_m in all_manis[1:]:
                                res_m = res_m.boolean(next_m, m_type)

                        res_mesh = res_m.to_mesh()
                        self._vertices = np.ascontiguousarray(res_mesh.vert_properties[:, :3], dtype=np.float32)
                        self._faces = np.ascontiguousarray(res_mesh.tri_verts, dtype=np.int32)
                        self._mesh_cached = True
                        if self._origin_mode == OriginMode.GROUND and self._vertices is not None and len(self._vertices) > 0:
                            min_z = float(np.min(self._vertices[:, 2]))
                            self._vertices[:, 2] -= min_z
                            self._z_ground_offset = -min_z
                        else:
                            self._z_ground_offset = 0.0

                        self.recompute_normals()
                        self.invalidate_transform_cache()
                        return
            except Exception:
                pass

        # Local bounding box covering all children in SDFGroup's local frame
        child_verts = [child.get_vertices(None) for child in self.children if child.vertex_count > 0]
        if child_verts:
            all_v = np.vstack(child_verts)
            op_radius = float(max(getattr(self._op, "k", 0.0), getattr(self._op, "r", 0.0)))
            pad = max(2.0, op_radius * 0.6)
            min_loc = np.min(all_v, axis=0) - pad
            max_loc = np.max(all_v, axis=0) + pad
            local_bbox = (min_loc, max_loc, max_loc - min_loc)
        else:
            local_bbox = (np.array([-30.0, -30.0, -30.0], dtype=np.float32), np.array([30.0, 30.0, 30.0], dtype=np.float32), np.array([60.0, 60.0, 60.0], dtype=np.float32))

        child_bounds = []
        for c in self.children:
            v = c.get_vertices(None) if hasattr(c, "get_vertices") else None
            if v is not None and len(v) > 0:
                child_bounds.append((np.min(v, axis=0).astype(np.float32), np.max(v, axis=0).astype(np.float32)))
            else:
                try:
                    b_min, b_max, _ = c.bounding_box
                    child_bounds.append((np.asarray(b_min, dtype=np.float32), np.asarray(b_max, dtype=np.float32)))
                except Exception:
                    child_bounds.append((np.full(3, -1e5, dtype=np.float32), np.full(3, 1e5, dtype=np.float32)))

        child_mins = np.array([b[0] for b in child_bounds], dtype=np.float32)
        child_maxs = np.array([b[1] for b in child_bounds], dtype=np.float32)
        op_radius = float(max(getattr(self._op, "k", 0.0), getattr(self._op, "r", 0.0)))
        margin = max(2.0, op_radius * 1.5 + 2.0)
        children_list = list(self.children)

        class SDFGroupChunkEvaluator:
            """SDF evaluator with vectorized AABB broadphase child pruning per chunk."""
            supports_chunk_bbox = True

            def __init__(self, children, op, c_mins, c_maxs, marg):
                self.children = children
                self.op = op
                self.c_mins = c_mins
                self.c_maxs = c_maxs
                self.marg = marg

            def __call__(self, p, chunk_bbox=None):
                p_arr = np.asarray(p, dtype=np.float32)
                if not self.children:
                    return np.full(len(p_arr), float("inf"), dtype=np.float32)
                if chunk_bbox is not None and len(self.children) > 4:
                    c_min, c_max = chunk_bbox
                    delta = np.maximum(0.0, np.maximum(c_min - self.c_maxs, self.c_mins - c_max))
                    dists = np.linalg.norm(delta, axis=1)
                    active_mask = dists <= self.marg
                    active_children = [c for c, m in zip(self.children, active_mask) if m]
                    if not active_children:
                        return np.full(len(p_arr), 100.0, dtype=np.float32)
                    child_dists = [c.signed_distance(p_arr) for c in active_children]
                    return self.op(child_dists)
                else:
                    child_dists = [c.signed_distance(p_arr) for c in self.children]
                    return self.op(child_dists)

        local_sdf = SDFGroupChunkEvaluator(children_list, self._op, child_mins, child_maxs, margin)

        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=local_sdf,
            bounding_box=local_bbox,
            resolution=res,
            gradient_func=self.signed_distance_gradient_local,
            chunk_size=chunk_size,
            workers=workers,
            progress=pm,
        )

        if do_simplify and MeshSimplifier is not None and len(verts) > 0 and len(faces) > 0:
            res_val = res if isinstance(res, int) else max(res)
            bbox_dim = float(np.max(local_bbox[2]))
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
                progress=pm,
            )

            if verts is None:
                verts = np.empty((0, 3), dtype=np.float32)
            if faces is None:
                faces = np.empty((0, 3), dtype=np.int32)
            self._vertices = verts
            self._faces = faces
            self._mesh_cached = True
            self.recompute_normals()
        else:
            if verts is None:
                verts = np.empty((0, 3), dtype=np.float32)
            if faces is None:
                faces = np.empty((0, 3), dtype=np.int32)
            if v_norms is None:
                v_norms = np.empty((0, 3), dtype=np.float32)
            if f_norms is None:
                f_norms = np.empty((0, 3), dtype=np.float32)
            self._vertices = verts
            self._faces = faces
            self._vertex_normals = v_norms
            self._normals = f_norms
            self._mesh_cached = True

        if self._origin_mode == OriginMode.GROUND and self._vertices is not None and len(self._vertices) > 0:
            min_z = float(np.min(self._vertices[:, 2]))
            self._vertices[:, 2] -= min_z
            self._z_ground_offset = -min_z
            self.recompute_normals()
        else:
            self._z_ground_offset = 0.0

        self.invalidate_transform_cache()
        self._cached_bbox = None
        self._cached_world_verts = None
        self._cached_faces = None
        self._cached_normals = None
        self._cached_vertex_normals = None
        self._cached_face_colors = None
        self._cached_surface_area = None
        self._cached_volume = None
        self._cached_face_count = None
        self._cached_vertex_count = None

    def recompute_normals(self) -> None:
        """Calculate canonical unit face and vertex normal vectors on local SDF mesh."""
        MeshObject.recompute_normals(self)
        for child in self.children:
            if child is not None and hasattr(child, "recompute_normals"):
                child.recompute_normals()

    def get_vertices(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        if self._vertices is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_vertices(self, parent_transform)

    def get_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        if self._normals is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_normals(self, parent_transform)

    def get_vertex_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        if self._vertex_normals is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_vertex_normals(self, parent_transform)

    def get_faces(self, offset: int = 0) -> np.ndarray:
        if self._faces is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_faces(self, offset)

    @property
    def vertex_count(self) -> int:
        if not self._mesh_cached or self._vertices is None:
            self.construct_mesh()
        return len(self._vertices) if self._vertices is not None else 0

    @property
    def face_count(self) -> int:
        if not self._mesh_cached or self._faces is None:
            self.construct_mesh()
        return len(self._faces) if self._faces is not None else 0

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Bounding box of synthesized CSG mesh in world space: (min_xyz, max_xyz, size_xyz).
        """
        if self._cached_bbox is not None:
            return self._cached_bbox
        verts = self.get_vertices()
        if len(verts) == 0:
            zeros = np.zeros(3, dtype=np.float32)
            self._cached_bbox = (zeros, zeros, zeros)
            return self._cached_bbox
        min_xyz = np.min(verts, axis=0)
        max_xyz = np.max(verts, axis=0)
        size_xyz = max_xyz - min_xyz
        self._cached_bbox = (min_xyz, max_xyz, size_xyz)
        return self._cached_bbox

    @property
    def centroid(self) -> np.ndarray:
        """Centroid of synthesized CSG mesh bounding box in world space."""
        min_xyz, max_xyz, _ = self.bounding_box
        return (min_xyz + max_xyz) / 2.0

    @property
    def surface_area(self) -> float:
        """Total surface area of the synthesized CSG mesh."""
        return MeshObject.surface_area.fget(self)

    @property
    def volume(self) -> float:
        """Total enclosed volume of the synthesized CSG mesh."""
        return MeshObject.volume.fget(self)

    @property
    def face_colors(self) -> np.ndarray:
        """Array of (N_faces, 4) colors corresponding to synthesized CSG mesh faces."""
        if self._cached_face_colors is not None:
            return self._cached_face_colors.copy()
        faces = self.get_faces()
        if len(faces) == 0:
            res = np.empty((0, 4), dtype=np.uint8)
        else:
            res = np.tile(np.array(self.color, dtype=np.uint8), (len(faces), 1))
        self._cached_face_colors = res
        return res.copy()

    def to_mesh_object(self, name: Optional[str] = None) -> MeshObject:
        """Export the constructed merged SDF mesh as a standalone MeshObject."""
        if not self._mesh_cached or len(self._vertices) == 0:
            self.construct_mesh()
        obj_name = name or f"{self.name}_Mesh"
        mesh_obj = MeshObject(
            name=obj_name,
            vertices=self._vertices.copy(),
            faces=self._faces.copy(),
            color=self.color
        )
        if self._normals is not None and len(self._normals) > 0:
            mesh_obj._normals = self._normals.copy()
        if self._vertex_normals is not None and len(self._vertex_normals) > 0:
            mesh_obj._vertex_normals = self._vertex_normals.copy()
        mesh_obj.transform_matrix = self.transform_matrix.copy()
        return mesh_obj


# Alias for naming preference
SDFObjectsGroup = SDFGroup


# ==============================================================================
# Helper Functions: Extract Scene Objects & Merge to SDFGroup
# ==============================================================================

def extract_leaf_objects(
    root: Union[MeshObject, Sequence[MeshObject]],
    parent_transform: Optional[np.ndarray] = None
) -> List[MeshObject]:
    """
    Recursively extract all leaf MeshObjects with accumulated world transforms.
    Ensures that when leaf objects are gathered into a new SDFGroup, their positions,
    orientations, and scales exactly match their scene positions.
    """
    if isinstance(root, (list, tuple)):
        result = []
        for item in root:
            result.extend(extract_leaf_objects(item, parent_transform))
        return result

    current_transform = combine_transforms(parent_transform, root.transform_matrix)

    # If it's a leaf object (has no children or empty children)
    if not hasattr(root, "children") or not root.children:
        leaf_copy = copy.copy(root)
        leaf_copy.transform_matrix = current_transform
        return [leaf_copy]

    # If it's a group, recurse over children
    leaves = []
    for child in root.children:
        leaves.extend(extract_leaf_objects(child, current_transform))
    return leaves


def merge_to_sdf_group(
    model: Union[MeshObject, Sequence[MeshObject]],
    op: Union[CSGOperation, str, Callable] = CSGOperation.UNION,
    voxel_size: Optional[float] = 1.0,
    resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
    k: float = 4.0,
    simplify: bool = True,
    simplifier: Optional[MeshSimplifier] = None,
    origin_mode: Optional[Union[OriginMode, str]] = None,
    name: str = "SDF_Merged_Group",
    color: Optional[Tuple[int, int, int, int]] = None,
    chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
    workers: Optional[int] = None,
    verbose: bool = True,
    progress: Optional[ProgressManager] = None,
    **op_kwargs
) -> SDFGroup:
    """
    Extract all objects from a scene or hierarchy, combine them into an SDFGroup,
    and construct a single, watertight, seamless polygonal mesh using CSG SDF evaluation.

    Args:
        model: Scene model, ObjectGroup, SDFGroup, or sequence of MeshObjects.
        op: CSG operation (CSGOperation.UNION, CSGOperation.SMOOTH_UNION, DIFFERENCE, etc.). Default: UNION.
        voxel_size: Sampling grid step size in millimeters (e.g. 1.0, 0.5, 2.0 mm).
                    Automatically derives anisotropic (nx, ny, nz) grid resolution from bounding box.
        resolution: Optional explicit grid resolution override (e.g. 48 or (48, 48, 32)). Overrides voxel_size if set.
        k: Smooth blend radius or chamfer radius in mm (passed to smooth/chamfer operators). Default: 4.0 mm.
        simplify: Whether to decimate/clean the resulting mesh via MeshSimplifier. Default: True.
        simplifier: Optional custom MeshSimplifier instance.
        origin_mode: 'ground' (flush on Z=0) or 'center'. Inherits from active model if None.
        name: Name for the resulting SDFGroup.
        color: Optional RGBA color tuple. Inherits from model if None.
        chunk_size: Optional chunk block dimension (e.g. 64) for memory-bounded meshing.
        workers: Optional number of worker threads for parallel chunk meshing (default: CPU count up to 8).
        verbose: If True, prints diagnostic information.
        **op_kwargs: Additional parameters passed to the SDF functor.

    Returns:
        Constructed SDFGroup containing the single merged mesh.
    """
    # 1. Resolve operation
    csg_op = CSGOperation.from_value(op) if isinstance(op, (str, CSGOperation)) else op
    if isinstance(csg_op, CSGOperation):
        functor = SDFOps.from_name(csg_op, k=k, r=k, **op_kwargs)
    elif callable(csg_op):
        functor = csg_op
    else:
        functor = UnionOp()

    # 2. Extract objects with world transforms
    leaves = extract_leaf_objects(model)
    if not leaves:
        leaves = [model] if isinstance(model, MeshObject) else list(model)

    # 3. Resolve origin mode and color
    if origin_mode is not None:
        act_origin_mode = OriginMode.from_value(origin_mode)
    elif hasattr(model, "origin_mode"):
        act_origin_mode = OriginMode.from_value(getattr(model, "origin_mode"))
    elif len(leaves) > 0 and hasattr(leaves[0], "origin_mode"):
        act_origin_mode = OriginMode.from_value(getattr(leaves[0], "origin_mode"))
    else:
        act_origin_mode = OriginMode.GROUND

    act_color = color or (getattr(model, "color", (200, 200, 210, 255)) if isinstance(model, MeshObject) else (200, 200, 210, 255))

    # 4. Resolve grid resolution (from voxel_size in mm or explicit resolution)
    if resolution is not None:
        act_res = resolution
    elif voxel_size is not None and float(voxel_size) > 0:
        vs = float(voxel_size)
        child_verts = [leaf.get_vertices(None) for leaf in leaves if leaf.vertex_count > 0]
        if child_verts:
            all_v = np.vstack(child_verts)
            op_radius = float(max(k, getattr(functor, "k", 0.0), getattr(functor, "r", 0.0)))
            pad = max(2.0, op_radius * 0.6)
            min_loc = np.min(all_v, axis=0) - pad
            max_loc = np.max(all_v, axis=0) + pad
            bbox_size = max_loc - min_loc
        else:
            bbox_size = np.array([60.0, 60.0, 60.0], dtype=np.float32)

        nx = max(8, min(4096, int(round(float(bbox_size[0]) / vs)) + 1))
        ny = max(8, min(4096, int(round(float(bbox_size[1]) / vs)) + 1))
        nz = max(8, min(4096, int(round(float(bbox_size[2]) / vs)) + 1))
        act_res = (nx, ny, nz)
    else:
        act_res = 48

    if verbose:
        op_label = csg_op.value if isinstance(csg_op, CSGOperation) else getattr(functor, "__name__", "custom")
        print(f"[merge_to_sdf_group] Collected {len(leaves)} objects into SDFGroup.")
        print(f"                     CSG Op: {op_label}, Grid Res: {act_res}, Origin: {act_origin_mode.value}")

    # 5. Create SDFGroup and construct the single merged mesh
    group = SDFGroup(
        name=name,
        objects=leaves,
        op=functor,
        resolution=act_res,
        color=act_color,
        simplify=simplify,
        simplifier=simplifier,
        origin_mode=act_origin_mode,
        **op_kwargs
    )
    group.construct_mesh(
        resolution=act_res,
        simplify=simplify,
        simplifier=simplifier,
        chunk_size=chunk_size,
        workers=workers,
        progress=progress,
    )

    if verbose:
        print(f"[merge_to_sdf_group] Successfully merged into single mesh: {group.face_count:,} faces, {group.vertex_count:,} verts.")

    return group


__all__ = [
    "SDFOperation",
    "UnionOp",
    "IntersectionOp",
    "DifferenceOp",
    "SmoothUnionOp",
    "SmoothIntersectionOp",
    "SmoothDifferenceOp",
    "AddOp",
    "SubtractOp",
    "BlendOp",
    "XorOp",
    "ChamferUnionOp",
    "ChamferDifferenceOp",
    "ChamferIntersectionOp",
    "SDFOps",
    "SDFModel",
    "SDFObject",
    "SDFGroup",
    "SDFObjectsGroup",
    "OriginMode",
    "CSGOperation",
    "extract_leaf_objects",
    "merge_to_sdf_group",
]
