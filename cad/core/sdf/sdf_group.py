"""
SDFGroup Composite Container Module.
"""

from __future__ import annotations
from typing import Tuple, Optional, List, Union, Callable, Any
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.enums import OriginMode, CSGOperation, EvaluationPath
from ..geometry.transform import combine_transforms, compose_transform_matrix
from ..modeling.remesh import MeshSimplifier
from ..common.progress import ProgressManager
from .sdf_mesher import SDFMesher
from .sdf_helpers import _is_brep_capable_child, resolve_evaluation_path
from .sdf_operations import SDFOperation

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
        path: Union[EvaluationPath, str] = EvaluationPath.AUTO,
        **op_kwargs
    ):
        self._mesh_resolution: Union[int, Tuple[int, int, int]] = resolution
        self.simplify_enabled: bool = simplify
        self.simplifier: Optional[MeshSimplifier] = simplifier
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._z_ground_offset: float = 0.0
        self._path: EvaluationPath = EvaluationPath.from_value(path)
        self._evaluated_path: Optional[EvaluationPath] = None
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

    @property
    def path(self) -> EvaluationPath:
        """The evaluation path configuration (AUTO, CSG, SDF)."""
        return self._path

    @path.setter
    def path(self, val: Union[EvaluationPath, str]) -> None:
        p = EvaluationPath.from_value(val)
        if p != self._path:
            self._path = p
            if getattr(self, "_init_done", False):
                self.invalidate_cache()
                self.construct_mesh()

    evaluation_path = path

    @property
    def is_sdf_object(self) -> bool:
        """
        Check if this SDFGroup evaluated as an SDF object.
        Note: an SDFGroup evaluated via CSG path is an exact manifold mesh, NOT an SDF object.
        """
        if self._evaluated_path is not None:
            return self._evaluated_path == EvaluationPath.SDF
        return resolve_evaluation_path(self._op, self.children, self._path) == EvaluationPath.SDF

    def get_result_type(self) -> type:
        """
        Quick inspection method returning the result representation class:
        MeshObject (CSG), SDFModel (SDF), or BRepObject (BREP).
        """
        path = (
            self._evaluated_path
            if self._evaluated_path is not None
            else resolve_evaluation_path(self._op, self.children, self._path)
        )
        if path == EvaluationPath.BREP:
            from ..brep.brep_object import BRepObject
            return BRepObject
        if path == EvaluationPath.SDF:
            from .sdf_model import SDFModel
            return SDFModel
        return MeshObject

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """
        Convert this SDFGroup into a BRepObject.
        Returns the exact B-rep boolean result if evaluated via EvaluationPath.BREP (or if all
        children and the operation support B-rep), otherwise converts the evaluated mesh.
        """
        cached = getattr(self, "_brep_object", None)
        if cached is not None:
            from ..brep.brep_object import BRepObject
            res = BRepObject(
                cached.shape,
                name=self.name,
                color=self._color,
                mesh_resolution=self.mesh_resolution,
            )
            res._transform = self._transform.copy()
            return res

        if getattr(self._op, "supports_brep", False) and self.children and all(_is_brep_capable_child(c) for c in self.children):
            try:
                brep_obj = self._op.construct_brep(self, parent_transform=None)
                if brep_obj is not None:
                    brep_obj._transform = self._transform.copy()
                    return brep_obj
            except Exception:
                pass

        return super().to_brep(sew=sew, tolerance=tolerance)

    def update_parameters(self, **kwargs) -> None:
        """Update SDFGroup parameters and regenerate mesh."""
        modified = False
        if "path" in kwargs:
            self._path = EvaluationPath.from_value(kwargs["path"])
            modified = True
        if "evaluation_path" in kwargs:
            self._path = EvaluationPath.from_value(kwargs["evaluation_path"])
            modified = True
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
    def operation(self) -> SDFOperation:
        return self._op

    def set_operation(
        self,
        op: Union[CSGOperation, str, Callable, SDFOperation],
        **kwargs
    ) -> SDFGroup:
        """Set the operation (e.g. UnionOp(), SolidifyOp(), PlugOp(), CSGOperation.UNION, 'difference', or callable)."""
        self._op = SDFOperation.from_op(op, **kwargs)
        self.invalidate_cache()
        return self

    # ---------------- Signed Distance Function (SDF) ----------------

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate the combined signed distance field in local coordinates.
        Delegates to operation.eval_sdf(self.children, pt).
        """
        if not self.children:
            p = np.asarray(point, dtype=np.float32)
            return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)

        pt = point
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            if isinstance(pt, np.ndarray):
                pt = pt.copy()
                pt[..., 2] -= self._z_ground_offset

        if hasattr(self._op, "eval_sdf"):
            return self._op.eval_sdf(self.children, pt)
        child_dists = [child.signed_distance(pt) for child in self.children]
        return self._op(child_dists)

    def signed_distance(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate the combined signed distance field across all children using the active functor.
        Transforms query point from world to local space, delegates to children, applies functor,
        and scales by group's scale factor. If this SDFGroup is vertex-skinned, falls back to
        numerical triangle-mesh SDF on the deformed mesh vertices.
        """
        sb = getattr(self, "_skin_binding", None)
        if sb is not None:
            sb.ensure_updated(self)
            if getattr(sb, "weights", None) is not None:
                p_loc = self.world_to_local(point)
                dist = self._numerical_signed_distance_local(p_loc)
                min_scale = float(np.min(np.abs(self._transform.scale)))
                if isinstance(dist, np.ndarray):
                    return dist * min_scale
                return float(dist) * min_scale
        p_loc = self.world_to_local(point)
        dist = self.signed_distance_local(p_loc)
        min_scale = float(np.min(np.abs(self._transform.scale)))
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
            return self.signed_distance_local(pt)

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


        # Determine execution path using universal resolver
        active_path = resolve_evaluation_path(self._op, self.children, self._path)
        self._evaluated_path = active_path
        self._brep_object = None

        if active_path == EvaluationPath.BREP and chunk_size is None:
            try:
                brep_obj = self._op.construct_brep(self, parent_transform=None)
                if brep_obj is not None:
                    self._brep_object = brep_obj
                    self._vertices = np.array(brep_obj._vertices, dtype=np.float32, copy=True)
                    self._faces = np.array(brep_obj._faces, dtype=np.int32, copy=True)
                    self._mesh_cached = True
                    if self._origin_mode == OriginMode.GROUND and len(self._vertices) > 0:
                        min_z = float(np.min(self._vertices[:, 2]))
                        self._vertices[:, 2] -= min_z
                        self._z_ground_offset = -min_z
                    else:
                        self._z_ground_offset = 0.0
                    self.recompute_normals()
                    self.invalidate_transform_cache()
                    self._sync_skin_binding_after_rebuild()
                    return
            except Exception:
                # Fallback to CSG if B-rep boolean fails
                active_path = EvaluationPath.CSG if getattr(self._op, "supports_csg", False) else EvaluationPath.SDF
                self._evaluated_path = active_path

        if active_path == EvaluationPath.CSG and chunk_size is None:
            try:
                mesh_data = self._op.construct_mesh(
                    self,
                    resolution=res,
                    simplify=do_simplify,
                    simplifier=active_simplifier,
                    chunk_size=chunk_size,
                    workers=workers,
                    progress=pm,
                )
                if mesh_data is not None and len(mesh_data[0]) > 0 and len(mesh_data[1]) > 0:
                    self._vertices = np.array(mesh_data[0], dtype=np.float32, copy=True)
                    self._faces = np.array(mesh_data[1], dtype=np.int32, copy=True)
                    self._mesh_cached = True
                    if self._origin_mode == OriginMode.GROUND and len(self._vertices) > 0:
                        min_z = float(np.min(self._vertices[:, 2]))
                        self._vertices[:, 2] -= min_z
                        self._z_ground_offset = -min_z
                    else:
                        self._z_ground_offset = 0.0

                    self.recompute_normals()
                    self.invalidate_transform_cache()
                    self._sync_skin_binding_after_rebuild()
                    return
                elif getattr(self._op, "supports_csg", False):
                    self._vertices = np.empty((0, 3), dtype=np.float32)
                    self._faces = np.empty((0, 3), dtype=np.int32)
                    self._mesh_cached = True
                    self.invalidate_transform_cache()
                    self._sync_skin_binding_after_rebuild()
                    return
            except Exception:
                # If CSG boolean evaluation fails, fallback to SDF mesher
                self._evaluated_path = EvaluationPath.SDF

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
            if isinstance(res, (int, float)):
                res_val = int(res)
            elif isinstance(res, (tuple, list)) and len(res) > 0:
                res_val = max(res)
            else:
                res_val = 32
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
        self._sync_skin_binding_after_rebuild()

    def _sync_skin_binding_after_rebuild(self) -> None:
        """Re-sync vertex skinning weights & rest vertices when SDFGroup topology is rebuilt."""
        self._face_colors = None
        self._cached_face_colors = None
        sb = getattr(self, "_skin_binding", None)
        if sb is None or getattr(sb, "weights", None) is None or not getattr(sb, "bones", None):
            return
        if self._vertices is None or len(self._vertices) == 0:
            sb.rest_vertices = np.empty((0, 3), dtype=np.float32)
            sb.num_vertices = 0
            sb.weights = np.empty((0, len(sb.bones)), dtype=np.float32)
            return
        from ..geometry.skinning import compute_bone_weights

        self._rest_vertices = self._vertices.copy()
        sb.rest_vertices = self._vertices.copy()
        sb.num_vertices = len(self._vertices)
        sb.weights = compute_bone_weights(
            self,
            sb.bones,
            method="distance",
            power=4.0,
            max_influences=4,
            smooth_iters=2,
        )
        sb._dirty = True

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
        custom_fc = getattr(self, "_face_colors", None)
        if custom_fc is not None and len(custom_fc) == len(faces):
            res = np.asarray(custom_fc, dtype=np.uint8)
        elif len(faces) == 0:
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

__all__ = ["SDFGroup", "SDFObjectsGroup"]
