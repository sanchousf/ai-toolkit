"""
3D ObjectGroup Hierarchical Container Module.
Provides ObjectGroup (and ObjectsGroup alias) for grouping MeshObjects in a 3D scene graph.
"""

from __future__ import annotations
from typing import (
    Dict,
    Tuple,
    Optional,
    List,
    Union,
    Iterator,
    Callable,
    Sequence,
    Set,
    Any,
    TYPE_CHECKING,
)
import numpy as np

from .object import MeshObject
from .transform import (
    Transform,
    combine_transforms,
    local_to_world as local_to_world_fn,
    world_to_local as world_to_local_fn,
    transform_normals as transform_normals_fn,
)

class ObjectGroup(MeshObject):
    """
    Hierarchical Container of MeshObjects in a 3D Scene Graph.
    Propagates parent transformations down to children when computing world vertices and normals,
    and transforms query points from world to local space when evaluating signed distance functions.
    """

    def __init__(
        self,
        name: str = "ObjectGroup",
        objects: Optional[List[MeshObject]] = None,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        user_data: Any = None,
        visible: bool = True,
    ):
        self.children: List[MeshObject] = []
        super().__init__(name=name, color=color, user_data=user_data, visible=visible)
        self._cached_world_verts: Optional[np.ndarray] = None
        self._cached_faces: Optional[np.ndarray] = None
        self._cached_normals: Optional[np.ndarray] = None
        self._cached_vertex_normals: Optional[np.ndarray] = None
        self._cached_face_colors: Optional[np.ndarray] = None
        self._cached_bbox: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._cached_volume: Optional[float] = None
        self._cached_surface_area: Optional[float] = None
        self._cached_face_count: Optional[int] = None
        self._cached_vertex_count: Optional[int] = None
        if objects:
            for obj in list(objects):
                self.add(obj)

    @classmethod
    def from_objects(
        cls,
        objects: List[MeshObject],
        name: str = "ObjectGroup",
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        user_data: Any = None,
        visible: bool = True,
    ) -> "ObjectGroup":
        """Construct an ObjectGroup from a list of objects with keyword-friendly ordering."""
        return cls(name=name, objects=objects, color=color, user_data=user_data, visible=visible)

    def invalidate_transform_cache(self) -> None:
        """Invalidate world-space transformed geometry and bounding box caches."""
        if getattr(self, "_is_invalidating_transform", False):
            return
        self._is_invalidating_transform = True
        try:
            self._cached_world_verts = None
            self._cached_normals = None
            self._cached_vertex_normals = None
            self._cached_bbox = None
            super().invalidate_transform_cache()
            for child in list(getattr(self, "children", [])):
                if hasattr(child, "invalidate_transform_cache"):
                    child.invalidate_transform_cache()
        finally:
            self._is_invalidating_transform = False

    def invalidate_cache(self) -> None:
        """Invalidate the geometry cache and propagate up to parent if present."""
        self.invalidate_transform_cache()
        self._mesh_cached = False
        self._cached_faces = None
        self._cached_face_colors = None
        self._cached_volume = None
        self._cached_surface_area = None
        self._cached_face_count = None
        self._cached_vertex_count = None
        p = getattr(self, "_parent", None)
        visited = {id(self)}
        while p is not None and id(p) not in visited:
            visited.add(id(p))
            if hasattr(p, "_cached_faces"):
                p._cached_faces = None
                p._cached_face_colors = None
                p._cached_volume = None
                p._cached_surface_area = None
                p._cached_face_count = None
                p._cached_vertex_count = None
                p._mesh_cached = False
            p = getattr(p, "_parent", None)

    # ---------------- Container Operations ----------------

    def add(self, *objects: MeshObject) -> ObjectGroup:
        """Add one or more child MeshObjects to this group."""
        modified = False
        for obj in objects:
            is_mesh_obj = (
                isinstance(obj, MeshObject)
                or any(c.__name__ == "MeshObject" for c in getattr(obj, "__class__", type(obj)).__mro__)
                or hasattr(obj, "get_vertices")
            )
            if is_mesh_obj and obj is not self and obj not in self.children:
                # Prevent cyclic parenting: do not add if obj is an ancestor of self
                curr = self
                cycle = False
                while curr is not None:
                    if curr is obj:
                        cycle = True
                        break
                    curr = getattr(curr, "_parent", None)
                if cycle:
                    continue

                old_parent = getattr(obj, "_parent", None)
                if old_parent is not None and old_parent is not self:
                    is_csg = hasattr(old_parent, "_op") or hasattr(self, "_op")
                    if not is_csg:
                        try:
                            old_parent.remove(obj)
                        except Exception:
                            pass
                obj._parent = self
                self.children.append(obj)
                modified = True
        if modified:
            self.invalidate_structure()
        return self

    def append(self, obj: MeshObject) -> ObjectGroup:
        return self.add(obj)

    def extend(self, objects: List[MeshObject]) -> ObjectGroup:
        return self.add(*objects)

    def remove(self, obj: MeshObject) -> None:
        if obj in self.children:
            if getattr(obj, "_parent", None) is self:
                obj._parent = None
            self.children.remove(obj)
            self.invalidate_structure()

    def clear(self) -> None:
        if self.children:
            for child in self.children:
                if getattr(child, "_parent", None) is self:
                    child._parent = None
            self.children.clear()
            self.invalidate_structure()

    def __len__(self) -> int:
        return len(self.children)

    def __iter__(self) -> Iterator[MeshObject]:
        return iter(self.children)

    def __getitem__(self, index: int) -> MeshObject:
        return self.children[index]

    # ---------------- Hierarchical Transformation Pipeline ----------------

    def get_child_transform(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute the cumulative parent transform to pass down to child objects."""
        return combine_transforms(parent_transform, self.transform_matrix)

    def get_vertices(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Collect and transform vertices from all children using compound world transformation.
        Caches combined result in world space.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)

        if parent_transform is None and self._cached_world_verts is not None:
            return self._cached_world_verts.copy()

        M = self.get_child_transform(parent_transform)
        child_verts = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cv = child.get_vertices(M)
            if cv is not None and len(cv) > 0:
                child_verts.append(cv)

        if not child_verts:
            res = np.empty((0, 3), dtype=np.float32)
        else:
            res = np.vstack(child_verts)

        if parent_transform is None:
            self._cached_world_verts = res
        return res.copy() if parent_transform is None else res

    def get_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Collect and transform face normals from all children.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)

        if parent_transform is None and self._cached_normals is not None:
            return self._cached_normals.copy()

        M = self.get_child_transform(parent_transform)
        child_norms = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cn = child.get_normals(M)
            if cn is not None and len(cn) > 0:
                child_norms.append(cn)

        if not child_norms:
            res = np.empty((0, 3), dtype=np.float32)
        else:
            res = np.vstack(child_norms)

        if parent_transform is None:
            self._cached_normals = res
        return res.copy() if parent_transform is None else res

    def get_vertex_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Collect and transform vertex normals from all children.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)

        if parent_transform is None and self._cached_vertex_normals is not None:
            return self._cached_vertex_normals.copy()

        M = self.get_child_transform(parent_transform)
        child_vnorms = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cvn = child.get_vertex_normals(M)
            if cvn is not None and len(cvn) > 0:
                child_vnorms.append(cvn)

        if not child_vnorms:
            res = np.empty((0, 3), dtype=np.float32)
        else:
            res = np.vstack(child_vnorms)

        if parent_transform is None:
            self._cached_vertex_normals = res
        return res.copy() if parent_transform is None else res

    def get_faces(self, offset: int = 0) -> np.ndarray:
        """
        Merge triangular faces from all children with cascading vertex index offsets.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.int32)

        if offset == 0 and self._cached_faces is not None:
            return self._cached_faces.copy()

        all_faces = []
        curr_offset = offset
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cf = child.get_faces(curr_offset)
            if cf is not None and len(cf) > 0:
                all_faces.append(cf)
            curr_offset += getattr(child, "vertex_count", 0)

        if not all_faces:
            res = np.empty((0, 3), dtype=np.int32)
        else:
            res = np.vstack(all_faces)

        if offset == 0:
            self._cached_faces = res
        return res.copy() if offset == 0 else res

    @property
    def vertex_count(self) -> int:
        """Total number of unique vertices aggregated across all child objects."""
        if not getattr(self, "visible", True):
            return 0
        if self._cached_vertex_count is not None:
            return self._cached_vertex_count
        self._cached_vertex_count = sum(child.vertex_count for child in self.children if child and getattr(child, "visible", True))
        return self._cached_vertex_count

    @property
    def face_count(self) -> int:
        """Total number of triangular faces aggregated across all child objects."""
        if not getattr(self, "visible", True):
            return 0
        if self._cached_face_count is not None:
            return self._cached_face_count
        self._cached_face_count = sum(child.face_count for child in self.children if child and getattr(child, "visible", True))
        return self._cached_face_count

    @property
    def face_colors(self) -> np.ndarray:
        """Array of (N_faces, 4) colors corresponding to each child object face."""
        if not getattr(self, "visible", True):
            return np.empty((0, 4), dtype=np.uint8)
        if self._cached_face_colors is not None:
            return self._cached_face_colors.copy()

        child_cols = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            fc = child.face_colors
            if len(fc) > 0:
                child_cols.append(fc)

        if not child_cols:
            res = np.empty((0, 4), dtype=np.uint8)
        else:
            res = np.vstack(child_cols)

        self._cached_face_colors = res
        return res.copy()

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Unified bounding box encapsulating all child objects in world space: (min_xyz, max_xyz, size_xyz).
        """
        if not getattr(self, "visible", True):
            zeros = np.zeros(3, dtype=np.float32)
            return (zeros, zeros, zeros)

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
        """Centroid of the unified bounding box in world space."""
        min_xyz, max_xyz, _ = self.bounding_box
        return (min_xyz + max_xyz) / 2.0

    @property
    def surface_area(self) -> float:
        """Total surface area summed across all child objects."""
        if not getattr(self, "visible", True):
            return 0.0
        if self._cached_surface_area is not None:
            return self._cached_surface_area
        self._cached_surface_area = float(sum(child.surface_area for child in self.children if child and getattr(child, "visible", True)))
        return self._cached_surface_area

    @property
    def volume(self) -> float:
        """Total volume summed across all child objects."""
        if not getattr(self, "visible", True):
            return 0.0
        if self._cached_volume is not None:
            return self._cached_volume
        self._cached_volume = float(sum(child.volume for child in self.children if child and getattr(child, "visible", True)))
        return self._cached_volume

    def recompute_normals(self) -> None:
        """Recompute normals for all child objects."""
        for child in self.children:
            child.recompute_normals()

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: bool = True,
        simplifier: Optional[Any] = None,
    ) -> None:
        """
        ObjectGroup container meshes are dynamically aggregated from its child objects.
        Explicitly no-op to prevent running expensive marching-cubes meshing on composite containers.
        """
        pass

    # ---------------- Signed Distance Function (SDF) Union ----------------

    def _has_analytical_sdf_internal(self) -> bool:
        """Return True if all visible children have analytical SDFs."""
        visible_children = [c for c in self.children if c is not None and getattr(c, "visible", True)]
        if not visible_children:
            return False
        return all(bool(getattr(c, "has_analytical_sdf", False)) for c in visible_children)

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Signed distance for the union of all child objects in local space:
        queries each child and computes minimum distance.
        """
        if not self.children:
            p = np.asarray(point, dtype=np.float32)
            return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)

        child_dists = [child.signed_distance(point) for child in self.children]
        p_arr = np.asarray(point, dtype=np.float32)
        if p_arr.ndim == 1:
            return float(min(child_dists))
        else:
            return np.minimum.reduce(child_dists)

    def signed_distance(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Signed distance for the union of all child objects in the group:
        Transforms point from world to local space, queries each child,
        computes minimum distance, and scales by group's scale factor.
        """
        p_loc = self.world_to_local(point)
        min_scale = float(np.min(np.abs(self._transform.scale)))
        d = self.signed_distance_local(p_loc)
        if isinstance(d, np.ndarray):
            return d * min_scale
        return float(d) * min_scale

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """
        Evaluate gradient of ObjectGroup union in local space using child signed distances.
        """
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        dx = np.array([eps, 0.0, 0.0], dtype=np.float32)
        dy = np.array([0.0, eps, 0.0], dtype=np.float32)
        dz = np.array([0.0, 0.0, eps], dtype=np.float32)

        def eval_local_union(pt):
            child_dists = [child.signed_distance(pt) for child in self.children]
            if isinstance(child_dists[0], np.ndarray) and child_dists[0].ndim > 0:
                return np.minimum.reduce(child_dists)
            return float(min(child_dists))

        d_px = np.asarray(eval_local_union(pts + dx), dtype=np.float32)
        d_nx = np.asarray(eval_local_union(pts - dx), dtype=np.float32)
        d_py = np.asarray(eval_local_union(pts + dy), dtype=np.float32)
        d_ny = np.asarray(eval_local_union(pts - dy), dtype=np.float32)
        d_pz = np.asarray(eval_local_union(pts + dz), dtype=np.float32)
        d_nz = np.asarray(eval_local_union(pts - dz), dtype=np.float32)

        gx = (d_px - d_nx) / (2.0 * eps)
        gy = (d_py - d_ny) / (2.0 * eps)
        gz = (d_pz - d_nz) / (2.0 * eps)

        grad = np.stack([gx, gy, gz], axis=-1)
        norms = np.linalg.norm(grad, axis=-1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normalized_grad = grad / safe_norms

        return normalized_grad[0] if is_single else normalized_grad

    # ---------------- Skeletal Rigging & Linear Blend Skinning ----------------

    @property
    def skin_binding(self) -> Optional[Any]:
        """Active SkinBinding instance if this MeshObject is rigged/skinned."""
        return getattr(self, "_skin_binding", None)

    @skin_binding.setter
    def skin_binding(self, binding: Optional[Any]) -> None:
        old_binding = getattr(self, "_skin_binding", None)
        if old_binding is not None and getattr(old_binding, "bones", None):
            for b in old_binding.bones:
                if hasattr(b, "_unregister_skinned_target"):
                    b._unregister_skinned_target(self)
        self._skin_binding = binding
        self._cached_weight_face_colors = None
        if binding is not None and getattr(binding, "bones", None):
            for b in binding.bones:
                if hasattr(b, "_register_skinned_target"):
                    b._register_skinned_target(self)

    @property
    def binding(self) -> Optional[Any]:
        """Alias for skin_binding."""
        return self.skin_binding

    @binding.setter
    def binding(self, binding: Optional[Any]) -> None:
        self.skin_binding = binding

    @property
    def rest_vertices(self) -> Optional[np.ndarray]:
        """Reference un-deformed canonical vertices in rest bind pose."""
        return getattr(self, "_rest_vertices", None)

    @rest_vertices.setter
    def rest_vertices(self, verts: Optional[np.ndarray]) -> None:
        self._rest_vertices = np.asarray(verts, dtype=np.float32).copy() if verts is not None else None

    @property
    def rest_transform(self) -> Optional[Transform]:
        """Reference transform in rest bind pose for transform skinning."""
        tf = getattr(self, "_rest_transform", None)
        if tf is None:
            return None
        if isinstance(tf, Transform):
            return tf
        return Transform.from_matrix(tf)

    @rest_transform.setter
    def rest_transform(self, val: Optional[Union[Transform, np.ndarray]]) -> None:
        if val is None:
            self._rest_transform = None
        elif isinstance(val, Transform):
            self._rest_transform = val.copy()
        else:
            self._rest_transform = Transform.from_matrix(val)

    @property
    def show_weights(self) -> bool:
        """Whether vertex bone weights are visualized as viewport face colors."""
        return getattr(self, "_show_weights", False)

    @show_weights.setter
    def show_weights(self, val: bool) -> None:
        self._show_weights = bool(val)
        self._cached_weight_face_colors = None
        self.invalidate_cache()

    @property
    def weight_bone_index(self) -> Optional[int]:
        """Specific bone index to visualize as heatmap, or None for multi-bone blend."""
        return getattr(self, "_weight_bone_index", None)

    @weight_bone_index.setter
    def weight_bone_index(self, val: Optional[int]) -> None:
        self._weight_bone_index = val
        self._cached_weight_face_colors = None
        self.invalidate_cache()

    @property
    def weights(self) -> Optional[np.ndarray]:
        """Per-vertex bone weight matrix of shape (num_vertices, num_bones)."""
        if self.skin_binding is not None:
            return self.skin_binding.weights
        return None

    @weights.setter
    def weights(self, val: np.ndarray) -> None:
        if self.skin_binding is not None:
            self.skin_binding.set_weights(val)
            self.update_skin()

    def update_skin(self, world_space: bool = False) -> None:
        """
        Evaluate skinning deformation on this ObjectGroup and propagate down to all children.
        """
        if getattr(self, "_skin_binding", None) is not None:
            self._skin_binding.apply(self, world_space=world_space)
        for child in list(getattr(self, "children", [])):
            if hasattr(child, "update_skin"):
                child.update_skin(world_space=world_space)

    def reset_pose(self) -> None:
        """Reset deformed vertices and/or transform back to canonical rest pose for this group and all children."""
        if getattr(self, "_rest_vertices", None) is not None:
            self._vertices = self._rest_vertices.copy()
            self._mesh_sdf = None
            if len(self._faces) > 0:
                self.recompute_normals()
        if getattr(self, "_rest_transform", None) is not None:
            if isinstance(self._rest_transform, Transform):
                self.transform = self._rest_transform.copy()
            else:
                self.transform_matrix = self._rest_transform.copy()
        self._cached_weight_face_colors = None
        self.invalidate_transform_cache()
        for child in list(getattr(self, "children", [])):
            if hasattr(child, "reset_pose"):
                child.reset_pose()

    def skin(self, bone: Any, **kwargs: Any) -> Any:
        """Convenience method: skin this MeshObject to a Bone or skeletal hierarchy."""
        return bone.skin(self, **kwargs)

    def draw_gizmos(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        drawlist_tag: str = "viewport_drawlist",
        selected_object: Optional[Any] = None,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        visited: Optional[Set[int]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Draw overlay gizmos for this group and propagate to all child objects.
        """
        if visited is None:
            visited = set()
        if id(self) in visited:
            return
        visited.add(id(self))

        super().draw_gizmos(
            camera=camera,
            view_width=view_width,
            view_height=view_height,
            drawlist_tag=drawlist_tag,
            selected_object=selected_object,
            origin_x=origin_x,
            origin_y=origin_y,
            visited=visited,
            **kwargs,
        )
        for child in getattr(self, "children", []):
            if hasattr(child, "draw_gizmos") and id(child) not in visited:
                child.draw_gizmos(
                    camera=camera,
                    view_width=view_width,
                    view_height=view_height,
                    drawlist_tag=drawlist_tag,
                    selected_object=selected_object,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    visited=visited,
                    **kwargs,
                )


# Alias for convenience and naming preference
ObjectsGroup = ObjectGroup

__all__ = [
    "ObjectGroup",
    "ObjectsGroup",
]
