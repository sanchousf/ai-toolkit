"""
3D Object Model, SDF Object, and Group Container Module.
Contains the abstract base MeshObject class, the SDFModel procedural object,
and the ObjectGroup container.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import (
    Dict,
    Tuple,
    Optional,
    List,
    Union,
    Iterator,
    Callable,
    Sequence,
    Any,
    TYPE_CHECKING,
)
import math
import numpy as np

if TYPE_CHECKING:
    import manifold3d
    from ..analysis.topology import TopologyReport

from ..common.constants import DEFAULT_GRADIENT_EPS, DEFAULT_CAD_COLOR


from .enums import EulerOrder, EvaluationPath, BooleanPath
from .transform import (
    Transform,
    quat_to_matrix,
    matrix_to_quat,
    euler_to_matrix,
    matrix_to_euler,
    axis_angle_to_matrix,
    compose_transform_matrix,
    combine_transforms,
    local_to_world as local_to_world_fn,
    world_to_local as world_to_local_fn,
    transform_normals as transform_normals_fn,
)


class MeshObject(ABC):
    """
    Abstract Base Object-Oriented Entity representing a 3D CAD/Mesh object in Cartesian coordinate space.
    Units are in millimeters (mm) standard for 3D printing slicing.
    
    Provides hierarchical 3D spatial transformations (get_vertices(parent_transform), get_normals),
    recursive world_to_local signed distance queries (signed_distance(point)),
    and mesh caching.
    """

    _global_transform_version: int = 0

    def __init__(
        self,
        name: str = "MeshObject",
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        mesh_resolution: Union[int, Tuple[int, int, int]] = (32, 32, 32),
        user_data: Any = None,
        visible: bool = True,
        bones: Optional[Sequence[Any]] = None,
        weights: Optional[np.ndarray] = None,
        weight_fn: Optional[Any] = None,
        transform_fn: Optional[Any] = None,
        transform_weights: Optional[Sequence[float]] = None,
        base_mesh: Optional[MeshObject] = None,
        show_weights: bool = False,
        weight_bone_index: Optional[int] = None,
        **kwargs: Any,
    ):
        self.name: str = name
        self._color: Any = color if color is not None else DEFAULT_CAD_COLOR
        self._visible: bool = bool(visible)
        self._transform: Transform = Transform()
        self.mesh_resolution: Union[int, Tuple[int, int, int]] = mesh_resolution
        self._user_data: Any = user_data
        self._parent: Optional[ObjectGroup] = None
        
        # Mesh cache
        self._mesh_cached: bool = False
        self._vertices: np.ndarray = (
            np.asarray(vertices, dtype=np.float32)
            if vertices is not None
            else np.empty((0, 3), dtype=np.float32)
        )
        self._faces: np.ndarray = (
            np.asarray(faces, dtype=np.int32)
            if faces is not None
            else np.empty((0, 3), dtype=np.int32)
        )
        self._normals: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._vertex_normals: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._mesh_sdf: Optional[Any] = None

        if len(self._faces) > 0 and len(self._vertices) > 0:
            self._mesh_cached = True
            self.recompute_normals()

        # Skinning state
        self._skin_binding: Optional[Any] = None
        self._rest_vertices: Optional[np.ndarray] = self._vertices.copy() if len(self._vertices) > 0 else None
        self._rest_transform: Optional[np.ndarray] = None
        self._show_weights: bool = bool(show_weights)
        self._weight_bone_index: Optional[int] = weight_bone_index
        self._cached_weight_face_colors: Optional[np.ndarray] = None
        self._material_groups: Dict[str, Dict[str, Any]] = {}
        self._face_material_indices: Optional[np.ndarray] = None

        if base_mesh is not None:
            if vertices is None and base_mesh.get_vertices() is not None:
                self._vertices = base_mesh.get_vertices().copy()
                self._rest_vertices = self._vertices.copy()
            if faces is None and base_mesh.get_faces() is not None:
                self._faces = base_mesh.get_faces().copy()
            if len(self._faces) > 0 and len(self._vertices) > 0:
                self._mesh_cached = True
                self.recompute_normals()

        if bones:
            bones_list = list(bones)
            bones_list[0].skin(
                self,
                bones=bones_list,
                weights=weights,
                weight_fn=weight_fn,
                transform_fn=transform_fn,
                transform_weights=transform_weights,
            )

    # ---------------- Visibility Property ----------------

    @property
    def visible(self) -> bool:
        """Whether this entity is visible in 3D viewports and rendering."""
        return getattr(self, "_visible", True)

    @visible.setter
    def visible(self, val: bool) -> None:
        val_b = bool(val)
        if getattr(self, "_visible", True) != val_b:
            self._visible = val_b
            self.invalidate_transform_cache()
            p = getattr(self, "_parent", None)
            while p is not None:
                if hasattr(p, "invalidate_cache"):
                    p.invalidate_cache()
                p = getattr(p, "_parent", None)
            ObjectGroup._global_structure_version = (ObjectGroup._global_structure_version + 1) & 0x7FFFFFFF

    @property
    def is_visible(self) -> bool:
        """Compound visibility: True only if this entity and all its ancestors are visible."""
        if not getattr(self, "_visible", True):
            return False
        curr = getattr(self, "_parent", None)
        while curr is not None:
            if not getattr(curr, "_visible", True):
                return False
            curr = getattr(curr, "_parent", None)
        return True

    # ---------------- Color Property ----------------

    @property
    def color(self) -> Tuple[int, int, int, int]:
        """Object diffuse color tuple (R, G, B, A). Defaults to CAD silver/steel if unspecified."""
        return getattr(self, "_color", None) or DEFAULT_CAD_COLOR

    @color.setter
    def color(self, val: Any) -> None:
        self._color = val if val is not None else DEFAULT_CAD_COLOR

    # ---------------- User Data Property ----------------

    @property
    def user_data(self) -> Any:
        """Arbitrary user-attached metadata or configuration dictionary."""
        return self._user_data

    @user_data.setter
    def user_data(self, val: Any) -> None:
        self._user_data = val

    @property
    def is_watertight(self) -> bool:
        """Check if 3D surface mesh is watertight (manifold with no open boundary edges)."""
        verts = self.get_vertices()
        faces = self.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            return False
        try:
            import trimesh
            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            return bool(tm.is_watertight)
        except Exception:
            return False

    @property
    def object_type(self) -> str:
        """Return the clean, human-readable object type (e.g. 'BoxModel', 'SphereModel', 'ObjectGroup')."""
        if isinstance(self._user_data, dict) and "type" in self._user_data:
            return str(self._user_data["type"])
        return self.__class__.__name__

    @object_type.setter
    def object_type(self, val: str) -> None:
        if not isinstance(self._user_data, dict):
            self._user_data = {"data": self._user_data} if self._user_data is not None else {}
        self._user_data["type"] = str(val)

    @property
    def is_sdf_object(self) -> bool:
        """
        Return True if this object is a procedural Signed Distance Field (SDF) object.
        Standard MeshObjects, primitives, CADParts, and CSG results return False.
        """
        return False

    def get_result_type(self) -> str:
        """
        Quick inspection method returning the geometric representation type of this object ('csg', 'sdf', or 'mesh').
        """
        if getattr(self, "_evaluated_path", None) is not None:
            return getattr(self._evaluated_path, "value", str(self._evaluated_path))
        if self.is_sdf_object:
            return "sdf"
        return "mesh"


    # ---------------- 3D Spatial Transformation Properties ----------------

    # ---------------- 3D Spatial Transformation Properties ----------------

    @property
    def transform(self) -> Transform:
        """Spatial Transform entity (position, rotation quaternion, scale)."""
        if getattr(self, "_skin_binding", None) is not None:
            self._skin_binding.ensure_updated(self)
        return self._transform

    @transform.setter
    def transform(self, val: Union[Transform, np.ndarray]) -> None:
        if isinstance(val, Transform):
            self._transform = val.copy()
        elif isinstance(val, np.ndarray) and val.shape == (4, 4):
            self._transform = Transform.from_matrix(val)
        else:
            raise TypeError(f"Expected Transform or 4x4 matrix, got {type(val)}")
        self.invalidate_transform_cache()

    def get_transform(self) -> Transform:
        """Get this entity's spatial Transform."""
        return self._transform

    def set_transform(self, transform: Union[Transform, np.ndarray]) -> MeshObject:
        """Set this entity's spatial Transform and invalidate transform cache."""
        self.transform = transform
        return self

    def apply_transform(self, transform: Union[Transform, np.ndarray]) -> MeshObject:
        """Apply a Transform or 4x4 matrix to this object (composing with current transform)."""
        if isinstance(transform, Transform):
            self._transform = transform @ self._transform
        elif isinstance(transform, np.ndarray):
            self._transform = Transform.from_matrix(transform @ self.transform_matrix)
        else:
            raise TypeError(f"Expected Transform or 4x4 matrix, got {type(transform)}")
        self.invalidate_transform_cache()
        return self

    @property
    def position(self) -> np.ndarray:
        """3D Position offset vector [X, Y, Z] in millimeters."""
        return self.transform.position

    @position.setter
    def position(self, val: Union[float, Sequence[float], np.ndarray]) -> None:
        self._transform.position = val
        self.invalidate_transform_cache()

    @property
    def rotation(self) -> np.ndarray:
        """3x3 Rotation matrix."""
        return self._transform.rotation_matrix

    @rotation.setter
    def rotation(self, val: Union[Sequence[float], np.ndarray]) -> None:
        self._transform.rotation = val
        self.invalidate_transform_cache()

    @property
    def quaternion(self) -> np.ndarray:
        """Rotation as unit quaternion [w, x, y, z]."""
        return self._transform.quaternion

    @quaternion.setter
    def quaternion(self, val: Sequence[float]) -> None:
        self._transform.quaternion = val
        self.invalidate_transform_cache()

    @property
    def rotation_quaternion(self) -> np.ndarray:
        """Alias for quaternion property [w, x, y, z]."""
        return self.quaternion

    @rotation_quaternion.setter
    def rotation_quaternion(self, val: Sequence[float]) -> None:
        self.quaternion = val

    @property
    def euler_order(self) -> EulerOrder:
        """Active Euler angle rotation order for this object's transform."""
        return self._transform.euler_order

    @euler_order.setter
    def euler_order(self, val: Union[str, EulerOrder]) -> None:
        self._transform.euler_order = val
        self.invalidate_transform_cache()

    def get_euler_angles(self, order: Optional[Union[str, EulerOrder]] = None, degrees: bool = True) -> np.ndarray:
        """Get Euler angles in specified or active rotation order."""
        return self._transform.get_euler_angles(order=order, degrees=degrees)

    @property
    def euler_angles(self) -> np.ndarray:
        """Rotation as Euler angles [Roll X, Pitch Y, Yaw Z] in degrees using active euler_order."""
        return self._transform.euler_angles

    @euler_angles.setter
    def euler_angles(self, val: Sequence[float]) -> None:
        self._transform.euler_angles = val
        self.invalidate_transform_cache()

    @property
    def rotation_euler(self) -> np.ndarray:
        """Alias for euler_angles property in degrees."""
        return self.euler_angles

    @rotation_euler.setter
    def rotation_euler(self, val: Sequence[float]) -> None:
        self.euler_angles = val

    @property
    def scale(self) -> np.ndarray:
        """3D Scale vector [Scale X, Scale Y, Scale Z]."""
        return self._transform.scale

    @scale.setter
    def scale(self, val: Union[float, Sequence[float], np.ndarray]) -> None:
        self._transform.scale = val
        self.invalidate_transform_cache()

    @property
    def transform_matrix(self) -> np.ndarray:
        """4x4 Homogeneous transformation matrix combining Position, Rotation, and Scale."""
        if getattr(self, "_skin_binding", None) is not None:
            self._skin_binding.ensure_updated(self)
        return self._transform.to_matrix()

    @transform_matrix.setter
    def transform_matrix(self, mat: np.ndarray) -> None:
        self._transform = Transform.from_matrix(mat)
        self.invalidate_transform_cache()

    @property
    def world_transform(self) -> Transform:
        """Cumulative world Transform combining all ancestor transforms."""
        sb = getattr(self, "_skin_binding", None)
        if sb is not None and getattr(sb, "transform_weights", None) is not None:
            sb.ensure_updated(self)
        cached = getattr(self, "_cached_world_transform", None)
        if cached is not None:
            return cached

        p = getattr(self, "_parent", None)
        if p is None:
            res = self._transform.copy()
            self._cached_world_transform = res
            return res

        chain = [self._transform]
        curr = p
        visited = {id(self)}
        while curr is not None and id(curr) not in visited:
            visited.add(id(curr))
            chain.append(curr._transform)
            curr = getattr(curr, "_parent", None)

        res = chain[-1].copy()
        for tf in reversed(chain[:-1]):
            res = res @ tf
        self._cached_world_transform = res
        return res

    def get_world_transform(self) -> Transform:
        """Get cumulative world Transform."""
        return self.world_transform

    @property
    def world_transform_matrix(self) -> np.ndarray:
        """4x4 Cumulative world transformation matrix combining all ancestor transforms."""
        return self.world_transform.to_matrix()

    @property
    def world_position(self) -> np.ndarray:
        """3D Position in world coordinates."""
        return self.world_transform.position

    @property
    def world_quaternion(self) -> np.ndarray:
        """Rotation unit quaternion [w, x, y, z] in world coordinates."""
        return self.world_transform.quaternion

    @property
    def world_rotation_matrix(self) -> np.ndarray:
        """3x3 Rotation matrix in world coordinates."""
        return self.world_transform.rotation_matrix

    # Backward compatibility internal aliases
    @property
    def _position(self) -> np.ndarray:
        return self._transform.position

    @_position.setter
    def _position(self, val: Any) -> None:
        self._transform.position = val

    @property
    def _rotation(self) -> np.ndarray:
        return self._transform.rotation_matrix

    @_rotation.setter
    def _rotation(self, val: Any) -> None:
        self._transform.rotation = val

    @property
    def _scale(self) -> np.ndarray:
        return self._transform.scale

    @_scale.setter
    def _scale(self, val: Any) -> None:
        self._transform.scale = val

    # ---------------- Transformation Methods ----------------

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, **kwargs: Any) -> MeshObject:
        """Translate object by (dx, dy, dz), vector, or x, y, z keyword arguments."""
        self._transform.translate(dx=dx, dy=dy, dz=dz, **kwargs)
        self.invalidate_transform_cache()
        return self

    def clone(self) -> MeshObject:
        """Create a deep independent copy of this 3D object."""
        import copy
        return copy.deepcopy(self)

    def copy(self) -> MeshObject:
        """Alias for clone()."""
        return self.clone()

    def set_position(self, x: float, y: float = 0.0, z: float = 0.0) -> MeshObject:
        """Set absolute position [X, Y, Z]."""
        self._transform.set_position(x, y, z)
        self.invalidate_transform_cache()
        return self

    def rotate_x(self, angle_degrees: float) -> MeshObject:
        """Rotate around X axis by angle in degrees."""
        self._transform.rotate_x(angle_degrees)
        self.invalidate_transform_cache()
        return self

    def rotate_y(self, angle_degrees: float) -> MeshObject:
        """Rotate around Y axis by angle in degrees."""
        self._transform.rotate_y(angle_degrees)
        self.invalidate_transform_cache()
        return self

    def rotate_z(self, angle_degrees: float) -> MeshObject:
        """Rotate around Z axis by angle in degrees."""
        self._transform.rotate_z(angle_degrees)
        self.invalidate_transform_cache()
        return self

    def rotate_axis_angle(self, axis: Sequence[float], angle_degrees: float) -> MeshObject:
        """Rotate around an arbitrary 3D axis vector by angle in degrees."""
        self._transform.rotate_axis_angle(axis, angle_degrees)
        self.invalidate_transform_cache()
        return self

    def rotate_quaternion(self, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> MeshObject:
        """Rotate by unit quaternion (w, x, y, z) or sequence [w, x, y, z]."""
        self._transform.rotate_quaternion(w, x, y, z)
        self.invalidate_transform_cache()
        return self

    def set_rotation(self, rotation: Union[Sequence[float], np.ndarray]) -> MeshObject:
        """Set rotation using matrix, quaternion, or Euler angles."""
        self._transform.set_rotation(rotation)
        self.invalidate_transform_cache()
        return self

    def set_quaternion(self, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> MeshObject:
        """Set absolute rotation as quaternion (w, x, y, z)."""
        self._transform.set_quaternion(w, x, y, z)
        self.invalidate_transform_cache()
        return self

    def set_euler(
        self,
        rx: Union[float, Sequence[float]],
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        order: Optional[Union[str, EulerOrder]] = None,
        degrees: bool = True,
    ) -> MeshObject:
        """Set absolute rotation as Euler angles and optional order."""
        self._transform.set_euler(rx, ry, rz, order=order, degrees=degrees)
        self.invalidate_transform_cache()
        return self

    def scale_by(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> MeshObject:
        """Multiply scale by factors (sx, sy, sz)."""
        self._transform.scale_by(sx, sy, sz)
        self.invalidate_transform_cache()
        return self

    def set_scale(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> MeshObject:
        """Set absolute scale vector [Scale X, Scale Y, Scale Z]."""
        self._transform.set_scale(sx, sy, sz)
        self.invalidate_transform_cache()
        return self

    def reset_transform(self) -> MeshObject:
        """Reset translation to [0,0,0], rotation to Identity, and scale to [1,1,1]."""
        self._transform.reset()
        self.invalidate_transform_cache()
        return self

    # ---------------- Coordinate Space Conversion Helpers ----------------

    def local_to_world(
        self,
        points: Union[Sequence[float], np.ndarray],
        parent_transform: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Transform point(s) from local coordinate space to world coordinate space.
        Optionally combines parent_transform.
        """
        M = combine_transforms(parent_transform, self.transform_matrix)
        return local_to_world_fn(points, M)

    def world_to_local(
        self,
        points: Union[Sequence[float], np.ndarray]
    ) -> np.ndarray:
        """
        Transform point(s) from world/parent coordinate space to this object's local coordinate space.
        """
        return world_to_local_fn(points, self.transform_matrix)

    # ---------------- Hierarchical Transformation Pipeline ----------------

    def get_vertices(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return object vertices transformed into world coordinate space.
        Applies self.transform_matrix and optional parent_transform.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)
        if getattr(self, "_skin_binding", None) is not None:
            self._skin_binding.ensure_updated(self)
        if self._vertices is None or (not self._mesh_cached and len(self._vertices) == 0):
            self.construct_mesh()
        if self._vertices is None or len(self._vertices) == 0:
            return np.empty((0, 3), dtype=np.float32)
        M = combine_transforms(parent_transform, self.transform_matrix)
        res = local_to_world_fn(self._vertices, M)
        return res if res is not None else np.empty((0, 3), dtype=np.float32)

    def get_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return object face normals transformed into world coordinate space.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)
        if self._normals is None or (not self._mesh_cached and len(self._normals) == 0):
            self.construct_mesh()
        if self._normals is None or len(self._normals) == 0:
            return np.empty((0, 3), dtype=np.float32)
        M = combine_transforms(parent_transform, self.transform_matrix)
        res = transform_normals_fn(self._normals, M)
        return res if res is not None else np.empty((0, 3), dtype=np.float32)

    def get_vertex_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return object vertex normals transformed into world coordinate space.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)
        if self._vertex_normals is None or (not self._mesh_cached and len(self._vertex_normals) == 0):
            self.construct_mesh()
        if self._vertex_normals is None or len(self._vertex_normals) == 0:
            return np.empty((0, 3), dtype=np.float32)
        M = combine_transforms(parent_transform, self.transform_matrix)
        res = transform_normals_fn(self._vertex_normals, M)
        return res if res is not None else np.empty((0, 3), dtype=np.float32)

    def get_faces(self, offset: int = 0) -> np.ndarray:
        """Return faces array with optional vertex index offset."""
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.int32)
        if self._faces is None or (not self._mesh_cached and len(self._faces) == 0):
            self.construct_mesh()
        if self._faces is None or len(self._faces) == 0:
            return np.empty((0, 3), dtype=np.int32)
        if offset == 0:
            return self._faces.copy()
        return (self._faces + offset).astype(np.int32)

    # ---------------- Properties for Direct Access ----------------

    @property
    def vertices(self) -> np.ndarray:
        """Transformed 3D vertices in world coordinates."""
        v = self.get_vertices()
        return v if v is not None else np.empty((0, 3), dtype=np.float32)

    @vertices.setter
    def vertices(self, val: np.ndarray) -> None:
        self._vertices = np.asarray(val, dtype=np.float32) if val is not None else np.empty((0, 3), dtype=np.float32)
        self._mesh_cached = True
        self._mesh_sdf = None

    @property
    def local_vertices(self) -> np.ndarray:
        """Raw untransformed 3D vertices in local object coordinates."""
        if self._vertices is None or (not self._mesh_cached and len(self._vertices) == 0):
            self.construct_mesh()
        return self._vertices if self._vertices is not None else np.empty((0, 3), dtype=np.float32)

    @local_vertices.setter
    def local_vertices(self, val: np.ndarray) -> None:
        self._vertices = np.asarray(val, dtype=np.float32) if val is not None else np.empty((0, 3), dtype=np.float32)
        self._mesh_cached = True
        self._mesh_sdf = None

    @property
    def face_colors(self) -> np.ndarray:
        """Array of (N_faces, 4) colors corresponding to each face."""
        # If weight visualization is active on a skinned mesh
        if getattr(self, "_show_weights", False) and getattr(self, "_skin_binding", None) is not None:
            if getattr(self, "_cached_weight_face_colors", None) is not None:
                return self._cached_weight_face_colors.copy()
            f = self.faces
            if len(f) > 0:
                v_cols = self._skin_binding.get_vertex_weight_colors(bone_idx=getattr(self, "_weight_bone_index", None))
                if len(v_cols) > 0:
                    f_cols = np.mean(v_cols[f, :3], axis=1).astype(np.uint8)
                    alpha = np.full((len(f), 1), 255, dtype=np.uint8)
                    self._cached_weight_face_colors = np.hstack([f_cols, alpha])
                    return self._cached_weight_face_colors.copy()

        n_f = len(self.faces)
        if n_f == 0:
            return np.empty((0, 4), dtype=np.uint8)
        c = getattr(self, "color", None) or (64, 150, 240, 255)
        arr = np.asarray(c, dtype=np.float32)
        if len(arr) == 3:
            arr = np.array([arr[0], arr[1], arr[2], 1.0 if np.all(arr <= 1.0) else 255.0], dtype=np.float32)
        if np.all(arr <= 1.0) and np.any(arr > 0.0):
            arr = np.clip(arr * 255.0, 0, 255)
        col = arr.astype(np.uint8)
        return np.tile(col, (n_f, 1))

    @property
    def faces(self) -> np.ndarray:
        f = self.get_faces()
        return f if f is not None else np.empty((0, 3), dtype=np.int32)

    @faces.setter
    def faces(self, val: np.ndarray) -> None:
        self._faces = np.asarray(val, dtype=np.int32) if val is not None else np.empty((0, 3), dtype=np.int32)
        self._mesh_cached = True
        self._mesh_sdf = None

    @property
    def normals(self) -> np.ndarray:
        """Transformed unit face normals in world coordinates."""
        n = self.get_normals()
        return n if n is not None else np.empty((0, 3), dtype=np.float32)

    @normals.setter
    def normals(self, val: np.ndarray) -> None:
        self._normals = np.asarray(val, dtype=np.float32) if val is not None else np.empty((0, 3), dtype=np.float32)

    @property
    def vertex_normals(self) -> np.ndarray:
        """Unit normal vectors evaluated at vertices in world space."""
        vn = self.get_vertex_normals()
        return vn if vn is not None else np.empty((0, 3), dtype=np.float32)

    def recompute_normals(self) -> None:
        """Calculate canonical unit normal vectors for all triangular faces and vertices on local geometry."""
        if len(self._faces) == 0 or len(self._vertices) == 0:
            self._normals = np.empty((0, 3), dtype=np.float32)
            self._vertex_normals = np.empty((0, 3), dtype=np.float32)
            return

        if np.max(self._faces) >= len(self._vertices) or np.min(self._faces) < 0:
            self._normals = np.empty((0, 3), dtype=np.float32)
            self._vertex_normals = np.empty((0, 3), dtype=np.float32)
            return

        v0 = self._vertices[self._faces[:, 0]]
        v1 = self._vertices[self._faces[:, 1]]
        v2 = self._vertices[self._faces[:, 2]]
        
        cross_prod = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross_prod, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._normals = (cross_prod / norms).astype(np.float32)

        # Calculate area-weighted vertex normals
        v_norms = np.zeros_like(self._vertices, dtype=np.float32)
        np.add.at(v_norms, self._faces[:, 0], cross_prod)
        np.add.at(v_norms, self._faces[:, 1], cross_prod)
        np.add.at(v_norms, self._faces[:, 2], cross_prod)
        vn_norms = np.linalg.norm(v_norms, axis=1, keepdims=True)
        vn_norms[vn_norms == 0] = 1.0
        self._vertex_normals = (v_norms / vn_norms).astype(np.float32)

    @property
    def vertex_count(self) -> int:
        """Total number of unique vertices."""
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        """Total number of triangular faces."""
        return len(self.faces)

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute mesh bounding box in world space: (min_xyz, max_xyz, size_xyz).
        """
        verts = self.vertices
        if len(verts) == 0:
            zeros = np.zeros(3, dtype=np.float32)
            return zeros, zeros, zeros
        min_xyz = np.min(verts, axis=0)
        max_xyz = np.max(verts, axis=0)
        size_xyz = max_xyz - min_xyz
        return min_xyz, max_xyz, size_xyz

    @property
    def centroid(self) -> np.ndarray:
        """Centroid of the unified bounding box in world space."""
        min_xyz, max_xyz, _ = self.bounding_box
        return (min_xyz + max_xyz) / 2.0

    @property
    def surface_area(self) -> float:
        """Total surface area in square millimeters (mm^2)."""
        verts = self.vertices
        faces = self.faces
        if len(faces) == 0 or len(verts) == 0:
            return 0.0
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross_prod = np.cross(v1 - v0, v2 - v0)
        triangle_areas = 0.5 * np.linalg.norm(cross_prod, axis=1)
        return float(np.sum(triangle_areas))

    @property
    def volume(self) -> float:
        """Estimated watertight volume in cubic millimeters (mm^3)."""
        verts = self.vertices
        faces = self.faces
        if len(faces) == 0 or len(verts) == 0:
            return 0.0
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        tetra_vols = np.sum(v0 * np.cross(v1, v2), axis=1) / 6.0
        return float(abs(np.sum(tetra_vols)))

    def invalidate_transform_cache(self) -> None:
        """
        Invalidate spatial transform caches (world vertices, normals, bounding box)
        without destroying local canonical geometry cache (_mesh_cached).
        """
        MeshObject._global_transform_version = (MeshObject._global_transform_version + 1) & 0x7FFFFFFF
        self._cached_world_transform = None
        p = getattr(self, "_parent", None)
        visited = {id(self)}
        while p is not None and id(p) not in visited:
            visited.add(id(p))
            p._cached_world_transform = None
            if hasattr(p, "_cached_world_verts"):
                p._cached_world_verts = None
                p._cached_normals = None
                p._cached_vertex_normals = None
                p._cached_bbox = None
            if hasattr(p, "_cached_face_colors"):
                p._cached_face_colors = None
            p = getattr(p, "_parent", None)

    def invalidate_cache(self) -> None:
        """Invalidate the local canonical mesh and transformed geometry cache."""
        self._mesh_cached = False
        self._mesh_sdf = None
        self._cached_weight_face_colors = None
        if hasattr(self, "_cached_face_colors"):
            self._cached_face_colors = None
        self.invalidate_transform_cache()

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: bool = True,
        simplifier: Optional[Any] = None,
    ) -> None:
        """
        Default mesh generation implementation using SDFMesher,
        simplified using MeshSimplifier (merges small edges, sliver triangles, and flat surfaces).
        """
        res = resolution if resolution is not None else self.mesh_resolution
        from ..sdf.sdf_mesher import SDFMesher
        mesher = SDFMesher(default_resolution=res)
        
        bbox = None
        try:
            b = self.bounding_box
            if not np.all(b[2] == 0):
                bbox = b
        except Exception:
            bbox = None

        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=self.signed_distance,
            bounding_box=bbox,
            resolution=res,
            gradient_func=self.signed_distance_gradient
        )

        if simplify and len(verts) > 0 and len(faces) > 0:
            try:
                from ..modeling.remesh import MeshSimplifier
                s = simplifier if simplifier is not None else MeshSimplifier()
                verts, faces = s.simplify(verts, faces)
            except Exception:
                pass

        self._vertices = verts
        self._faces = faces
        self._vertex_normals = v_norms
        self._normals = f_norms
        self._mesh_cached = True
        self.recompute_normals()

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """
        Convert this MeshObject into a BRepObject.
        Base MeshObject converts its canonical triangle mesh into a faceted B-rep;
        analytic primitives override this method to produce exact B-rep solids.
        """
        from ..brep.converters import mesh_to_brep

        verts = self._vertices if len(self._vertices) > 0 else np.empty((0, 3), dtype=np.float32)
        faces = self._faces if len(self._faces) > 0 else np.empty((0, 3), dtype=np.int32)
        brep = mesh_to_brep(
            verts,
            faces,
            name=self.name,
            sew=sew,
            tolerance=tolerance,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep

    # ---------------- Signed Distance Function (SDF) Hierarchy ----------------

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Signed distance evaluation in object local space.
        If canonical triangular geometry is present, evaluates exact triangle mesh distance field
        with watertight inside/outside sign detection. Leaf primitives with analytical formulas
        override this method directly.
        """
        if getattr(self, "_faces", None) is not None and len(self._faces) > 0 and getattr(self, "_vertices", None) is not None and len(self._vertices) > 0:
            if getattr(self, "_mesh_sdf", None) is None:
                from ..sdf.mesh_sdf import TriangleMeshSDF
                self._mesh_sdf = TriangleMeshSDF(self._vertices, self._faces)
            return self._mesh_sdf.evaluate(point)

        pts = np.asarray(point, dtype=np.float32)
        if pts.ndim > 1:
            return np.zeros(pts.shape[0], dtype=np.float32)
        return 0.0

    def signed_distance(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate signed distance field in world space.
        Transforms the query point from world to local space, evaluates local SDF,
        and scales by the minimum absolute scale factor.
        """
        p_loc = self.world_to_local(point)
        min_scale = float(np.min(np.abs(self._transform.scale)))
        d = self.signed_distance_local(p_loc)
        if isinstance(d, np.ndarray):
            return d * min_scale
        return float(d) * min_scale

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = DEFAULT_GRADIENT_EPS) -> np.ndarray:
        """
        Evaluate gradient of signed distance in object local space.
        Subclasses with analytical gradients can override this method.
        Default evaluates central finite differences using signed_distance_local.
        """
        return self.compute_numerical_gradient_local(point, eps=eps)

    def signed_distance_gradient(self, point: np.ndarray, eps: float = DEFAULT_GRADIENT_EPS) -> np.ndarray:
        """
        Evaluate signed distance gradient in world space.
        Transforms query point from world to local space, evaluates local gradient,
        and transforms the resulting normal vector back to world space.
        """
        p_loc = self.world_to_local(point)
        g_loc = self.signed_distance_gradient_local(p_loc, eps=eps)
        return transform_normals_fn(g_loc, self.transform_matrix)

    def compute_numerical_gradient_local(self, point: np.ndarray, eps: float = DEFAULT_GRADIENT_EPS) -> np.ndarray:
        """
        Central finite-difference gradient computation in local coordinates.
        """
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        dx = np.array([eps, 0.0, 0.0], dtype=np.float32)
        dy = np.array([0.0, eps, 0.0], dtype=np.float32)
        dz = np.array([0.0, 0.0, eps], dtype=np.float32)

        d_px = np.asarray(self.signed_distance_local(pts + dx), dtype=np.float32)
        d_nx = np.asarray(self.signed_distance_local(pts - dx), dtype=np.float32)
        d_py = np.asarray(self.signed_distance_local(pts + dy), dtype=np.float32)
        d_ny = np.asarray(self.signed_distance_local(pts - dy), dtype=np.float32)
        d_pz = np.asarray(self.signed_distance_local(pts + dz), dtype=np.float32)
        d_nz = np.asarray(self.signed_distance_local(pts - dz), dtype=np.float32)

        gx = (d_px - d_nx) / (2.0 * eps)
        gy = (d_py - d_ny) / (2.0 * eps)
        gz = (d_pz - d_nz) / (2.0 * eps)

        grad = np.stack([gx, gy, gz], axis=-1)
        norms = np.linalg.norm(grad, axis=-1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normalized_grad = grad / safe_norms
        return normalized_grad[0] if is_single else normalized_grad


    # ---------------- Direct 3D Boolean Operations ----------------

    def cut(self, other: MeshObject, blend_radius: float = 0.0, path: Union[EvaluationPath, str] = EvaluationPath.AUTO) -> MeshObject:
        """Boolean Difference / Cut: self - other."""
        from ..modeling.features import mesh_boolean
        return mesh_boolean("cut", self, other, blend_radius=blend_radius, path=path)

    def union(self, other: MeshObject, blend_radius: float = 0.0, path: Union[EvaluationPath, str] = EvaluationPath.AUTO) -> MeshObject:
        """Boolean Union / Join: self + other."""
        from ..modeling.features import mesh_boolean
        return mesh_boolean("union", self, other, blend_radius=blend_radius, path=path)

    def intersect(self, other: MeshObject, blend_radius: float = 0.0, path: Union[EvaluationPath, str] = EvaluationPath.AUTO) -> MeshObject:
        """Boolean Intersection: self & other."""
        from ..modeling.features import mesh_boolean
        return mesh_boolean("intersect", self, other, blend_radius=blend_radius, path=path)

    difference = cut
    intersection = intersect

    def to_manifold(self) -> manifold3d.Manifold:
        """Convert MeshObject to manifold3d.Manifold representation."""
        from ..modeling.features import to_manifold
        return to_manifold(self)

    def fuse(self, other: MeshObject, overlap: float = 0.5, tolerance: Optional[float] = None, name: Optional[str] = None) -> MeshObject:
        """Penetrating CSG Boolean Union that resolves zero-tolerance coincident boundary seams."""
        from ..modeling.features import fuzzy_union
        if tolerance is not None:
            overlap = tolerance
        return fuzzy_union(self, other, overlap=overlap, name=name)

    def extract_cavity(
        self,
        direction: Tuple[float, float, float] = (0.0, 0.0, -1.0),
        height: Optional[float] = None,
        close_internal_holes: bool = True,
        buffer_overlap: float = 0.5,
        min_sliver_volume: float = 1.0,
        name: Optional[str] = None,
    ) -> MeshObject:
        """Extract underside void cavity / hollow pocket into a solid plug object."""
        from ..modeling.features import extract_cavity
        return extract_cavity(
            model=self,
            direction=direction,
            height=height,
            close_internal_holes=close_internal_holes,
            buffer_overlap=buffer_overlap,
            min_sliver_volume=min_sliver_volume,
            name=name,
        )

    def fill_cavity(
        self,
        direction: Tuple[float, float, float] = (0.0, 0.0, -1.0),
        height: Optional[float] = None,
        close_internal_holes: bool = True,
        buffer_overlap: float = 0.5,
        min_sliver_volume: float = 1.0,
        name: Optional[str] = None,
    ) -> MeshObject:
        """Solidify hollow model by extracting its cavity plug and fusing it into a watertight solid."""
        from ..modeling.features import fill_cavity
        return fill_cavity(
            model=self,
            direction=direction,
            height=height,
            close_internal_holes=close_internal_holes,
            buffer_overlap=buffer_overlap,
            min_sliver_volume=min_sliver_volume,
            name=name,
        )

    def remove_slivers(self, min_volume: float = 1.0, min_ratio: float = 0.001, min_volume_ratio: Optional[float] = None) -> MeshObject:
        """Remove detached floating slivers, small boolean debris, and stray fragments."""
        from ..modeling.features import remove_floating_slivers
        if min_volume_ratio is not None:
            min_ratio = min_volume_ratio
        return remove_floating_slivers(self, min_volume=min_volume, min_ratio=min_ratio)

    def unpinch_vertices(self, offset: float = 2e-3, tol: float = 1e-5) -> MeshObject:
        """Separate pinched duplicate-coordinate vertices so binary STL export remains 2-manifold."""
        from ..modeling.features import unpinch_mesh
        return unpinch_mesh(self, offset=offset, tol=tol)

    def cleanup_for_export(
        self,
        unpinch: bool = True,
        prune_slivers: bool = True,
        min_volume: float = 1.0,
        min_ratio: float = 0.001,
        unpinch_offset: float = 2e-3,
        unpinch_tol: float = 1e-5,
    ) -> MeshObject:
        """Run post-boolean cleanup (sliver pruning + vertex unpinching) for clean STL slicing."""
        from ..modeling.features import cleanup_mesh
        return cleanup_mesh(
            self,
            unpinch=unpinch,
            prune_slivers=prune_slivers,
            min_volume=min_volume,
            min_ratio=min_ratio,
            unpinch_offset=unpinch_offset,
            unpinch_tol=unpinch_tol,
        )

    def tessellate(
        self,
        iterations: int = 1,
        max_edge_length: Optional[float] = None,
        method: str = "midpoint",
        max_iterations: int = 8,
        copy_object: bool = True,
        name: Optional[str] = None,
    ) -> MeshObject:
        """Tessellate / subdivide mesh to increase polygon count while preserving watertightness."""
        from ..modeling.subdivide import subdivide_mesh
        return subdivide_mesh(
            self,
            iterations=iterations,
            max_edge_length=max_edge_length,
            method=method,
            max_iterations=max_iterations,
            copy_object=copy_object,
            name=name,
        )

    subdivide_mesh = tessellate

    def smooth_edges(
        self,
        passes: int = 3,
        angle_deg: float = 14.0,
        cos_ramp_width: float = 0.15,
        band_rings: int = 1,
        strength: float = 0.45,
        ring_decay: float = 0.75,
        keep_flat_bottom: bool = False,
        flat_bottom_margin: float = 0.3,
        flat_bottom_fade: float = 1.0,
        copy_object: bool = True,
        name: Optional[str] = None,
    ) -> MeshObject:
        """
        Smooth only sharp dihedral edges while keeping flat faces crisp and angular.

        Args:
            passes: Number of edge-weighted Laplacian smoothing passes.
            angle_deg: Dihedral deviation threshold in degrees above which edges are rounded.
            cos_ramp_width: Transition width in cosine space from `angle_deg` (`w=0`) to full edge weight (`w=1`).
            band_rings: Number of 1-ring diffusion steps to widen the beveled edge band.
            strength: Per-pass smoothing weight in (0, 1].
            ring_decay: Weight multiplier per 1-ring diffusion step in [0, 1].
            keep_flat_bottom: Preserve vertices near the minimum local Z plane.
            flat_bottom_margin: Anchored height (mm) above `min_z` when `keep_flat_bottom=True`.
            flat_bottom_fade: Vertical fade distance (mm) above margin when `keep_flat_bottom=True`.
            copy_object: If True (default), return a new CADPart preserving transforms.
            name: Optional name for the returned object.
        """
        MIN_ANGLE_DEG = 1.0
        NORM_EPS = 1e-12
        FADE_EPS = 1e-3

        _ = self.get_faces()
        v = np.asarray(self._vertices, dtype=np.float64).copy()
        f = np.asarray(self._faces, dtype=np.int32)
        if len(v) > 0 and len(f) > 0 and passes > 0:
            fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            fn /= np.maximum(NORM_EPS, np.linalg.norm(fn, axis=1, keepdims=True))
            vn = np.zeros_like(v)
            for k in range(3):
                np.add.at(vn, f[:, k], fn)
            vn /= np.maximum(NORM_EPS, np.linalg.norm(vn, axis=1, keepdims=True))

            min_dot = np.ones(len(v), dtype=np.float64)
            for k in range(3):
                dots = np.sum(fn * vn[f[:, k]], axis=1)
                np.minimum.at(min_dot, f[:, k], dots)

            cos_thresh = float(np.cos(np.deg2rad(max(MIN_ANGLE_DEG, angle_deg))))
            ramp_w = max(FADE_EPS, float(cos_ramp_width))
            w = np.clip((cos_thresh - min_dot) / ramp_w, 0.0, 1.0)
            e0 = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
            e1 = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
            deg = np.bincount(e0, minlength=len(v)).astype(np.float64)
            deg[deg == 0] = 1.0

            decay = float(np.clip(ring_decay, 0.0, 1.0))
            for _ in range(max(0, int(band_rings))):
                acc_w = np.zeros(len(v), dtype=np.float64)
                np.add.at(acc_w, e0, w[e1])
                w = np.maximum(w, decay * (acc_w / deg))

            if keep_flat_bottom:
                z_min = float(v[:, 2].min())
                z_fade = np.clip(
                    (v[:, 2] - (z_min + float(flat_bottom_margin))) / max(FADE_EPS, float(flat_bottom_fade)),
                    0.0,
                    1.0,
                )
            else:
                z_fade = 1.0

            alpha = (w * z_fade * float(np.clip(strength, 0.0, 1.0)))[:, None]
            for _ in range(int(passes)):
                acc_v = np.zeros_like(v)
                np.add.at(acc_v, e0, v[e1])
                v = v + alpha * (acc_v / deg[:, None] - v)

        if not copy_object:
            self.local_vertices = v.astype(np.float32)
            self.recompute_normals()
            if name is not None:
                self.name = name
            return self

        from .part import CADPart
        part = CADPart(
            name=name or f"{getattr(self, 'name', 'Mesh')}_EdgeSmoothed",
            vertices=v.astype(np.float32),
            faces=f.copy(),
            color=getattr(self, "color", (128, 122, 115, 255)),
            material=getattr(self, "material", "Generic"),
        )
        part.position = np.asarray(self.position, dtype=np.float32).copy()
        part.quaternion = np.asarray(self.quaternion, dtype=np.float32).copy()
        part.scale = np.asarray(self.scale, dtype=np.float32).copy()
        return part

    def displace(
        self,
        displacement: Any,
        amplitude: float = 1.0,
        midlevel: float = 0.0,
        mapping: str = "auto",
        uv_scale: Union[float, Tuple[float, float]] = 1.0,
        uv_offset: Tuple[float, float] = (0.0, 0.0),
        tile: bool = True,
        triplanar_sharpness: float = 4.0,
        direction: Optional[Sequence[float]] = None,
        mask_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Any]] = None,
        keep_flat_bottom: bool = False,
        flat_bottom_fade: float = 1.5,
        subdivide_iterations: int = 0,
        max_edge_length: Optional[float] = None,
        subdivide_method: str = "midpoint",
        copy_object: bool = True,
        name: Optional[str] = None,
    ) -> MeshObject:
        """Deform mesh surface using a 2D/3D NoiseGenerator, 2D float texture array, or callable."""
        from ..modeling.displacement import displace_mesh
        return displace_mesh(
            self,
            displacement=displacement,
            amplitude=amplitude,
            midlevel=midlevel,
            mapping=mapping,
            uv_scale=uv_scale,
            uv_offset=uv_offset,
            tile=tile,
            triplanar_sharpness=triplanar_sharpness,
            direction=direction,
            mask_fn=mask_fn,
            keep_flat_bottom=keep_flat_bottom,
            flat_bottom_fade=flat_bottom_fade,
            subdivide_iterations=subdivide_iterations,
            max_edge_length=max_edge_length,
            subdivide_method=subdivide_method,
            copy_object=copy_object,
            name=name,
        )

    def inspect_topology(self, min_debris_volume: float = 1.0) -> TopologyReport:
        """Analyze watertightness, 2-manifold integrity, Euler number, genus, shells, and debris."""
        from ..analysis.topology import analyze_topology
        return analyze_topology(self, min_debris_volume=min_debris_volume)

    # ---------------- Material Groups & Disconnected Mesh Islands ----------------

    @property
    def material_groups(self) -> Dict[str, Dict[str, Any]]:
        """Per-material face/vertex partitions (e.g. from FBX LayerElementMaterial)."""
        return getattr(self, "_material_groups", {})

    @material_groups.setter
    def material_groups(self, value: Optional[Dict[str, Dict[str, Any]]]) -> None:
        self._material_groups = dict(value) if value else {}

    @property
    def face_material_indices(self) -> Optional[np.ndarray]:
        """Optional per-face integer material slot index array of shape (N_faces,)."""
        return getattr(self, "_face_material_indices", None)

    @face_material_indices.setter
    def face_material_indices(self, value: Optional[np.ndarray]) -> None:
        self._face_material_indices = (
            np.asarray(value, dtype=np.int32) if value is not None else None
        )

    def get_material_vertex_mask(self, material_name: str, exact: bool = False) -> np.ndarray:
        """Return a boolean vertex mask for vertices belonging to matching material group(s)."""
        verts = self.get_vertices()
        n_verts = len(verts)
        mask = np.zeros(n_verts, dtype=bool)
        groups = self.material_groups
        if not groups or n_verts == 0:
            return mask

        query = str(material_name).strip()
        q_low = query.lower()
        matched: List[Dict[str, Any]] = []
        if query in groups:
            matched.append(groups[query])
        else:
            for key, info in groups.items():
                k_low = str(key).lower()
                if k_low == q_low or (not exact and q_low in k_low):
                    matched.append(info)

        for info in matched:
            v_idx = np.asarray(info.get("vertex_indices", ()), dtype=np.int64).reshape(-1)
            if len(v_idx) > 0:
                valid = v_idx[(v_idx >= 0) & (v_idx < n_verts)]
                mask[valid] = True
        return mask

    def _compute_mesh_islands(self, min_faces: int = 1) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Partition faces into disconnected vertex-connected components sorted largest-first."""
        verts = self.get_vertices()
        faces = self.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            return []

        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        n_verts = len(verts)
        f0 = faces[:, 0]
        f1 = faces[:, 1]
        f2 = faces[:, 2]
        rows = np.concatenate([f0, f1, f2, f1, f2, f0])
        cols = np.concatenate([f1, f2, f0, f0, f1, f2])
        data = np.ones(len(rows), dtype=np.int8)
        adj = coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
        n_comp, labels = connected_components(adj, directed=False)

        face_labels = labels[f0]
        islands: List[Tuple[np.ndarray, np.ndarray]] = []
        for comp_id in range(n_comp):
            f_idx = np.where(face_labels == comp_id)[0].astype(np.int32)
            if len(f_idx) < min_faces:
                continue
            v_idx = np.unique(faces[f_idx].reshape(-1)).astype(np.int32)
            islands.append((v_idx, f_idx))

        islands.sort(key=lambda item: len(item[1]), reverse=True)
        return islands

    def split_islands(self, min_faces: int = 1) -> List[MeshObject]:
        """Split disconnected mesh components (e.g. eyeballs, teeth, hair) into compact MeshObjects."""
        verts = self.get_vertices()
        faces = self.get_faces()
        islands = self._compute_mesh_islands(min_faces=min_faces)
        result: List[MeshObject] = []
        for idx, (v_idx, f_idx) in enumerate(islands):
            sub_verts = verts[v_idx].copy()
            remap = np.full(len(verts), -1, dtype=np.int32)
            remap[v_idx] = np.arange(len(v_idx), dtype=np.int32)
            sub_faces = remap[faces[f_idx]]
            part = MeshObject(
                name=f"{self.name}_island_{idx}",
                vertices=sub_verts,
                faces=sub_faces,
                color=self.color,
                user_data={
                    "island_index": idx,
                    "source_vertex_indices": v_idx,
                    "source_face_indices": f_idx,
                },
            )
            result.append(part)
        return result

    def get_islands_info(self, min_faces: int = 1) -> List[Dict[str, Any]]:
        """Return JSON-serializable bounding box, centroid, and counts for each disconnected island."""
        verts = self.get_vertices()
        islands = self._compute_mesh_islands(min_faces=min_faces)
        infos: List[Dict[str, Any]] = []
        for idx, (v_idx, f_idx) in enumerate(islands):
            pts = verts[v_idx]
            bmin = pts.min(axis=0)
            bmax = pts.max(axis=0)
            ext = bmax - bmin
            centroid = pts.mean(axis=0)
            infos.append({
                "island_index": idx,
                "vertex_count": int(len(v_idx)),
                "face_count": int(len(f_idx)),
                "bounds_min_mm": [round(float(x), 4) for x in bmin],
                "bounds_max_mm": [round(float(x), 4) for x in bmax],
                "extents_mm": [round(float(x), 4) for x in ext],
                "centroid_mm": [round(float(x), 4) for x in centroid],
            })
        return infos

    def __sub__(self, other: MeshObject) -> MeshObject:
        return self.cut(other)

    def __add__(self, other: MeshObject) -> MeshObject:
        return self.union(other)

    def __and__(self, other: MeshObject) -> MeshObject:
        return self.intersect(other)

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
        Evaluate Linear Blend Skinning (LBS) on this MeshObject.
        Updates vertices for vertex skinning and/or transform for transform skinning.
        """
        if getattr(self, "_skin_binding", None) is not None:
            self._skin_binding.apply(self, world_space=world_space)

    def reset_pose(self) -> None:
        """Reset deformed vertices and/or transform back to canonical rest pose."""
        if getattr(self, "_rest_vertices", None) is not None:
            self._vertices = self._rest_vertices.copy()
            if len(self._faces) > 0:
                self.recompute_normals()
        if getattr(self, "_rest_transform", None) is not None:
            if isinstance(self._rest_transform, Transform):
                self.transform = self._rest_transform.copy()
            else:
                self.transform_matrix = self._rest_transform.copy()
        self._cached_weight_face_colors = None
        self.invalidate_transform_cache()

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
        Draw 2D/3D viewport overlay gizmos for this object.
        Virtual method to be overridden by subclasses (e.g. Bone).
        """
        if visited is not None:
            visited.add(id(self))


# ==============================================================================
# ObjectGroup: Composite Node in Scene Graph
# ==============================================================================

class ObjectGroup(MeshObject):
    """
    Hierarchical Container of MeshObjects in a 3D Scene Graph.
    Propagates parent transformations down to children when computing world vertices and normals,
    and transforms query points from world to local space when evaluating signed distance functions.
    """
    _global_structure_version: int = 0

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
            ObjectGroup._global_structure_version += 1
            self.invalidate_cache()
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
            ObjectGroup._global_structure_version += 1
            self.invalidate_cache()

    def clear(self) -> None:
        if self.children:
            for child in self.children:
                if getattr(child, "_parent", None) is self:
                    child._parent = None
            self.children.clear()
            ObjectGroup._global_structure_version += 1
            self.invalidate_cache()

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
    "MeshObject",
    "ObjectGroup",
    "ObjectsGroup",
]

