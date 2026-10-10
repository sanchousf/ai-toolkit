"""
3D Object Model, SDF Object, and Group Container Module.
Contains the abstract base MeshObject class, the SDFModel procedural object,
and the ObjectGroup container.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple, Optional, List, Union, Iterator, Callable, Sequence, Any
import math
import numpy as np

try:
    from ..common.constants import DEFAULT_GRADIENT_EPS, DEFAULT_CAD_COLOR
except ImportError:
    from core.common.constants import DEFAULT_GRADIENT_EPS, DEFAULT_CAD_COLOR


from .transform import (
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
    ):
        self.name: str = name
        self._color: Any = color if color is not None else DEFAULT_CAD_COLOR
        self._visible: bool = bool(visible)
        self._position: np.ndarray = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._rotation: np.ndarray = np.eye(3, dtype=np.float32)
        self._scale: np.ndarray = np.array([1.0, 1.0, 1.0], dtype=np.float32)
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
    def color(self) -> Any:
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

    # ---------------- 3D Spatial Transformation Properties ----------------

    @property
    def position(self) -> np.ndarray:
        """3D Position offset vector [X, Y, Z] in millimeters."""
        return self._position

    @position.setter
    def position(self, val: Union[float, Sequence[float], np.ndarray]) -> None:
        if isinstance(val, (int, float, np.number)):
            self._position = np.array([val, val, val], dtype=np.float32)
        else:
            arr = np.asarray(val, dtype=np.float32).flatten()
            self._position = arr[:3] if len(arr) >= 3 else np.pad(arr, (0, 3 - len(arr)))
        self.invalidate_transform_cache()

    @property
    def rotation(self) -> np.ndarray:
        """3x3 Rotation matrix."""
        return self._rotation

    @rotation.setter
    def rotation(self, val: Union[Sequence[float], np.ndarray]) -> None:
        arr = np.asarray(val, dtype=np.float32)
        if arr.shape == (3, 3):
            self._rotation = arr
        elif arr.size == 4:
            self._rotation = quat_to_matrix(arr)
        elif arr.size >= 3:
            flat = arr.flatten()
            self._rotation = euler_to_matrix(flat[0], flat[1], flat[2], degrees=True)
        else:
            raise ValueError(f"Invalid rotation input of shape {arr.shape}. Expected (3,3) matrix, (4,) quaternion, or (3,) Euler angles.")
        self.invalidate_transform_cache()

    @property
    def quaternion(self) -> np.ndarray:
        """Rotation as unit quaternion [w, x, y, z]."""
        return matrix_to_quat(self._rotation)

    @quaternion.setter
    def quaternion(self, val: Sequence[float]) -> None:
        self._rotation = quat_to_matrix(val)
        self.invalidate_transform_cache()

    @property
    def rotation_quaternion(self) -> np.ndarray:
        """Alias for quaternion property [w, x, y, z]."""
        return self.quaternion

    @rotation_quaternion.setter
    def rotation_quaternion(self, val: Sequence[float]) -> None:
        self.quaternion = val

    @property
    def euler_angles(self) -> np.ndarray:
        """Rotation as Euler angles [Roll X, Pitch Y, Yaw Z] in degrees."""
        return matrix_to_euler(self._rotation, degrees=True)

    @euler_angles.setter
    def euler_angles(self, val: Sequence[float]) -> None:
        arr = np.asarray(val, dtype=np.float32).flatten()
        self._rotation = euler_to_matrix(arr[0], arr[1], arr[2], degrees=True)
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
        return self._scale

    @scale.setter
    def scale(self, val: Union[float, Sequence[float], np.ndarray]) -> None:
        if isinstance(val, (int, float, np.number)):
            self._scale = np.array([val, val, val], dtype=np.float32)
        else:
            arr = np.asarray(val, dtype=np.float32).flatten()
            self._scale = arr[:3] if len(arr) >= 3 else np.pad(arr, (0, 3 - len(arr)))
        self.invalidate_transform_cache()

    @property
    def transform_matrix(self) -> np.ndarray:
        """4x4 Homogeneous transformation matrix combining Position, Rotation, and Scale."""
        return compose_transform_matrix(self._position, self._rotation, self._scale)

    @transform_matrix.setter
    def transform_matrix(self, mat: np.ndarray) -> None:
        M = np.asarray(mat, dtype=np.float32)
        if M.shape != (4, 4):
            raise ValueError("Expected 4x4 transformation matrix")
        self._position = M[:3, 3].copy()
        R_scaled = M[:3, :3]
        sx = float(np.linalg.norm(R_scaled[:, 0]))
        sy = float(np.linalg.norm(R_scaled[:, 1]))
        sz = float(np.linalg.norm(R_scaled[:, 2]))
        self._scale = np.array([sx, sy, sz], dtype=np.float32)
        safe_s = np.where(self._scale < 1e-8, 1.0, self._scale)
        self._rotation = R_scaled / safe_s[np.newaxis, :]
        self.invalidate_transform_cache()

    # ---------------- Transformation Methods ----------------

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, **kwargs) -> MeshObject:
        """Translate object by (dx, dy, dz), vector, or x, y, z keyword arguments."""
        if "x" in kwargs:
            dx = kwargs["x"]
        if "y" in kwargs:
            dy = kwargs["y"]
        if "z" in kwargs:
            dz = kwargs["z"]
        if isinstance(dx, (list, tuple, np.ndarray)):
            d_pos = np.asarray(dx, dtype=np.float32).reshape(3)
        else:
            d_pos = np.array([dx, dy, dz], dtype=np.float32)
        self._position += d_pos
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
        if isinstance(x, (list, tuple, np.ndarray)):
            self._position = np.asarray(x, dtype=np.float32).reshape(3)
        else:
            self._position = np.array([x, y, z], dtype=np.float32)
        self.invalidate_transform_cache()
        return self

    def rotate_x(self, angle_degrees: float) -> MeshObject:
        """Rotate around X axis by angle in degrees."""
        rot = euler_to_matrix(angle_degrees, 0.0, 0.0, degrees=True)
        self._rotation = (rot @ self._rotation).astype(np.float32)
        self.invalidate_transform_cache()
        return self

    def rotate_y(self, angle_degrees: float) -> MeshObject:
        """Rotate around Y axis by angle in degrees."""
        rot = euler_to_matrix(0.0, angle_degrees, 0.0, degrees=True)
        self._rotation = (rot @ self._rotation).astype(np.float32)
        self.invalidate_transform_cache()
        return self

    def rotate_z(self, angle_degrees: float) -> MeshObject:
        """Rotate around Z axis by angle in degrees."""
        rot = euler_to_matrix(0.0, 0.0, angle_degrees, degrees=True)
        self._rotation = (rot @ self._rotation).astype(np.float32)
        self.invalidate_transform_cache()
        return self

    def rotate_axis_angle(self, axis: Sequence[float], angle_degrees: float) -> MeshObject:
        """Rotate around an arbitrary 3D axis vector by angle in degrees."""
        rot = axis_angle_to_matrix(axis, angle_degrees)
        self._rotation = (rot @ self._rotation).astype(np.float32)
        self.invalidate_transform_cache()
        return self

    def rotate_quaternion(self, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> MeshObject:
        """Rotate by unit quaternion (w, x, y, z) or sequence [w, x, y, z]."""
        if isinstance(w, (list, tuple, np.ndarray)):
            q = w
        else:
            q = [w, x, y, z]
        rot = quat_to_matrix(q)
        self._rotation = (rot @ self._rotation).astype(np.float32)
        self.invalidate_transform_cache()
        return self

    def set_rotation(self, rotation: Union[Sequence[float], np.ndarray]) -> MeshObject:
        """Set rotation using matrix, quaternion, or Euler angles."""
        self.rotation = rotation
        return self

    def set_quaternion(self, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> MeshObject:
        """Set absolute rotation as quaternion (w, x, y, z)."""
        if isinstance(w, (list, tuple, np.ndarray)):
            self.quaternion = w
        else:
            self.quaternion = [w, x, y, z]
        return self

    def set_euler(self, rx: float, ry: float = 0.0, rz: float = 0.0, degrees: bool = True) -> MeshObject:
        """Set absolute rotation as Euler angles."""
        if isinstance(rx, (list, tuple, np.ndarray)):
            angles = rx
        else:
            angles = [rx, ry, rz]
        if not degrees:
            angles = [math.degrees(a) for a in angles]
        self.euler_angles = angles
        return self

    def scale_by(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> MeshObject:
        """Multiply scale by factors (sx, sy, sz)."""
        if isinstance(sx, (list, tuple, np.ndarray)):
            s = np.asarray(sx, dtype=np.float32).reshape(3)
        elif sy is None and sz is None:
            s = np.array([sx, sx, sx], dtype=np.float32)
        else:
            s = np.array([sx, sy if sy is not None else 1.0, sz if sz is not None else 1.0], dtype=np.float32)
        self._scale *= s
        self.invalidate_transform_cache()
        return self

    def set_scale(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> MeshObject:
        """Set absolute scale vector [Scale X, Scale Y, Scale Z]."""
        if isinstance(sx, (list, tuple, np.ndarray)):
            self._scale = np.asarray(sx, dtype=np.float32).reshape(3)
        elif sy is None and sz is None:
            self._scale = np.array([sx, sx, sx], dtype=np.float32)
        else:
            self._scale = np.array([sx, sy if sy is not None else sx, sz if sz is not None else sx], dtype=np.float32)
        self.invalidate_transform_cache()
        return self

    def reset_transform(self) -> MeshObject:
        """Reset translation to [0,0,0], rotation to Identity, and scale to [1,1,1]."""
        self._position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._rotation = np.eye(3, dtype=np.float32)
        self._scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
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
    def face_colors(self) -> np.ndarray:
        """Array of (N_faces, 4) colors corresponding to each face."""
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
        p = getattr(self, "_parent", None)
        visited = {id(self)}
        while p is not None and id(p) not in visited:
            visited.add(id(p))
            if hasattr(p, "_cached_world_verts"):
                p._cached_world_verts = None
                p._cached_normals = None
                p._cached_vertex_normals = None
                p._cached_bbox = None
            p = getattr(p, "_parent", None)

    def invalidate_cache(self) -> None:
        """Invalidate the local canonical mesh and transformed geometry cache."""
        self._mesh_cached = False
        self._mesh_sdf = None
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
        try:
            from ..sdf.sdf_mesher import SDFMesher
        except ImportError:
            from core.sdf.sdf_mesher import SDFMesher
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
                try:
                    from ..modeling.remesh import MeshSimplifier
                except ImportError:
                    from core.modeling.remesh import MeshSimplifier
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
                try:
                    from ..sdf.mesh_sdf import TriangleMeshSDF
                except ImportError:
                    from core.sdf.mesh_sdf import TriangleMeshSDF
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
        min_scale = float(np.min(np.abs(self._scale)))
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

    def cut(self, other: MeshObject, blend_radius: float = 0.0) -> CADPart:
        """Boolean Difference / Cut: self - other."""
        from ..modeling.features import mesh_boolean
        return mesh_boolean("cut", self, other, blend_radius=blend_radius)

    def union(self, other: MeshObject, blend_radius: float = 0.0) -> CADPart:
        """Boolean Union / Join: self + other."""
        from ..modeling.features import mesh_boolean
        return mesh_boolean("union", self, other, blend_radius=blend_radius)

    def intersect(self, other: MeshObject, blend_radius: float = 0.0) -> CADPart:
        """Boolean Intersection: self & other."""
        from ..modeling.features import mesh_boolean
        return mesh_boolean("intersect", self, other, blend_radius=blend_radius)

    difference = cut
    intersection = intersect

    def to_manifold(self) -> Any:
        """Convert MeshObject to manifold3d.Manifold representation."""
        from ..modeling.features import to_manifold
        return to_manifold(self)

    def fuse(self, other: MeshObject, overlap: float = 0.5, tolerance: Optional[float] = None, name: Optional[str] = None) -> CADPart:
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
    ) -> CADPart:
        """Extract underside void cavity / hollow pocket into a solid plug CADPart."""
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
    ) -> CADPart:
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

    def remove_slivers(self, min_volume: float = 1.0, min_ratio: float = 0.001, min_volume_ratio: Optional[float] = None) -> CADPart:
        """Remove detached floating slivers, small boolean debris, and stray fragments."""
        from ..modeling.features import remove_floating_slivers
        if min_volume_ratio is not None:
            min_ratio = min_volume_ratio
        return remove_floating_slivers(self, min_volume=min_volume, min_ratio=min_ratio)

    def inspect_topology(self, min_debris_volume: float = 1.0) -> Any:
        """Analyze watertightness, 2-manifold integrity, Euler number, genus, shells, and debris."""
        from ..analysis.topology import analyze_topology
        return analyze_topology(self, min_debris_volume=min_debris_volume)

    def __sub__(self, other: MeshObject) -> CADPart:
        return self.cut(other)

    def __add__(self, other: MeshObject) -> CADPart:
        return self.union(other)

    def __and__(self, other: MeshObject) -> CADPart:
        return self.intersect(other)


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

    def invalidate_transform_cache(self) -> None:
        """Invalidate world-space transformed geometry and bounding box caches."""
        self._cached_world_verts = None
        self._cached_normals = None
        self._cached_vertex_normals = None
        self._cached_bbox = None
        super().invalidate_transform_cache()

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
        min_scale = float(np.min(np.abs(self._scale)))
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


# Alias for convenience and naming preference
ObjectsGroup = ObjectGroup


class CADPart(MeshObject):
    """
    Parametric or discrete mechanical 3D CAD part entity.
    Provides part metadata, material tagging, and boundary representation features.
    """

    def __init__(
        self,
        name: str = "CADPart",
        material: str = "Generic",
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        base_mesh: Optional[MeshObject] = None,
        sdf_group: Optional[Any] = None,
        object_group: Optional[Any] = None,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        mesh_resolution: Union[int, Tuple[int, int, int]] = (32, 32, 32),
        user_data: Any = None,
        fixed: bool = False,
        **kwargs: Any,
    ):
        self.material: str = "Generic" if isinstance(material, MeshObject) else material
        if isinstance(material, MeshObject) and base_mesh is None:
            base_mesh = material
        self.fixed: bool = fixed
        self._feature_tree = None
        self._base_mesh: Optional[MeshObject] = base_mesh
        self._sdf_group: Optional[Any] = sdf_group
        self._object_group: Optional[Any] = object_group

        if vertices is None:
            if base_mesh is not None and base_mesh.vertices is not None and len(base_mesh.vertices) > 0:
                vertices = base_mesh.vertices.copy()
                faces = base_mesh.faces.copy() if faces is None and base_mesh.faces is not None else faces
            elif sdf_group is not None and getattr(sdf_group, "vertices", None) is not None and len(sdf_group.vertices) > 0:
                vertices = sdf_group.vertices.copy()
                faces = sdf_group.faces.copy() if faces is None and getattr(sdf_group, "faces", None) is not None else faces
            elif object_group is not None and getattr(object_group, "vertices", None) is not None and len(object_group.vertices) > 0:
                vertices = object_group.vertices.copy()
                faces = object_group.faces.copy() if faces is None and getattr(object_group, "faces", None) is not None else faces

        super().__init__(
            name=name,
            vertices=vertices,
            faces=faces,
            color=color,
            mesh_resolution=mesh_resolution,
            user_data=user_data,
        )
        if base_mesh is not None:
            from ..modeling.features import BaseBodyFeature
            self.feature_tree.add(BaseBodyFeature(name="BaseBody", body=base_mesh))
        elif vertices is not None and len(vertices) > 0 and faces is not None and len(faces) > 0:
            from ..modeling.features import BaseBodyFeature
            base = MeshObject(name=f"{name}_Base", vertices=vertices, faces=faces, color=color)
            self._base_mesh = base
            self.feature_tree.add(BaseBodyFeature(name="BaseBody", body=base))

    @property
    def base_mesh(self) -> Optional[MeshObject]:
        """Base solid body underlying this CADPart, if any."""
        return self._base_mesh

    @base_mesh.setter
    def base_mesh(self, val: Optional[MeshObject]) -> None:
        self._base_mesh = val

    @property
    def sdf_group(self) -> Optional[Any]:
        """Attached composite SDFGroup representation for procedural SDF queries."""
        return self._sdf_group

    @sdf_group.setter
    def sdf_group(self, val: Any) -> None:
        self._sdf_group = val

    @property
    def object_group(self) -> Optional[Any]:
        """Attached ObjectGroup representation, if any."""
        return self._object_group

    @object_group.setter
    def object_group(self, val: Any) -> None:
        self._object_group = val

    # ---------------- Signed Distance Function (SDF) ----------------

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate local signed distance by querying the attached sdf_group,
        object_group, or base_mesh.
        """
        if self._sdf_group is not None:
            return self._sdf_group.signed_distance(point)
        if self._object_group is not None:
            return self._object_group.signed_distance(point)
        if self._base_mesh is not None:
            return self._base_mesh.signed_distance(point)
        pts = np.asarray(point, dtype=np.float32)
        if pts.ndim > 1:
            return np.zeros(pts.shape[0], dtype=np.float32)
        return 0.0

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = DEFAULT_GRADIENT_EPS) -> np.ndarray:
        """
        Evaluate local signed distance gradient.
        """
        if self._sdf_group is not None and hasattr(self._sdf_group, "signed_distance_gradient_local"):
            return self._sdf_group.signed_distance_gradient_local(point, eps=eps)
        if self._object_group is not None and hasattr(self._object_group, "signed_distance_gradient_local"):
            return self._object_group.signed_distance_gradient_local(point, eps=eps)
        if self._base_mesh is not None and hasattr(self._base_mesh, "signed_distance_gradient_local"):
            return self._base_mesh.signed_distance_gradient_local(point, eps=eps)
        return super().signed_distance_gradient_local(point, eps=eps)

    @property
    def feature_tree(self):
        """Sequential parametric feature tree for this part."""
        if self._feature_tree is None:
            from ..modeling.features import FeatureTree
            self._feature_tree = FeatureTree(owner=self)
        return self._feature_tree

    def add_feature(self, feature: Any) -> CADPart:
        """Add a modeling feature to this part's history and re-evaluate."""
        self.feature_tree.add(feature)
        self.rebuild()
        return self

    def add_hole(
        self,
        size: str = "M3",
        hole_type: str = "clearance",
        depth: float = 10.0,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        direction: Sequence[float] = (0.0, 0.0, -1.0),
        fit: str = "normal",
        **kwargs: Any,
    ) -> CADPart:
        """Carve a parametric fastener hole into this CADPart."""
        from ..modeling.engineering import HoleFeature
        feat = HoleFeature(
            name=f"{size}_{hole_type}_Hole",
            size=size,
            hole_type=hole_type,
            depth=depth,
            position=position,
            direction=direction,
            fit=fit,
            **kwargs,
        )
        return self.add_feature(feat)

    def shell(
        self,
        thickness: float = 2.0,
        open_face_dir: Optional[Sequence[float]] = None,
    ) -> CADPart:
        """Hollow out this CADPart inward by thickness mm."""
        from ..modeling.engineering import ShellFeature
        feat = ShellFeature(
            name="InwardShell",
            thickness=thickness,
            open_face_dir=open_face_dir,
        )
        return self.add_feature(feat)

    def set_feature_param(self, feature_name: str, param_name: str, value: Any, rebuild: bool = True) -> bool:
        """Set a parameter on a feature in this part's history."""
        return self.feature_tree.set_param(feature_name, param_name, value, rebuild=rebuild)

    def rebuild(self) -> None:
        """Re-evaluate feature tree to update part geometry and attached SDF representation."""
        if self._feature_tree and len(self._feature_tree) > 0:
            result_body = self._feature_tree.evaluate()
            if result_body is not None:
                self._vertices = np.asarray(result_body.vertices, dtype=np.float32)
                self._faces = np.asarray(result_body.faces, dtype=np.int32)
                if hasattr(result_body, "sdf_group") and result_body.sdf_group is not None:
                    self._sdf_group = result_body.sdf_group
                elif hasattr(result_body, "object_group") and result_body.object_group is not None:
                    self._object_group = result_body.object_group
                elif isinstance(result_body, CADPart) and result_body.base_mesh is not None:
                    self._base_mesh = result_body.base_mesh
                self._mesh_cached = True
                self.recompute_normals()
                self.invalidate_transform_cache()



class CADAssembly(ObjectGroup):
    """
    Hierarchical assembly of CAD parts or subassemblies with relative spatial relationships.
    """

    def __init__(
        self,
        name: str = "CADAssembly",
        objects: Optional[List[MeshObject]] = None,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        user_data: Any = None,
    ):
        super().__init__(name=name, objects=objects, color=color, user_data=user_data)
        self.mates: List[Any] = []

    @property
    def parts(self) -> List[MeshObject]:
        return self.children

    def add_part(
        self,
        part: MeshObject,
        grounded: bool = False,
        explode_dir: Optional[Sequence[float]] = None,
        explode_distance: float = 50.0,
    ) -> CADAssembly:
        self.add(part)
        return self

    def solve(self) -> bool:
        return True


__all__ = [
    "MeshObject",
    "ObjectGroup",
    "ObjectsGroup",
    "CADPart",
    "CADAssembly",
]
