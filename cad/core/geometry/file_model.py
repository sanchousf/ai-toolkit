"""
File-based CAD Object Types Module.
Provides FileModel, MeshFileModel, SceneFileModel, and FileGroupModel.
Supports loading 3D meshes (STL, OBJ, PLY, GLB, GLTF, 3MF, BLEND) and Python CAD scenes (.py)
with full spatial transformation properties (position, rotation, scale, color, visibility)
and signed distance field (SDF) evaluation (exact triangle distance + watertight inside/outside sign).
"""

from __future__ import annotations
import os
import sys
import inspect
import importlib
import importlib.util
from pathlib import Path
from typing import Tuple, Optional, List, Union, Sequence, Dict, Any, Callable
import numpy as np

from .object import MeshObject
from .object_group import ObjectGroup
from ..common.color import normalize_color
from ..sdf.mesh_sdf import TriangleMeshSDF
from ..common.constants import DEFAULT_CAD_COLOR


def _load_cad_file(path: Path, **kwargs: Any) -> Any:
    from ..io.loader import CADLoader
    return CADLoader.load(path, **kwargs)


def _resolve_file_path(file_path: Union[str, Path]) -> Path:
    """
    Resolve a relative or absolute file path to an existing file on disk.
    Searches:
      1. Exact expanded path.
      2. Relative to the caller script's directory (via inspect.stack).
      3. Relative to current working directory (Path.cwd()).
      4. Relative to workspace root if detectable.
    """
    if file_path is None:
        return Path()
    p = Path(file_path).expanduser()
    if p.is_file():
        return p.resolve()

    # Search caller frame directories
    stack = inspect.stack()
    for frame_info in stack[1:7]:
        frame_file = frame_info.filename
        if frame_file and not frame_file.startswith("<"):
            caller_dir = Path(frame_file).parent
            candidate = caller_dir / p
            if candidate.is_file():
                return candidate.resolve()

    # Search current working directory
    cwd_candidate = Path.cwd() / p
    if cwd_candidate.is_file():
        return cwd_candidate.resolve()

    # Fallback return resolved path (will trigger clear FileNotFoundError when opened)
    return p.resolve()


def _apply_standard_properties(
    obj: MeshObject,
    position: Optional[Union[Sequence[float], np.ndarray]] = None,
    rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
    scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    color: Optional[Union[Sequence[int], Sequence[float]]] = None,
    visible: Optional[bool] = None,
    name: Optional[str] = None,
    user_data: Any = None,
) -> None:
    """Helper to apply standard spatial transform, color, and metadata to any MeshObject."""
    if name is not None:
        obj.name = str(name)
    if position is not None:
        obj.position = position
    if rotation is not None:
        obj.rotation = rotation
    if scale is not None:
        obj.scale = scale
    if color is not None:
        obj.color = normalize_color(color, default=DEFAULT_CAD_COLOR)
    if visible is not None:
        obj.visible = bool(visible)
    if user_data is not None:
        obj.user_data = user_data


class FileModel(MeshObject):
    """
    Universal File Model Entity.
    Polymorphically loads 3D meshes (STL, OBJ, PLY, GLB, GLTF, 3MF, BLEND)
    or Python scene files (.py) into a CAD scene.
    
    If the file contains multiple objects, returns a FileGroupModel (group container).
    If the file contains a single mesh, returns a MeshFileModel.
    If the file is a Python scene script, loads and returns a SceneFileModel.
    """

    def __new__(
        cls,
        file_path: Union[str, Path],
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        **kwargs: Any,
    ) -> Union[MeshFileModel, SceneFileModel, FileGroupModel, FileModel]:
        # If instantiated directly as FileModel, dispatch polymorphically based on file extension
        if cls is FileModel and file_path is not None:
            resolved = _resolve_file_path(file_path)
            if not resolved.is_file():
                raise FileNotFoundError(f"CAD file not found: {resolved}")

            ext = resolved.suffix.lower()
            if ext == ".py":
                return SceneFileModel(
                    file_path=resolved,
                    position=position,
                    rotation=rotation,
                    scale=scale,
                    color=color,
                    visible=visible,
                    name=name,
                    user_data=user_data,
                    **kwargs,
                )
            else:
                return MeshFileModel(
                    file_path=resolved,
                    position=position,
                    rotation=rotation,
                    scale=scale,
                    color=color,
                    visible=visible,
                    name=name,
                    user_data=user_data,
                    **kwargs,
                )

        return object.__new__(cls)

    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        **kwargs: Any,
    ):
        if file_path is not None:
            p = _resolve_file_path(file_path)
            self._file_path = p
        elif not hasattr(self, "_file_path"):
            p = None
            self._file_path = None
        else:
            p = self._file_path
        super().__init__(
            name=name or (p.stem if p else "FileModel"),
            color=color or DEFAULT_CAD_COLOR,
            user_data=user_data,
            visible=visible,
        )
        _apply_standard_properties(
            self,
            position=position,
            rotation=rotation,
            scale=scale,
            color=color,
            visible=visible,
            name=name,
            user_data=user_data,
        )

    @property
    def file_path(self) -> Path:
        """Resolved file path on disk."""
        return getattr(self, "_file_path", Path())


class FileGroupModel(ObjectGroup, FileModel):
    """
    Container for multiple CAD objects loaded from a multi-object file (e.g. 3MF, BLEND, GLTF, or Python scene).
    Inherits from ObjectGroup with all spatial transform, signed distance union, and bounding box capabilities.
    """

    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        objects: Optional[List[MeshObject]] = None,
        name: Optional[str] = None,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        user_data: Any = None,
        **kwargs: Any,
    ):
        p = _resolve_file_path(file_path) if file_path is not None else None
        self._file_path: Optional[Path] = p
        grp_name = name or (p.stem if p else "FileGroup")

        existing_children = getattr(self, "children", None)
        if objects is None:
            if existing_children:
                objects = list(existing_children)
            elif p is not None and p.is_file():
                loaded = _load_cad_file(p, **kwargs)
                if hasattr(loaded, "children"):
                    objects = list(loaded.children)
                elif hasattr(loaded, "vertices") or hasattr(loaded, "_vertices"):
                    objects = [loaded]
                else:
                    objects = []

        super().__init__(
            name=grp_name,
            objects=objects or [],
            color=color or DEFAULT_CAD_COLOR,
            user_data=user_data,
            visible=visible,
        )
        self._file_path = p
        _apply_standard_properties(
            self,
            position=position,
            rotation=rotation,
            scale=scale,
            color=color,
            visible=visible,
            name=name,
            user_data=user_data,
        )

    @property
    def file_path(self) -> Optional[Path]:
        """Resolved file path from which this group was loaded, if applicable."""
        return getattr(self, "_file_path", None)


class MeshFileModel(FileModel):
    """
    Parametric 3D CAD object loaded from a 3D geometry file (STL, OBJ, PLY, GLB, GLTF, 3MF, BLEND).
    
    Supports:
      - Hierarchical spatial transformations (position, rotation, scale, euler, quaternion).
      - Signed Distance Field (SDF) evaluation: exact Euclidean distance to triangle surface.
        For watertight meshes, distinguishes inside (negative distance) and outside (positive distance).
        For open meshes, evaluates unsigned distance (minimum distance to triangles).
      - Multi-mesh files automatically load as a FileGroupModel.
    """

    def __new__(
        cls,
        file_path: Optional[Union[str, Path]] = None,
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        **kwargs: Any,
    ) -> Union[MeshFileModel, FileGroupModel]:
        # If loading from a file that contains multiple objects, return FileGroupModel
        if file_path is not None and (vertices is None or faces is None):
            p = _resolve_file_path(file_path)
            if not p.is_file():
                raise FileNotFoundError(f"CAD file not found: {p}")
            loaded = _load_cad_file(p, **kwargs)
            is_group = (
                isinstance(loaded, ObjectGroup)
                or hasattr(loaded, "children")
                or getattr(loaded, "__class__", type(loaded)).__name__ in ("ObjectGroup", "ObjectsGroup", "FileGroupModel")
            )
            if is_group:
                # Multi-object scene loaded from file
                grp = FileGroupModel(
                    file_path=p,
                    objects=list(getattr(loaded, "children", [])),
                    name=name or p.stem,
                    position=position,
                    rotation=rotation,
                    scale=scale,
                    color=color,
                    visible=visible,
                    user_data=user_data,
                )
                return grp

        return object.__new__(cls)

    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        is_watertight: Optional[bool] = None,
        **kwargs: Any,
    ):
        p: Optional[Path] = None
        loaded_verts = vertices
        loaded_faces = faces
        loaded_color = color
        loaded_material_groups: Optional[Dict[str, Dict[str, Any]]] = None
        loaded_face_mat_idx: Optional[np.ndarray] = None
        loaded_skin_binding: Optional[Any] = None

        if file_path is not None:
            p = _resolve_file_path(file_path)
            if not p.is_file():
                raise FileNotFoundError(f"CAD file not found: {p}")
            if loaded_verts is None or loaded_faces is None:
                loaded = _load_cad_file(p, **kwargs)
                if isinstance(loaded, ObjectGroup):
                    # Already handled in __new__, but safeguard here
                    loaded_verts = loaded.get_vertices()
                    loaded_faces = loaded.get_faces()
                    loaded_color = color or getattr(loaded, "color", None)
                else:
                    loaded_verts = loaded._vertices
                    loaded_faces = loaded._faces
                    loaded_color = color or getattr(loaded, "color", None)
                    loaded_material_groups = getattr(loaded, "material_groups", None) or None
                    loaded_face_mat_idx = getattr(loaded, "face_material_indices", None)
                    loaded_skin_binding = getattr(loaded, "skin_binding", None)

        self._file_path = p
        obj_name = name or (p.stem if p else "MeshFile")
        super().__init__(
            file_path=p or "in_memory",
            name=obj_name,
            color=loaded_color or DEFAULT_CAD_COLOR,
            user_data=user_data,
            visible=visible,
        )

        self._vertices = (
            np.asarray(loaded_verts, dtype=np.float32)
            if loaded_verts is not None
            else np.empty((0, 3), dtype=np.float32)
        )
        self._faces = (
            np.asarray(loaded_faces, dtype=np.int32)
            if loaded_faces is not None
            else np.empty((0, 3), dtype=np.int32)
        )

        if len(self._faces) > 0 and len(self._vertices) > 0:
            self._mesh_cached = True
            self.recompute_normals()

        if loaded_material_groups:
            self.material_groups = loaded_material_groups
        if loaded_face_mat_idx is not None:
            self.face_material_indices = loaded_face_mat_idx
        if loaded_skin_binding is not None:
            loaded_skin_binding.target_mesh = self
            self.skin_binding = loaded_skin_binding

        self._is_watertight_override: Optional[bool] = is_watertight
        self._mesh_sdf: Optional[TriangleMeshSDF] = None
        if len(self._faces) > 0 and len(self._vertices) > 0:
            self._mesh_sdf = TriangleMeshSDF(
                self._vertices,
                self._faces,
                is_watertight=self._is_watertight_override,
            )

        _apply_standard_properties(
            self,
            position=position,
            rotation=rotation,
            scale=scale,
            color=loaded_color,
            visible=visible,
            name=name,
            user_data=user_data,
        )

    @property
    def is_watertight(self) -> bool:
        """Whether this mesh is a closed watertight 2-manifold volume."""
        if self._mesh_sdf is not None:
            return self._mesh_sdf.is_watertight
        if len(self._faces) > 0 and len(self._vertices) > 0:
            self._mesh_sdf = TriangleMeshSDF(
                self._vertices,
                self._faces,
                is_watertight=self._is_watertight_override,
            )
            return self._mesh_sdf.is_watertight
        return False

    def _numerical_signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate exact Signed Distance Field in local coordinates using TriangleMeshSDF.
        """
        if len(self._faces) == 0 or len(self._vertices) == 0:
            pts = np.asarray(point, dtype=np.float32)
            if pts.ndim > 1:
                return np.full(len(pts), float("inf"), dtype=np.float32)
            return float("inf")

        if self._mesh_sdf is None:
            self._mesh_sdf = TriangleMeshSDF(
                self._vertices,
                self._faces,
                is_watertight=self._is_watertight_override,
            )
        return self._mesh_sdf.evaluate(point)

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate exact Signed Distance Field in local coordinates.
        Computes minimum Euclidean distance to all triangle faces.
        If watertight and the query point is inside, returns negative distance.
        Otherwise returns positive distance.
        """
        return self._numerical_signed_distance_local(point)


class SceneFileModel(FileGroupModel):
    """
    Parametric CAD object or group of objects dynamically loaded from a Python scene file (.py).
    
    Loads standalone BaseScene subclasses, create_scene() factories, or 'model' / 'objects'
    module attributes from disk.
    
    If the Python scene contains multiple objects (or an ObjectGroup), they are loaded as
    children of this group. If it contains a single object, it is wrapped with parent transform
    inheritance, enabling full positioning, rotation, scale, and SDF operations.
    """

    def __init__(
        self,
        file_path: Union[str, Path],
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        scene_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        p = _resolve_file_path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"Python scene file not found: {p}")

        self._file_path = p
        self.scene_instance: Optional[Any] = None
        self.inner_model: Optional[Any] = None

        # Load Python module dynamically
        mod_name = f"loaded_scene_{p.stem}_{abs(hash(str(p))) % 100000}"
        spec = importlib.util.spec_from_file_location(mod_name, str(p))
        if not spec or not spec.loader:
            raise ImportError(f"Cannot load spec for scene script: {p}")

        mod = importlib.util.module_from_spec(spec)
        parent_dir = str(p.parent)
        added_to_path = False
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
            added_to_path = True
        try:
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        finally:
            if added_to_path:
                try:
                    sys.path.remove(parent_dir)
                except ValueError:
                    pass

        # Extract scene or model entity
        model_obj, scene_inst = self._extract_model_from_module(mod, p.stem, scene_params=scene_params)
        self.scene_instance = scene_inst
        self.inner_model = model_obj

        # Extract children
        children: List[MeshObject] = []
        if isinstance(model_obj, ObjectGroup):
            children = list(model_obj.children)
        elif isinstance(model_obj, (list, tuple)):
            children = [obj for obj in model_obj if isinstance(obj, MeshObject)]
        elif isinstance(model_obj, MeshObject):
            children = [model_obj]

        super().__init__(
            file_path=p,
            objects=children,
            name=name or (getattr(model_obj, "name", None) or p.stem),
            position=position,
            rotation=rotation,
            scale=scale,
            color=color,
            visible=visible,
            user_data=user_data,
        )

    @classmethod
    def _extract_model_from_module(
        cls,
        mod: Any,
        fallback_name: str,
        scene_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Optional[Any]]:
        """Extract MeshObject / ObjectGroup and optional BaseScene instance from loaded module."""
        # 1. BaseScene subclass
        scene_cls = None
        if hasattr(mod, "Scene") and inspect.isclass(mod.Scene):
            scene_cls = mod.Scene
        else:
            for attr_name in dir(mod):
                attr = getattr(mod, attr_name)
                if inspect.isclass(attr) and hasattr(attr, "get_model") and attr.__name__ not in ("BaseScene", "ErrorScene", "EmptyScene", "ModelWrapperScene"):
                    scene_cls = attr
                    break

        if scene_cls is not None:
            scene_inst = scene_cls()
            if scene_params and hasattr(scene_inst, "set_param"):
                for k, v in scene_params.items():
                    scene_inst.set_param(k, v, trigger_callback=False)
            model = scene_inst.construct_model() if hasattr(scene_inst, "construct_model") else scene_inst.get_model()
            return model, scene_inst

        # 2. create_scene() callable
        if hasattr(mod, "create_scene") and callable(mod.create_scene):
            res = mod.create_scene()
            if hasattr(res, "get_model"):
                if scene_params and hasattr(res, "set_param"):
                    for k, v in scene_params.items():
                        res.set_param(k, v, trigger_callback=False)
                return res.get_model(), res
            return res, None

        # 3. Direct 'model' object
        if hasattr(mod, "model"):
            return getattr(mod, "model"), None

        # 4. Direct 'objects' / 'models' list
        if hasattr(mod, "objects") and isinstance(mod.objects, (list, tuple)):
            return mod.objects, None
        if hasattr(mod, "models") and isinstance(mod.models, (list, tuple)):
            return mod.models, None

        raise ValueError(
            f"Python scene module '{fallback_name}' does not define Scene, create_scene(), 'model', or 'objects'."
        )


# Convenience aliases
FileObject = FileModel
MeshFileObject = MeshFileModel
SceneModel = SceneFileModel
SceneObject = SceneFileModel
FileGroup = FileGroupModel

__all__ = [
    "FileModel",
    "MeshFileModel",
    "SceneFileModel",
    "FileGroupModel",
    "FileObject",
    "MeshFileObject",
    "SceneModel",
    "SceneObject",
    "FileGroup",
]
