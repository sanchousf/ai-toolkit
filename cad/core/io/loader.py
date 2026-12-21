"""
Universal CAD Model Loader.
Supports loading .blend (Blender), .stl, .obj, .ply, .glb, .gltf files
into MeshObject or ObjectGroup representations.
"""

from __future__ import annotations
import os
import io
import tempfile
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Callable
import numpy as np
import trimesh

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.part import CADPart
from ..common.errors import CADDomainError
from ..common.color import normalize_color
from .formats import get_supported_extensions


def _trimesh_to_cad(
    tm_obj: Union[trimesh.Trimesh, trimesh.Scene],
    name: str = "Imported",
) -> Union[MeshObject, ObjectGroup]:
    """Convert a loaded trimesh.Trimesh or trimesh.Scene into a CAD MeshObject or ObjectGroup."""
    if isinstance(tm_obj, trimesh.Trimesh):
        verts = np.array(tm_obj.vertices, dtype=np.float32)
        faces = np.array(tm_obj.faces, dtype=np.int32)
        color = None
        if hasattr(tm_obj.visual, "main_color") and tm_obj.visual.main_color is not None:
            color = normalize_color(tm_obj.visual.main_color, default=None)
        return MeshObject(name=name, vertices=verts, faces=faces, color=color)

    elif isinstance(tm_obj, trimesh.Scene):
        children: List[MeshObject] = []
        for geom_name, geom in tm_obj.geometry.items():
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                try:
                    matrix, _ = tm_obj.graph.get(geom_name)
                    transformed_tm = geom.copy()
                    if matrix is not None:
                        transformed_tm.apply_transform(matrix)
                except Exception:
                    transformed_tm = geom
                part_name = f"{name}_{geom_name}"
                children.append(_trimesh_to_cad(transformed_tm, name=part_name))

        if not children:
            return MeshObject(name=name, vertices=np.empty((0, 3), dtype=np.float32), faces=np.empty((0, 3), dtype=np.int32))
        elif len(children) == 1:
            return children[0]
        else:
            return ObjectGroup(name=name, objects=children)

    raise ValueError(f"Unsupported geometry type for CAD conversion: {type(tm_obj)}")


class CADLoader:
    """
    Universal CAD File Loader.
    Supported formats are driven by cad.core.io.formats.SUPPORTED_FORMATS.
    """

    SUPPORTED_FORMATS = get_supported_extensions(
        available_only=False, can_import=True, include_dot=False
    )

    _LOAD_HANDLERS: Dict[str, Callable[..., MeshObject]] = {}
    _LOAD_BYTES_HANDLERS: Dict[str, Callable[..., MeshObject]] = {}

    @classmethod
    def supported_formats(cls) -> List[str]:
        """Return list of supported file formats for loading."""
        return list(cls.SUPPORTED_FORMATS)

    @classmethod
    def _load_trimesh(cls, path: Path, fmt: str, **kwargs: Any) -> MeshObject:
        try:
            loaded = trimesh.load(str(path), file_type=fmt)
            return _trimesh_to_cad(loaded, name=path.stem)
        except Exception as e:
            raise CADDomainError(
                code=401,
                title=f"{fmt.upper()} Import Failed",
                message=f"Failed to load CAD file '{path.name}': {e}",
            ) from e

    @classmethod
    def _load_trimesh_bytes(cls, data: bytes, fmt: str, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        with io.BytesIO(data) as bio:
            loaded = trimesh.load(bio, file_type=fmt)
            return _trimesh_to_cad(loaded, name=name)

    @classmethod
    def _load_step(cls, path: Path, **kwargs: Any) -> MeshObject:
        from .brep.step import load_step
        return load_step(path, **kwargs)

    @classmethod
    def _load_step_bytes(cls, data: bytes, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        from .brep.step import load_step_from_bytes
        return load_step_from_bytes(data, name=name, **kwargs)

    @classmethod
    def _load_iges(cls, path: Path, **kwargs: Any) -> MeshObject:
        from .brep.iges import load_iges
        return load_iges(path, **kwargs)

    @classmethod
    def _load_iges_bytes(cls, data: bytes, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        from .brep.iges import load_iges_from_bytes
        return load_iges_from_bytes(data, name=name, **kwargs)

    @classmethod
    def _load_brep(cls, path: Path, **kwargs: Any) -> MeshObject:
        from .brep.brep import load_brep
        return load_brep(path, **kwargs)

    @classmethod
    def _load_brep_bytes(cls, data: bytes, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        from .brep.brep import load_brep_from_bytes
        return load_brep_from_bytes(data, name=name, **kwargs)

    @classmethod
    def _load_blend_bytes(cls, data: bytes, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        from .blender import load_blend_from_bytes
        return load_blend_from_bytes(data, name=name, **kwargs)

    @classmethod
    def _load_3mf_bytes(cls, data: bytes, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        from .manufacturing_format import load_manufacturing_format_from_bytes
        return load_manufacturing_format_from_bytes(data, name=name, **kwargs)

    @classmethod
    def _load_fbx_bytes(cls, data: bytes, name: str = "imported_model", **kwargs: Any) -> MeshObject:
        from .fbx import load_fbx_from_bytes
        return load_fbx_from_bytes(data, name=name, **kwargs)

    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
        file_format: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """
        Load a 3D CAD, B-rep, 3MF, Blender, or Python scene file from disk.

        Args:
            file_path: Path to the target file.
            file_format: Optional format string override (e.g. 'blend', 'stl', 'obj', 'glb', '3mf', 'step', 'py').

        Returns:
            MeshObject (for single mesh) or ObjectGroup (for assemblies / multi-mesh scenes).
        """
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"CAD file not found: {p}")

        fmt = file_format.lower().strip().lstrip(".") if file_format else p.suffix.lower().lstrip(".")
        if not fmt:
            raise ValueError(f"Cannot determine file format for: {p}")

        handler = cls._LOAD_HANDLERS.get(fmt)
        if handler is not None:
            return handler(p, **kwargs)
        return cls._load_trimesh(p, fmt=fmt, **kwargs)

    @classmethod
    def load_blend(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """Convenience method to load a Blender (.blend) file directly."""
        from .blender import load_blend
        return load_blend(file_path, **kwargs)

    @classmethod
    def load_manufacturing_format(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """Convenience method to load a 3D Manufacturing Format (.3mf) file directly."""
        from .manufacturing_format import load_manufacturing_format
        return load_manufacturing_format(file_path, **kwargs)

    load_3mf = load_manufacturing_format

    @classmethod
    def load_fbx(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """Convenience method to load an Autodesk FBX (.fbx) file directly."""
        from .fbx import load_fbx
        return load_fbx(file_path, **kwargs)

    @classmethod
    def load_scene(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """Convenience method to load a Python CAD scene file (.py) directly."""
        from ..geometry.file_model import SceneFileModel
        return SceneFileModel(file_path, **kwargs)

    @classmethod
    def load_mesh(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """Convenience method to load any 3D mesh file directly with full triangle SDF support."""
        from ..geometry.file_model import MeshFileModel
        return MeshFileModel(file_path, **kwargs)

    @classmethod
    def load_from_bytes(
        cls,
        data: bytes,
        file_format: str,
        name: str = "imported_model",
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """Load a CAD model directly from file bytes in memory."""
        fmt = file_format.lower().strip().lstrip(".")
        handler = cls._LOAD_BYTES_HANDLERS.get(fmt)
        if handler is not None:
            return handler(data, name=name, **kwargs)
        return cls._load_trimesh_bytes(data, fmt=fmt, name=name, **kwargs)


CADLoader._LOAD_HANDLERS = {
    "blend": CADLoader.load_blend,
    "3mf": CADLoader.load_manufacturing_format,
    "manufacturing_format": CADLoader.load_manufacturing_format,
    "manufacturing": CADLoader.load_manufacturing_format,
    "fbx": CADLoader.load_fbx,
    "fbx_ascii": CADLoader.load_fbx,
    "step": CADLoader._load_step,
    "stp": CADLoader._load_step,
    "iges": CADLoader._load_iges,
    "igs": CADLoader._load_iges,
    "brep": CADLoader._load_brep,
    "brp": CADLoader._load_brep,
    "py": CADLoader.load_scene,
    "cadpkg": CADLoader.load_scene,
    "stl": lambda path, **kw: CADLoader._load_trimesh(path, fmt="stl", **kw),
    "obj": lambda path, **kw: CADLoader._load_trimesh(path, fmt="obj", **kw),
    "ply": lambda path, **kw: CADLoader._load_trimesh(path, fmt="ply", **kw),
    "glb": lambda path, **kw: CADLoader._load_trimesh(path, fmt="glb", **kw),
    "gltf": lambda path, **kw: CADLoader._load_trimesh(path, fmt="gltf", **kw),
}

CADLoader._LOAD_BYTES_HANDLERS = {
    "blend": CADLoader._load_blend_bytes,
    "3mf": CADLoader._load_3mf_bytes,
    "manufacturing_format": CADLoader._load_3mf_bytes,
    "manufacturing": CADLoader._load_3mf_bytes,
    "fbx": CADLoader._load_fbx_bytes,
    "fbx_ascii": CADLoader._load_fbx_bytes,
    "step": CADLoader._load_step_bytes,
    "stp": CADLoader._load_step_bytes,
    "iges": CADLoader._load_iges_bytes,
    "igs": CADLoader._load_iges_bytes,
    "brep": CADLoader._load_brep_bytes,
    "brp": CADLoader._load_brep_bytes,
    "stl": lambda data, name="imported_model", **kw: CADLoader._load_trimesh_bytes(data, fmt="stl", name=name, **kw),
    "obj": lambda data, name="imported_model", **kw: CADLoader._load_trimesh_bytes(data, fmt="obj", name=name, **kw),
    "ply": lambda data, name="imported_model", **kw: CADLoader._load_trimesh_bytes(data, fmt="ply", name=name, **kw),
    "glb": lambda data, name="imported_model", **kw: CADLoader._load_trimesh_bytes(data, fmt="glb", name=name, **kw),
    "gltf": lambda data, name="imported_model", **kw: CADLoader._load_trimesh_bytes(data, fmt="gltf", name=name, **kw),
}


__all__ = [
    "CADLoader",
    "_trimesh_to_cad",
]
