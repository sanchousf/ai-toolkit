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
from typing import Union, Optional, List, Dict, Any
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
    Supported formats: BLEND, STL, OBJ, PLY, GLB, GLTF, 3MF, FBX.
    """

    SUPPORTED_FORMATS = get_supported_extensions(
        available_only=False, can_import=True, include_dot=False
    )

    @classmethod
    def supported_formats(cls) -> List[str]:
        """Return list of supported file formats for loading."""
        return list(cls.SUPPORTED_FORMATS)

    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
        file_format: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]:
        """
        Load a 3D CAD, 3MF, Blender, or Python scene file from disk.
        
        Args:
            file_path: Path to the target file.
            file_format: Optional format string override (e.g. 'blend', 'stl', 'obj', 'glb', '3mf', 'py').
            
        Returns:
            MeshObject (for single mesh) or ObjectGroup (for assemblies / multi-mesh scenes).
        """
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"CAD file not found: {p}")

        fmt = file_format.lower().strip().lstrip(".") if file_format else p.suffix.lower().lstrip(".")
        if not fmt:
            raise ValueError(f"Cannot determine file format for: {p}")

        # 1. Blender .blend format
        if fmt == "blend":
            from .blender import load_blend
            return load_blend(p, **kwargs)

        # 2. 3D Manufacturing Format (.3mf)
        if fmt in ("3mf", "manufacturing_format", "manufacturing"):
            from .manufacturing_format import load_manufacturing_format
            return load_manufacturing_format(p, **kwargs)

        # 3. Autodesk FBX (.fbx)
        if fmt in ("fbx", "fbx_ascii"):
            from .fbx import load_fbx
            return load_fbx(p, **kwargs)

        # 4. OpenCascade B-rep formats (.step/.stp, .iges/.igs, .brep/.brp)
        if fmt in ("step", "stp"):
            from .brep.step import load_step
            return load_step(p, **kwargs)
        if fmt in ("iges", "igs"):
            from .brep.iges import load_iges
            return load_iges(p, **kwargs)
        if fmt in ("brep", "brp"):
            from .brep.brep import load_brep
            return load_brep(p, **kwargs)

        # 3. Python scene (.py) format
        if fmt == "py":
            from ..geometry.file_model import SceneFileModel
            return SceneFileModel(p, **kwargs)

        # 4. Standard mesh formats via trimesh
        try:
            loaded = trimesh.load(str(p), file_type=fmt)
            return _trimesh_to_cad(loaded, name=p.stem)
        except Exception as e:
            raise CADDomainError(
                code=401,
                title=f"{fmt.upper()} Import Failed",
                message=f"Failed to load CAD file '{p.name}': {e}",
            )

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
        if fmt == "blend":
            from .blender import load_blend_from_bytes
            return load_blend_from_bytes(data, name=name, **kwargs)

        if fmt in ("3mf", "manufacturing_format", "manufacturing"):
            from .manufacturing_format import load_manufacturing_format_from_bytes
            return load_manufacturing_format_from_bytes(data, name=name, **kwargs)

        if fmt in ("fbx", "fbx_ascii"):
            from .fbx import load_fbx_from_bytes
            return load_fbx_from_bytes(data, name=name, **kwargs)

        if fmt in ("step", "stp"):
            from .brep.step import load_step_from_bytes
            return load_step_from_bytes(data, name=name, **kwargs)
        if fmt in ("iges", "igs"):
            from .brep.iges import load_iges_from_bytes
            return load_iges_from_bytes(data, name=name, **kwargs)
        if fmt in ("brep", "brp"):
            from .brep.brep import load_brep_from_bytes
            return load_brep_from_bytes(data, name=name, **kwargs)

        # Standard formats
        with io.BytesIO(data) as bio:
            loaded = trimesh.load(bio, file_type=fmt)
            return _trimesh_to_cad(loaded, name=name)


__all__ = [
    "CADLoader",
    "_trimesh_to_cad",
]
