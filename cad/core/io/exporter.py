"""
Multi-Format CAD Export Engine.
Supports exporting 3D CAD solids and assemblies to STL, OBJ, PLY, GLB/GLTF,
and 2D sketches / cross sections to DXF.
"""

from __future__ import annotations
import io
import os
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Sequence, Callable
import numpy as np
import trimesh

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.part import CADPart
from ..modeling.sketch import Sketch2D
from .formats import get_supported_extensions


def _write_exported_data(path: Path, data: Any) -> Path:
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    elif isinstance(data, (bytes, bytearray)):
        path.write_bytes(bytes(data))
    else:
        with open(path, "wb") as f:
            f.write(data.read() if hasattr(data, "read") else bytes(data))
    return path


def _to_bytes_payload(res: Any) -> bytes:
    if isinstance(res, str):
        return res.encode("utf-8")
    if isinstance(res, (bytes, bytearray)):
        return bytes(res)
    if hasattr(res, "getvalue"):
        return res.getvalue()
    if hasattr(res, "read"):
        return res.read()
    return bytes(res)


class CADExporter:
    """
    Universal CAD File Exporter for 3D models and 2D sketches.
    Supported formats are driven by cad.core.io.formats.SUPPORTED_FORMATS.
    """

    SUPPORTED_3D_FORMATS = get_supported_extensions(
        available_only=False, can_export=True, categories=("3d", "brep"), include_dot=False
    )
    SUPPORTED_2D_FORMATS = get_supported_extensions(
        available_only=False, can_export=True, categories=("2d",), include_dot=False
    )

    @classmethod
    def supported_formats(cls) -> List[str]:
        """Return list of all supported export formats."""
        return cls.SUPPORTED_3D_FORMATS + cls.SUPPORTED_2D_FORMATS

    @classmethod
    def _export_blend(cls, model: Any, path: Path, **kwargs: Any) -> Path:
        from .blender import export_blend
        return export_blend(model, path, **kwargs)

    @classmethod
    def _export_blend_bytes(cls, model: Any, **kwargs: Any) -> bytes:
        from .blender import export_blend_to_bytes
        return export_blend_to_bytes(model, **kwargs)

    @classmethod
    def _export_3mf(cls, model: Any, path: Path, **kwargs: Any) -> Path:
        from .manufacturing_format import export_manufacturing_format
        return export_manufacturing_format(model, path, **kwargs)

    @classmethod
    def _export_3mf_bytes(cls, model: Any, **kwargs: Any) -> bytes:
        from .manufacturing_format import export_manufacturing_format_to_bytes
        return export_manufacturing_format_to_bytes(model, **kwargs)

    @classmethod
    def _export_fbx(cls, model: Any, path: Path, ascii_default: bool = False, **kwargs: Any) -> Path:
        from .fbx import export_fbx
        if ascii_default and "ascii" not in kwargs:
            kwargs["ascii"] = True
        return export_fbx(model, path, **kwargs)

    @classmethod
    def _export_fbx_bytes(cls, model: Any, ascii_default: bool = False, **kwargs: Any) -> bytes:
        from .fbx import export_fbx_to_bytes
        if ascii_default and "ascii" not in kwargs:
            kwargs["ascii"] = True
        return export_fbx_to_bytes(model, **kwargs)

    @classmethod
    def _export_step(cls, model: Any, path: Path, **kwargs: Any) -> Path:
        from .brep.step import export_step
        return export_step(model, path, **kwargs)

    @classmethod
    def _export_step_bytes(cls, model: Any, **kwargs: Any) -> bytes:
        from .brep.step import export_step_to_bytes
        return export_step_to_bytes(model, **kwargs)

    @classmethod
    def _export_iges(cls, model: Any, path: Path, **kwargs: Any) -> Path:
        from .brep.iges import export_iges
        return export_iges(model, path, **kwargs)

    @classmethod
    def _export_iges_bytes(cls, model: Any, **kwargs: Any) -> bytes:
        from .brep.iges import export_iges_to_bytes
        return export_iges_to_bytes(model, **kwargs)

    @classmethod
    def _export_brep(cls, model: Any, path: Path, **kwargs: Any) -> Path:
        from .brep.brep import export_brep
        return export_brep(model, path, **kwargs)

    @classmethod
    def _export_brep_bytes(cls, model: Any, **kwargs: Any) -> bytes:
        from .brep.brep import export_brep_to_bytes
        return export_brep_to_bytes(model, **kwargs)

    @classmethod
    def _export_2d_file(cls, model: Any, path: Path, fmt: str, **kwargs: Any) -> Path:
        return _write_exported_data(path, cls._export_2d(model, fmt=fmt, **kwargs))

    @classmethod
    def _export_2d_bytes(cls, model: Any, fmt: str, **kwargs: Any) -> bytes:
        data = cls._export_2d(model, fmt=fmt, **kwargs)
        return data.encode("utf-8") if isinstance(data, str) else bytes(data)

    @classmethod
    def _export_trimesh(cls, model: Any, path: Path, fmt: str, **kwargs: Any) -> Path:
        tm = cls._apply_export_cleanup(cls._to_trimesh(model), **kwargs)
        file_type = "stl_ascii" if (fmt in ("stl", "stl_ascii", "stla") and (kwargs.get("ascii", False) or fmt in ("stl_ascii", "stla"))) else fmt
        return _write_exported_data(path, tm.export(file_type=file_type))

    @classmethod
    def _export_trimesh_bytes(cls, model: Any, fmt: str, **kwargs: Any) -> bytes:
        tm = cls._apply_export_cleanup(cls._to_trimesh(model), **kwargs)
        file_type = "stl_ascii" if (fmt in ("stl", "stl_ascii", "stla") and (kwargs.get("ascii", False) or fmt in ("stl_ascii", "stla"))) else fmt
        return _to_bytes_payload(tm.export(file_type=file_type))

    _EXPORT_HANDLERS: Dict[str, Callable[..., Path]] = {}
    _EXPORT_BYTES_HANDLERS: Dict[str, Callable[..., bytes]] = {}

    @classmethod
    def export(
        cls,
        model: Union[MeshObject, Sketch2D, trimesh.Trimesh],
        file_path: Union[str, Path],
        file_format: Optional[str] = None,
        **kwargs: Any,
    ) -> Path:
        """
        Export a 3D CAD model or 2D sketch to disk.

        Args:
            model: MeshObject, CADPart, ObjectGroup, Sketch2D, or trimesh.Trimesh.
            file_path: Target output file path.
            file_format: Optional format string override (e.g. 'stl', 'obj', 'glb', '3mf', 'step', 'dxf', 'blend').
            **kwargs: Format-specific export options (e.g. ascii=True for ASCII STL).

        Returns:
            Path to the successfully exported file.
        """
        path = Path(file_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)

        fmt = file_format.lower().strip().lstrip(".") if file_format else path.suffix.lower().lstrip(".")
        if not fmt:
            fmt = "stl"

        if isinstance(model, Sketch2D) and fmt not in ("dxf", "svg"):
            return cls._export_2d_file(model, path, fmt=fmt, **kwargs)

        handler = cls._EXPORT_HANDLERS.get(fmt)
        if handler is not None:
            return handler(model, path, **kwargs)
        return cls._export_trimesh(model, path, fmt=fmt, **kwargs)

    @classmethod
    def export_to_bytes(
        cls,
        model: Union[MeshObject, Sketch2D, trimesh.Trimesh],
        file_format: str,
        **kwargs: Any,
    ) -> bytes:
        """Export model directly to in-memory bytes."""
        fmt = file_format.lower().strip().lstrip(".")
        if isinstance(model, Sketch2D) and fmt not in ("dxf", "svg"):
            return cls._export_2d_bytes(model, fmt=fmt, **kwargs)

        handler = cls._EXPORT_BYTES_HANDLERS.get(fmt)
        if handler is not None:
            return handler(model, **kwargs)
        return cls._export_trimesh_bytes(model, fmt=fmt, **kwargs)

    @classmethod
    def _apply_export_cleanup(cls, tm: trimesh.Trimesh, **kwargs: Any) -> trimesh.Trimesh:
        """
        Optionally prune small disconnected sliver shells and unpinch duplicate-coordinate
        vertices before writing 3D mesh formats (especially binary STL).

        Supported kwargs:
            cleanup (bool): Shorthand enabling both prune_slivers=True and unpinch=True.
            prune_slivers (bool): Decompose via manifold3d and drop shells below min_volume/min_ratio.
            unpinch (bool): Separate duplicate-coordinate vertices so STL export stays 2-manifold.
            min_volume (float): Minimum shell volume in mm³ (default: 1.0).
            min_ratio (float): Minimum relative shell volume ratio (default: 0.001).
            unpinch_offset (float): Maximum displacement in mm for pinched vertices (default: 2e-3).
            unpinch_tol (float): Quantization tolerance in mm for duplicate coordinates (default: 1e-5).
        """
        do_cleanup = bool(kwargs.get("cleanup", False))
        do_prune = bool(do_cleanup or kwargs.get("prune_slivers", False))
        do_unpinch = bool(do_cleanup or kwargs.get("unpinch", False))

        if (not do_prune and not do_unpinch) or len(tm.vertices) == 0 or len(tm.faces) == 0:
            return tm

        verts = np.asarray(tm.vertices, dtype=np.float32)
        faces = np.asarray(tm.faces, dtype=np.int32)

        if do_prune:
            from ..modeling.features import remove_floating_slivers
            tmp_part = CADPart(name="ExportCleanup", vertices=verts, faces=faces)
            cleaned_part = remove_floating_slivers(
                tmp_part,
                min_volume=float(kwargs.get("min_volume", 1.0)),
                min_ratio=float(kwargs.get("min_ratio", 0.001)),
            )
            if len(cleaned_part.vertices) > 0 and len(cleaned_part.faces) > 0:
                verts = np.asarray(cleaned_part.vertices, dtype=np.float32)
                faces = np.asarray(cleaned_part.faces, dtype=np.int32)

        if do_unpinch:
            from ..modeling.features import unpinch_duplicate_vertices
            verts, _ = unpinch_duplicate_vertices(
                verts,
                faces,
                tol=float(kwargs.get("unpinch_tol", 1e-5)),
                offset=float(kwargs.get("unpinch_offset", 2e-3)),
            )

        out_tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        return out_tm

    @classmethod
    def _to_trimesh(
        cls,
        model: Union[MeshObject, trimesh.Trimesh],
        parent_transform: Optional[np.ndarray] = None,
    ) -> trimesh.Trimesh:
        """Convert any MeshObject, CADPart, or ObjectGroup into a merged Trimesh."""
        if isinstance(model, trimesh.Trimesh):
            return model

        if isinstance(model, ObjectGroup) or (hasattr(model, "children") and len(getattr(model, "children", [])) > 0):
            # If model is an SDFGroup or has a synthesized merged mesh cached, use its own mesh directly
            if hasattr(model, "_op") or (hasattr(model, "_mesh_cached") and getattr(model, "_vertices", None) is not None and len(model._vertices) > 0):
                verts = model.get_vertices(parent_transform)
                faces = model.get_faces()
                if len(verts) > 0 and len(faces) > 0:
                    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                    if hasattr(model, "color") and model.color is not None:
                        tm.visual.vertex_colors = model.color
                    return tm

            # Merge all meshes from container group recursively passing compound parent transform
            child_M = model.get_child_transform(parent_transform) if hasattr(model, "get_child_transform") else parent_transform
            meshes = []
            for child in model.children:
                if child is None:
                    continue
                child_tm = cls._to_trimesh(child, parent_transform=child_M)
                if len(child_tm.faces) > 0:
                    meshes.append(child_tm)
            if meshes:
                return trimesh.util.concatenate(meshes)
            return trimesh.Trimesh()

        verts = model.get_vertices(parent_transform)
        faces = model.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            return trimesh.Trimesh()

        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        if hasattr(model, "color") and model.color is not None:
            tm.visual.vertex_colors = model.color
        return tm

    @classmethod
    def _to_trimesh_leaves(
        cls,
        model: Union[MeshObject, trimesh.Trimesh],
        parent_transform: Optional[np.ndarray] = None,
    ) -> List[trimesh.Trimesh]:
        """Convert any MeshObject, CADPart, or Assembly/ObjectGroup into a list of leaf Trimesh objects."""
        if isinstance(model, trimesh.Trimesh):
            return [model]

        if hasattr(model, "to_mesh") and not hasattr(model, "get_vertices"):
            try:
                m = model.to_mesh()
                return [trimesh.Trimesh(vertices=m.vert_properties[:, :3], faces=m.tri_verts, process=False)]
            except Exception:
                pass

        if (isinstance(model, ObjectGroup) or hasattr(model, "children")) and not hasattr(model, "_op"):
            children = getattr(model, "children", [])
            if children:
                child_M = model.get_child_transform(parent_transform) if hasattr(model, "get_child_transform") else parent_transform
                meshes: List[trimesh.Trimesh] = []
                for child in children:
                    if child is not None:
                        meshes.extend(cls._to_trimesh_leaves(child, parent_transform=child_M))
                if meshes:
                    return meshes

        verts = model.get_vertices(parent_transform)
        faces = model.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            return []

        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        if hasattr(model, "color") and model.color is not None:
            tm.visual.vertex_colors = model.color
        return [tm]

    @classmethod
    def _export_2d(
        cls,
        model: Union[MeshObject, Sketch2D, trimesh.Trimesh],
        fmt: str = "dxf",
        slice_z: float = 0.0,
        **kwargs: Any,
    ) -> Union[str, bytes]:
        """Export 2D representation to DXF or SVG."""
        if isinstance(model, Sketch2D):
            poly = model.polygon
            path2d = trimesh.load_path(poly)
            return path2d.export(file_type=fmt)

        # If a 3D model was passed for DXF, slice it at Z plane
        tm = cls._to_trimesh(model)
        section = tm.section(plane_origin=[0, 0, slice_z], plane_normal=[0, 0, 1])
        if section is None:
            # Empty dummy path
            from shapely.geometry import Point
            p2d = trimesh.load_path(Point(0, 0).buffer(1.0))
            return p2d.export(file_type=fmt)
        
        if hasattr(section, "to_2D"):
            res = section.to_2D()
            slice_2d = res[0] if isinstance(res, tuple) else res
        elif hasattr(section, "to_planar"):
            slice_2d, _ = section.to_planar()
        else:
            slice_2d = section
        return slice_2d.export(file_type=fmt)


CADExporter._EXPORT_HANDLERS = {
    "blend": CADExporter._export_blend,
    "3mf": CADExporter._export_3mf,
    "manufacturing_format": CADExporter._export_3mf,
    "manufacturing": CADExporter._export_3mf,
    "fbx": lambda model, path, **kw: CADExporter._export_fbx(model, path, ascii_default=False, **kw),
    "fbx_ascii": lambda model, path, **kw: CADExporter._export_fbx(model, path, ascii_default=True, **kw),
    "step": CADExporter._export_step,
    "stp": CADExporter._export_step,
    "iges": CADExporter._export_iges,
    "igs": CADExporter._export_iges,
    "brep": CADExporter._export_brep,
    "brp": CADExporter._export_brep,
    "dxf": lambda model, path, **kw: CADExporter._export_2d_file(model, path, fmt="dxf", **kw),
    "svg": lambda model, path, **kw: CADExporter._export_2d_file(model, path, fmt="svg", **kw),
    "stl": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="stl", **kw),
    "stl_ascii": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="stl_ascii", **kw),
    "stla": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="stla", **kw),
    "obj": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="obj", **kw),
    "ply": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="ply", **kw),
    "glb": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="glb", **kw),
    "gltf": lambda model, path, **kw: CADExporter._export_trimesh(model, path, fmt="gltf", **kw),
}

CADExporter._EXPORT_BYTES_HANDLERS = {
    "blend": CADExporter._export_blend_bytes,
    "3mf": CADExporter._export_3mf_bytes,
    "manufacturing_format": CADExporter._export_3mf_bytes,
    "manufacturing": CADExporter._export_3mf_bytes,
    "fbx": lambda model, **kw: CADExporter._export_fbx_bytes(model, ascii_default=False, **kw),
    "fbx_ascii": lambda model, **kw: CADExporter._export_fbx_bytes(model, ascii_default=True, **kw),
    "step": CADExporter._export_step_bytes,
    "stp": CADExporter._export_step_bytes,
    "iges": CADExporter._export_iges_bytes,
    "igs": CADExporter._export_iges_bytes,
    "brep": CADExporter._export_brep_bytes,
    "brp": CADExporter._export_brep_bytes,
    "dxf": lambda model, **kw: CADExporter._export_2d_bytes(model, fmt="dxf", **kw),
    "svg": lambda model, **kw: CADExporter._export_2d_bytes(model, fmt="svg", **kw),
    "stl": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="stl", **kw),
    "stl_ascii": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="stl_ascii", **kw),
    "stla": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="stla", **kw),
    "obj": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="obj", **kw),
    "ply": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="ply", **kw),
    "glb": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="glb", **kw),
    "gltf": lambda model, **kw: CADExporter._export_trimesh_bytes(model, fmt="gltf", **kw),
}


__all__ = [
    "CADExporter",
]
