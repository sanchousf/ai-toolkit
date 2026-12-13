"""
High-level Python API and parsing helpers for headless CAD scene export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

from cad.core.analysis import find_optimal_print_orientation
from cad.core.common import CADExportError, CADSceneError
from cad.core.geometry import CSGOperation, MeshObject, ObjectGroup, OriginMode, SimplifierBackend
from cad.core.io import CADExporter
from cad.core.modeling import MeshSimplifier
from cad.core.sdf import SDFGroup, merge_to_sdf_group
from cad.scene import (
    BaseScene,
    discover_scenes,
    load_scene_from_code,
    load_scene_from_file,
    resolve_scene,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def parse_resolution(res_str: str) -> Tuple[int, int]:
    """Parse '1920x1080', '1920,1080', or '1920 1080' into (width, height)."""
    cleaned = res_str.lower().replace("x", " ").replace(",", " ").strip()
    parts = cleaned.split()
    if len(parts) >= 2:
        try:
            w = max(64, int(parts[0]))
            h = max(64, int(parts[1]))
            return w, h
        except ValueError:
            pass
    return 1920, 1080


def parse_floats(val_list: Optional[Sequence[str]]) -> Optional[List[float]]:
    """Parse a list of strings or comma-separated string into float list."""
    if not val_list:
        return None
    joined = " ".join(val_list).replace(",", " ")
    parts = joined.split()
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def parse_color(color_str: Optional[str]) -> Optional[Tuple[int, int, int, int]]:
    """Parse hex, named color, or RGB string into (R, G, B, A)."""
    if not color_str:
        return (26, 29, 36, 255)
    cs = color_str.strip().lower()
    if cs in ("transparent", "none"):
        return None
    if cs == "white":
        return (255, 255, 255, 255)
    if cs == "black":
        return (0, 0, 0, 255)
    if cs in ("dark", "slate"):
        return (26, 29, 36, 255)
    if cs in ("cad", "grey", "gray"):
        return (45, 52, 65, 255)
    if cs.startswith("#"):
        hex_c = cs.lstrip("#")
        if len(hex_c) == 6:
            r = int(hex_c[0:2], 16)
            g = int(hex_c[2:4], 16)
            b = int(hex_c[4:6], 16)
            return (r, g, b, 255)
        if len(hex_c) == 8:
            r = int(hex_c[0:2], 16)
            g = int(hex_c[2:4], 16)
            b = int(hex_c[4:6], 16)
            a = int(hex_c[6:8], 16)
            return (r, g, b, a)
    parts = cs.replace(",", " ").split()
    if len(parts) >= 3:
        try:
            r = int(parts[0])
            g = int(parts[1])
            b = int(parts[2])
            a = int(parts[3]) if len(parts) >= 4 else 255
            return (r, g, b, a)
        except ValueError:
            pass
    return (26, 29, 36, 255)


def save_scene(
    scene: Optional[Union[str, Path, BaseScene, MeshObject, ObjectGroup]] = None,
    output_path: Optional[Union[str, Path]] = None,
    *,
    code: Optional[str] = None,
    format: Optional[str] = None,
    file_format: Optional[str] = None,
    in_memory: bool = False,
    boolean_merge: Optional[bool] = None,
    sdf_merge: Optional[Union[str, CSGOperation]] = None,
    sdf_voxel_size: Optional[float] = None,
    sdf_res: Optional[Any] = None,
    sdf_k: float = 4.0,
    sdf_simplify: bool = True,
    sdf_backend: str = "auto",
    sdf_origin_mode: Optional[str] = None,
    sdf_chunk_size: Optional[int] = None,
    workers: Optional[int] = None,
    ascii_stl: bool = False,
    ascii: bool = False,
    cleanup: bool = False,
    unpinch: bool = False,
    prune_slivers: bool = False,
    min_volume: float = 1.0,
    unpinch_offset: float = 2e-3,
    auto_orient: bool = False,
    explode_ratio: Optional[float] = None,
    printer_bed: Optional[str] = None,
    config_dir: Optional[str] = None,
    config_file: Optional[str] = None,
    scenes_dir: Optional[Union[str, Path]] = None,
    solidify: bool = False,
    plug_indices: Optional[Sequence[int]] = None,
    cavity_min_vol: float = 50.0,
    cavity_axis: str = "Z",
    cavity_algorithm: str = "manifold",
    cavity_auto_cap: bool = False,
    cavity_max_coord: Optional[float] = None,
    cavity_min_coord: Optional[float] = None,
    cavity_step: float = 0.5,
    debug: bool = False,
    **kwargs: Any,
) -> Union[Path, bytes]:
    """
    Save or export a 3D CAD model/scene either to disk or to in-memory bytes.

    If `in_memory=True`, `output_path=None`, or `output_path="-"`, returns raw `bytes`
    without writing any file to disk.
    If `output_path` is specified (and not "-"), exports to file on disk and returns `Path`.
    """
    model = None
    scene_display_name = "Model"

    if code is not None:
        entry = load_scene_from_code(code, name="in_memory_scene")
        inst = entry.factory()
        model = inst.get_model()
        scene_display_name = entry.display_name
    elif isinstance(scene, (MeshObject, ObjectGroup)):
        model = scene
        scene_display_name = getattr(scene, "name", "MeshObject")
    elif isinstance(scene, BaseScene):
        model = scene.get_model()
        scene_display_name = getattr(scene, "name", type(scene).__name__)
    elif scene is not None and (
        isinstance(scene, Path)
        or (isinstance(scene, str) and (Path(scene).is_file() or scene.endswith(".py")))
    ):
        entry = load_scene_from_file(Path(scene).resolve())
        inst = entry.factory()
        model = inst.get_model()
        scene_display_name = entry.display_name
    else:
        from cad.core.config import resolve_scene_and_dir

        s_dir, default_sc = resolve_scene_and_dir(
            scenes_dir=scenes_dir,
            scene=str(scene) if scene else None,
            config_dir=config_dir,
            config_file=config_file,
            default_dir=WORKSPACE_ROOT,
        )
        scene_entries = discover_scenes(
            directories=[s_dir] if s_dir.is_dir() else [],
        )
        query = str(scene) if scene else default_sc
        scene_display_name, entry = resolve_scene(scene_entries, query)
        inst = entry.factory()
        model = inst.get_model()

    if model is None:
        raise CADSceneError(
            code=102,
            title="Empty Scene Model",
            message=f"Scene '{scene_display_name}' returned None from get_model().",
        )

    if explode_ratio is not None and hasattr(model, "set_exploded_ratio"):
        model.set_exploded_ratio(float(explode_ratio))

    if auto_orient:
        from cad.core.config import get_printer_bed

        bed = get_printer_bed(printer_bed, config_dir=config_dir, config_file=config_file)
        _, model, _ = find_optimal_print_orientation(model, bed_spec=bed)

    if boolean_merge:
        from cad.core.modeling.features import exact_mesh_merge

        model = exact_mesh_merge(model, name=f"{model.name}_Merged")
    elif sdf_merge is not None:
        op = CSGOperation.from_value(sdf_merge)
        explicit_res = None
        voxel_sz = sdf_voxel_size if sdf_voxel_size is not None else 0.5
        if sdf_res:
            res_str = str(sdf_res).lower().replace("mm", "").strip()
            if "x" in res_str:
                parts = res_str.split("x")
                try:
                    explicit_res = (int(parts[0]), int(parts[1]), int(parts[2]))
                except ValueError:
                    explicit_res = None
            else:
                try:
                    val_num = float(res_str)
                    if val_num.is_integer() and val_num >= 6:
                        explicit_res = int(val_num)
                    else:
                        voxel_sz = val_num
                except ValueError:
                    pass

        orig_m = (
            OriginMode.from_value(sdf_origin_mode)
            if sdf_origin_mode
            else getattr(model, "origin_mode", OriginMode.GROUND)
        )
        backend = SimplifierBackend.from_value(sdf_backend)
        simplifier = MeshSimplifier(backend=backend) if sdf_simplify else None

        model = merge_to_sdf_group(
            model=model,
            op=op,
            voxel_size=voxel_sz,
            resolution=explicit_res,
            k=sdf_k,
            simplify=sdf_simplify,
            simplifier=simplifier,
            origin_mode=orig_m,
            chunk_size=sdf_chunk_size,
            workers=workers,
            name=f"{model.name}_SDF_Merged",
            verbose=debug,
        )

    if solidify:
        from cad.core.analysis.topology import detect_hollow_spaces

        cav_infos = detect_hollow_spaces(
            model,
            axis=cavity_axis,
            step=cavity_step,
            min_volume=cavity_min_vol,
            min_coord=cavity_min_coord,
            max_coord=cavity_max_coord,
            algorithm=cavity_algorithm,
            auto_cap=cavity_auto_cap,
        )
        if plug_indices is not None and len(plug_indices) > 0:
            sel_set = set(plug_indices)
            cav_infos = [c for c in cav_infos if c.index in sel_set]
        if cav_infos:
            plug_parts = [c.part for c in cav_infos]
            model = SDFGroup(
                objects=[model] + plug_parts,
                op=CSGOperation.UNION,
                name=f"{getattr(model, 'name', 'Model')}_Solidified",
            )

    fmt = (
        format
        or file_format
        or (Path(output_path).suffix.lower().lstrip(".") if output_path and str(output_path) != "-" else "stl")
    ).lower().strip().lstrip(".")
    if not fmt:
        fmt = "stl"

    save_in_memory = in_memory or output_path is None or str(output_path) == "-"
    is_ascii = bool(ascii_stl or ascii or kwargs.get("ascii", False))
    export_kwargs = dict(kwargs)
    export_kwargs.setdefault("cleanup", cleanup)
    export_kwargs.setdefault("unpinch", unpinch)
    export_kwargs.setdefault("prune_slivers", prune_slivers)
    export_kwargs.setdefault("min_volume", min_volume)
    export_kwargs.setdefault("unpinch_offset", unpinch_offset)
    if save_in_memory:
        return CADExporter.export_to_bytes(model, file_format=fmt, ascii=is_ascii, **export_kwargs)
    out_p = Path(output_path).resolve()
    CADExporter.export(model, out_p, file_format=fmt, ascii=is_ascii, **export_kwargs)
    return out_p


def save_to_memory(
    scene: Optional[Union[str, Path, BaseScene, MeshObject, ObjectGroup]] = None,
    *,
    code: Optional[str] = None,
    format: str = "stl",
    file_format: Optional[str] = None,
    boolean_merge: Optional[bool] = None,
    sdf_merge: Optional[Union[str, CSGOperation]] = None,
    sdf_voxel_size: Optional[float] = None,
    sdf_res: Optional[Any] = None,
    sdf_k: float = 4.0,
    sdf_simplify: bool = True,
    sdf_backend: str = "auto",
    sdf_origin_mode: Optional[str] = None,
    sdf_chunk_size: Optional[int] = None,
    workers: Optional[int] = None,
    ascii_stl: bool = False,
    ascii: bool = False,
    cleanup: bool = False,
    unpinch: bool = False,
    prune_slivers: bool = False,
    min_volume: float = 1.0,
    unpinch_offset: float = 2e-3,
    auto_orient: bool = False,
    explode_ratio: Optional[float] = None,
    printer_bed: Optional[str] = None,
    config_dir: Optional[str] = None,
    config_file: Optional[str] = None,
    scenes_dir: Optional[Union[str, Path]] = None,
    solidify: bool = False,
    plug_indices: Optional[Sequence[int]] = None,
    cavity_min_vol: float = 50.0,
    cavity_axis: str = "Z",
    cavity_algorithm: str = "manifold",
    cavity_auto_cap: bool = False,
    cavity_max_coord: Optional[float] = None,
    cavity_min_coord: Optional[float] = None,
    cavity_step: float = 0.5,
    debug: bool = False,
    **kwargs: Any,
) -> bytes:
    """Save 3D CAD model or scene in memory and return serialized data bytes without writing to disk."""
    res = save_scene(
        scene=scene,
        output_path=None,
        code=code,
        format=format or file_format or "stl",
        in_memory=True,
        boolean_merge=boolean_merge,
        sdf_merge=sdf_merge,
        sdf_voxel_size=sdf_voxel_size,
        sdf_res=sdf_res,
        sdf_k=sdf_k,
        sdf_simplify=sdf_simplify,
        sdf_backend=sdf_backend,
        sdf_origin_mode=sdf_origin_mode,
        sdf_chunk_size=sdf_chunk_size,
        workers=workers,
        ascii_stl=bool(ascii_stl or ascii or kwargs.get("ascii", False)),
        cleanup=cleanup,
        unpinch=unpinch,
        prune_slivers=prune_slivers,
        min_volume=min_volume,
        unpinch_offset=unpinch_offset,
        auto_orient=auto_orient,
        explode_ratio=explode_ratio,
        printer_bed=printer_bed,
        config_dir=config_dir,
        config_file=config_file,
        scenes_dir=scenes_dir,
        solidify=solidify,
        plug_indices=plug_indices,
        cavity_min_vol=cavity_min_vol,
        cavity_axis=cavity_axis,
        cavity_algorithm=cavity_algorithm,
        cavity_auto_cap=cavity_auto_cap,
        cavity_max_coord=cavity_max_coord,
        cavity_min_coord=cavity_min_coord,
        cavity_step=cavity_step,
        debug=debug,
        **kwargs,
    )
    if isinstance(res, bytes):
        return res
    raise CADExportError(code=502, title="In-Memory Export Error", message=f"Expected bytes, got {type(res)}")
