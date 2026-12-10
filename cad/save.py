"""
OfficePlan & CAD CLI Tool: Scene Exporter, Snapshot Previewer, and Viewer Launcher.

Command-line operations:
  * Select scene to start (--scene / -s / -f)
  * Export scene to CAD/STL (--export / -e / --output / -o)
  * Render high-resolution preview snapshots (--image / -i)
    - Auto camera fitting & rules:
      * If position & orientation not set -> top-down view exactly fitting bounding box
      * If orientation set & position not set -> orient and exactly fit bounding box
      * If position set & orientation not set -> look at middle of scene bounding box
  * Launch interactive 3D viewer (--view)
"""

from __future__ import annotations
import os
import sys
import json
import base64
import argparse
from pathlib import Path
from typing import Dict, Callable, Optional, Sequence, List, Tuple, Union, Any
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
parent_root = WORKSPACE_ROOT.parent
if str(parent_root) not in sys.path:
    sys.path.insert(0, str(parent_root))

from cad.scene import (
    BaseScene,
    SceneEntry,
    discover_scenes,
    resolve_scene,
    load_scene_from_file,
    load_scene_from_code,
)
from cad.core.geometry import (
    MeshObject,
    ObjectGroup,
    STLHelper,
    OriginMode,
    SimplifierBackend,
    CSGOperation,
)
from cad.core.modeling import MeshSimplifier
from cad.core.sdf import merge_to_sdf_group, SDFGroup
from cad.core.common import (
    ProgressManager,
    CADDomainError,
    CADSceneError,
    CADGeometryError,
    CADExportError,
    extract_location_from_exc,
)
from cad.core.rendering import (
    setup_camera_for_scene,
    render_scene_to_file,
    render_multiview_to_file,
    parse_orientation,
    compute_camera_fit,
)
from cad.core.io import CADExporter
from cad.core.analysis import analyze_printability, find_optimal_print_orientation, PrinterBedSpec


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
    if cs == "transparent" or cs == "none":
        return None
    if cs == "white":
        return (255, 255, 255, 255)
    if cs == "black":
        return (0, 0, 0, 255)
    if cs == "dark" or cs == "slate":
        return (26, 29, 36, 255)
    if cs == "cad" or cs == "grey" or cs == "gray":
        return (45, 52, 65, 255)
    if cs.startswith("#"):
        hex_c = cs.lstrip("#")
        if len(hex_c) == 6:
            r = int(hex_c[0:2], 16)
            g = int(hex_c[2:4], 16)
            b = int(hex_c[4:6], 16)
            return (r, g, b, 255)
        elif len(hex_c) == 8:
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


from cad.version import __version__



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
    elif scene is not None and (isinstance(scene, Path) or (isinstance(scene, str) and (Path(scene).is_file() or scene.endswith(".py")))):
        entry = load_scene_from_file(Path(scene).resolve())
        inst = entry.factory()
        model = inst.get_model()
        scene_display_name = entry.display_name
    else:
        from cad.core.config import resolve_scene_and_dir, load_workspace_config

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

    # Exploded view
    if explode_ratio is not None and hasattr(model, "set_exploded_ratio"):
        model.set_exploded_ratio(float(explode_ratio))

    # Auto orientation
    if auto_orient:
        from cad.core.config import get_printer_bed
        bed = get_printer_bed(printer_bed, config_dir=config_dir, config_file=config_file)
        _, model, _ = find_optimal_print_orientation(model, bed_spec=bed)

    # Boolean merge vs SDF merge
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

    # Determine format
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
    else:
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
    """
    Save 3D CAD model or scene in memory and return serialized data bytes without writing to disk.

    Returns:
        bytes: Raw binary/text bytes of the exported CAD model in the requested format.
    """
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


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cad-save",
        description="3D CAD Toolkit CLI: Scene Exporter, Snapshot Generator & Viewer Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  # Save to memory and return/stream bytes without writing to disk
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --format stl

  # Stream STL bytes directly to standard output
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o - > model.stl

  # Save in-memory model and return structured JSON with base64 data
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --json

  # Export scene file to STL using exact Manifold3D boolean merge
  cad-save -s assembly_demo -o output/model.stl --merge

  # Export directly from an in-memory Python script (zero files created on disk)
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o box.stl

  # Read in-memory scene from standard input
  cat my_script.py | cad-save --code - -o output/piped.stl

  # Export to GLB with smooth organic SDF blend
  cad-save -s organic_demo -o output/model.glb --sdf-merge smooth_union --sdf-k 2.0 --voxel-size 0.2

  # Generate preview snapshot image with print analysis
  cad-save -s my_scene -i preview.png --analyze-print

  # Detect and plug internal hollow cavities before exporting STL
  cad-save -s hornet_base -o output/solid_base.stl --solidify

  # Plug specific cavity indices (e.g. cavity 1 only)
  cad-save -s enclosure -o output/plugged.stl --solidify --plug-indices 1
"""
    )
    parser.add_argument(
        "-v", "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit."
    )

    # 1. Scene selection
    parser.add_argument(
        "-s", "-f", "--scene", "--scene-file",
        dest="scene",
        type=str,
        default=None,
        help="Scene name, stem, or direct file path (.py) to start or load."
    )
    parser.add_argument(
        "--code",
        type=str,
        default=None,
        help="In-memory Python scene code string, or '-' to read from standard input."
    )
    parser.add_argument(
        "-d", "--scenes-dir",
        type=str,
        default=None,
        help="Directory to scan for scene files (default: cad/scenes)."
    )
    parser.add_argument(
        "--primitive", "--primitives",
        nargs="+",
        default=None,
        help="Target primitive name(s) when loading test scene (e.g. 'Box', 'Sphere', or 'Box Sphere' to combine)."
    )
    parser.add_argument(
        "-l", "--list-scenes",
        action="store_true",
        help="List all discovered scenes and exit."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results, scene lists, and diagnostics in structured JSON format."
    )

    # 2. Universal CAD Model Export
    parser.add_argument(
        "-o", "-e", "--output", "--export",
        dest="export_path",
        type=str,
        default=None,
        help=(
            "Output file path to export scene model, or '-' to stream to stdout without writing to disk.\n"
            "Format is auto-detected from file extension (.stl, .obj, .glb, .gltf, .ply, .fbx, .3mf, .dxf, .svg).\n"
            "Aliases: -o, -e, --output, --export"
        )
    )
    parser.add_argument(
        "--memory", "--bytes", "--to-bytes",
        dest="in_memory",
        action="store_true",
        default=False,
        help="Save CAD model in memory and return/stream serialized bytes without writing to disk."
    )
    parser.add_argument(
        "--stdout",
        dest="stdout",
        action="store_true",
        default=False,
        help="Stream saved CAD model bytes to standard output without writing to disk (alias for -o -)."
    )
    parser.add_argument(
        "--ascii", "--ascii-stl",
        dest="ascii_stl",
        action="store_true",
        help="Export STL in ASCII format instead of default binary."
    )
    parser.add_argument(
        "--cleanup",
        dest="cleanup",
        action="store_true",
        default=False,
        help="Run post-boolean STL cleanup (prune small disconnected sliver shells and unpinch duplicate-coordinate vertices)."
    )
    parser.add_argument(
        "--unpinch",
        dest="unpinch",
        action="store_true",
        default=False,
        help="Separate pinched duplicate-coordinate vertices so binary STL export stays 2-manifold in slicers."
    )
    parser.add_argument(
        "--prune-slivers",
        dest="prune_slivers",
        action="store_true",
        default=False,
        help="Decompose connected shells and prune disconnected boolean slivers below --min-volume."
    )
    parser.add_argument(
        "--min-volume",
        dest="min_volume",
        type=float,
        default=1.0,
        help="Minimum shell volume in mm³ to keep when --cleanup or --prune-slivers is enabled (default: 1.0)."
    )
    parser.add_argument(
        "--unpinch-offset",
        dest="unpinch_offset",
        type=float,
        default=2e-3,
        help="Maximum inward displacement in mm when unpinching duplicate vertices (default: 0.002)."
    )
    parser.add_argument(
        "--format",
        type=str,
        default=None,
        help="Target format override for export (e.g. 'obj', 'ply', 'glb', 'stl', '3mf', 'fbx', 'dxf', 'blend')."
    )

    # 3. 3D Printability Analysis & Auto-Orientation
    parser.add_argument(
        "--analyze-print", "--print-check",
        action="store_true",
        help="Run comprehensive 3D printability analysis (watertight, overhang support volume, bed envelope)."
    )
    parser.add_argument(
        "--printer-bed",
        type=str,
        default=None,
        help="Target 3D printer bed preset or dimensions ('bambu', 'prusa', 'k1', 'k1_max', 'ender3', 'voron350', or '250x210x220'). Default: from config or bambu."
    )
    parser.add_argument(
        "--auto-orient",
        action="store_true",
        help="Optimize 3D print orientation to minimize support volume and maximize bed contact before export."
    )
    parser.add_argument(
        "--exploded", "--explode-ratio",
        dest="explode_ratio",
        type=float,
        default=None,
        help="Set assembly exploded view ratio between 0.0 (fully assembled) and 1.0 (fully exploded)."
    )

    # 3. Snapshot / Preview Image Export
    parser.add_argument(
        "-i", "-p", "--image", "--preview",
        dest="image_path",
        type=str,
        default=None,
        help=(
            "Save a preview snapshot of the scene to an image file.\n"
            "Supported formats (detected from extension):\n"
            "  * PNG  (.png)        - Lossless, full transparency (RGBA, default)\n"
            "  * JPEG (.jpg, .jpeg) - Compressed photo format (auto-composites background)\n"
            "  * WebP (.webp)       - Modern web format (lossy/lossless + alpha)\n"
            "  * TIFF (.tiff, .tif) - High-resolution print format\n"
            "  * BMP  (.bmp)        - Standard uncompressed bitmap"
        )
    )
    parser.add_argument(
        "--resolution", "--res",
        type=str,
        default="1920x1080",
        help="Image resolution as WxH (e.g. '1920x1080', '1280x720', '3840x2160'). Default: 1920x1080."
    )
    parser.add_argument(
        "-W", "--width",
        type=int,
        default=None,
        help="Image width in pixels (overrides --resolution width)."
    )
    parser.add_argument(
        "-H", "--height",
        type=int,
        default=None,
        help="Image height in pixels (overrides --resolution height)."
    )

    # Camera settings
    parser.add_argument(
        "--camera-position", "--cam-pos", "--position", "--eye",
        nargs="+",
        default=None,
        help=(
            "Camera position [X Y Z] in millimeters.\n"
            "* If not set: position is calculated automatically so the bounding box exactly fits the view."
        )
    )
    parser.add_argument(
        "--camera-orientation", "--orientation", "--cam-ori",
        nargs="+",
        default=None,
        help=(
            "Camera orientation preset or direction vector.\n"
            "* Presets: 'top', 'bottom', 'front', 'back', 'left', 'right', 'iso' / 'isometric'\n"
            "* Vector: 3 floats [DX DY DZ] look direction\n"
            "* Angles: 2 floats [YAW PITCH] in degrees\n"
            "* If neither position nor orientation is set: camera is oriented top-to-bottom and exactly fits view.\n"
            "* If position is set but orientation is not: camera looks at the middle of the bounding box."
        )
    )
    parser.add_argument(
        "--camera-target", "--target", "--look-at",
        nargs="+",
        default=None,
        help="Explicit camera target point [X Y Z] in millimeters."
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=55.0,
        help="Camera vertical field of view in degrees (default: 55.0)."
    )

    # Rendering options
    parser.add_argument(
        "--render-mode", "--mode",
        type=str,
        default="Shaded + Wireframe",
        choices=["Shaded + Wireframe", "Shaded", "Wireframe", "shaded+wireframe", "shaded", "wireframe"],
        help="Shading mode for preview snapshot (default: 'Shaded + Wireframe')."
    )
    parser.add_argument(
        "--background", "--bg",
        type=str,
        default="dark",
        help="Background color: 'dark', 'slate', 'white', 'transparent', '#RRGGBB', or 'R,G,B' (default: 'dark')."
    )
    parser.add_argument(
        "--supersample", "--ssaa",
        type=int,
        default=2,
        choices=[1, 2, 4],
        help="Supersampling anti-aliasing factor: 1 (fast), 2 (crisp, default), 4 (ultra-smooth)."
    )
    parser.add_argument(
        "--show-bbox",
        action="store_true",
        help="Draw 3D bounding box cage in preview image."
    )
    parser.add_argument(
        "--show-grid",
        action="store_true",
        help="Draw build plate ground grid in preview image."
    )
    parser.add_argument(
        "--show-axes",
        action="store_true",
        help="Draw RGB 3D coordinate axes in preview image."
    )
    parser.add_argument(
        "--show-bones",
        action="store_true",
        help="Draw skeletal Bone gizmos over the preview image."
    )
    parser.add_argument(
        "--xray-bones",
        action="store_true",
        help="Draw translucent mesh with X-ray Bone gizmos overlaid on top for rig verification."
    )
    parser.add_argument(
        "--bone-labels",
        action="store_true",
        help="Draw bone names next to joint pivots when rendering bone gizmos."
    )
    parser.add_argument(
        "--bone-axes",
        action="store_true",
        help="Draw local RGB hinge (+X Red), dorsal (+Y Green), and shaft (+Z Blue) axes on each bone."
    )
    parser.add_argument(
        "--rulers",
        "--grid-overlay",
        dest="show_rulers",
        action="store_true",
        help="Overlay world-space millimeter coordinate grid and labeled X/Y/Z edge rulers on preview images."
    )
    parser.add_argument(
        "--ruler-step",
        dest="ruler_step",
        type=float,
        default=None,
        help="Optional millimeter grid/ruler tick spacing (auto-chosen when omitted)."
    )
    parser.add_argument(
        "--views",
        type=str,
        default=None,
        help="Comma-separated camera views for a multi-view contact sheet (e.g. 'front,side,iso')."
    )
    parser.add_argument(
        "--focus",
        type=str,
        default=None,
        help="Optional object or bone name to frame tightly in the preview image."
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        help="Override a scene parameter before evaluation (repeatable, e.g. --param pose='Wave Hello')."
    )

    # 4. Interactive Viewer
    parser.add_argument(
        "--view", "--gui", "--start-viewer",
        dest="start_viewer",
        action="store_true",
        default=None,
        help="Launch the interactive Dear PyGui 3D viewer after operations."
    )
    parser.add_argument(
        "--no-view",
        dest="start_viewer",
        action="store_false",
        help="Do not launch the 3D viewer (default when saving STL or image)."
    )
    parser.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        default=True,
        help="Disable live terminal progress bar."
    )
    # 5. Exact Mesh Boolean & Scene Merging
    exact_group = parser.add_argument_group("Exact Mesh Boolean Merging (Manifold3D)")
    exact_group.add_argument(
        "-m", "--merge", "--boolean-merge", "--exact-merge",
        dest="boolean_merge",
        action="store_true",
        default=None,
        help=(
            "Perform exact 2-manifold CSG boolean union across all objects using Manifold3D.\n"
            "Unlike --sdf-merge, this does NOT voxelize or use Marching Cubes: geometry remains\n"
            "mathematically exact with 0 loss of precision, crisp planar/curved faces, and fast execution."
        )
    )

    # 6. SDF Group Merge & Remesh
    sdf_group = parser.add_argument_group("SDF Group Meshing & CSG Operations")
    sdf_group.add_argument(
        "--sdf-merge", "--merge-sdf", "--sdf-op", "--sdf-operation",
        dest="sdf_merge",
        nargs="?",
        const="union",
        default=None,
        help=(
            "Put all objects on the scene into an SDFGroup and merge them into one seamless mesh.\n"
            "Defaults to Boolean Union ('union'). Optionally specify CSG operation directly:\n"
            "  * union (default)       - Boolean Union (min distance)\n"
            "  * smooth_union          - Smooth polynomial blend union (blend radius k)\n"
            "  * difference            - Boolean Difference / Cut (first object minus subsequent)\n"
            "  * smooth_difference     - Smooth Difference / Cut with blend radius k\n"
            "  * intersection          - Boolean Intersection (max distance)\n"
            "  * smooth_intersection   - Smooth Intersection with blend radius k\n"
            "  * chamfer_union         - Chamfered union with 45-deg bevel (radius r)\n"
            "  * chamfer_difference    - Chamfered difference\n"
            "  * chamfer_intersection  - Chamfered intersection\n"
            "  * blend                 - Linear morph / interpolation\n"
            "  * xor                   - Symmetric difference"
        )
    )
    sdf_group.add_argument(
        "--sdf-voxel-size", "--voxel-size",
        dest="sdf_voxel_size",
        type=float,
        default=None,
        help="Voxel sampling step size in millimeters (e.g. 0.08, 0.2, 0.5, 1.0 mm). Default: from config or 0.5 mm."
    )
    sdf_group.add_argument(
        "--sdf-res", "--sdf-resolution",
        dest="sdf_res",
        type=str,
        default=None,
        help="Optional explicit grid resolution count (e.g. 48 or '48x48x48'). Overrides voxel-size if set."
    )
    sdf_group.add_argument(
        "--sdf-k", "--sdf-radius", "--sdf-smoothness",
        dest="sdf_k",
        type=float,
        default=4.0,
        help="Smooth blend radius (k) or chamfer radius (r) in millimeters. Default: 4.0 mm."
    )
    sdf_group.add_argument(
        "--sdf-simplify",
        dest="sdf_simplify",
        action="store_true",
        default=True,
        help="Enable post-meshing mesh decimation via MeshSimplifier (default: True)."
    )
    sdf_group.add_argument(
        "--no-sdf-simplify",
        dest="sdf_simplify",
        action="store_false",
        help="Disable post-meshing mesh decimation (keeps raw Marching Cubes triangles)."
    )
    sdf_group.add_argument(
        "--sdf-backend",
        dest="sdf_backend",
        type=str,
        default="auto",
        choices=["auto", "pyvista", "custom"],
        help="Simplifier backend after SDF meshing ('auto', 'pyvista', 'custom'). Default: 'auto'."
    )
    sdf_group.add_argument(
        "--sdf-origin-mode",
        dest="sdf_origin_mode",
        type=str,
        default=None,
        choices=["ground", "center"],
        help="Origin alignment for the merged SDF mesh: 'ground' (flush on Z=0) or 'center' (centered at 0,0,0).\n"
             "Default: inherits from active scene/model."
    )
    sdf_group.add_argument(
        "--sdf-chunk-size", "--chunk-size",
        dest="sdf_chunk_size",
        type=int,
        default=None,
        help="Chunk block size in cells (e.g. 64) for bounded memory meshing (default: auto above 2M voxels)."
    )
    sdf_group.add_argument(
        "--workers",
        dest="workers",
        type=int,
        default=None,
        help="Number of parallel worker threads for chunk meshing (default: auto CPU count up to 8)."
    )

    # 7. Cavity Detection & Solidify Plugging
    solidify_group = parser.add_argument_group("Cavity Detection & Solidify Plugging")
    solidify_group.add_argument(
        "--solidify", "--fill-cavity", "--plug-cavity",
        dest="solidify",
        action="store_true",
        default=False,
        help="Detect internal enclosed cavities/hollow spaces and plug them with boolean union before export.",
    )
    solidify_group.add_argument(
        "--plug-indices", "--plug-index",
        dest="plug_indices",
        type=str,
        default=None,
        help="Comma-separated list of 1-based cavity indices to plug (e.g. '1' or '1,3'). If omitted, all detected cavities are plugged.",
    )
    solidify_group.add_argument(
        "--cavity-min-vol",
        dest="cavity_min_vol",
        type=float,
        default=50.0,
        help="Minimum cavity volume in mm³ to detect/plug (default: 50.0 mm³).",
    )
    solidify_group.add_argument(
        "--cavity-axis",
        dest="cavity_axis",
        type=str,
        default="Z",
        choices=["X", "Y", "Z"],
        help="Slicing axis for layer-based cavity detection (default: 'Z').",
    )
    solidify_group.add_argument(
        "--cavity-algorithm", "--cavity-algo",
        dest="cavity_algorithm",
        type=str,
        default="manifold",
        choices=["manifold", "linear_slice", "step_slice"],
        help="Algorithm for cavity detection: 'manifold' (analytical B-Rep decomposition), "
             "'linear_slice' (smooth ruled lofts), or 'step_slice' (staircase extrusion). Default: 'manifold'.",
    )
    solidify_group.add_argument(
        "--auto-cap",
        dest="cavity_auto_cap",
        action="store_true",
        default=False,
        help="Automatically cap boundary openings at max-z/min-z with bounding cylinders in manifold cavity mode.",
    )
    solidify_group.add_argument(
        "--no-auto-cap",
        dest="cavity_auto_cap",
        action="store_false",
        help="Disable auto-capping of boundary openings (requires watertight enclosed voids or custom hole seals).",
    )
    solidify_group.add_argument(
        "--cavity-max-z", "--max-coord",
        dest="cavity_max_coord",
        type=float,
        default=None,
        help="Upper bound coordinate cutoff along cavity slicing axis (e.g. ceiling cutoff in mm).",
    )
    solidify_group.add_argument(
        "--cavity-min-z", "--min-coord",
        dest="cavity_min_coord",
        type=float,
        default=None,
        help="Lower bound coordinate cutoff along cavity slicing axis in mm.",
    )
    solidify_group.add_argument(
        "--cavity-step",
        dest="cavity_step",
        type=float,
        default=0.5,
        help="Layer slicing distance step in mm for slice-based cavity detection (default: 0.5 mm).",
    )

    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD workspace configuration (.cadrc, cad.config.json, pyproject.toml)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Direct path to configuration file (.cadrc, .json, .toml)."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable step-by-step diagnostic pipeline tracing and print full call stacks on errors."
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Alias for --debug."
    )

    return parser


def main(argv: Optional[List[str]] = None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Discover scenes using config fallback
    from cad.core.config import resolve_scene_and_dirs, get_printer_bed, load_workspace_config

    cfg = load_workspace_config(config_dir=args.config_dir, config_file=args.config)

    is_debug = bool(args.debug or args.trace)
    if is_debug:
        print(f"[DEBUG] CLI started: scene={args.scene}, file={args.scene_file}, scenes_dir={args.scenes_dir}")

    scenes_dirs, default_sc = resolve_scene_and_dirs(
        scenes_dir=args.scenes_dir,
        scene=args.scene,
        config_dir=args.config_dir,
        config_file=args.config,
        default_dir=WORKSPACE_ROOT,
    )
    scenes_dir = scenes_dirs[0]

    scene_val = getattr(args, "scene", None)
    explicit_files = []
    if scene_val and (Path(scene_val).is_file() or str(scene_val).endswith(".py")):
        explicit_files = [Path(scene_val).resolve()]
    elif getattr(args, "scene_file", None):
        explicit_files = [Path(args.scene_file).resolve()]

    # Backwards compatibility attributes
    if not hasattr(args, "scene_file"):
        args.scene_file = str(explicit_files[0]) if explicit_files else None
    if not hasattr(args, "stl_path"):
        args.stl_path = getattr(args, "export_path", None)
    if not hasattr(args, "sdf_op"):
        args.sdf_op = getattr(args, "sdf_merge", None)

    is_stdout_stream = bool(getattr(args, "stdout", False) or args.export_path == "-" or getattr(args, "stl_path", None) == "-")
    orig_stdout = sys.stdout
    if is_stdout_stream and not args.json:
        # Route informational prints to stderr to keep stdout pure for CAD data streams
        sys.stdout = sys.stderr

    scene_entries = discover_scenes(
        directories=[d for d in scenes_dirs if d.is_dir()],
        explicit_files=explicit_files,
    )
    if is_debug:
        dirs_display = ", ".join(str(d) for d in scenes_dirs)
        print(f"[DEBUG] Discovered {len(scene_entries)} scene(s) in {dirs_display}.")

    # Handle --list-scenes
    if args.list_scenes:
        if args.json:
            scene_list = [
                {
                    "key": e.key,
                    "name": e.display_name,
                    "stem": e.stem,
                    "file": str(e.file_path) if e.file_path else None
                }
                for e in scene_entries.values()
            ]
            print(json.dumps(scene_list, indent=2))
        else:
            dirs_display = ", ".join(str(d) for d in scenes_dirs)
            print(f"\nAvailable Scenes in {dirs_display}:")
            for name in scene_entries:
                print(f"  * {name}")
            print()
        sys.exit(0)

    # Resolve active scene
    if args.code:
        code_str = sys.stdin.read() if args.code == "-" else args.code
        try:
            entry = load_scene_from_code(code_str, name="in_memory_scene")
            scene_entries[entry.key] = entry
            scene_display_name = entry.display_name
        except Exception as e:
            loc = extract_location_from_exc(e)
            cad_err = CADSceneError(
                code=101,
                title="In-Memory Scene Compilation Failed",
                message=str(e),
                location=loc,
                original_exc=e,
            )
            if args.json:
                print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
            else:
                print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
            sys.exit(1)
    else:
        query = args.scene_file if args.scene_file else (args.scene or default_sc)
        try:
            scene_display_name, entry = resolve_scene(scene_entries, str(query) if query else None)
        except Exception as e:
            loc = extract_location_from_exc(e)
            cad_err = CADSceneError(
                code=100,
                title="Scene Resolution Failed",
                message=str(e),
                location=loc,
                hint="Check that the scene name is spelled correctly or that the .py file exists.",
                original_exc=e,
            )
            if args.json:
                print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
            else:
                print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
            sys.exit(1)

    target_printer_bed = get_printer_bed(args.printer_bed, config_dir=args.config_dir, config_file=args.config)
    if not args.json:
        print(f"[INFO] Active Scene: {scene_display_name}", flush=True)
        print(f"[INFO] [1/4] Instantiating scene and loading geometry...", flush=True)

    if is_debug:
        print(f"[DEBUG] Instantiating scene '{scene_display_name}' via {entry.factory}...", flush=True)
    try:
        scene = entry.factory()
    except Exception as e:
        loc = extract_location_from_exc(e)
        cad_err = CADSceneError(
            code=101,
            title="Scene Instantiation Failed",
            message=f"Failed to instantiate scene '{scene_display_name}': {e}",
            location=loc,
            hint="Check the scene __init__ method or global variables in the scene file.",
            original_exc=e,
        )
        if args.json:
            print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
        else:
            print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
        sys.exit(1)

    if args.primitive:
        prim_list = args.primitive if isinstance(args.primitive, list) else [args.primitive]
        if hasattr(scene, "primitives"):
            matched_objs = []
            for item in prim_list:
                item_str = str(item).strip()
                matched_p = None
                for p in scene.primitives:
                    if item_str.lower() == p.lower() or item_str.lower() in p.lower():
                        matched_p = p
                        break
                if matched_p:
                    if scene.primitives[matched_p] is not None:
                        matched_objs.append(scene.primitives[matched_p])
                    else:
                        scene.current_type = matched_p
                        scene.construct_primitive_callback()
                        if scene.primitives[matched_p] is not None:
                            matched_objs.append(scene.primitives[matched_p])

            if len(matched_objs) == 1:
                scene.current_type = matched_p
                scene.model = matched_objs[0]
            elif len(matched_objs) > 1:
                scene.model = ObjectGroup(name="Combined_Primitives", objects=matched_objs)

    # Apply optional --param key=val overrides before evaluating scene.get_model()
    if getattr(args, "param", None):
        for raw_param in args.param:
            if "=" not in str(raw_param):
                continue
            k, v_str = str(raw_param).split("=", 1)
            k = k.strip()
            v_str = v_str.strip()
            val: Any = v_str
            if v_str.lower() in ("true", "false"):
                val = v_str.lower() == "true"
            else:
                try:
                    val = int(v_str)
                except ValueError:
                    try:
                        val = float(v_str)
                    except ValueError:
                        val = v_str
            if hasattr(scene, k):
                setattr(scene, k, val)
        if hasattr(scene, "construct_model"):
            scene.model = scene.construct_model()

    if is_debug:
        print(f"[DEBUG] Evaluating scene.get_model() for '{scene_display_name}'...", flush=True)
    try:
        model = scene.get_model()
    except Exception as e:
        loc = extract_location_from_exc(e)
        cad_err = CADGeometryError(
            code=201,
            title="Geometry Evaluation Failed",
            message=f"Error evaluating 3D geometry in scene '{scene_display_name}': {e}",
            location=loc,
            hint="Inspect CSG boolean operations, primitive parameters, or mesh construction logic in get_model().",
            original_exc=e,
        )
        if args.json:
            print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
        else:
            print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
        sys.exit(1)

    if model is None:
        cad_err = CADSceneError(
            code=102,
            title="Empty Scene Model",
            message=f"Scene '{scene_display_name}' returned None from get_model().",
            hint="Ensure scene.get_model() returns a MeshObject, ObjectGroup, or CSG node.",
        )
        if args.json:
            print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
        else:
            print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
        sys.exit(1)

    if not args.json:
        child_count = len(getattr(model, "children", []))
        comp_desc = f" ({child_count} components)" if child_count > 0 else ""
        print(f"[INFO] [2/4] Scene model ready: '{model.name}'{comp_desc}", flush=True)

    if is_debug:
        print(f"[DEBUG] Model ready: '{model.name}' ({model.face_count:,} faces, {model.vertex_count:,} vertices)", flush=True)

    # Resolve exact boolean merge vs SDF merge
    do_boolean_merge = bool(args.boolean_merge) if args.boolean_merge is not None else bool(cfg.get("merge") or cfg.get("boolean_merge", False))

    # Check if SDF merge is requested
    sdf_merge_op = None
    sdf_val = getattr(args, "sdf_merge", None) or getattr(args, "sdf_op", None)
    if sdf_val is not None:
        sdf_merge_op = CSGOperation.from_value(sdf_val)

    with ProgressManager(description="OfficePlan Pipeline", enabled=args.progress) as pm:
        if do_boolean_merge:
            print(f"[INFO] [3/4] Merging scene objects via exact Manifold3D boolean union...", flush=True)
            import time as _t
            t_m_start = _t.perf_counter()
            from cad.core.modeling.features import exact_mesh_merge
            model = exact_mesh_merge(model, name=f"{model.name}_Merged")
            t_m_dur = _t.perf_counter() - t_m_start
            print(f"[SUCCESS] [3/4] Exact boolean union complete in {t_m_dur:.2f}s: {model.face_count:,} faces, {model.vertex_count:,} vertices.", flush=True)
        elif sdf_merge_op is not None:
            print(f"[INFO] Putting scene objects into SDFGroup and merging via {sdf_merge_op.value.upper()}...")
            # Parse explicit resolution or voxel size in mm
            explicit_res = None
            voxel_sz = args.sdf_voxel_size
            if voxel_sz is None:
                cfg_vs = cfg.get("voxel_size") or cfg.get("sdf_voxel_size")
                if cfg_vs is not None:
                    try:
                        voxel_sz = float(cfg_vs)
                    except (ValueError, TypeError):
                        voxel_sz = 0.5
                else:
                    voxel_sz = 0.5
            if args.sdf_res:
                res_str = str(args.sdf_res).lower().replace("mm", "").strip()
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

            origin_mode = (
                OriginMode.from_value(args.sdf_origin_mode)
                if args.sdf_origin_mode
                else getattr(model, "origin_mode", OriginMode.GROUND)
            )
            backend = SimplifierBackend.from_value(args.sdf_backend)
            simplifier = MeshSimplifier(backend=backend) if args.sdf_simplify else None

            model = merge_to_sdf_group(
                model=model,
                op=sdf_merge_op,
                voxel_size=voxel_sz,
                resolution=explicit_res,
                k=args.sdf_k,
                simplify=args.sdf_simplify,
                simplifier=simplifier,
                origin_mode=origin_mode,
                chunk_size=args.sdf_chunk_size,
                workers=args.workers,
                name=f"{model.name}_SDF_Merged",
                verbose=True,
                progress=pm,
            )

        min_xyz, max_xyz, size_xyz = model.bounding_box
        if not args.json:
            print(
                f"[INFO] Model: '{model.name}' | Triangles: {model.face_count:,} | Vertices: {model.vertex_count:,}\n"
                f"       Dimensions: {size_xyz[0]:.1f} x {size_xyz[1]:.1f} x {size_xyz[2]:.1f} mm\n"
                f"       Bounding Box: Min=[{min_xyz[0]:.1f}, {min_xyz[1]:.1f}, {min_xyz[2]:.1f}] "
                f"Max=[{max_xyz[0]:.1f}, {max_xyz[1]:.1f}, {max_xyz[2]:.1f}]"
            )

        # Handle Solidify Cavity Plugging
        if args.solidify:
            plug_idx_list = None
            if args.plug_indices:
                try:
                    plug_idx_list = [int(x.strip()) for x in args.plug_indices.split(",") if x.strip()]
                except ValueError:
                    print(f"[WARNING] Invalid --plug-indices '{args.plug_indices}'. Expected comma-separated integers.", file=sys.stderr)

            from cad.core.analysis.topology import detect_hollow_spaces

            if not args.json:
                print(f"[INFO] Detecting enclosed cavities along {args.cavity_axis} axis (min vol: {args.cavity_min_vol:.1f} mm³, algo: {args.cavity_algorithm}, auto_cap: {args.cavity_auto_cap})...")
            cav_infos = detect_hollow_spaces(
                model,
                axis=args.cavity_axis,
                step=args.cavity_step,
                min_volume=args.cavity_min_vol,
                min_coord=args.cavity_min_coord,
                max_coord=args.cavity_max_coord,
                algorithm=args.cavity_algorithm,
                auto_cap=args.cavity_auto_cap,
            )
            if not cav_infos:
                if not args.json:
                    print("[INFO] No enclosed cavities detected. Model remains unchanged.")
            else:
                if plug_idx_list is not None and len(plug_idx_list) > 0:
                    sel_set = set(plug_idx_list)
                    cav_infos = [c for c in cav_infos if c.index in sel_set]

                if not cav_infos:
                    if not args.json:
                        print(f"[INFO] None of the selected cavity indices {plug_idx_list} matched detected cavities.")
                else:
                    if not args.json:
                        print(f"[INFO] Plugging {len(cav_infos)} cavity/cavities into SDFGroup union...")
                    plug_parts = [c.part for c in cav_infos]
                    model = SDFGroup(
                        objects=[model] + plug_parts,
                        op=CSGOperation.UNION,
                        name=f"{getattr(model, 'name', 'Model')}_Solidified",
                    )

        did_save_action = False

        # Handle Assembly Exploded View
        if args.explode_ratio is not None and hasattr(model, "set_exploded_ratio"):
            ratio = float(args.explode_ratio)
            if not args.json:
                print(f"[INFO] Applying assembly exploded-view ratio: {ratio:.2f}")
            model.set_exploded_ratio(ratio)

        # Handle 3D Print Auto-Orientation
        if args.auto_orient:
            if not args.json:
                print(f"[INFO] Optimizing build plate orientation for printer bed '{target_printer_bed}'...")
            _, model, orient_report = find_optimal_print_orientation(model, bed_spec=target_printer_bed)
            if not args.json:
                print(f"[INFO] Optimal orientation selected. Overhang area: {orient_report.overhang_area_mm2:.1f} mm²")

        # Handle 3D Printability Diagnostics
        if args.analyze_print:
            report = analyze_printability(model, bed_spec=target_printer_bed)
            if args.json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print("\n" + report.summary_text() + "\n")
            did_save_action = True

        # Export CAD Model (STL, OBJ, PLY, GLB, BLEND, DXF, SVG, etc.)
        target_export = args.export_path or getattr(args, "stl_path", None)
        in_memory_export = bool(getattr(args, "in_memory", False) or getattr(args, "stdout", False) or target_export == "-")
        exported_bytes = None

        cleanup_kwargs = {
            "cleanup": bool(getattr(args, "cleanup", False)),
            "unpinch": bool(getattr(args, "unpinch", False)),
            "prune_slivers": bool(getattr(args, "prune_slivers", False)),
            "min_volume": float(getattr(args, "min_volume", 1.0)),
            "unpinch_offset": float(getattr(args, "unpinch_offset", 2e-3)),
        }

        if in_memory_export:
            fmt = (args.format or (Path(target_export).suffix.lower().lstrip(".") if target_export and target_export != "-" else "stl")).lower().strip().lstrip(".")
            fmt_desc = f"{fmt.upper()} (ASCII)" if (fmt == "stl" and args.ascii_stl) else fmt.upper()
            try:
                exported_bytes = CADExporter.export_to_bytes(model, file_format=fmt, ascii=args.ascii_stl, **cleanup_kwargs)
                did_save_action = True
                if not args.json and not (getattr(args, "stdout", False) or target_export == "-"):
                    print(f"[SUCCESS] Saved CAD model in memory: {len(exported_bytes):,} bytes ({fmt_desc}) without writing to disk.")
                elif getattr(args, "stdout", False) or target_export == "-":
                    if not args.json:
                        sys.stdout = orig_stdout
                        try:
                            sys.stdout.buffer.write(exported_bytes)
                            sys.stdout.buffer.flush()
                        except Exception:
                            sys.stdout.write(exported_bytes.decode("utf-8", errors="replace"))
                            sys.stdout.flush()
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADExportError(
                    code=501 if fmt == "stl" else 502,
                    title=f"{fmt.upper()} In-Memory Export Failed",
                    message=f"Failed to export CAD model in memory: {e}",
                    location=loc,
                    hint="Check model geometry and target format compatibility.",
                    original_exc=e,
                )
                if args.json:
                    print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
                else:
                    print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
                sys.exit(1)
        elif target_export:
            export_target = Path(target_export).resolve()
            fmt = args.format or export_target.suffix.lower().lstrip(".") or "stl"
            fmt_desc = f"{fmt.upper()} (ASCII)" if (fmt == "stl" and args.ascii_stl) else fmt.upper()
            try:
                pm.set_stage(f"Exporting CAD ({fmt_desc})", total=1, unit="files")
                print(f"[INFO] Exporting CAD to: {export_target} ({fmt_desc})...")
                CADExporter.export(model, export_target, file_format=args.format, ascii=args.ascii_stl, **cleanup_kwargs)
                pm.update(completed=1, message="Exported CAD file", unit="files")
                size_kb = os.path.getsize(export_target) / 1024.0
                print(f"[SUCCESS] Exported CAD file: {export_target} ({size_kb:.1f} KB)")
                did_save_action = True
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADExportError(
                    code=501 if fmt == "stl" else 502,
                    title=f"{fmt.upper()} Export Failed",
                    message=f"Failed to export CAD file '{export_target}': {e}",
                    location=loc,
                    hint="Check file path, target format compatibility, write permissions, and disk space.",
                    original_exc=e,
                )
                if args.json:
                    print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
                else:
                    print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
                sys.exit(1)

        # 2. Save preview image snapshot
        if args.image_path:
            # Determine resolution
            w, h = parse_resolution(args.resolution)
            if args.width is not None:
                w = max(64, args.width)
            if args.height is not None:
                h = max(64, args.height)

            # Parse camera parameters
            pos = parse_floats(args.camera_position)
            target = parse_floats(args.camera_target)
            
            # Orientation
            ori = None
            if args.camera_orientation:
                joined_ori = " ".join(args.camera_orientation).strip()
                # If numbers, parse as float list
                nums = parse_floats(args.camera_orientation)
                ori = nums if nums is not None else joined_ori

            # Resolve optional --focus target for tight camera framing
            focus_obj = None
            if getattr(args, "focus", None):
                focus_name = str(args.focus).strip().lower()
                def _find_focus(node: Any) -> Optional[Any]:
                    if node is None:
                        return None
                    if str(getattr(node, "name", "")).lower() == focus_name:
                        return node
                    for ch in getattr(node, "children", []):
                        found = _find_focus(ch)
                        if found is not None:
                            return found
                    return None
                focus_obj = _find_focus(model)

            img_target = Path(args.image_path).resolve()
            bg_col = parse_color(args.background)
            show_bones = bool(getattr(args, "show_bones", False))
            xray_bones = bool(getattr(args, "xray_bones", False))
            bone_labels = bool(getattr(args, "bone_labels", False))
            bone_axes = bool(getattr(args, "bone_axes", False))
            show_rulers = bool(getattr(args, "show_rulers", False))
            ruler_step = getattr(args, "ruler_step", None)
            views_raw = getattr(args, "views", None)

            try:
                if views_raw:
                    view_list = [v.strip() for v in str(views_raw).split(",") if v.strip()]
                    pm.set_stage(f"Rendering multi-view preview ({','.join(view_list)})", total=1, unit="images")
                    saved_img = render_multiview_to_file(
                        filepath=img_target,
                        model=model,
                        views=view_list,
                        panel_width=w,
                        panel_height=h,
                        focus_target=focus_obj,
                        fov_degrees=args.fov,
                        render_mode=args.render_mode,
                        bg_color=bg_col,
                        supersample=args.supersample,
                        show_bbox=args.show_bbox,
                        show_grid=args.show_grid,
                        show_axes=args.show_axes,
                        show_bones=show_bones,
                        xray_bones=xray_bones,
                        bone_labels=bone_labels,
                        bone_axes=bone_axes,
                        show_rulers=show_rulers,
                        ruler_step=ruler_step,
                    )
                    pm.update(completed=1, message="Rendered multi-view snapshot", unit="images")
                    size_kb = os.path.getsize(saved_img) / 1024.0
                    print(f"[SUCCESS] Saved multi-view preview image: {saved_img} ({len(view_list)}x {w}x{h}, {size_kb:.1f} KB)")
                    did_save_action = True
                else:
                    aspect = float(w) / float(h)
                    camera = setup_camera_for_scene(
                        model=focus_obj if focus_obj is not None else model,
                        position=pos,
                        orientation=ori,
                        target=target,
                        fov_degrees=args.fov,
                        aspect=aspect,
                        margin=0.02
                    )
                    print(
                        f"[INFO] Rendering preview snapshot ({w}x{h}, mode='{args.render_mode}', SSAA={args.supersample}x)...\n"
                        f"       Camera: Eye=[{camera.eye[0]:.1f}, {camera.eye[1]:.1f}, {camera.eye[2]:.1f}] "
                        f"Target=[{camera.target[0]:.1f}, {camera.target[1]:.1f}, {camera.target[2]:.1f}] "
                        f"Fwd=[{camera.forward[0]:.2f}, {camera.forward[1]:.2f}, {camera.forward[2]:.2f}]"
                    )
                    pm.set_stage(f"Rendering preview ({w}x{h})", total=1, unit="images")
                    saved_img = render_scene_to_file(
                        filepath=img_target,
                        model=model,
                        camera=camera,
                        width=w,
                        height=h,
                        render_mode=args.render_mode,
                        bg_color=bg_col,
                        supersample=args.supersample,
                        show_bbox=args.show_bbox,
                        show_grid=args.show_grid,
                        show_axes=args.show_axes,
                        show_bones=show_bones,
                        xray_bones=xray_bones,
                        bone_labels=bone_labels,
                        bone_axes=bone_axes,
                        show_rulers=show_rulers,
                        ruler_step=ruler_step,
                    )
                    pm.update(completed=1, message="Rendered preview snapshot", unit="images")
                    size_kb = os.path.getsize(saved_img) / 1024.0
                    print(f"[SUCCESS] Saved preview image: {saved_img} ({w}x{h}, {size_kb:.1f} KB)")
                    did_save_action = True
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADExportError(
                    code=503,
                    title="Preview Render Failed",
                    message=f"Failed to render preview image snapshot: {e}",
                    location=loc,
                    hint="Check image path, display/render backend, and camera orientation.",
                    original_exc=e,
                )
                if args.json:
                    print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
                else:
                    print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
                sys.exit(1)

        # Output structured JSON summary if exporting in --json mode
        if args.json and (in_memory_export or target_export or args.image_path):
            summary = {
                "status": "success",
                "scene": scene_display_name,
                "model": model.name,
                "triangles": model.face_count,
                "vertices": model.vertex_count,
                "dimensions_mm": [round(float(x), 2) for x in size_xyz],
                "bounding_box": {
                    "min": [round(float(x), 2) for x in min_xyz],
                    "max": [round(float(x), 2) for x in max_xyz],
                },
                "exports": {},
            }
            if in_memory_export and exported_bytes is not None:
                summary["in_memory"] = True
                summary["format"] = fmt
                summary["size_bytes"] = len(exported_bytes)
                is_text = False
                try:
                    text_str = exported_bytes.decode("utf-8")
                    summary["data_text"] = text_str
                    is_text = True
                except UnicodeDecodeError:
                    pass
                summary["is_ascii"] = bool(getattr(args, "ascii_stl", False) or (is_text and fmt == "stl"))
                summary["is_text"] = is_text
                summary["data_base64"] = base64.b64encode(exported_bytes).decode("ascii")
            if target_export and target_export != "-":
                p_str = str(Path(target_export).resolve())
                summary["exports"]["cad"] = p_str
                if target_export.lower().endswith(".stl"):
                    summary["exports"]["stl"] = p_str
            if args.image_path:
                summary["exports"]["preview"] = str(Path(args.image_path).resolve())
            print(json.dumps(summary, indent=2))

    # 3. Determine whether to start viewer
    should_start_viewer = args.start_viewer
    if should_start_viewer is None:
        # Default: start viewer if no save flags were passed, otherwise do not start
        should_start_viewer = (not did_save_action) and (not args.json)

    if should_start_viewer and not args.json:
        from cad.view import SceneViewerApp
        app = SceneViewerApp(
            initial_scene=scene_display_name,
            scenes_dir=scenes_dir,
            scene_file=args.scene_file,
            debug=is_debug,
        )
        app.run()
    else:
        if not args.json and not (in_memory_export and (getattr(args, "stdout", False) or target_export == "-")):
            print("[INFO] Done.")

    sys.stdout = orig_stdout
    if in_memory_export and exported_bytes is not None:
        return exported_bytes
    return 0


if __name__ == "__main__":
    main()
