"""
OfficePlan & CAD CLI Tool: Scene Exporter, Snapshot Previewer, and Viewer Launcher.

Command-line operations:
  * Select scene to start (--scene / -s)
  * Export scene to STL (--stl / -o)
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
import argparse
from pathlib import Path
from typing import Dict, Callable, Optional, Sequence, List, Tuple
import numpy as np

# Ensure scripts directory is in sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from utils.scene import BaseScene
from utils.object import MeshObject, ObjectGroup
from utils.stl_helper import STLHelper
from utils.enums import OriginMode, SimplifierBackend, CSGOperation
from utils.remesh import MeshSimplifier
from utils.sdf import merge_to_sdf_group, SDFGroup
from utils.progress import ProgressManager
from utils.image_renderer import (
    setup_camera_for_scene,
    render_scene_to_file,
    parse_orientation,
    compute_camera_fit
)
from view import discover_scenes, SceneViewerApp


def resolve_scene_factory(
    scene_factories: Dict[str, Callable[[], BaseScene]],
    query: Optional[str] = None
) -> Tuple[str, Callable[[], BaseScene]]:
    """
    Find matching scene by exact name, filename stem, or case-insensitive substring.
    Defaults to 'gsp03s' or the first available scene if not specified.
    """
    if not scene_factories:
        raise RuntimeError("No scenes discovered in scripts/scenes/")

    names = list(scene_factories.keys())

    if not query:
        # Default preference: gsp03s if present, else first
        for name in names:
            if "gsp03s" in name.lower():
                return name, scene_factories[name]
        return names[0], scene_factories[names[0]]

    q = query.strip().lower()

    # 1. Exact match
    for name in names:
        if q == name.lower():
            return name, scene_factories[name]

    # 2. Match stem inside parentheses, e.g. "gsp03s" from "GSP03S Office Plan (gsp03s)"
    for name in names:
        if f"({q})" in name.lower() or name.lower().endswith(f"({q})"):
            return name, scene_factories[name]

    # 3. Substring match
    for name in names:
        if q in name.lower():
            return name, scene_factories[name]

    # If no match found, show available scenes
    avail = "\n  - " + "\n  - ".join(names)
    raise ValueError(f"Scene '{query}' not found. Available scenes:{avail}")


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


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="save.py",
        description="OfficePlan CLI Tool: Scene Exporter, Snapshot Generator & Viewer Launcher",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # 1. Scene selection
    parser.add_argument(
        "-s", "--scene",
        type=str,
        default=None,
        help="Scene to start or load (e.g. 'gsp03s', 'test'). Matches name or file stem."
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

    # 2. STL Export
    parser.add_argument(
        "-o", "--stl", "--save-stl",
        dest="stl_path",
        type=str,
        default=None,
        help="Save scene model to an STL file (e.g. 'output.stl', 'export.stl')."
    )
    parser.add_argument(
        "--ascii-stl",
        action="store_true",
        help="Export STL in ASCII format instead of default binary."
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
    # 5. SDF Group Merge & Remesh
    sdf_group = parser.add_argument_group("SDF Group Meshing & CSG Operations")
    sdf_group.add_argument(
        "--sdf-merge", "--merge-sdf",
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
        "--sdf-op", "--sdf-operation",
        dest="sdf_op",
        type=str,
        default=None,
        help="Explicit CSG operation name (e.g. 'union', 'smooth_union', 'difference', 'intersection').\n"
             "If specified, automatically activates SDF Group merging."
    )
    sdf_group.add_argument(
        "--sdf-voxel-size", "--voxel-size",
        dest="sdf_voxel_size",
        type=float,
        default=1.0,
        help="Voxel sampling step size in millimeters (e.g. 1.0, 0.5, 2.0 mm). Default: 1.0 mm."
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

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    # Discover scenes
    scenes_dir = SCRIPTS_DIR / "scenes"
    scene_factories = discover_scenes(scenes_dir)

    # Handle --list-scenes
    if args.list_scenes:
        print("\nAvailable Scenes in scripts/scenes/:")
        for name in scene_factories:
            print(f"  * {name}")
        print()
        sys.exit(0)

    # Resolve active scene
    try:
        scene_display_name, scene_factory = resolve_scene_factory(scene_factories, args.scene)
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print(f"[INFO] Active Scene: {scene_display_name}")
    scene = scene_factory()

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

    model = scene.get_model()

    if model is None:
        print(f"[ERROR] Scene '{scene_display_name}' did not produce a 3D model.")
        sys.exit(1)

    # Check if SDF merge is requested
    sdf_merge_op = None
    if args.sdf_op:
        sdf_merge_op = CSGOperation.from_value(args.sdf_op)
    elif args.sdf_merge is not None:
        sdf_merge_op = CSGOperation.from_value(args.sdf_merge)

    with ProgressManager(description="OfficePlan Pipeline", enabled=args.progress) as pm:
        if sdf_merge_op is not None:
            print(f"[INFO] Putting scene objects into SDFGroup and merging via {sdf_merge_op.value.upper()}...")
            # Parse explicit resolution or voxel size in mm
            explicit_res = None
            voxel_sz = args.sdf_voxel_size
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
        print(
            f"[INFO] Model: '{model.name}' | Triangles: {model.face_count:,} | Vertices: {model.vertex_count:,}\n"
            f"       Dimensions: {size_xyz[0]:.1f} x {size_xyz[1]:.1f} x {size_xyz[2]:.1f} mm\n"
            f"       Bounding Box: Min=[{min_xyz[0]:.1f}, {min_xyz[1]:.1f}, {min_xyz[2]:.1f}] "
            f"Max=[{max_xyz[0]:.1f}, {max_xyz[1]:.1f}, {max_xyz[2]:.1f}]"
        )

        did_save_action = False

        # 1. Save STL file
        if args.stl_path:
            stl_target = Path(args.stl_path).resolve()
            is_binary = not args.ascii_stl
            format_str = "binary" if is_binary else "ASCII"
            try:
                pm.set_stage(f"Exporting STL ({format_str})", total=1, unit="files")
                print(f"[INFO] Saving STL to: {stl_target} ({format_str})...")
                STLHelper.save_model(stl_target, model, binary=is_binary)
                pm.update(completed=1, message="Saved STL file", unit="files")
                size_kb = os.path.getsize(stl_target) / 1024.0
                print(f"[SUCCESS] Saved STL file: {stl_target} ({size_kb:.1f} KB)")
                did_save_action = True
            except Exception as e:
                print(f"[ERROR] Failed to save STL file: {e}")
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

            aspect = float(w) / float(h)
            camera = setup_camera_for_scene(
                model=model,
                position=pos,
                orientation=ori,
                target=target,
                fov_degrees=args.fov,
                aspect=aspect,
                margin=0.02
            )

            img_target = Path(args.image_path).resolve()
            bg_col = parse_color(args.background)

            print(
                f"[INFO] Rendering preview snapshot ({w}x{h}, mode='{args.render_mode}', SSAA={args.supersample}x)...\n"
                f"       Camera: Eye=[{camera.eye[0]:.1f}, {camera.eye[1]:.1f}, {camera.eye[2]:.1f}] "
                f"Target=[{camera.target[0]:.1f}, {camera.target[1]:.1f}, {camera.target[2]:.1f}] "
                f"Fwd=[{camera.forward[0]:.2f}, {camera.forward[1]:.2f}, {camera.forward[2]:.2f}]"
            )

            try:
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
                    show_axes=args.show_axes
                )
                pm.update(completed=1, message="Rendered preview snapshot", unit="images")
                size_kb = os.path.getsize(saved_img) / 1024.0
                print(f"[SUCCESS] Saved preview image: {saved_img} ({w}x{h}, {size_kb:.1f} KB)")
                did_save_action = True
            except Exception as e:
                print(f"[ERROR] Failed to save preview image: {e}")
                sys.exit(1)

    # 3. Determine whether to start viewer
    should_start_viewer = args.start_viewer
    if should_start_viewer is None:
        # Default: start viewer if no save flags were passed, otherwise do not start
        should_start_viewer = not did_save_action

    if should_start_viewer:
        print(f"[INFO] Launching 3D Scene Viewer with scene: '{scene_display_name}'...")
        app = SceneViewerApp(initial_scene=scene_display_name)
        app.run()
    else:
        print("[INFO] Done.")


if __name__ == "__main__":
    main()
