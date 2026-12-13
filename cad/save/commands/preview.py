"""Headless preview snapshot & multi-view contact sheet rendering command."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from cad.core.common import CADExportError, extract_location_from_exc
from cad.core.rendering import (
    render_multiview_to_file,
    render_scene_to_file,
    setup_camera_for_scene,
)

from ..api import parse_color, parse_floats, parse_resolution
from .base import SaveCommand, SaveContext


class PreviewCommand(SaveCommand):
    name = "preview"
    aliases = ("image", "render", "snapshot")
    category = "Rendering"
    usage = "preview -i <out.png> [--views front,side,iso] [--xray-bones] [--rulers]"
    help = "Render a headless single-view or multi-view preview image of a CAD scene"
    requires_model = True

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "-i",
            "-p",
            "--image",
            "--preview",
            dest="image_path",
            type=str,
            default=None,
            help=(
                "Save a preview snapshot of the scene to an image file "
                "(PNG, JPEG, WebP, TIFF, BMP detected from extension)."
            ),
        )
        parser.add_argument(
            "--resolution",
            "--res",
            type=str,
            default="1920x1080",
            help="Image resolution as WxH (e.g. '1920x1080', '1280x720', '3840x2160'). Default: 1920x1080.",
        )
        parser.add_argument(
            "-W",
            "--width",
            type=int,
            default=None,
            help="Image width in pixels (overrides --resolution width).",
        )
        parser.add_argument(
            "-H",
            "--height",
            type=int,
            default=None,
            help="Image height in pixels (overrides --resolution height).",
        )
        parser.add_argument(
            "--camera-position",
            "--cam-pos",
            "--position",
            "--eye",
            nargs="+",
            default=None,
            help="Camera position [X Y Z] in millimeters. Auto-fitted to bounding box when omitted.",
        )
        parser.add_argument(
            "--camera-orientation",
            "--orientation",
            "--cam-ori",
            nargs="+",
            default=None,
            help="Camera orientation preset ('top', 'bottom', 'front', 'back', 'left', 'right', 'iso'), [DX DY DZ], or [YAW PITCH].",
        )
        parser.add_argument(
            "--camera-target",
            "--target",
            "--look-at",
            nargs="+",
            default=None,
            help="Explicit camera target point [X Y Z] in millimeters.",
        )
        parser.add_argument(
            "--fov",
            type=float,
            default=55.0,
            help="Camera vertical field of view in degrees (default: 55.0).",
        )
        parser.add_argument(
            "--render-mode",
            "--mode",
            type=str,
            default="Shaded + Wireframe",
            choices=["Shaded + Wireframe", "Shaded", "Wireframe", "shaded+wireframe", "shaded", "wireframe"],
            help="Shading mode for preview snapshot (default: 'Shaded + Wireframe').",
        )
        parser.add_argument(
            "--background",
            "--bg",
            type=str,
            default="dark",
            help="Background color: 'dark', 'slate', 'white', 'transparent', '#RRGGBB', or 'R,G,B' (default: 'dark').",
        )
        parser.add_argument(
            "--supersample",
            "--ssaa",
            type=int,
            default=2,
            choices=[1, 2, 4],
            help="Supersampling anti-aliasing factor: 1 (fast), 2 (crisp, default), 4 (ultra-smooth).",
        )
        parser.add_argument(
            "--show-bbox",
            action="store_true",
            help="Draw 3D bounding box cage in preview image.",
        )
        parser.add_argument(
            "--show-grid",
            action="store_true",
            help="Draw build plate ground grid in preview image.",
        )
        parser.add_argument(
            "--show-axes",
            action="store_true",
            help="Draw RGB 3D coordinate axes in preview image.",
        )
        parser.add_argument(
            "--show-bones",
            action="store_true",
            help="Draw skeletal Bone gizmos over the preview image.",
        )
        parser.add_argument(
            "--xray-bones",
            action="store_true",
            help="Draw translucent mesh with X-ray Bone gizmos overlaid on top for rig verification.",
        )
        parser.add_argument(
            "--bone-labels",
            action="store_true",
            help="Draw bone names next to joint pivots when rendering bone gizmos.",
        )
        parser.add_argument(
            "--bone-axes",
            action="store_true",
            help="Draw local RGB hinge (+X Red), dorsal (+Y Green), and shaft (+Z Blue) axes on each bone.",
        )
        parser.add_argument(
            "--rulers",
            "--grid-overlay",
            dest="show_rulers",
            action="store_true",
            help="Overlay world-space millimeter coordinate grid and labeled X/Y/Z edge rulers on preview images.",
        )
        parser.add_argument(
            "--ruler-step",
            dest="ruler_step",
            type=float,
            default=None,
            help="Optional millimeter grid/ruler tick spacing (auto-chosen when omitted).",
        )
        parser.add_argument(
            "--views",
            type=str,
            default=None,
            help="Comma-separated camera views for a multi-view contact sheet (e.g. 'front,side,iso').",
        )
        parser.add_argument(
            "--focus",
            type=str,
            default=None,
            help="Optional object or bone name to frame tightly in the preview image.",
        )

    def execute(self, args: argparse.Namespace, ctx: SaveContext) -> Path:
        model = ctx.model
        if not getattr(args, "image_path", None):
            raise ValueError("Specify an output image path with --image / -i.")

        w, h = parse_resolution(getattr(args, "resolution", "1920x1080"))
        if getattr(args, "width", None) is not None:
            w = max(64, int(args.width))
        if getattr(args, "height", None) is not None:
            h = max(64, int(args.height))

        pos = parse_floats(getattr(args, "camera_position", None))
        target = parse_floats(getattr(args, "camera_target", None))

        ori: Any = None
        cam_ori = getattr(args, "camera_orientation", None)
        if cam_ori:
            joined_ori = " ".join(cam_ori).strip()
            nums = parse_floats(cam_ori)
            ori = nums if nums is not None else joined_ori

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
        bg_col = parse_color(getattr(args, "background", "dark"))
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
                if ctx.progress is not None:
                    ctx.progress.set_stage(
                        f"Rendering multi-view preview ({','.join(view_list)})", total=1, unit="images"
                    )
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
                if ctx.progress is not None:
                    ctx.progress.update(completed=1, message="Rendered multi-view snapshot", unit="images")
                size_kb = os.path.getsize(saved_img) / 1024.0
                if not args.json:
                    print(
                        f"[SUCCESS] Saved multi-view preview image: {saved_img} "
                        f"({len(view_list)}x {w}x{h}, {size_kb:.1f} KB)"
                    )
            else:
                aspect = float(w) / float(h)
                camera = setup_camera_for_scene(
                    model=focus_obj if focus_obj is not None else model,
                    position=pos,
                    orientation=ori,
                    target=target,
                    fov_degrees=args.fov,
                    aspect=aspect,
                    margin=0.02,
                )
                if not args.json:
                    print(
                        f"[INFO] Rendering preview snapshot ({w}x{h}, mode='{args.render_mode}', SSAA={args.supersample}x)...\n"
                        f"       Camera: Eye=[{camera.eye[0]:.1f}, {camera.eye[1]:.1f}, {camera.eye[2]:.1f}] "
                        f"Target=[{camera.target[0]:.1f}, {camera.target[1]:.1f}, {camera.target[2]:.1f}] "
                        f"Fwd=[{camera.forward[0]:.2f}, {camera.forward[1]:.2f}, {camera.forward[2]:.2f}]"
                    )
                if ctx.progress is not None:
                    ctx.progress.set_stage(f"Rendering preview ({w}x{h})", total=1, unit="images")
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
                if ctx.progress is not None:
                    ctx.progress.update(completed=1, message="Rendered preview snapshot", unit="images")
                size_kb = os.path.getsize(saved_img) / 1024.0
                if not args.json:
                    print(f"[SUCCESS] Saved preview image: {saved_img} ({w}x{h}, {size_kb:.1f} KB)")

            ctx.did_save_action = True
            ctx.exports["preview"] = str(Path(saved_img).resolve())
            return Path(saved_img)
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
                print(cad_err.format_diagnostic(show_traceback=ctx.is_debug), file=sys.stderr)
            sys.exit(1)
