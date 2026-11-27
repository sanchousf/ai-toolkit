"""POST /screenshot — render a PNG snapshot (single view or multi-view contact sheet) with optional X-ray bones."""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostScreenshotRequest(BridgeRequest):
    method = "POST"
    paths = ("/screenshot", "/snapshot", "/render/screenshot", "/viewport/screenshot")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        model = ctx.bridge.get_active_model()
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No active model"}

        filepath = ctx.data.get("filepath") or ctx.data.get("path") or ctx.data.get("output")
        if not filepath:
            return HTTPStatus.BAD_REQUEST, {"error": "Missing 'filepath' for screenshot output"}

        width = max(64, int(ctx.data.get("width", 800)))
        height = max(64, int(ctx.data.get("height", 600)))
        render_mode = str(ctx.data.get("render_mode", "Shaded"))
        supersample = max(1, min(4, int(ctx.data.get("supersample", 1))))
        xray_bones = bool(ctx.data.get("xray_bones", False))
        show_bones = bool(ctx.data.get("show_bones", xray_bones))
        bone_labels = bool(ctx.data.get("bone_labels", False))
        bone_axes = bool(ctx.data.get("bone_axes", False))
        show_rulers = bool(ctx.data.get("show_rulers", ctx.data.get("rulers", False)))
        ruler_step_raw = ctx.data.get("ruler_step")
        ruler_step = float(ruler_step_raw) if ruler_step_raw is not None else None
        focus_name = ctx.data.get("focus")
        views_raw = ctx.data.get("views")
        view_single = ctx.data.get("view") or ctx.data.get("orientation")

        focus_obj = None
        if focus_name:
            focus_obj = ctx.bridge._find_object_by_name(model, str(focus_name))

        try:
            from ...rendering.image_renderer import (
                _collect_bones,
                render_multiview_to_file,
                render_scene_to_file,
                setup_camera_for_scene,
            )

            bones = _collect_bones(model)
            # If the scene contains bones and neither show_bones nor xray_bones was explicitly False, show them
            if bones and "show_bones" not in ctx.data and "xray_bones" not in ctx.data:
                show_bones = True

            out_path = Path(str(filepath)).expanduser().resolve()

            if views_raw:
                if isinstance(views_raw, str):
                    view_list = [v.strip() for v in views_raw.split(",") if v.strip()]
                else:
                    view_list = [str(v).strip() for v in views_raw if str(v).strip()]
                saved = render_multiview_to_file(
                    filepath=out_path,
                    model=model,
                    views=view_list,
                    panel_width=width,
                    panel_height=height,
                    focus_target=focus_obj,
                    render_mode=render_mode,
                    supersample=supersample,
                    show_bones=show_bones,
                    xray_bones=xray_bones,
                    bone_labels=bone_labels,
                    bone_axes=bone_axes,
                    show_rulers=show_rulers,
                    ruler_step=ruler_step,
                )
                return HTTPStatus.OK, {
                    "status": "ok",
                    "filepath": str(saved),
                    "views": view_list,
                    "panel_width": width,
                    "panel_height": height,
                    "width": width * len(view_list),
                    "height": height,
                    "show_bones": show_bones,
                    "xray_bones": xray_bones,
                    "bone_count": len(bones),
                    "focus": focus_obj.name if focus_obj is not None else None,
                }

            cam = setup_camera_for_scene(
                model=focus_obj if focus_obj is not None else model,
                orientation=view_single or "iso",
                aspect=float(width) / float(height),
                margin=0.04,
            )
            saved = render_scene_to_file(
                filepath=out_path,
                model=model,
                camera=cam,
                width=width,
                height=height,
                render_mode=render_mode,
                supersample=supersample,
                show_bones=show_bones,
                xray_bones=xray_bones,
                bone_labels=bone_labels,
                bone_axes=bone_axes,
                show_rulers=show_rulers,
                ruler_step=ruler_step,
                ruler_bbox=(focus_obj.bounding_box if focus_obj is not None else None),
            )
            return HTTPStatus.OK, {
                "status": "ok",
                "filepath": str(saved),
                "views": [str(view_single or "iso")],
                "width": width,
                "height": height,
                "show_bones": show_bones,
                "xray_bones": xray_bones,
                "bone_count": len(bones),
                "focus": focus_obj.name if focus_obj is not None else None,
            }
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
