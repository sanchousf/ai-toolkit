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
        xray_guides = bool(ctx.data.get("xray_guides", False))
        show_guides = bool(ctx.data.get("show_guides", xray_guides))
        guide_labels = bool(ctx.data.get("guide_labels", False))
        show_rulers = bool(ctx.data.get("show_rulers", ctx.data.get("rulers", False)))
        ruler_step_raw = ctx.data.get("ruler_step")
        ruler_step = float(ruler_step_raw) if ruler_step_raw is not None else None
        focus_name = ctx.data.get("focus")
        views_raw = ctx.data.get("views")
        view_single = ctx.data.get("view") or ctx.data.get("orientation")
        live_requested = bool(ctx.data.get("live", False)) or (
            isinstance(view_single, str) and view_single.lower().strip() in ("live", "viewport", "current")
        )

        # Check if we can grab an instant live framebuffer directly from the running viewer
        has_custom_render_opts = any(
            k in ctx.data
            for k in (
                "views",
                "focus",
                "xray_bones",
                "show_bones",
                "bone_labels",
                "bone_axes",
                "xray_guides",
                "show_guides",
                "guide_labels",
                "show_rulers",
                "rulers",
                "render_mode",
                "supersample",
            )
        ) or (
            view_single is not None
            and str(view_single).lower().strip() not in ("live", "viewport", "current")
        )

        renderer = getattr(getattr(ctx.bridge, "app", None), "renderer", None)
        out_path = Path(str(filepath)).expanduser().resolve()

        if (live_requested or not has_custom_render_opts) and renderer is not None:
            get_frame = getattr(renderer, "get_last_frame_rgba", None)
            frame = get_frame() if callable(get_frame) else None
            if frame is not None and getattr(frame, "ndim", 0) == 3 and frame.shape[2] >= 3:
                try:
                    from PIL import Image

                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    img = Image.fromarray(frame, mode="RGBA" if frame.shape[2] == 4 else "RGB")
                    if "width" in ctx.data or "height" in ctx.data:
                        target_w = max(64, int(ctx.data.get("width", img.width)))
                        target_h = max(64, int(ctx.data.get("height", img.height)))
                        if (target_w, target_h) != (img.width, img.height):
                            img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                    if out_path.suffix.lower() in (".jpg", ".jpeg"):
                        img = img.convert("RGB")
                    img.save(str(out_path))
                    return HTTPStatus.OK, {
                        "status": "ok",
                        "filepath": str(out_path),
                        "source": "live_framebuffer",
                        "views": ["live"],
                        "width": int(img.width),
                        "height": int(img.height),
                        "show_bones": False,
                        "xray_bones": False,
                        "bone_count": 0,
                        "focus": None,
                    }
                except Exception:
                    # Fall through to software render using live camera if PIL save fails
                    pass

        focus_obj = None
        if focus_name:
            focus_obj = ctx.bridge._find_object_by_name(model, str(focus_name))

        try:
            import copy
            from ...rendering.image_renderer import (
                _collect_bones,
                render_multiview_to_file,
                render_scene_to_file,
                setup_camera_for_scene,
            )

            bones = _collect_bones(model)
            rig_guides = getattr(renderer, "rig_guides", None) if renderer is not None else None
            guide_count = len(getattr(rig_guides, "pins", {}) or {}) if rig_guides is not None else 0
            # If the scene contains bones and neither show_bones nor xray_bones was explicitly False, show them
            if bones and "show_bones" not in ctx.data and "xray_bones" not in ctx.data:
                show_bones = True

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
                    rig_guides=rig_guides if (show_guides or xray_guides or guide_labels) else None,
                    show_guides=show_guides,
                    xray_guides=xray_guides,
                    guide_labels=guide_labels,
                    show_rulers=show_rulers,
                    ruler_step=ruler_step,
                )
                return HTTPStatus.OK, {
                    "status": "ok",
                    "filepath": str(saved),
                    "source": "software_multiview",
                    "views": view_list,
                    "panel_width": width,
                    "panel_height": height,
                    "width": width * len(view_list),
                    "height": height,
                    "show_bones": show_bones,
                    "xray_bones": xray_bones,
                    "bone_count": len(bones),
                    "show_guides": show_guides,
                    "xray_guides": xray_guides,
                    "guide_count": guide_count,
                    "focus": focus_obj.name if focus_obj is not None else None,
                }

            # Use live viewer camera if live was requested (or default) and camera is available
            live_cam = getattr(renderer, "camera", None) if renderer is not None else None
            if live_requested and live_cam is not None and focus_obj is None:
                cam = copy.deepcopy(live_cam)
                cam.aspect = float(width) / float(height)
                view_label = "live"
                source_label = "live_camera_render"
            else:
                cam = setup_camera_for_scene(
                    model=focus_obj if focus_obj is not None else model,
                    orientation=(
                        "iso"
                        if (not view_single or str(view_single).lower().strip() in ("live", "viewport", "current"))
                        else str(view_single)
                    ),
                    aspect=float(width) / float(height),
                    margin=0.04,
                )
                view_label = str(view_single or "iso")
                source_label = "software_render"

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
                rig_guides=rig_guides if (show_guides or xray_guides or guide_labels) else None,
                show_guides=show_guides,
                xray_guides=xray_guides,
                guide_labels=guide_labels,
                show_rulers=show_rulers,
                ruler_step=ruler_step,
                ruler_bbox=(focus_obj.bounding_box if focus_obj is not None else None),
            )
            return HTTPStatus.OK, {
                "status": "ok",
                "filepath": str(saved),
                "source": source_label,
                "views": [view_label],
                "width": width,
                "height": height,
                "show_bones": show_bones,
                "xray_bones": xray_bones,
                "bone_count": len(bones),
                "show_guides": show_guides,
                "xray_guides": xray_guides,
                "guide_count": guide_count,
                "focus": focus_obj.name if focus_obj is not None else None,
            }
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
