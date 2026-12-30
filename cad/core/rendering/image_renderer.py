"""
Headless 3D Software Rasterizer & Image Preview Generator.
Renders 3D meshes to high-resolution 2D images (PNG, JPEG, WebP) using Pillow,
vectorized projection, backface culling, Painter's algorithm depth sorting,
and directional shading. Supports automatic camera bounding-box framing.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Optional, Tuple, Union, Sequence, Dict, Any, List
import numpy as np
from PIL import Image, ImageDraw

from .camera import FlyingCamera
from ..geometry.object import MeshObject
from ..common.constants import GEOMETRIC_TOLERANCE, EPSILON



# ==============================================================================
# Camera Fitting & Auto-Framing Math
# ==============================================================================

def compute_camera_fit(
    bbox: Tuple[np.ndarray, np.ndarray, np.ndarray],
    fov_degrees: float,
    aspect: float,
    forward: np.ndarray,
    world_up: Optional[np.ndarray] = None,
    margin: float = 0.02
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Calculate camera eye position and distance so the entire 3D bounding box
    fits within the perspective projection view frustum.

    Args:
        bbox: Tuple of (min_xyz, max_xyz, size_xyz) in millimeters.
        fov_degrees: Vertical field of view in degrees.
        aspect: Viewport aspect ratio (width / height).
        forward: Normalized look direction vector pointing from camera to target.
        world_up: Optional world up reference vector (defaults to +Z or +Y if looking along Z).
        margin: Safety padding fraction around frustum borders (default 0.02 = 2%).

    Returns:
        (eye, target, distance)
    """
    min_xyz, max_xyz, size_xyz = bbox
    center = (min_xyz + max_xyz) / 2.0
    
    # Normalize forward vector
    f = np.asarray(forward, dtype=np.float32)
    norm_f = float(np.linalg.norm(f))
    if norm_f < 1e-6:
        f = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        f = f / norm_f

    # Choose appropriate up vector
    if world_up is None:
        if abs(float(f[2])) > 0.999:  # Looking straight down or up along Z
            w_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # +Y is up on screen
        else:
            w_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # +Z is up on screen
    else:
        w_up = np.asarray(world_up, dtype=np.float32)

    # Compute camera right and up basis vectors
    r = np.cross(f, w_up)
    norm_r = float(np.linalg.norm(r))
    if norm_r < 1e-6:
        alt_up = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(f[1])) < 0.99 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        r = np.cross(f, alt_up)
        r = r / max(1e-6, float(np.linalg.norm(r)))
    else:
        r = r / norm_r

    u = np.cross(r, f)
    u = u / max(1e-6, float(np.linalg.norm(u)))

    # Frustum half-tangents
    fov_y_rad = math.radians(fov_degrees)
    safe_margin = max(0.0, min(0.4, margin))
    tan_half_y = math.tan(fov_y_rad / 2.0) * (1.0 - safe_margin)
    tan_half_x = tan_half_y * aspect

    # 8 Bounding Box corners
    corners = np.array([
        [min_xyz[0], min_xyz[1], min_xyz[2]],
        [min_xyz[0], min_xyz[1], max_xyz[2]],
        [min_xyz[0], max_xyz[1], min_xyz[2]],
        [min_xyz[0], max_xyz[1], max_xyz[2]],
        [max_xyz[0], min_xyz[1], min_xyz[2]],
        [max_xyz[0], min_xyz[1], max_xyz[2]],
        [max_xyz[0], max_xyz[1], min_xyz[2]],
        [max_xyz[0], max_xyz[1], max_xyz[2]],
    ], dtype=np.float32)

    # Calculate minimum distance along forward direction to contain all corners
    required_d = 10.0
    for p in corners:
        rel = p - center
        cam_x = abs(float(np.dot(rel, r)))
        cam_y = abs(float(np.dot(rel, u)))
        cam_z_rel = float(np.dot(rel, f))

        req_dist_x = cam_x / max(EPSILON, tan_half_x)
        req_dist_y = cam_y / max(EPSILON, tan_half_y)
        req_z = max(req_dist_x, req_dist_y)

        d_corner = req_z - cam_z_rel
        if d_corner > required_d:
            required_d = d_corner

    eye = center - required_d * f
    return eye, center, required_d


def parse_orientation(orientation: Union[str, Sequence[float], np.ndarray]) -> np.ndarray:
    """
    Parse orientation specification into a normalized look direction vector (forward).

    Supports:
        - Named Presets:
            'top': [0, 0, -1] (looking straight down from above)
            'bottom': [0, 0, 1] (looking up from below)
            'front': [0, 1, 0] (looking along +Y)
            'back': [0, -1, 0] (looking along -Y)
            'left': [1, 0, 0] (looking along +X)
            'right': [-1, 0, 0] (looking along -X)
            'iso' / 'isometric': [-1, -1, -0.8] (standard CAD isometric)
            'iso_nw': [1, -1, -0.8]
            'iso_se': [-1, 1, -0.8]
            'iso_sw': [1, 1, -0.8]
        - 3D Vector: [dx, dy, dz] pointing from camera towards target
        - Euler / Polar Angles: [yaw_deg, pitch_deg]
    """
    if isinstance(orientation, str):
        key = orientation.strip().lower().replace("-", "_").replace(" ", "_")
        presets = {
            "top": np.array([0.0, 0.0, -1.0], dtype=np.float32),
            "bottom": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "front": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "back": np.array([0.0, -1.0, 0.0], dtype=np.float32),
            "left": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "right": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            "side": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            "iso": np.array([-1.0, -1.0, -0.8], dtype=np.float32),
            "isometric": np.array([-1.0, -1.0, -0.8], dtype=np.float32),
            "iso_nw": np.array([1.0, -1.0, -0.8], dtype=np.float32),
            "iso_se": np.array([-1.0, 1.0, -0.8], dtype=np.float32),
            "iso_sw": np.array([1.0, 1.0, -0.8], dtype=np.float32),
        }
        if key in presets:
            vec = presets[key]
            return vec / np.linalg.norm(vec)
        # Try comma-separated or space-separated floats
        parts = key.replace(",", " ").split()
        if len(parts) in (2, 3):
            try:
                floats = [float(p) for p in parts]
                return parse_orientation(floats)
            except ValueError:
                pass
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)

    arr = np.asarray(orientation, dtype=np.float32).flatten()
    if len(arr) == 3:
        norm = float(np.linalg.norm(arr))
        return (arr / norm) if norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
    elif len(arr) == 2:
        # [yaw_degrees, pitch_degrees]
        yaw = math.radians(float(arr[0]))
        pitch = math.radians(float(arr[1]))
        cp = math.cos(pitch)
        sp = math.sin(pitch)
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        vec = np.array([-cp * sy, cp * cy, -sp], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

    return np.array([0.0, 0.0, -1.0], dtype=np.float32)


def setup_camera_for_scene(
    model: MeshObject,
    position: Optional[Sequence[float]] = None,
    orientation: Optional[Union[str, Sequence[float], np.ndarray]] = None,
    target: Optional[Sequence[float]] = None,
    fov_degrees: float = 55.0,
    aspect: float = 16.0 / 9.0,
    margin: float = 0.02
) -> FlyingCamera:
    """
    Configure a 3D camera following exact framing and orientation rules:

    1. If position AND orientation are NOT set:
       Orient camera top-to-bottom and position so the whole bounding box exactly fits the view.
    2. If position is NOT set (but orientation IS set):
       Position camera along the orientation vector so the whole bounding box exactly fits the view.
    3. If orientation is NOT set (but position IS set):
       Orient camera to look directly at the middle of the scene's bounding box.
    4. If both position AND orientation are set:
       Position camera at given coordinates with given orientation.

    Args:
        model: Target 3D MeshObject or Group.
        position: Optional [X, Y, Z] camera coordinates in mm.
        orientation: Optional preset name ('top', 'iso', etc.) or direction vector.
        target: Optional explicit look-at target [X, Y, Z].
        fov_degrees: Perspective FOV in degrees.
        aspect: Viewport aspect ratio (W / H).
        margin: Padding margin fraction.

    Returns:
        Configured FlyingCamera instance.
    """
    min_xyz, max_xyz, size_xyz = model.bounding_box
    if np.all(size_xyz == 0):
        bones = _collect_bones(model)
        if bones:
            pts = np.vstack([np.vstack([b.world_head, b.world_tail]) for b in bones]).astype(np.float32)
            min_xyz = pts.min(axis=0)
            max_xyz = pts.max(axis=0)
            size_xyz = np.maximum(max_xyz - min_xyz, 1.0)
        else:
            min_xyz = np.array([-25.0, -25.0, 0.0], dtype=np.float32)
            max_xyz = np.array([25.0, 25.0, 20.0], dtype=np.float32)
            size_xyz = max_xyz - min_xyz
    bbox = (min_xyz, max_xyz, size_xyz)
    center = (min_xyz + max_xyz) / 2.0

    pos_set = position is not None
    ori_set = orientation is not None

    # Condition 1: Neither position nor orientation are set -> Top-down exact fit
    if not pos_set and not ori_set:
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # +Y is up on screen
        eye, tgt, _ = compute_camera_fit(bbox, fov_degrees, aspect, forward, world_up=world_up, margin=margin)
        return FlyingCamera(eye=eye, target=tgt, fov_degrees=fov_degrees)

    # Condition 2: Position is NOT set, orientation IS set -> Orient and exact fit
    elif not pos_set and ori_set:
        forward = parse_orientation(orientation)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(forward[2])) > 0.999 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        eye, tgt, _ = compute_camera_fit(bbox, fov_degrees, aspect, forward, world_up=world_up, margin=margin)
        return FlyingCamera(eye=eye, target=tgt, fov_degrees=fov_degrees)

    # Condition 3: Position IS set, orientation is NOT set -> Look at middle of bounding box
    elif pos_set and not ori_set:
        eye = np.asarray(position, dtype=np.float32).reshape(3)
        tgt = np.asarray(target, dtype=np.float32).reshape(3) if target is not None else center
        return FlyingCamera(eye=eye, target=tgt, fov_degrees=fov_degrees)

    # Condition 4: Both position and orientation ARE set
    else:
        eye = np.asarray(position, dtype=np.float32).reshape(3)
        if target is not None:
            tgt = np.asarray(target, dtype=np.float32).reshape(3)
        else:
            forward = parse_orientation(orientation)
            tgt = eye + forward * 100.0
        return FlyingCamera(eye=eye, target=tgt, fov_degrees=fov_degrees)


# ==============================================================================
# Pillow Software Rasterizer
# ==============================================================================

def render_scene_to_image(
    model: MeshObject,
    camera: Optional[FlyingCamera] = None,
    width: int = 1920,
    height: int = 1080,
    render_mode: str = "Shaded + Wireframe",
    bg_color: Optional[Tuple[int, int, int, int]] = (26, 29, 36, 255),
    supersample: int = 1,
    light_dir: Optional[np.ndarray] = None,
    ambient_intensity: float = 0.38,
    diffuse_intensity: float = 0.62,
    cull_backfaces: bool = True,
    show_bbox: bool = False,
    show_grid: bool = False,
    show_axes: bool = False,
    show_bones: bool = False,
    xray_bones: bool = False,
    bone_labels: bool = False,
    bone_axes: bool = False,
    rig_guides: Optional[Any] = None,
    show_guides: bool = False,
    xray_guides: bool = False,
    guide_labels: bool = False,
    show_rulers: bool = False,
    ruler_step: Optional[float] = None,
    ruler_bbox: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    use_opengl: Optional[bool] = None,
) -> Image.Image:
    """
    Render 3D model to a crisp PIL Image using hardware OpenGL Z-buffering when
    available (eliminating triangle-sorting overlap artifacts), with automatic
    fallback to vectorized software Painter's rasterization, optional X-ray bone
    gizmo overlays, and supersampling anti-aliasing.
    """
    scale = max(1, min(4, int(supersample)))
    w_render = width * scale
    h_render = height * scale
    draw_bones = bool(show_bones or xray_bones or bone_axes)
    draw_guides = bool((show_guides or xray_guides or guide_labels) and rig_guides is not None)
    xray_mesh = bool(xray_bones or xray_guides)
    bones = _collect_bones(model) if draw_bones else []

    # Setup camera if not provided
    if camera is None:
        camera = setup_camera_for_scene(model, aspect=float(width) / float(height))

    # Retrieve mesh world coordinates
    verts = model.vertices
    faces = model.faces
    normals = model.normals

    if (len(verts) == 0 or len(faces) == 0) and not bones and not draw_guides:
        base_color = bg_color if bg_color is not None else (0, 0, 0, 0)
        return Image.new("RGBA", (width, height), base_color)

    # Initialize canvas
    canvas_color = bg_color if bg_color is not None else (0, 0, 0, 0)
    img = Image.new("RGBA", (w_render, h_render), canvas_color)
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Draw optional ground grid (behind model)
    if show_grid:
        _draw_ground_grid(draw, camera, w_render, h_render, scale=scale)

    # 1b. Draw optional world-space coordinate grid behind model (rulers drawn on top after mesh)
    if show_rulers:
        _draw_coordinate_rulers(
            draw, camera, ruler_bbox if ruler_bbox is not None else model.bounding_box, w_render, h_render,
            scale=scale, step_mm=ruler_step, draw_grid_lines=True, draw_ticks=False,
        )

    if len(verts) > 0 and len(faces) > 0:
        rendered_via_gl = False
        want_gl = (use_opengl is True) or (use_opengl is None and not xray_mesh)
        if want_gl:
            try:
                from .gl_preview import HAS_OPENGL, OpenGLOffscreenRenderer
                if HAS_OPENGL:
                    gl_ren = OpenGLOffscreenRenderer(width=w_render, height=h_render)
                    try:
                        ld_gl = (
                            np.asarray(light_dir, dtype=np.float32)
                            if light_dir is not None
                            else np.array([0.4, -0.5, 0.77], dtype=np.float32)
                        )
                        pixels = gl_ren.render(
                            camera=camera,
                            model=model,
                            render_mode=render_mode,
                            show_grid=False,
                            show_axes=False,
                            show_bbox=False,
                            backface_culling=cull_backfaces,
                            light_dir=ld_gl,
                            ambient=ambient_intensity,
                            diffuse=diffuse_intensity,
                            clear_color=(0.0, 0.0, 0.0, 0.0),
                        )
                        if pixels is not None and pixels.size == h_render * w_render * 4:
                            rgba_u8 = np.clip(
                                pixels.reshape((h_render, w_render, 4)) * 255.0, 0.0, 255.0
                            ).astype(np.uint8)
                            gl_img = Image.fromarray(rgba_u8, mode="RGBA")
                            img.alpha_composite(gl_img)
                            rendered_via_gl = True
                    finally:
                        gl_ren.cleanup()
            except Exception:
                rendered_via_gl = False

        if not rendered_via_gl:
            # Project 3D World vertices to 2D Screen points
            screen_pts, depths, valid = camera.project_points(verts, w_render, h_render, origin_x=0.0, origin_y=0.0)

            # Extract triangle vertices
            tri0 = screen_pts[faces[:, 0]]
            tri1 = screen_pts[faces[:, 1]]
            tri2 = screen_pts[faces[:, 2]]

            # Vectorized 2D Screen-space Backface Culling
            cross2d = (tri1[:, 0] - tri0[:, 0]) * (tri2[:, 1] - tri0[:, 1]) - (tri1[:, 1] - tri0[:, 1]) * (tri2[:, 0] - tri0[:, 0])
            valid_tri = valid[faces[:, 0]] & valid[faces[:, 1]] & valid[faces[:, 2]]

            if cull_backfaces:
                vis_mask = valid_tri & (cross2d < 0)
            else:
                vis_mask = valid_tri

            vis_indices = np.where(vis_mask)[0]

            if len(vis_indices) > 0:
                # Vectorized Depth Sorting (Painter's algorithm)
                face_depths = (depths[faces[vis_indices, 0]] + depths[faces[vis_indices, 1]] + depths[faces[vis_indices, 2]]) / 3.0
                sort_order = vis_indices[np.argsort(-face_depths)]

                # Directional Lighting
                if light_dir is None:
                    ld = np.array([0.4, -0.5, 0.77], dtype=np.float32)
                else:
                    ld = np.asarray(light_dir, dtype=np.float32)
                norm_ld = float(np.linalg.norm(ld))
                ld = (ld / norm_ld) if norm_ld > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

                if len(normals) == len(faces):
                    dot_n = np.clip(np.dot(normals[sort_order], ld), 0.0, 1.0)
                    intensities = ambient_intensity + diffuse_intensity * dot_n
                else:
                    intensities = np.full(len(sort_order), 0.75, dtype=np.float32)

                # Extract Per-Face Base Colors
                if hasattr(model, "face_colors") and len(model.face_colors) == len(faces):
                    face_cols = model.face_colors[sort_order]
                    base_r = face_cols[:, 0]
                    base_g = face_cols[:, 1]
                    base_b = face_cols[:, 2]
                    base_a = face_cols[:, 3]
                else:
                    mr, mg, mb, ma = model.color
                    n_sorted = len(sort_order)
                    base_r = np.full(n_sorted, mr, dtype=np.float32)
                    base_g = np.full(n_sorted, mg, dtype=np.float32)
                    base_b = np.full(n_sorted, mb, dtype=np.float32)
                    base_a = np.full(n_sorted, ma, dtype=np.uint8)

                r_vals = np.clip(base_r * intensities, 0, 255).astype(np.int32)
                g_vals = np.clip(base_g * intensities, 0, 255).astype(np.int32)
                b_vals = np.clip(base_b * intensities, 0, 255).astype(np.int32)

                p0_sorted = tri0[sort_order]
                p1_sorted = tri1[sort_order]
                p2_sorted = tri2[sort_order]

                mode_clean = render_mode.strip().lower()
                is_shaded = "shaded" in mode_clean
                is_wire = "wire" in mode_clean
                alpha_scale = 0.65 if xray_mesh else 1.0

                line_w = max(1, scale)

                for k in range(len(sort_order)):
                    r, g, b = int(r_vals[k]), int(g_vals[k]), int(b_vals[k])
                    a = int(max(30, min(255, round(int(base_a[k]) * alpha_scale))))
                    poly = [
                        (float(p0_sorted[k, 0]), float(p0_sorted[k, 1])),
                        (float(p1_sorted[k, 0]), float(p1_sorted[k, 1])),
                        (float(p2_sorted[k, 0]), float(p2_sorted[k, 1])),
                    ]

                    if is_shaded and is_wire:
                        fill_color = (r, g, b, a)
                        outline_color = (min(255, r + 38), min(255, g + 38), min(255, b + 38), min(255, a + 40))
                        draw.polygon(poly, fill=fill_color, outline=outline_color, width=line_w)
                    elif is_shaded:
                        fill_color = (r, g, b, a)
                        draw.polygon(poly, fill=fill_color, outline=fill_color)
                    else:  # Pure Wireframe
                        wire_color = (80, 200, 255, 255)
                        draw.polygon(poly, fill=None, outline=wire_color, width=line_w)

    # 8. Draw optional skeleton / X-ray bone gizmo overlay on top
    if draw_bones and bones:
        _draw_bones_overlay(
            draw, camera, bones, w_render, h_render,
            scale=scale, show_labels=bone_labels, show_axes=bone_axes,
        )

    # 8b. Draw optional Auto-Rig Guide Pins & edges overlay on top
    if draw_guides and rig_guides is not None:
        _draw_rig_guides_overlay(
            draw, camera, rig_guides, w_render, h_render,
            scale=scale, show_labels=guide_labels,
        )

    # 9. Draw optional bounding box cage
    if show_bbox:
        _draw_bounding_box(draw, camera, model.bounding_box, w_render, h_render, scale=scale)

    # 10. Draw optional RGB axes
    if show_axes:
        _draw_coordinate_axes(draw, camera, w_render, h_render, scale=scale)

    # 10b. Draw optional millimeter ruler tick marks & labels on top along left/bottom edges
    if show_rulers:
        _draw_coordinate_rulers(
            draw, camera, ruler_bbox if ruler_bbox is not None else model.bounding_box, w_render, h_render,
            scale=scale, step_mm=ruler_step, draw_grid_lines=False, draw_ticks=True,
        )

    # 11. Downsample for Anti-Aliasing (SSAA)
    if scale > 1:
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    return img


def render_scene_to_file(
    filepath: Union[str, Path],
    model: MeshObject,
    camera: Optional[FlyingCamera] = None,
    width: int = 1920,
    height: int = 1080,
    **kwargs
) -> Path:
    """
    Render 3D model to an image file.

    Args:
        filepath: Target output file path (e.g. 'preview.png').
        model: 3D MeshObject or Group.
        camera: Optional FlyingCamera instance.
        width: Output image width.
        height: Output image height.
        **kwargs: Additional render options passed to render_scene_to_image.

    Returns:
        Path to saved file.
    """
    out_path = Path(filepath).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = render_scene_to_image(
        model=model,
        camera=camera,
        width=width,
        height=height,
        **kwargs
    )

    ext = out_path.suffix.lower()
    save_img = img

    # JPEG does not support alpha channel
    if ext in (".jpg", ".jpeg", ".jpe"):
        if img.mode in ("RGBA", "LA"):
            bg_color = kwargs.get("bg_color") or (26, 29, 36, 255)
            bg = Image.new("RGB", img.size, bg_color[:3])
            mask = img.split()[-1]
            bg.paste(img.convert("RGB"), mask=mask)
            save_img = bg
        else:
            save_img = img.convert("RGB")
        save_img.save(str(out_path), quality=kwargs.get("quality", 95))
    elif ext in (".bmp",):
        if img.mode == "RGBA":
            save_img = img.convert("RGB")
        save_img.save(str(out_path))
    elif ext in (".webp",):
        save_img.save(str(out_path), quality=kwargs.get("quality", 95))
    else:
        save_img.save(str(out_path))

    return out_path


# ==============================================================================
# Helper Drawing Utilities (Grid, Bounding Box, Axes)
# ==============================================================================

def _draw_ground_grid(
    draw: ImageDraw.ImageDraw,
    camera: FlyingCamera,
    view_width: int,
    view_height: int,
    grid_size: float = 300.0,
    grid_step: float = 20.0,
    scale: int = 1
) -> None:
    """Draw floor / build plate grid lines on canvas."""
    half = grid_size / 2.0
    lines = []
    
    # Lines along X
    y = -half
    while y <= half + GEOMETRIC_TOLERANCE:
        lines.append((np.array([-half, y, 0.0], dtype=np.float32), np.array([half, y, 0.0], dtype=np.float32)))
        y += grid_step

    # Lines along Y
    x = -half
    while x <= half + GEOMETRIC_TOLERANCE:
        lines.append((np.array([x, -half, 0.0], dtype=np.float32), np.array([x, half, 0.0], dtype=np.float32)))
        x += grid_step

    all_pts = np.vstack([p for pair in lines for p in pair])
    screen_pts, _, valid = camera.project_points(all_pts, view_width, view_height)

    grid_color = (48, 55, 68, 140)
    for i in range(0, len(screen_pts), 2):
        if valid[i] and valid[i + 1]:
            p0 = (float(screen_pts[i, 0]), float(screen_pts[i, 1]))
            p1 = (float(screen_pts[i + 1, 0]), float(screen_pts[i + 1, 1]))
            draw.line([p0, p1], fill=grid_color, width=max(1, scale))


def _draw_bounding_box(
    draw: ImageDraw.ImageDraw,
    camera: FlyingCamera,
    bbox: Tuple[np.ndarray, np.ndarray, np.ndarray],
    view_width: int,
    view_height: int,
    scale: int = 1
) -> None:
    """Draw 3D bounding box wireframe lines."""
    min_p, max_p, _ = bbox
    corners = np.array([
        [min_p[0], min_p[1], min_p[2]],
        [max_p[0], min_p[1], min_p[2]],
        [max_p[0], max_p[1], min_p[2]],
        [min_p[0], max_p[1], min_p[2]],
        [min_p[0], min_p[1], max_p[2]],
        [max_p[0], min_p[1], max_p[2]],
        [max_p[0], max_p[1], max_p[2]],
        [min_p[0], max_p[1], max_p[2]],
    ], dtype=np.float32)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    screen_pts, _, valid = camera.project_points(corners, view_width, view_height)
    box_color = (240, 180, 50, 180)

    for i0, i1 in edges:
        if valid[i0] and valid[i1]:
            p0 = (float(screen_pts[i0, 0]), float(screen_pts[i0, 1]))
            p1 = (float(screen_pts[i1, 0]), float(screen_pts[i1, 1]))
            draw.line([p0, p1], fill=box_color, width=max(1, int(1.5 * scale)))


def _draw_coordinate_axes(
    draw: ImageDraw.ImageDraw,
    camera: FlyingCamera,
    view_width: int,
    view_height: int,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    length: float = 35.0,
    scale: int = 1
) -> None:
    """Draw RGB 3D Coordinate axes (X=Red, Y=Green, Z=Blue)."""
    o = np.asarray(origin, dtype=np.float32)
    pts = np.array([
        o,
        o + np.array([length, 0.0, 0.0], dtype=np.float32),
        o + np.array([0.0, length, 0.0], dtype=np.float32),
        o + np.array([0.0, 0.0, length], dtype=np.float32),
    ], dtype=np.float32)

    screen_pts, _, valid = camera.project_points(pts, view_width, view_height)
    if not valid[0]:
        return

    p_orig = (float(screen_pts[0, 0]), float(screen_pts[0, 1]))
    axes_data = [
        (1, (240, 60, 60, 255)),   # X: Red
        (2, (60, 220, 80, 255)),   # Y: Green
        (3, (60, 120, 240, 255)),  # Z: Blue
    ]
    for idx, color in axes_data:
        if valid[idx]:
            p_end = (float(screen_pts[idx, 0]), float(screen_pts[idx, 1]))
            draw.line([p_orig, p_end], fill=color, width=max(1, 2 * scale))


def _collect_bones(model: Any) -> List[Any]:
    """Recursively collect all visible Bone instances in a CAD scene hierarchy."""
    from ..geometry.bone import Bone
    from ..geometry.object_group import ObjectGroup

    bones: List[Any] = []
    seen: set = set()

    def _walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, Bone):
            if id(node) not in seen and getattr(node, "visible", True) and getattr(node, "show_gizmo", True):
                seen.add(id(node))
                bones.append(node)
            for child in getattr(node, "children", []):
                _walk(child)
            return
        if isinstance(node, ObjectGroup):
            for child in getattr(node, "children", []):
                _walk(child)

    _walk(model)
    return bones


def _draw_rig_guides_overlay(
    draw: ImageDraw.ImageDraw,
    camera: FlyingCamera,
    rig_guides: Any,
    view_width: int,
    view_height: int,
    scale: int = 1,
    show_labels: bool = False,
) -> None:
    """Draw Auto-Rig Guide Pin spheres, hierarchy edges, and optional labels over a rendered image."""
    pins = getattr(rig_guides, "pins", None)
    if not isinstance(pins, dict) or not pins:
        return

    pin_names = sorted(pins.keys())
    coords = np.asarray([pins[k] for k in pin_names], dtype=np.float32)
    screen_pts, _, valid = camera.project_points(coords, view_width, view_height)
    name_to_idx = {name: i for i, name in enumerate(pin_names)}

    # 1. Draw guide hierarchy edges
    edges_fn = getattr(rig_guides, "get_all_edges", None)
    edges = edges_fn() if callable(edges_fn) else getattr(rig_guides, "custom_edges", [])
    edge_w = max(2, int(2.0 * scale))
    for a, b in edges:
        ia = name_to_idx.get(str(a).strip().lower())
        ib = name_to_idx.get(str(b).strip().lower())
        if ia is None or ib is None or not (valid[ia] and valid[ib]):
            continue
        p0 = (float(screen_pts[ia, 0]), float(screen_pts[ia, 1]))
        p1 = (float(screen_pts[ib, 0]), float(screen_pts[ib, 1]))
        draw.line([p0, p1], fill=(255, 220, 90, 235), width=edge_w)

    # 2. Draw guide pin markers (L=green, R=coral/orange, midline=cyan, root=gold)
    root_pin = str((getattr(rig_guides, "metadata", None) or {}).get("root_pin", "pelvis")).lower()
    r = max(4, int(4.5 * scale))
    outline_w = max(1, scale)
    for i, name in enumerate(pin_names):
        if not valid[i]:
            continue
        sx, sy = float(screen_pts[i, 0]), float(screen_pts[i, 1])
        low = name.lower()
        if low == root_pin:
            fill = (255, 215, 0, 255)
        elif low.endswith("_l"):
            fill = (70, 230, 120, 255)
        elif low.endswith("_r"):
            fill = (255, 110, 80, 255)
        else:
            fill = (60, 220, 255, 255)
        draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=fill, outline=(12, 16, 24, 255), width=outline_w)
        if show_labels:
            lx = sx + r + 3 * scale
            ly = sy - 6 * scale
            tw = len(name) * 6 * scale + 6 * scale
            th = 13 * scale
            draw.rectangle([lx - 2, ly - 1, lx + tw, ly + th], fill=(12, 16, 24, 185))
            draw.text((lx + 2, ly + 1), name, fill=(240, 248, 255, 255))


def _draw_bones_overlay(
    draw: ImageDraw.ImageDraw,
    camera: FlyingCamera,
    bones: List[Any],
    view_width: int,
    view_height: int,
    scale: int = 1,
    show_labels: bool = False,
    show_axes: bool = False,
) -> None:
    """Draw Maya-style bone diamond wireframes and joint pivots over a rendered image."""
    shadow_col = (10, 12, 18, 220)
    line_w = max(1, int(round(1.6 * scale)))
    shadow_w = line_w + max(1, scale)
    joint_r = max(3, int(round(3.5 * scale)))

    for bone in bones:
        bone_col = tuple(int(c) for c in getattr(bone, "color", (235, 215, 175, 255)))
        if len(bone_col) == 3:
            bone_col = (*bone_col, 255)
        joint_col = tuple(int(c) for c in getattr(bone, "joint_color", (80, 180, 255, 255)))
        if len(joint_col) == 3:
            joint_col = (*joint_col, 255)

        segs = bone.get_wireframe_segments(world_space=True)
        if segs:
            all_pts = np.vstack([p for pair in segs for p in pair]).astype(np.float32)
            s_pts, _, valid = camera.project_points(all_pts, view_width, view_height)
            for i in range(0, len(s_pts), 2):
                if valid[i] and valid[i + 1]:
                    p0 = (float(s_pts[i, 0]), float(s_pts[i, 1]))
                    p1 = (float(s_pts[i + 1, 0]), float(s_pts[i + 1, 1]))
                    draw.line([p0, p1], fill=shadow_col, width=shadow_w)
                    draw.line([p0, p1], fill=bone_col, width=line_w)

        head_pt = np.asarray(bone.world_head, dtype=np.float32).reshape(1, 3)
        h_scr, _, h_val = camera.project_points(head_pt, view_width, view_height)
        if h_val[0]:
            hx, hy = float(h_scr[0, 0]), float(h_scr[0, 1])
            draw.ellipse(
                [hx - joint_r - 1, hy - joint_r - 1, hx + joint_r + 1, hy + joint_r + 1],
                fill=shadow_col,
            )
            draw.ellipse(
                [hx - joint_r, hy - joint_r, hx + joint_r, hy + joint_r],
                fill=joint_col,
            )
            if show_labels:
                draw.text((hx + joint_r + 3, hy - joint_r), str(bone.name), fill=(255, 245, 200, 255))
            if show_axes:
                R_w = np.asarray(bone.world_rotation_matrix, dtype=np.float32)
                h_pos = np.asarray(bone.world_head, dtype=np.float32)
                ax_len = float(
                    np.clip(
                        float(bone.length) * 0.4,
                        max(float(bone.radius) * 1.8, 1.5),
                        max(float(bone.length) * 0.7, 2.5),
                    )
                )
                tips = np.vstack([
                    h_pos + R_w[:, 0] * ax_len,
                    h_pos + R_w[:, 1] * ax_len,
                    h_pos + R_w[:, 2] * (ax_len * 0.8),
                ])
                t_scr, _, t_val = camera.project_points(tips, view_width, view_height)
                ax_cols = (
                    (255, 75, 75, 255),   # +X Red (Hinge)
                    (75, 240, 110, 255),  # +Y Green (Dorsal)
                    (85, 165, 255, 255),  # +Z Blue (Shaft)
                )
                ax_w = max(1, int(round(1.8 * scale)))
                for ax_i in range(3):
                    if ax_i < len(t_val) and t_val[ax_i]:
                        tp = (float(t_scr[ax_i, 0]), float(t_scr[ax_i, 1]))
                        draw.line([(hx, hy), tp], fill=shadow_col, width=ax_w + max(1, scale))
                        draw.line([(hx, hy), tp], fill=ax_cols[ax_i], width=ax_w)


def _choose_nice_ruler_step(span_mm: float, target_ticks: int = 8) -> float:
    """Pick a clean human/vision-readable millimeter grid step (1, 2, 5 x 10^k)."""
    if span_mm <= 1e-6:
        return 10.0
    raw = span_mm / max(2, int(target_ticks))
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * base
        if step >= raw:
            return float(step)
    return float(10.0 * base)


def _draw_coordinate_rulers(
    draw: ImageDraw.ImageDraw,
    camera: FlyingCamera,
    bbox: Tuple[np.ndarray, np.ndarray, np.ndarray],
    view_width: int,
    view_height: int,
    scale: int = 1,
    step_mm: Optional[float] = None,
    draw_grid_lines: bool = True,
    draw_ticks: bool = True,
) -> None:
    """
    Draw a world-space millimeter coordinate grid and labeled edge rulers (X/Y/Z in mm)
    aligned with the camera's nearest horizontal & vertical cardinal axes.

    Enables multimodal agents and engineers to read exact millimeter coordinates
    directly off orthographic front/side/top screenshots.
    """
    min_p, max_p, size_p = bbox
    min_p = np.asarray(min_p, dtype=np.float64)
    max_p = np.asarray(max_p, dtype=np.float64)
    size_p = np.asarray(size_p, dtype=np.float64)
    if np.all(size_p <= 1e-6):
        min_p = np.array([-50.0, -50.0, 0.0], dtype=np.float64)
        max_p = np.array([50.0, 50.0, 100.0], dtype=np.float64)
        size_p = max_p - min_p
    center = 0.5 * (min_p + max_p)

    cam_right = np.asarray(camera.right, dtype=np.float64)
    cam_up = np.asarray(camera.up, dtype=np.float64)
    axis_names = ("X", "Y", "Z")
    axis_colors = (
        (245, 110, 110, 255),  # X: soft red
        (110, 235, 130, 255),  # Y: soft green
        (110, 180, 255, 255),  # Z: soft blue
    )

    h_idx = int(np.argmax(np.abs(cam_right)))
    # Choose vertical axis distinct from h_idx with highest alignment to camera.up
    v_candidates = [i for i in (0, 1, 2) if i != h_idx]
    v_idx = max(v_candidates, key=lambda i: abs(float(cam_up[i])))

    span_h = float(max(size_p[h_idx], 1.0))
    span_v = float(max(size_p[v_idx], 1.0))
    step = float(step_mm) if (step_mm is not None and float(step_mm) > 0.0) else _choose_nice_ruler_step(max(span_h, span_v), target_ticks=8)

    pad_h = max(step, span_h * 0.25)
    pad_v = max(step, span_v * 0.25)
    h_start = math.floor((min_p[h_idx] - pad_h) / step) * step
    h_end = math.ceil((max_p[h_idx] + pad_h) / step) * step
    v_start = math.floor((min_p[v_idx] - pad_v) / step) * step
    v_end = math.ceil((max_p[v_idx] + pad_v) / step) * step

    # Cap tick count so extreme step_mm never stalls rendering
    max_ticks = 60
    h_ticks = np.arange(h_start, h_end + step * 0.5, step, dtype=np.float64)
    if len(h_ticks) > max_ticks:
        h_ticks = np.linspace(h_start, h_end, max_ticks)
    v_ticks = np.arange(v_start, v_end + step * 0.5, step, dtype=np.float64)
    if len(v_ticks) > max_ticks:
        v_ticks = np.linspace(v_start, v_end, max_ticks)

    grid_col = (120, 155, 200, 75)
    zero_col = (255, 205, 85, 130)
    tick_bg = (14, 17, 24, 210)
    line_w = max(1, scale)
    tick_len = 6 * scale
    bar_h = 22 * scale
    bar_w = 48 * scale

    def _fmt(val: float) -> str:
        if abs(val) < 1e-6:
            return "0"
        if abs(val - round(val)) < 1e-4:
            return str(int(round(val)))
        return f"{val:.1f}"

    # 1. Background world-space grid lines on the focal plane through `center`
    if draw_grid_lines:
        for hv in h_ticks:
            p0 = center.copy()
            p1 = center.copy()
            p0[h_idx] = hv
            p1[h_idx] = hv
            p0[v_idx] = v_start
            p1[v_idx] = v_end
            sc, _, val = camera.project_points(np.vstack([p0, p1]).astype(np.float32), view_width, view_height)
            if len(val) == 2 and bool(val[0]) and bool(val[1]):
                col = zero_col if abs(hv) < 1e-5 else grid_col
                draw.line([(float(sc[0, 0]), float(sc[0, 1])), (float(sc[1, 0]), float(sc[1, 1]))], fill=col, width=line_w)

        for vv in v_ticks:
            p0 = center.copy()
            p1 = center.copy()
            p0[v_idx] = vv
            p1[v_idx] = vv
            p0[h_idx] = h_start
            p1[h_idx] = h_end
            sc, _, val = camera.project_points(np.vstack([p0, p1]).astype(np.float32), view_width, view_height)
            if len(val) == 2 and bool(val[0]) and bool(val[1]):
                col = zero_col if abs(vv) < 1e-5 else grid_col
                draw.line([(float(sc[0, 0]), float(sc[0, 1])), (float(sc[1, 0]), float(sc[1, 1]))], fill=col, width=line_w)

    # 2. Foreground ruler strips + numeric millimeter labels along bottom (horizontal) & left (vertical) edges
    if draw_ticks:
        draw.rectangle([0, view_height - bar_h, view_width, view_height], fill=tick_bg)
        draw.rectangle([0, 0, bar_w, view_height - bar_h], fill=tick_bg)
        draw.line([(bar_w, view_height - bar_h), (view_width, view_height - bar_h)], fill=(90, 115, 150, 200), width=line_w)
        draw.line([(bar_w, 0), (bar_w, view_height - bar_h)], fill=(90, 115, 150, 200), width=line_w)

        # Horizontal ruler ticks along bottom edge
        h_pts = []
        for hv in h_ticks:
            pt = center.copy()
            pt[h_idx] = hv
            h_pts.append(pt)
        if h_pts:
            sc_h, _, val_h = camera.project_points(np.asarray(h_pts, dtype=np.float32), view_width, view_height)
            last_x = -1e9
            min_gap_x = 34 * scale
            for i, hv in enumerate(h_ticks):
                if not bool(val_h[i]):
                    continue
                sx = float(sc_h[i, 0])
                if sx < bar_w + 6 * scale or sx > view_width - 30 * scale:
                    continue
                draw.line([(sx, view_height - bar_h), (sx, view_height - bar_h + tick_len)], fill=axis_colors[h_idx], width=line_w)
                if abs(sx - last_x) >= min_gap_x:
                    lbl = _fmt(float(hv))
                    draw.text((sx - 8 * scale, view_height - bar_h + tick_len + 1), lbl, fill=(230, 240, 255, 255))
                    last_x = sx

        # Vertical ruler ticks along left edge
        v_pts = []
        for vv in v_ticks:
            pt = center.copy()
            pt[v_idx] = vv
            v_pts.append(pt)
        if v_pts:
            sc_v, _, val_v = camera.project_points(np.asarray(v_pts, dtype=np.float32), view_width, view_height)
            last_y = -1e9
            min_gap_y = 18 * scale
            for i, vv in enumerate(v_ticks):
                if not bool(val_v[i]):
                    continue
                sy = float(sc_v[i, 1])
                if sy < 24 * scale or sy > view_height - bar_h - 10 * scale:
                    continue
                draw.line([(bar_w - tick_len, sy), (bar_w, sy)], fill=axis_colors[v_idx], width=line_w)
                if abs(sy - last_y) >= min_gap_y:
                    lbl = _fmt(float(vv))
                    draw.text((4 * scale, sy - 6 * scale), lbl, fill=(230, 240, 255, 255))
                    last_y = sy

        # Corner axis legend badge (e.g. "X / Z mm")
        corner_lbl = f"{axis_names[h_idx]}/{axis_names[v_idx]}"
        draw.text((4 * scale, view_height - bar_h + 4 * scale), corner_lbl, fill=(255, 215, 100, 255))


def render_multiview_to_image(
    model: MeshObject,
    views: Sequence[str] = ("front", "side", "iso"),
    panel_width: int = 640,
    panel_height: int = 640,
    focus_target: Optional[MeshObject] = None,
    fov_degrees: float = 55.0,
    **kwargs: Any,
) -> Image.Image:
    """
    Render a horizontal multi-view contact sheet (e.g. front, side, iso) of ``model``.
    When ``focus_target`` is provided, cameras frame tightly around ``focus_target`` while
    still rendering the full ``model`` (ideal for inspecting hands, face, or individual joints).
    """
    view_list = [str(v).strip() for v in views if str(v).strip()] or ["front", "side", "iso"]
    pw = max(64, int(panel_width))
    ph = max(64, int(panel_height))
    aspect = float(pw) / float(ph)
    frame_model = focus_target if focus_target is not None else model

    panels: List[Image.Image] = []
    for view_name in view_list:
        cam = setup_camera_for_scene(
            model=frame_model,
            orientation=view_name,
            fov_degrees=fov_degrees,
            aspect=aspect,
            margin=0.06,
        )
        panel_kwargs = dict(kwargs)
        if panel_kwargs.get("show_rulers", False) and "ruler_bbox" not in panel_kwargs:
            panel_kwargs["ruler_bbox"] = frame_model.bounding_box
        panel = render_scene_to_image(
            model=model,
            camera=cam,
            width=pw,
            height=ph,
            **panel_kwargs,
        )
        pdraw = ImageDraw.Draw(panel, "RGBA")
        label = view_name.upper()
        x_off = 54 if kwargs.get("show_rulers", False) else 8
        pdraw.rectangle([x_off, 8, x_off + 10 + len(label) * 8, 30], fill=(12, 14, 20, 190))
        pdraw.text((x_off + 6, 13), label, fill=(240, 245, 255, 255))
        panels.append(panel)

    bg_color = kwargs.get("bg_color") or (26, 29, 36, 255)
    sheet = Image.new("RGBA", (pw * len(panels), ph), bg_color)
    for idx, panel in enumerate(panels):
        sheet.paste(panel, (idx * pw, 0))
    return sheet


def render_multiview_to_file(
    filepath: Union[str, Path],
    model: MeshObject,
    views: Sequence[str] = ("front", "side", "iso"),
    panel_width: int = 640,
    panel_height: int = 640,
    focus_target: Optional[MeshObject] = None,
    fov_degrees: float = 55.0,
    **kwargs: Any,
) -> Path:
    """Render a multi-view contact sheet directly to an image file on disk."""
    out_path = Path(filepath).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = render_multiview_to_image(
        model=model,
        views=views,
        panel_width=panel_width,
        panel_height=panel_height,
        focus_target=focus_target,
        fov_degrees=fov_degrees,
        **kwargs,
    )
    ext = out_path.suffix.lower()
    if ext in (".jpg", ".jpeg", ".jpe", ".bmp"):
        img = img.convert("RGB")
    img.save(str(out_path))
    return out_path


__all__ = [
    "compute_camera_fit",
    "parse_orientation",
    "setup_camera_for_scene",
    "render_scene_to_image",
    "render_scene_to_file",
    "render_multiview_to_image",
    "render_multiview_to_file",
]

