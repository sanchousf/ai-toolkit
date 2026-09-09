"""
3D Preview and Rendering Module for Dear PyGui Viewport.
Renders real-time shaded 3D meshes, 3D printer build plate grids, RGB axes, and handles flying camera interactions.
Supports hardware-accelerated offscreen OpenGL rendering with per-pixel Z-buffering (Approach 1)
and automatic fallback to CPU Painter's algorithm.
"""

from __future__ import annotations
import math
import time
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import dearpygui.dearpygui as dpg

from .camera import FlyingCamera
from .object import MeshObject
from .gl_preview import OpenGLOffscreenRenderer, HAS_OPENGL


class PreviewRenderer:
    """
    Object-Oriented 3D Viewport Renderer for displaying meshes and handling flying camera input.
    Supports both Hardware-Accelerated OpenGL Z-Buffer rendering and CPU Painter's algorithm fallback.
    """

    def __init__(
        self,
        camera: Optional[FlyingCamera] = None,
        drawlist_tag: str = "viewport_drawlist",
        width: int = 760,
        height: int = 600
    ):
        self.camera: FlyingCamera = camera if camera is not None else FlyingCamera()
        self.drawlist_tag: str = drawlist_tag
        self.width: int = width
        self.height: int = height

        # Display settings
        self.render_mode: str = "Shaded + Wireframe"  # "Shaded", "Wireframe", "Shaded + Wireframe"
        self.show_grid: bool = True
        self.show_axes: bool = True
        self.show_bbox: bool = True
        self.show_hud: bool = True

        # Lighting parameters
        self.light_dir: np.ndarray = np.array([0.5, -0.6, 0.8], dtype=np.float32)
        self.light_dir /= np.linalg.norm(self.light_dir)
        self.ambient_intensity: float = 0.35
        self.diffuse_intensity: float = 0.65

        # Performance & Culling settings
        self.backface_culling: bool = True
        self.fps: float = 60.0
        self._frame_count: int = 0
        self._fps_timer: float = time.perf_counter()

        # Mouse rotation inversion settings (default True for natural CAD orbit)
        self.invert_x: bool = True
        self.invert_y: bool = True

        # Input state tracking
        self.last_mouse_pos: Optional[Tuple[float, float]] = None
        self.is_dragging: bool = False
        self.drag_button: int = -1
        self.fly_mode: bool = False
        self.last_frame_time: float = time.perf_counter()

        # Dirty-frame and geometry caching
        self.is_dirty: bool = True
        self._cached_model_ref: Optional[Any] = None
        self._cached_verts: Optional[np.ndarray] = None
        self._cached_faces: Optional[np.ndarray] = None
        self._cached_normals: Optional[np.ndarray] = None
        self._cached_colors: Optional[np.ndarray] = None

        # Hardware acceleration (OpenGL Z-Buffer) settings
        self.use_opengl: bool = HAS_OPENGL
        self.gl_renderer: Optional[OpenGLOffscreenRenderer] = None
        if self.use_opengl:
            try:
                self.gl_renderer = OpenGLOffscreenRenderer(self.width, self.height)
            except Exception as e:
                print(f"[WARN] Failed to initialize OpenGL offscreen renderer: {e}. Falling back to CPU.")
                self.use_opengl = False
                self.gl_renderer = None

        self.texture_registry_tag: str = "viewport_texture_registry"
        self._tex_version: int = 0
        self._current_tex_tag: str = f"viewport_raw_texture_{self._tex_version}"

    def set_use_opengl(self, enabled: bool) -> None:
        """Toggle between hardware-accelerated OpenGL Z-buffer and CPU Painter's algorithm."""
        if enabled and HAS_OPENGL:
            if self.gl_renderer is None:
                try:
                    self.gl_renderer = OpenGLOffscreenRenderer(self.width, self.height)
                except Exception as e:
                    print(f"[WARN] Failed to initialize OpenGL offscreen renderer: {e}")
                    self.use_opengl = False
                    return
            self.use_opengl = True
            self._ensure_texture()
        else:
            self.use_opengl = False
        self.mark_dirty(reload_geometry=True)

    def _ensure_texture(self) -> None:
        """Ensure DearPyGui texture registry and raw texture exist."""
        try:
            if not dpg.does_item_exist(self.texture_registry_tag):
                dpg.add_texture_registry(tag=self.texture_registry_tag)
            if not dpg.does_item_exist(self._current_tex_tag):
                dpg.add_raw_texture(
                    self.width,
                    self.height,
                    default_value=np.zeros((self.width * self.height * 4,), dtype=np.float32),
                    format=dpg.mvFormat_Float_rgba,
                    tag=self._current_tex_tag,
                    parent=self.texture_registry_tag
                )
        except Exception:
            pass

    def mark_dirty(self, reload_geometry: bool = True) -> None:
        """Mark viewport as needing redraw, optionally reloading cached geometry."""
        self.is_dirty = True
        if reload_geometry:
            self._cached_model_ref = None
            self._cached_verts = None
            self._cached_faces = None
            self._cached_normals = None
            self._cached_colors = None
            if self.gl_renderer is not None:
                self.gl_renderer.invalidate_geometry()

    def resize(self, width: int, height: int) -> None:
        """Update viewport dimensions, drawlist canvas size, and OpenGL offscreen texture."""
        new_w = max(100, width)
        new_h = max(100, height)
        if new_w == self.width and new_h == self.height:
            return

        self.width = new_w
        self.height = new_h
        self.is_dirty = True
        if dpg.does_item_exist(self.drawlist_tag):
            dpg.configure_item(self.drawlist_tag, width=self.width, height=self.height)

        if self.use_opengl and self.gl_renderer is not None:
            self.gl_renderer.resize(self.width, self.height)
            if dpg.does_item_exist(self.texture_registry_tag):
                if dpg.does_item_exist(self._current_tex_tag):
                    dpg.delete_item(self._current_tex_tag)
                self._tex_version += 1
                self._current_tex_tag = f"viewport_raw_texture_{self._tex_version}"
                dpg.add_raw_texture(
                    self.width,
                    self.height,
                    default_value=np.zeros((self.width * self.height * 4,), dtype=np.float32),
                    format=dpg.mvFormat_Float_rgba,
                    tag=self._current_tex_tag,
                    parent=self.texture_registry_tag
                )

    def draw_grid(self, origin_x: float, origin_y: float, size: float = 220.0, step: float = 20.0) -> None:
        """
        Draw ground plane build plate grid at Z=0 for CPU fallback (typical 220x220mm 3D printer bed).
        """
        grid_lines = []
        half = size / 2.0

        for val in np.arange(-half, half + 0.1, step):
            grid_lines.append([[val, -half, 0.0], [val, half, 0.0]])
            grid_lines.append([[-half, val, 0.0], [half, val, 0.0]])

        grid_pts_3d = np.array(grid_lines, dtype=np.float32).reshape(-1, 3)
        screen_pts, _, valid = self.camera.project_points(
            grid_pts_3d, self.width, self.height, origin_x, origin_y
        )

        grid_color = (55, 65, 80, 130)
        center_color = (100, 130, 170, 220)

        for i in range(0, len(grid_pts_3d), 2):
            if valid[i] and valid[i + 1]:
                p1 = screen_pts[i]
                p2 = screen_pts[i + 1]
                val = grid_pts_3d[i][0] if grid_pts_3d[i][0] == grid_pts_3d[i][1] else grid_pts_3d[i][1]
                col = center_color if abs(val) < 1e-4 else grid_color
                thickness = 1.5 if col == center_color else 1.0
                dpg.draw_line(p1, p2, color=col, thickness=thickness, parent=self.drawlist_tag)

    def draw_axes(self, origin_x: float, origin_y: float, length: float = 35.0) -> None:
        """
        Draw RGB coordinate axes at (0,0,0) for CPU fallback: +X (Red), +Y (Green), +Z (Blue).
        """
        origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        axis_x = np.array([length, 0.0, 0.0], dtype=np.float32)
        axis_y = np.array([0.0, length, 0.0], dtype=np.float32)
        axis_z = np.array([0.0, 0.0, length], dtype=np.float32)

        pts = np.vstack([origin, axis_x, axis_y, axis_z])
        screen_pts, _, valid = self.camera.project_points(
            pts, self.width, self.height, origin_x, origin_y
        )

        if not valid[0]:
            return

        p0 = screen_pts[0]
        axes_info = [
            (screen_pts[1], valid[1], (240, 70, 70, 255), "+X (Length)"),
            (screen_pts[2], valid[2], (70, 220, 70, 255), "+Y (Width)"),
            (screen_pts[3], valid[3], (70, 140, 255, 255), "+Z (Height)"),
        ]

        for pt, is_v, col, label in axes_info:
            if is_v:
                dpg.draw_line(p0, pt, color=col, thickness=2.5, parent=self.drawlist_tag)
                dpg.draw_text(
                    (pt[0] + 4, pt[1] - 6),
                    label,
                    color=col,
                    size=12,
                    parent=self.drawlist_tag
                )

    def draw_axes_labels(self, origin_x: float, origin_y: float, length: float = 35.0) -> None:
        """Draw 2D text labels for RGB coordinate axes at their 3D projected endpoints."""
        pts = np.array([
            [length, 0.0, 0.0],
            [0.0, length, 0.0],
            [0.0, 0.0, length],
        ], dtype=np.float32)
        screen_pts, _, valid = self.camera.project_points(
            pts, self.width, self.height, origin_x, origin_y
        )
        axes_labels = [
            (screen_pts[0], valid[0], (240, 70, 70, 255), "+X (Length)"),
            (screen_pts[1], valid[1], (70, 220, 70, 255), "+Y (Width)"),
            (screen_pts[2], valid[2], (70, 140, 255, 255), "+Z (Height)"),
        ]
        for pt, is_v, col, label in axes_labels:
            if is_v:
                dpg.draw_text(
                    (pt[0] + 4, pt[1] - 6),
                    label,
                    color=col,
                    size=12,
                    parent=self.drawlist_tag
                )

    def draw_bounding_box(self, origin_x: float, origin_y: float, model: Optional[MeshObject]) -> None:
        """Draw 3D bounding box wireframe around active mesh for CPU fallback."""
        if model is None:
            return
        try:
            bbox = model.bounding_box
        except Exception:
            return
        if bbox is None:
            return
        min_p, max_p, _ = bbox
        if min_p is None or max_p is None or np.any(np.isnan(min_p)) or np.any(np.isnan(max_p)):
            return
        if np.all(min_p == 0) and np.all(max_p == 0):
            return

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

        screen_pts, _, valid = self.camera.project_points(
            corners, self.width, self.height, origin_x, origin_y
        )

        bbox_color = (240, 180, 50, 120)
        for i0, i1 in edges:
            if valid[i0] and valid[i1]:
                dpg.draw_line(
                    screen_pts[i0],
                    screen_pts[i1],
                    color=bbox_color,
                    thickness=1.0,
                    parent=self.drawlist_tag
                )

    def render_mesh(self, model: Optional[MeshObject], origin_x: float, origin_y: float) -> None:
        """
        CPU fallback: Render 3D mesh with vectorized projection, 2D backface culling, and Painter's algorithm.
        """
        if model is None:
            return

        if self._cached_verts is None or self._cached_faces is None or self._cached_model_ref is not model:
            self._cached_model_ref = model
            try:
                self._cached_verts = model.vertices
                self._cached_faces = model.faces
                self._cached_normals = model.normals
                self._cached_colors = getattr(model, "face_colors", np.empty((0, 4), dtype=np.uint8))
            except Exception:
                self._cached_verts = None
                self._cached_faces = None
                self._cached_normals = None
                self._cached_colors = None
                return

        verts = self._cached_verts
        faces = self._cached_faces
        normals = self._cached_normals

        if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
            return

        num_verts = len(verts)
        if faces.size == 0 or np.max(faces) >= num_verts or np.min(faces) < 0:
            return

        screen_pts, depths, valid = self.camera.project_points(
            verts, self.width, self.height, origin_x, origin_y
        )

        if len(valid) != num_verts:
            return

        tri0 = screen_pts[faces[:, 0]]
        tri1 = screen_pts[faces[:, 1]]
        tri2 = screen_pts[faces[:, 2]]

        cross2d = (tri1[:, 0] - tri0[:, 0]) * (tri2[:, 1] - tri0[:, 1]) - (tri1[:, 1] - tri0[:, 1]) * (tri2[:, 0] - tri0[:, 0])
        valid_tri = valid[faces[:, 0]] & valid[faces[:, 1]] & valid[faces[:, 2]]

        if self.backface_culling:
            vis_mask = valid_tri & (cross2d < 0)
        else:
            vis_mask = valid_tri

        vis_indices = np.where(vis_mask)[0]
        if len(vis_indices) == 0:
            return

        face_depths = (depths[faces[vis_indices, 0]] + depths[faces[vis_indices, 1]] + depths[faces[vis_indices, 2]]) / 3.0
        sort_order = vis_indices[np.argsort(-face_depths)]

        if len(normals) == len(faces):
            dot_n = np.clip(np.dot(normals[sort_order], self.light_dir), 0.0, 1.0)
            intensities = self.ambient_intensity + self.diffuse_intensity * dot_n
        else:
            intensities = np.full(len(sort_order), 0.7, dtype=np.float32)

        if self._cached_colors is not None and len(self._cached_colors) == len(faces):
            face_cols = self._cached_colors[sort_order]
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

        mode = self.render_mode
        tag = self.drawlist_tag
        draw_tri = dpg.draw_triangle

        if "Shaded" in mode and "Wireframe" in mode:
            for k in range(len(sort_order)):
                r, g, b = int(r_vals[k]), int(g_vals[k]), int(b_vals[k])
                a = int(base_a[k])
                fill_col = (r, g, b, a)
                wire_col = (min(255, r + 45), min(255, g + 45), min(255, b + 45), 255)
                draw_tri(p0_sorted[k], p1_sorted[k], p2_sorted[k], color=wire_col, fill=fill_col, thickness=1.0, parent=tag)
        elif "Shaded" in mode:
            for k in range(len(sort_order)):
                r, g, b = int(r_vals[k]), int(g_vals[k]), int(b_vals[k])
                a = int(base_a[k])
                fill_col = (r, g, b, a)
                draw_tri(p0_sorted[k], p1_sorted[k], p2_sorted[k], color=fill_col, fill=fill_col, parent=tag)
        else:  # Pure Wireframe
            wire_col = (80, 200, 255, 255)
            for k in range(len(sort_order)):
                draw_tri(p0_sorted[k], p1_sorted[k], p2_sorted[k], color=wire_col, fill=(0, 0, 0, 0), thickness=1.0, parent=tag)

    def draw_hud(self, origin_x: float, origin_y: float, model: Optional[MeshObject] = None) -> None:
        """
        Draw on-screen heads up display with navigation instructions, FPS, and camera stats.
        """
        hud_w = min(440, max(280, self.width - 40))
        hud_bg_p0 = (origin_x + 12, origin_y + 12)
        hud_bg_p1 = (origin_x + 12 + hud_w, origin_y + 98)
        dpg.draw_rectangle(
            hud_bg_p0,
            hud_bg_p1,
            color=(45, 52, 65, 220),
            fill=(18, 22, 28, 220),
            rounding=6,
            parent=self.drawlist_tag
        )

        eye = self.camera.eye
        backend_str = "OpenGL Z-Buffer (HW)" if self.use_opengl else "CPU Painter's"
        dpg.draw_text(
            (origin_x + 22, origin_y + 18),
            f"Cam: [{eye[0]:.1f}, {eye[1]:.1f}, {eye[2]:.1f}]  FPS: {self.fps:.1f}  [{backend_str}]",
            color=(200, 220, 255, 255),
            size=13,
            parent=self.drawlist_tag
        )

        mode_str = "Flying Camera (WASD+QE)" if self.fly_mode else "Turntable Orbit (Mouse Drag)"
        dpg.draw_text(
            (origin_x + 22, origin_y + 38),
            f"Mode: {mode_str}",
            color=(100, 240, 180, 255),
            size=13,
            parent=self.drawlist_tag
        )

        dpg.draw_text(
            (origin_x + 22, origin_y + 58),
            "Left-Drag: Orbit | Right-Drag: Pan | Scroll: Zoom\nWASD: Fly | Q,E or Space/Shift: Elevate",
            color=(165, 180, 200, 255),
            size=11,
            parent=self.drawlist_tag
        )

    def _render_cpu_scene(self, model: Optional[MeshObject], origin_x: float, origin_y: float) -> None:
        """Render scene using CPU Painter's algorithm fallback."""
        # Background Fill
        dpg.draw_rectangle(
            (origin_x, origin_y),
            (origin_x + self.width, origin_y + self.height),
            color=(22, 25, 32, 255),
            fill=(22, 25, 32, 255),
            parent=self.drawlist_tag
        )

        # 1. Ground Grid
        if self.show_grid:
            self.draw_grid(origin_x, origin_y)

        # 2. Coordinate RGB Axes
        if self.show_axes:
            self.draw_axes(origin_x, origin_y)

        # 3. 3D Model
        if model is not None:
            self.render_mesh(model, origin_x, origin_y)

        # 4. Bounding Box
        if self.show_bbox and model is not None:
            self.draw_bounding_box(origin_x, origin_y, model)

    def update_and_render(self, model: Optional[MeshObject]) -> None:
        """
        Main render loop call: updates camera flight & mouse movement and redraws the 3D scene.
        """
        current_time = time.perf_counter()
        dt = min(0.1, current_time - self.last_frame_time)
        self.last_frame_time = current_time

        # Update FPS calculation
        self._frame_count += 1
        elapsed = current_time - self._fps_timer
        if elapsed >= 0.5:
            self.fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_timer = current_time

        # Update keyboard flight motion and mouse drag
        self.handle_flight_input(dt)
        self.handle_mouse_input()

        # Check if model changed
        if model is not self._cached_model_ref:
            self.mark_dirty(reload_geometry=True)

        # Auto-resize viewport canvas if container size changes
        if dpg.does_item_exist("viewport_container"):
            rect_size = dpg.get_item_rect_size("viewport_container")
            if rect_size[0] > 50 and rect_size[1] > 50:
                cur_w = int(rect_size[0])
                cur_h = int(rect_size[1])
                if cur_w != self.width or cur_h != self.height:
                    self.resize(cur_w, cur_h)

        if not self.is_dirty:
            return

        # Clear previous frame drawings
        dpg.delete_item(self.drawlist_tag, children_only=True)

        origin_x = 0.0
        origin_y = 0.0

        if self.use_opengl and self.gl_renderer is not None:
            # 1. Hardware-Accelerated OpenGL Z-Buffer Rendering
            pixels = self.gl_renderer.render(
                camera=self.camera,
                model=model,
                render_mode=self.render_mode,
                show_grid=self.show_grid,
                show_axes=self.show_axes,
                show_bbox=self.show_bbox,
                backface_culling=self.backface_culling,
                light_dir=self.light_dir,
                ambient=self.ambient_intensity,
                diffuse=self.diffuse_intensity
            )
            expected_size = self.width * self.height * 4
            if pixels is not None and len(pixels) == expected_size:
                # 2. Push pixels to DearPyGui raw texture
                if not dpg.does_item_exist(self._current_tex_tag):
                    self._ensure_texture()
                try:
                    dpg.set_value(self._current_tex_tag, pixels)
                    dpg.draw_image(
                        self._current_tex_tag,
                        (origin_x, origin_y),
                        (origin_x + self.width, origin_y + self.height),
                        parent=self.drawlist_tag
                    )
                    # 3. 2D Coordinate Axis Text Labels
                    if self.show_axes:
                        self.draw_axes_labels(origin_x, origin_y)
                except Exception:
                    self._render_cpu_scene(model, origin_x, origin_y)
            else:
                self._render_cpu_scene(model, origin_x, origin_y)
        else:
            self._render_cpu_scene(model, origin_x, origin_y)

        # 5. On-screen HUD
        if self.show_hud:
            self.draw_hud(origin_x, origin_y, model)

        self.is_dirty = False

    def handle_flight_input(self, dt: float) -> None:
        """Poll keyboard for flying camera movement."""
        fwd = 0.0
        right = 0.0
        up = 0.0

        if dpg.is_key_down(dpg.mvKey_W):
            fwd += 1.0
        if dpg.is_key_down(dpg.mvKey_S):
            fwd -= 1.0

        if dpg.is_key_down(dpg.mvKey_D):
            right += 1.0
        if dpg.is_key_down(dpg.mvKey_A):
            right -= 1.0

        if dpg.is_key_down(dpg.mvKey_E) or dpg.is_key_down(dpg.mvKey_Spacebar):
            up += 1.0
        if dpg.is_key_down(dpg.mvKey_Q) or dpg.is_key_down(dpg.mvKey_LShift):
            up -= 1.0

        if fwd != 0.0 or right != 0.0 or up != 0.0:
            self.fly_mode = True
            self.camera.fly(fwd, right, up, dt)
            self.camera.recompute_angles_from_eye_target()
            self.is_dirty = True

    def handle_mouse_input(self) -> None:
        """Process mouse input each frame for smooth 60fps orbit and pan."""
        mouse_pos = dpg.get_mouse_pos(local=False)
        left_down = dpg.is_mouse_button_down(0)
        right_down = dpg.is_mouse_button_down(1)
        middle_down = dpg.is_mouse_button_down(2)
        any_down = left_down or right_down or middle_down

        # Check if cursor is in the preview viewport region (right of sidebar)
        is_in_viewport = mouse_pos[0] >= 370

        if any_down:
            if not self.is_dragging:
                # Only initiate drag if click occurred inside the viewport
                if is_in_viewport:
                    self.is_dragging = True
                    self.drag_button = 0 if left_down else (1 if right_down else 2)
                    self.last_mouse_pos = mouse_pos
            else:
                # Continue active drag
                if self.last_mouse_pos is not None:
                    dx = mouse_pos[0] - self.last_mouse_pos[0]
                    dy = mouse_pos[1] - self.last_mouse_pos[1]
                    if dx != 0 or dy != 0:
                        self.is_dirty = True
                        if left_down:
                            mult_x = -1.0 if self.invert_x else 1.0
                            mult_y = 1.0 if self.invert_y else -1.0
                            self.camera.orbit(dx * mult_x, dy * mult_y)
                        elif right_down or middle_down:
                            self.camera.pan(dx, dy, self.height)
                self.last_mouse_pos = mouse_pos
        else:
            self.is_dragging = False
            self.drag_button = -1
            self.last_mouse_pos = mouse_pos

    def on_mouse_wheel(self, delta: float) -> None:
        """Handle mouse wheel zoom when viewport region is hovered."""
        mouse_pos = dpg.get_mouse_pos(local=False)
        if mouse_pos[0] >= 370 and delta != 0:
            self.camera.zoom(delta)
            self.is_dirty = True

    def setup_drawlist(self, parent: str = "viewport_container") -> None:
        """Create or initialize the viewport drawlist widget and raw texture."""
        if self.use_opengl:
            self._ensure_texture()

        if not dpg.does_item_exist(self.drawlist_tag):
            dpg.add_drawlist(tag=self.drawlist_tag, width=self.width, height=self.height, parent=parent)
        else:
            dpg.configure_item(self.drawlist_tag, width=self.width, height=self.height)

    def cleanup(self) -> None:
        """Clean up OpenGL and GLFW resources."""
        if self.gl_renderer is not None:
            self.gl_renderer.cleanup()
            self.gl_renderer = None
