"""
Hardware-Accelerated OpenGL Offscreen Renderer for 3D CAD & Scene Viewports.
Uses an offscreen GLFW context with dedicated Framebuffer Object (FBO),
hardware depth testing (Z-buffer), polygon offsets for CAD-style shaded wireframe,
and dynamic DPG raw texture streaming.
"""

from __future__ import annotations
import math
import os
import time
import threading
import warnings
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

if os.environ.get("CAD_SANDBOX_WORKER") == "1":
    # Sandbox workers only build geometry and never create OpenGL/GLFW contexts.
    # Skipping glfw avoids macOS glfw.library spawning a subprocess to probe libglfw.
    HAS_OPENGL = False
else:
    try:
        import glfw
        from OpenGL.GL import *
        from OpenGL.GLU import *
        HAS_OPENGL = True
    except (ImportError, OSError):
        HAS_OPENGL = False

from ..geometry.vector import Vector3
from ..common.constants import (
    GEOMETRIC_TOLERANCE,
    DEFAULT_BUILD_PLATE_SIZE,
    DEFAULT_GRID_STEP,
    DEFAULT_GRID_DIVISIONS,
    DEFAULT_AXES_LENGTH,
    ADAPTIVE_GRID_DISTANCE_THRESHOLD,
    ADAPTIVE_GRID_SCALE_FACTOR,
    ADAPTIVE_AXES_SCALE_FACTOR,
    MIN_ADAPTIVE_GRID_SIZE,
    MIN_ADAPTIVE_AXES_LENGTH,
    DEFAULT_CAD_COLOR,
)


def _safe_get_current_glfw_context() -> Optional[Any]:
    """Safely query current GLFW context without raising uninitialized GLFW warnings."""
    if not HAS_OPENGL:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return glfw.get_current_context()
    except Exception:
        return None


def _safe_make_context_current(win: Optional[Any]) -> None:
    """Safely set current GLFW context without raising uninitialized GLFW warnings."""
    if not HAS_OPENGL:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glfw.make_context_current(win)


def _get_current_native_context() -> Optional[Tuple[Any, ...]]:
    """Save the currently active platform OpenGL context (GLX, WGL, or EGL)."""
    try:
        from OpenGL import GLX
        ctx = GLX.glXGetCurrentContext()
        if ctx:
            return ("GLX", GLX.glXGetCurrentDisplay(), GLX.glXGetCurrentDrawable(), ctx)
    except Exception:
        pass
    try:
        from OpenGL import WGL
        ctx = WGL.wglGetCurrentContext()
        if ctx:
            return ("WGL", WGL.wglGetCurrentDC(), ctx)
    except Exception:
        pass
    try:
        from OpenGL import EGL
        ctx = EGL.eglGetCurrentContext()
        if ctx:
            return (
                "EGL",
                EGL.eglGetCurrentDisplay(),
                EGL.eglGetCurrentSurface(EGL.EGL_DRAW),
                EGL.eglGetCurrentSurface(EGL.EGL_READ),
                ctx,
            )
    except Exception:
        pass
    return None


def _restore_native_context(saved: Optional[Tuple[Any, ...]], prev_glfw_win: Optional[Any] = None) -> None:
    """Restore previously active OpenGL context across GLX, WGL, EGL, and GLFW."""
    # Always unbind GLFW offscreen context first so the thread has no active context conflict
    try:
        _safe_make_context_current(None)
    except Exception:
        pass

    if saved is not None:
        try:
            flavor = saved[0]
            if flavor == "GLX":
                from OpenGL import GLX
                GLX.glXMakeCurrent(saved[1], saved[2], saved[3])
                return
            elif flavor == "WGL":
                from OpenGL import WGL
                WGL.wglMakeCurrent(saved[1], saved[2])
                return
            elif flavor == "EGL":
                from OpenGL import EGL
                EGL.eglMakeCurrent(saved[1], saved[2], saved[3], saved[4])
                return
        except Exception:
            pass
    if prev_glfw_win is not None:
        try:
            _safe_make_context_current(prev_glfw_win)
        except Exception:
            pass


class OpenGLOffscreenRenderer:
    """
    Offscreen OpenGL Renderer using GLFW and PyOpenGL Framebuffer Objects (FBO).
    Renders 3D meshes with true per-pixel depth testing (Z-buffer),
    directional lighting, and CAD wireframe overlay.
    """

    # Hardware VBO defaults for zero-copy high-poly rendering
    _vbo_supported: bool = True
    _vbo_verts: Optional[Any] = None
    _vbo_fill_colors: Optional[Any] = None
    _vbo_wire_colors: Optional[Any] = None
    _vbo_pure_wire_colors: Optional[Any] = None
    _vbos_dirty: bool = False

    def __init__(self, width: int = 760, height: int = 600):
        if not HAS_OPENGL:
            raise RuntimeError("PyOpenGL and glfw must be installed for OpenGLOffscreenRenderer")

        self.width: int = max(10, width)
        self.height: int = max(10, height)
        self.window = None
        self.fbo = None
        self.color_tex = None
        self.depth_rbo = None
        self._lock = threading.Lock()

        # Hardware VBO handles for zero-copy high-poly rendering
        self._vbo_supported: bool = True
        self._vbo_verts = None
        self._vbo_fill_colors = None
        self._vbo_wire_colors = None
        self._vbo_pure_wire_colors = None

        self._init_gl()

        # Cached mesh geometry arrays for high-performance zero-copy rendering
        self._cached_model_ref: Optional[Any] = None
        self._unrolled_verts: Optional[np.ndarray] = None
        self._fill_colors: Optional[np.ndarray] = None
        self._wire_colors: Optional[np.ndarray] = None
        self._pure_wire_colors: Optional[np.ndarray] = None
        self._vertex_count: int = 0
        self._pixel_buffer: Optional[np.ndarray] = np.empty((self.height, self.width, 4), dtype=np.float32)

        # Section / Clipping Plane settings
        self.clip_plane: Optional[Tuple[np.ndarray, float]] = None
        self.clip_plane_enabled: bool = False

    def set_clip_plane(self, axis: Any = "Z", offset: float = 0.0, flip: bool = False, enabled: bool = True, cap: bool = True) -> None:
        """Set dynamic clipping / cross-section plane."""
        try:
            vec = Vector3.from_any(axis)
            if vec.length_squared() < 1e-12:
                vec = Vector3.Z
        except (ValueError, TypeError):
            ax = str(axis).upper().strip()
            if ax.startswith("X") or ax.startswith("-X") or ax.startswith("+X"):
                vec = -Vector3.X if ax.startswith("-") else Vector3.X
            elif ax.startswith("Y") or ax.startswith("-Y") or ax.startswith("+Y"):
                vec = -Vector3.Y if ax.startswith("-") else Vector3.Y
            else:
                vec = -Vector3.Z if ax.startswith("-") else Vector3.Z
        if flip:
            vec = -vec
            offset = -offset
        self.clip_plane = (vec.to_np_array(), float(offset))
        self.clip_plane_enabled = bool(enabled)
        self.cap_enabled = bool(cap)
        self.invalidate_geometry()

    def clear_clip_plane(self) -> None:
        """Clear dynamic cross-section clipping plane."""
        self.clip_plane = None
        self.clip_plane_enabled = False
        self.invalidate_geometry()

    def _init_gl(self) -> None:
        """Initialize GLFW dummy context and create offscreen Framebuffer Object (FBO)."""
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        saved_native = _get_current_native_context()
        prev_glfw = _safe_get_current_glfw_context()

        try:
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            glfw.window_hint(glfw.DEPTH_BITS, 24)
            # Note: Do not set DOUBLEBUFFER to FALSE as single-buffered visuals fail with BadMatch on X11/GLX

            # Create a 1x1 dummy hidden window to host the WGL/GLX/NSGL context.
            # Suppress redundant GLFWError warnings on headless systems (we check `not self.window` below).
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", getattr(glfw, "GLFWError", Warning))
                self.window = glfw.create_window(1, 1, "OffscreenViewport", None, None)
            if not self.window:
                raise RuntimeError("Failed to create offscreen GLFW dummy window")

            _safe_make_context_current(self.window)

            # Setup standard OpenGL state
            glEnable(GL_DEPTH_TEST)
            glDepthFunc(GL_LEQUAL)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            # Note: GL_LINE_SMOOTH is omitted to maintain Vulkan/Zink compatibility (smoothLines unsupported)

            # Create Framebuffer Object (FBO)
            self.fbo = glGenFramebuffers(1)
            glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)

            # Create Color Texture
            self.color_tex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self.color_tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, self.width, self.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.color_tex, 0)

            # Create Depth Renderbuffer (24-bit depth for accurate per-pixel Z-buffering)
            self.depth_rbo = glGenRenderbuffers(1)
            glBindRenderbuffer(GL_RENDERBUFFER, self.depth_rbo)
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, self.width, self.height)
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.depth_rbo)

            status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
            if status != GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError(f"FBO initialization failed with status: {status}")

            glBindFramebuffer(GL_FRAMEBUFFER, 0)
        finally:
            _restore_native_context(saved_native, prev_glfw)

    def resize(self, width: int, height: int) -> None:
        """Resize the offscreen Framebuffer Object (FBO) attachments."""
        new_w = max(10, width)
        new_h = max(10, height)
        if new_w == self.width and new_h == self.height:
            return

        with self._lock:
            self.width = new_w
            self.height = new_h
            if self.window and self.fbo:
                saved_native = _get_current_native_context()
                prev_glfw = _safe_get_current_glfw_context()
                try:
                    _safe_make_context_current(self.window)
                    glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)

                    # Resize color texture
                    glBindTexture(GL_TEXTURE_2D, self.color_tex)
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, self.width, self.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)

                    # Resize depth renderbuffer
                    glBindRenderbuffer(GL_RENDERBUFFER, self.depth_rbo)
                    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, self.width, self.height)

                    self._pixel_buffer = np.empty((self.height, self.width, 4), dtype=np.float32)
                    glBindFramebuffer(GL_FRAMEBUFFER, 0)
                except Exception as e:
                    print(f"[WARN] OpenGL FBO resize error: {e}")
                finally:
                    _restore_native_context(saved_native, prev_glfw)

    def _delete_vbos(self) -> None:
        """Delete OpenGL VBO buffers if allocated."""
        for attr in ("_vbo_verts", "_vbo_fill_colors", "_vbo_wire_colors", "_vbo_pure_wire_colors"):
            vbo = getattr(self, attr, None)
            if vbo is not None:
                try:
                    glDeleteBuffers(1, [vbo])
                except Exception:
                    pass
                setattr(self, attr, None)

    def invalidate_geometry(self) -> None:
        """Clear cached geometry and mark VBOs for lazy recreation on next render."""
        self._cached_model_ref = None
        self._unrolled_verts = None
        self._fill_colors = None
        self._wire_colors = None
        self._pure_wire_colors = None
        self._vertex_count = 0
        self._vbos_dirty = True

    def update_geometry(
        self,
        model: Any,
        light_dir: np.ndarray,
        ambient: float = 0.35,
        diffuse: float = 0.65
    ) -> None:
        """
        Prepare unrolled vertices and per-face shaded colors.
        Runs only when model geometry changes, avoiding per-frame CPU overhead during camera orbit.
        """
        if model is None:
            self.invalidate_geometry()
            return

        try:
            verts = model.vertices
            faces = model.faces
            normals = model.normals
            face_colors = getattr(model, "face_colors", None)
        except Exception:
            self.invalidate_geometry()
            return

        if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
            self.invalidate_geometry()
            return

        num_verts = len(verts)
        if faces.size == 0 or np.max(faces) >= num_verts or np.min(faces) < 0:
            self.invalidate_geometry()
            return

        self._cached_model_ref = model

        if len(faces) == 0:
            self._unrolled_verts = np.empty((0, 3), dtype=np.float32)
            self._vertex_count = 0
            self._fill_colors = np.empty((0, 4), dtype=np.float32)
            self._wire_colors = np.empty((0, 4), dtype=np.float32)
            self._pure_wire_colors = np.empty((0, 4), dtype=np.float32)
            return

        # 1. Unroll vertices into contiguous (M * 3, 3) triangles
        unrolled = verts[faces].reshape(-1, 3).astype(np.float32)
        self._unrolled_verts = np.ascontiguousarray(unrolled)
        self._vertex_count = len(self._unrolled_verts)

        # Track per-leaf vertex ranges for selective object clipping
        self._leaf_batches = []
        if hasattr(model, "children") and len(getattr(model, "children", [])) > 0 and not hasattr(model, "_op"):
            try:
                from ..spatial.raycast import collect_leaf_mesh_objects
                leaves = collect_leaf_mesh_objects(model)
                cur_v_idx = 0
                for leaf_obj, _, _ in leaves:
                    f_count = len(getattr(leaf_obj, "faces", []))
                    v_count = f_count * 3
                    if v_count > 0:
                        self._leaf_batches.append((leaf_obj, cur_v_idx, v_count))
                        cur_v_idx += v_count
            except Exception:
                self._leaf_batches = [(model, 0, self._vertex_count)]
        else:
            self._leaf_batches = [(model, 0, self._vertex_count)]

        # 2. Compute Directional Lighting per face
        n_faces = len(faces)
        if normals is not None and len(normals) == n_faces:
            dot_n = np.clip(np.dot(normals, light_dir), 0.0, 1.0)
            intensities = (ambient + diffuse * dot_n).astype(np.float32)
        else:
            intensities = np.full(n_faces, 0.7, dtype=np.float32)

        # 3. Base Colors (per-face or uniform model color)
        if face_colors is not None and len(face_colors) == n_faces:
            base_rgb = (face_colors[:, :3] / 255.0).astype(np.float32)
            base_a = (face_colors[:, 3] / 255.0).astype(np.float32)
        else:
            raw_c = getattr(model, "color", None)
            if raw_c is None:
                c = (180.0, 190.0, 205.0, 255.0)
            elif len(raw_c) == 3:
                c = (float(raw_c[0]), float(raw_c[1]), float(raw_c[2]), 255.0)
            else:
                c = (float(raw_c[0]), float(raw_c[1]), float(raw_c[2]), float(raw_c[3]))
            scale_fac = 255.0 if max(c) > 1.0 else 1.0
            base_rgb = np.tile(np.array(c[:3], dtype=np.float32) / scale_fac, (n_faces, 1))
            base_a = np.full(n_faces, c[3] / scale_fac, dtype=np.float32)

        # 4. Filled Shaded Colors: (n_faces, 4) -> unrolled to (n_faces * 3, 4)
        shaded_rgb = np.clip(base_rgb * intensities[:, None], 0.0, 1.0)
        shaded_rgba = np.column_stack([shaded_rgb, base_a]).astype(np.float32)
        fill_cols = np.repeat(shaded_rgba, 3, axis=0)
        self._fill_colors = np.ascontiguousarray(fill_cols)

        # 5. Wireframe Accent Colors (CAD style slightly brighter edge)
        wire_rgb = np.clip(shaded_rgb + (45.0 / 255.0), 0.0, 1.0)
        wire_rgba = np.column_stack([wire_rgb, np.ones(n_faces, dtype=np.float32)])
        wire_cols = np.repeat(wire_rgba, 3, axis=0)
        self._wire_colors = np.ascontiguousarray(wire_cols)

        # 6. Pure Wireframe Mode Color (bright cyan)
        pure_col = np.array([80.0 / 255.0, 200.0 / 255.0, 255.0 / 255.0, 1.0], dtype=np.float32)
        pure_cols = np.tile(pure_col, (self._vertex_count, 1))
        self._pure_wire_colors = np.ascontiguousarray(pure_cols)

        # 7. Upload to GPU VBOs for high-poly performance
        if getattr(self, "_vbo_supported", False) and getattr(self, "window", None) and getattr(self, "_vertex_count", 0) > 0:
            try:
                if not self._vbo_verts:
                    self._vbo_verts = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_verts)
                glBufferData(GL_ARRAY_BUFFER, self._unrolled_verts.nbytes, self._unrolled_verts, GL_STATIC_DRAW)

                if not self._vbo_fill_colors:
                    self._vbo_fill_colors = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_fill_colors)
                glBufferData(GL_ARRAY_BUFFER, self._fill_colors.nbytes, self._fill_colors, GL_STATIC_DRAW)

                if not self._vbo_wire_colors:
                    self._vbo_wire_colors = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_wire_colors)
                glBufferData(GL_ARRAY_BUFFER, self._wire_colors.nbytes, self._wire_colors, GL_STATIC_DRAW)

                if not self._vbo_pure_wire_colors:
                    self._vbo_pure_wire_colors = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_pure_wire_colors)
                glBufferData(GL_ARRAY_BUFFER, self._pure_wire_colors.nbytes, self._pure_wire_colors, GL_STATIC_DRAW)

                glBindBuffer(GL_ARRAY_BUFFER, 0)
            except Exception:
                self._vbo_supported = False
                self._delete_vbos()

    def draw_grid(self, size: float = DEFAULT_BUILD_PLATE_SIZE, step: float = DEFAULT_GRID_STEP) -> None:
        """
        Draw ground plane build plate grid at Z=0.
        Tested against depth buffer with depth writing disabled so it does not occlude models.
        """
        half = size / 2.0
        grid_col = (55 / 255.0, 65 / 255.0, 80 / 255.0, 130 / 255.0)
        center_col = (100 / 255.0, 130 / 255.0, 170 / 255.0, 220 / 255.0)

        glDepthMask(GL_FALSE)
        glLineWidth(1.0)
        glBegin(GL_LINES)
        for val in np.arange(-half, half + 0.1, step):
            # Line parallel to Y
            c = center_col if abs(val) < GEOMETRIC_TOLERANCE else grid_col
            glColor4f(*c)
            glVertex3f(val, -half, 0.0)
            glVertex3f(val, half, 0.0)

            # Line parallel to X
            glVertex3f(-half, val, 0.0)
            glVertex3f(half, val, 0.0)
        glEnd()
        glDepthMask(GL_TRUE)

    def draw_axes(self, length: float = DEFAULT_AXES_LENGTH) -> None:
        """Draw RGB coordinate axes at (0,0,0) in 3D: +X (Red), +Y (Green), +Z (Blue)."""
        glLineWidth(2.5)
        glBegin(GL_LINES)
        # +X (Red)
        glColor4f(240 / 255.0, 70 / 255.0, 70 / 255.0, 1.0)
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(length, 0.0, 0.0)

        # +Y (Green)
        glColor4f(70 / 255.0, 220 / 255.0, 70 / 255.0, 1.0)
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(0.0, length, 0.0)

        # +Z (Blue)
        glColor4f(70 / 255.0, 140 / 255.0, 255 / 255.0, 1.0)
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(0.0, 0.0, length)
        glEnd()

    def draw_bounding_box(self, model: Any) -> None:
        """Draw 3D bounding box wireframe around active model."""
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

        corners = [
            (min_p[0], min_p[1], min_p[2]),
            (max_p[0], min_p[1], min_p[2]),
            (max_p[0], max_p[1], min_p[2]),
            (min_p[0], max_p[1], min_p[2]),
            (min_p[0], min_p[1], max_p[2]),
            (max_p[0], min_p[1], max_p[2]),
            (max_p[0], max_p[1], max_p[2]),
            (min_p[0], max_p[1], max_p[2]),
        ]

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]

        glLineWidth(1.0)
        glColor4f(240 / 255.0, 180 / 255.0, 50 / 255.0, 120 / 255.0)
        glBegin(GL_LINES)
        for i0, i1 in edges:
            glVertex3fv(corners[i0])
            glVertex3fv(corners[i1])
        glEnd()

    def draw_section_cap(
        self,
        model: Any,
        selected_object: Optional[Any] = None,
        sdf_enabled: bool = False,
    ) -> None:
        """Render capped cross-section surface and highlighted boundary contour on cut plane."""
        if not getattr(self, "clip_plane_enabled", False) or getattr(self, "clip_plane", None) is None:
            return
        if model is None:
            return

        try:
            from ..io.exporter import CADExporter
            import trimesh

            n_vec, d_val = self.clip_plane
            origin = n_vec * d_val

            cap_target = selected_object if (selected_object is not None and selected_object is not model) else model

            if hasattr(CADExporter, "_to_trimesh_leaves"):
                leaf_meshes = CADExporter._to_trimesh_leaves(cap_target)
            else:
                tm = CADExporter._to_trimesh(cap_target)
                leaf_meshes = [tm] if tm is not None and len(tm.vertices) > 0 else []

            if not leaf_meshes:
                return

            # 1. Filled cross-section cap faces (if cap enabled)
            if getattr(self, "cap_enabled", True):
                from ..spatial.raycast import compute_section_cap_geometry

                cap_data = compute_section_cap_geometry(model, self.clip_plane, selected_object=selected_object)
                if cap_data is not None:
                    _, _, _, cap_verts, cap_faces = cap_data
                    try:
                        cap_unrolled = cap_verts[cap_faces].reshape(-1, 3).astype(np.float32)

                        glDisable(GL_CULL_FACE)
                        glEnable(GL_POLYGON_OFFSET_FILL)
                        glPolygonOffset(2.0, 2.0)
                        if sdf_enabled:
                            glColor4f(0.0, 0.0, 0.0, 1.0)
                        else:
                            glColor4f(220 / 255.0, 95 / 255.0, 35 / 255.0, 0.95)
                        glEnableClientState(GL_VERTEX_ARRAY)
                        glDisableClientState(GL_COLOR_ARRAY)
                        glVertexPointer(3, GL_FLOAT, 0, cap_unrolled)
                        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                        glDrawArrays(GL_TRIANGLES, 0, len(cap_unrolled))
                        glDisableClientState(GL_VERTEX_ARRAY)
                        glDisable(GL_POLYGON_OFFSET_FILL)
                    except Exception:
                        pass

            # 2. Crisp section contour lines along perimeter cut edges
            all_line_segs = []
            for sub_tm in leaf_meshes:
                try:
                    lines = trimesh.intersections.mesh_plane(sub_tm, plane_normal=n_vec, plane_origin=origin)
                    if lines is not None and len(lines) > 0:
                        all_line_segs.append(lines)
                except Exception:
                    continue

            if all_line_segs:
                try:
                    line_pts = np.vstack(all_line_segs).reshape(-1, 3).astype(np.float32)
                    glLineWidth(2.5)
                    glColor4f(255 / 255.0, 215 / 255.0, 0 / 255.0, 1.0)
                    glEnableClientState(GL_VERTEX_ARRAY)
                    glDisableClientState(GL_COLOR_ARRAY)
                    glVertexPointer(3, GL_FLOAT, 0, line_pts)
                    glDrawArrays(GL_LINES, 0, len(line_pts))
                    glDisableClientState(GL_VERTEX_ARRAY)
                    glLineWidth(1.0)
                except Exception:
                    pass
        except Exception:
            pass

    def _should_clip_leaf(self, leaf_obj: Any, selected_object: Optional[Any], model: Optional[Any]) -> bool:
        """Determine whether a specific leaf object should be clipped by the cross-section plane."""
        if not getattr(self, "clip_plane_enabled", False) or getattr(self, "clip_plane", None) is None:
            return False
        if selected_object is None or selected_object is model:
            return True
        if leaf_obj is selected_object:
            return True
        if hasattr(selected_object, "children"):
            try:
                from ..spatial.raycast import collect_leaf_mesh_objects
                sel_leaves = [obj for obj, _, _ in collect_leaf_mesh_objects(selected_object)]
                if leaf_obj in sel_leaves:
                    return True
            except Exception:
                pass
        return False

    def draw_sdf_inspection(self, sdf_data: Any) -> None:
        """Render SDF inspection geometry (opaque triangles, lines/streamlines, points, transparent triangles)."""
        if sdf_data is None:
            return
        is_2d_slice = bool(getattr(sdf_data, "is_2d_slice", False))
        use_clip = (
            bool(getattr(sdf_data, "slice_with_live_slicer", True))
            and not is_2d_slice
            and bool(getattr(self, "clip_plane_enabled", False))
            and getattr(self, "clip_plane", None) is not None
        )
        if use_clip:
            glEnable(GL_CLIP_PLANE0)
        else:
            glDisable(GL_CLIP_PLANE0)

        glDisable(GL_CULL_FACE)
        glBindBuffer(GL_ARRAY_BUFFER, 0) if self._vbo_supported else None
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)

        # 1. Opaque triangles (opaque 3D heatmap, opaque isosurfaces, opaque core below threshold)
        op_v = getattr(sdf_data, "opaque_tri_verts", None)
        op_c = getattr(sdf_data, "opaque_tri_colors", None)
        if op_v is not None and op_c is not None and len(op_v) > 0:
            glDisable(GL_BLEND)
            glDepthMask(GL_TRUE)
            if is_2d_slice:
                glEnable(GL_POLYGON_OFFSET_FILL)
                glPolygonOffset(1.0, 1.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            glVertexPointer(3, GL_FLOAT, 0, op_v)
            glColorPointer(4, GL_FLOAT, 0, op_c)
            glDrawArrays(GL_TRIANGLES, 0, len(op_v))
            if is_2d_slice:
                glDisable(GL_POLYGON_OFFSET_FILL)

        # 1b. Unclipped cross-section cap (opaque core on the Live Slicer cut plane)
        cap_op_v = getattr(sdf_data, "cap_opaque_verts", None)
        cap_op_c = getattr(sdf_data, "cap_opaque_colors", None)
        if cap_op_v is not None and cap_op_c is not None and len(cap_op_v) > 0:
            glDisable(GL_CLIP_PLANE0)
            glDisable(GL_BLEND)
            glDepthMask(GL_TRUE)
            glEnable(GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(1.0, 1.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            glVertexPointer(3, GL_FLOAT, 0, cap_op_v)
            glColorPointer(4, GL_FLOAT, 0, cap_op_c)
            glDrawArrays(GL_TRIANGLES, 0, len(cap_op_v))
            glDisable(GL_POLYGON_OFFSET_FILL)
            if use_clip:
                glEnable(GL_CLIP_PLANE0)

        # 2. Lines (streamlines, wireframe isosurfaces, 2D iso-contours)
        ln_v = getattr(sdf_data, "line_verts", None)
        ln_c = getattr(sdf_data, "line_colors", None)
        if ln_v is not None and ln_c is not None and len(ln_v) > 0:
            has_cap_lines = (cap_op_v is not None and len(cap_op_v) > 0) or (
                getattr(sdf_data, "cap_trans_verts", None) is not None
                and len(getattr(sdf_data, "cap_trans_verts")) > 0
            )
            if has_cap_lines:
                glDisable(GL_CLIP_PLANE0)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glLineWidth(1.6)
            glVertexPointer(3, GL_FLOAT, 0, ln_v)
            glColorPointer(4, GL_FLOAT, 0, ln_c)
            glDrawArrays(GL_LINES, 0, len(ln_v))
            glLineWidth(1.0)
            if has_cap_lines and use_clip:
                glEnable(GL_CLIP_PLANE0)

        # 3. Grid points
        pt_v = getattr(sdf_data, "point_verts", None)
        pt_c = getattr(sdf_data, "point_colors", None)
        if pt_v is not None and pt_c is not None and len(pt_v) > 0:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glPointSize(float(getattr(sdf_data, "point_size", 4.0)))
            glVertexPointer(3, GL_FLOAT, 0, pt_v)
            glColorPointer(4, GL_FLOAT, 0, pt_c)
            glDrawArrays(GL_POINTS, 0, len(pt_v))
            glPointSize(1.0)

        # 4. Highlight markers (local minima / Hessian shape overlay)
        mk_v = getattr(sdf_data, "marker_verts", None)
        mk_c = getattr(sdf_data, "marker_colors", None)
        if mk_v is not None and mk_c is not None and len(mk_v) > 0:
            clip_markers = (
                bool(getattr(sdf_data, "slice_with_live_slicer", True))
                and bool(getattr(self, "clip_plane_enabled", False))
                and getattr(self, "clip_plane", None) is not None
            )
            if clip_markers and not use_clip:
                glEnable(GL_CLIP_PLANE0)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glPointSize(float(getattr(sdf_data, "marker_size", 7.0)))
            glVertexPointer(3, GL_FLOAT, 0, mk_v)
            glColorPointer(4, GL_FLOAT, 0, mk_c)
            glDrawArrays(GL_POINTS, 0, len(mk_v))
            glPointSize(1.0)
            if clip_markers and not use_clip:
                glDisable(GL_CLIP_PLANE0)

        # 5. Transparent triangles (transparent 3D heatmap, transparent isosurfaces, 2D slice quad)
        tr_v = getattr(sdf_data, "trans_tri_verts", None)
        tr_c = getattr(sdf_data, "trans_tri_colors", None)
        if tr_v is not None and tr_c is not None and len(tr_v) > 0:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(GL_FALSE)
            if is_2d_slice:
                glEnable(GL_POLYGON_OFFSET_FILL)
                glPolygonOffset(1.0, 1.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            glVertexPointer(3, GL_FLOAT, 0, tr_v)
            glColorPointer(4, GL_FLOAT, 0, tr_c)
            glDrawArrays(GL_TRIANGLES, 0, len(tr_v))
            if is_2d_slice:
                glDisable(GL_POLYGON_OFFSET_FILL)
            glDepthMask(GL_TRUE)

        # 5b. Unclipped translucent cross-section cap on the Live Slicer cut plane
        cap_tr_v = getattr(sdf_data, "cap_trans_verts", None)
        cap_tr_c = getattr(sdf_data, "cap_trans_colors", None)
        if cap_tr_v is not None and cap_tr_c is not None and len(cap_tr_v) > 0:
            glDisable(GL_CLIP_PLANE0)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(GL_FALSE)
            glEnable(GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(1.0, 1.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            glVertexPointer(3, GL_FLOAT, 0, cap_tr_v)
            glColorPointer(4, GL_FLOAT, 0, cap_tr_c)
            glDrawArrays(GL_TRIANGLES, 0, len(cap_tr_v))
            glDisable(GL_POLYGON_OFFSET_FILL)
            glDepthMask(GL_TRUE)

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)
        glDisable(GL_CLIP_PLANE0)

    def render(
        self,
        camera: Any,
        model: Optional[Any],
        render_mode: str = "Shaded + Wireframe",
        show_grid: bool = True,
        show_axes: bool = True,
        show_bbox: bool = True,
        backface_culling: bool = True,
        light_dir: Optional[np.ndarray] = None,
        ambient: float = 0.35,
        diffuse: float = 0.65,
        selected_object: Optional[Any] = None,
        clear_color: Optional[Tuple[float, float, float, float]] = None,
        sdf_data: Optional[Any] = None,
        hide_model: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Render full 3D scene using OpenGL FBO with hardware Z-buffering and return RGBA float32 array.
        """
        if not self.window or not self.fbo:
            return None

        with self._lock:
            context_bound = False
            saved_native = _get_current_native_context()
            prev_glfw = _safe_get_current_glfw_context()

            try:
                if self.window:
                    _safe_make_context_current(self.window)
                    context_bound = True
                glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
                glViewport(0, 0, self.width, self.height)

                # Clear color & depth buffers (Dark theme CAD background: rgb(22, 25, 32))
                if clear_color is not None:
                    glClearColor(
                        float(clear_color[0]),
                        float(clear_color[1]),
                        float(clear_color[2]),
                        float(clear_color[3]),
                    )
                else:
                    glClearColor(22 / 255.0, 25 / 255.0, 32 / 255.0, 1.0)
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

                # 1. Perspective Projection Matrix
                glMatrixMode(GL_PROJECTION)
                glLoadIdentity()
                aspect = max(0.1, self.width / max(1.0, self.height))
                gluPerspective(camera.fov_degrees, aspect, camera.near_clip, camera.far_clip)

                # 2. Camera View / Modelview Matrix
                glMatrixMode(GL_MODELVIEW)
                glLoadIdentity()
                gluLookAt(
                    camera.eye[0], camera.eye[1], camera.eye[2],
                    camera.target[0], camera.target[1], camera.target[2],
                    camera.up[0], camera.up[1], camera.up[2]
                )

                # Setup Hardware Clipping Plane equation if active
                if getattr(self, "clip_plane_enabled", False) and getattr(self, "clip_plane", None) is not None:
                    n_vec, d_val = self.clip_plane
                    plane_eqn = (
                        -float(n_vec[0]),
                        -float(n_vec[1]),
                        -float(n_vec[2]),
                        float(d_val)
                    )
                    glClipPlane(GL_CLIP_PLANE0, plane_eqn)

                # 3. Render 3D Model with Z-Buffer
                if getattr(self, "_vbos_dirty", False):
                    self._delete_vbos()
                    self._vbos_dirty = False

                if model is not None and not hide_model:
                    # Check if geometry cache needs update
                    if self._cached_model_ref is not model or self._unrolled_verts is None or (self._vbo_supported and self._vbo_verts is None):
                        ld = light_dir if light_dir is not None else np.array([0.5, -0.6, 0.8], dtype=np.float32)
                        ld_norm = ld / np.linalg.norm(ld)
                        self.update_geometry(model, ld_norm, ambient, diffuse)

                    if self._vertex_count > 0 and self._unrolled_verts is not None:
                        if backface_culling:
                            glEnable(GL_CULL_FACE)
                            glCullFace(GL_BACK)
                            glFrontFace(GL_CCW)
                        else:
                            glDisable(GL_CULL_FACE)

                        glEnableClientState(GL_VERTEX_ARRAY)
                        glEnableClientState(GL_COLOR_ARRAY)

                        use_vbos = (
                            self._vbo_supported
                            and self._vbo_verts is not None
                            and self._vbo_fill_colors is not None
                        )

                        if use_vbos:
                            glBindBuffer(GL_ARRAY_BUFFER, self._vbo_verts)
                            glVertexPointer(3, GL_FLOAT, 0, None)
                        else:
                            glVertexPointer(3, GL_FLOAT, 0, self._unrolled_verts)

                        def _draw_arrays_with_clipping(draw_mode, count):
                            has_clip = getattr(self, "clip_plane_enabled", False) and getattr(self, "clip_plane", None) is not None
                            leaf_batches = getattr(self, "_leaf_batches", None)
                            if has_clip and selected_object is not None and selected_object is not model and leaf_batches:
                                for leaf_obj, start_idx, b_count in leaf_batches:
                                    if self._should_clip_leaf(leaf_obj, selected_object, model):
                                        glEnable(GL_CLIP_PLANE0)
                                    else:
                                        glDisable(GL_CLIP_PLANE0)
                                    glDrawArrays(draw_mode, start_idx, b_count)
                                glDisable(GL_CLIP_PLANE0)
                            else:
                                if has_clip:
                                    glEnable(GL_CLIP_PLANE0)
                                else:
                                    glDisable(GL_CLIP_PLANE0)
                                glDrawArrays(draw_mode, 0, count)
                                if has_clip:
                                    glDisable(GL_CLIP_PLANE0)

                        if ("Shaded" in render_mode and "Wireframe" in render_mode) or render_mode == "Skinning Heatmap":
                            # Pass 1: Filled Triangles with polygon offset to prevent Z-fighting
                            if use_vbos:
                                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_fill_colors)
                                glColorPointer(4, GL_FLOAT, 0, None)
                            else:
                                glColorPointer(4, GL_FLOAT, 0, self._fill_colors)
                            glEnable(GL_POLYGON_OFFSET_FILL)
                            glPolygonOffset(1.0, 1.0)
                            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                            _draw_arrays_with_clipping(GL_TRIANGLES, self._vertex_count)
                            glDisable(GL_POLYGON_OFFSET_FILL)

                            # Pass 2: Wireframe Overlay lines
                            if use_vbos:
                                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_wire_colors)
                                glColorPointer(4, GL_FLOAT, 0, None)
                            else:
                                glColorPointer(4, GL_FLOAT, 0, self._wire_colors)
                            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
                            glLineWidth(1.0)
                            _draw_arrays_with_clipping(GL_TRIANGLES, self._vertex_count)
                            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

                        elif "Shaded" in render_mode:
                            # Pure Shaded
                            if use_vbos:
                                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_fill_colors)
                                glColorPointer(4, GL_FLOAT, 0, None)
                            else:
                                glColorPointer(4, GL_FLOAT, 0, self._fill_colors)
                            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                            _draw_arrays_with_clipping(GL_TRIANGLES, self._vertex_count)

                        else:
                            # Pure Wireframe
                            if use_vbos:
                                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_pure_wire_colors)
                                glColorPointer(4, GL_FLOAT, 0, None)
                            else:
                                glColorPointer(4, GL_FLOAT, 0, self._pure_wire_colors)
                            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
                            glLineWidth(1.0)
                            _draw_arrays_with_clipping(GL_TRIANGLES, self._vertex_count)
                            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

                        if use_vbos:
                            glBindBuffer(GL_ARRAY_BUFFER, 0)
                        glDisableClientState(GL_VERTEX_ARRAY)
                        glDisableClientState(GL_COLOR_ARRAY)
                        glDisable(GL_CULL_FACE)

                    # Disable hardware clipping plane before rendering cap and overlays
                    glDisable(GL_CLIP_PLANE0)

                    # Render capped cross-section surface and highlighted boundary contour on cut plane
                    if getattr(self, "clip_plane_enabled", False) and getattr(self, "clip_plane", None) is not None:
                        self.draw_section_cap(
                            model,
                            selected_object=selected_object,
                            sdf_enabled=(sdf_data is not None),
                        )

                # 3b. SDF Inspection Overlay (opaque -> lines/points/markers -> transparent)
                if sdf_data is not None:
                    self.draw_sdf_inspection(sdf_data)

                # 4. Ground Grid (tested against depth buffer)
                if show_grid:
                    grid_size = DEFAULT_BUILD_PLATE_SIZE
                    grid_step = DEFAULT_GRID_STEP
                    if getattr(camera, "distance", 100.0) < ADAPTIVE_GRID_DISTANCE_THRESHOLD:
                        grid_size = max(MIN_ADAPTIVE_GRID_SIZE, float(camera.distance * ADAPTIVE_GRID_SCALE_FACTOR))
                        grid_step = grid_size / DEFAULT_GRID_DIVISIONS
                    self.draw_grid(size=grid_size, step=grid_step)

                # 5. Coordinate RGB Axes
                if show_axes:
                    axes_len = DEFAULT_AXES_LENGTH
                    if getattr(camera, "distance", 100.0) < ADAPTIVE_GRID_DISTANCE_THRESHOLD:
                        axes_len = max(MIN_ADAPTIVE_AXES_LENGTH, float(camera.distance * ADAPTIVE_AXES_SCALE_FACTOR))
                    self.draw_axes(length=axes_len)

                # 6. Bounding Box
                if show_bbox and model is not None:
                    self.draw_bounding_box(model)

                # Read back rendered pixels from FBO into preallocated (height, width, 4) buffer
                if self._pixel_buffer is None or self._pixel_buffer.shape != (self.height, self.width, 4):
                    self._pixel_buffer = np.empty((self.height, self.width, 4), dtype=np.float32)

                glReadPixels(0, 0, self.width, self.height, GL_RGBA, GL_FLOAT, self._pixel_buffer)
                glBindFramebuffer(GL_FRAMEBUFFER, 0)

                # Flip vertically (OpenGL bottom-left row 0 to image top-left row 0) and return contiguous 1D array
                return np.ascontiguousarray(np.flipud(self._pixel_buffer)).ravel()

            except Exception as e:
                print(f"[WARN] OpenGL render exception: {e}")
                if context_bound:
                    try:
                        glBindFramebuffer(GL_FRAMEBUFFER, 0)
                    except Exception:
                        pass
                return None
            finally:
                if context_bound:
                    _restore_native_context(saved_native, prev_glfw)

    def cleanup(self) -> None:
        """Free OpenGL FBO, textures, VBOs, and GLFW resources."""
        with self._lock:
            if self.window:
                saved_native = _get_current_native_context()
                prev_glfw = _safe_get_current_glfw_context()
                try:
                    _safe_make_context_current(self.window)
                    self._delete_vbos()
                    if self.fbo:
                        glDeleteFramebuffers(1, [self.fbo])
                        self.fbo = None
                    if self.color_tex:
                        glDeleteTextures(1, [self.color_tex])
                        self.color_tex = None
                    if self.depth_rbo:
                        glDeleteRenderbuffers(1, [self.depth_rbo])
                        self.depth_rbo = None
                    glfw.destroy_window(self.window)
                except Exception:
                    pass
                finally:
                    _restore_native_context(saved_native, prev_glfw)
                self.window = None
