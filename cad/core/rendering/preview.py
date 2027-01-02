"""
3D Preview and Rendering Module for Dear PyGui Viewport.
Renders real-time shaded 3D meshes, 3D printer build plate grids, RGB axes, and handles flying camera interactions.
Supports hardware-accelerated offscreen OpenGL rendering with per-pixel Z-buffering (Approach 1)
and automatic fallback to CPU Painter's algorithm.
"""

from __future__ import annotations
import math
import time
from typing import Optional, Tuple, List, Dict, Any, Callable, Union, Sequence, Set
import numpy as np
import dearpygui.dearpygui as dpg

from .camera import FlyingCamera
from .gl_preview import OpenGLOffscreenRenderer, HAS_OPENGL
from .gizmo import TransformGizmo, GizmoMode, GizmoSpace
from .grid import ViewportGrid, GridPlane
from .measure import MeasurementTool, Measurement

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.vector import Vector3
from ..scratchpad.scratchpad import SceneScratchpad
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
    VIEWPORT_BG_COLOR,
)
from ..common.color import normalize_color
from ..common.undo import UndoManager
from ..spatial.raycast import (
    ray_triangles_intersection,
    ray_aabb_intersection,
    collect_leaf_mesh_objects,
    raycast_scene_geometry,
    raycast_camera_plane,
    get_or_create_spatial_index,
)


def get_object_name(obj: Any) -> str:
    """Return the display name of a CAD/Mesh object with fallback to class name."""
    if obj is None:
        return "None"
    name = getattr(obj, "name", None)
    if name:
        return str(name)
    return obj.__class__.__name__


def find_object_parent_transform(
    root: MeshObject,
    target: MeshObject,
    parent_transform: Optional[np.ndarray] = None
) -> Optional[np.ndarray]:
    """
    Compute cumulative world transform of a target object's parent in the scene graph.
    """
    from ..geometry.transform import combine_transforms
    if root is target:
        return parent_transform
    if isinstance(root, ObjectGroup) or hasattr(root, "children"):
        if hasattr(root, "get_child_transform"):
            child_parent_transform = root.get_child_transform(parent_transform)
        else:
            child_parent_transform = combine_transforms(parent_transform, root.transform_matrix)
        for child in getattr(root, "children", []):
            if child is target:
                return child_parent_transform
            res = find_object_parent_transform(child, target, child_parent_transform)
            if res is not None:
                return res
    return None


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
        height: int = 600,
        use_opengl: Optional[bool] = None
    ):
        self.camera: FlyingCamera = camera if camera is not None else FlyingCamera()
        self.drawlist_tag: str = drawlist_tag
        self.width: int = width
        self.height: int = height

        # Display settings
        self.render_mode: str = "Shaded + Wireframe"  # "Shaded", "Wireframe", "Shaded + Wireframe", "Skinning Heatmap"
        self.show_grid: bool = True
        self.show_axes: bool = True
        self.show_bbox: bool = True
        self.show_hud: bool = True
        self.scene_hud_manager: Optional[Any] = None
        self._drawlist_ready: bool = False
        self.selection_highlight_mode: str = "AABB Box"  # "AABB Box", "Silhouette", "Corner Brackets", "Origin Halo", "None"
        self.show_selection_badge: bool = True
        self._silhouette_edge_cache: Optional[Tuple[Any, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None
        self.show_skeleton_gizmos: bool = True
        self.show_bone_axes: bool = False
        self.bone_max_distance: float = 0.0  # 0.0 = show all bones; > 0 hides bones beyond distance from camera
        self.hovered_bone: Optional[Any] = None
        self.rig_edit_mode: bool = False
        self.rig_mirror_x: bool = False
        self.rig_symmetry_x: float = 0.0
        self.rig_symmetry_axis: int = 0
        self.rig_guides: Optional[Any] = None
        self._guide_pin_handles: Dict[str, Any] = {}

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
        self.orbit_selected_object: bool = True
        self.custom_orbit_pivot: Optional[np.ndarray] = None
        self.on_pivot_changed: Optional[Callable[[Optional[np.ndarray]], None]] = None

        # Input state tracking
        self.last_mouse_pos: Optional[Tuple[float, float]] = None
        self.is_dragging: bool = False
        self.drag_button: int = -1
        self.fly_mode: bool = False
        self.last_frame_time: float = time.perf_counter()
        self.is_ctrl_down: bool = False
        self.undo_manager: UndoManager = UndoManager()
        self.on_history_replayed: Optional[Callable[[str, str], None]] = None
        self._gizmo_drag_start_state: Optional[Tuple[Any, Any]] = None
        self.scratchpad: SceneScratchpad = SceneScratchpad(ground_z=1.0)
        self.scratchpad.on_strokes_changed = self._on_scratchpad_strokes_changed

        # Dirty-frame and geometry caching
        self.is_dirty: bool = True
        self._cached_model_ref: Optional[Any] = None
        self._cached_verts: Optional[np.ndarray] = None
        self._cached_faces: Optional[np.ndarray] = None
        self._cached_normals: Optional[np.ndarray] = None
        self._cached_colors: Optional[np.ndarray] = None

        # Section / Clipping Plane settings
        self.clip_plane: Optional[Tuple[np.ndarray, float]] = None
        self.clip_plane_enabled: bool = False
        self.clip_plane_axis: str = "Z"
        self.clip_plane_live_camera: bool = False
        self.clip_plane_fixed_camera: bool = False
        self.clip_plane_relative_offset: float = 0.0
        self.clip_plane_flip: bool = False
        self._locked_camera_normal: Optional[np.ndarray] = None
        self._slice_center: Optional[np.ndarray] = None
        if self.camera is not None:
            self.camera._on_change = self._on_camera_changed

        # Hardware acceleration (OpenGL Z-Buffer) settings
        if use_opengl is not None:
            self.use_opengl: bool = bool(use_opengl and HAS_OPENGL)
        else:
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
        self._last_frame_rgba: Optional[np.ndarray] = None

        # Object Selection & Inspection State
        self.selected_object: Optional[MeshObject] = None
        self.selected_object_name: str = ""
        self.selected_object_info: Dict[str, Any] = {}
        self.selected_object_transform: Optional[np.ndarray] = None
        self.on_object_selected: Optional[Callable[[Optional[MeshObject], str, Dict[str, Any]], None]] = None

        # Click detection tracking (to distinguish click vs drag)
        self._click_start_pos: Optional[Tuple[float, float]] = None
        self._click_max_drag: float = 0.0
        self._was_left_down: bool = False
        self._was_right_down: bool = False
        self._right_press_outside_viewport: bool = False
        self._left_click_alt: bool = False
        self._middle_click_start_pos: Optional[Tuple[float, float]] = None
        self._middle_click_max_drag: float = 0.0
        self._was_middle_down: bool = False
        self._current_model: Optional[MeshObject] = None

        # Interactive 3D CAD Tools (Gizmo, Multi-Plane Grid, Caliper Measurement)
        self.gizmo: TransformGizmo = TransformGizmo(mode=GizmoMode.TRANSLATE)
        self.grid: ViewportGrid = ViewportGrid(plane=GridPlane.XY, grid_size=300.0, grid_step=20.0)
        self.measure_tool: MeasurementTool = MeasurementTool()
        self.tool_mode: str = "select"  # "select", "translate", "rotate", "scale", "measure", "pivot", "scratchpad"
        self._prev_tool_mode_before_pivot: str = "translate"
        self._gizmo_feedback_msg: str = ""

    @property
    def speed_coef(self) -> float:
        """Camera navigation movement speed coefficient."""
        return self.camera.speed_coef

    @speed_coef.setter
    def speed_coef(self, value: float) -> None:
        self.camera.speed_coef = float(value)

    @property
    def pan_speed_coef(self) -> Optional[float]:
        """Camera middle-button panning speed coefficient."""
        return self.camera.pan_speed_coef

    @pan_speed_coef.setter
    def pan_speed_coef(self, value: Optional[float]) -> None:
        self.camera.pan_speed_coef = float(value) if value is not None else None

    def set_tool_mode(self, mode: str) -> None:
        """Set active viewport tool mode: select, translate, rotate, scale, measure, pivot, scratchpad."""
        m = str(mode).lower().strip()
        if m in ("pivot", "orbit_pivot"):
            if self.tool_mode not in ("pivot", "orbit_pivot"):
                self._prev_tool_mode_before_pivot = self.tool_mode
            m = "pivot"
        self.tool_mode = m
        if m in ("translate", "move"):
            self.gizmo.mode = GizmoMode.TRANSLATE
            self.gizmo.enabled = True
            self.measure_tool.active = False
        elif m in ("rotate", "rot"):
            self.gizmo.mode = GizmoMode.ROTATE
            self.gizmo.enabled = True
            self.measure_tool.active = False
        elif m in ("scale", "size"):
            self.gizmo.mode = GizmoMode.SCALE
            self.gizmo.enabled = True
            self.measure_tool.active = False
        elif m in ("measure", "caliper"):
            self.gizmo.mode = GizmoMode.NONE
            self.gizmo.enabled = False
            self.measure_tool.active = True
        elif m == "pivot":
            self.gizmo.mode = GizmoMode.NONE
            self.gizmo.enabled = False
            self.measure_tool.active = False
        else:
            self.gizmo.mode = GizmoMode.NONE
            self.gizmo.enabled = False
            self.measure_tool.active = False
        self._sync_autorig_pin_button_highlights()
        self.mark_dirty(reload_geometry=False)

    def _sync_autorig_pin_button_highlights(self) -> None:
        """Highlight active Auto-Rig Guide Pin mode button (Aim / + Child / + Parent) in the panel."""
        if not getattr(self, "_dpg_context_ready", False):
            return
        if dpg is None or not hasattr(dpg, "does_item_exist") or not hasattr(dpg, "bind_item_theme"):
            return
        mode_specs = {
            "place_pin": ("btn_autorig_aim_pin", (185, 138, 28, 255), (210, 160, 40, 255), (230, 180, 55, 255)),
            "add_child_pin": ("btn_autorig_add_child_pin", (28, 150, 118, 255), (38, 175, 140, 255), (50, 195, 158, 255)),
            "add_parent_pin": ("btn_autorig_add_parent_pin", (36, 122, 196, 255), (50, 145, 220, 255), (65, 165, 240, 255)),
        }
        if not hasattr(self, "_autorig_btn_themes"):
            self._autorig_btn_themes: Dict[str, Any] = {}
        active_mode = getattr(self, "tool_mode", "")
        for mode_key, (btn_tag, col_idle, col_hover, col_active) in mode_specs.items():
            try:
                if not dpg.does_item_exist(btn_tag):
                    continue
                if active_mode == mode_key:
                    theme_id = self._autorig_btn_themes.get(mode_key)
                    if theme_id is None or not dpg.does_item_exist(theme_id):
                        with dpg.theme() as theme_id:
                            with dpg.theme_component(dpg.mvButton):
                                dpg.add_theme_color(dpg.mvThemeCol_Button, col_idle)
                                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, col_hover)
                                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, col_active)
                        self._autorig_btn_themes[mode_key] = theme_id
                    dpg.bind_item_theme(btn_tag, theme_id)
                else:
                    dpg.bind_item_theme(btn_tag, 0)
            except Exception:
                pass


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

    def _get_camera_forward_normal(self) -> np.ndarray:
        """
        Return unit slicing plane normal collinear with camera's Forward vector.
        Uses -camera.forward as base normal so points closer to the camera than the cut plane
        (n . p > d) are clipped away, exposing the cross-section to the camera.
        """
        cam = getattr(self, "camera", None)
        if cam is not None:
            fwd = getattr(cam, "forward", None)
            if fwd is not None:
                vec = Vector3.from_any(fwd)
                if vec.length_squared() > 1e-12:
                    return (-vec).to_np_array()
        return (-Vector3.FORWARD).to_np_array()

    def _get_slice_target_center(self, model: Optional[Any] = None) -> np.ndarray:
        """
        Get the 3D world center of the current slice target:
        the selected object if one is selected, otherwise the whole scene model.
        """
        slice_c = getattr(self, "_slice_center", None)
        if slice_c is not None:
            return np.asarray(slice_c, dtype=np.float32)
        if getattr(self, "selected_object", None) is not None:
            sel_center = self.get_selected_object_center()
            if sel_center is not None:
                return sel_center
        active_model = model if model is not None else (getattr(self, "_current_model", None) or getattr(self, "_cached_model_ref", None))
        if active_model is not None:
            try:
                if hasattr(active_model, "bounding_box") and active_model.bounding_box is not None:
                    min_xyz, max_xyz, _ = active_model.bounding_box
                    return ((np.asarray(min_xyz, dtype=np.float32) + np.asarray(max_xyz, dtype=np.float32)) * 0.5).astype(np.float32)
            except Exception:
                pass
        return np.zeros(3, dtype=np.float32)

    def _on_camera_changed(self) -> None:
        """Callback invoked when camera moves or rotates; updates live camera-forward slice plane."""
        if getattr(self, "clip_plane_enabled", False) and getattr(self, "clip_plane_live_camera", False):
            self.update_live_camera_clip_plane()

    def update_live_camera_clip_plane(self, model: Optional[Any] = None) -> None:
        """Recompute clipping plane normal and offset from current camera forward vector."""
        if not getattr(self, "clip_plane_enabled", False) or not getattr(self, "clip_plane_live_camera", False):
            return
        n_base = self._get_camera_forward_normal()
        center = self._get_slice_target_center(model=model)
        rel_offset = float(getattr(self, "clip_plane_relative_offset", 0.0))
        raw_offset = float(np.dot(n_base, center) + rel_offset)
        flip = bool(getattr(self, "clip_plane_flip", False))
        cap = bool(getattr(self, "cap_enabled", True))
        self.set_clip_plane(
            axis=n_base,
            offset=raw_offset,
            flip=flip,
            enabled=True,
            cap=cap,
            _preserve_camera_mode=True,
        )

    def set_clip_plane(
        self,
        axis: Union[str, Vector3, Sequence[float], np.ndarray] = "Z",
        offset: float = 0.0,
        flip: bool = False,
        enabled: bool = True,
        cap: bool = True,
        _preserve_camera_mode: bool = False,
    ) -> None:
        """
        Set dynamic clipping / cross-section plane for inspecting internal walls and cavities.
        """
        if getattr(self, "camera", None) is not None and getattr(self.camera, "_on_change", None) is None:
            self.camera._on_change = self._on_camera_changed

        raw_offset = float(offset)
        gl_axis: Any = axis

        if isinstance(axis, str):
            s = axis.strip().upper()
            if "CAM" in s or "FORWARD" in s:
                is_fixed = any(k in s for k in ("FIXED", "STATIC", "FROZEN", "LOCK"))
                if is_fixed:
                    if not getattr(self, "clip_plane_fixed_camera", False) or getattr(self, "_locked_camera_normal", None) is None:
                        self._locked_camera_normal = self._get_camera_forward_normal()
                    self.clip_plane_live_camera = False
                    self.clip_plane_fixed_camera = True
                    n_base = self._locked_camera_normal
                    self.clip_plane_axis = "CAMERA_FIXED"
                else:
                    self.clip_plane_live_camera = True
                    self.clip_plane_fixed_camera = False
                    self._locked_camera_normal = None
                    n_base = self._get_camera_forward_normal()
                    self.clip_plane_axis = "CAMERA_LIVE"

                self.clip_plane_relative_offset = raw_offset
                center = self._get_slice_target_center()
                raw_offset = float(np.dot(n_base, center) + self.clip_plane_relative_offset)
                normal = Vector3.from_any(n_base)
                gl_axis = normal.to_np_array()
            else:
                if not _preserve_camera_mode:
                    self.clip_plane_live_camera = False
                    self.clip_plane_fixed_camera = False
                    self._locked_camera_normal = None
                if s.startswith("X") and len(s) > 2:
                    normal = Vector3.X
                    gl_axis = "X"
                    self.clip_plane_axis = "X"
                elif s.startswith("Y") and len(s) > 2:
                    normal = Vector3.Y
                    gl_axis = "Y"
                    self.clip_plane_axis = "Y"
                elif s.startswith("Z") and len(s) > 2:
                    normal = Vector3.Z
                    gl_axis = "Z"
                    self.clip_plane_axis = "Z"
                else:
                    normal = Vector3.from_any(axis)
                    self.clip_plane_axis = s
        else:
            if not _preserve_camera_mode:
                self.clip_plane_live_camera = False
                self.clip_plane_fixed_camera = False
                self._locked_camera_normal = None
                self.clip_plane_axis = "CUSTOM"
            normal = Vector3.from_any(axis)
            gl_axis = normal.to_np_array()

        self.clip_plane_flip = bool(flip)
        final_offset = raw_offset
        if flip:
            normal = -normal
            final_offset = -raw_offset
        self.clip_plane = (normal.to_np_array(), float(final_offset))
        self.clip_plane_enabled = bool(enabled)
        self.cap_enabled = bool(cap)
        if getattr(self, "gl_renderer", None) is not None and hasattr(self.gl_renderer, "set_clip_plane"):
            try:
                self.gl_renderer.set_clip_plane(axis=gl_axis, offset=raw_offset, flip=flip, enabled=enabled, cap=cap)
            except Exception:
                pass

        active_model = getattr(self, "_current_model", None) or getattr(self, "_cached_model_ref", None)
        cap_data = self.get_section_cap_geometry(model=active_model, selected_object=getattr(self, "selected_object", None)) if (enabled and cap) else None
        cap_triangles = cap_data[:3] if cap_data is not None else None
        cap_verts = cap_data[3] if cap_data is not None else None

        if hasattr(self, "scratchpad") and self.scratchpad is not None:
            self.scratchpad.set_clip_plane(
                self.clip_plane if enabled else None,
                enabled=enabled,
                cap=cap,
                cap_triangles=cap_triangles,
            )
        if hasattr(self, "measure_tool") and self.measure_tool is not None:
            self.measure_tool.set_clip_plane(
                self.clip_plane if enabled else None,
                enabled=enabled,
                cap=cap,
                cap_triangles=cap_triangles,
                cap_vertices=cap_verts,
            )

        self.mark_dirty(reload_geometry=True)

    def get_section_cap_geometry(
        self, model: Optional[Any] = None, selected_object: Optional[Any] = None
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Retrieve cross-section cap geometry for active clipping plane."""
        if not getattr(self, "clip_plane_enabled", False) or getattr(self, "clip_plane", None) is None:
            return None
        target_model = model if model is not None else (getattr(self, "_current_model", None) or self._cached_model_ref)
        if target_model is None:
            return None
        from ..spatial.raycast import compute_section_cap_geometry
        return compute_section_cap_geometry(target_model, self.clip_plane, selected_object=selected_object)

    def clear_clip_plane(self) -> None:
        """Clear dynamic cross-section clipping plane."""
        self.clip_plane = None
        self.clip_plane_enabled = False
        self.clip_plane_live_camera = False
        self.clip_plane_fixed_camera = False
        self._locked_camera_normal = None
        self._slice_center = None
        if getattr(self, "gl_renderer", None) is not None and hasattr(self.gl_renderer, "clear_clip_plane"):
            try:
                self.gl_renderer.clear_clip_plane()
            except Exception:
                pass

        if hasattr(self, "scratchpad") and self.scratchpad is not None:
            self.scratchpad.clear_clip_plane()
        if hasattr(self, "measure_tool") and self.measure_tool is not None:
            self.measure_tool.clear_clip_plane()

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

    def draw_grid(
        self,
        origin_x: float,
        origin_y: float,
        size: float = DEFAULT_BUILD_PLATE_SIZE,
        step: float = DEFAULT_GRID_STEP,
    ) -> None:
        """
        Draw ground plane build plate grid at Z=0 for CPU fallback (typical 220x220mm 3D printer bed).
        """
        if size == DEFAULT_BUILD_PLATE_SIZE and self.camera.distance < ADAPTIVE_GRID_DISTANCE_THRESHOLD:
            size = max(MIN_ADAPTIVE_GRID_SIZE, float(self.camera.distance * ADAPTIVE_GRID_SCALE_FACTOR))
            step = size / DEFAULT_GRID_DIVISIONS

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
                col = center_color if abs(val) < GEOMETRIC_TOLERANCE else grid_color
                thickness = 1.5 if col == center_color else 1.0
                dpg.draw_line(p1, p2, color=col, thickness=thickness, parent=self.drawlist_tag)

    def draw_axes(self, origin_x: float, origin_y: float, length: float = DEFAULT_AXES_LENGTH) -> None:
        """
        Draw RGB coordinate axes at (0,0,0) for CPU fallback: +X (Red), +Y (Green), +Z (Blue).
        """
        if length == DEFAULT_AXES_LENGTH and self.camera.distance < ADAPTIVE_GRID_DISTANCE_THRESHOLD:
            length = max(MIN_ADAPTIVE_AXES_LENGTH, float(self.camera.distance * ADAPTIVE_AXES_SCALE_FACTOR))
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

    def render_mesh(self, model: Optional[MeshObject], origin_x: float = 0.0, origin_y: float = 0.0) -> None:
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
                self._cached_leaf_face_ranges = []
                if hasattr(model, "children") and len(getattr(model, "children", [])) > 0 and not hasattr(model, "_op"):
                    try:
                        leaves = collect_leaf_mesh_objects(model)
                        cur_f_idx = 0
                        for leaf_obj, _, _ in leaves:
                            f_count = len(getattr(leaf_obj, "faces", []))
                            if f_count > 0:
                                self._cached_leaf_face_ranges.append((leaf_obj, cur_f_idx, cur_f_idx + f_count))
                                cur_f_idx += f_count
                    except Exception:
                        self._cached_leaf_face_ranges = []
            except Exception:
                self._cached_verts = None
                self._cached_faces = None
                self._cached_normals = None
                self._cached_colors = None
                self._cached_leaf_face_ranges = []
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

        if getattr(self, "clip_plane_enabled", False) and getattr(self, "clip_plane", None) is not None:
            n_vec, d_val = self.clip_plane
            fc = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
            plane_mask = np.dot(fc, n_vec) <= d_val
            sel_obj = getattr(self, "selected_object", None)
            leaf_ranges = getattr(self, "_cached_leaf_face_ranges", None)
            if sel_obj is not None and sel_obj is not model and leaf_ranges:
                sel_leaves = {sel_obj}
                if hasattr(sel_obj, "children"):
                    try:
                        sel_leaves.update(obj for obj, _, _ in collect_leaf_mesh_objects(sel_obj))
                    except Exception:
                        pass
                clip_mask = np.ones(len(faces), dtype=bool)
                for leaf_obj, f_start, f_end in leaf_ranges:
                    if leaf_obj in sel_leaves:
                        clip_mask[f_start:f_end] = plane_mask[f_start:f_end]
            else:
                clip_mask = plane_mask
            vis_mask = vis_mask & clip_mask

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
            mr, mg, mb, ma = normalize_color(getattr(model, "color", None))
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

        if ("Shaded" in mode and "Wireframe" in mode) or mode == "Skinning Heatmap":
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

        # Draw crisp section contour lines along cut plane boundary if active
        if getattr(self, "clip_plane_enabled", False) and getattr(self, "clip_plane", None) is not None:
            try:
                from ..io.exporter import CADExporter
                import trimesh
                n_vec, d_val = self.clip_plane
                origin = n_vec * d_val
                cap_target = self.selected_object if (self.selected_object is not None and self.selected_object is not model) else model
                if hasattr(CADExporter, "_to_trimesh_leaves"):
                    leaf_meshes = CADExporter._to_trimesh_leaves(cap_target)
                else:
                    tm = CADExporter._to_trimesh(cap_target)
                    leaf_meshes = [tm] if tm is not None and len(tm.vertices) > 0 else []

                all_lines = []
                for sub_tm in leaf_meshes:
                    try:
                        lines = trimesh.intersections.mesh_plane(sub_tm, plane_normal=n_vec, plane_origin=origin)
                        if lines is not None and len(lines) > 0:
                            all_lines.append(lines)
                    except Exception:
                        continue

                if all_lines:
                    merged_lines = np.vstack(all_lines)
                    p0 = merged_lines[:, 0, :]
                    p1 = merged_lines[:, 1, :]
                    pts0_2d, _, valid0 = self.camera.project_points(p0, self.width, self.height, origin_x, origin_y)
                    pts1_2d, _, valid1 = self.camera.project_points(p1, self.width, self.height, origin_x, origin_y)
                    valid_mask = valid0 & valid1
                    for pt0, pt1 in zip(pts0_2d[valid_mask], pts1_2d[valid_mask]):
                        dpg.draw_line(
                            pt0.tolist(),
                            pt1.tolist(),
                            color=(255, 215, 0, 255),
                            thickness=2.5,
                            parent=tag
                        )
            except Exception:
                pass

    def get_selected_object_center(self) -> Optional[np.ndarray]:
        """Return the world-space center (bounding-box centroid) of the currently selected object."""
        if self.selected_object is None:
            return None
        try:
            from ..geometry.bone import Bone
            if isinstance(self.selected_object, Bone) or hasattr(self.selected_object, "get_gizmo_mesh"):
                return np.asarray(self.selected_object.centroid, dtype=np.float32)
            self.refresh_selected_object_transform()
            verts = self.selected_object.get_vertices(self.selected_object_transform)
            if len(verts) > 0:
                min_p = np.min(verts, axis=0)
                max_p = np.max(verts, axis=0)
                return ((min_p + max_p) / 2.0).astype(np.float32)
        except Exception:
            pass
        if hasattr(self.selected_object, "centroid"):
            try:
                return np.array(self.selected_object.centroid, dtype=np.float32)
            except Exception:
                pass
        if hasattr(self.selected_object, "world_position"):
            return np.array(self.selected_object.world_position, dtype=np.float32)
        if hasattr(self.selected_object, "position"):
            return np.array(self.selected_object.position, dtype=np.float32)
        if self.selected_object_info and "centroid" in self.selected_object_info:
            c = self.selected_object_info["centroid"]
            if c is not None and len(c) == 3:
                return np.array(c, dtype=np.float32)
        return None

    def set_orbit_selected_object(self, enabled: bool) -> None:
        """Enable or disable orbiting around the center of the selected object in Turntable Orbit mode."""
        self.orbit_selected_object = bool(enabled)
        self.sync_camera_target_to_selection()
        self.mark_dirty(reload_geometry=False)

    def _on_scratchpad_strokes_changed(self, event: str, payload: Any) -> None:
        """Record reversible scratchpad mutations (draw, erase, recolor, clear) on the global undo stack."""
        if not hasattr(self, "undo_manager") or self.undo_manager.is_suspended:
            return
        sp = self.scratchpad

        if event == "add" and isinstance(payload, dict) and payload.get("stroke") is not None:
            stroke = payload["stroke"]
            idx = int(payload.get("index", max(0, len(sp.strokes) - 1)))

            def _undo_add() -> None:
                if stroke in sp.strokes:
                    sp.strokes.remove(stroke)
                if sp.hovered_stroke_id == stroke.stroke_id:
                    sp.hovered_stroke_id = None
                self.mark_dirty(reload_geometry=False)

            def _redo_add() -> None:
                if stroke not in sp.strokes:
                    sp.strokes.insert(min(idx, len(sp.strokes)), stroke)
                self.mark_dirty(reload_geometry=False)

            self.undo_manager.record(f"Draw Stroke #{stroke.stroke_id}", _undo_add, _redo_add)

        elif event == "remove" and isinstance(payload, dict) and payload.get("stroke") is not None:
            stroke = payload["stroke"]
            idx = int(payload.get("index", len(sp.strokes)))

            def _undo_remove() -> None:
                if stroke not in sp.strokes:
                    sp.strokes.insert(min(idx, len(sp.strokes)), stroke)
                self.mark_dirty(reload_geometry=False)

            def _redo_remove() -> None:
                if stroke in sp.strokes:
                    sp.strokes.remove(stroke)
                if sp.hovered_stroke_id == stroke.stroke_id:
                    sp.hovered_stroke_id = None
                self.mark_dirty(reload_geometry=False)

            self.undo_manager.record(f"Erase Stroke #{stroke.stroke_id}", _undo_remove, _redo_remove)

        elif event == "clear" and isinstance(payload, dict) and payload.get("strokes"):
            saved_strokes = list(payload["strokes"])

            def _undo_clear() -> None:
                sp.strokes[:] = list(saved_strokes)
                self.mark_dirty(reload_geometry=False)

            def _redo_clear() -> None:
                sp.strokes.clear()
                sp.hovered_stroke_id = None
                self.mark_dirty(reload_geometry=False)

            self.undo_manager.record(f"Clear {len(saved_strokes)} Strokes", _undo_clear, _redo_clear)

        elif event == "recolor" and isinstance(payload, dict) and payload.get("stroke") is not None:
            stroke = payload["stroke"]
            old_col = payload.get("old_color")
            new_col = payload.get("new_color")
            if old_col != new_col:
                def _undo_recolor() -> None:
                    stroke.color = old_col
                    self.mark_dirty(reload_geometry=False)

                def _redo_recolor() -> None:
                    stroke.color = new_col
                    self.mark_dirty(reload_geometry=False)

                self.undo_manager.record(f"Recolor Stroke #{stroke.stroke_id}", _undo_recolor, _redo_recolor)

    def _restore_object_transform(self, target: Any, tf_snapshot: Any) -> None:
        """Restore a Transform snapshot on a MeshObject or Bone and invalidate caches + skinned targets."""
        if target is None or tf_snapshot is None:
            return
        target.transform = tf_snapshot.copy()
        if getattr(target, "object_type", "") == "GuidePin" and self.rig_guides is not None:
            pin_name = getattr(target, "pin_name", None)
            if pin_name:
                self.rig_guides.set_pin(pin_name, target.transform.position, mirror=False)
        if hasattr(target, "invalidate_cache"):
            target.invalidate_cache()
        if hasattr(target, "invalidate_transform_cache"):
            target.invalidate_transform_cache()
        p = getattr(target, "_parent", None)
        while p is not None:
            p.invalidate_cache()
            if hasattr(p, "construct_mesh"):
                try:
                    p.construct_mesh()
                except Exception:
                    pass
            p = getattr(p, "_parent", None)
        if self.selected_object is target:
            self.refresh_selected_object_transform()
            self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=True)

    def undo(self) -> Optional[str]:
        """Undo the most recent action across the entire viewport/scene."""
        label = self.undo_manager.undo()
        if label is not None and self.on_history_replayed is not None:
            try:
                self.on_history_replayed("undo", label)
            except Exception:
                pass
        return label

    def redo(self) -> Optional[str]:
        """Redo the most recently undone action across the entire viewport/scene."""
        label = self.undo_manager.redo()
        if label is not None and self.on_history_replayed is not None:
            try:
                self.on_history_replayed("redo", label)
            except Exception:
                pass
        return label

    def set_custom_orbit_pivot(self, point: Optional[Any]) -> Optional[np.ndarray]:
        """
        Pin an explicit 3D world-space point as the camera's orbit/zoom pivot,
        or pass ``None`` to clear it and return to automatic object/target pivoting.
        """
        prev_pivot = self.custom_orbit_pivot.copy() if self.custom_orbit_pivot is not None else None
        if point is None:
            new_pivot = None
            self.custom_orbit_pivot = None
            self.sync_camera_target_to_selection()
        else:
            new_pivot = np.asarray(point, dtype=np.float32).reshape(3).copy()
            self.custom_orbit_pivot = new_pivot
            self.camera.orbit_pivot = new_pivot.copy()

        changed = (prev_pivot is None) != (new_pivot is None) or (
            prev_pivot is not None and new_pivot is not None and not np.allclose(prev_pivot, new_pivot, atol=1e-4)
        )
        if changed and hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            p_old = prev_pivot.copy() if prev_pivot is not None else None
            p_new = new_pivot.copy() if new_pivot is not None else None
            lbl = "Set Orbit Pivot" if p_new is not None else "Reset Orbit Pivot"
            self.undo_manager.record(
                lbl,
                lambda o=p_old: self.set_custom_orbit_pivot(o),
                lambda n=p_new: self.set_custom_orbit_pivot(n),
            )

        self.mark_dirty(reload_geometry=False)
        cb = getattr(self, "on_pivot_changed", None)
        if cb is not None:
            try:
                cb(self.custom_orbit_pivot.copy() if self.custom_orbit_pivot is not None else None)
            except Exception:
                pass
        return self.custom_orbit_pivot.copy() if self.custom_orbit_pivot is not None else None

    def clear_custom_orbit_pivot(self) -> None:
        """Clear any user-pinned 3D orbit pivot point."""
        self.set_custom_orbit_pivot(None)

    def pick_orbit_pivot_at_screen(self, screen_x: float, screen_y: float) -> Optional[np.ndarray]:
        """
        Resolve the 3D world point under ``(screen_x, screen_y)`` (prioritizing visible skeleton
        bones, active cross-section caps, mesh surfaces, and finally the active grid/ground plane)
        and set it as the camera's custom orbit pivot.
        """
        model = self._current_model if self._current_model is not None else self._cached_model_ref
        ray_origin, ray_dir = self.camera.screen_point_to_ray(
            screen_x, screen_y, self.width, self.height, origin_x=0.0, origin_y=0.0
        )

        hit_point: Optional[np.ndarray] = None

        # 1. Visible skeleton bone hit (joint head or closest point on bone segment)
        bone_hits = self._pick_bones_at_screen(model, screen_x, screen_y)
        if bone_hits:
            bone = bone_hits[0][1]
            ht = bone.hit_test_screen(
                (screen_x, screen_y), self.camera, self.width, self.height
            )
            if ht is not None and ht[2]:
                hit_point = bone.world_head.astype(np.float32)
            else:
                # Closest 3D point on the bone's head->tail segment to the camera ray
                head_w = np.asarray(bone.world_head, dtype=np.float64)
                tail_w = np.asarray(bone.world_tail, dtype=np.float64)
                seg = tail_w - head_w
                seg_len = float(np.linalg.norm(seg))
                if seg_len > 1e-6:
                    seg_dir = seg / seg_len
                    w0 = np.asarray(ray_origin, dtype=np.float64) - head_w
                    b = float(np.dot(ray_dir, seg_dir))
                    d = float(np.dot(ray_dir, w0))
                    e = float(np.dot(seg_dir, w0))
                    denom = 1.0 - b * b
                    t_seg = (-e) if denom < 1e-6 else ((e - b * d) / denom)
                    t_seg = float(np.clip(t_seg, 0.0, seg_len))
                    hit_point = (head_w + seg_dir * t_seg).astype(np.float32)
                else:
                    hit_point = head_w.astype(np.float32)

        # 2. Scene mesh surface / active section cap raycast
        if hit_point is None and model is not None:
            active_clip = self.clip_plane if getattr(self, "clip_plane_enabled", False) else None
            cap_triangles = None
            if active_clip is not None and getattr(self, "cap_enabled", True):
                cap_data = self.get_section_cap_geometry(model=model, selected_object=self.selected_object)
                if cap_data is not None:
                    cap_triangles = cap_data[:3]
            surf_hit = raycast_scene_geometry(
                ray_origin,
                ray_dir,
                model,
                clip_plane=active_clip,
                cap_triangles=cap_triangles,
            )
            if surf_hit is not None:
                hit_point = np.asarray(surf_hit[1], dtype=np.float32).reshape(3)

        # 3. Active grid plane (or Z=0 ground plane) fallback
        if hit_point is None:
            plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            plane_pt = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            grid = getattr(self, "grid", None)
            if grid is not None:
                elev = float(getattr(grid, "elevation", 0.0))
                if grid.plane == GridPlane.XZ:
                    plane_normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    plane_pt = np.array([0.0, elev, 0.0], dtype=np.float64)
                elif grid.plane == GridPlane.YZ:
                    plane_normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    plane_pt = np.array([elev, 0.0, 0.0], dtype=np.float64)
                else:
                    plane_pt = np.array([0.0, 0.0, elev], dtype=np.float64)
            denom = float(np.dot(ray_dir, plane_normal))
            if abs(denom) > 1e-6:
                t_plane = float(np.dot(plane_pt - ray_origin, plane_normal)) / denom
                if t_plane > 0.0:
                    hit_point = (ray_origin + ray_dir * t_plane).astype(np.float32)

        if hit_point is None:
            return None

        return self.set_custom_orbit_pivot(hit_point)

    def sync_camera_target_to_selection(self) -> bool:
        """
        Update camera.orbit_pivot to the active custom 3D pivot (if pinned) or
        to the selected object's center when orbit_selected_object is enabled,
        without centering the camera view on the pivot.
        """
        if getattr(self, "custom_orbit_pivot", None) is not None:
            self.camera.orbit_pivot = self.custom_orbit_pivot.copy()
            return True
        if not getattr(self, "orbit_selected_object", True) or self.selected_object is None:
            self.camera.orbit_pivot = None
            return False
        center = self.get_selected_object_center()
        if center is not None:
            self.camera.orbit_pivot = center.copy()
            return True
        self.camera.orbit_pivot = None
        return False

    def select_object(
        self,
        obj: Optional[MeshObject],
        name: str = "",
        info: Optional[Dict[str, Any]] = None,
        transform: Optional[np.ndarray] = None
    ) -> None:
        """Set the active selected object and trigger selection callback."""
        self.selected_object = obj
        self.selected_object_name = name
        self.selected_object_info = info if info is not None else {}
        self.selected_object_transform = transform
        self._slice_center = None
        self.mark_dirty(reload_geometry=False)

        if obj is not None and "size" not in self.selected_object_info:
            self.update_selected_object_info(rebuild_props=False)
        else:
            self.sync_camera_target_to_selection()

        if self.on_object_selected is not None:
            try:
                self.on_object_selected(obj, name, self.selected_object_info)
            except Exception as e:
                print(f"[WARN] Error in on_object_selected callback: {e}")

    def deselect(self) -> None:
        """Clear active object selection."""
        if getattr(self, "custom_orbit_pivot", None) is None:
            self.camera.orbit_pivot = None
        self._slice_center = None
        if self.selected_object is not None:
            self.selected_object = None
            self.selected_object_name = ""
            self.selected_object_info = {}
            self.selected_object_transform = None
            self.mark_dirty(reload_geometry=False)

            if self.on_object_selected is not None:
                try:
                    self.on_object_selected(None, "", {})
                except Exception as e:
                    print(f"[WARN] Error in on_object_selected callback: {e}")

    def _collect_pickable_bones(self, model: Optional[Any]) -> List[Any]:
        """Collect all currently visible Bone instances eligible for viewport mouse picking."""
        if model is None or not getattr(self, "show_skeleton_gizmos", True):
            return []

        from ..geometry.bone import Bone

        roots: List[Bone] = []
        seen_root_ids: Set[int] = set()
        visited_node_ids: Set[int] = set()

        def _walk(node: Any) -> None:
            if node is None or id(node) in visited_node_ids:
                return
            visited_node_ids.add(id(node))
            if isinstance(node, Bone):
                root = node.root_bone
                if id(root) not in seen_root_ids:
                    seen_root_ids.add(id(root))
                    roots.append(root)
            sb = getattr(node, "_skin_binding", None)
            if sb is not None:
                for b in getattr(sb, "bones", []) or []:
                    if isinstance(b, Bone):
                        root = b.root_bone
                        if id(root) not in seen_root_ids:
                            seen_root_ids.add(id(root))
                            roots.append(root)
            for child in getattr(node, "children", []) or []:
                _walk(child)

        _walk(model)
        if isinstance(self.selected_object, Bone):
            _walk(self.selected_object)

        bone_dist = float(getattr(self, "bone_max_distance", 0.0))
        cull_dist = bone_dist if bone_dist > 0.0 else None
        cam_eye = getattr(self.camera, "eye", None)

        pickable: List[Bone] = []
        seen_bone_ids: Set[int] = set()
        for root in roots:
            if not root.show_gizmo:
                continue
            if self.selected_object is not None and not root.belongs_to_skeleton(self.selected_object):
                continue
            for bone in root.skeleton_bones:
                if id(bone) in seen_bone_ids:
                    continue
                if not bone.show_gizmo or not getattr(bone, "visible", True):
                    continue
                if (
                    cull_dist is not None
                    and bone is not self.selected_object
                    and cam_eye is not None
                    and bone.distance_to_point(cam_eye) > cull_dist
                ):
                    continue
                seen_bone_ids.add(id(bone))
                pickable.append(bone)
        return pickable

    def _pick_bones_at_screen(
        self,
        model: Optional[Any],
        screen_x: float,
        screen_y: float,
        joint_radius_px: float = 12.0,
        segment_radius_px: float = 9.0,
    ) -> List[Tuple[float, Any, np.ndarray, Optional[Any]]]:
        """
        Hit-test visible skeleton bone joints and segments at 2D viewport pixel coordinates.
        Returns sorted list of ``(camera_depth, bone, parent_world_matrix, parent_obj)``.
        """
        bones = self._collect_pickable_bones(model)
        if not bones:
            return []

        raw_hits: List[Tuple[float, float, float, Any]] = []
        for bone in bones:
            res = bone.hit_test_screen(
                (screen_x, screen_y),
                self.camera,
                view_width=self.width,
                view_height=self.height,
                origin_x=0.0,
                origin_y=0.0,
                joint_radius_px=joint_radius_px,
                segment_radius_px=segment_radius_px,
            )
            if res is not None:
                depth, sc_dist, is_joint = res
                # Slight depth priority for joint spheres so clicking a shared parent-tail/child-head
                # junction cleanly picks the child bone's joint while still letting foreground bones win.
                priority_depth = depth - (10.0 if is_joint else 0.0)
                raw_hits.append((priority_depth, sc_dist, depth, bone))

        if not raw_hits:
            return []

        raw_hits.sort(key=lambda item: (item[0], item[1]))
        results: List[Tuple[float, Any, np.ndarray, Optional[Any]]] = []
        for _, _, depth, bone in raw_hits:
            parent_obj = getattr(bone, "_parent", None)
            if parent_obj is not None and hasattr(parent_obj, "world_transform_matrix"):
                parent_mat = np.asarray(parent_obj.world_transform_matrix, dtype=np.float32)
            else:
                parent_mat = np.eye(4, dtype=np.float32)
            results.append((float(depth), bone, parent_mat, parent_obj))
        return results

    @staticmethod
    def _compute_selection_bounds(
        obj: Any, transform: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (min_p, max_p, size_p, centroid_p) for MeshObject or Bone."""
        from ..geometry.bone import Bone
        if isinstance(obj, Bone) or hasattr(obj, "get_gizmo_mesh"):
            min_p, max_p, size_p = obj.bounding_box
            min_arr = np.asarray(min_p, dtype=np.float32)
            max_arr = np.asarray(max_p, dtype=np.float32)
            size_arr = np.asarray(size_p, dtype=np.float32)
            centroid_arr = ((min_arr + max_arr) * 0.5).astype(np.float32)
            return min_arr, max_arr, size_arr, centroid_arr
        verts = obj.get_vertices(transform)
        if len(verts) > 0:
            min_arr = np.min(verts, axis=0).astype(np.float32)
            max_arr = np.max(verts, axis=0).astype(np.float32)
            size_arr = (max_arr - min_arr).astype(np.float32)
            centroid_arr = ((min_arr + max_arr) * 0.5).astype(np.float32)
            return min_arr, max_arr, size_arr, centroid_arr
        zeros = np.zeros(3, dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy(), zeros.copy()

    def pick_at_screen(self, screen_x: float, screen_y: float) -> Optional[MeshObject]:
        """
        Perform 3D picking at 2D screen coordinates against visible skeleton bones and scene meshes.
        Bones (drawn X-ray on top) take priority over meshes beneath them, with repeat-click cycling.
        """
        model = self._current_model if self._current_model is not None else self._cached_model_ref
        if model is None:
            self.deselect()
            return None

        # 0. Screen-space Auto-Rig Guide Pin picking (highest priority when active)
        pin_hits = self._pick_guide_pins_at_screen(screen_x, screen_y)

        # 1. Screen-space bone picking (when skeleton gizmos are shown)
        bone_hits = self._pick_bones_at_screen(model, screen_x, screen_y)

        # 2. Cast 3D ray from camera through screen cursor for mesh picking
        ray_origin, ray_dir = self.camera.screen_point_to_ray(
            screen_x, screen_y, self.width, self.height, origin_x=0.0, origin_y=0.0
        )
        mesh_hits: List[Tuple[float, MeshObject, np.ndarray, Optional[MeshObject]]] = []
        index = get_or_create_spatial_index(model)
        if index is not None:
            active_clip = self.clip_plane if getattr(self, "clip_plane_enabled", False) else None
            mesh_hits = index.pick_all(ray_origin, ray_dir, clip_plane=active_clip)

        hits = pin_hits + bone_hits + mesh_hits
        if not hits:
            self.deselect()
            return None

        # Deduplicate hits by object preserving first occurrence
        unique_hits: List[Tuple[float, MeshObject, np.ndarray, Optional[MeshObject]]] = []
        seen_objs = set()
        for h in hits:
            if h[1] not in seen_objs:
                seen_objs.add(h[1])
                unique_hits.append(h)
        hits = unique_hits

        # Repeat-click cycling: if currently selected object is among hits, cycle to next
        hit_objects = [h[1] for h in hits]
        selected_idx = 0
        if self.selected_object in hit_objects and len(hits) > 1:
            curr_idx = hit_objects.index(self.selected_object)
            selected_idx = (curr_idx + 1) % len(hits)

        closest_dist, closest_obj, closest_transform, closest_parent = hits[selected_idx]

        obj_name = get_object_name(closest_obj)
        min_p, max_p, size_p, centroid_p = self._compute_selection_bounds(closest_obj, closest_transform)

        from ..geometry.bone import Bone
        if isinstance(closest_obj, Bone):
            pos_val = closest_obj.head_world_position
        else:
            pos_val = closest_obj.position

        info = {
            "name": obj_name,
            "type": getattr(closest_obj, "object_type", closest_obj.__class__.__name__),
            "class": getattr(closest_obj, "_sandbox_orig_class", None) or closest_obj.__class__.__name__,
            "parent": getattr(closest_parent, "name", "None") if closest_parent else "None",
            "parent_obj": closest_parent,
            "position": [float(c) for c in pos_val],
            "centroid": [float(c) for c in centroid_p],
            "size": [float(s) for s in size_p],
            "min_xyz": [float(m) for m in min_p],
            "max_xyz": [float(m) for m in max_p],
            "color": normalize_color(getattr(closest_obj, "color", None)),
            "face_count": int(closest_obj.face_count),
            "vertex_count": int(closest_obj.vertex_count),
            "user_data": getattr(closest_obj, "user_data", None),
            "hit_distance": closest_dist,
        }

        self.select_object(closest_obj, obj_name, info, closest_transform)
        if getattr(closest_obj, "object_type", "") == "GuidePin" and hasattr(self, "gizmo"):
            if getattr(self.gizmo, "mode", None) is not None and self.gizmo.mode.value == "none":
                self.gizmo.mode = GizmoMode.TRANSLATE
        return closest_obj

    def refresh_selected_object_transform(self) -> None:
        """Update selected_object_transform from the current model hierarchy."""
        if self.selected_object is None:
            return
        parent = getattr(self.selected_object, "_parent", None)
        if parent is not None and hasattr(parent, "world_transform_matrix"):
            self.selected_object_transform = parent.world_transform_matrix
            return
        model = self._current_model if self._current_model is not None else self._cached_model_ref
        if model is None:
            return
        leaf_objects = collect_leaf_mesh_objects(model)
        for child, M, parent_group in leaf_objects:
            if child is self.selected_object:
                self.selected_object_transform = M
                return
        self.selected_object_transform = find_object_parent_transform(model, self.selected_object)

    def update_selected_object_info(self, rebuild_props: bool = False) -> None:
        """Update cached selection bounding box, dimensions, and notify UI listeners."""
        if self.selected_object is None:
            return
        obj = self.selected_object
        M = self.selected_object_transform
        try:
            min_p, max_p, size_p, centroid_p = self._compute_selection_bounds(obj, M)
        except Exception:
            min_p = np.zeros(3, dtype=np.float32)
            max_p = np.zeros(3, dtype=np.float32)
            size_p = np.zeros(3, dtype=np.float32)
            centroid_p = np.zeros(3, dtype=np.float32)

        from ..geometry.bone import Bone
        pos_val = obj.head_world_position if isinstance(obj, Bone) else obj.position

        self.selected_object_info.update({
            "position": [float(c) for c in pos_val],
            "centroid": [float(c) for c in centroid_p],
            "size": [float(s) for s in size_p],
            "min_xyz": [float(m) for m in min_p],
            "max_xyz": [float(m) for m in max_p],
        })
        self.sync_camera_target_to_selection()
        if self.on_object_selected is not None:
            try:
                import inspect
                sig = inspect.signature(self.on_object_selected)
                if len(sig.parameters) >= 4 or "rebuild_props" in sig.parameters:
                    self.on_object_selected(obj, self.selected_object_name, self.selected_object_info, rebuild_props=rebuild_props)
                else:
                    self.on_object_selected(obj, self.selected_object_name, self.selected_object_info)
            except Exception:
                pass

    def select_by_object(self, target_obj: MeshObject) -> bool:
        """
        Programmatically select a MeshObject within the active model hierarchy.
        Computes its compound world transform and metadata.
        """
        if target_obj is None:
            self.deselect()
            return False

        model = self._current_model if self._current_model is not None else self._cached_model_ref
        if model is None:
            curr = target_obj
            while getattr(curr, "_parent", None) is not None:
                curr = curr._parent
            model = curr

        leaf_objects = collect_leaf_mesh_objects(model)
        for child, M, parent_group in leaf_objects:
            if child is target_obj:
                obj_name = get_object_name(child)
                verts = child.get_vertices(M)
                if len(verts) > 0:
                    min_p = np.min(verts, axis=0)
                    max_p = np.max(verts, axis=0)
                    size_p = max_p - min_p
                    centroid_p = (min_p + max_p) / 2.0
                else:
                    min_p = np.zeros(3, dtype=np.float32)
                    max_p = np.zeros(3, dtype=np.float32)
                    size_p = np.zeros(3, dtype=np.float32)
                    centroid_p = np.zeros(3, dtype=np.float32)

                info = {
                    "name": obj_name,
                    "type": getattr(child, "object_type", child.__class__.__name__),
                    "class": getattr(child, "_sandbox_orig_class", None) or child.__class__.__name__,
                    "parent": getattr(parent_group, "name", "None") if parent_group else "None",
                    "parent_obj": parent_group,
                    "position": [float(c) for c in (child.world_position if parent_group is not None else child.position)],
                    "centroid": [float(c) for c in centroid_p],
                    "size": [float(s) for s in size_p],
                    "min_xyz": [float(m) for m in min_p],
                    "max_xyz": [float(m) for m in max_p],
                    "color": normalize_color(getattr(child, "color", None)),
                    "face_count": int(child.face_count),
                    "vertex_count": int(child.vertex_count),
                    "user_data": getattr(child, "user_data", None),
                    "hit_distance": 0.0,
                }
                self.select_object(child, obj_name, info, M)
                return True

        # Fallback if target_obj is a container group or Bone not in leaf_objects
        obj_name = get_object_name(target_obj)
        M = find_object_parent_transform(model, target_obj)
        min_p, max_p, size_p, centroid_p = self._compute_selection_bounds(target_obj, M)

        info = {
            "name": obj_name,
            "type": getattr(target_obj, "object_type", target_obj.__class__.__name__),
            "class": getattr(target_obj, "_sandbox_orig_class", None) or target_obj.__class__.__name__,
            "parent": getattr(target_obj, "_parent", None).name if getattr(target_obj, "_parent", None) else "None",
            "parent_obj": getattr(target_obj, "_parent", None),
            "position": [float(c) for c in (target_obj.world_position if getattr(target_obj, "_parent", None) is not None else target_obj.position)],
            "centroid": [float(c) for c in centroid_p],
            "size": [float(s) for s in size_p],
            "min_xyz": [float(m) for m in min_p],
            "max_xyz": [float(m) for m in max_p],
            "color": normalize_color(getattr(target_obj, "color", None)),
            "face_count": int(target_obj.face_count),
            "vertex_count": int(target_obj.vertex_count),
            "user_data": getattr(target_obj, "user_data", None),
            "hit_distance": 0.0,
        }
        self.select_object(target_obj, obj_name, info, M)
        return True

    @property
    def show_selection_aabb(self) -> bool:
        """Whether the selected object is highlighted with a full cyan AABB bounding box."""
        return str(getattr(self, "selection_highlight_mode", "AABB Box")) == "AABB Box"

    @show_selection_aabb.setter
    def show_selection_aabb(self, enabled: bool) -> None:
        self.selection_highlight_mode = "AABB Box" if bool(enabled) else "Silhouette"
        self.mark_dirty(False)

    def _get_silhouette_edge_table(
        self, obj: Any, verts: np.ndarray, faces: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build and cache a welded undirected edge-to-adjacent-face table ``(e_u, e_v, f0, f1)``
        for fast vectorized silhouette contour extraction.
        """
        cache_key = (id(obj), int(len(verts)), int(len(faces)))
        cached = getattr(self, "_silhouette_edge_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        # Weld coincident vertices (handles flat-shaded BoxModel faces and UV seams cleanly)
        quant = np.round(np.asarray(verts, dtype=np.float64), 3)
        _, first_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
        w_faces = inv[faces]
        n_f = len(w_faces)
        f_idx = np.arange(n_f, dtype=np.int32)

        raw_edges = np.vstack([
            w_faces[:, [0, 1]],
            w_faces[:, [1, 2]],
            w_faces[:, [2, 0]],
        ])
        raw_faces = np.concatenate([f_idx, f_idx, f_idx])

        # Canonicalize undirected edges (u < v) and drop degenerate zero-length edges
        u = np.minimum(raw_edges[:, 0], raw_edges[:, 1])
        v = np.maximum(raw_edges[:, 0], raw_edges[:, 1])
        non_deg = u != v
        u = u[non_deg]
        v = v[non_deg]
        raw_faces = raw_faces[non_deg]

        if len(u) == 0:
            empty = np.empty(0, dtype=np.int32)
            res = (empty, empty, empty, empty)
            self._silhouette_edge_cache = (cache_key, res)
            return res

        order = np.lexsort((v, u))
        u_s = u[order]
        v_s = v[order]
        f_s = raw_faces[order]

        is_new = np.empty(len(u_s), dtype=bool)
        is_new[0] = True
        is_new[1:] = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
        starts = np.nonzero(is_new)[0]
        counts = np.diff(np.append(starts, len(u_s)))

        e_u = first_idx[u_s[starts]].astype(np.int32)
        e_v = first_idx[v_s[starts]].astype(np.int32)
        f0 = f_s[starts].astype(np.int32)
        f1 = np.full(len(starts), -1, dtype=np.int32)
        has_pair = counts >= 2
        f1[has_pair] = f_s[starts[has_pair] + 1].astype(np.int32)

        res = (e_u, e_v, f0, f1)
        self._silhouette_edge_cache = (cache_key, res)
        return res

    def _draw_selection_silhouette(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        origin_x: float,
        origin_y: float,
        hl_color: Tuple[int, int, int, int],
    ) -> bool:
        """Draw a glowing Blender-style 3D silhouette contour outline around the selected mesh."""
        if len(verts) == 0 or len(faces) == 0:
            return False

        e_u, e_v, f0, f1 = self._get_silhouette_edge_table(self.selected_object, verts, faces)
        if len(e_u) == 0:
            return False

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        cam_eye = np.asarray(self.camera.eye, dtype=np.float32).reshape(1, 3)
        vd = v0 - cam_eye
        front = np.einsum("ij,ij->i", fn, vd) < 0.0

        is_sil = (f1 < 0) | (front[f0] != front[np.maximum(f1, 0)])
        sil_u = e_u[is_sil]
        sil_v = e_v[is_sil]
        if len(sil_u) == 0:
            return False

        # Cap line count on ultra-dense sculpts to maintain 60 FPS viewport responsiveness
        max_edges = 1000
        if len(sil_u) > max_edges:
            step = max(1, len(sil_u) // max_edges)
            sil_u = sil_u[::step]
            sil_v = sil_v[::step]

        all_idx = np.concatenate([sil_u, sil_v])
        uniq_idx, inv_idx = np.unique(all_idx, return_inverse=True)
        scr, _, valid = self.camera.project_points(
            verts[uniq_idx], self.width, self.height, origin_x, origin_y
        )
        n_e = len(sil_u)
        iu = inv_idx[:n_e]
        iv = inv_idx[n_e:]

        glow_color = (hl_color[0], hl_color[1], hl_color[2], 95)
        drawn = False
        for k in range(n_e):
            a = int(iu[k])
            b = int(iv[k])
            if valid[a] and valid[b]:
                p0 = (float(scr[a, 0]), float(scr[a, 1]))
                p1 = (float(scr[b, 0]), float(scr[b, 1]))
                dpg.draw_line(p0, p1, color=glow_color, thickness=4.2, parent=self.drawlist_tag)
                dpg.draw_line(p0, p1, color=hl_color, thickness=2.0, parent=self.drawlist_tag)
                drawn = True
        return drawn

    def draw_selection_highlight(self, origin_x: float, origin_y: float) -> None:
        """
        Render the active selection highlight (``AABB Box``, ``Silhouette``, ``Corner Brackets``,
        ``Origin Halo``, or ``None``) and optional floating name badge for the selected object.
        """
        if self.selected_object is None:
            return

        self.refresh_selected_object_transform()

        from ..geometry.bone import Bone
        is_bone = isinstance(self.selected_object, Bone) or hasattr(self.selected_object, "get_gizmo_mesh")
        verts: Optional[np.ndarray] = None
        faces: Optional[np.ndarray] = None

        try:
            if is_bone:
                min_p, max_p, _ = self.selected_object.bounding_box
            else:
                verts = self.selected_object.get_vertices(self.selected_object_transform)
                if len(verts) == 0:
                    return
                min_p = np.min(verts, axis=0)
                max_p = np.max(verts, axis=0)
                try:
                    faces = self.selected_object.get_faces()
                except Exception:
                    faces = None
        except Exception:
            return

        mode = str(getattr(self, "selection_highlight_mode", "AABB Box") or "AABB Box")
        hl_color = (0, 240, 255, 255)
        centroid_3d = (min_p + max_p) / 2.0

        # 1. Visual Selection Highlight
        if mode == "AABB Box":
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
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            screen_pts, _, valid = self.camera.project_points(
                corners, self.width, self.height, origin_x, origin_y
            )
            for i0, i1 in edges:
                if valid[i0] and valid[i1]:
                    dpg.draw_line(
                        screen_pts[i0],
                        screen_pts[i1],
                        color=hl_color,
                        thickness=2.5,
                        parent=self.drawlist_tag,
                    )

        elif mode == "Corner Brackets":
            ext = np.maximum(max_p - min_p, 1e-4)
            frac = 0.20
            seg_starts = []
            seg_ends = []
            for sx in (0, 1):
                for sy in (0, 1):
                    for sz in (0, 1):
                        c = np.array([
                            max_p[0] if sx else min_p[0],
                            max_p[1] if sy else min_p[1],
                            max_p[2] if sz else min_p[2],
                        ], dtype=np.float32)
                        dx = -ext[0] * frac if sx else ext[0] * frac
                        dy = -ext[1] * frac if sy else ext[1] * frac
                        dz = -ext[2] * frac if sz else ext[2] * frac
                        for delta in (
                            np.array([dx, 0.0, 0.0], dtype=np.float32),
                            np.array([0.0, dy, 0.0], dtype=np.float32),
                            np.array([0.0, 0.0, dz], dtype=np.float32),
                        ):
                            seg_starts.append(c)
                            seg_ends.append(c + delta)
            pts_all = np.vstack([np.array(seg_starts, dtype=np.float32), np.array(seg_ends, dtype=np.float32)])
            scr_all, _, val_all = self.camera.project_points(
                pts_all, self.width, self.height, origin_x, origin_y
            )
            n_segs = len(seg_starts)
            for i in range(n_segs):
                if val_all[i] and val_all[i + n_segs]:
                    dpg.draw_line(
                        scr_all[i],
                        scr_all[i + n_segs],
                        color=hl_color,
                        thickness=2.5,
                        parent=self.drawlist_tag,
                    )

        elif mode == "Silhouette":
            drew_sil = False
            if not is_bone and verts is not None and faces is not None and len(faces) > 0:
                drew_sil = self._draw_selection_silhouette(verts, faces, origin_x, origin_y, hl_color)
            if not drew_sil:
                # Bones (already highlighted bright green + RGB axes) or faceless geometry: clean joint/origin halo ring
                anchor = (
                    np.asarray(self.selected_object.world_head, dtype=np.float32)
                    if is_bone and hasattr(self.selected_object, "world_head")
                    else centroid_3d.astype(np.float32)
                )
                a_scr, _, a_val = self.camera.project_points(
                    anchor.reshape(1, 3), self.width, self.height, origin_x, origin_y
                )
                if len(a_val) > 0 and bool(a_val[0]):
                    ax, ay = float(a_scr[0, 0]), float(a_scr[0, 1])
                    dpg.draw_circle((ax, ay), radius=12.0, color=(15, 20, 28, 200), thickness=3.5, parent=self.drawlist_tag)
                    dpg.draw_circle((ax, ay), radius=12.0, color=hl_color, thickness=2.0, parent=self.drawlist_tag)
                    dpg.draw_circle((ax, ay), radius=7.5, color=(hl_color[0], hl_color[1], hl_color[2], 140), thickness=1.5, parent=self.drawlist_tag)

        elif mode == "Origin Halo":
            anchor = (
                np.asarray(self.selected_object.world_head, dtype=np.float32)
                if is_bone and hasattr(self.selected_object, "world_head")
                else centroid_3d.astype(np.float32)
            )
            a_scr, _, a_val = self.camera.project_points(
                anchor.reshape(1, 3), self.width, self.height, origin_x, origin_y
            )
            if len(a_val) > 0 and bool(a_val[0]):
                ax, ay = float(a_scr[0, 0]), float(a_scr[0, 1])
                dpg.draw_circle((ax, ay), radius=11.0, color=(15, 20, 28, 210), thickness=3.5, parent=self.drawlist_tag)
                dpg.draw_circle((ax, ay), radius=11.0, color=hl_color, thickness=2.0, parent=self.drawlist_tag)
                dpg.draw_circle((ax, ay), radius=2.5, color=(255, 255, 255, 255), fill=hl_color, parent=self.drawlist_tag)

        # 2. Optional Floating 3D Badge / Name Tag hovering directly above the selected object
        if not getattr(self, "show_selection_badge", True):
            return

        top_center_3d = np.array([centroid_3d[0], centroid_3d[1], max_p[2] + 3.0], dtype=np.float32)
        tag_pts, _, tag_valid = self.camera.project_points(
            np.array([top_center_3d]), self.width, self.height, origin_x, origin_y
        )

        if tag_valid[0]:
            tx, ty = tag_pts[0]
            display_text = self.selected_object_name if self.selected_object_name else "Object"
            text_w = max(70, len(display_text) * 8 + 18)
            text_h = 22.0
            p0 = (tx - text_w / 2.0, ty - text_h - 6.0)
            p1 = (tx + text_w / 2.0, ty - 6.0)

            # Badge pill background with rounded corners and cyan border
            dpg.draw_rectangle(
                p0, p1,
                color=(0, 240, 255, 240),
                fill=(18, 26, 38, 230),
                rounding=4,
                thickness=1.5,
                parent=self.drawlist_tag
            )
            dpg.draw_text(
                (p0[0] + 9, p0[1] + 3),
                display_text,
                color=(255, 255, 255, 255),
                size=12,
                parent=self.drawlist_tag
            )
            dpg.draw_line(
                (tx, ty - 6.0),
                (tx, ty),
                color=(0, 240, 255, 220),
                thickness=1.5,
                parent=self.drawlist_tag
            )

    def set_bone_max_distance(self, max_distance: float) -> None:
        """Set max camera distance for displaying bone gizmos (0.0 shows all bones)."""
        self.bone_max_distance = max(0.0, float(max_distance))
        self.mark_dirty(False)

    def _collect_skeleton_roots(self, model: Optional[Any] = None) -> List[Any]:
        """Collect all unique root Bone instances in the active model hierarchy."""
        from ..geometry.bone import Bone

        target_model = model if model is not None else (getattr(self, "_current_model", None) or self._cached_model_ref)
        roots: List[Bone] = []
        seen_roots: Set[int] = set()
        visited: Set[int] = set()

        def _walk(node: Any) -> None:
            if node is None or id(node) in visited:
                return
            visited.add(id(node))
            if isinstance(node, Bone):
                root = node.root_bone
                if id(root) not in seen_roots:
                    seen_roots.add(id(root))
                    roots.append(root)
            sb = getattr(node, "_skin_binding", None)
            if sb is not None:
                for b in getattr(sb, "bones", []) or []:
                    if isinstance(b, Bone):
                        root = b.root_bone
                        if id(root) not in seen_roots:
                            seen_roots.add(id(root))
                            roots.append(root)
            for child in getattr(node, "children", []) or []:
                _walk(child)

        _walk(target_model)
        if isinstance(self.selected_object, Bone):
            _walk(self.selected_object)
        return roots

    def set_rig_edit_mode(
        self,
        enabled: bool,
        *,
        apply_bind_pose: bool = True,
        recompute_weights: bool = False,
        capture_current_mesh: bool = True,
    ) -> None:
        """
        Toggle Rig Edit Mode across all skeletons in the active scene.
        When enabled, bones can be edited freely without deforming skinned meshes.
        When disabled, recaptures current mesh shape & bind poses (and optionally recomputes weights).
        """
        self.rig_edit_mode = bool(enabled)
        for root in self._collect_skeleton_roots():
            root.set_rig_edit_mode(
                self.rig_edit_mode,
                apply_bind_pose=apply_bind_pose,
                recompute_weights=recompute_weights,
                capture_current_mesh=capture_current_mesh,
            )
        self.mark_dirty(reload_geometry=True)

    def set_rig_symmetry_axis(self, axis: Union[int, str]) -> int:
        """Set active rigging/mirroring symmetry axis: 0/'X', 1/'Y', or 2/'Z'."""
        if isinstance(axis, str):
            ax = {"x": 0, "y": 1, "z": 2}.get(axis.strip().lower(), 0)
        else:
            ax = int(axis)
        ax = ax if ax in (0, 1, 2) else 0
        self.rig_symmetry_axis = ax
        if self.rig_guides is not None:
            self.rig_guides.symmetry_axis = ax
        self.mark_dirty(reload_geometry=False)
        return ax

    def mirror_bone(
        self,
        bone: Any,
        *,
        recursive: bool = False,
        axis: Optional[int] = None,
        center: Optional[float] = None,
    ) -> List[Any]:
        """
        Mirror ``bone`` (or its entire limb branch if ``recursive=True``) onto its opposite-side
        counterpart (``_L`` <-> ``_R``), recording an atomic Global Undo/Redo step.
        """
        from ..geometry.bone import Bone

        if not isinstance(bone, Bone):
            return []
        sym_ax = int(getattr(self, "rig_symmetry_axis", 0) if axis is None else axis)
        sym_c = float(self.rig_symmetry_x if center is None else center)
        sources = bone.get_all_bones() if recursive else [bone]
        before_pairs: List[Tuple[Bone, Any, float, float]] = []
        for src in sources:
            opp = src.find_mirror_bone()
            if opp is not None and opp is not src:
                before_pairs.append((opp, opp.transform.copy(), float(opp.length), float(opp.radius)))

        mirrored = bone.mirror_to_opposite(axis=sym_ax, center=sym_c, recursive=recursive)
        if not mirrored:
            return []

        after_pairs = [(opp, opp.transform.copy(), float(opp.length), float(opp.radius)) for opp in mirrored]

        def _apply_pairs(pairs: List[Tuple[Bone, Any, float, float]]) -> None:
            for bn, tf, ln, rd in pairs:
                bn.length = ln
                bn.radius = rd
                bn.transform = tf.copy()
                bn.invalidate_transform_cache()
            self.update_selected_object_info(rebuild_props=True)
            self.mark_dirty(reload_geometry=True)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            scope_lbl = f"Mirror Limb {bone.name}" if recursive else f"Mirror Bone {bone.name}"
            self.undo_manager.record(
                scope_lbl,
                lambda p=before_pairs: _apply_pairs(p),
                lambda p=after_pairs: _apply_pairs(p),
            )

        self.mark_dirty(reload_geometry=True)
        return mirrored

    def align_bone_hinges(self, bone: Any) -> Dict[str, float]:
        """
        Automatically align hinge axes / axial roll for a selected hand bone (all digit chains)
        or serial limb/finger chain, preserving all world joint positions and recording an
        atomic Global Undo/Redo step.
        """
        from ..geometry.bone import Bone

        if not isinstance(bone, Bone):
            return {}

        affected = list(bone.get_all_bones())
        before_state = [(b, b.transform.copy(), b.rest_transform.copy() if b.rest_transform is not None else None) for b in affected]

        if len(bone.child_bones) >= 2:
            deltas = Bone.orient_hand_digits(bone, update_rest_pose=True)
            label = f"Align Hand Hinges {bone.name}"
        else:
            chain = Bone._extract_serial_chain(bone)
            deltas = Bone.orient_chain_hinges(chain, update_rest_pose=True)
            label = f"Align Chain Hinges {bone.name}"

        after_state = [(b, b.transform.copy(), b.rest_transform.copy() if b.rest_transform is not None else None) for b in affected]
        changed = any(a_tf != b_tf for (_, b_tf, _), (_, a_tf, _) in zip(before_state, after_state))

        if changed and hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            def _apply_state(state):
                for bn, tf, rtf in state:
                    bn.transform = tf.copy()
                    if rtf is not None:
                        bn._rest_transform = rtf.copy()
                    bn.invalidate_transform_cache()
                self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=True)

            self.undo_manager.record(
                label,
                lambda s=before_state: _apply_state(s),
                lambda s=after_state: _apply_state(s),
            )

        self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=True)
        return deltas

    # ---------------- Collaborative Auto-Rig Guide Pins ----------------

    def _sync_guide_pin_handles(self) -> None:
        """Synchronize interactive gizmo proxy handles with ``self.rig_guides``."""
        if self.rig_guides is None:
            self._guide_pin_handles.clear()
            return
        from ..geometry.transform import Transform

        renderer_ref = self

        class _GuidePinHandle:
            object_type = "GuidePin"
            face_count = 0
            vertex_count = 0
            _parent = None
            visible = True

            def __init__(self, pin_name: str, pos: np.ndarray):
                self.pin_name = str(pin_name)
                self.name = f"GuidePin:{pin_name}"
                self.transform = Transform(position=np.asarray(pos, dtype=np.float32))
                if pin_name.endswith("_l"):
                    self.color = (1.0, 0.35, 0.85, 1.0)
                elif pin_name.endswith("_r"):
                    self.color = (0.25, 0.85, 1.0, 1.0)
                else:
                    self.color = (1.0, 0.85, 0.2, 1.0)

            @property
            def position(self) -> np.ndarray:
                return np.asarray(self.transform.position, dtype=np.float32)

            @position.setter
            def position(self, value: Any) -> None:
                arr = np.asarray(value, dtype=np.float32).reshape(3)
                self.transform.position = arr
                if renderer_ref.rig_guides is not None:
                    renderer_ref.rig_guides.set_pin(
                        self.pin_name,
                        arr,
                        mirror=bool(getattr(renderer_ref, "rig_mirror_x", False)),
                    )
                    # Keep opposite-side handle synced without recursion
                    opp = (
                        self.pin_name[:-2] + "_r"
                        if self.pin_name.endswith("_l")
                        else (self.pin_name[:-2] + "_l" if self.pin_name.endswith("_r") else None)
                    )
                    if opp and opp in renderer_ref._guide_pin_handles:
                        opp_pt = renderer_ref.rig_guides.get_pin(opp)
                        if opp_pt is not None:
                            renderer_ref._guide_pin_handles[opp].transform.position = np.asarray(
                                opp_pt, dtype=np.float32
                            )

            @property
            def world_position(self) -> np.ndarray:
                return self.position.copy()

            @property
            def rotation(self) -> np.ndarray:
                return np.asarray(self.transform.rotation, dtype=np.float32)

            @rotation.setter
            def rotation(self, value: Any) -> None:
                self.transform.rotation = np.asarray(value, dtype=np.float32)

            @property
            def rotation_quaternion(self) -> np.ndarray:
                return self.rotation

            @property
            def rotation_euler(self) -> np.ndarray:
                return np.asarray(self.transform.rotation_euler, dtype=np.float32)

            @property
            def euler_angles(self) -> np.ndarray:
                return self.rotation_euler

            @euler_angles.setter
            def euler_angles(self, value: Any) -> None:
                self.transform.rotation_euler = np.asarray(value, dtype=np.float32).reshape(3)

            @property
            def scale(self) -> np.ndarray:
                return np.asarray(self.transform.scale, dtype=np.float32)

            @scale.setter
            def scale(self, value: Any) -> None:
                self.transform.scale = np.asarray(value, dtype=np.float32).reshape(3)

            @property
            def transform_matrix(self) -> np.ndarray:
                return np.asarray(self.transform.to_matrix(), dtype=np.float32)

            @property
            def world_transform_matrix(self) -> np.ndarray:
                return self.transform_matrix

            @property
            def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                p = self.position
                r = np.array([1.5, 1.5, 1.5], dtype=np.float32)
                return p - r, p + r, r * 2.0

            def get_vertices(self, transform: Optional[np.ndarray] = None) -> np.ndarray:
                p = self.position
                r = np.array([1.5, 1.5, 1.5], dtype=np.float32)
                return np.vstack([p - r, p + r]).astype(np.float32)

            def get_faces(self) -> np.ndarray:
                return np.zeros((0, 3), dtype=np.int32)

            def invalidate_cache(self) -> None:
                pass

            def invalidate_transform_cache(self) -> None:
                pass

        all_pins = (
            self.rig_guides.iter_all_pins()
            if hasattr(self.rig_guides, "iter_all_pins")
            else [(k, np.asarray(v, dtype=np.float64)) for k, v in self.rig_guides.pins.items()]
        )
        active_names = {k for k, _ in all_pins}
        for stale in list(self._guide_pin_handles.keys()):
            if stale not in active_names:
                del self._guide_pin_handles[stale]
        for pname, pos in all_pins:
            handle = self._guide_pin_handles.get(pname)
            if handle is None:
                self._guide_pin_handles[pname] = _GuidePinHandle(pname, pos)
            else:
                handle.transform.position = np.asarray(pos, dtype=np.float32).reshape(3)

    def auto_detect_rig_guides(
        self,
        model: Optional[Any] = None,
        *,
        detect_eyes: bool = True,
        detect_fingers: Optional[bool] = None,
        fill_missing_guides: bool = False,
        template: Optional[Any] = None,
        scene: Optional[Any] = None,
    ) -> Any:
        """Auto-detect editable Auto-Rig Guide Pins for the active model using a RigTemplate."""
        from ..rigging.auto_rig import auto_detect_guides

        target = model if model is not None else (
            self._current_model if self._current_model is not None else self._cached_model_ref
        )
        if target is None:
            raise ValueError("No active model to auto-detect rig guides for.")
        guides = auto_detect_guides(
            target,
            symmetry_axis=int(getattr(self, "rig_symmetry_axis", 0)),
            detect_fingers=detect_fingers,
            detect_eyes=detect_eyes,
            fill_missing_guides=fill_missing_guides,
            template=template,
            scene=scene,
        )
        self.rig_guides = guides
        self.rig_symmetry_x = float(guides.symmetry_center)
        self._sync_guide_pin_handles()
        self.mark_dirty(reload_geometry=False)
        return guides

    def set_rig_guide_pin(
        self,
        pin_name: str,
        position: Any,
        *,
        mirror: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Set or move a named Auto-Rig Guide Pin (optionally mirroring L <-> R)."""
        from ..rigging.auto_rig import RigGuideSet

        if self.rig_guides is None:
            self.rig_guides = RigGuideSet(
                symmetry_axis=int(getattr(self, "rig_symmetry_axis", 0)),
                symmetry_center=float(getattr(self, "rig_symmetry_x", 0.0)),
            )
        do_mirror = bool(self.rig_mirror_x) if mirror is None else bool(mirror)
        self.rig_guides.set_pin(pin_name, position, mirror=do_mirror)
        self._sync_guide_pin_handles()
        self.mark_dirty(reload_geometry=False)
        return self.rig_guides.to_dict()

    def clear_rig_guides(self) -> None:
        """Clear active Auto-Rig Guide Pins from the viewport."""
        if getattr(self.selected_object, "object_type", "") == "GuidePin":
            self.deselect()
        self.rig_guides = None
        self._guide_pin_handles.clear()
        self.mark_dirty(reload_geometry=False)

    def mirror_guide_pin(
        self,
        pin_name: str,
        *,
        recursive: bool = False,
    ) -> List[str]:
        """
        Mirror a Guide Pin (or its downstream limb/hand/finger branch when ``recursive=True``)
        onto the opposite L <-> R side, recording an atomic Global Undo/Redo step.
        Returns the list of mirrored target pin names.
        """
        if self.rig_guides is None:
            return []
        guides = self.rig_guides
        pname = str(pin_name).strip()

        # Determine source pins to mirror using the unified guide edge graph
        low = pname.lower()
        if not recursive:
            sources: List[str] = [low]
        else:
            side = "l" if low.endswith("_l") else ("r" if low.endswith("_r") else None)
            if side is None:
                # Midline pin with Mirror Branch -> mirror all left pins to right
                sources = [k for k in guides.pins if k.endswith("_l")]
            else:
                children_map: Dict[str, List[str]] = {}
                for a, b in guides.get_all_edges():
                    children_map.setdefault(a, []).append(b)
                sources = []
                queue = [low]
                seen = {low}
                while queue:
                    cur = queue.pop(0)
                    if cur in guides.pins:
                        sources.append(cur)
                    for ch in children_map.get(cur, []):
                        if ch not in seen:
                            seen.add(ch)
                            queue.append(ch)

        # Snapshot before state for Undo/Redo
        before_snap: List[Tuple[str, np.ndarray]] = []
        mirrored_targets: List[str] = []
        for src in sources:
            opp = (
                src[:-2] + "_r"
                if src.endswith("_l")
                else (src[:-2] + "_l" if src.endswith("_r") else None)
            )
            if not opp:
                continue
            src_pt = guides.get_pin(src)
            if src_pt is None:
                continue
            opp_before = guides.get_pin(opp)
            if opp_before is not None:
                before_snap.append((opp, opp_before.copy()))
            guides.set_pin(src, src_pt, mirror=True)
            mirrored_targets.append(opp)

        if not mirrored_targets:
            return []

        after_snap: List[Tuple[str, np.ndarray]] = []
        for opp in mirrored_targets:
            pt_after = guides.get_pin(opp)
            if pt_after is not None:
                after_snap.append((opp, pt_after.copy()))

        self._sync_guide_pin_handles()
        self.mark_dirty(reload_geometry=False)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended and before_snap:
            def _apply_snap(snap: List[Tuple[str, np.ndarray]]) -> None:
                if self.rig_guides is None:
                    return
                for k, v in snap:
                    self.rig_guides.set_pin(k, v, mirror=False)
                self._sync_guide_pin_handles()
                self.mark_dirty(reload_geometry=False)

            lbl = f"Mirror Pin Branch {pname}" if recursive else f"Mirror Pin {pname}"
            self.undo_manager.record(lbl, lambda s=before_snap: _apply_snap(s), lambda s=after_snap: _apply_snap(s))

        return mirrored_targets

    def place_selected_pin_at_surface_midpoint(
        self,
        screen_x: float,
        screen_y: float,
        *,
        sample_radius_px: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Raycast a multi-ray cluster through ``(screen_x, screen_y)``, detect the front entry
        and back exit surfaces of the struck mesh region, and place the currently selected
        Auto-Rig Guide Pin at the interior volume midpoint (with Live Mirror & Undo/Redo).
        """
        if self.rig_guides is None or getattr(self.selected_object, "object_type", "") != "GuidePin":
            return None
        model = self._current_model if self._current_model is not None else self._cached_model_ref
        if model is None:
            return None

        from ..spatial.raycast import raycast_surface_midpoint

        active_clip = self.clip_plane if getattr(self, "clip_plane_enabled", False) else None
        hit = raycast_surface_midpoint(
            model,
            self.camera,
            screen_x,
            screen_y,
            self.width,
            self.height,
            sample_radius_px=sample_radius_px,
            clip_plane=active_clip,
        )
        if hit is None:
            return None

        pin_name = str(getattr(self.selected_object, "pin_name", ""))
        if not pin_name:
            return None

        do_mirror = bool(getattr(self, "rig_mirror_x", False))
        before_pt = self.rig_guides.get_pin(pin_name)
        opp_name = (
            pin_name[:-2] + "_r"
            if pin_name.endswith("_l")
            else (pin_name[:-2] + "_l" if pin_name.endswith("_r") else None)
        )
        opp_before = self.rig_guides.get_pin(opp_name) if (do_mirror and opp_name) else None

        new_pt = np.asarray(hit["midpoint"], dtype=np.float64)
        self.rig_guides.set_pin(pin_name, new_pt, mirror=do_mirror)
        self._sync_guide_pin_handles()
        self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=False)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended and before_pt is not None:
            after_pt = self.rig_guides.get_pin(pin_name)
            opp_after = self.rig_guides.get_pin(opp_name) if (do_mirror and opp_name) else None

            def _apply_pts(p_main, p_opp) -> None:
                if self.rig_guides is None:
                    return
                if p_main is not None:
                    self.rig_guides.set_pin(pin_name, p_main, mirror=False)
                if opp_name and p_opp is not None:
                    self.rig_guides.set_pin(opp_name, p_opp, mirror=False)
                self._sync_guide_pin_handles()
                self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=False)

            self.undo_manager.record(
                f"Place Pin {pin_name}",
                lambda m=before_pt.copy(), o=(opp_before.copy() if opp_before is not None else None): _apply_pts(m, o),
                lambda m=(after_pt.copy() if after_pt is not None else new_pt.copy()), o=(opp_after.copy() if opp_after is not None else None): _apply_pts(m, o),
            )

        return hit

    def add_guide_pin_at_surface_midpoint(
        self,
        screen_x: float,
        screen_y: float,
        *,
        relation: str = "child",
        sample_radius_px: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Raycast through ``(screen_x, screen_y)`` to find the interior surface volume midpoint
        and add a new ``child`` or ``parent`` Auto-Rig Guide Pin connected to the currently
        selected Guide Pin (with Live Mirror, auto-selection for chaining, and Undo/Redo).
        """
        if self.rig_guides is None or getattr(self.selected_object, "object_type", "") != "GuidePin":
            return None
        model = self._current_model if self._current_model is not None else self._cached_model_ref
        if model is None:
            return None

        anchor_pin = str(getattr(self.selected_object, "pin_name", ""))
        if not anchor_pin:
            return None

        from ..rigging.auto_rig import RigGuideSet
        from ..spatial.raycast import raycast_surface_midpoint

        active_clip = self.clip_plane if getattr(self, "clip_plane_enabled", False) else None
        hit = raycast_surface_midpoint(
            model,
            self.camera,
            screen_x,
            screen_y,
            self.width,
            self.height,
            sample_radius_px=sample_radius_px,
            clip_plane=active_clip,
        )
        if hit is None:
            return None

        do_mirror = bool(getattr(self, "rig_mirror_x", False))
        before_dict = self.rig_guides.to_dict()
        new_pt = np.asarray(hit["midpoint"], dtype=np.float64)

        if relation == "parent":
            created = self.rig_guides.add_parent_pin(anchor_pin, new_pt, mirror=do_mirror)
        else:
            created = self.rig_guides.add_child_pin(anchor_pin, new_pt, mirror=do_mirror)

        if not created:
            return None

        primary_pin = created[0]
        self._sync_guide_pin_handles()
        if primary_pin in self._guide_pin_handles:
            self.selected_object = self._guide_pin_handles[primary_pin]
        self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=False)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            after_dict = self.rig_guides.to_dict()

            def _restore_guides(state_dict: Dict[str, Any], sel_name: str) -> None:
                self.rig_guides = RigGuideSet.from_dict(state_dict)
                self._sync_guide_pin_handles()
                if sel_name in self._guide_pin_handles:
                    self.selected_object = self._guide_pin_handles[sel_name]
                self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=False)

            label = f"Add {'Parent' if relation == 'parent' else 'Child'} Pin {primary_pin}"
            self.undo_manager.record(
                label,
                lambda d=before_dict, s=anchor_pin: _restore_guides(d, s),
                lambda d=after_dict, s=primary_pin: _restore_guides(d, s),
            )

        out = dict(hit)
        out["created_pins"] = created
        out["relation"] = relation
        out["anchor_pin"] = anchor_pin
        return out

    def remove_selected_guide_pin(self, *, recursive: bool = False) -> Optional[List[str]]:
        """
        Remove the currently selected Auto-Rig Guide Pin (or its whole branch if ``recursive=True``),
        respecting Live Mirror L<->R and recording an atomic Global Undo/Redo step.
        """
        from ..rigging.auto_rig import RigGuideSet

        if self.rig_guides is None or getattr(self.selected_object, "object_type", "") != "GuidePin":
            return None
        pin_name = str(getattr(self.selected_object, "pin_name", ""))
        if not pin_name:
            return None

        # Find parent pin so we can conveniently select it after deletion
        parent_pin = None
        for a, b in self.rig_guides.get_all_edges():
            if b == pin_name:
                parent_pin = a
                break

        before_dict = self.rig_guides.to_dict()
        do_mirror = bool(getattr(self, "rig_mirror_x", False))
        removed = self.rig_guides.remove_pin(pin_name, mirror=do_mirror, recursive=recursive)
        if not removed:
            return None

        self._sync_guide_pin_handles()
        next_sel = parent_pin if (parent_pin and parent_pin in self._guide_pin_handles) else None
        self.selected_object = self._guide_pin_handles[next_sel] if next_sel else None
        self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=False)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            after_dict = self.rig_guides.to_dict()

            def _restore_guides(state_dict: Dict[str, Any], sel_name: Optional[str]) -> None:
                self.rig_guides = RigGuideSet.from_dict(state_dict)
                self._sync_guide_pin_handles()
                self.selected_object = (
                    self._guide_pin_handles[sel_name]
                    if (sel_name and sel_name in self._guide_pin_handles)
                    else None
                )
                self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=False)

            lbl = f"Remove Guide {'Branch ' if recursive else 'Pin '}{pin_name}"
            self.undo_manager.record(
                lbl,
                lambda d=before_dict, s=pin_name: _restore_guides(d, s),
                lambda d=after_dict, s=next_sel: _restore_guides(d, s),
            )

        return removed

    def add_rig_guide_pin(
        self,
        anchor_pin: str,
        position: Sequence[float],
        *,
        relation: str = "child",
        name: Optional[str] = None,
        mirror: bool = False,
    ) -> List[str]:
        """Add a child or parent Guide Pin linked to ``anchor_pin`` at ``position`` with Undo/Redo."""
        from ..rigging.auto_rig import RigGuideSet

        if self.rig_guides is None:
            raise ValueError("No active rig guides. Run auto-detect first.")
        before_dict = self.rig_guides.to_dict()
        rel = str(relation).strip().lower()
        if rel == "parent":
            created = self.rig_guides.add_parent_pin(anchor_pin, position, name=name, mirror=bool(mirror))
        else:
            created = self.rig_guides.add_child_pin(anchor_pin, position, name=name, mirror=bool(mirror))
        self._sync_guide_pin_handles()
        primary = created[0] if created else anchor_pin
        if primary in self._guide_pin_handles:
            self.selected_object = self._guide_pin_handles[primary]
            self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=False)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            after_dict = self.rig_guides.to_dict()

            def _restore(state_dict: Dict[str, Any], sel_name: str) -> None:
                self.rig_guides = RigGuideSet.from_dict(state_dict)
                self._sync_guide_pin_handles()
                if sel_name in self._guide_pin_handles:
                    self.selected_object = self._guide_pin_handles[sel_name]
                    self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=False)

            self.undo_manager.record(
                f"Add {'Parent' if rel == 'parent' else 'Child'} Guide Pin {primary}",
                lambda d=before_dict, s=anchor_pin: _restore(d, s),
                lambda d=after_dict, s=primary: _restore(d, s),
            )
        return created

    def remove_rig_guide_pin(
        self,
        pin_name: str,
        *,
        recursive: bool = False,
        mirror: Optional[bool] = None,
    ) -> List[str]:
        """Remove ``pin_name`` (or its whole branch if ``recursive=True``) with Undo/Redo."""
        if self.rig_guides is None:
            return []
        key = str(pin_name).strip().lower()
        if key not in self._guide_pin_handles:
            self._sync_guide_pin_handles()
        if key not in self._guide_pin_handles:
            return []
        self.selected_object = self._guide_pin_handles[key]
        prev_mirror = getattr(self, "rig_mirror_x", False)
        if mirror is not None:
            self.rig_mirror_x = bool(mirror)
        try:
            removed = self.remove_selected_guide_pin(recursive=bool(recursive))
        finally:
            if mirror is not None:
                self.rig_mirror_x = prev_mirror
        return removed or []

    def copy_guide_branch(self, pin_name: str) -> Optional[Dict[str, Any]]:
        """Copy the guide pin subtree rooted at ``pin_name`` into the rig clipboard."""
        if self.rig_guides is None:
            return None
        key = str(pin_name).strip().lower()
        if key not in self._guide_pin_handles:
            self._sync_guide_pin_handles()
        if key not in self._guide_pin_handles:
            return None
        self.selected_object = self._guide_pin_handles[key]
        return self.copy_selected_rig_hierarchy()

    def paste_guide_branch(self, target_pin: str, *, mirror: bool = False) -> Optional[Dict[str, Any]]:
        """Paste the copied rig clipboard branch as a child of ``target_pin`` (optionally mirrored)."""
        if self.rig_guides is None:
            return None
        key = str(target_pin).strip().lower()
        if key not in self._guide_pin_handles:
            self._sync_guide_pin_handles()
        if key not in self._guide_pin_handles:
            return None
        self.selected_object = self._guide_pin_handles[key]
        return self.paste_rig_hierarchy(mirror=bool(mirror))

    def attach_template_to_guide(
        self,
        parent_pin: str,
        template: Any,
        *,
        prefix: str = "",
        suffix: str = "",
        mirror: bool = False,
        auto_detect_if_missing: bool = True,
        model: Optional[Any] = None,
    ) -> List[str]:
        """
        Attach a body-part ``RigTemplate`` onto an existing guide pin (or bone name),
        optionally running ``auto_detect_rig_guides`` first if guides aren't active yet,
        with full Undo/Redo support.
        """
        from ..rigging.auto_rig import RigGuideSet

        if self.rig_guides is None:
            if not auto_detect_if_missing:
                raise ValueError("No active rig guides. Run auto-detect first.")
            self.auto_detect_rig_guides(model)

        before_dict = self.rig_guides.to_dict()
        created = self.rig_guides.attach_template(
            parent_pin,
            template,
            prefix=prefix,
            suffix=suffix,
            mirror=bool(mirror),
        )
        self._sync_guide_pin_handles()
        primary = created[0] if created else parent_pin
        if primary in self._guide_pin_handles:
            self.selected_object = self._guide_pin_handles[primary]
            self.update_selected_object_info(rebuild_props=True)
        self.mark_dirty(reload_geometry=False)

        if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
            after_dict = self.rig_guides.to_dict()

            def _restore(state_dict: Dict[str, Any], sel_name: Optional[str]) -> None:
                self.rig_guides = RigGuideSet.from_dict(state_dict)
                self._sync_guide_pin_handles()
                if sel_name and sel_name in self._guide_pin_handles:
                    self.selected_object = self._guide_pin_handles[sel_name]
                    self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=False)

            self.undo_manager.record(
                f"Attach Template Part to {parent_pin}",
                lambda d=before_dict, s=parent_pin: _restore(d, s),
                lambda d=after_dict, s=primary: _restore(d, s),
            )
        return created

    def copy_selected_rig_hierarchy(self) -> Optional[Dict[str, Any]]:
        """
        Copy the currently selected Guide Pin or Bone subtree into the internal rig clipboard.

        Returns the clipboard dictionary (with ``kind`` = ``'guide_subtree'`` or ``'bone_subtree'``
        and ``count`` = number of nodes copied), or ``None`` if no Guide Pin or Bone is selected.
        """
        from ..geometry.bone import Bone

        sel = getattr(self, "selected_object", None)
        if getattr(sel, "object_type", "") == "GuidePin" and self.rig_guides is not None:
            pin_name = str(getattr(sel, "pin_name", ""))
            if not pin_name:
                return None
            clip = self.rig_guides.copy_subtree(pin_name)
            clip["count"] = len(clip.get("order", []))
            self._rig_clipboard = clip
            return clip

        if isinstance(sel, Bone):
            root_head = np.asarray(sel.world_head, dtype=np.float64)
            parent_b = sel.parent_bone
            if parent_b is not None:
                parent_offset = root_head - np.asarray(parent_b.world_head, dtype=np.float64)
            else:
                parent_offset = np.zeros(3, dtype=np.float64)

            order: List[str] = []
            nodes: Dict[str, Dict[str, Any]] = {}
            edges: List[List[str]] = []
            queue: List[Bone] = [sel]
            visited = {id(sel)}
            while queue:
                cur = queue.pop(0)
                order.append(cur.name)
                h_rel = np.asarray(cur.world_head, dtype=np.float64) - root_head
                t_rel = np.asarray(cur.world_tail, dtype=np.float64) - root_head
                nodes[cur.name] = {
                    "head_rel": [round(float(x), 4) for x in h_rel],
                    "tail_rel": [round(float(x), 4) for x in t_rel],
                    "radius": float(getattr(cur, "radius", 2.0)),
                }
                for ch in cur.child_bones:
                    if id(ch) not in visited:
                        visited.add(id(ch))
                        edges.append([cur.name, ch.name])
                        queue.append(ch)

            clip = {
                "kind": "bone_subtree",
                "root": sel.name,
                "parent_offset": [round(float(x), 4) for x in parent_offset],
                "order": order,
                "nodes": nodes,
                "edges": edges,
                "count": len(order),
            }
            self._rig_clipboard = clip
            return clip

        return None

    def paste_rig_hierarchy(self, *, mirror: bool = False) -> Optional[Dict[str, Any]]:
        """
        Paste the copied rig hierarchy as a child branch of the currently selected
        Guide Pin or Bone (optionally mirrored across the symmetry axis).

        Supports GuidePin -> GuidePin, Bone -> Bone, and cross-type GuidePin <-> Bone pasting,
        with full Undo/Redo support.
        """
        from ..geometry.bone import Bone
        from ..rigging.auto_rig import RigGuideSet

        clip = getattr(self, "_rig_clipboard", None)
        if not isinstance(clip, dict):
            return None

        sel = getattr(self, "selected_object", None)
        sym_ax = int(getattr(self, "rig_symmetry_axis", 0))
        if self.rig_guides is not None:
            self.rig_guides.symmetry_axis = sym_ax

        # 1. Target is a GuidePin
        if getattr(sel, "object_type", "") == "GuidePin" and self.rig_guides is not None:
            target_pin = str(getattr(sel, "pin_name", ""))
            if not target_pin:
                return None

            guide_clip = clip
            if clip.get("kind") == "bone_subtree":
                # Convert copied Bone subtree into a GuidePin subtree clipboard
                b_nodes = clip.get("nodes") or {}
                g_nodes = {k: list(v["head_rel"]) for k, v in b_nodes.items()}
                guide_clip = {
                    "kind": "guide_subtree",
                    "root": str(clip["root"]).lower(),
                    "parent_offset": list(clip.get("parent_offset", [0.0, 0.0, 0.0])),
                    "order": [str(k).lower() for k in clip.get("order", [])],
                    "nodes": {str(k).lower(): v for k, v in g_nodes.items()},
                    "edges": [[str(a).lower(), str(b).lower()] for a, b in (clip.get("edges") or [])],
                }

            before_dict = self.rig_guides.to_dict()
            created = self.rig_guides.paste_subtree(target_pin, guide_clip, mirror=mirror)
            if not created:
                return None
            pasted_root = created[0]
            self._sync_guide_pin_handles()
            if pasted_root in self._guide_pin_handles:
                self.selected_object = self._guide_pin_handles[pasted_root]
            self.update_selected_object_info(rebuild_props=True)
            self.mark_dirty(reload_geometry=False)

            if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
                after_dict = self.rig_guides.to_dict()

                def _restore_guides(state_dict: Dict[str, Any], sel_name: str) -> None:
                    self.rig_guides = RigGuideSet.from_dict(state_dict)
                    self._sync_guide_pin_handles()
                    if sel_name in self._guide_pin_handles:
                        self.selected_object = self._guide_pin_handles[sel_name]
                    self.update_selected_object_info(rebuild_props=True)
                    self.mark_dirty(reload_geometry=False)

                lbl = f"Paste {'Mirrored ' if mirror else ''}Guide Branch ({len(created)})"
                self.undo_manager.record(
                    lbl,
                    lambda d=before_dict, s=target_pin: _restore_guides(d, s),
                    lambda d=after_dict, s=pasted_root: _restore_guides(d, s),
                )

            return {"target_type": "GuidePin", "target": target_pin, "created": created, "mirrored": mirror}

        # 2. Target is a Bone
        if isinstance(sel, Bone):
            root_skel = sel.root_bone
            existing_names = {b.name for b in root_skel.skeleton_bones}
            target_head = np.asarray(sel.world_head, dtype=np.float64)
            parent_off = np.asarray(clip.get("parent_offset", [0.0, 0.0, 0.0]), dtype=np.float64).copy()
            if mirror:
                parent_off[sym_ax] = -parent_off[sym_ax]

            base_head = target_head + parent_off
            if float(np.linalg.norm(parent_off)) < 1e-3:
                base_head = np.asarray(sel.world_tail, dtype=np.float64)

            def _unique_bone_name(orig: str, copy_idx: int) -> str:
                side = ""
                stem = orig
                if orig.endswith("_L") or orig.endswith("_l"):
                    stem, side = orig[:-2], ("_R" if mirror else "_L")
                elif orig.endswith("_R") or orig.endswith("_r"):
                    stem, side = orig[:-2], ("_L" if mirror else "_R")
                return f"{stem}_Copy{copy_idx}{side}"

            order = list(clip.get("order") or [])
            if not order:
                return None
            copy_idx = 1
            while any(_unique_bone_name(n, copy_idx) in existing_names for n in order):
                copy_idx += 1

            # Normalize either bone_subtree or guide_subtree into head/tail world pairs
            bone_specs: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
            edges = [[str(a), str(b)] for a, b in (clip.get("edges") or [])]
            if clip.get("kind") == "bone_subtree":
                b_nodes = clip.get("nodes") or {}
                for orig in order:
                    info = b_nodes[orig]
                    hr = np.asarray(info["head_rel"], dtype=np.float64).copy()
                    tr = np.asarray(info["tail_rel"], dtype=np.float64).copy()
                    if mirror:
                        hr[sym_ax] = -hr[sym_ax]
                        tr[sym_ax] = -tr[sym_ax]
                    bone_specs[orig] = (base_head + hr, base_head + tr, float(info.get("radius", 2.0)))
            else:
                g_nodes = clip.get("nodes") or {}
                ch_map: Dict[str, List[str]] = {}
                for a, b in edges:
                    ch_map.setdefault(a, []).append(b)
                for orig in order:
                    hr = np.asarray(g_nodes[orig], dtype=np.float64).copy()
                    if mirror:
                        hr[sym_ax] = -hr[sym_ax]
                    h_w = base_head + hr
                    chs = ch_map.get(orig, [])
                    if chs and chs[0] in g_nodes:
                        tr = np.asarray(g_nodes[chs[0]], dtype=np.float64).copy()
                        if mirror:
                            tr[sym_ax] = -tr[sym_ax]
                        t_w = base_head + tr
                    else:
                        t_w = h_w + np.array([0.0, 0.0, 8.0], dtype=np.float64)
                    bone_specs[orig] = (h_w, t_w, max(0.5, float(getattr(sel, "radius", 2.0)) * 0.85))

            parent_map: Dict[str, str] = {}
            for a, b in edges:
                parent_map[b] = a

            created_bones: Dict[str, Bone] = {}
            created_names: List[str] = []
            for orig in order:
                new_bname = _unique_bone_name(orig, copy_idx)
                h_w, t_w, rad = bone_specs[orig]
                if float(np.linalg.norm(t_w - h_w)) < 1e-4:
                    t_w = h_w + np.array([0.0, 0.0, 5.0], dtype=np.float64)
                p_orig = parent_map.get(orig)
                parent_bone_obj = created_bones.get(p_orig, sel) if p_orig is not None else sel
                new_b = parent_bone_obj.add_child_bone_world(new_bname, h_w, t_w, radius=rad)
                new_b.show_gizmo = bool(getattr(sel, "show_gizmo", True))
                created_bones[orig] = new_b
                created_names.append(new_bname)

            pasted_root_bone = created_bones[order[0]]
            pasted_root_bone.capture_rest_pose(recursive=True)
            self.selected_object = pasted_root_bone
            self.update_selected_object_info(rebuild_props=True)
            self.mark_dirty(reload_geometry=True)

            if hasattr(self, "undo_manager") and not self.undo_manager.is_suspended:
                def _undo_bone_paste(parent_obj=sel, branch=pasted_root_bone) -> None:
                    if branch in parent_obj.children:
                        parent_obj.children.remove(branch)
                        branch._parent = None
                    self.selected_object = parent_obj
                    self.update_selected_object_info(rebuild_props=True)
                    self.mark_dirty(reload_geometry=True)

                def _redo_bone_paste(parent_obj=sel, branch=pasted_root_bone) -> None:
                    if branch not in parent_obj.children:
                        parent_obj.add(branch)
                    self.selected_object = branch
                    self.update_selected_object_info(rebuild_props=True)
                    self.mark_dirty(reload_geometry=True)

                lbl = f"Paste {'Mirrored ' if mirror else ''}Bone Branch ({len(created_names)})"
                self.undo_manager.record(lbl, _undo_bone_paste, _redo_bone_paste)

            return {"target_type": "Bone", "target": sel.name, "created": created_names, "mirrored": mirror}

        return None

    def apply_built_rig_result(
        self,
        target: Any,
        result: Any,
        *,
        clear_guides: bool = True,
    ) -> Any:
        """Attach a completed ``AutoRigResult`` onto ``target`` on the main/render thread."""
        from ..geometry.bone import Bone
        from ..geometry.object_group import ObjectGroup

        if isinstance(target, ObjectGroup):
            target.children = [c for c in target.children if not isinstance(c, Bone)]
            target.add(result.root_bone)

        if clear_guides:
            self.clear_rig_guides()
        self.mark_dirty(reload_geometry=True)
        return result

    def build_rig_from_active_guides(
        self,
        model: Optional[Any] = None,
        *,
        weight_method: str = "voxel",
        include_fingers: bool = True,
        voxel_res: int = 56,
        auto_detect_if_missing: bool = True,
        clear_guides: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Any:
        """
        Build a complete oriented skeleton and skinning weights from the active Guide Pins,
        attaching the generated skeleton cleanly onto the active model hierarchy.
        """
        from ..rigging.auto_rig import build_rig_from_guides

        target = model if model is not None else (
            self._current_model if self._current_model is not None else self._cached_model_ref
        )
        if target is None:
            raise ValueError("No active model to rig.")
        if self.rig_guides is None:
            if not auto_detect_if_missing:
                raise ValueError("No active rig guides. Run auto_detect_rig_guides() first.")
            self.auto_detect_rig_guides(target)

        result = build_rig_from_guides(
            target,
            self.rig_guides,
            weight_method=weight_method,
            include_fingers=include_fingers,
            voxel_res=voxel_res,
            verify=True,
            progress_cb=progress_cb,
        )

        return self.apply_built_rig_result(target, result, clear_guides=clear_guides)

    def _pick_guide_pins_at_screen(
        self,
        screen_x: float,
        screen_y: float,
        pick_radius_px: float = 15.0,
    ) -> List[Tuple[float, Any, np.ndarray, Optional[Any]]]:
        """Screen-space hit-test against active Auto-Rig Guide Pins (body + all finger joints)."""
        guides = getattr(self, "rig_guides", None)
        if guides is None or not guides.pins:
            return []
        self._sync_guide_pin_handles()
        all_pins = (
            self.rig_guides.iter_all_pins()
            if hasattr(self.rig_guides, "iter_all_pins")
            else [(k, np.asarray(v, dtype=np.float64)) for k, v in self.rig_guides.pins.items()]
        )
        if not all_pins:
            return []
        pin_names = [k for k, _ in all_pins]
        pts = np.array([p for _, p in all_pins], dtype=np.float64)
        sc, depths, valid = self.camera.project_points(
            pts,
            view_width=self.width,
            view_height=self.height,
            origin_x=0.0,
            origin_y=0.0,
        )
        hits: List[Tuple[float, Any, np.ndarray, Optional[Any]]] = []
        eye = np.asarray(self.camera.eye, dtype=np.float64)
        for i, pname in enumerate(pin_names):
            if not bool(valid[i]):
                continue
            dx = float(sc[i, 0]) - float(screen_x)
            dy = float(sc[i, 1]) - float(screen_y)
            d_px = float(np.hypot(dx, dy))
            rad = 11.0 if pname.startswith("finger_") else pick_radius_px
            if d_px <= rad:
                handle = self._guide_pin_handles.get(pname)
                if handle is not None:
                    cam_dist = float(np.linalg.norm(pts[i] - eye))
                    hits.append((d_px * 0.01 + cam_dist * 1e-4, handle, np.eye(4, dtype=np.float64), None))
        hits.sort(key=lambda h: h[0])
        return hits

    def _draw_rig_guides(self, origin_x: float = 0.0, origin_y: float = 0.0) -> None:
        """Render interactive 3D Auto-Rig Guide Pins and planned skeleton preview edges."""
        if self.rig_guides is None or dpg is None or not dpg.does_item_exist(self.drawlist_tag):
            return
        pins = self.rig_guides.pins
        if not pins:
            return
        pin_names = list(pins.keys())
        pts = np.array([pins[k] for k in pin_names], dtype=np.float64)
        sc, _, valid = self.camera.project_points(
            pts,
            view_width=self.width,
            view_height=self.height,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        proj: Dict[str, Tuple[float, float]] = {}
        for i, pname in enumerate(pin_names):
            if bool(valid[i]):
                proj[pname] = (float(sc[i, 0]), float(sc[i, 1]))

        # Planned skeleton preview edges (standard + user-added custom edges)
        custom_edge_set = {
            (str(a).lower(), str(b).lower())
            for a, b in (getattr(self.rig_guides, "custom_edges", None) or [])
        }
        if hasattr(self.rig_guides, "get_all_edges"):
            preview_edges = self.rig_guides.get_all_edges()
        else:
            preview_edges = [
                ("pelvis", "spine"), ("spine", "chest"), ("chest", "neck"),
                ("neck", "chin"), ("chin", "head_top"),
                ("chin", "jaw"), ("jaw", "jaw_tip"),
                ("jaw_tip", "mouth_l"), ("jaw_tip", "mouth_r"),
                ("chest", "shoulder_l"), ("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"), ("wrist_l", "hand_l"),
                ("chest", "shoulder_r"), ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r"), ("wrist_r", "hand_r"),
                ("pelvis", "hip_l"), ("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("ankle_l", "toe_l"),
                ("pelvis", "hip_r"), ("hip_r", "knee_r"), ("knee_r", "ankle_r"), ("ankle_r", "toe_r"),
            ]
        for a, b in preview_edges:
            if a in proj and b in proj:
                edge_col = (90, 240, 190, 235) if (a, b) in custom_edge_set else (235, 130, 255, 220)
                dpg.draw_line(proj[a], proj[b], color=(0, 0, 0, 170), thickness=4.0, parent=self.drawlist_tag)
                dpg.draw_line(proj[a], proj[b], color=edge_col, thickness=2.0, parent=self.drawlist_tag)

        sel_pin = getattr(self.selected_object, "pin_name", None) if getattr(self.selected_object, "object_type", "") == "GuidePin" else None
        sel_pin_low = sel_pin.lower() if isinstance(sel_pin, str) else None
        sel_fp = self.rig_guides._parse_finger_pin_key(sel_pin_low) if sel_pin_low else None

        for pname, (px, py) in proj.items():
            is_sel = (pname == sel_pin_low)
            fp = self.rig_guides._parse_finger_pin_key(pname)
            is_finger = fp is not None
            if is_sel:
                col = (255, 230, 50, 255)
                r = 6.0 if is_finger else 8.5
            elif pname.endswith("_l"):
                col = (255, 130, 230, 235) if is_finger else (255, 95, 220, 255)
                r = 3.5 if is_finger else 6.5
            elif pname.endswith("_r"):
                col = (110, 230, 255, 235) if is_finger else (70, 220, 255, 255)
                r = 3.5 if is_finger else 6.5
            else:
                col = (255, 210, 80, 255)
                r = 7.0

            dpg.draw_circle((px, py), radius=r + (1.5 if is_finger else 2.0), color=(0, 0, 0, 210), thickness=1.8 if is_finger else 2.5, parent=self.drawlist_tag)
            dpg.draw_circle((px, py), radius=r, color=(255, 255, 255, 255), fill=col, thickness=1.2 if is_finger else 1.5, parent=self.drawlist_tag)
            show_label = (not is_finger) or (sel_fp is not None and fp[0] == sel_fp[0] and fp[2] == sel_fp[2])
            if show_label:
                dpg.draw_text((px + r + 4.0, py - 6.0), pname, color=(0, 0, 0, 210), size=12, parent=self.drawlist_tag)
                dpg.draw_text((px + r + 3.0, py - 7.0), pname, color=col, size=12, parent=self.drawlist_tag)

    def draw_gizmos(self, model: Optional[MeshObject] = None, origin_x: float = 0.0, origin_y: float = 0.0) -> None:
        """
        Render overlay gizmos for all objects in the scene.
        Dispatches draw_gizmos to scene objects, letting each object determine how and when to draw.
        """
        if dpg is None or not dpg.does_item_exist(self.drawlist_tag):
            return
        if getattr(self, "rig_guides", None) is not None:
            self._draw_rig_guides(origin_x=origin_x, origin_y=origin_y)
        if not getattr(self, "show_skeleton_gizmos", True):
            return

        visited: Set[int] = set()
        bone_dist = float(getattr(self, "bone_max_distance", 0.0))
        max_distance = bone_dist if bone_dist > 0.0 else None
        hovered_bone = getattr(self, "hovered_bone", None)
        show_bone_axes = bool(getattr(self, "show_bone_axes", False))

        if model is not None and hasattr(model, "draw_gizmos"):
            model.draw_gizmos(
                camera=self.camera,
                view_width=self.width,
                view_height=self.height,
                drawlist_tag=self.drawlist_tag,
                selected_object=self.selected_object,
                origin_x=origin_x,
                origin_y=origin_y,
                visited=visited,
                max_distance=max_distance,
                hovered_bone=hovered_bone,
                show_axes=show_bone_axes,
            )

        if (
            self.selected_object is not None
            and id(self.selected_object) not in visited
            and hasattr(self.selected_object, "draw_gizmos")
        ):
            self.selected_object.draw_gizmos(
                camera=self.camera,
                view_width=self.width,
                view_height=self.height,
                drawlist_tag=self.drawlist_tag,
                selected_object=self.selected_object,
                origin_x=origin_x,
                origin_y=origin_y,
                visited=visited,
                max_distance=max_distance,
                hovered_bone=hovered_bone,
                show_axes=show_bone_axes,
            )

    def render_skeleton_overlay(self, model: Optional[MeshObject] = None, origin_x: float = 0.0, origin_y: float = 0.0) -> None:
        """Backward-compatible wrapper routing to draw_gizmos."""
        self.draw_gizmos(model=model, origin_x=origin_x, origin_y=origin_y)

    def draw_orbit_pivot_marker(self, origin_x: float = 0.0, origin_y: float = 0.0) -> None:
        """Render a high-contrast 3D reticle marker at the user-selected custom orbit pivot."""
        pivot = getattr(self, "custom_orbit_pivot", None)
        if pivot is None or dpg is None or not dpg.does_item_exist(self.drawlist_tag):
            return
        sc, _, valid = self.camera.project_points(
            pivot.reshape(1, 3),
            view_width=self.width,
            view_height=self.height,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        if len(valid) == 0 or not bool(valid[0]):
            return
        px, py = float(sc[0][0]), float(sc[0][1])
        shadow = (0, 0, 0, 210)
        accent = (255, 110, 220, 255)
        r_outer = 9.0
        tick_in = 5.0
        tick_out = 14.0

        # Outer ring + crosshair shadow
        dpg.draw_circle((px, py), radius=r_outer, color=shadow, thickness=3.5, parent=self.drawlist_tag)
        for dx0, dy0, dx1, dy1 in (
            (-tick_out, 0.0, -tick_in, 0.0),
            (tick_in, 0.0, tick_out, 0.0),
            (0.0, -tick_out, 0.0, -tick_in),
            (0.0, tick_in, 0.0, tick_out),
        ):
            dpg.draw_line((px + dx0, py + dy0), (px + dx1, py + dy1), color=shadow, thickness=3.5, parent=self.drawlist_tag)
            dpg.draw_line((px + dx0, py + dy0), (px + dx1, py + dy1), color=accent, thickness=1.8, parent=self.drawlist_tag)

        dpg.draw_circle((px, py), radius=r_outer, color=accent, thickness=1.8, parent=self.drawlist_tag)
        dpg.draw_circle((px, py), radius=2.5, color=(255, 255, 255, 255), fill=accent, parent=self.drawlist_tag)

    @staticmethod
    def _estimate_hud_text_width(text: str, size: float) -> float:
        """Estimate pixel width of a HUD text line drawn with dpg.draw_text(size=size)."""
        narrow = "ilI1|!.,:;'`[]() "
        wide = "WM@QOG#"
        s = float(size)
        width = 0.0
        for ch in text:
            if ord(ch) > 127:
                width += s * 1.25
            elif ch in narrow:
                width += s * 0.34
            elif ch in wide:
                width += s * 0.78
            elif ch.isupper():
                width += s * 0.64
            else:
                width += s * 0.54
        return width

    def draw_hud(self, origin_x: float, origin_y: float, model: Optional[MeshObject] = None) -> None:
        """
        Draw on-screen heads up display with navigation instructions, FPS, camera stats, and selection.
        Automatically sizes the HUD panel to fit all active status lines cleanly.
        """
        drawings_cnt = len(self.scratchpad.strokes) if hasattr(self, "scratchpad") else 0

        eye = self.camera.eye
        backend_str = "OpenGL Z-Buffer (HW)" if self.use_opengl else "CPU Painter's"
        cam_dist = self.camera.distance_to_anchor()
        cam_line = f"Cam: [{eye[0]:.1f}, {eye[1]:.1f}, {eye[2]:.1f}]  Dist: {cam_dist:.1f}  FPS: {self.fps:.1f}  [{backend_str}]"

        mode_str = "Flying Camera (WASD+QE)" if self.fly_mode else "Turntable Orbit (Mouse Drag)"
        drawings_info = f" | \u270e Drawings: {drawings_cnt}" if drawings_cnt > 0 else ""
        tool_status = ""
        if getattr(self, "tool_mode", "") == "pivot":
            tool_status = " | 🎯 Pick Orbit Pivot"
        elif hasattr(self, "measure_tool") and self.measure_tool.active:
            tool_status = " | 📐 Caliper (2 Pts)"
        elif hasattr(self, "gizmo") and self.gizmo.enabled and self.gizmo.mode != GizmoMode.NONE:
            mode_name = "Move" if self.gizmo.mode == GizmoMode.TRANSLATE else self.gizmo.mode.value.capitalize()
            snap_str = " [Snap]" if self.gizmo.snap_enabled else ""
            # Single-codepoint joystick (U+1F579 without U+FE0F variation selector) avoids extra blank glyph spacing
            tool_status = f" | \U0001f579 Gizmo: {mode_name}{snap_str}"
        if getattr(self, "custom_orbit_pivot", None) is not None and getattr(self, "tool_mode", "") != "pivot":
            pv = self.custom_orbit_pivot
            tool_status += f" | 🎯 Pivot:[{pv[0]:.1f},{pv[1]:.1f},{pv[2]:.1f}]"

        mode_line = f"Mode: {mode_str}{drawings_info}{tool_status}"
        nav_line1 = "Left-Drag: Orbit | Right-Drag: Look | Mid-Drag: Pan | Mid/Alt-Click: Pivot"
        nav_line2 = "Click: Select | W/E/R: Gizmo | M: Measure | P: Pivot | Ctrl+LMouse: Draw"

        lines_with_sizes = [
            (cam_line, 13),
            (mode_line, 13),
            (nav_line1, 11),
            (nav_line2, 11),
        ]
        sel_line: Optional[str] = None
        if self.selected_object is not None:
            sel_pos = self.selected_object.position
            sel_line = f"Selected: {self.selected_object_name}  Pos: [{sel_pos[0]:.1f}, {sel_pos[1]:.1f}, {sel_pos[2]:.1f}]"
            lines_with_sizes.append((sel_line, 12))

        max_text_w = max(self._estimate_hud_text_width(txt, sz) for txt, sz in lines_with_sizes)
        max_avail_w = max(300, int(self.width) - 24)
        hud_w = min(max_avail_w, max(300, int(math.ceil(max_text_w)) + 26))
        hud_h = 104 if self.selected_object is not None else 82

        hud_bg_p0 = (origin_x + 12, origin_y + 12)
        hud_bg_p1 = (origin_x + 12 + hud_w, origin_y + 12 + hud_h)
        dpg.draw_rectangle(
            hud_bg_p0,
            hud_bg_p1,
            color=(45, 52, 65, 220),
            fill=(18, 22, 28, 220),
            rounding=6,
            parent=self.drawlist_tag
        )

        dpg.draw_text(
            (origin_x + 22, origin_y + 18),
            cam_line,
            color=(200, 220, 255, 255),
            size=13,
            parent=self.drawlist_tag
        )

        dpg.draw_text(
            (origin_x + 22, origin_y + 36),
            mode_line,
            color=(100, 240, 180, 255),
            size=13,
            parent=self.drawlist_tag
        )

        dpg.draw_text(
            (origin_x + 22, origin_y + 54),
            nav_line1,
            color=(165, 180, 200, 255),
            size=11,
            parent=self.drawlist_tag
        )

        dpg.draw_text(
            (origin_x + 22, origin_y + 70),
            nav_line2,
            color=(165, 180, 200, 255),
            size=11,
            parent=self.drawlist_tag
        )

        if sel_line is not None:
            dpg.draw_text(
                (origin_x + 22, origin_y + 88),
                sel_line,
                color=(0, 240, 255, 255),
                size=12,
                parent=self.drawlist_tag
            )

        # Highlight pick-pivot mode banner when active
        if getattr(self, "tool_mode", "") == "pivot":
            pivot_banner = "🎯 PICK PIVOT MODE: Click any point/bone to set rotation pivot (Esc cancel)"
            pivot_w = min(max_avail_w, int(math.ceil(self._estimate_hud_text_width(pivot_banner, 12))) + 24)
            dpg.draw_rectangle(
                (origin_x + 12, origin_y + hud_h + 18),
                (origin_x + 12 + pivot_w, origin_y + hud_h + 44),
                color=(255, 110, 220, 240),
                fill=(75, 25, 65, 220),
                rounding=4,
                parent=self.drawlist_tag
            )
            dpg.draw_text(
                (origin_x + 22, origin_y + hud_h + 23),
                pivot_banner,
                color=(255, 175, 240, 255),
                size=12,
                parent=self.drawlist_tag
            )

        # Highlight active Auto-Rig Guide Pin mode banner
        if getattr(self, "rig_guides", None) is not None:
            sym_lbl = ("X", "Y", "Z")[int(getattr(self, "rig_symmetry_axis", 0)) % 3]
            mirror_tag = f" [{sym_lbl}-Mirror ON]" if getattr(self, "rig_mirror_x", False) else ""
            cur_mode = getattr(self, "tool_mode", "")
            sel_pin_name = (
                getattr(self.selected_object, "pin_name", None)
                if getattr(self.selected_object, "object_type", "") == "GuidePin"
                else None
            )
            if cur_mode == "place_pin":
                banner_txt = f"AIM & PLACE PIN{mirror_tag}: Click any joint on mesh to center pin (click pin to switch, Esc exit)"
                banner_w = 640
                border_col = (255, 220, 70, 245)
                fill_col = (68, 48, 12, 235)
                txt_col = (255, 235, 130, 255)
            elif cur_mode == "add_child_pin":
                target_lbl = f"'{sel_pin_name}'" if sel_pin_name else "selected pin"
                banner_txt = f"+ ADD CHILD PIN{mirror_tag}: Click mesh to add child under {target_lbl} (click pin to switch, Esc exit)"
                banner_w = 670
                border_col = (80, 240, 185, 245)
                fill_col = (14, 58, 48, 235)
                txt_col = (150, 255, 220, 255)
            elif cur_mode == "add_parent_pin":
                target_lbl = f"'{sel_pin_name}'" if sel_pin_name else "selected pin"
                banner_txt = f"+ ADD PARENT PIN{mirror_tag}: Click mesh to insert parent above {target_lbl} (click pin to switch, Esc exit)"
                banner_w = 690
                border_col = (100, 195, 255, 245)
                fill_col = (16, 44, 72, 235)
                txt_col = (170, 225, 255, 255)
            else:
                banner_txt = f"AUTO-RIG GUIDES{mirror_tag}: Drag (W) | Shift+Click move | Ctrl+Shift+Click +Child | Alt+Shift+Click +Parent"
                banner_w = 720
                border_col = (235, 110, 255, 240)
                fill_col = (58, 18, 68, 230)
                txt_col = (250, 190, 255, 255)
            dpg.draw_rectangle(
                (origin_x + 12, origin_y + 12 + hud_h + 8),
                (origin_x + 12 + banner_w, origin_y + 12 + hud_h + 38),
                color=border_col,
                fill=fill_col,
                rounding=6,
                parent=self.drawlist_tag
            )
            dpg.draw_text(
                (origin_x + 22, origin_y + hud_h + 23),
                banner_txt,
                color=txt_col,
                size=12,
                parent=self.drawlist_tag
            )
        # Highlight rig edit mode banner when active
        elif getattr(self, "rig_edit_mode", False):
            mirror_tag = " [X-Mirror ON]" if getattr(self, "rig_mirror_x", False) else ""
            dpg.draw_rectangle(
                (origin_x + 12, origin_y + 12 + hud_h + 8),
                (origin_x + 445, origin_y + 12 + hud_h + 38),
                color=(255, 165, 55, 240),
                fill=(65, 38, 12, 230),
                rounding=6,
                parent=self.drawlist_tag
            )
            dpg.draw_text(
                (origin_x + 22, origin_y + hud_h + 23),
                f"🦴 RIG EDIT MODE{mirror_tag}: Mesh frozen — edit bones freely (toggle off to rebind)",
                color=(255, 200, 110, 255),
                size=12,
                parent=self.drawlist_tag
            )
        # Highlight scratchpad eraser mode or drawing mode banner
        elif getattr(self.scratchpad, "eraser_mode", False) or getattr(self.scratchpad, "is_erasing", False):
            dpg.draw_rectangle(
                (origin_x + 12, origin_y + 12 + hud_h + 8),
                (origin_x + 430, origin_y + 12 + hud_h + 38),
                color=(255, 80, 100, 240),
                fill=(65, 18, 24, 230),
                rounding=6,
                parent=self.drawlist_tag
            )
            dpg.draw_text(
                (origin_x + 22, origin_y + hud_h + 23),
                "🧹 ERASER MODE: Click or Drag over strokes to erase (Esc to exit)",
                color=(255, 160, 170, 255),
                size=12,
                parent=self.drawlist_tag
            )
        elif getattr(self, "is_ctrl_down", False) or getattr(self.scratchpad, "is_drawing", False):
            dpg.draw_rectangle(
                (origin_x + 12, origin_y + 12 + hud_h + 8),
                (origin_x + 410, origin_y + 12 + hud_h + 38),
                color=(255, 215, 0, 240),
                fill=(40, 32, 10, 230),
                rounding=6,
                parent=self.drawlist_tag
            )
            dpg.draw_text(
                (origin_x + 22, origin_y + hud_h + 23),
                "✏️ SCRATCHPAD MODE: Ctrl+LDrag Draw | Ctrl+RDrag Erase",
                color=(255, 225, 50, 255),
                size=12,
                parent=self.drawlist_tag
            )

        # Foldable Hessian Medial Legend in top-right corner whenever Show Local Minima is active
        sdf_cfg = getattr(self, "sdf_inspection_config", None)
        if sdf_cfg is not None and getattr(sdf_cfg, "show_hessian_minima", False):
            is_open = bool(getattr(self, "_hessian_legend_open", True))
            entries = [
                ((255, 217, 38, 255), "SPHERE  (+,+,+)  Core / Min"),
                ((38, 242, 255, 255), "CYLINDER (+,+,0) Limb Axis"),
                ((255, 64, 217, 255), "PLANE   (+,0,0)  Sheet / Wall"),
                ((255, 115, 51, 255), "SADDLE  (+,*,-)  Pinch / Fork"),
                ((204, 204, 204, 220), "FLAT    (0,0,0)  Zero Curv."),
            ]
            hdr_txt = "▼ Hessian Legend" if is_open else "▶ Hessian Legend"
            hdr_h = 24
            row_h = 18
            box_w = 212 if is_open else 142
            box_h = (hdr_h + len(entries) * row_h + 8) if is_open else hdr_h
            x1 = origin_x + self.width - 12
            x0 = max(origin_x + 12, x1 - box_w)
            y0 = origin_y + 12
            y1 = y0 + box_h
            self._hessian_legend_header_rect = (x0 - origin_x, y0 - origin_y, x1 - origin_x, y0 + hdr_h - origin_y)
            dpg.draw_rectangle(
                (x0, y0),
                (x1, y1),
                color=(110, 145, 185, 210),
                fill=(16, 20, 28, 225),
                rounding=6,
                parent=self.drawlist_tag,
            )
            dpg.draw_text(
                (x0 + 10, y0 + 5),
                hdr_txt,
                color=(185, 225, 255, 255),
                size=12,
                parent=self.drawlist_tag,
            )
            if is_open:
                dpg.draw_line(
                    (x0 + 6, y0 + hdr_h),
                    (x1 - 6, y0 + hdr_h),
                    color=(70, 95, 125, 160),
                    thickness=1.0,
                    parent=self.drawlist_tag,
                )
                for idx_e, (col_e, lbl_e) in enumerate(entries):
                    ry = y0 + hdr_h + 6 + idx_e * row_h
                    dpg.draw_circle(
                        (x0 + 16, ry + 6),
                        4.5,
                        color=(255, 255, 255, 180),
                        fill=col_e,
                        parent=self.drawlist_tag,
                    )
                    dpg.draw_text(
                        (x0 + 27, ry),
                        lbl_e,
                        color=(225, 232, 240, 255),
                        size=11,
                        parent=self.drawlist_tag,
                    )
        else:
            self._hessian_legend_header_rect = None

    def _render_cpu_scene(self, model: Optional[MeshObject], origin_x: float, origin_y: float) -> None:
        """Render scene using CPU Painter's algorithm fallback."""
        # Background Fill
        dpg.draw_rectangle(
            (origin_x, origin_y),
            (origin_x + self.width, origin_y + self.height),
            color=VIEWPORT_BG_COLOR,
            fill=VIEWPORT_BG_COLOR,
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

    def get_sdf_inspection_config(self) -> Any:
        """Return the active ``SDFInspectionConfig`` (lazily created)."""
        cfg = getattr(self, "sdf_inspection_config", None)
        if cfg is None:
            from ..analysis.sdf_inspection import SDFInspectionConfig

            cfg = SDFInspectionConfig()
            self.sdf_inspection_config = cfg
        return cfg

    def refresh_sdf_inspection(self, model: Optional[Any]) -> Optional[Any]:
        """Compute or retrieve cached ``SDFRenderData`` asynchronously for the selected object or full scene."""
        cfg = self.get_sdf_inspection_config()
        cache = getattr(self, "_sdf_inspection_cache", None)
        if (not cfg.enabled and not cfg.show_hessian_minima) or model is None:
            if cache is not None:
                cache.clear()
            self.last_sdf_render_data = None
            return None

        if cache is None:
            from ..analysis.sdf_inspection import SDFInspectionCache

            cache = SDFInspectionCache()
            self._sdf_inspection_cache = cache

        from ..geometry.bone import Bone

        sel = getattr(self, "selected_object", None)
        use_sel = sel is not None and not isinstance(sel, Bone)
        target = sel if use_sel else model
        transform = getattr(self, "selected_object_transform", None) if use_sel else None

        clip_plane_active = bool(
            self.gl_renderer is not None
            and getattr(self.gl_renderer, "clip_plane_enabled", False)
        )
        clip_plane = (
            getattr(self.gl_renderer, "clip_plane", None)
            if (self.gl_renderer is not None and clip_plane_active)
            else getattr(self, "sdf_slice_plane", None)
        )

        data = cache.get_or_build_async(
            target,
            cfg,
            transform=transform,
            clip_plane=clip_plane,
            clip_plane_active=clip_plane_active,
            on_ready=lambda: self.mark_dirty(reload_geometry=False),
        )
        self.last_sdf_render_data = data
        return data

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

        self._current_model = model
        if hasattr(self, "scratchpad") and self.scratchpad is not None:
            self.scratchpad.set_model(model)
        self._sync_skinning_visualization(model)

        # Update mouse drag first so viewport press-origin state is up to date for flight input
        self.handle_mouse_input()
        self.handle_flight_input(dt)

        # Check if model changed
        if model is not self._cached_model_ref:
            self.mark_dirty(reload_geometry=True)
            self._cached_model_ref = model

        # Auto-resize viewport canvas if container size changes
        if dpg.does_item_exist("viewport_container"):
            rect_size = dpg.get_item_rect_size("viewport_container")
            if rect_size[0] > 50 and rect_size[1] > 50:
                cur_w = int(rect_size[0])
                cur_h = int(rect_size[1])
                if cur_w != self.width or cur_h != self.height:
                    self.resize(cur_w, cur_h)

        hud_mgr = getattr(self, "scene_hud_manager", None)
        if hud_mgr is not None and hud_mgr.poll_collapsible_states():
            self.is_dirty = True

        if not self.is_dirty:
            return

        # Clear previous frame drawings
        dpg.delete_item(self.drawlist_tag, children_only=True)

        origin_x = 0.0
        origin_y = 0.0

        if self.use_opengl and self.gl_renderer is not None:
            sdf_data = self.refresh_sdf_inspection(model)
            sdf_cfg = self.get_sdf_inspection_config()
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
                diffuse=self.diffuse_intensity,
                selected_object=self.selected_object,
                sdf_data=sdf_data,
                hide_model=bool(sdf_data is not None and sdf_cfg.hide_original_mesh),
            )
            expected_size = self.width * self.height * 4
            if pixels is not None and len(pixels) == expected_size:
                # Cache latest rendered RGBA frame for instant bridge snapshot grabs
                try:
                    self._last_frame_rgba = np.clip(
                        np.asarray(pixels, dtype=np.float32).reshape(self.height, self.width, 4) * 255.0,
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                except Exception:
                    pass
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

        # 4. Selection Highlight
        if self.selected_object is not None:
            self.draw_selection_highlight(origin_x, origin_y)

        # 5. Scratchpad Polyline Annotations (Ctrl + LMouse)
        if hasattr(self, "scratchpad"):
            self.scratchpad.render(
                camera=self.camera,
                view_width=self.width,
                view_height=self.height,
                origin_x=origin_x,
                origin_y=origin_y,
                drawlist_tag=self.drawlist_tag
            )

        # 5b. Scene Object Gizmos (e.g. skeleton bones, drawn on top like scratchpad strokes)
        self.draw_gizmos(model, origin_x, origin_y)

        # 6. Multi-Plane Viewport Grid (when plane is not default XY or during CPU fallback)
        if self.show_grid and hasattr(self, "grid") and self.grid.visible:
            if not self.use_opengl or self.grid.plane != GridPlane.XY or self.grid.elevation != 0.0:
                self.grid.render(self.camera, self.width, self.height, self.drawlist_tag, origin_x, origin_y)

        # 7. Measurement Tool (Point-to-Point Caliper & Bounding Box Dimensions)
        if hasattr(self, "measure_tool"):
            mouse_p = dpg.get_mouse_pos(local=False)
            local_m = (mouse_p[0] - origin_x, mouse_p[1] - origin_y)
            self.measure_tool.render(
                self.camera, self.width, self.height, self.drawlist_tag,
                current_mouse_pos=local_m, model=model, origin_x=origin_x, origin_y=origin_y
            )

        # 8. Interactive 3D Transform Gizmo (Translate / Rotate / Scale)
        if (
            hasattr(self, "gizmo")
            and self.gizmo.enabled
            and self.gizmo.mode != GizmoMode.NONE
            and self.selected_object is not None
        ):
            self.gizmo.render(
                self.selected_object, self.camera, self.width, self.height,
                self.drawlist_tag, origin_x, origin_y
            )

        # 8b. Custom 3D Orbit Pivot Crosshair Marker
        if getattr(self, "custom_orbit_pivot", None) is not None:
            self.draw_orbit_pivot_marker(origin_x, origin_y)

        # 9. On-screen HUD
        if self.show_hud:
            self.draw_hud(origin_x, origin_y, model)

        # 10. Custom Scene HUD Overlays (screen-space & 3D world-space interactive/read-only)
        if getattr(self, "scene_hud_manager", None) is not None:
            self.scene_hud_manager.update_and_draw(
                self.camera,
                self.width,
                self.height,
                self.drawlist_tag,
                origin_x,
                origin_y,
            )


        self._current_model = model
        self.is_dirty = False

    def _sync_skinning_visualization(self, model: Optional[MeshObject]) -> None:
        """Synchronize skinning weight visualization across all skinned meshes in scene."""
        if model is None:
            return
        is_heatmap_mode = (getattr(self, "render_mode", "") == "Skinning Heatmap")

        # Determine if a bone is currently selected
        sel = self.selected_object
        from ..geometry.bone import Bone

        def _traverse(node):
            if node is None:
                return
            sb = getattr(node, "_skin_binding", None)
            if sb is not None:
                curr_show = getattr(node, "_show_weights", False)
                if is_heatmap_mode:
                    bone_idx = None
                    if isinstance(sel, Bone):
                        bones = getattr(sb, "bones", [])
                        if sel in bones:
                            bone_idx = bones.index(sel)
                    curr_bone_idx = getattr(node, "_weight_bone_index", None)
                    if not curr_show or curr_bone_idx != bone_idx:
                        node._show_weights = True
                        node._weight_bone_index = bone_idx
                        node._cached_weight_face_colors = None
                        node.invalidate_cache()
                        self.mark_dirty(reload_geometry=True)
                else:
                    if curr_show and getattr(node, "_heatmap_mode_active", False):
                        node._show_weights = False
                        node._weight_bone_index = None
                        node._cached_weight_face_colors = None
                        node.invalidate_cache()
                        self.mark_dirty(reload_geometry=True)
                node._heatmap_mode_active = is_heatmap_mode

            for child in getattr(node, "children", []):
                _traverse(child)

        _traverse(model)

    def handle_flight_input(self, dt: float) -> None:
        """Poll keyboard for flying camera movement (active when holding right mouse button)."""
        try:
            if not dpg.is_mouse_button_down(1) or getattr(self, "_right_press_outside_viewport", False):
                if self.fly_mode and not self.is_dragging:
                    self.fly_mode = False
                    self.is_dirty = True
                return
        except Exception:
            return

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

    def _is_modal_or_dialog_blocking_viewport(self) -> bool:
        """Return True if a file dialog, modal window, or hovered floating popup is open over the viewport."""
        if not getattr(self, "_drawlist_ready", False):
            return False
        try:
            for known_tag in ("cad_file_dialog", "win_bridge_loading_popup"):
                if dpg.does_item_exist(known_tag) and dpg.is_item_shown(known_tag):
                    return True
            if not hasattr(dpg, "get_windows"):
                return False
            main_id = dpg.get_alias_id("main_window") if (hasattr(dpg, "get_alias_id") and dpg.does_item_exist("main_window")) else None
            windows = dpg.get_windows()
            if not isinstance(windows, (list, tuple)):
                return False
            for win in windows:
                if win == "main_window" or (main_id is not None and win == main_id):
                    continue
                try:
                    if not dpg.is_item_shown(win):
                        continue
                    info = dpg.get_item_info(win) or {}
                    wtype = str(info.get("type", ""))
                    if "FileDialog" in wtype:
                        return True
                    cfg = dpg.get_item_configuration(win) or {}
                    if cfg.get("modal") or cfg.get("popup"):
                        return True
                    if dpg.is_item_hovered(win):
                        return True
                except Exception:
                    continue
        except Exception:
            pass
        return False

    def handle_mouse_input(self) -> None:
        """Process mouse input each frame for smooth 60fps orbit, pan, and cursor object selection."""
        try:
            mouse_pos = dpg.get_mouse_pos(local=False)
            left_down = dpg.is_mouse_button_down(0)
            right_down = dpg.is_mouse_button_down(1)
            middle_down = dpg.is_mouse_button_down(2)
        except Exception:
            return
        if self._is_modal_or_dialog_blocking_viewport():
            self.is_dragging = False
            self.drag_button = -1
            self._click_start_pos = None
            self._middle_click_start_pos = None
            self._was_left_down = left_down
            self._was_right_down = right_down
            self._was_middle_down = middle_down
            self.last_mouse_pos = mouse_pos
            return
        any_down = left_down or right_down or middle_down

        was_left_down = bool(getattr(self, "_was_left_down", False))
        was_right_down = bool(getattr(self, "_was_right_down", False))
        was_middle_down = bool(getattr(self, "_was_middle_down", False))

        left_just_pressed = left_down and not was_left_down
        right_just_pressed = right_down and not was_right_down
        middle_just_pressed = middle_down and not was_middle_down

        # Get exact viewport container screen coordinates (live after panel resize)
        vx, vy, vw, vh = self._get_viewport_screen_rect()
        is_in_viewport = self._is_point_in_viewport(mouse_pos, (vx, vy, vw, vh))
        hud_mgr = getattr(self, "scene_hud_manager", None)
        if is_in_viewport and hud_mgr is not None and not self.is_dragging:
            try:
                if hud_mgr.is_point_over_interactive_hud(mouse_pos[0], mouse_pos[1], vx, vy):
                    is_in_viewport = False
            except Exception:
                pass

        # Click on foldable Hessian HUD legend header toggles expand/collapse
        h_rect = getattr(self, "_hessian_legend_header_rect", None)
        if left_just_pressed and is_in_viewport and h_rect is not None and not self.is_dragging:
            lx = mouse_pos[0] - vx
            ly = mouse_pos[1] - vy
            if h_rect[0] <= lx <= h_rect[2] and h_rect[1] <= ly <= h_rect[3]:
                self._hessian_legend_open = not bool(getattr(self, "_hessian_legend_open", True))
                self._was_left_down = True
                self.mark_dirty(False)
                return

        if right_just_pressed:
            self._right_press_outside_viewport = not is_in_viewport
        elif not right_down:
            self._right_press_outside_viewport = False

        # Check for Ctrl / Alt / Shift modifiers
        ctrl_down = False
        alt_down = False
        shift_down = False
        try:
            ctrl_down = dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)
            alt_down = dpg.is_key_down(dpg.mvKey_LAlt) or dpg.is_key_down(dpg.mvKey_RAlt)
            shift_down = bool(dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift))
        except Exception:
            pass

        if getattr(self, "is_ctrl_down", False) != ctrl_down:
            self.is_ctrl_down = ctrl_down
            self.is_dirty = True

        # ---------------- SCRATCHPAD ERASER MODE (Eraser Mode + Left Mouse, or Ctrl + Right Mouse) ----------------
        eraser_mode_on = bool(getattr(self.scratchpad, "eraser_mode", False))
        is_erasing_now = bool(getattr(self.scratchpad, "is_erasing", False))
        trigger_ctrl_right_erase = (ctrl_down and right_just_pressed and is_in_viewport and not self.is_dragging)
        trigger_mode_left_erase = (eraser_mode_on and left_just_pressed and not right_down and not middle_down and is_in_viewport and not self.is_dragging)
        if is_erasing_now or trigger_ctrl_right_erase or trigger_mode_left_erase:
            local_x = mouse_pos[0] - vx
            local_y = mouse_pos[1] - vy
            still_erasing = (left_down if eraser_mode_on else right_down) or (ctrl_down and right_down)
            if still_erasing:
                self.scratchpad.is_erasing = True
                self.scratchpad.eraser_cursor_pos = (local_x, local_y)
                removed = self.scratchpad.erase_at_screen_pos(
                    (local_x, local_y),
                    self.camera,
                    self.width,
                    self.height,
                    origin_x=0.0,
                    origin_y=0.0,
                )
                if removed is not None or self.last_mouse_pos != mouse_pos:
                    self.is_dirty = True
            else:
                self.scratchpad.is_erasing = False
                if not eraser_mode_on:
                    self.scratchpad.eraser_cursor_pos = None
                    self.scratchpad.hovered_stroke_id = None
                self._click_start_pos = None
                self._click_max_drag = 0.0
                self.is_dirty = True

            self._was_left_down = left_down
            self._was_right_down = right_down
            self._was_middle_down = middle_down
            self.last_mouse_pos = mouse_pos
            return

        # ---------------- SCRATCHPAD DRAWING MODE (Ctrl + Left Mouse) ----------------
        is_guide_pin_shortcut = (
            shift_down
            and getattr(self.selected_object, "object_type", "") == "GuidePin"
            and self.rig_guides is not None
        )
        if getattr(self.scratchpad, "is_drawing", False) or (
            not eraser_mode_on and ctrl_down and not is_guide_pin_shortcut and left_just_pressed and is_in_viewport and not self.is_dragging
        ):
            local_x = mouse_pos[0] - vx
            local_y = mouse_pos[1] - vy
            active_model = getattr(self, "_current_model", None) or self._cached_model_ref
            active_clip = self.clip_plane if getattr(self, "clip_plane_enabled", False) else None
            cap_data = self.get_section_cap_geometry(model=active_model, selected_object=self.selected_object) if (active_clip is not None and getattr(self, "cap_enabled", True)) else None
            cap_triangles = cap_data[:3] if cap_data is not None else None

            if left_down:
                if not self.scratchpad.is_drawing:
                    self.scratchpad.on_mouse_down(
                        (local_x, local_y),
                        self.camera,
                        self.width,
                        self.height,
                        origin_x=0.0,
                        origin_y=0.0,
                        model=active_model,
                        clip_plane=active_clip,
                        cap_triangles=cap_triangles,
                    )
                    self.is_dirty = True
                else:
                    if self.scratchpad.on_mouse_drag(
                        (local_x, local_y),
                        self.camera,
                        self.width,
                        self.height,
                        origin_x=0.0,
                        origin_y=0.0,
                        model=active_model,
                        clip_plane=active_clip,
                        cap_triangles=cap_triangles,
                    ):
                        self.is_dirty = True
            else:
                self.scratchpad.on_mouse_up()
                self.is_dirty = True
                self._click_start_pos = None
                self._click_max_drag = 0.0

            self._was_left_down = left_down
            self._was_right_down = right_down
            self._was_middle_down = middle_down
            self.last_mouse_pos = mouse_pos
            return

        # ---------------- GIZMO DRAGGING INTERACTION ----------------
        if hasattr(self, "gizmo") and self.gizmo.is_dragging:
            if left_down:
                local_pos = (mouse_pos[0] - vx, mouse_pos[1] - vy)
                feedback = self.gizmo.on_mouse_drag(
                    local_pos, self.selected_object, self.camera, self.width, self.height
                )
                if feedback:
                    self._gizmo_feedback_msg = str(feedback)
                # Live sync when dragging an Auto-Rig Guide Pin
                if (
                    self.selected_object is not None
                    and getattr(self.selected_object, "object_type", "") == "GuidePin"
                    and self.rig_guides is not None
                ):
                    pin_name = getattr(self.selected_object, "pin_name", None)
                    if pin_name:
                        self.rig_guides.set_pin(
                            pin_name,
                            self.selected_object.transform.position,
                            mirror=bool(getattr(self, "rig_mirror_x", False)),
                        )
                        self._sync_guide_pin_handles()
                # Live bilateral X-mirror when editing bones with rig_mirror_x enabled
                elif self.selected_object is not None and getattr(self, "rig_mirror_x", False):
                    from ..geometry.bone import Bone
                    if isinstance(self.selected_object, Bone):
                        self.selected_object.mirror_to_opposite(
                            axis=int(getattr(self, "rig_symmetry_axis", 0)),
                            center=float(getattr(self, "rig_symmetry_x", 0.0)),
                            recursive=False,
                        )
                # Invalidate parent caches if part of compound or procedural model
                if self.selected_object is not None:
                    p = getattr(self.selected_object, "_parent", None)
                    while p is not None:
                        p.invalidate_cache()
                        if hasattr(p, "construct_mesh"):
                            try:
                                p.construct_mesh()
                            except Exception:
                                pass
                        p = getattr(p, "_parent", None)
                self.refresh_selected_object_transform()
                self.update_selected_object_info(rebuild_props=False)
                self.mark_dirty(reload_geometry=True)
                self._was_left_down = left_down
                self._was_right_down = right_down
                self._was_middle_down = middle_down
                self.last_mouse_pos = mouse_pos
                return
            else:
                drag_mode = self.gizmo.mode.value if hasattr(self.gizmo, "mode") else "transform"
                self.gizmo.on_mouse_up()
                self.is_dragging = False
                self._was_left_down = False
                self._was_right_down = right_down
                self._was_middle_down = middle_down
                start_state = getattr(self, "_gizmo_drag_start_state", None)
                self._gizmo_drag_start_state = None
                if start_state is not None:
                    drag_target, before_tf, mirror_before = start_state
                    if drag_target is not None and hasattr(drag_target, "transform"):
                        after_tf = drag_target.transform.copy()
                        if after_tf != before_tf:
                            verb = {"translate": "Move", "rotate": "Rotate", "scale": "Scale"}.get(drag_mode, "Transform")
                            t_name = getattr(drag_target, "name", "Object")
                            if mirror_before is not None:
                                opp_bone, opp_before_tf = mirror_before
                                opp_after_tf = opp_bone.transform.copy()
                                def _undo_pair(t=drag_target, tf=before_tf, ob=opp_bone, otf=opp_before_tf):
                                    self._restore_object_transform(t, tf)
                                    self._restore_object_transform(ob, otf)
                                def _redo_pair(t=drag_target, tf=after_tf, ob=opp_bone, otf=opp_after_tf):
                                    self._restore_object_transform(t, tf)
                                    self._restore_object_transform(ob, otf)
                                self.undo_manager.record(f"{verb} {t_name} (Mirrored)", _undo_pair, _redo_pair)
                            else:
                                self.undo_manager.record(
                                    f"{verb} {t_name}",
                                    lambda tgt=drag_target, tf=before_tf: self._restore_object_transform(tgt, tf),
                                    lambda tgt=drag_target, tf=after_tf: self._restore_object_transform(tgt, tf),
                                )
                self.update_selected_object_info(rebuild_props=True)
                self.mark_dirty(reload_geometry=True)
                return

        # ---------------- GIZMO & BONE HOVER DETECTION ----------------
        if is_in_viewport and not self.is_dragging and not any_down:
            local_pos = (mouse_pos[0] - vx, mouse_pos[1] - vy)
            new_hover = None
            if (
                hasattr(self, "gizmo")
                and self.gizmo.enabled
                and self.gizmo.mode != GizmoMode.NONE
                and self.selected_object is not None
            ):
                new_hover = self.gizmo.hit_test(
                    local_pos, self.selected_object, self.camera, self.width, self.height
                )
                if new_hover != self.gizmo.hover_handle:
                    self.gizmo.hover_handle = new_hover
                    self.is_dirty = True

            # Hover feedback for clickable skeleton bones (when not hovering a gizmo handle)
            new_hovered_bone = None
            if new_hover is None and getattr(self, "show_skeleton_gizmos", True):
                active_model = getattr(self, "_current_model", None) or self._cached_model_ref
                bone_hits = self._pick_bones_at_screen(active_model, local_pos[0], local_pos[1])
                if bone_hits:
                    new_hovered_bone = bone_hits[0][1]
            if new_hovered_bone is not getattr(self, "hovered_bone", None):
                self.hovered_bone = new_hovered_bone
                self.is_dirty = True

            # Hover highlight & brush cursor for scratchpad eraser
            if eraser_mode_on or (ctrl_down and len(getattr(self.scratchpad, "strokes", [])) > 0):
                hit_s = self.scratchpad.hit_test_stroke(
                    local_pos, self.camera, self.width, self.height, origin_x=0.0, origin_y=0.0
                )
                new_hover_sid = hit_s.stroke_id if hit_s is not None else None
                new_cursor = local_pos if eraser_mode_on else None
                if (
                    new_hover_sid != getattr(self.scratchpad, "hovered_stroke_id", None)
                    or new_cursor != getattr(self.scratchpad, "eraser_cursor_pos", None)
                ):
                    self.scratchpad.hovered_stroke_id = new_hover_sid
                    self.scratchpad.eraser_cursor_pos = new_cursor
                    self.is_dirty = True
            elif (
                getattr(self.scratchpad, "hovered_stroke_id", None) is not None
                or getattr(self.scratchpad, "eraser_cursor_pos", None) is not None
            ):
                self.scratchpad.hovered_stroke_id = None
                self.scratchpad.eraser_cursor_pos = None
                self.is_dirty = True
        elif not is_in_viewport:
            if getattr(self, "hovered_bone", None) is not None:
                self.hovered_bone = None
                self.is_dirty = True
            if (
                getattr(self.scratchpad, "hovered_stroke_id", None) is not None
                or getattr(self.scratchpad, "eraser_cursor_pos", None) is not None
            ):
                self.scratchpad.hovered_stroke_id = None
                self.scratchpad.eraser_cursor_pos = None
                self.is_dirty = True

        # 0. Interactive 3D Scene HUD Handles (drag/rotate custom scene handles directly on the model)
        if hud_mgr is not None:
            local_pos_hud = (mouse_pos[0] - vx, mouse_pos[1] - vy)
            if hud_mgr.is_dragging_handle:
                if left_down:
                    if hud_mgr.on_mouse_drag(local_pos_hud, self.camera, self.width, self.height):
                        self.is_dirty = True
                else:
                    hud_mgr.on_mouse_up()
                    self.is_dirty = True
                self._was_left_down = left_down
                self._was_right_down = right_down
                self._was_middle_down = middle_down
                self.last_mouse_pos = mouse_pos
                return
            if not any_down and is_in_viewport:
                if hud_mgr.on_mouse_hover(local_pos_hud):
                    self.is_dirty = True
            elif not is_in_viewport:
                if hud_mgr.on_mouse_hover(None):
                    self.is_dirty = True

        # 1. Left Mouse Down - Record click origin
        if left_just_pressed:
            if is_in_viewport:
                if hud_mgr is not None and not alt_down:
                    local_pos_hud = (mouse_pos[0] - vx, mouse_pos[1] - vy)
                    if hud_mgr.on_mouse_down(local_pos_hud, self.camera, self.width, self.height):
                        self._was_left_down = True
                        self._was_right_down = right_down
                        self._was_middle_down = middle_down
                        self.last_mouse_pos = mouse_pos
                        self.is_dirty = True
                        return
                self._click_start_pos = mouse_pos
                self._click_max_drag = 0.0
                self._left_click_alt = bool(alt_down)
                shift_down = bool(
                    dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
                )
                self._left_click_shift = shift_down
                self._left_click_ctrl = bool(ctrl_down)

                # Check if clicking directly on a gizmo handle (skip if Alt/Shift-clicking or in pivot/pin tool modes)
                if (
                    not alt_down
                    and not (shift_down and getattr(self.selected_object, "object_type", "") == "GuidePin")
                    and getattr(self, "tool_mode", "") not in ("pivot", "place_pin", "add_child_pin", "add_parent_pin")
                    and hasattr(self, "gizmo")
                    and self.gizmo.enabled
                    and self.gizmo.mode != GizmoMode.NONE
                    and self.selected_object is not None
                ):
                    local_pos = (mouse_pos[0] - vx, mouse_pos[1] - vy)
                    if self.gizmo.on_mouse_down(
                        local_pos, self.selected_object, self.camera, self.width, self.height
                    ):
                        if hasattr(self.selected_object, "transform"):
                            mirror_snap = None
                            if getattr(self, "rig_mirror_x", False):
                                from ..geometry.bone import Bone
                                if isinstance(self.selected_object, Bone):
                                    opp = self.selected_object.find_mirror_bone()
                                    if opp is not None:
                                        mirror_snap = (opp, opp.transform.copy())
                            self._gizmo_drag_start_state = (self.selected_object, self.selected_object.transform.copy(), mirror_snap)
                        else:
                            self._gizmo_drag_start_state = None
                        self.is_dragging = True
                        self.drag_button = 0
                        self._was_left_down = True
                        self._was_right_down = right_down
                        self._was_middle_down = middle_down
                        self.last_mouse_pos = mouse_pos
                        self.is_dirty = True
                        return

            self._was_left_down = True

        # 1b. Middle Mouse Down - Record click origin (stationary middle-click sets orbit pivot)
        if middle_just_pressed:
            if is_in_viewport:
                self._middle_click_start_pos = mouse_pos
                self._middle_click_max_drag = 0.0
            self._was_middle_down = True

        # 2. Track drag distance while mouse is held down
        if any_down:
            if self._click_start_pos is not None:
                d_dist = math.hypot(mouse_pos[0] - self._click_start_pos[0], mouse_pos[1] - self._click_start_pos[1])
                self._click_max_drag = max(self._click_max_drag, d_dist)
            if self._middle_click_start_pos is not None and middle_down:
                md_dist = math.hypot(mouse_pos[0] - self._middle_click_start_pos[0], mouse_pos[1] - self._middle_click_start_pos[1])
                self._middle_click_max_drag = max(self._middle_click_max_drag, md_dist)

            if not self.is_dragging:
                # Only initiate drag if the mouse button press originated inside the viewport
                if is_in_viewport and (left_just_pressed or right_just_pressed or middle_just_pressed):
                    self.is_dragging = True
                    self.drag_button = 0 if left_just_pressed else (1 if right_just_pressed else 2)
                    self.last_mouse_pos = mouse_pos
            else:
                # Continue active drag
                if self.last_mouse_pos is not None:
                    dx = mouse_pos[0] - self.last_mouse_pos[0]
                    dy = mouse_pos[1] - self.last_mouse_pos[1]
                    if dx != 0 or dy != 0:
                        self.is_dirty = True
                        if self.drag_button == 0 or (left_down and not (right_down or middle_down)):
                            if self.fly_mode:
                                self.fly_mode = False
                            self.sync_camera_target_to_selection()
                            mult_x = -1.0 if self.invert_x else 1.0
                            mult_y = 1.0 if self.invert_y else -1.0
                            self.camera.orbit(dx * mult_x, dy * mult_y)
                        elif self.drag_button == 1 or right_down:
                            look_mult_x = 1.0 if self.invert_x else -1.0
                            look_mult_y = 1.0 if self.invert_y else -1.0
                            self.camera.look(dx * look_mult_x, dy * look_mult_y)
                            self.fly_mode = True
                        elif self.drag_button == 2 or middle_down:
                            self.camera.pan(dx, dy, self.height)
                self.last_mouse_pos = mouse_pos
            self._was_left_down = left_down
            self._was_right_down = right_down
            self._was_middle_down = middle_down
        else:
            self._was_right_down = False
            # 3. Mouse Released - Check if it was a stationary click (< 5px drag)
            if self._was_middle_down:
                self._was_middle_down = False
                if self._middle_click_start_pos is not None and self._middle_click_max_drag < 5.0 and is_in_viewport:
                    local_mx = self._middle_click_start_pos[0] - vx
                    local_my = self._middle_click_start_pos[1] - vy
                    self.pick_orbit_pivot_at_screen(local_mx, local_my)
                self._middle_click_start_pos = None
                self._middle_click_max_drag = 0.0

            if self._was_left_down:
                self._was_left_down = False
                was_alt_click = bool(getattr(self, "_left_click_alt", False))
                was_shift_click = bool(getattr(self, "_left_click_shift", False))
                was_ctrl_click = bool(getattr(self, "_left_click_ctrl", False))
                self._left_click_alt = False
                self._left_click_shift = False
                self._left_click_ctrl = False
                if self._click_start_pos is not None and self._click_max_drag < 5.0 and is_in_viewport:
                    local_x = self._click_start_pos[0] - vx
                    local_y = self._click_start_pos[1] - vy

                    is_pin_sel = (
                        getattr(self.selected_object, "object_type", "") == "GuidePin"
                        and self.rig_guides is not None
                    )
                    cur_mode = getattr(self, "tool_mode", "")

                    if was_shift_click and was_ctrl_click and is_pin_sel:
                        self.add_guide_pin_at_surface_midpoint(local_x, local_y, relation="child")
                    elif was_shift_click and was_alt_click and is_pin_sel:
                        self.add_guide_pin_at_surface_midpoint(local_x, local_y, relation="parent")
                    elif was_alt_click or cur_mode == "pivot":
                        self.pick_orbit_pivot_at_screen(local_x, local_y)
                        if cur_mode == "pivot":
                            prev_mode = getattr(self, "_prev_tool_mode_before_pivot", "translate")
                            self.set_tool_mode(prev_mode)
                    elif was_shift_click and is_pin_sel:
                        self.place_selected_pin_at_surface_midpoint(local_x, local_y)
                    elif cur_mode in ("place_pin", "add_child_pin", "add_parent_pin") and self.rig_guides is not None:
                        # In Pin tool modes: clicking another pin switches selection; clicking mesh acts on selected pin!
                        pin_hits = self._pick_guide_pins_at_screen(local_x, local_y)
                        if pin_hits:
                            self.pick_at_screen(local_x, local_y)
                        elif is_pin_sel:
                            if cur_mode == "add_child_pin":
                                self.add_guide_pin_at_surface_midpoint(local_x, local_y, relation="child")
                            elif cur_mode == "add_parent_pin":
                                self.add_guide_pin_at_surface_midpoint(local_x, local_y, relation="parent")
                            else:
                                self.place_selected_pin_at_surface_midpoint(local_x, local_y)
                        else:
                            self.pick_at_screen(local_x, local_y)
                    elif hasattr(self, "measure_tool") and self.measure_tool.active:
                        active_model = getattr(self, "_current_model", None) or self._cached_model_ref
                        active_clip = self.clip_plane if getattr(self, "clip_plane_enabled", False) else None
                        cap_data = self.get_section_cap_geometry(model=active_model, selected_object=self.selected_object) if (active_clip is not None and getattr(self, "cap_enabled", True)) else None
                        cap_triangles = cap_data[:3] if cap_data is not None else None
                        cap_verts = cap_data[3] if cap_data is not None else None
                        prev_meas_count = len(self.measure_tool.measurements)
                        if self.measure_tool.on_click(
                            (local_x, local_y),
                            self.camera,
                            self.width,
                            self.height,
                            model=active_model,
                            clip_plane=active_clip,
                            cap_triangles=cap_triangles,
                            cap_vertices=cap_verts,
                        ):
                            if len(self.measure_tool.measurements) > prev_meas_count:
                                added_m = self.measure_tool.measurements[-1]
                                def _undo_meas(m=added_m) -> None:
                                    if m in self.measure_tool.measurements:
                                        self.measure_tool.measurements.remove(m)
                                    self.mark_dirty(False)
                                def _redo_meas(m=added_m) -> None:
                                    if m not in self.measure_tool.measurements:
                                        self.measure_tool.measurements.append(m)
                                    self.mark_dirty(False)
                                self.undo_manager.record("Add Measurement", _undo_meas, _redo_meas)
                            self.is_dirty = True
                    else:
                        # Cursor click on 3D viewport! Perform object picking!
                        self.pick_at_screen(local_x, local_y)

                self._click_start_pos = None
                self._click_max_drag = 0.0

            if self.fly_mode and not right_down:
                self.fly_mode = False
                self.is_dirty = True
            self.is_dragging = False
            self.drag_button = -1
            self.last_mouse_pos = mouse_pos


    def _get_viewport_screen_rect(self) -> Tuple[float, float, float, float]:
        """Return live screen-space ``(x, y, width, height)`` of ``viewport_container``."""
        vx, vy = 380.0, 0.0
        vw, vh = float(self.width), float(self.height)
        dpg_ready = bool(getattr(self, "_dpg_context_ready", False))
        pos_mocked = dpg is not None and hasattr(getattr(dpg, "get_item_pos", None), "return_value")
        if dpg is not None and (dpg_ready or pos_mocked) and dpg.does_item_exist("viewport_container"):
            if dpg_ready:
                try:
                    rmin = dpg.get_item_rect_min("viewport_container")
                    rmax = dpg.get_item_rect_max("viewport_container")
                    if rmin and rmax and len(rmin) >= 2 and len(rmax) >= 2:
                        rw = float(rmax[0]) - float(rmin[0])
                        rh = float(rmax[1]) - float(rmin[1])
                        if rw > 10.0 and rh > 10.0:
                            return float(rmin[0]), float(rmin[1]), rw, rh
                except Exception:
                    pass
            try:
                pos = dpg.get_item_pos("viewport_container")
                if pos and len(pos) >= 2:
                    vx, vy = float(pos[0]), float(pos[1])
                size = dpg.get_item_rect_size("viewport_container")
                if size and len(size) >= 2 and size[0] > 10 and size[1] > 10:
                    vw, vh = float(size[0]), float(size[1])
            except Exception:
                pass
        return vx, vy, vw, vh

    def _is_point_in_viewport(
        self,
        mouse_pos: Sequence[float],
        rect: Optional[Tuple[float, float, float, float]] = None,
    ) -> bool:
        """Return True iff ``mouse_pos`` is inside the 3D viewport and NOT over the properties panel or splitter."""
        if getattr(self, "_splitter_resizing", False):
            return False
        if getattr(self, "_dpg_context_ready", False) and dpg is not None:
            try:
                if dpg.does_item_exist("properties_panel_splitter") and dpg.is_item_hovered("properties_panel_splitter"):
                    return False
                if dpg.does_item_exist("properties_panel") and dpg.is_item_hovered("properties_panel"):
                    return False
            except Exception:
                pass
        vx, vy, vw, vh = rect if rect is not None else self._get_viewport_screen_rect()
        return (vx <= float(mouse_pos[0]) <= vx + vw) and (vy <= float(mouse_pos[1]) <= vy + vh)

    def on_mouse_wheel(self, delta: float) -> None:
        """Handle mouse wheel zoom when viewport region is hovered."""
        if self._is_modal_or_dialog_blocking_viewport():
            return
        mouse_pos = dpg.get_mouse_pos(local=False)
        rect = self._get_viewport_screen_rect()
        if not self._is_point_in_viewport(mouse_pos, rect):
            return
        hud_mgr = getattr(self, "scene_hud_manager", None)
        if hud_mgr is not None:
            try:
                if hud_mgr.is_point_over_interactive_hud(mouse_pos[0], mouse_pos[1], rect[0], rect[1]):
                    return
            except Exception:
                pass
        if delta != 0:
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
        self._drawlist_ready = True

    def get_last_frame_rgba(self) -> Optional[np.ndarray]:
        """Return a copy of the most recently rendered viewport RGBA uint8 frame (H, W, 4), if available."""
        frame = self._last_frame_rgba
        if frame is None:
            return None
        return frame.copy()

    def cleanup(self) -> None:
        """Clean up OpenGL and GLFW resources."""
        if self.gl_renderer is not None:
            self.gl_renderer.cleanup()
            self.gl_renderer = None
