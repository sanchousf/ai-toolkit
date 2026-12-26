"""
Interactive 3D Transform Gizmo (Manipulators) Subsystem.
Provides direct viewport translation arrows (X/Y/Z), plane sliders (XY/XZ/YZ),
rotation rings (pitch/yaw/roll), and scale handles with mouse hit-testing,
raycasting constraints, grid snapping, and DearPyGui rendering.
"""

from __future__ import annotations
import math
from enum import Enum
from typing import Optional, Tuple, Dict, Any, List, Union
import numpy as np
import dearpygui.dearpygui as dpg

from .camera import FlyingCamera
from ..geometry.object import MeshObject
from ..geometry.transform import quat_to_matrix, euler_to_matrix, axis_angle_to_matrix
from ..geometry.vector import vec3_to_pos4, pos4_to_vec3
from ..common.constants import GEOMETRIC_TOLERANCE


class GizmoMode(str, Enum):
    """Active interactive manipulator tool mode."""
    TRANSLATE = "translate"
    ROTATE = "rotate"
    SCALE = "scale"
    NONE = "none"

    @classmethod
    def from_str(cls, val: str) -> GizmoMode:
        v = str(val).lower().strip()
        if v in ("t", "translate", "translation", "move", "pos"):
            return cls.TRANSLATE
        elif v in ("r", "rotate", "rotation", "rot"):
            return cls.ROTATE
        elif v in ("s", "scale", "rescaling", "size"):
            return cls.SCALE
        return cls.NONE


class GizmoSpace(str, Enum):
    """Coordinate frame for gizmo orientation."""
    WORLD = "world"
    LOCAL = "local"


class TransformGizmo:
    """
    3D Viewport Transform Manipulator.
    Attaches to the active/selected MeshObject and provides interactive 3D handles
    for Translation (W), Rotation (E), and Scale (R).
    """

    def __init__(
        self,
        mode: Union[GizmoMode, str] = GizmoMode.TRANSLATE,
        space: Union[GizmoSpace, str] = GizmoSpace.WORLD,
        size_px: float = 85.0,
    ):
        self.mode: GizmoMode = GizmoMode.from_str(str(mode)) if not isinstance(mode, GizmoMode) else mode
        self.space: GizmoSpace = GizmoSpace(space) if not isinstance(space, GizmoSpace) else space
        self.size_px: float = float(size_px)
        self.enabled: bool = True

        # State tracking
        self.hover_handle: Optional[str] = None
        self.active_handle: Optional[str] = None
        self.is_dragging: bool = False

        # Drag start snapshot
        self.drag_start_screen: Optional[Tuple[float, float]] = None
        self.initial_obj_pos: Optional[np.ndarray] = None
        self.initial_obj_rot: Optional[np.ndarray] = None
        self.initial_obj_scale: Optional[np.ndarray] = None
        self.initial_axes: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.initial_view_plane_normal: Optional[np.ndarray] = None
        self.initial_screen_axes: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.initial_hit_point: Optional[np.ndarray] = None
        self.initial_angle: float = 0.0

        # Snapping configuration
        self.snap_enabled: bool = False
        self.snap_step_translate: float = 5.0    # mm
        self.snap_step_rotate: float = 15.0      # degrees
        self.snap_step_scale: float = 0.1        # factor

        # Color palette (RGBA)
        self.color_x = (235, 65, 65, 255)       # Red
        self.color_y = (65, 215, 80, 255)       # Green
        self.color_z = (50, 140, 255, 255)      # Blue
        self.color_center = (240, 240, 240, 230)# White/Grey
        self.color_hover = (255, 235, 60, 255)  # Bright Yellow
        self.color_active = (255, 255, 255, 255)# Pure White

    @property
    def snap_step_rotate_deg(self) -> float:
        """Alias for snap_step_rotate in degrees."""
        return self.snap_step_rotate

    @snap_step_rotate_deg.setter
    def snap_step_rotate_deg(self, val: float) -> None:
        self.snap_step_rotate = float(val)

    def get_target_world_position(self, target: Optional[MeshObject]) -> np.ndarray:
        """Get the pivot / center position of target in world coordinates."""
        if target is None:
            return np.zeros(3, dtype=np.float32)
        if hasattr(target, "head_world_position"):
            return np.asarray(target.head_world_position, dtype=np.float32).copy()
        if getattr(target, "_skin_binding", None) is not None:
            try:
                c = target.centroid
                if c is not None and len(c) == 3:
                    return np.asarray(c, dtype=np.float32).copy()
            except Exception:
                pass
        if hasattr(target, "world_position"):
            return np.asarray(target.world_position, dtype=np.float32).copy()
        if hasattr(target, "world_transform_matrix"):
            return np.asarray(target.world_transform_matrix[:3, 3], dtype=np.float32).copy()
        return np.asarray(target.position, dtype=np.float32).copy()

    def _apply_world_position(self, target: MeshObject, new_world_pos: np.ndarray) -> None:
        """Convert new world position to target's local coordinate frame."""
        parent = getattr(target, "_parent", None)
        if parent is not None and hasattr(parent, "world_transform_matrix"):
            parent_mat = parent.world_transform_matrix
            try:
                inv_parent_mat = np.linalg.inv(parent_mat)
                local_pos_4 = inv_parent_mat @ vec3_to_pos4(new_world_pos)
                target.position = pos4_to_vec3(local_pos_4)
                return
            except np.linalg.LinAlgError:
                pass
        target.position = new_world_pos.astype(np.float32)

    def get_axes(self, target: Optional[MeshObject] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the 3 unit axis vectors (X, Y, Z) in world space based on active GizmoSpace.
        """
        if self.space == GizmoSpace.LOCAL and target is not None:
            # Derive orientation matrix from object world orientation
            if hasattr(target, "world_transform_matrix"):
                R = target.world_transform_matrix[:3, :3]
            else:
                R = target.transform_matrix[:3, :3]
            # Normalize column vectors
            ux = R[:, 0] / max(1e-6, float(np.linalg.norm(R[:, 0])))
            uy = R[:, 1] / max(1e-6, float(np.linalg.norm(R[:, 1])))
            uz = R[:, 2] / max(1e-6, float(np.linalg.norm(R[:, 2])))
            return ux.astype(np.float32), uy.astype(np.float32), uz.astype(np.float32)
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )

    def compute_world_scale(
        self,
        center: np.ndarray,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> float:
        """
        Compute the world-space length needed for the gizmo handles to appear
        at a constant screen pixel size regardless of camera zoom distance.
        """
        pts = np.vstack([center, center + camera.right])
        screen_pts, _, valid = camera.project_points(
            pts, view_width, view_height, origin_x, origin_y
        )
        if len(screen_pts) == 2 and valid[0] and valid[1]:
            px_per_unit = float(np.linalg.norm(screen_pts[1] - screen_pts[0]))
            if px_per_unit > 1e-4:
                return float(self.size_px / px_per_unit)
        # Fallback based on eye distance
        dist = float(np.linalg.norm(center - camera.eye))
        fov_rad = math.radians(camera.fov_degrees)
        return float(max(5.0, dist * math.tan(fov_rad / 2.0) * (self.size_px / max(1.0, view_height * 0.5))))

    def hit_test(
        self,
        screen_pos: Tuple[float, float],
        target: MeshObject,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        threshold_px: float = 12.0,
    ) -> Optional[str]:
        """
        Determine if screen_pos is hovering over any gizmo handle.
        Returns handle name or None.
        """
        if not self.enabled or self.mode == GizmoMode.NONE or target is None:
            return None

        center = self.get_target_world_position(target)
        world_len = self.compute_world_scale(center, camera, view_width, view_height, origin_x, origin_y)
        ux, uy, uz = self.get_axes(target)

        px, py = screen_pos
        closest_handle = None
        min_dist = float("inf")

        def dist_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
            ab = b - a
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-6:
                return float(np.linalg.norm(p - a))
            t = np.clip(np.dot(p - a, ab) / ab_len_sq, 0.0, 1.0)
            proj = a + t * ab
            return float(np.linalg.norm(p - proj))

        if self.mode == GizmoMode.TRANSLATE:
            # 0. Origin center handle (free drag parallel to camera's view plane)
            sc_c, _, val_c = camera.project_points(np.array([center]), view_width, view_height, origin_x, origin_y)
            if len(val_c) > 0 and bool(val_c[0]):
                d_center = float(np.linalg.norm(np.array([px, py]) - sc_c[0]))
                if d_center <= threshold_px * 1.1:
                    return "center"

            # 1. Plane Quads (XY, XZ, YZ)
            plane_dist = world_len * 0.35
            for handle, (ax1, ax2) in [
                ("xy", (ux, uy)),
                ("xz", (ux, uz)),
                ("yz", (uy, uz)),
            ]:
                poly_3d = np.array([
                    center + ax1 * (plane_dist * 0.2) + ax2 * (plane_dist * 0.2),
                    center + ax1 * plane_dist + ax2 * (plane_dist * 0.2),
                    center + ax1 * plane_dist + ax2 * plane_dist,
                    center + ax1 * (plane_dist * 0.2) + ax2 * plane_dist,
                ], dtype=np.float32)
                sc_poly, _, val = camera.project_points(poly_3d, view_width, view_height, origin_x, origin_y)
                if np.all(val):
                    c_pt = np.mean(sc_poly, axis=0)
                    d = float(np.linalg.norm(np.array([px, py]) - c_pt))
                    if d < min_dist and d <= threshold_px * 1.5:
                        min_dist = d
                        closest_handle = handle

            # 2. Axis Arrows (X, Y, Z)
            for handle, ax in [("x", ux), ("y", uy), ("z", uz)]:
                p_end = center + ax * world_len
                sc, _, val = camera.project_points(np.vstack([center, p_end]), view_width, view_height, origin_x, origin_y)
                if np.all(val):
                    d = dist_to_segment(np.array([px, py]), sc[0], sc[1])
                    if d < min_dist and d <= threshold_px:
                        min_dist = d
                        closest_handle = handle

        elif self.mode == GizmoMode.ROTATE:
            # 0. Origin center handle (free screen-relative trackball rotation)
            sc_c, _, val_c = camera.project_points(np.array([center]), view_width, view_height, origin_x, origin_y)
            if len(val_c) > 0 and bool(val_c[0]):
                d_center = float(np.linalg.norm(np.array([px, py]) - sc_c[0]))
                if d_center <= threshold_px * 1.15:
                    return "rot_screen"

            # 3. Rotation Rings (yaw Z, pitch Y, roll X)
            ring_r = world_len * 0.85
            num_segs = 32
            for handle, (ax1, ax2) in [
                ("rot_z", (ux, uy)),
                ("rot_y", (uz, ux)),
                ("rot_x", (uy, uz)),
            ]:
                angles = np.linspace(0, 2 * math.pi, num_segs, endpoint=True)
                ring_3d = np.array([
                    center + (ax1 * math.cos(a) + ax2 * math.sin(a)) * ring_r
                    for a in angles
                ], dtype=np.float32)
                sc_ring, _, val = camera.project_points(ring_3d, view_width, view_height, origin_x, origin_y)
                if np.any(val):
                    for i in range(len(sc_ring) - 1):
                        if val[i] and val[i + 1]:
                            d = dist_to_segment(np.array([px, py]), sc_ring[i], sc_ring[i + 1])
                            if d < min_dist and d <= threshold_px:
                                min_dist = d
                                closest_handle = handle

        elif self.mode == GizmoMode.SCALE:
            # 4. Central uniform scale box
            sc_c, _, val = camera.project_points(np.array([center]), view_width, view_height, origin_x, origin_y)
            if val[0]:
                d = float(np.linalg.norm(np.array([px, py]) - sc_c[0]))
                if d <= threshold_px * 1.2:
                    return "scale_uniform"

            # 5. Axis Scale handles
            for handle, ax in [("scale_x", ux), ("scale_y", uy), ("scale_z", uz)]:
                p_end = center + ax * world_len
                sc, _, val = camera.project_points(np.vstack([center, p_end]), view_width, view_height, origin_x, origin_y)
                if np.all(val):
                    d_cube = float(np.linalg.norm(np.array([px, py]) - sc[1]))
                    d_seg = dist_to_segment(np.array([px, py]), sc[0], sc[1])
                    d = min(d_cube, d_seg)
                    if d < min_dist and d <= threshold_px * 1.2:
                        min_dist = d
                        closest_handle = handle

        return closest_handle

    def on_mouse_down(
        self,
        screen_pos: Tuple[float, float],
        target: MeshObject,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> bool:
        """
        Handle mouse click on gizmo. Returns True if a gizmo handle was grabbed.
        """
        handle = self.hit_test(screen_pos, target, camera, view_width, view_height, origin_x, origin_y)
        if handle is None:
            self.active_handle = None
            self.is_dragging = False
            return False

        self.active_handle = handle
        self.is_dragging = True
        self.drag_start_screen = screen_pos
        self.initial_obj_pos = target.position.copy().astype(np.float32)
        self.initial_world_pos = self.get_target_world_position(target)
        self.initial_obj_rot = target.rotation.copy().astype(np.float32)
        self.initial_obj_scale = target.scale.copy().astype(np.float32)

        ray_orig, ray_dir = camera.screen_point_to_ray(
            screen_pos[0], screen_pos[1], view_width, view_height, origin_x, origin_y
        )
        center = self.initial_world_pos
        ux, uy, uz = self.get_axes(target)
        self.initial_axes = (ux.copy(), uy.copy(), uz.copy())

        # Record initial hit anchor
        if handle == "center":
            cam_fwd = np.asarray(camera.forward, dtype=np.float32)
            fwd_norm = float(np.linalg.norm(cam_fwd))
            cam_fwd = (cam_fwd / fwd_norm) if fwd_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            self.initial_view_plane_normal = cam_fwd
            hit_c = self._ray_plane_intersection(ray_orig, ray_dir, center, cam_fwd)
            self.initial_hit_point = hit_c if hit_c is not None else center.copy()
        elif handle in ("x", "y", "z"):
            axis = ux if handle == "x" else (uy if handle == "y" else uz)
            self.initial_hit_point = self._closest_point_on_axis(ray_orig, ray_dir, center, axis)
        elif handle in ("xy", "xz", "yz"):
            normal = uz if handle == "xy" else (uy if handle == "xz" else ux)
            self.initial_hit_point = self._ray_plane_intersection(ray_orig, ray_dir, center, normal)
        elif handle == "rot_screen":
            cam_r = np.asarray(camera.right, dtype=np.float32)
            cam_u = np.asarray(camera.up, dtype=np.float32)
            r_norm = float(np.linalg.norm(cam_r))
            u_norm = float(np.linalg.norm(cam_u))
            cam_r = (cam_r / r_norm) if r_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            cam_u = (cam_u / u_norm) if u_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            self.initial_screen_axes = (cam_r, cam_u)
        elif handle in ("rot_x", "rot_y", "rot_z"):
            normal = ux if handle == "rot_x" else (uy if handle == "rot_y" else uz)
            hit = self._ray_plane_intersection(ray_orig, ray_dir, center, normal)
            if hit is not None:
                ax1, ax2 = (uy, uz) if handle == "rot_x" else ((uz, ux) if handle == "rot_y" else (ux, uy))
                rel = hit - center
                self.initial_angle = math.atan2(float(np.dot(rel, ax2)), float(np.dot(rel, ax1)))
        elif handle in ("scale_x", "scale_y", "scale_z"):
            axis = ux if handle == "scale_x" else (uy if handle == "scale_y" else uz)
            hit_pt = self._closest_point_on_axis(ray_orig, ray_dir, center, axis)
            world_len = self.compute_world_scale(center, camera, view_width, view_height, origin_x, origin_y)
            if hit_pt is not None:
                proj = float(np.dot(hit_pt - center, axis))
                if proj < 0.2 * world_len:
                    hit_pt = center + axis * world_len
            else:
                hit_pt = center + axis * world_len
            self.initial_hit_point = hit_pt

        return True

    def on_mouse_drag(
        self,
        screen_pos: Tuple[float, float],
        target: MeshObject,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Handle mouse dragging on active handle. Mutates target object transforms in real time.
        Returns dictionary with delta feedback or None.
        """
        if not self.is_dragging or self.active_handle is None or target is None:
            return None

        ray_orig, ray_dir = camera.screen_point_to_ray(
            screen_pos[0], screen_pos[1], view_width, view_height, origin_x, origin_y
        )
        center = getattr(self, "initial_world_pos", None)
        if center is None:
            center = self.get_target_world_position(target)
            self.initial_world_pos = center.copy()
        if self.initial_axes is not None:
            ux, uy, uz = self.initial_axes
        else:
            ux, uy, uz = self.get_axes(target)
        handle = self.active_handle

        feedback: Dict[str, Any] = {"handle": handle, "mode": self.mode.value}

        # ---------------- 1. TRANSLATION ----------------
        if self.mode == GizmoMode.TRANSLATE:
            if handle == "center":
                normal = self.initial_view_plane_normal
                if normal is None:
                    cam_fwd = np.asarray(camera.forward, dtype=np.float32)
                    fwd_norm = float(np.linalg.norm(cam_fwd))
                    normal = (cam_fwd / fwd_norm) if fwd_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    self.initial_view_plane_normal = normal
                curr_pt = self._ray_plane_intersection(ray_orig, ray_dir, center, normal)
                if curr_pt is not None and self.initial_hit_point is not None:
                    delta_vec = curr_pt - self.initial_hit_point
                    if self.snap_enabled and self.snap_step_translate > 0:
                        step = float(self.snap_step_translate)
                        cam_r = np.asarray(camera.right, dtype=np.float32)
                        cam_u = np.asarray(camera.up, dtype=np.float32)
                        dr = round(float(np.dot(delta_vec, cam_r)) / step) * step
                        du = round(float(np.dot(delta_vec, cam_u)) / step) * step
                        delta_vec = cam_r * dr + cam_u * du
                    new_world_pos = self.initial_world_pos + delta_vec
                    self._apply_world_position(target, new_world_pos)
                    feedback.update({"delta": delta_vec.tolist(), "position": [float(x) for x in target.position]})

            elif handle in ("x", "y", "z"):
                axis = ux if handle == "x" else (uy if handle == "y" else uz)
                curr_pt = self._closest_point_on_axis(ray_orig, ray_dir, center, axis)
                if curr_pt is not None and self.initial_hit_point is not None:
                    delta_scalar = float(np.dot(curr_pt - self.initial_hit_point, axis))
                    if self.snap_enabled and self.snap_step_translate > 0:
                        delta_scalar = round(delta_scalar / self.snap_step_translate) * self.snap_step_translate
                    new_world_pos = self.initial_world_pos + axis * delta_scalar
                    self._apply_world_position(target, new_world_pos)
                    feedback.update({"delta": delta_scalar, "position": [float(x) for x in target.position]})

            elif handle in ("xy", "xz", "yz"):
                normal = uz if handle == "xy" else (uy if handle == "xz" else ux)
                curr_pt = self._ray_plane_intersection(ray_orig, ray_dir, center, normal)
                if curr_pt is not None and self.initial_hit_point is not None:
                    delta_vec = curr_pt - self.initial_hit_point
                    if self.snap_enabled and self.snap_step_translate > 0:
                        delta_vec = np.round(delta_vec / self.snap_step_translate) * self.snap_step_translate
                    new_world_pos = self.initial_world_pos + delta_vec
                    self._apply_world_position(target, new_world_pos)
                    feedback.update({"delta": delta_vec.tolist(), "position": [float(x) for x in target.position]})

        # ---------------- 2. ROTATION ----------------
        elif self.mode == GizmoMode.ROTATE:
            if handle == "rot_screen" and self.drag_start_screen is not None:
                if self.initial_screen_axes is not None:
                    cam_r, cam_u = self.initial_screen_axes
                else:
                    cam_r = np.asarray(camera.right, dtype=np.float32)
                    cam_u = np.asarray(camera.up, dtype=np.float32)
                dx = float(screen_pos[0] - self.drag_start_screen[0])
                dy = float(screen_pos[1] - self.drag_start_screen[1])
                deg_per_px = 0.6
                angle_y = dx * deg_per_px
                angle_x = dy * deg_per_px
                if self.snap_enabled and self.snap_step_rotate > 0:
                    angle_x = round(angle_x / self.snap_step_rotate) * self.snap_step_rotate
                    angle_y = round(angle_y / self.snap_step_rotate) * self.snap_step_rotate
                rot_delta = axis_angle_to_matrix(cam_r, angle_x) @ axis_angle_to_matrix(cam_u, angle_y)
                self._apply_world_rotation_delta(target, rot_delta)
                feedback.update({
                    "delta_deg": [float(angle_x), float(angle_y)],
                    "rotation": [float(r) for r in target.rotation_euler],
                })
            elif handle in ("rot_x", "rot_y", "rot_z"):
                normal = ux if handle == "rot_x" else (uy if handle == "rot_y" else uz)
                curr_pt = self._ray_plane_intersection(ray_orig, ray_dir, center, normal)
                d_angle_deg: Optional[float] = None
                if curr_pt is not None:
                    ax1, ax2 = (uy, uz) if handle == "rot_x" else ((uz, ux) if handle == "rot_y" else (ux, uy))
                    rel = curr_pt - center
                    curr_angle = math.atan2(float(np.dot(rel, ax2)), float(np.dot(rel, ax1)))
                    d_angle_deg = math.degrees(curr_angle - self.initial_angle)
                elif self.drag_start_screen is not None:
                    # Edge-on ring fallback: map horizontal + vertical screen drag to degrees
                    dx = float(screen_pos[0] - self.drag_start_screen[0])
                    dy = float(self.drag_start_screen[1] - screen_pos[1])
                    d_angle_deg = (dx + dy) * 0.5

                if d_angle_deg is not None:
                    if self.snap_enabled and self.snap_step_rotate > 0:
                        d_angle_deg = round(d_angle_deg / self.snap_step_rotate) * self.snap_step_rotate

                    rot_delta = axis_angle_to_matrix(normal, d_angle_deg)
                    self._apply_world_rotation_delta(target, rot_delta)
                    feedback.update({
                        "delta_deg": float(d_angle_deg),
                        "rotation": [float(r) for r in target.rotation_euler],
                    })

        # ---------------- 3. SCALE ----------------
        elif self.mode == GizmoMode.SCALE:
            if handle == "scale_uniform":
                if self.drag_start_screen is not None:
                    dx = float(screen_pos[0] - self.drag_start_screen[0])
                    dy = float(self.drag_start_screen[1] - screen_pos[1])
                    drag_delta = (dy + dx) * 0.01
                    factor = max(0.01, 1.0 + drag_delta)
                    if self.snap_enabled and self.snap_step_scale > 0:
                        factor = max(0.01, round(factor / self.snap_step_scale) * self.snap_step_scale)
                    new_scale = np.maximum(0.01, self.initial_obj_scale * factor)
                    target.scale = new_scale
                    feedback.update({"factor": float(factor), "scale": [float(s) for s in new_scale]})
            elif handle in ("scale_x", "scale_y", "scale_z"):
                axis = ux if handle == "scale_x" else (uy if handle == "scale_y" else uz)
                curr_pt = self._closest_point_on_axis(ray_orig, ray_dir, center, axis)

                ray_axis_dot = abs(float(np.dot(ray_dir, axis)))
                factor = None
                if ray_axis_dot > 0.92 and self.drag_start_screen is not None:
                    # Screen-space projection fallback when viewing nearly down the axis
                    p_end = center + axis * 10.0
                    sc_pts, _, val = camera.project_points(
                        np.vstack([center, p_end]), view_width, view_height, origin_x, origin_y
                    )
                    if np.all(val):
                        axis_2d = sc_pts[1] - sc_pts[0]
                        len_2d = float(np.linalg.norm(axis_2d))
                        if len_2d > 1e-3:
                            u_2d = axis_2d / len_2d
                            dx = screen_pos[0] - self.drag_start_screen[0]
                            dy = screen_pos[1] - self.drag_start_screen[1]
                            proj_screen = float(dx * u_2d[0] + dy * u_2d[1])
                            factor = max(0.01, 1.0 + proj_screen * 0.01)

                if factor is None and curr_pt is not None and self.initial_hit_point is not None:
                    proj = float(np.dot(curr_pt - center, axis))
                    orig_proj = float(np.dot(self.initial_hit_point - center, axis))
                    if abs(orig_proj) > 1e-4:
                        factor = max(0.01, proj / orig_proj)

                if factor is not None:
                    if self.snap_enabled and self.snap_step_scale > 0:
                        factor = max(0.01, round(factor / self.snap_step_scale) * self.snap_step_scale)
                    axis_idx = 0 if handle == "scale_x" else (1 if handle == "scale_y" else 2)
                    new_scale = self.initial_obj_scale.copy()
                    new_scale[axis_idx] = max(0.01, float(self.initial_obj_scale[axis_idx]) * factor)
                    target.scale = new_scale
                    feedback.update({"axis": handle, "factor": float(factor), "scale": [float(s) for s in new_scale]})

        return feedback

    def _apply_world_rotation_delta(self, target: MeshObject, rot_delta: np.ndarray) -> None:
        """Apply a world-space 3x3 rotation delta matrix to ``target`` relative to ``initial_obj_rot``."""
        if self.initial_obj_rot is None:
            return
        parent = getattr(target, "_parent", None)
        if parent is not None and hasattr(parent, "world_rotation_matrix"):
            R_p = np.asarray(parent.world_rotation_matrix, dtype=np.float64)
            new_rot = (R_p.T @ rot_delta @ R_p @ self.initial_obj_rot).astype(np.float32)
        elif parent is not None and hasattr(parent, "world_transform_matrix"):
            R_p = parent.world_transform_matrix[:3, :3]
            try:
                inv_R_p = np.linalg.inv(R_p)
                new_rot = (inv_R_p @ rot_delta @ R_p @ self.initial_obj_rot).astype(np.float32)
            except np.linalg.LinAlgError:
                new_rot = (rot_delta @ self.initial_obj_rot).astype(np.float32)
        else:
            new_rot = (rot_delta @ self.initial_obj_rot).astype(np.float32)
        target.rotation = new_rot

    def on_mouse_up(self) -> None:
        """Release active dragging constraint."""
        self.is_dragging = False
        self.active_handle = None
        self.drag_start_screen = None
        self.initial_axes = None
        self.initial_view_plane_normal = None
        self.initial_screen_axes = None
        self.initial_hit_point = None

    def render(
        self,
        target: Optional[MeshObject],
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        drawlist_tag: str,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> None:
        """
        Draw interactive 3D gizmo on DearPyGui viewport drawlist.
        """
        if not self.enabled or self.mode == GizmoMode.NONE or target is None:
            return

        center = self.get_target_world_position(target)
        world_len = self.compute_world_scale(center, camera, view_width, view_height, origin_x, origin_y)
        ux, uy, uz = self.get_axes(target)

        def get_color(handle_name: str, base_color: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
            if self.active_handle == handle_name:
                return self.color_active
            if self.hover_handle == handle_name:
                return self.color_hover
            return base_color

        # ---------------- RENDER TRANSLATE GIZMO ----------------
        if self.mode == GizmoMode.TRANSLATE:
            # 1. Plane Quads (XY, XZ, YZ)
            plane_dist = world_len * 0.35
            for handle, (ax1, ax2), col in [
                ("xy", (ux, uy), (50, 140, 255, 90)),
                ("xz", (ux, uz), (65, 215, 80, 90)),
                ("yz", (uy, uz), (235, 65, 65, 90)),
            ]:
                poly_3d = np.array([
                    center + ax1 * (plane_dist * 0.2) + ax2 * (plane_dist * 0.2),
                    center + ax1 * plane_dist + ax2 * (plane_dist * 0.2),
                    center + ax1 * plane_dist + ax2 * plane_dist,
                    center + ax1 * (plane_dist * 0.2) + ax2 * plane_dist,
                ], dtype=np.float32)
                sc_poly, _, val = camera.project_points(poly_3d, view_width, view_height, origin_x, origin_y)
                if np.all(val):
                    c = get_color(handle, col)
                    fill_c = (c[0], c[1], c[2], 120 if c == self.color_hover or c == self.color_active else 65)
                    dpg.draw_polygon(
                        [tuple(pt) for pt in sc_poly],
                        color=c,
                        fill=fill_c,
                        thickness=1.5,
                        parent=drawlist_tag
                    )

            # 2. Axis Arrows (X, Y, Z)
            for handle, ax, col in [
                ("x", ux, self.color_x),
                ("y", uy, self.color_y),
                ("z", uz, self.color_z),
            ]:
                p_end = center + ax * world_len
                sc, _, val = camera.project_points(np.vstack([center, p_end]), view_width, view_height, origin_x, origin_y)
                if np.all(val):
                    c = get_color(handle, col)
                    thick = 3.0 if (handle in (self.hover_handle, self.active_handle)) else 2.0
                    dpg.draw_line(sc[0], sc[1], color=c, thickness=thick, parent=drawlist_tag)
                    # Arrow head
                    dpg.draw_circle(sc[1], radius=thick * 2.2, color=c, fill=c, parent=drawlist_tag)

            # 3. Origin Center Handle (drag parallel to camera view plane)
            sc_c, _, val_c = camera.project_points(np.array([center]), view_width, view_height, origin_x, origin_y)
            if len(val_c) > 0 and bool(val_c[0]):
                c_col = get_color("center", self.color_center)
                is_hi = ("center" in (self.hover_handle, self.active_handle))
                rad = 9.5 if is_hi else 7.5
                fill_c = (c_col[0], c_col[1], c_col[2], 140 if is_hi else 70)
                dpg.draw_circle(sc_c[0], radius=rad + 1.5, color=(15, 18, 24, 210), thickness=2.0, parent=drawlist_tag)
                dpg.draw_circle(sc_c[0], radius=rad, color=c_col, fill=fill_c, thickness=2.0 if is_hi else 1.6, parent=drawlist_tag)

        # ---------------- RENDER ROTATE GIZMO ----------------
        elif self.mode == GizmoMode.ROTATE:
            ring_r = world_len * 0.85
            num_segs = 36
            for handle, (ax1, ax2), col in [
                ("rot_z", (ux, uy), self.color_z),
                ("rot_y", (uz, ux), self.color_y),
                ("rot_x", (uy, uz), self.color_x),
            ]:
                angles = np.linspace(0, 2 * math.pi, num_segs, endpoint=True)
                ring_3d = np.array([
                    center + (ax1 * math.cos(a) + ax2 * math.sin(a)) * ring_r
                    for a in angles
                ], dtype=np.float32)
                sc_ring, _, val = camera.project_points(ring_3d, view_width, view_height, origin_x, origin_y)
                c = get_color(handle, col)
                thick = 3.0 if (handle in (self.hover_handle, self.active_handle)) else 1.8
                for i in range(len(sc_ring) - 1):
                    if val[i] and val[i + 1]:
                        dpg.draw_line(sc_ring[i], sc_ring[i + 1], color=c, thickness=thick, parent=drawlist_tag)

            # Origin Center Handle (free screen-relative trackball rotation)
            sc_c, _, val_c = camera.project_points(np.array([center]), view_width, view_height, origin_x, origin_y)
            if len(val_c) > 0 and bool(val_c[0]):
                c_col = get_color("rot_screen", self.color_center)
                is_hi = ("rot_screen" in (self.hover_handle, self.active_handle))
                rad = 9.5 if is_hi else 7.5
                fill_c = (c_col[0], c_col[1], c_col[2], 140 if is_hi else 70)
                dpg.draw_circle(sc_c[0], radius=rad + 1.5, color=(15, 18, 24, 210), thickness=2.0, parent=drawlist_tag)
                dpg.draw_circle(sc_c[0], radius=rad, color=c_col, fill=fill_c, thickness=2.0 if is_hi else 1.6, parent=drawlist_tag)
                dpg.draw_circle(sc_c[0], radius=2.2, color=c_col, fill=c_col, parent=drawlist_tag)

        # ---------------- RENDER SCALE GIZMO ----------------
        elif self.mode == GizmoMode.SCALE:
            # 1. Central uniform box
            sc_c, _, val = camera.project_points(np.array([center]), view_width, view_height, origin_x, origin_y)
            if val[0]:
                c = get_color("scale_uniform", self.color_center)
                sz = 12.0
                dpg.draw_rectangle(
                    (sc_c[0][0] - sz / 2, sc_c[0][1] - sz / 2),
                    (sc_c[0][0] + sz / 2, sc_c[0][1] + sz / 2),
                    color=c, fill=c, parent=drawlist_tag
                )

            # 2. Axis Scale Handles
            for handle, ax, col in [
                ("scale_x", ux, self.color_x),
                ("scale_y", uy, self.color_y),
                ("scale_z", uz, self.color_z),
            ]:
                p_end = center + ax * world_len
                sc, _, val = camera.project_points(np.vstack([center, p_end]), view_width, view_height, origin_x, origin_y)
                if np.all(val):
                    c = get_color(handle, col)
                    thick = 2.5 if (handle in (self.hover_handle, self.active_handle)) else 1.8
                    dpg.draw_line(sc[0], sc[1], color=c, thickness=thick, parent=drawlist_tag)
                    sz = 10.0
                    dpg.draw_rectangle(
                        (sc[1][0] - sz / 2, sc[1][1] - sz / 2),
                        (sc[1][0] + sz / 2, sc[1][1] + sz / 2),
                        color=c, fill=c, parent=drawlist_tag
                    )

    # ---------------- GEOMETRIC HELPER MATH ----------------
    @staticmethod
    def _closest_point_on_axis(
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        axis_pt: np.ndarray,
        axis_dir: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Find the point on the axis line closest to the camera ray."""
        w0 = ray_origin - axis_pt
        b = float(np.dot(ray_dir, axis_dir))
        d = float(np.dot(ray_dir, w0))
        e = float(np.dot(axis_dir, w0))
        denom = 1.0 - b * b
        if denom < 1e-6:
            t = -e
        else:
            t = (e - b * d) / denom
        return axis_pt + axis_dir * t

    @staticmethod
    def _ray_plane_intersection(
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        plane_pt: np.ndarray,
        plane_normal: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Find intersection of ray with plane."""
        denom = float(np.dot(ray_dir, plane_normal))
        if abs(denom) < 1e-6:
            return None
        t = float(np.dot(plane_pt - ray_origin, plane_normal)) / denom
        if t <= 0.0:
            return None
        return ray_origin + ray_dir * t

