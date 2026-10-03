"""
3D Flying and Orbit Camera System with Perspective Projection for CAD / 3D Printing Viewports.
Uses Z-Up Cartesian coordinate system standard in 3D Slicers (Creality, Cura, Prusa).
"""

from __future__ import annotations
import math
from typing import Tuple, Optional
import numpy as np

try:
    from ..common.constants import (
        DEFAULT_CAMERA_FAR_CLIP,
        DEFAULT_CAMERA_ZOOM_IN_FACTOR,
        DEFAULT_CAMERA_ZOOM_OUT_FACTOR,
        DEFAULT_CAMERA_YAW_DEG,
        DEFAULT_CAMERA_PITCH_DEG,
    )
except ImportError:
    from core.common.constants import (
        DEFAULT_CAMERA_FAR_CLIP,
        DEFAULT_CAMERA_ZOOM_IN_FACTOR,
        DEFAULT_CAMERA_ZOOM_OUT_FACTOR,
        DEFAULT_CAMERA_YAW_DEG,
        DEFAULT_CAMERA_PITCH_DEG,
    )


class FlyingCamera:
    """
    Object-Oriented 3D Camera supporting both Free-Flight navigation (WASD + mouse look)
    and Model Orbiting (turntable inspection & distance zooming).
    """

    def __init__(
        self,
        eye: Optional[np.ndarray] = None,
        target: Optional[np.ndarray] = None,
        fov_degrees: float = 55.0,
        move_speed: float = 60.0,  # mm/sec
        rotation_sensitivity: float = 0.005,
        near_clip: float = 1.0,
        far_clip: float = DEFAULT_CAMERA_FAR_CLIP
    ):
        self.target: np.ndarray = (
            np.array(target, dtype=np.float32)
            if target is not None
            else np.array([0.0, 0.0, 10.0], dtype=np.float32)
        )
        self.eye: np.ndarray = (
            np.array(eye, dtype=np.float32)
            if eye is not None
            else np.array([90.0, -110.0, 75.0], dtype=np.float32)
        )
        self.world_up: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        
        self.fov_degrees: float = fov_degrees
        self.move_speed: float = move_speed
        self.rotation_sensitivity: float = rotation_sensitivity
        self.near_clip: float = near_clip
        self.far_clip: float = far_clip

        # Angles in radians
        self.yaw: float = 0.0
        self.pitch: float = 0.0
        self.distance: float = 150.0

        self.recompute_angles_from_eye_target()

    def recompute_angles_from_eye_target(self) -> None:
        """Derive yaw, pitch, and distance from current eye and target positions."""
        diff = self.eye - self.target
        self.distance = float(np.linalg.norm(diff))
        if self.distance < 0.1:
            self.distance = 0.1
            diff = np.array([0.0, -0.1, 0.0], dtype=np.float32)

        # In Z-up coordinate system:
        # diff = [dist * cos(pitch) * sin(yaw), -dist * cos(pitch) * cos(yaw), dist * sin(pitch)]
        self.pitch = math.asin(np.clip(diff[2] / self.distance, -0.999, 0.999))
        self.yaw = math.atan2(diff[0], -diff[1])

    def update_eye_from_orbit(self) -> None:
        """Update eye position from orbit angles and distance."""
        cp = math.cos(self.pitch)
        sp = math.sin(self.pitch)
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)

        offset = np.array([
            self.distance * cp * sy,
            -self.distance * cp * cy,
            self.distance * sp
        ], dtype=np.float32)
        self.eye = self.target + offset

    def update_target_from_look(self) -> None:
        """Update target position from eye position and look angles (keeping eye fixed)."""
        cp = math.cos(self.pitch)
        sp = math.sin(self.pitch)
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)

        offset = np.array([
            self.distance * cp * sy,
            -self.distance * cp * cy,
            self.distance * sp
        ], dtype=np.float32)
        self.target = self.eye - offset

    @property
    def forward(self) -> np.ndarray:
        """Normalized forward look vector pointing from eye towards target/view direction."""
        fwd = self.target - self.eye
        norm = np.linalg.norm(fwd)
        if norm > 1e-6:
            return fwd / norm
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    @property
    def right(self) -> np.ndarray:
        """Normalized right vector perpendicular to forward and world up."""
        r = np.cross(self.forward, self.world_up)
        norm = np.linalg.norm(r)
        if norm > 1e-6:
            return r / norm
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    @property
    def up(self) -> np.ndarray:
        """Normalized camera up vector."""
        u = np.cross(self.right, self.forward)
        norm = np.linalg.norm(u)
        if norm > 1e-6:
            return u / norm
        return self.world_up

    def orbit(self, delta_x: float, delta_y: float) -> None:
        """
        Orbit camera around target.
        
        Args:
            delta_x: Mouse delta X in pixels.
            delta_y: Mouse delta Y in pixels.
        """
        self.yaw += delta_x * self.rotation_sensitivity
        self.pitch += delta_y * self.rotation_sensitivity
        # Clamp pitch to avoid gimbal flip
        max_pitch = math.radians(89.0)
        self.pitch = max(-max_pitch, min(max_pitch, self.pitch))
        self.update_eye_from_orbit()

    def look(self, delta_x: float, delta_y: float) -> None:
        """
        First-person look / pan-tilt camera (rotates view direction while keeping camera eye fixed).
        
        Args:
            delta_x: Mouse delta X in pixels (positive turns camera right).
            delta_y: Mouse delta Y in pixels (negative turns camera up in screen coords).
        """
        self.yaw -= delta_x * self.rotation_sensitivity
        self.pitch += delta_y * self.rotation_sensitivity
        # Clamp pitch to avoid gimbal flip
        max_pitch = math.radians(89.0)
        self.pitch = max(-max_pitch, min(max_pitch, self.pitch))
        self.update_target_from_look()

    def pan(self, delta_x: float, delta_y: float, viewport_height: float) -> None:
        """
        Pan target and eye in the camera's view plane.
        """
        factor = (2.0 * self.distance * math.tan(math.radians(self.fov_degrees) / 2.0)) / max(100.0, viewport_height)
        pan_vec = (-self.right * delta_x + self.up * delta_y) * factor
        self.target += pan_vec
        self.eye += pan_vec

    def zoom(self, delta_scroll: float) -> None:
        """
        Zoom camera in or out (modifies distance to target).
        """
        zoom_factor = DEFAULT_CAMERA_ZOOM_IN_FACTOR if delta_scroll > 0 else DEFAULT_CAMERA_ZOOM_OUT_FACTOR
        min_dist = max(1e-5, float(self.near_clip * 1.2))
        max_dist = max(DEFAULT_CAMERA_FAR_CLIP, float(self.far_clip * 0.8))
        self.distance = max(min_dist, min(max_dist, self.distance * zoom_factor))
        self.update_eye_from_orbit()

    def fly(self, forward: float, right: float, up: float, dt: float) -> None:
        """
        Move camera in 3D flight coordinates.
        
        Args:
            forward: +1 for W, -1 for S.
            right: +1 for D, -1 for A.
            up: +1 for Space/E, -1 for Shift/Q.
            dt: Delta time in seconds.
        """
        move_dist = self.move_speed * dt
        delta = (self.forward * forward + self.right * right + self.up * up) * move_dist
        self.eye += delta
        self.target += delta

    def reset_view(self, center: Optional[np.ndarray] = None, extent: float = 50.0) -> None:
        """Reset camera framing to look at the given center point with appropriate distance."""
        if center is not None:
            self.target = np.array(center, dtype=np.float32)
        else:
            self.target = np.array([0.0, 0.0, 10.0], dtype=np.float32)

        safe_extent = max(1e-4, float(extent))
        fov_rad = math.radians(self.fov_degrees)
        fit_dist = (safe_extent * 0.6) / max(0.01, math.tan(fov_rad / 2.0))
        self.distance = max(1e-4, float(fit_dist * 1.5))
        self.near_clip = max(1e-5, min(1.0, float(self.distance * 0.005)))
        self.far_clip = max(DEFAULT_CAMERA_FAR_CLIP, float(self.distance * 100.0))
        self.move_speed = max(0.01, float(safe_extent * 0.8))
        self.yaw = math.radians(DEFAULT_CAMERA_YAW_DEG)
        self.pitch = math.radians(DEFAULT_CAMERA_PITCH_DEG)
        self.update_eye_from_orbit()

    def project_points(
        self,
        points: np.ndarray,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Project 3D world points onto 2D screen coordinates using View & Perspective matrices.
        
        Args:
            points: (N, 3) world points.
            view_width: Viewport width in pixels.
            view_height: Viewport height in pixels.
            origin_x: Viewport top-left screen X.
            origin_y: Viewport top-left screen Y.
            
        Returns:
            Tuple of:
            - screen_pts: (N, 2) screen coordinates (x, y).
            - depths: (N,) camera-space Z distance.
            - valid_mask: (N,) boolean mask indicating points in front of the camera.
        """
        if len(points) == 0:
            return np.empty((0, 2)), np.empty(0), np.empty(0, dtype=bool)

        # 1. World to Camera View coordinates
        p_rel = points - self.eye  # (N, 3)
        cam_x = np.dot(p_rel, self.right)
        cam_y = np.dot(p_rel, self.up)
        cam_z = np.dot(p_rel, self.forward)

        valid = cam_z > self.near_clip

        # 2. Perspective Projection
        aspect = max(0.1, view_width / max(1.0, view_height))
        fov_rad = math.radians(self.fov_degrees)
        tan_half_fov = math.tan(fov_rad / 2.0)

        # NDC coordinates [-1, 1]
        z_safe = np.where(valid, cam_z, 1.0)
        ndc_x = cam_x / (z_safe * tan_half_fov * aspect)
        ndc_y = cam_y / (z_safe * tan_half_fov)

        # 3. Viewport Screen mapping
        screen_x = origin_x + (ndc_x + 1.0) * 0.5 * view_width
        screen_y = origin_y + (1.0 - (ndc_y + 1.0) * 0.5) * view_height

        screen_pts = np.column_stack([screen_x, screen_y])
        return screen_pts, cam_z, valid

    def screen_point_to_ray(
        self,
        screen_x: float,
        screen_y: float,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute 3D world ray (ray_origin, ray_direction) from 2D screen coordinates.
        Mathematically inverts perspective project_points.
        
        Args:
            screen_x: Screen X position in pixels.
            screen_y: Screen Y position in pixels.
            view_width: Viewport width in pixels.
            view_height: Viewport height in pixels.
            origin_x: Viewport top-left screen X.
            origin_y: Viewport top-left screen Y.
            
        Returns:
            Tuple of:
            - ray_origin: (3,) float32 world position (camera eye).
            - ray_dir: (3,) float32 normalized direction vector.
        """
        aspect = max(0.1, view_width / max(1.0, view_height))
        fov_rad = math.radians(self.fov_degrees)
        tan_half_fov = math.tan(fov_rad / 2.0)

        # Invert viewport screen mapping to NDC [-1, 1]
        ndc_x = (screen_x - origin_x) / (0.5 * max(1.0, view_width)) - 1.0
        ndc_y = 1.0 - (screen_y - origin_y) / (0.5 * max(1.0, view_height))

        # Invert perspective projection to camera space direction (Z = 1.0 forward)
        cam_x = ndc_x * tan_half_fov * aspect
        cam_y = ndc_y * tan_half_fov
        cam_z = 1.0

        # Transform to world space using camera basis vectors
        world_dir = cam_x * self.right + cam_y * self.up + cam_z * self.forward
        norm = np.linalg.norm(world_dir)
        if norm > 1e-8:
            world_dir = world_dir / norm
        else:
            world_dir = self.forward.copy()

        return self.eye.copy().astype(np.float32), world_dir.astype(np.float32)

