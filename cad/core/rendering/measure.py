"""
Interactive 3D Caliper & Dimensioning Measurement Tool Subsystem.
Provides point-to-point distance measurement with surface vertex snapping,
extension lines, leader arrowheads, metric distance badges, and 3D bounding box dimensioning.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any, Sequence
import numpy as np
import dearpygui.dearpygui as dpg

from .camera import FlyingCamera
try:
    from ..geometry.object import MeshObject
    from ..spatial.raycast import raycast_scene_geometry
    from ..common.constants import GEOMETRIC_TOLERANCE
except ImportError:
    from core.geometry.object import MeshObject
    from core.spatial.raycast import raycast_scene_geometry
    from core.common.constants import GEOMETRIC_TOLERANCE


@dataclass
class Measurement:
    """Represents a measured 3D point-to-point dimension."""
    p1: np.ndarray
    p2: np.ndarray
    color: Tuple[int, int, int, int] = (255, 215, 0, 255)  # Gold/Yellow

    @property
    def distance(self) -> float:
        """Euclidean 3D distance in millimeters."""
        return float(np.linalg.norm(self.p2 - self.p1))

    @property
    def distance_mm(self) -> float:
        """Alias for distance in millimeters."""
        return self.distance

    @property
    def point1(self) -> np.ndarray:
        return self.p1

    @property
    def point2(self) -> np.ndarray:
        return self.p2

    @property
    def delta_xyz(self) -> Tuple[float, float, float]:
        """Component deltas along X, Y, Z in millimeters."""
        d = np.abs(self.p2 - self.p1)
        return (float(d[0]), float(d[1]), float(d[2]))

    @property
    def midpoint(self) -> np.ndarray:
        """3D midpoint between p1 and p2."""
        return ((self.p1 + self.p2) * 0.5).astype(np.float32)

    @property
    def label(self) -> str:
        """Formatted measurement label."""
        dx, dy, dz = self.delta_xyz
        return f"{self.distance:.2f} mm"

    @property
    def full_label(self) -> str:
        """Detailed dimension label with component deltas."""
        dx, dy, dz = self.delta_xyz
        return f"{self.distance:.2f} mm (ΔX:{dx:.1f}, ΔY:{dy:.1f}, ΔZ:{dz:.1f})"


class MeasurementTool:
    """
    Interactive 3D Caliper & Measurement System for CAD Viewports.
    """

    def __init__(self):
        self.active: bool = False
        self.pending_point: Optional[np.ndarray] = None
        self.measurements: List[Measurement] = []
        self.show_bounding_dimensions: bool = False
        self.snap_to_vertices: bool = True
        self.vertex_snap_threshold_px: float = 16.0

        # Style colors
        self.color_caliper = (255, 215, 0, 255)       # Gold
        self.color_pending = (255, 140, 0, 240)       # Orange
        self.color_bbox_dim = (80, 220, 255, 240)     # Cyan
        self.badge_bg = (18, 22, 28, 230)

        # Slicing & Capping states
        self.clip_plane: Optional[Tuple[np.ndarray, float]] = None
        self.clip_plane_enabled: bool = False
        self.cap_enabled: bool = True
        self.cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.cap_vertices: Optional[np.ndarray] = None

    @property
    def show_bounding_box_dims(self) -> bool:
        return self.show_bounding_dimensions

    @show_bounding_box_dims.setter
    def show_bounding_box_dims(self, value: bool) -> None:
        self.show_bounding_dimensions = bool(value)

    def set_clip_plane(
        self,
        clip_plane: Optional[Tuple[np.ndarray, float]],
        enabled: bool = True,
        cap: bool = True,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        cap_vertices: Optional[np.ndarray] = None,
    ) -> None:
        """Set active clipping plane and capping geometry for measurement raycasting."""
        self.clip_plane = clip_plane
        self.clip_plane_enabled = bool(enabled and clip_plane is not None)
        self.cap_enabled = bool(cap)
        self.cap_triangles = cap_triangles
        self.cap_vertices = cap_vertices

    def clear_clip_plane(self) -> None:
        """Clear active clipping plane in measurement tool."""
        self.clip_plane = None
        self.clip_plane_enabled = False
        self.cap_triangles = None
        self.cap_vertices = None

    def add_measurement(self, p1: np.ndarray, p2: np.ndarray) -> Measurement:
        """Programmatically add a point-to-point measurement."""
        m = Measurement(p1=np.asarray(p1, dtype=np.float32), p2=np.asarray(p2, dtype=np.float32), color=self.color_caliper)
        self.measurements.append(m)
        return m

    def snap_to_vertex(
        self,
        screen_pos: Tuple[float, float],
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        model: Optional[MeshObject] = None,
        pixel_threshold: float = 16.0,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        cap_vertices: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """
        Find closest vertex in model within pixel_threshold of screen_pos.
        Respects live slicing plane (ignores culled vertices) and includes cross-section cap vertices.
        Returns (snapped_3d_point, True) if within threshold, or (None, False).
        """
        active_clip = clip_plane if clip_plane is not None else (self.clip_plane if self.clip_plane_enabled else None)
        active_cap_verts = cap_vertices if cap_vertices is not None else self.cap_vertices

        best_pt = None
        min_dist_px = pixel_threshold

        # 1. Check cap vertices first (on the cut perimeter)
        if active_cap_verts is not None and len(active_cap_verts) > 0:
            sc_cap, _, valid_cap = camera.project_points(active_cap_verts, view_width, view_height, origin_x, origin_y)
            if np.any(valid_cap):
                v_idx = np.where(valid_cap)[0]
                dists_c = np.linalg.norm(sc_cap[v_idx] - np.array(screen_pos), axis=1)
                min_c_idx = int(np.argmin(dists_c))
                if dists_c[min_c_idx] <= min_dist_px:
                    min_dist_px = dists_c[min_c_idx]
                    best_pt = active_cap_verts[v_idx[min_c_idx]].copy()

        if model is None:
            return (best_pt, True) if best_pt is not None else (None, False)

        from .preview import collect_leaf_mesh_objects
        leaf_objects = collect_leaf_mesh_objects(model)

        if active_clip is not None:
            n_vec = np.asarray(active_clip[0], dtype=np.float32)
            d_val = float(active_clip[1])
        else:
            n_vec = None
            d_val = 0.0

        for child, M, _ in leaf_objects:
            verts = child.get_vertices(M)
            if len(verts) == 0:
                continue

            # If slicing is active, filter out sliced-off vertices
            if n_vec is not None:
                vis_v = np.dot(verts, n_vec) <= (d_val + 1e-4)
                if not np.any(vis_v):
                    continue
                verts = verts[vis_v]

            sc_verts, _, valid = camera.project_points(verts, view_width, view_height, origin_x, origin_y)
            if np.any(valid):
                valid_idx = np.where(valid)[0]
                sc_valid = sc_verts[valid_idx]
                dists = np.linalg.norm(sc_valid - np.array(screen_pos), axis=1)
                idx = int(np.argmin(dists))
                if dists[idx] <= min_dist_px:
                    min_dist_px = dists[idx]
                    best_pt = verts[valid_idx[idx]].copy()

        if best_pt is not None:
            return best_pt, True
        return None, False

    def toggle(self) -> bool:
        """Toggle measurement tool on/off."""
        self.active = not self.active
        if not self.active:
            self.pending_point = None
        return self.active

    def clear(self) -> None:
        """Clear all active measurements."""
        self.measurements.clear()
        self.pending_point = None

    def remove_at(self, index: int) -> bool:
        """Remove measurement by index."""
        if 0 <= index < len(self.measurements):
            self.measurements.pop(index)
            return True
        return False

    def on_click(
        self,
        screen_pos: Tuple[float, float],
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        model: Optional[MeshObject] = None,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        cap_vertices: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Handle a click in measurement mode. Snaps to closest mesh surface, cut cap, or vertex.
        Returns True if a measurement point was set or completed.
        """
        if not self.active or model is None:
            return False

        ray_orig, ray_dir = camera.screen_point_to_ray(
            screen_pos[0], screen_pos[1], view_width, view_height, origin_x, origin_y
        )

        active_clip = clip_plane if clip_plane is not None else (self.clip_plane if self.clip_plane_enabled else None)
        active_cap = cap_triangles if cap_triangles is not None else (self.cap_triangles if (self.clip_plane_enabled and self.cap_enabled) else None)
        active_cap_verts = cap_vertices if cap_vertices is not None else self.cap_vertices

        hit = raycast_scene_geometry(
            ray_orig,
            ray_dir,
            model,
            clip_plane=active_clip,
            cap_triangles=active_cap,
        )
        if hit is None:
            return False

        hit_dist, hit_point, hit_obj = hit

        # Optional: Snap to nearest vertex on the hit mesh or cap boundary if within screen pixel threshold
        if self.snap_to_vertices:
            snapped_pt, was_snapped = self.snap_to_vertex(
                screen_pos,
                camera,
                view_width,
                view_height,
                model=model,
                pixel_threshold=self.vertex_snap_threshold_px,
                origin_x=origin_x,
                origin_y=origin_y,
                clip_plane=active_clip,
                cap_vertices=active_cap_verts,
            )
            if was_snapped and snapped_pt is not None:
                hit_point = snapped_pt

        if self.pending_point is None:
            self.pending_point = hit_point.copy()
        else:
            # Complete the measurement
            m = Measurement(p1=self.pending_point, p2=hit_point.copy(), color=self.color_caliper)
            self.measurements.append(m)
            self.pending_point = None

        return True

    def render(
        self,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        drawlist_tag: str,
        current_mouse_pos: Optional[Tuple[float, float]] = None,
        model: Optional[MeshObject] = None,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> None:
        """
        Draw all active 3D measurements, rubber-band lines, and bounding box dimensions.
        """
        # 1. Render Pending Measurement (rubber-band from Point 1 to current mouse cursor)
        if self.pending_point is not None:
            sc_p1, _, val1 = camera.project_points(
                np.array([self.pending_point]), view_width, view_height, origin_x, origin_y
            )
            if val1[0]:
                dpg.draw_circle(sc_p1[0], radius=5.0, color=self.color_pending, fill=self.color_pending, parent=drawlist_tag)
                if current_mouse_pos is not None:
                    dpg.draw_line(sc_p1[0], current_mouse_pos, color=self.color_pending, thickness=1.8, parent=drawlist_tag)

        # 2. Render Completed Measurements
        for m in self.measurements:
            pts = np.vstack([m.p1, m.p2, m.midpoint])
            sc_pts, _, valid = camera.project_points(pts, view_width, view_height, origin_x, origin_y)

            if valid[0] and valid[1]:
                p1_sc = sc_pts[0]
                p2_sc = sc_pts[1]

                # Main 3D leader line
                dpg.draw_line(p1_sc, p2_sc, color=m.color, thickness=2.2, parent=drawlist_tag)

                # Endpoints (Crosshair tick marks)
                for p_sc in (p1_sc, p2_sc):
                    dpg.draw_circle(p_sc, radius=4.0, color=m.color, fill=m.color, parent=drawlist_tag)
                    dpg.draw_line((p_sc[0] - 6, p_sc[1]), (p_sc[0] + 6, p_sc[1]), color=m.color, thickness=1.5, parent=drawlist_tag)
                    dpg.draw_line((p_sc[0], p_sc[1] - 6), (p_sc[0], p_sc[1] + 6), color=m.color, thickness=1.5, parent=drawlist_tag)

                # Measurement Badge at Midpoint
                if valid[2]:
                    mid_sc = sc_pts[2]
                    txt = m.label
                    tw = max(55, len(txt) * 7.5 + 16)
                    th = 20.0
                    b0 = (mid_sc[0] - tw / 2.0, mid_sc[1] - th / 2.0)
                    b1 = (mid_sc[0] + tw / 2.0, mid_sc[1] + th / 2.0)

                    dpg.draw_rectangle(b0, b1, color=m.color, fill=self.badge_bg, rounding=4, thickness=1.5, parent=drawlist_tag)
                    dpg.draw_text((b0[0] + 8, b0[1] + 2), txt, color=(255, 255, 255, 255), size=12, parent=drawlist_tag)

        # 3. Render Bounding Box Dimension Overlay
        if self.show_bounding_dimensions and model is not None:
            self._render_bounding_dimensions(camera, view_width, view_height, drawlist_tag, model, origin_x, origin_y)

    def _render_bounding_dimensions(
        self,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        drawlist_tag: str,
        model: MeshObject,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> None:
        """Render 3D length, width, and height dimension labels along the bounding box edges."""
        min_p, max_p, size = model.bounding_box
        if np.all(size == 0):
            return

        # Edges along X (Length), Y (Width), and Z (Height) on the bottom/front of bounding box
        x0, y0, z0 = min_p
        x1, y1, z1 = max_p

        dim_edges = [
            # Length along X (bottom front edge)
            (np.array([x0, y0, z0]), np.array([x1, y0, z0]), f"L: {size[0]:.1f} mm"),
            # Width along Y (bottom right edge)
            (np.array([x1, y0, z0]), np.array([x1, y1, z0]), f"W: {size[1]:.1f} mm"),
            # Height along Z (right front vertical edge)
            (np.array([x1, y0, z0]), np.array([x1, y0, z1]), f"H: {size[2]:.1f} mm"),
        ]

        for p_start, p_end, label in dim_edges:
            mid = (p_start + p_end) * 0.5
            sc_pts, _, valid = camera.project_points(
                np.vstack([p_start, p_end, mid]), view_width, view_height, origin_x, origin_y
            )
            if valid[0] and valid[1] and valid[2]:
                col = self.color_bbox_dim
                dpg.draw_line(sc_pts[0], sc_pts[1], color=col, thickness=1.8, parent=drawlist_tag)
                # Small arrows at ends
                dpg.draw_circle(sc_pts[0], radius=3.0, color=col, fill=col, parent=drawlist_tag)
                dpg.draw_circle(sc_pts[1], radius=3.0, color=col, fill=col, parent=drawlist_tag)

                # Label tag
                mid_sc = sc_pts[2]
                tw = max(60, len(label) * 7.5 + 14)
                th = 18.0
                b0 = (mid_sc[0] - tw / 2.0, mid_sc[1] - th / 2.0)
                b1 = (mid_sc[0] + tw / 2.0, mid_sc[1] + th / 2.0)
                dpg.draw_rectangle(b0, b1, color=col, fill=self.badge_bg, rounding=3, thickness=1.2, parent=drawlist_tag)
                dpg.draw_text((b0[0] + 7, b0[1] + 2), label, color=(255, 255, 255, 255), size=11, parent=drawlist_tag)

