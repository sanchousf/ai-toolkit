"""
Scene Scratchpad & Annotation Module.
Allows interactive freehand drawing of 3D polylines and sketches directly on the CAD scene
using Ctrl + Left Mouse Button. Supports 3D projection, live overlay rendering,
semantic object intersection detection, and collaborative AI querying via CollabBridge.
"""

from __future__ import annotations
import time
import math
from typing import List, Dict, Any, Optional, Tuple, Sequence, Union, Callable, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ..primitives.polyline import PolylineModel
    from ..geometry.part import CADPart

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

from ..spatial.raycast import raycast_scene_geometry, raycast_camera_plane


DEFAULT_STROKE_PALETTE: Dict[str, Tuple[int, int, int, int]] = {
    "yellow": (255, 215, 0, 255),   # Default / Highlight
    "red": (255, 69, 58, 255),      # Cuts, errors, deletions, stop
    "green": (50, 215, 75, 255),    # Additions, positive features, OK
    "blue": (10, 132, 255, 255),    # Guides, reference axes, dimensions
    "cyan": (0, 220, 255, 255),     # Annotations, inspect, info
    "purple": (191, 90, 242, 255),  # Assemblies, secondary components
    "orange": (255, 159, 10, 255),  # Warnings, clearances
    "white": (255, 255, 255, 255),  # Neutral outlines
}


def parse_stroke_color(val: Any) -> Tuple[int, int, int, int]:
    """
    Parse a color representation into an RGBA integer tuple (0-255).
    Accepts:
    - Palette name: "red", "yellow", "cyan", etc.
    - Hex string: "#FF0000", "#FF0000FF", "FF0000"
    - Sequence of 3 or 4 numbers (ints 0-255 or floats 0.0-1.0)
    """
    if val is None:
        return DEFAULT_STROKE_PALETTE["yellow"]

    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in DEFAULT_STROKE_PALETTE:
            return DEFAULT_STROKE_PALETTE[cleaned]
        if cleaned.startswith("#"):
            cleaned = cleaned[1:]
        if len(cleaned) == 6:
            r = int(cleaned[0:2], 16)
            g = int(cleaned[2:4], 16)
            b = int(cleaned[4:6], 16)
            return (r, g, b, 255)
        elif len(cleaned) == 8:
            r = int(cleaned[0:2], 16)
            g = int(cleaned[2:4], 16)
            b = int(cleaned[4:6], 16)
            a = int(cleaned[6:8], 16)
            return (r, g, b, a)
        raise ValueError(f"Unknown color name or invalid hex: {val}")

    if isinstance(val, (tuple, list, np.ndarray)):
        arr = list(val)
        if len(arr) < 3 or len(arr) > 4:
            raise ValueError(f"Color tuple must have 3 or 4 components, got {len(arr)}")
        if any(float(x) > 1.0 for x in arr):
            # Explicit uint8 range (0..255), as emitted by DearPyGui and standard RGB
            c = [int(max(0, min(255, round(float(x))))) for x in arr]
        elif any(isinstance(x, (float, np.floating)) for x in arr) and all(0.0 <= float(x) <= 1.0 for x in arr):
            # Normalized float range (0.0..1.0)
            c = [int(max(0, min(255, round(float(x) * 255.0)))) for x in arr]
        else:
            c = [int(max(0, min(255, round(float(x))))) for x in arr]
        if len(c) == 3:
            c.append(255)
        # Ensure alpha is solid if zero alpha was passed for an opaque stroke
        if len(c) == 4 and c[3] == 0 and any(c[:3]):
            c[3] = 255
        return (c[0], c[1], c[2], c[3])

    raise TypeError(f"Cannot parse color of type {type(val).__name__}: {val}")


def color_to_name(color: Tuple[int, int, int, int], palette: Optional[Dict[str, Tuple[int, int, int, int]]] = None) -> str:
    """Find matching palette color name, or return hex string #RRGGBB."""
    pal = palette or DEFAULT_STROKE_PALETTE
    c_rgb = tuple(color[:3])
    for name, p_col in pal.items():
        if tuple(p_col[:3]) == c_rgb:
            return name
    return f"#{color[0]:02X}{color[1]:02X}{color[2]:02X}"


class DrawStroke:
    """Represents a single continuous polyline stroke drawn on the scene."""

    def __init__(
        self,
        stroke_id: int,
        color: Tuple[int, int, int, int] = (255, 215, 0, 255),
        thickness: float = 3.0
    ):
        self.stroke_id: int = stroke_id
        self.color: Tuple[int, int, int, int] = color
        self.thickness: float = thickness
        self.points_3d: List[np.ndarray] = []
        self.points_screen: List[Tuple[float, float]] = []
        self.created_at: float = time.time()
        self.closed: bool = False

    def add_point(self, screen_pt: Tuple[float, float], pt_3d: np.ndarray) -> None:
        """Add a sampled point to the stroke."""
        self.points_screen.append((float(screen_pt[0]), float(screen_pt[1])))
        self.points_3d.append(np.asarray(pt_3d, dtype=np.float32).copy())

    @property
    def point_count(self) -> int:
        return len(self.points_3d)

    @property
    def start_point(self) -> Optional[np.ndarray]:
        """First 3D vertex of the stroke, or None if empty."""
        return self.points_3d[0] if self.points_3d else None

    @property
    def end_point(self) -> Optional[np.ndarray]:
        """Last 3D vertex of the stroke, or None if empty."""
        return self.points_3d[-1] if self.points_3d else None

    def total_length_mm(self) -> float:
        """Calculate total Euclidean path length in 3D millimeters."""
        if len(self.points_3d) < 2:
            return 0.0
        pts = np.array(self.points_3d)
        diffs = np.diff(pts, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def get_bounds_3d(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute 3D bounding box (min_xyz, max_xyz)."""
        if not self.points_3d:
            return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
        pts = np.array(self.points_3d)
        return np.min(pts, axis=0), np.max(pts, axis=0)

    def get_centroid_3d(self) -> np.ndarray:
        """Compute 3D centroid."""
        if not self.points_3d:
            return np.zeros(3, dtype=np.float32)
        return np.mean(np.array(self.points_3d), axis=0)

    def to_polyline(self, thickness: Optional[float] = None, closed: Optional[bool] = None, name: Optional[str] = None) -> PolylineModel:
        """
        Convert this 3D stroke into a parametric PolylineModel.
        """
        from ..primitives.polyline import PolylineModel

        stroke_name = name or f"Polyline_Stroke_{self.stroke_id}"
        th = float(thickness if thickness is not None else self.thickness)
        cl = bool(closed if closed is not None else self.closed)
        pts = np.asarray(self.points_3d, dtype=np.float32)
        return PolylineModel(
            points=pts,
            thickness=th,
            closed=cl,
            name=stroke_name,
            color=self.color,
        )

    def to_sweep(
        self,
        radius: float = 2.0,
        segments: int = 16,
        name: Optional[str] = None
    ) -> CADPart:
        """
        Sweep a circular cross-section along this 3D stroke into a watertight 3D CADPart.
        """
        if len(self.points_3d) < 2:
            raise ValueError(f"Stroke {self.stroke_id} has fewer than 2 points, cannot sweep solid.")

        from ..modeling.sketch import Sketch2D
        from ..modeling.operations import SweepModel
        from ..geometry.part import CADPart

        stroke_name = name or f"SweptSolid_Stroke_{self.stroke_id}"
        profile = Sketch2D.circle(radius=float(radius), segments=int(segments))
        sweep = SweepModel(sketch=profile, path=self.points_3d, name=f"Sweep_{stroke_name}")
        return CADPart(
            name=stroke_name,
            vertices=sweep.vertices,
            faces=sweep.faces,
            color=self.color,
            base_object=sweep,
        )



class SceneScratchpad:
    """
    Manages interactive freehand drawing, live rendering, and spatial querying
    of annotations drawn with Ctrl + Left Mouse Button.
    """

    DEFAULT_COLOR = DEFAULT_STROKE_PALETTE["yellow"]  # Vivid Highlighter Yellow / Amber
    SHADOW_COLOR = (20, 20, 25, 200)

    def __init__(self, ground_z: float = 1.0):
        self.ground_z: float = ground_z
        self.strokes: List[DrawStroke] = []
        self.active_stroke: Optional[DrawStroke] = None
        self._next_stroke_id: int = 1
        self.is_drawing: bool = False
        self.is_enabled: bool = True
        self.eraser_mode: bool = False
        self.is_erasing: bool = False
        self.eraser_radius_px: float = 14.0
        self.hovered_stroke_id: Optional[int] = None
        self.eraser_cursor_pos: Optional[Tuple[float, float]] = None
        self.on_strokes_changed: Optional[Callable[[str, Any], None]] = None
        self.palette: Dict[str, Tuple[int, int, int, int]] = dict(DEFAULT_STROKE_PALETTE)
        self.stroke_color: Tuple[int, int, int, int] = self.DEFAULT_COLOR
        self.active_color_name: str = "yellow"
        self.stroke_thickness: float = 3.0
        self.min_screen_distance: float = 3.0  # Min pixel spacing between samples
        self._active_scene_ref: Optional[Any] = None
        self._model: Optional[Any] = None

        # Slicing & Capping states
        self.clip_plane: Optional[Tuple[np.ndarray, float]] = None
        self.clip_plane_enabled: bool = False
        self.cap_enabled: bool = True
        self.cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def set_clip_plane(
        self,
        clip_plane: Optional[Tuple[np.ndarray, float]],
        enabled: bool = True,
        cap: bool = True,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> None:
        """Set active clipping plane and capping geometry for scratchpad raycasting."""
        self.clip_plane = clip_plane
        self.clip_plane_enabled = bool(enabled and clip_plane is not None)
        self.cap_enabled = bool(cap)
        self.cap_triangles = cap_triangles

    def clear_clip_plane(self) -> None:
        """Clear active clipping plane in scratchpad."""
        self.clip_plane = None
        self.clip_plane_enabled = False
        self.cap_triangles = None

    def set_color(self, color: Any) -> Tuple[int, int, int, int]:
        """
        Set active stroke color for new drawings.
        Accepts palette name ('red', 'blue'), hex string ('#FF0000'), or RGBA tuple/list.
        """
        parsed = parse_stroke_color(color)
        self.stroke_color = parsed
        self.active_color_name = color_to_name(parsed, self.palette)
        return self.stroke_color

    def cycle_color(self, reverse: bool = False) -> Tuple[str, Tuple[int, int, int, int]]:
        """
        Cycle through standard palette colors and update active drawing color.
        Returns (color_name, rgba_tuple).
        """
        keys = list(self.palette.keys())
        if not keys:
            return ("yellow", self.DEFAULT_COLOR)
        try:
            curr_idx = keys.index(self.active_color_name)
        except ValueError:
            curr_idx = 0
        step = -1 if reverse else 1
        next_idx = (curr_idx + step) % len(keys)
        next_name = keys[next_idx]
        self.active_color_name = next_name
        self.stroke_color = self.palette[next_name]
        return (self.active_color_name, self.stroke_color)

    def _notify_strokes_changed(self, event: str, payload: Any = None) -> None:
        """Invoke optional listener callback whenever strokes are added, removed, recolored, or cleared."""
        cb = getattr(self, "on_strokes_changed", None)
        if cb is not None:
            try:
                cb(event, payload)
            except Exception:
                pass

    def set_eraser_mode(self, enabled: bool) -> None:
        """Enable or disable interactive stroke eraser mode."""
        self.eraser_mode = bool(enabled)
        if not self.eraser_mode:
            self.is_erasing = False
            self.hovered_stroke_id = None
            self.eraser_cursor_pos = None

    def recolor_stroke(self, stroke_idx_or_id: int, color: Any) -> bool:
        """
        Change the color of an existing stroke by index (0-based / negative) or stroke_id (1-based).
        """
        if not self.strokes:
            return False
        parsed = parse_stroke_color(color)

        # 1. Try matching by index
        if -len(self.strokes) <= stroke_idx_or_id < len(self.strokes):
            idx = stroke_idx_or_id if stroke_idx_or_id >= 0 else len(self.strokes) + stroke_idx_or_id
            old_color = self.strokes[idx].color
            self.strokes[idx].color = parsed
            self._notify_strokes_changed("recolor", {"stroke": self.strokes[idx], "old_color": old_color, "new_color": parsed})
            return True

        # 2. Try matching by stroke_id
        for s in self.strokes:
            if s.stroke_id == stroke_idx_or_id:
                old_color = s.color
                s.color = parsed
                self._notify_strokes_changed("recolor", {"stroke": s, "old_color": old_color, "new_color": parsed})
                return True
        return False

    def get_color_name(self, color: Tuple[int, int, int, int]) -> str:
        """Get friendly color name or hex representation for a color."""
        return color_to_name(color, self.palette)

    def set_active_scene(self, scene: Any) -> None:
        """Associate active scene instance for UV conversion and object lookup."""
        self._active_scene_ref = scene

    def set_model(self, model: Optional[Any]) -> None:
        """Associate active 3D model/geometry hierarchy for object surface snapping."""
        self._model = model

    # ---------------- Input & Stroke Life-Cycle ----------------

    def raycast_screen_to_scene(
        self,
        camera: Any,
        screen_x: float,
        screen_y: float,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        model: Optional[Any] = None,
        ref_point: Optional[np.ndarray] = None,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Cast a ray from screen coordinates to find the corresponding 3D world position.
        
        Drawing behavior:
          1. Over objects: If any 3D mesh geometry or cross-section cut cap is under the cursor, draws directly on its surface.
             Respects live clipping plane (ignoring sliced-off triangles) and snaps to capping plane if enabled.
          2. No geometry under cursor fallback:
             - Draws on a plane parallel to the camera view plane.
             - If this is a subsequent point in a stroke, the plane passes through the last point drawn (ref_point).
             - If this is the first point of a stroke, the plane passes through the camera's anchor (camera.target).
             - If the plane would be behind the camera (or closer than near clipping plane),
               it is shifted forward to (near_clip + stroke_radius) in front of the camera.
        """
        if not hasattr(camera, "screen_point_to_ray"):
            target = getattr(camera, "target", np.zeros(3, dtype=np.float32))
            return np.array(target, dtype=np.float32)

        ray_origin, ray_dir = camera.screen_point_to_ray(
            screen_x=screen_x,
            screen_y=screen_y,
            view_width=view_width,
            view_height=view_height,
            origin_x=origin_x,
            origin_y=origin_y
        )

        active_clip = clip_plane if clip_plane is not None else (self.clip_plane if self.clip_plane_enabled else None)
        active_cap = cap_triangles if cap_triangles is not None else (self.cap_triangles if (self.clip_plane_enabled and self.cap_enabled) else None)

        # 1. Test intersection with 3D scene geometry (drawing over objects or cut caps)
        target_model = model if model is not None else self._model
        if target_model is None and self._active_scene_ref is not None:
            if hasattr(self._active_scene_ref, "get_model"):
                try:
                    target_model = self._active_scene_ref.get_model()
                except Exception:
                    target_model = None

        if target_model is not None:
            near_clip = float(getattr(camera, "near_clip", 1.0))
            hit = raycast_scene_geometry(
                ray_origin,
                ray_dir,
                target_model,
                min_t=near_clip,
                clip_plane=active_clip,
                cap_triangles=active_cap,
            )
            if hit is not None:
                hit_dist, hit_pt, _ = hit
                # Offset slightly towards camera along the ray (0.05 mm) to avoid Z-fighting/clipping
                res_pt = hit_pt - 0.05 * ray_dir
                return res_pt.astype(np.float32)

        # 2. No geometry under cursor: fallback to camera-parallel plane
        if ref_point is None:
            if self.active_stroke is not None and self.active_stroke.point_count > 0:
                ref_point = self.active_stroke.points_3d[-1]
            else:
                ref_point = getattr(camera, "target", getattr(camera, "anchor", None))

        stroke_radius = max(0.5, float(self.stroke_thickness) * 0.2)
        plane_pt = raycast_camera_plane(
            ray_origin=ray_origin,
            ray_dir=ray_dir,
            camera=camera,
            ref_point=ref_point,
            min_offset=stroke_radius
        )
        return plane_pt.astype(np.float32)

    def on_mouse_down(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        model: Optional[Any] = None,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> None:
        """Begin a new drawing stroke at the given screen position."""
        if not self.is_enabled:
            return

        if model is not None:
            self._model = model

        # First point of stroke: active_stroke is None, so raycast_screen_to_scene will use camera anchor if no geometry
        pt_3d = self.raycast_screen_to_scene(
            camera=camera,
            screen_x=screen_pos[0],
            screen_y=screen_pos[1],
            view_width=view_width,
            view_height=view_height,
            origin_x=origin_x,
            origin_y=origin_y,
            model=model,
            ref_point=None,  # Explicitly None so first point uses camera anchor
            clip_plane=clip_plane,
            cap_triangles=cap_triangles,
        )

        stroke = DrawStroke(
            stroke_id=self._next_stroke_id,
            color=self.stroke_color,
            thickness=self.stroke_thickness
        )
        self._next_stroke_id += 1
        stroke.add_point(screen_pos, pt_3d)

        self.active_stroke = stroke
        self.is_drawing = True

    def on_mouse_drag(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        model: Optional[Any] = None,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> bool:
        """Add points to the active stroke as the mouse moves. Returns True if a point was added."""
        if not self.is_drawing or self.active_stroke is None:
            return False

        # Filter points by screen pixel distance to avoid duplicate points
        if self.active_stroke.points_screen:
            last_x, last_y = self.active_stroke.points_screen[-1]
            dist = math.hypot(screen_pos[0] - last_x, screen_pos[1] - last_y)
            if dist < self.min_screen_distance:
                return False

        if model is not None:
            self._model = model

        last_pt = self.active_stroke.points_3d[-1] if self.active_stroke.points_3d else None

        pt_3d = self.raycast_screen_to_scene(
            camera=camera,
            screen_x=screen_pos[0],
            screen_y=screen_pos[1],
            view_width=view_width,
            view_height=view_height,
            origin_x=origin_x,
            origin_y=origin_y,
            model=model,
            ref_point=last_pt,
            clip_plane=clip_plane,
            cap_triangles=cap_triangles,
        )

        self.active_stroke.add_point(screen_pos, pt_3d)
        return True

    def on_mouse_up(self) -> None:
        """Complete the current active drawing stroke."""
        if not self.is_drawing:
            return

        self.is_drawing = False
        if self.active_stroke is not None:
            # If stroke has at least 1 point, keep it
            if self.active_stroke.point_count >= 1:
                # If only 1 point, add a slightly offset second point so it renders as a visible dot/dash
                if self.active_stroke.point_count == 1:
                    p = self.active_stroke.points_3d[0]
                    sp = self.active_stroke.points_screen[0]
                    self.active_stroke.add_point((sp[0] + 1.0, sp[1] + 1.0), p + np.array([0.1, 0.1, 0.0], dtype=np.float32))

                # Check if closed loop (start and end within 15 screen pixels)
                if self.active_stroke.point_count >= 4:
                    first_p = self.active_stroke.points_screen[0]
                    last_p = self.active_stroke.points_screen[-1]
                    if math.hypot(first_p[0] - last_p[0], first_p[1] - last_p[1]) < 18.0:
                        self.active_stroke.closed = True
                        # Snap end point to start
                        self.active_stroke.points_3d[-1] = self.active_stroke.points_3d[0].copy()
                        self.active_stroke.points_screen[-1] = self.active_stroke.points_screen[0]

                completed = self.active_stroke
                self.strokes.append(completed)
                self.active_stroke = None
                self._notify_strokes_changed("add", {"stroke": completed, "index": len(self.strokes) - 1})
                return
            self.active_stroke = None

    def hit_test_stroke(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        threshold_px: Optional[float] = None,
    ) -> Optional[DrawStroke]:
        """
        Find the closest drawn stroke within ``threshold_px`` of ``screen_pos`` in viewport pixel coordinates.
        Projects each stroke's 3D vertices through ``camera`` so hit-testing works from any orbit angle.
        """
        if not self.is_enabled or not self.strokes or camera is None:
            return None

        base_thresh = float(self.eraser_radius_px if threshold_px is None else threshold_px)
        p2 = np.array([float(screen_pos[0]), float(screen_pos[1])], dtype=np.float64)

        best_stroke: Optional[DrawStroke] = None
        best_score: Tuple[float, float] = (float("inf"), float("inf"))

        for stroke in self.strokes:
            if stroke.point_count == 0:
                continue
            pts_3d = np.asarray(stroke.points_3d, dtype=np.float32)
            screen_pts, depths, valid = camera.project_points(
                pts_3d,
                view_width=view_width,
                view_height=view_height,
                origin_x=origin_x,
                origin_y=origin_y,
            )
            eff_thresh = base_thresh + float(stroke.thickness) * 0.5
            n = len(screen_pts)

            stroke_min_dist = float("inf")
            stroke_min_depth = float("inf")

            if n == 1:
                if bool(valid[0]):
                    d = float(np.linalg.norm(p2 - np.asarray(screen_pts[0], dtype=np.float64)))
                    if d < stroke_min_dist:
                        stroke_min_dist = d
                        stroke_min_depth = float(depths[0])
            else:
                for i in range(n - 1):
                    if not (bool(valid[i]) and bool(valid[i + 1])):
                        continue
                    a = np.asarray(screen_pts[i], dtype=np.float64)
                    b = np.asarray(screen_pts[i + 1], dtype=np.float64)
                    ab = b - a
                    ab_len_sq = float(np.dot(ab, ab))
                    if ab_len_sq < 1e-6:
                        t = 0.0
                        proj = a
                    else:
                        t = float(np.clip(np.dot(p2 - a, ab) / ab_len_sq, 0.0, 1.0))
                        proj = a + t * ab
                    d = float(np.linalg.norm(p2 - proj))
                    if d < stroke_min_dist:
                        stroke_min_dist = d
                        stroke_min_depth = float(depths[i]) + t * (float(depths[i + 1]) - float(depths[i]))

            if stroke_min_dist <= eff_thresh:
                score = (stroke_min_dist, stroke_min_depth)
                if score < best_score:
                    best_score = score
                    best_stroke = stroke

        return best_stroke

    def remove_stroke(self, stroke_or_id: Union[DrawStroke, int]) -> Optional[DrawStroke]:
        """
        Remove a specific stroke by ``DrawStroke`` instance, ``stroke_id``, or list index.
        Returns the removed ``DrawStroke``, or ``None`` if not found.
        """
        if not self.strokes:
            return None

        target_idx: Optional[int] = None
        if isinstance(stroke_or_id, DrawStroke):
            for i, s in enumerate(self.strokes):
                if s is stroke_or_id:
                    target_idx = i
                    break
        else:
            val = int(stroke_or_id)
            # 1. Match by explicit stroke_id first
            for i, s in enumerate(self.strokes):
                if s.stroke_id == val:
                    target_idx = i
                    break
            # 2. Fallback to list index (including negative indices)
            if target_idx is None and -len(self.strokes) <= val < len(self.strokes):
                target_idx = val if val >= 0 else len(self.strokes) + val

        if target_idx is None:
            return None

        removed = self.strokes.pop(target_idx)
        if self.hovered_stroke_id == removed.stroke_id:
            self.hovered_stroke_id = None
        self._notify_strokes_changed("remove", {"stroke": removed, "index": target_idx})
        return removed

    def erase_at_screen_pos(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        threshold_px: Optional[float] = None,
    ) -> Optional[DrawStroke]:
        """Hit-test and remove the individual stroke closest to ``screen_pos``."""
        hit = self.hit_test_stroke(
            screen_pos=screen_pos,
            camera=camera,
            view_width=view_width,
            view_height=view_height,
            origin_x=origin_x,
            origin_y=origin_y,
            threshold_px=threshold_px,
        )
        if hit is None:
            return None
        return self.remove_stroke(hit)

    def undo_last_stroke(self) -> bool:
        """Remove the most recently drawn stroke."""
        if self.strokes:
            idx = len(self.strokes) - 1
            removed = self.strokes.pop()
            if self.hovered_stroke_id == removed.stroke_id:
                self.hovered_stroke_id = None
            self._notify_strokes_changed("remove", {"stroke": removed, "index": idx})
            return True
        return False

    def clear(self) -> None:
        """Remove all drawn strokes."""
        old_strokes = list(self.strokes)
        self.strokes.clear()
        self.active_stroke = None
        self.is_drawing = False
        self.is_erasing = False
        self.hovered_stroke_id = None
        if old_strokes:
            self._notify_strokes_changed("clear", {"strokes": old_strokes})

    # ---------------- Live Rendering ----------------

    def render(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        drawlist_tag: str = "viewport_drawlist"
    ) -> None:
        """Render all strokes onto the Dear PyGui viewport drawlist."""
        if not self.is_enabled or dpg is None or not dpg.does_item_exist(drawlist_tag):
            return

        all_strokes = list(self.strokes)
        if self.active_stroke is not None:
            all_strokes.append(self.active_stroke)

        if not all_strokes and not (self.eraser_mode or self.is_erasing):
            return

        hovered_id = getattr(self, "hovered_stroke_id", None)
        eraser_highlight = (255, 70, 90, 235)

        for stroke in all_strokes:
            if stroke.point_count < 2:
                continue

            pts_3d = np.array(stroke.points_3d, dtype=np.float32)
            # Project 3D points to 2D screen coordinates using the camera matrices
            screen_pts, _, valid = camera.project_points(
                pts_3d,
                view_width=view_width,
                view_height=view_height,
                origin_x=origin_x,
                origin_y=origin_y
            )

            is_hovered_erase = (hovered_id is not None and stroke.stroke_id == hovered_id)

            # Draw stroke segments
            n = len(screen_pts)
            for i in range(n - 1):
                if valid[i] and valid[i + 1]:
                    p0 = (float(screen_pts[i][0]), float(screen_pts[i][1]))
                    p1 = (float(screen_pts[i + 1][0]), float(screen_pts[i + 1][1]))

                    if is_hovered_erase:
                        # Vivid coral/red outer halo showing which stroke will be erased
                        dpg.draw_line(
                            p0,
                            p1,
                            color=eraser_highlight,
                            thickness=stroke.thickness + 5.0,
                            parent=drawlist_tag
                        )

                    # 1. Subtle drop-shadow / border outline for high contrast on any floor color
                    dpg.draw_line(
                        (p0[0] + 1.0, p0[1] + 1.0),
                        (p1[0] + 1.0, p1[1] + 1.0),
                        color=self.SHADOW_COLOR,
                        thickness=stroke.thickness + 2.0,
                        parent=drawlist_tag
                    )

                    # 2. Main polyline line segment
                    dpg.draw_line(
                        p0,
                        p1,
                        color=(255, 130, 140, 255) if is_hovered_erase else stroke.color,
                        thickness=stroke.thickness + (1.0 if is_hovered_erase else 0.0),
                        parent=drawlist_tag
                    )

            # Draw neat endpoint dots
            if valid[0]:
                dpg.draw_circle(
                    (float(screen_pts[0][0]), float(screen_pts[0][1])),
                    radius=stroke.thickness * 0.8,
                    color=stroke.color,
                    fill=stroke.color,
                    parent=drawlist_tag
                )
            if valid[-1] and not stroke.closed:
                dpg.draw_circle(
                    (float(screen_pts[-1][0]), float(screen_pts[-1][1])),
                    radius=stroke.thickness * 0.8,
                    color=stroke.color,
                    fill=stroke.color,
                    parent=drawlist_tag
                )

        # Draw circular eraser brush ring when eraser mode or Ctrl+Right erasing is active
        cursor_pos = getattr(self, "eraser_cursor_pos", None)
        if cursor_pos is not None and (self.eraser_mode or self.is_erasing):
            cx = float(cursor_pos[0]) + origin_x
            cy = float(cursor_pos[1]) + origin_y
            rad = float(getattr(self, "eraser_radius_px", 14.0))
            dpg.draw_circle((cx, cy), radius=rad, color=(0, 0, 0, 180), thickness=3.0, parent=drawlist_tag)
            dpg.draw_circle((cx, cy), radius=rad, color=eraser_highlight, thickness=1.5, parent=drawlist_tag)

    # ---------------- Semantic Spatial Analysis for AI ----------------

    def get_annotations_summary(self, active_scene: Optional[Any] = None) -> Dict[str, Any]:
        """
        Generate detailed geometric and semantic annotations summary
        including 3D millimeter bounds, fitted plane normal, curve length, and optional scene annotations.
        """
        scene = active_scene or self._active_scene_ref
        stroke_summaries = []

        for stroke in self.strokes:
            if stroke.point_count == 0:
                continue

            min_p, max_p = stroke.get_bounds_3d()
            centroid = stroke.get_centroid_3d()
            dim_x = float(max_p[0] - min_p[0])
            dim_y = float(max_p[1] - min_p[1])
            dim_z = float(max_p[2] - min_p[2])

            # Full and sampled 3D points along the stroke for AI geometry & rigging queries
            pts = stroke.points_3d
            full_points = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in pts]
            start_point = full_points[0]
            end_point = full_points[-1]
            step = max(1, len(pts) // 15)
            sampled = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in pts[::step]]
            if len(sampled) == 0 or sampled[-1] != [round(float(pts[-1][0]), 2), round(float(pts[-1][1]), 2), round(float(pts[-1][2]), 2)]:
                sampled.append([round(float(pts[-1][0]), 2), round(float(pts[-1][1]), 2), round(float(pts[-1][2]), 2)])

            # Estimate fitted plane normal vector via SVD / covariance if >= 3 points
            normal_3d = [0.0, 0.0, 1.0]
            if len(pts) >= 3:
                try:
                    pts_arr = np.array(pts, dtype=np.float32)
                    centered = pts_arr - np.mean(pts_arr, axis=0)
                    _, _, vh = np.linalg.svd(centered)
                    n = vh[-1]
                    norm = np.linalg.norm(n)
                    if norm > 1e-6:
                        n = n / norm
                        normal_3d = [round(float(n[0]), 4), round(float(n[1]), 4), round(float(n[2]), 4)]
                except Exception:
                    pass

            stroke_dict: Dict[str, Any] = {
                "stroke_id": stroke.stroke_id,
                "color": list(stroke.color),
                "color_rgba": list(stroke.color),
                "color_hex": f"#{stroke.color[0]:02X}{stroke.color[1]:02X}{stroke.color[2]:02X}",
                "color_name": color_to_name(stroke.color, self.palette),
                "point_count": stroke.point_count,
                "length_mm": round(stroke.total_length_mm(), 2),
                "closed": stroke.closed,
                "start_point": start_point,
                "end_point": end_point,
                "bounds_3d": {
                    "min": [round(float(min_p[0]), 2), round(float(min_p[1]), 2), round(float(min_p[2]), 2)],
                    "max": [round(float(max_p[0]), 2), round(float(max_p[1]), 2), round(float(max_p[2]), 2)],
                    "size_mm": [round(dim_x, 2), round(dim_y, 2), round(dim_z, 2)],
                },
                "centroid_3d": [round(float(centroid[0]), 2), round(float(centroid[1]), 2), round(float(centroid[2]), 2)],
                "normal_3d": normal_3d,
                "points": full_points,
                "sampled_points_3d": sampled,
            }

            # Optional domain-specific annotation hook from scene
            if scene and hasattr(scene, "get_semantic_annotations"):
                try:
                    custom_annotations = scene.get_semantic_annotations(stroke)
                    if isinstance(custom_annotations, dict):
                        stroke_dict.update(custom_annotations)
                except Exception:
                    pass
            elif scene and hasattr(scene, "room_length") and hasattr(scene, "room_width"):
                # Backward-compatibility for architectural scenes
                room_len = float(scene.room_length)
                room_wid = float(scene.room_width)
                u_min = float(min_p[0] / room_len + 0.5)
                u_max = float(max_p[0] / room_len + 0.5)
                v_min = float(0.5 - max_p[1] / room_wid)
                v_max = float(0.5 - min_p[1] / room_wid)
                u_lo, u_hi = min(u_min, u_max), max(u_min, u_max)
                v_lo, v_hi = min(v_min, v_max), max(v_min, v_max)
                u_center = float(centroid[0] / room_len + 0.5)
                v_center = float(0.5 - centroid[1] / room_wid)

                intersected_zones = []
                if hasattr(scene, "floor_zones") and isinstance(scene.floor_zones, dict):
                    for z_name, z_props in scene.floor_zones.items():
                        zu, zv, zdu, zdv = z_props[0], z_props[1], z_props[2], z_props[3]
                        if not (u_hi < zu or u_lo > zu + zdu or v_hi < zv or v_lo > zv + zdv):
                            intersected_zones.append(z_name)

                stroke_dict["floor_uv"] = {
                    "u_min": round(u_lo, 4),
                    "u_max": round(u_hi, 4),
                    "v_min": round(v_lo, 4),
                    "v_max": round(v_hi, 4),
                    "u_centroid": round(u_center, 4),
                    "v_centroid": round(v_center, 4),
                    "u_width": round(u_hi - u_lo, 4),
                    "v_height": round(v_hi - v_lo, 4),
                }
                stroke_dict["intersected_zones"] = intersected_zones

            stroke_summaries.append(stroke_dict)

        return {
            "stroke_count": len(self.strokes),
            "is_drawing_active": self.is_drawing,
            "active_stroke_color": list(self.stroke_color),
            "active_color_name": self.active_color_name,
            "available_palette": {k: list(v) for k, v in self.palette.items()},
            "strokes": stroke_summaries,
            "last_updated": time.time(),
        }

    def stroke_to_polyline(
        self,
        stroke_idx: int = -1,
        thickness: Optional[float] = None,
        closed: Optional[bool] = None,
        name: Optional[str] = None
    ) -> Optional[Any]:
        """Convert a drawn stroke by index into a PolylineModel."""
        if not self.strokes:
            return None
        idx = stroke_idx if stroke_idx >= 0 else (len(self.strokes) + stroke_idx)
        if 0 <= idx < len(self.strokes):
            return self.strokes[idx].to_polyline(thickness=thickness, closed=closed, name=name)
        return None

    def stroke_to_sweep(
        self,
        stroke_idx: int = -1,
        radius: float = 2.0,
        segments: int = 16,
        name: Optional[str] = None
    ) -> Optional[Any]:
        """Sweep a circular cross-section along a drawn stroke into a watertight CADPart."""
        if not self.strokes:
            return None
        idx = stroke_idx if stroke_idx >= 0 else (len(self.strokes) + stroke_idx)
        if 0 <= idx < len(self.strokes):
            return self.strokes[idx].to_sweep(radius=radius, segments=segments, name=name)
        return None

