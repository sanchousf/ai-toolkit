"""
Procedural 3D CAD Modeling Operations.
Powered by Trimesh, Shapely, and Manifold3D for high-speed, watertight procedural solids:
ExtrusionModel, RevolveModel, SweepModel, and LoftModel.
"""

from __future__ import annotations
import math
from typing import List, Tuple, Optional, Sequence, Union, Any
import numpy as np
import shapely.geometry as sg
import trimesh

from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode
from .sketch import Sketch2D, WorkPlane


class ExtrusionModel(MeshObject):
    """
    Parametric 3D Extrusion of a 2D sketch profile along its workplane normal.
    Generates guaranteed watertight triangle meshes and evaluates 2.5D signed distance fields.
    """

    def __init__(
        self,
        sketch: Sketch2D,
        height: float = 20.0,
        taper_angle: float = 0.0,
        both_directions: bool = False,
        plane: Optional[Union[WorkPlane, str]] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self.sketch: Sketch2D = sketch
        if plane is not None:
            self.sketch.plane = WorkPlane.from_value(plane)
        self._height: float = float(max(0.01, height))
        self._taper_angle: float = float(taper_angle)
        self._both_directions: bool = bool(both_directions)
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        super().__init__(
            name=name or f"Extrude_{self.sketch.plane.name}",
            color=color,
            user_data=user_data,
        )
        self.construct_mesh()

    @property
    def height(self) -> float:
        return self._height

    @height.setter
    def height(self, val: float) -> None:
        self._height = float(max(0.01, val))
        self.construct_mesh()

    @property
    def taper_angle(self) -> float:
        return self._taper_angle

    @taper_angle.setter
    def taper_angle(self, val: float) -> None:
        self._taper_angle = float(val)
        self.construct_mesh()

    @property
    def both_directions(self) -> bool:
        return self._both_directions

    @both_directions.setter
    def both_directions(self, val: bool) -> None:
        self._both_directions = bool(val)
        self.construct_mesh()

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(val)
        self.construct_mesh()

    def update_parameters(
        self,
        sketch: Optional[Sketch2D] = None,
        height: Optional[float] = None,
        taper_angle: Optional[float] = None,
        both_directions: Optional[bool] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        if sketch is not None:
            self.sketch = sketch
        if height is not None:
            self._height = float(max(0.01, height))
        if taper_angle is not None:
            self._taper_angle = float(taper_angle)
        if both_directions is not None:
            self._both_directions = bool(both_directions)
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct watertight 3D extrusion mesh using trimesh.creation.extrude_polygon."""
        if self.sketch.is_empty:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        h = self._height
        poly_list = self.sketch.polygons
        combined_meshes = []

        for p in poly_list:
            if p.is_empty or not p.is_valid:
                p = p.buffer(0)
                if p.is_empty:
                    continue

            # Extrude in canonical local coordinates (Z = extrusion direction)
            try:
                tm = trimesh.creation.extrude_polygon(p, height=h)
            except Exception:
                # Fallback in case of degenerate or micro polygons
                continue

            if tm is None or len(tm.vertices) == 0:
                continue

            verts_local = np.array(tm.vertices, dtype=np.float32)

            # Apply Z shift for origin mode or both_directions
            if self._both_directions:
                verts_local[:, 2] -= h / 2.0
            elif self._origin_mode == "center":
                verts_local[:, 2] -= h / 2.0

            # Transform local (u, v, w) to world coordinates using sketch plane
            plane = self.sketch.plane
            verts_world = (
                plane.origin[np.newaxis, :]
                + verts_local[:, 0:1] * plane.x_dir[np.newaxis, :]
                + verts_local[:, 1:2] * plane.y_dir[np.newaxis, :]
                + verts_local[:, 2:3] * plane.normal[np.newaxis, :]
            )

            tm_world = trimesh.Trimesh(vertices=verts_world, faces=tm.faces, process=False)
            combined_meshes.append(tm_world)

        if not combined_meshes:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        if len(combined_meshes) == 1:
            m = combined_meshes[0]
        else:
            m = trimesh.util.concatenate(combined_meshes)

        self._vertices = np.asarray(m.vertices, dtype=np.float32)
        self._faces = np.asarray(m.faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """2.5D Signed Distance Function for extrusion."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        plane = self.sketch.plane
        h = self._height

        # Project 3D points to 2D sketch plane coordinates (u, v) and normal depth (w)
        d_vec = pts - plane.origin
        u = np.dot(d_vec, plane.x_dir)
        v = np.dot(d_vec, plane.y_dir)
        w = np.dot(d_vec, plane.normal)

        w_mid = 0.0 if (self._both_directions or self._origin_mode == "center") else h / 2.0
        d_z = np.abs(w - w_mid) - h / 2.0

        # Query 2D distance to sketch polygons
        primary_poly = self.sketch.polygon
        d_2d = np.zeros(len(pts), dtype=np.float32)

        for i in range(len(pts)):
            pt_2d = sg.Point(u[i], v[i])
            if primary_poly.contains(pt_2d):
                # Inside: negative distance to closest boundary (exterior or hole)
                dist_ext = pt_2d.distance(primary_poly.exterior)
                dist_holes = [pt_2d.distance(hole) for hole in primary_poly.interiors]
                min_edge_dist = min([dist_ext] + dist_holes) if dist_holes else dist_ext
                d_2d[i] = -min_edge_dist
            else:
                # Outside: positive distance to exterior
                d_2d[i] = pt_2d.distance(primary_poly)

        d_3d = np.maximum(d_2d, d_z)
        return float(d_3d[0]) if is_single else d_3d

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct a BRepObject by extruding the 2D sketch in OpenCascade."""
        if abs(self._taper_angle) < 1e-6:
            from ..brep.converters import extrude_sketch_to_brep
            brep = extrude_sketch_to_brep(
                sketch=self.sketch,
                height=self._height,
                both_directions=self._both_directions,
                origin_mode=self._origin_mode,
                name=self.name,
                color=self._color,
                mesh_resolution=self.mesh_resolution,
            )
            if brep is not None:
                brep._transform = self._transform.copy()
                return brep
        return super().to_brep(sew=sew, tolerance=tolerance)


class RevolveModel(MeshObject):
    """
    Parametric 3D Rotational Solid (Lathe) formed by revolving a 2D profile around an axis.
    """

    def __init__(
        self,
        sketch: Sketch2D,
        axis: Union[str, Sequence[float]] = "Z",
        angle_deg: float = 360.0,
        sections: int = 64,
        segments: Optional[int] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self.sketch: Sketch2D = sketch
        if isinstance(axis, (list, tuple, np.ndarray)):
            ax_arr = np.asarray(axis, dtype=np.float32)
            max_idx = int(np.argmax(np.abs(ax_arr)))
            self._axis = ["X", "Y", "Z"][max_idx]
        else:
            self._axis = str(axis).upper()
        self._angle_deg = float(max(1.0, min(360.0, angle_deg)))
        sec = segments if segments is not None else sections
        self._sections = int(max(8, sec))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        super().__init__(
            name=name or f"Revolve_{self._axis}",
            color=color,
            user_data=user_data,
        )
        self.construct_mesh()

    @property
    def angle_deg(self) -> float:
        return self._angle_deg

    @angle_deg.setter
    def angle_deg(self, val: float) -> None:
        self._angle_deg = float(max(1.0, min(360.0, val)))
        self.construct_mesh()

    @property
    def sections(self) -> int:
        return self._sections

    @sections.setter
    def sections(self, val: int) -> None:
        self._sections = int(max(8, val))
        self.construct_mesh()

    @property
    def axis(self) -> str:
        return self._axis

    @axis.setter
    def axis(self, val: str) -> None:
        self._axis = str(val).upper()
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct watertight surface of revolution."""
        poly = self.sketch.polygon
        if poly.is_empty:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        # Extract 2D boundary coordinates: (r, z) where r >= 0
        coords = np.array(poly.exterior.coords)
        r_coords = np.abs(coords[:, 0])  # Radial distance from axis
        z_coords = coords[:, 1]          # Axial coordinate

        linestring_2d = np.stack([r_coords, z_coords], axis=-1)
        angle_rad = math.radians(self._angle_deg)

        try:
            # trimesh revolve expects an (N, 2) linestring where [:, 0] is radius and [:, 1] is height
            m = trimesh.creation.revolve(
                linestring_2d,
                angle=angle_rad if self._angle_deg < 360.0 else None,
                sections=self._sections,
                cap=(self._angle_deg < 360.0),
            )
        except Exception:
            m = None

        if m is None or len(m.vertices) == 0:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        verts = np.array(m.vertices, dtype=np.float32)
        faces = np.array(m.faces, dtype=np.int32)
        # Default trimesh revolve rotates around local Z
        if self._axis == "X":
            verts = np.stack([verts[:, 2], verts[:, 1], -verts[:, 0]], axis=-1)
        elif self._axis == "Y":
            verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=-1)

        try:
            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            if tm.volume < 0:
                faces = faces[:, [0, 2, 1]]
        except Exception:
            pass

        self._vertices = verts
        self._faces = faces
        self._mesh_cached = True
        self.recompute_normals()

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct a BRepObject by revolving the 2D sketch in OpenCascade."""
        from ..brep.converters import revolve_sketch_to_brep
        brep = revolve_sketch_to_brep(
            sketch=self.sketch,
            axis=self._axis,
            angle_deg=self._angle_deg,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        if brep is not None:
            brep._transform = self._transform.copy()
            return brep
        return super().to_brep(sew=sew, tolerance=tolerance)


class SweepModel(MeshObject):
    """
    Parametric 3D Solid swept by moving a 2D sketch profile along a 3D polyline path.
    """

    def __init__(
        self,
        sketch: Sketch2D,
        path: Union[Sequence[Sequence[float]], np.ndarray, Any],
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self.sketch: Sketch2D = sketch
        self._path: np.ndarray = self._parse_path(path)
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        super().__init__(
            name=name or "Sweep",
            color=color,
            user_data=user_data,
        )
        self.construct_mesh()

    @staticmethod
    def _parse_path(path: Any) -> np.ndarray:
        if hasattr(path, "points"):
            return np.asarray(path.points, dtype=np.float32)
        if hasattr(path, "points_3d"):
            return np.asarray(path.points_3d, dtype=np.float32)
        return np.asarray(path, dtype=np.float32).reshape(-1, 3)

    @property
    def path(self) -> np.ndarray:
        return self._path

    @path.setter
    def path(self, val: Any) -> None:
        self._path = self._parse_path(val)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct swept solid using trimesh.creation.sweep_polygon."""
        poly = self.sketch.polygon
        if poly.is_empty or len(self._path) < 2:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        try:
            m = trimesh.creation.sweep_polygon(poly, self._path)
        except Exception:
            m = None

        if m is None or len(m.vertices) == 0:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        self._vertices = np.array(m.vertices, dtype=np.float32)
        self._faces = np.array(m.faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct a BRepObject by sweeping the 2D sketch along the 3D path in OpenCascade."""
        from ..brep.converters import sweep_sketch_to_brep
        try:
            brep = sweep_sketch_to_brep(
                sketch=self.sketch,
                path=self._path,
                origin_mode=self._origin_mode,
                name=self.name,
                color=self._color,
                mesh_resolution=self.mesh_resolution,
            )
            if brep is not None:
                brep._transform = self._transform.copy()
                return brep
        except Exception:
            pass
        return super().to_brep(sew=sew, tolerance=tolerance)


class LoftModel(MeshObject):
    """
    Parametric 3D Solid lofted between two or more discrete 2D sketch profiles.
    """

    def __init__(
        self,
        sketches: Optional[Sequence[Sketch2D]] = None,
        sections: Optional[Sequence[Sketch2D]] = None,
        heights: Optional[Sequence[float]] = None,
        segments_per_ring: int = 48,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        raw_sketches = list(sketches) if sketches is not None else (list(sections) if sections is not None else [])
        if heights is not None and len(heights) == len(raw_sketches):
            self.sketches = [
                Sketch2D(geometry=s.geometry, plane=WorkPlane.xy(z=float(h)))
                for s, h in zip(raw_sketches, heights)
            ]
        else:
            self.sketches = raw_sketches
        self.segments_per_ring: int = int(max(8, segments_per_ring))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        super().__init__(
            name=name or "Loft",
            color=color,
            user_data=user_data,
        )
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct lofted skin mesh between sketch cross-sections."""
        valid_sketches = [s for s in self.sketches if not s.is_empty]
        if len(valid_sketches) < 2:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._mesh_cached = True
            return

        n_pts = self.segments_per_ring
        rings_3d = []

        for sketch in valid_sketches:
            poly = sketch.polygon
            exterior = poly.exterior
            # Sample evenly spaced points around boundary
            dists = np.linspace(0.0, exterior.length, n_pts, endpoint=False)
            pts_2d = np.array([[exterior.interpolate(d).x, exterior.interpolate(d).y] for d in dists], dtype=np.float32)
            pts_3d = sketch.plane.to_world(pts_2d)
            rings_3d.append(pts_3d)

        verts = []
        faces = []

        # Add all ring vertices
        for ring in rings_3d:
            base = len(verts)
            verts.extend(ring)

        # Connect consecutive rings with quad strips
        n_rings = len(rings_3d)
        for r in range(n_rings - 1):
            r0 = r * n_pts
            r1 = (r + 1) * n_pts
            for i in range(n_pts):
                next_i = (i + 1) % n_pts
                v0 = r0 + i
                v1 = r0 + next_i
                v2 = r1 + next_i
                v3 = r1 + i
                faces.append([v0, v1, v2])
                faces.append([v0, v2, v3])

        # Add start cap (reversed normal)
        start_c = len(verts)
        verts.append(np.mean(rings_3d[0], axis=0))
        for i in range(n_pts):
            next_i = (i + 1) % n_pts
            faces.append([start_c, next_i, i])

        # Add end cap (forward normal)
        end_base = (n_rings - 1) * n_pts
        end_c = len(verts)
        verts.append(np.mean(rings_3d[-1], axis=0))
        for i in range(n_pts):
            next_i = (i + 1) % n_pts
            faces.append([end_c, end_base + i, end_base + next_i])

        verts_arr = np.array(verts, dtype=np.float32)
        faces_arr = np.array(faces, dtype=np.int32)
        if len(faces_arr) > 0:
            try:
                tm = trimesh.Trimesh(vertices=verts_arr, faces=faces_arr, process=False)
                if tm.volume < 0:
                    faces_arr = faces_arr[:, [0, 2, 1]]
            except Exception:
                pass

        self._vertices = verts_arr
        self._faces = faces_arr
        self._mesh_cached = True
        self.recompute_normals()

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct a BRepObject by lofting through the 2D sketch sections in OpenCascade."""
        from ..brep.converters import loft_sketches_to_brep
        try:
            brep = loft_sketches_to_brep(
                sketches=self.sketches,
                origin_mode=self._origin_mode,
                name=self.name,
                color=self._color,
                mesh_resolution=self.mesh_resolution,
            )
            if brep is not None:
                brep._transform = self._transform.copy()
                return brep
        except Exception:
            pass
        return super().to_brep(sew=sew, tolerance=tolerance)


__all__ = [
    "ExtrusionModel",
    "RevolveModel",
    "SweepModel",
    "LoftModel",
]
