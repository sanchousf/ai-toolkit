"""
Diorama & Fractured-Stone Procedural Presets.

Provides ready-to-use organic & stone presets built on core CAD primitives:
- VoronoiSlabModel: Voronoi-cracked stone deck / diorama slab with crisp fracture grooves and cell steps.
- RockModel: Faceted planar-cleavage rock / shard preset generated via exact half-space intersection.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree

from ..common.constants import MIN_DIMENSION
from ..geometry.enums import OriginMode
from ..geometry.object import MeshObject
from ..primitives.heightfield import HeightCallable, HeightfieldModel, _eval_height_fn


class VoronoiSlabModel(HeightfieldModel):
    """
    Voronoi-cracked stone slab / diorama deck solid built on HeightfieldModel.

    Uses scipy.spatial.cKDTree to partition the surface into Voronoi stone plates,
    carving crisp V-grooved fracture cracks between adjacent cells, optional per-cell
    elevation steps, surface micro-roughness, and optional impact crater shaping.
    """

    def __init__(
        self,
        mode: str = "polar",
        radius: float = 60.0,
        inner_radius: float = 0.0,
        length: float = 100.0,
        width: float = 100.0,
        height: float = 14.0,
        num_cells: int = 24,
        crack_width: float = 2.2,
        crack_depth: float = 2.8,
        cell_height_jitter: float = 1.2,
        roughness: float = 0.35,
        crater_depth: float = 0.0,
        crater_radius: float = 0.0,
        radial_segments: int = 36,
        angular_segments: int = 96,
        nx: int = 64,
        ny: int = 64,
        seed: int = 42,
        min_thickness: float = 1.0,
        extra_height_fn: Optional[HeightCallable] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (140, 136, 130, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self._slab_height: float = float(max(MIN_DIMENSION, height))
        self._num_cells: int = int(max(3, num_cells))
        self._crack_width: float = float(max(0.0, crack_width))
        self._crack_depth: float = float(max(0.0, crack_depth))
        self._cell_height_jitter: float = float(max(0.0, cell_height_jitter))
        self._roughness: float = float(max(0.0, roughness))
        self._crater_depth: float = float(crater_depth)
        self._crater_radius: float = float(max(0.0, crater_radius))
        self._seed: int = int(seed)
        self._extra_height_fn: Optional[HeightCallable] = extra_height_fn

        # Build Voronoi seed sites deterministically
        self._voronoi_tree: Optional[cKDTree] = None
        self._cell_offsets: np.ndarray = np.zeros(self._num_cells, dtype=np.float64)
        self._cell_tilts: np.ndarray = np.zeros((self._num_cells, 2), dtype=np.float64)
        self._voronoi_sites: np.ndarray = np.zeros((self._num_cells, 2), dtype=np.float64)

        self._rebuild_voronoi_sites(
            mode=str(mode).lower().strip(),
            radius=radius,
            length=length,
            width=width,
        )

        super().__init__(
            height_fn=self._voronoi_height_fn,
            mode=mode,
            length=length,
            width=width,
            nx=nx,
            ny=ny,
            radius=radius,
            inner_radius=inner_radius,
            radial_segments=radial_segments,
            angular_segments=angular_segments,
            base_height=self._slab_height,
            z_bottom=0.0,
            min_thickness=min_thickness,
            origin_mode=origin_mode,
            color=color,
            name=name or "VoronoiSlab",
            user_data=user_data,
        )

    def _rebuild_voronoi_sites(self, mode: str, radius: float, length: float, width: float) -> None:
        rng = np.random.default_rng(self._seed)
        n = self._num_cells
        if mode == "polar":
            angles = rng.uniform(0.0, 2.0 * math.pi, size=n)
            radii = radius * np.sqrt(rng.uniform(0.02, 0.96, size=n))
            sites = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1)
        else:
            sx = rng.uniform(-length * 0.48, length * 0.48, size=n)
            sy = rng.uniform(-width * 0.48, width * 0.48, size=n)
            sites = np.stack([sx, sy], axis=-1)

        self._voronoi_sites = sites
        self._voronoi_tree = cKDTree(sites)
        self._cell_offsets = rng.uniform(-self._cell_height_jitter, self._cell_height_jitter, size=n)
        tilt_scale = (self._cell_height_jitter / max(10.0, radius if mode == "polar" else max(length, width))) * 0.35
        self._cell_tilts = rng.uniform(-tilt_scale, tilt_scale, size=(n, 2))

    def _voronoi_height_fn(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        pts = np.stack([x_arr.ravel(), y_arr.ravel()], axis=-1)

        assert self._voronoi_tree is not None
        dists, idxs = self._voronoi_tree.query(pts, k=2)
        d1 = dists[:, 0]
        d2 = dists[:, 1]
        c1 = idxs[:, 0]

        edge_dist = 0.5 * (d2 - d1)
        z = np.full(pts.shape[0], self._slab_height, dtype=np.float64)

        if self._cell_height_jitter > 0.0:
            rel = pts - self._voronoi_sites[c1]
            z += self._cell_offsets[c1] + np.sum(rel * self._cell_tilts[c1], axis=-1)

        if self._crack_width > 0.0 and self._crack_depth > 0.0:
            half_w = 0.5 * self._crack_width
            t = np.clip(1.0 - edge_dist / max(1e-6, half_w), 0.0, 1.0)
            z -= self._crack_depth * (t * t * (3.0 - 2.0 * t))

        if self._roughness > 0.0:
            p0 = float((self._seed * 17) % 100) * 0.13
            r_noise = (
                0.55 * np.sin(0.19 * pts[:, 0] + p0) * np.cos(0.21 * pts[:, 1] - p0)
                + 0.30 * np.sin(0.43 * pts[:, 0] - 0.37 * pts[:, 1] + 1.7 * p0)
                + 0.15 * np.cos(0.89 * pts[:, 0] + 0.83 * pts[:, 1] - 0.9 * p0)
            )
            z += self._roughness * r_noise

        if abs(self._crater_depth) > 1e-6 and self._crater_radius > 1e-6:
            r = np.hypot(pts[:, 0], pts[:, 1])
            u = np.clip(r / self._crater_radius, 0.0, 1.0)
            bowl = 0.5 * (1.0 + np.cos(math.pi * u))
            z -= self._crater_depth * bowl

        z = z.reshape(x_arr.shape)
        if self._extra_height_fn is not None:
            z = z + _eval_height_fn(self._extra_height_fn, x_arr, y_arr)
        return z


class RockModel(MeshObject):
    """
    Faceted, planar-cleavage rock / stone shard preset.

    Constructed as the exact intersection of randomized cleavage half-spaces around
    a 3-axis ellipsoid using scipy.spatial.HalfspaceIntersection and ConvexHull.
    Always produces a crisp, strictly convex, watertight 2-manifold polyhedron
    suitable for CSG booleans and 3D printing.
    """

    def __init__(
        self,
        size: Union[float, Sequence[float]] = (30.0, 22.0, 20.0),
        num_planes: int = 18,
        angularity: float = 0.5,
        flat_bottom: bool = True,
        taper_top: float = 0.0,
        seed: int = 42,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (128, 122, 115, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        if isinstance(size, (int, float, np.number)):
            s = float(max(MIN_DIMENSION, size))
            self._size: Tuple[float, float, float] = (s, s, s)
        else:
            seq = [float(max(MIN_DIMENSION, v)) for v in size]
            if len(seq) != 3:
                raise ValueError("RockModel 'size' must be a float or a 3-element (sx, sy, sz) sequence.")
            self._size = (seq[0], seq[1], seq[2])

        self._num_planes: int = int(max(6, num_planes))
        self._angularity: float = float(np.clip(angularity, 0.0, 1.0))
        self._flat_bottom: bool = bool(flat_bottom)
        self._taper_top: float = float(np.clip(taper_top, 0.0, 0.85))
        self._seed: int = int(seed)
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._planes_n: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._planes_d: np.ndarray = np.empty((0,), dtype=np.float32)
        self._init_done: bool = False

        super().__init__(name=name or "Rock", color=color, user_data=user_data)
        self._init_done = True
        self.construct_mesh()

    @property
    def size(self) -> Tuple[float, float, float]:
        return self._size

    @property
    def num_planes(self) -> int:
        return self._num_planes

    @property
    def angularity(self) -> float:
        return self._angularity

    @property
    def flat_bottom(self) -> bool:
        return self._flat_bottom

    @property
    def taper_top(self) -> float:
        return self._taper_top

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        if getattr(self, "_init_done", False):
            self.construct_mesh()

    def update_parameters(
        self,
        size: Optional[Union[float, Sequence[float]]] = None,
        num_planes: Optional[int] = None,
        angularity: Optional[float] = None,
        flat_bottom: Optional[bool] = None,
        taper_top: Optional[float] = None,
        seed: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        if size is not None:
            if isinstance(size, (int, float, np.number)):
                s = float(max(MIN_DIMENSION, size))
                self._size = (s, s, s)
            else:
                seq = [float(max(MIN_DIMENSION, v)) for v in size]
                if len(seq) != 3:
                    raise ValueError("RockModel 'size' must be a float or a 3-element sequence.")
                self._size = (seq[0], seq[1], seq[2])
        if num_planes is not None:
            self._num_planes = int(max(6, num_planes))
        if angularity is not None:
            self._angularity = float(np.clip(angularity, 0.0, 1.0))
        if flat_bottom is not None:
            self._flat_bottom = bool(flat_bottom)
        if taper_top is not None:
            self._taper_top = float(np.clip(taper_top, 0.0, 0.85))
        if seed is not None:
            self._seed = int(seed)
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        rng = np.random.default_rng(self._seed)
        rx, ry, rz = self._size[0] * 0.5, self._size[1] * 0.5, self._size[2] * 0.5
        n_planes = self._num_planes

        indices = np.arange(n_planes, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / n_planes)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        theta = golden_angle * indices + rng.uniform(0.0, 2.0 * math.pi)

        dirs = np.stack([
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ], axis=-1)

        jitter_amp = 0.15 + 0.35 * self._angularity
        dirs = dirs + rng.normal(0.0, jitter_amp, size=dirs.shape)
        norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        dirs = dirs / norms

        d_ellip = np.sqrt((rx * dirs[:, 0]) ** 2 + (ry * dirs[:, 1]) ** 2 + (rz * dirs[:, 2]) ** 2)
        cut_min = max(0.55, 1.0 - 0.38 * self._angularity)
        cut_factors = rng.uniform(cut_min, 1.0, size=n_planes)
        d_vals = d_ellip * cut_factors

        if self._taper_top > 0.0:
            upper_mask = dirs[:, 2] > 0.05
            taper_scale = 1.0 - self._taper_top * np.clip(dirs[:, 2], 0.0, 1.0) * 0.65
            d_vals = np.where(upper_mask, d_vals * taper_scale, d_vals)

        box_normals = np.array([
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        ], dtype=np.float64)
        box_d = np.array([rx * 1.2, rx * 1.2, ry * 1.2, ry * 1.2, rz * 1.2, rz * 1.2], dtype=np.float64)

        all_normals = [dirs, box_normals]
        all_d = [d_vals, box_d]

        if self._flat_bottom:
            all_normals.append(np.array([[0.0, 0.0, -1.0]], dtype=np.float64))
            all_d.append(np.array([rz * 0.65], dtype=np.float64))

        normals_cat = np.vstack(all_normals)
        d_cat = np.concatenate(all_d)
        halfspaces = np.hstack([normals_cat, -d_cat[:, None]])

        hs = HalfspaceIntersection(halfspaces, np.zeros(3, dtype=np.float64))
        pts = np.asarray(hs.intersections, dtype=np.float64)
        hull = ConvexHull(pts)

        verts = pts.copy()
        faces = np.asarray(hull.simplices, dtype=np.int32).copy()

        v_min = verts.min(axis=0)
        v_max = verts.max(axis=0)
        extents = np.maximum(v_max - v_min, 1e-6)
        target = np.array(self._size, dtype=np.float64)
        center = 0.5 * (v_min + v_max)
        verts = (verts - center) * (target / extents)

        mesh_centroid = verts.mean(axis=0)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        tri_normals = np.cross(v1 - v0, v2 - v0)
        tri_centers = (v0 + v1 + v2) / 3.0
        dots = np.einsum("ij,ij->i", tri_normals, tri_centers - mesh_centroid)
        flip_mask = dots < 0.0
        if np.any(flip_mask):
            faces[flip_mask] = faces[flip_mask][:, [0, 2, 1]]

        z_min = float(verts[:, 2].min())
        z_max = float(verts[:, 2].max())
        if self._origin_mode == OriginMode.GROUND:
            verts[:, 2] -= z_min
        else:
            verts[:, 2] -= 0.5 * (z_min + z_max)

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
        valid = fn_len[:, 0] > 1e-10
        fn_unit = fn[valid] / fn_len[valid]
        fd = np.einsum("ij,ij->i", fn_unit, v0[valid])
        self._planes_n = fn_unit.astype(np.float32)
        self._planes_d = fd.astype(np.float32)

        self._vertices = verts.astype(np.float32)
        self._faces = faces.astype(np.int32)
        self._mesh_cached = True
        self._mesh_sdf = None
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Exact signed distance for convex polyhedron via half-space planes."""
        p = np.asarray(point, dtype=np.float32)
        is_single = p.ndim == 1
        pts = p.reshape(-1, 3)

        if len(self._planes_n) == 0:
            res = np.zeros(len(pts), dtype=np.float32)
            return float(res[0]) if is_single else res

        signed = pts @ self._planes_n.T - self._planes_d[None, :]
        dist = np.max(signed, axis=-1)
        return float(dist[0]) if is_single else dist


__all__ = [
    "VoronoiSlabModel",
    "RockModel",
]
