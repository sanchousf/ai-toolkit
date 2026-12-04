"""
Parametric Heightfield Solid Primitive.

Provides HeightfieldModel: a closed, watertight, 2-manifold solid defined by a top
heightfield surface z = height_fn(x, y) over either a Cartesian rectangle ("cartesian")
or a Polar disc / annulus ("polar").
"""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np

from ..common.constants import MIN_DIMENSION
from ..geometry.enums import OriginMode
from ..geometry.object import MeshObject


HeightCallable = Callable[[np.ndarray, np.ndarray], Union[np.ndarray, float]]


def _eval_height_fn(
    fn: HeightCallable,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Evaluate a height function supporting both vectorized numpy arrays and scalar callables."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    try:
        res = fn(x_arr, y_arr)
        arr = np.asarray(res, dtype=np.float64)
        if arr.shape == x_arr.shape:
            return arr
        if arr.ndim == 0:
            return np.full_like(x_arr, float(arr), dtype=np.float64)
        if arr.size == x_arr.size:
            return arr.reshape(x_arr.shape)
    except Exception:
        pass
    out = np.empty_like(x_arr, dtype=np.float64)
    flat_x = x_arr.ravel()
    flat_y = y_arr.ravel()
    flat_out = out.ravel()
    for idx in range(flat_x.size):
        flat_out[idx] = float(fn(float(flat_x[idx]), float(flat_y[idx])))
    return out


class HeightfieldModel(MeshObject):
    """
    Closed, watertight 2-manifold solid defined by a top heightfield surface z = height_fn(x, y)
    over either a Cartesian rectangle ("cartesian") or a Polar disc / annulus ("polar").

    Every perimeter edge is stitched cleanly with shared vertex indices so the output
    is immediately suitable for exact CSG booleans (manifold3d) and 3D printing.
    """

    def __init__(
        self,
        height_fn: Optional[HeightCallable] = None,
        mode: str = "cartesian",
        # Cartesian dimensions
        length: float = 80.0,
        width: float = 80.0,
        nx: int = 48,
        ny: int = 48,
        # Polar dimensions
        radius: float = 50.0,
        inner_radius: float = 0.0,
        radial_segments: int = 24,
        angular_segments: int = 64,
        # Vertical parameters
        base_height: float = 10.0,
        z_bottom: float = 0.0,
        min_thickness: float = 0.5,
        bottom_fn: Optional[HeightCallable] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (145, 140, 132, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self._height_fn: Optional[HeightCallable] = height_fn
        self._bottom_fn: Optional[HeightCallable] = bottom_fn
        mode_clean = str(mode).lower().strip()
        if mode_clean not in ("cartesian", "polar"):
            raise ValueError(f"HeightfieldModel mode must be 'cartesian' or 'polar', got '{mode}'.")
        self._mode: str = mode_clean

        self._length: float = float(max(MIN_DIMENSION, length))
        self._width: float = float(max(MIN_DIMENSION, width))
        self._nx: int = int(max(2, nx))
        self._ny: int = int(max(2, ny))

        self._radius: float = float(max(MIN_DIMENSION, radius))
        self._inner_radius: float = float(max(0.0, min(inner_radius, self._radius - MIN_DIMENSION)))
        self._radial_segments: int = int(max(2, radial_segments))
        self._angular_segments: int = int(max(6, angular_segments))

        self._base_height: float = float(max(MIN_DIMENSION, base_height))
        self._z_bottom: float = float(z_bottom)
        self._min_thickness: float = float(max(MIN_DIMENSION, min_thickness))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._init_done: bool = False

        super().__init__(name=name or "Heightfield", color=color, user_data=user_data)
        self._init_done = True
        self.construct_mesh()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def length(self) -> float:
        return self._length

    @property
    def width(self) -> float:
        return self._width

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def inner_radius(self) -> float:
        return self._inner_radius

    @property
    def base_height(self) -> float:
        return self._base_height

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
        height_fn: Optional[HeightCallable] = None,
        mode: Optional[str] = None,
        length: Optional[float] = None,
        width: Optional[float] = None,
        nx: Optional[int] = None,
        ny: Optional[int] = None,
        radius: Optional[float] = None,
        inner_radius: Optional[float] = None,
        radial_segments: Optional[int] = None,
        angular_segments: Optional[int] = None,
        base_height: Optional[float] = None,
        z_bottom: Optional[float] = None,
        min_thickness: Optional[float] = None,
        bottom_fn: Optional[HeightCallable] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        if height_fn is not None:
            self._height_fn = height_fn
        if bottom_fn is not None:
            self._bottom_fn = bottom_fn
        if mode is not None:
            m = str(mode).lower().strip()
            if m not in ("cartesian", "polar"):
                raise ValueError(f"HeightfieldModel mode must be 'cartesian' or 'polar', got '{mode}'.")
            self._mode = m
        if length is not None:
            self._length = float(max(MIN_DIMENSION, length))
        if width is not None:
            self._width = float(max(MIN_DIMENSION, width))
        if nx is not None:
            self._nx = int(max(2, nx))
        if ny is not None:
            self._ny = int(max(2, ny))
        if radius is not None:
            self._radius = float(max(MIN_DIMENSION, radius))
        if inner_radius is not None:
            self._inner_radius = float(max(0.0, min(inner_radius, self._radius - MIN_DIMENSION)))
        if radial_segments is not None:
            self._radial_segments = int(max(2, radial_segments))
        if angular_segments is not None:
            self._angular_segments = int(max(6, angular_segments))
        if base_height is not None:
            self._base_height = float(max(MIN_DIMENSION, base_height))
        if z_bottom is not None:
            self._z_bottom = float(z_bottom)
        if min_thickness is not None:
            self._min_thickness = float(max(MIN_DIMENSION, min_thickness))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def _evaluate_surfaces(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate (z_top, z_bot) arrays with minimum thickness clamping."""
        if self._bottom_fn is not None:
            z_bot = _eval_height_fn(self._bottom_fn, x, y)
        else:
            z_bot = np.full_like(x, self._z_bottom, dtype=np.float64)

        if self._height_fn is not None:
            z_top = _eval_height_fn(self._height_fn, x, y)
        else:
            z_top = z_bot + self._base_height

        z_top = np.maximum(z_top, z_bot + self._min_thickness)
        return z_top, z_bot

    def _build_cartesian(self) -> Tuple[np.ndarray, np.ndarray]:
        nx, ny = self._nx, self._ny
        xs = np.linspace(-self._length * 0.5, self._length * 0.5, nx + 1, dtype=np.float64)
        ys = np.linspace(-self._width * 0.5, self._width * 0.5, ny + 1, dtype=np.float64)
        X, Y = np.meshgrid(xs, ys)  # shape (ny + 1, nx + 1)

        Z_top, Z_bot = self._evaluate_surfaces(X, Y)
        top_verts = np.stack([X.ravel(), Y.ravel(), Z_top.ravel()], axis=-1)
        n_top = len(top_verts)

        # Top surface faces (+Z outward)
        j_idx = np.arange(ny, dtype=np.int32)[:, None]
        i_idx = np.arange(nx, dtype=np.int32)[None, :]
        v00 = (j_idx * (nx + 1) + i_idx).ravel()
        v10 = v00 + 1
        v01 = v00 + (nx + 1)
        v11 = v01 + 1
        top_faces = np.vstack([
            np.stack([v00, v10, v11], axis=-1),
            np.stack([v00, v11, v01], axis=-1),
        ])

        # CCW perimeter indices on top grid
        perim_top: List[int] = []
        for i in range(nx):
            perim_top.append(i)  # j = 0
        for j in range(ny):
            perim_top.append(j * (nx + 1) + nx)  # i = nx
        for i in range(nx, 0, -1):
            perim_top.append(ny * (nx + 1) + i)  # j = ny
        for j in range(ny, 0, -1):
            perim_top.append(j * (nx + 1))  # i = 0
        perim_top_arr = np.asarray(perim_top, dtype=np.int32)
        P = len(perim_top_arr)

        if self._bottom_fn is not None:
            bot_verts = np.stack([X.ravel(), Y.ravel(), Z_bot.ravel()], axis=-1)
            verts = np.vstack([top_verts, bot_verts])
            bot_faces = np.vstack([
                np.stack([n_top + v00, n_top + v11, n_top + v10], axis=-1),
                np.stack([n_top + v00, n_top + v01, n_top + v11], axis=-1),
            ])
            perim_bot_arr = n_top + perim_top_arr
        else:
            # Flat bottom: only perimeter vertices + 1 center vertex (watertight, fewer tris)
            bot_ring_verts = np.stack([
                top_verts[perim_top_arr, 0],
                top_verts[perim_top_arr, 1],
                np.full(P, self._z_bottom, dtype=np.float64),
            ], axis=-1)
            bot_center_vert = np.array([[0.0, 0.0, self._z_bottom]], dtype=np.float64)
            verts = np.vstack([top_verts, bot_ring_verts, bot_center_vert])
            perim_bot_arr = np.arange(n_top, n_top + P, dtype=np.int32)
            bc_idx = n_top + P
            k = np.arange(P, dtype=np.int32)
            kn = (k + 1) % P
            bot_faces = np.stack([np.full(P, bc_idx, dtype=np.int32), perim_bot_arr[kn], perim_bot_arr[k]], axis=-1)

        # Side walls stitching CCW perimeter
        k = np.arange(P, dtype=np.int32)
        kn = (k + 1) % P
        t0 = perim_top_arr[k]
        t1 = perim_top_arr[kn]
        b0 = perim_bot_arr[k]
        b1 = perim_bot_arr[kn]
        side_faces = np.vstack([
            np.stack([b0, b1, t1], axis=-1),
            np.stack([b0, t1, t0], axis=-1),
        ])

        faces = np.vstack([top_faces, bot_faces, side_faces]).astype(np.int32)
        return verts.astype(np.float32), faces

    def _build_polar(self) -> Tuple[np.ndarray, np.ndarray]:
        nr = self._radial_segments
        na = self._angular_segments
        thetas = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False, dtype=np.float64)
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)
        j = np.arange(na, dtype=np.int32)
        jn = (j + 1) % na

        if self._inner_radius <= 0.0:
            # Solid disc: center apex + nr concentric rings
            radii = np.linspace(self._radius / nr, self._radius, nr, dtype=np.float64)
            R, C = np.meshgrid(radii, cos_t, indexing="ij")  # (nr, na)
            _, S = np.meshgrid(radii, sin_t, indexing="ij")
            X_rings = R * C
            Y_rings = R * S

            X_all = np.concatenate([[0.0], X_rings.ravel()])
            Y_all = np.concatenate([[0.0], Y_rings.ravel()])
            Z_top, Z_bot = self._evaluate_surfaces(X_all, Y_all)

            top_verts = np.stack([X_all, Y_all, Z_top], axis=-1)
            n_top = len(top_verts)

            # Center fan (+Z outward)
            ring1 = 1 + j
            ring1_n = 1 + jn
            top_faces_list: List[np.ndarray] = [
                np.stack([np.zeros(na, dtype=np.int32), ring1, ring1_n], axis=-1)
            ]
            # Concentric quads (+Z outward)
            for i in range(nr - 1):
                r0 = 1 + i * na
                r1 = 1 + (i + 1) * na
                v00 = r0 + j
                v10 = r1 + j
                v11 = r1 + jn
                v01 = r0 + jn
                top_faces_list.append(np.stack([v00, v10, v11], axis=-1))
                top_faces_list.append(np.stack([v00, v11, v01], axis=-1))
            top_faces = np.vstack(top_faces_list)

            outer_top = 1 + (nr - 1) * na + j
            outer_top_n = 1 + (nr - 1) * na + jn

            if self._bottom_fn is not None:
                bot_verts = np.stack([X_all, Y_all, Z_bot], axis=-1)
                verts = np.vstack([top_verts, bot_verts])
                # Reverse winding of top_faces for bottom (-Z outward)
                bot_faces = (top_faces + n_top)[:, [0, 2, 1]]
                outer_bot = n_top + outer_top
                outer_bot_n = n_top + outer_top_n
            else:
                # Flat bottom: outer ring + center vertex
                outer_x = self._radius * cos_t
                outer_y = self._radius * sin_t
                bot_ring_verts = np.stack([outer_x, outer_y, np.full(na, self._z_bottom, dtype=np.float64)], axis=-1)
                bot_center_vert = np.array([[0.0, 0.0, self._z_bottom]], dtype=np.float64)
                verts = np.vstack([top_verts, bot_ring_verts, bot_center_vert])
                outer_bot = n_top + j
                outer_bot_n = n_top + jn
                bc_idx = n_top + na
                bot_faces = np.stack([np.full(na, bc_idx, dtype=np.int32), outer_bot_n, outer_bot], axis=-1)

            side_faces = np.vstack([
                np.stack([outer_bot, outer_bot_n, outer_top_n], axis=-1),
                np.stack([outer_bot, outer_top_n, outer_top], axis=-1),
            ])
            faces = np.vstack([top_faces, bot_faces, side_faces]).astype(np.int32)
            return verts.astype(np.float32), faces

        # Annular ring: inner_radius -> radius (nr + 1 concentric rings)
        radii = np.linspace(self._inner_radius, self._radius, nr + 1, dtype=np.float64)
        R, C = np.meshgrid(radii, cos_t, indexing="ij")  # (nr + 1, na)
        _, S = np.meshgrid(radii, sin_t, indexing="ij")
        X_all = (R * C).ravel()
        Y_all = (R * S).ravel()
        Z_top, Z_bot = self._evaluate_surfaces(X_all, Y_all)

        top_verts = np.stack([X_all, Y_all, Z_top], axis=-1)
        n_top = len(top_verts)

        top_faces_list = []
        for i in range(nr):
            r0 = i * na
            r1 = (i + 1) * na
            v00 = r0 + j
            v10 = r1 + j
            v11 = r1 + jn
            v01 = r0 + jn
            top_faces_list.append(np.stack([v00, v10, v11], axis=-1))
            top_faces_list.append(np.stack([v00, v11, v01], axis=-1))
        top_faces = np.vstack(top_faces_list)

        inner_top = j
        inner_top_n = jn
        outer_top = nr * na + j
        outer_top_n = nr * na + jn

        if self._bottom_fn is not None:
            bot_verts = np.stack([X_all, Y_all, Z_bot], axis=-1)
            verts = np.vstack([top_verts, bot_verts])
            bot_faces = (top_faces + n_top)[:, [0, 2, 1]]
            inner_bot = n_top + inner_top
            inner_bot_n = n_top + inner_top_n
            outer_bot = n_top + outer_top
            outer_bot_n = n_top + outer_top_n
        else:
            # Flat annular bottom: inner ring + outer ring
            bot_in_verts = np.stack([
                self._inner_radius * cos_t,
                self._inner_radius * sin_t,
                np.full(na, self._z_bottom, dtype=np.float64),
            ], axis=-1)
            bot_out_verts = np.stack([
                self._radius * cos_t,
                self._radius * sin_t,
                np.full(na, self._z_bottom, dtype=np.float64),
            ], axis=-1)
            verts = np.vstack([top_verts, bot_in_verts, bot_out_verts])
            inner_bot = n_top + j
            inner_bot_n = n_top + jn
            outer_bot = n_top + na + j
            outer_bot_n = n_top + na + jn
            bot_faces = np.vstack([
                np.stack([inner_bot, outer_bot_n, outer_bot], axis=-1),
                np.stack([inner_bot, inner_bot_n, outer_bot_n], axis=-1),
            ])

        outer_side = np.vstack([
            np.stack([outer_bot, outer_bot_n, outer_top_n], axis=-1),
            np.stack([outer_bot, outer_top_n, outer_top], axis=-1),
        ])
        inner_side = np.vstack([
            np.stack([inner_bot, inner_top_n, inner_bot_n], axis=-1),
            np.stack([inner_bot, inner_top, inner_top_n], axis=-1),
        ])

        faces = np.vstack([top_faces, bot_faces, outer_side, inner_side]).astype(np.int32)
        return verts.astype(np.float32), faces

    def construct_mesh(self) -> None:
        if self._mode == "polar":
            verts, faces = self._build_polar()
        else:
            verts, faces = self._build_cartesian()

        if len(verts) > 0:
            z_min = float(np.min(verts[:, 2]))
            z_max = float(np.max(verts[:, 2]))
            if self._origin_mode == OriginMode.GROUND:
                verts[:, 2] -= z_min
            else:
                verts[:, 2] -= 0.5 * (z_min + z_max)

        self._vertices = verts
        self._faces = faces
        self._mesh_cached = True
        self._mesh_sdf = None
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Evaluate exact triangle-mesh signed distance in local coordinates."""
        if self._mesh_sdf is None:
            from ..sdf import TriangleMeshSDF
            self._mesh_sdf = TriangleMeshSDF(self._vertices, self._faces)
        return self._mesh_sdf.evaluate(point)


__all__ = [
    "HeightCallable",
    "HeightfieldModel",
]
