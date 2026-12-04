"""
Radial / Concentric-Ring Voronoi Noise Generator (2D & 3D) in Physical Millimeters.

Places Voronoi seed sites in concentric rings + a central hub directly in physical
(x, y) mm space around `center`, and evaluates nearest / second-nearest distances
(d1, d2) in true Euclidean millimeters via scipy.spatial.cKDTree.

This eliminates both polar coordinate stretching (cracks stay uniform width in mm
from center to outer rim) and the r = 0 center singularity.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .base import NoiseGenerator, NoiseOutput, NumericInput


class RadialVoronoiNoise(NoiseGenerator):
    """
    Concentric-ring Voronoi / cellular noise evaluated in true physical (x, y) millimeters.

    Supported `mode` values:
        - "f1": Distance to nearest seed (in physical mm when `physical_units=True`).
        - "f2": Distance to second-nearest seed.
        - "f2_minus_f1": Distance difference (d2 - d1).
        - "edge_dist": Exact perpendicular distance 0.5 * (d2 - d1) to the nearest Voronoi bisector.
        - "cell_id": Deterministic constant value in [0, 1] per Voronoi cell (ideal for stepped plates).
        - "crack": Smooth fracture mask in [0, 1] (1.0 along bisector, 0.0 beyond 0.5 * crack_width).
    """

    VALID_MODES = ("f1", "f2", "f2_minus_f1", "edge_dist", "cell_id", "crack")

    def __init__(
        self,
        max_radius: float = 80.0,
        ring_spacing: float = 15.0,
        arc_spacing: Optional[float] = None,
        ring_radii: Optional[Sequence[float]] = None,
        ring_counts: Optional[Sequence[int]] = None,
        include_hub: bool = True,
        hub_jitter: float = 0.0,
        radial_jitter: float = 0.25,
        angular_jitter: float = 0.35,
        center: Sequence[float] = (0.0, 0.0),
        mode: str = "crack",
        crack_width: float = 2.0,
        physical_units: bool = True,
        z_spacing: Optional[float] = None,
        z_bounds: Tuple[float, float] = (-50.0, 50.0),
        seed: int = 42,
        frequency: float = 1.0,
        amplitude: float = 1.0,
        offset: float = 0.0,
        scale: Optional[float] = None,
    ):
        """
        Args:
            max_radius: Outer radius covered by concentric rings (mm). One extra buffer ring
                is placed beyond `max_radius` so outer-rim cells have crisp exterior boundaries.
            ring_spacing: Radial spacing between concentric rings (mm) when `ring_radii` is None.
            arc_spacing: Target circumferential spacing between seeds along each ring (mm).
                Defaults to `ring_spacing` so outer rings have proportionally more seeds and
                uniform physical stone plate sizes.
            ring_radii: Optional explicit sequence of concentric ring radii (mm).
            ring_counts: Optional explicit seed counts matching `ring_radii` (or auto-scaled if None).
            include_hub: If True (default), places a seed at `center` to eliminate any r=0 pinch.
            hub_jitter: Optional random offset (mm) for the central hub seed.
            radial_jitter: Fractional radial jitter relative to ring spacing (default: 0.25).
            angular_jitter: Fractional angular jitter relative to angular step (default: 0.35).
            center: (cx, cy) center of concentric rings in mm.
            mode: Output mode ("f1", "f2", "f2_minus_f1", "edge_dist", "cell_id", "crack").
            crack_width: Full width of carved fracture groove in mm (when `mode="crack"`).
            physical_units: If True (default), coordinates and distances are evaluated directly
                in physical (x, y) mm. If False, coordinates are scaled by `frequency` first.
            z_spacing: Optional vertical ring-layer spacing (mm) for true 3D Voronoi cells in
                `generate3d(x, y, z)`. When None (default), `generate3d` projects vertically
                from 2D (columnar stone fractures).
            z_bounds: (z_min, z_max) vertical range (mm) when `z_spacing` is set.
            seed: Deterministic integer random seed.
            frequency: Coordinate frequency multiplier (used when `physical_units=False`).
            amplitude: Output amplitude multiplier.
            offset: Constant value added after amplitude scaling.
            scale: Optional wavelength alias (1.0 / frequency).
        """
        super().__init__(
            seed=seed,
            frequency=frequency,
            amplitude=amplitude,
            offset=offset,
            scale=scale,
        )
        m = str(mode).lower().strip()
        if m not in self.VALID_MODES:
            raise ValueError(f"RadialVoronoiNoise mode must be one of {self.VALID_MODES}, got '{mode}'.")

        self.mode: str = m
        self.physical_units: bool = bool(physical_units)
        self.max_radius: float = float(max(1e-3, max_radius))
        self.ring_spacing: float = float(max(1e-3, ring_spacing))
        self.arc_spacing: float = float(max(1e-3, arc_spacing)) if arc_spacing is not None else self.ring_spacing
        self.include_hub: bool = bool(include_hub)
        self.hub_jitter: float = float(max(0.0, hub_jitter))
        self.radial_jitter: float = float(np.clip(radial_jitter, 0.0, 0.48))
        self.angular_jitter: float = float(np.clip(angular_jitter, 0.0, 0.48))
        c_arr = np.asarray(center, dtype=np.float64).reshape(-1)
        self.center: Tuple[float, float] = (float(c_arr[0]), float(c_arr[1]))
        self.crack_width: float = float(max(1e-6, crack_width))
        self.z_spacing: Optional[float] = float(z_spacing) if (z_spacing is not None and z_spacing > 0.0) else None
        self.z_bounds: Tuple[float, float] = (float(z_bounds[0]), float(z_bounds[1]))

        self._ring_radii_arg: Optional[List[float]] = [float(r) for r in ring_radii] if ring_radii is not None else None
        self._ring_counts_arg: Optional[List[int]] = [int(c) for c in ring_counts] if ring_counts is not None else None

        self._sites_2d: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._cell_ids_2d: np.ndarray = np.empty((0,), dtype=np.float64)
        self._tree_2d: Optional[cKDTree] = None

        self._sites_3d: Optional[np.ndarray] = None
        self._cell_ids_3d: Optional[np.ndarray] = None
        self._tree_3d: Optional[cKDTree] = None

        self._build_sites_2d()
        if self.z_spacing is not None:
            self._build_sites_3d()

    @property
    def sites(self) -> np.ndarray:
        """Read-only copy of the (N, 2) concentric-ring seed coordinates in physical (x, y) mm."""
        return self._sites_2d.copy()

    def _generate_ring_points(self, rng: np.random.Generator) -> np.ndarray:
        cx, cy = self.center
        pts: List[Tuple[float, float]] = []

        if self.include_hub:
            if self.hub_jitter > 0.0:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                rad = float(rng.uniform(0.0, self.hub_jitter))
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            else:
                pts.append((cx, cy))

        if self._ring_radii_arg is not None:
            radii = [r for r in self._ring_radii_arg if r > 1e-6]
        else:
            n_rings = max(1, int(math.ceil(self.max_radius / self.ring_spacing)) + 1)
            radii = [self.ring_spacing * (i + 1) for i in range(n_rings)]

        for idx, r in enumerate(radii):
            if self._ring_counts_arg is not None and idx < len(self._ring_counts_arg):
                count = max(3, int(self._ring_counts_arg[idx]))
            else:
                count = max(5, int(round((2.0 * math.pi * r) / self.arc_spacing)))

            d_theta = (2.0 * math.pi) / count
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            local_dr = self.ring_spacing if idx == 0 else max(1e-3, abs(r - radii[idx - 1]))

            for k in range(count):
                r_j = r + float(rng.uniform(-self.radial_jitter, self.radial_jitter)) * local_dr
                r_j = max(0.25 * local_dr, r_j)
                th = phase + k * d_theta + float(rng.uniform(-self.angular_jitter, self.angular_jitter)) * d_theta
                pts.append((cx + r_j * math.cos(th), cy + r_j * math.sin(th)))

        if len(pts) < 2:
            pts.append((cx + self.ring_spacing, cy))
        return np.asarray(pts, dtype=np.float64)

    def _build_sites_2d(self) -> None:
        rng = np.random.default_rng(self.seed)
        self._sites_2d = self._generate_ring_points(rng)
        self._cell_ids_2d = rng.uniform(0.0, 1.0, size=len(self._sites_2d)).astype(np.float64)
        self._tree_2d = cKDTree(self._sites_2d)

    def _build_sites_3d(self) -> None:
        assert self.z_spacing is not None
        rng = np.random.default_rng(self.seed ^ 0x3C6EF372)
        z0, z1 = min(self.z_bounds), max(self.z_bounds)
        n_layers = max(2, int(math.ceil((z1 - z0) / self.z_spacing)) + 2)
        z_levels = np.linspace(z0 - self.z_spacing * 0.5, z1 + self.z_spacing * 0.5, n_layers)

        chunks: List[np.ndarray] = []
        for zl in z_levels:
            xy = self._generate_ring_points(rng)
            z_j = zl + rng.uniform(-self.radial_jitter, self.radial_jitter, size=len(xy)) * self.z_spacing
            chunks.append(np.column_stack([xy, z_j]))

        self._sites_3d = np.vstack(chunks)
        self._cell_ids_3d = rng.uniform(0.0, 1.0, size=len(self._sites_3d)).astype(np.float64)
        self._tree_3d = cKDTree(self._sites_3d)

    def _select_output(self, d1: np.ndarray, d2: np.ndarray, c1: np.ndarray, cell_ids: np.ndarray) -> np.ndarray:
        if self.mode == "f1":
            return d1
        if self.mode == "f2":
            return d2
        if self.mode == "f2_minus_f1":
            return d2 - d1
        if self.mode == "edge_dist":
            return 0.5 * (d2 - d1)
        if self.mode == "cell_id":
            return cell_ids[c1]
        # "crack": smoothstep mask in [0, 1], 1.0 on fracture bisectors, 0.0 beyond 0.5 * crack_width
        edge_dist = 0.5 * (d2 - d1)
        half_w = 0.5 * self.crack_width
        t = np.clip(1.0 - edge_dist / max(1e-6, half_w), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        if self.physical_units:
            qx, qy = x_arr, y_arr
        else:
            qx = x_arr * self.frequency
            qy = y_arr * self.frequency

        pts = np.stack([qx.ravel(), qy.ravel()], axis=-1)
        assert self._tree_2d is not None
        dists, idxs = self._tree_2d.query(pts, k=2)
        raw = self._select_output(dists[:, 0], dists[:, 1], idxs[:, 0], self._cell_ids_2d).reshape(x_arr.shape)
        return self._finalize(raw, is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        if self._tree_3d is None or self._cell_ids_3d is None:
            # Columnar projection from 2D physical radial Voronoi
            return self.generate2d(x_arr, y_arr) if not is_scalar else self.generate2d(float(x_arr), float(y_arr))

        if self.physical_units:
            qx, qy, qz = x_arr, y_arr, z_arr
        else:
            qx = x_arr * self.frequency
            qy = y_arr * self.frequency
            qz = z_arr * self.frequency

        pts = np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=-1)
        dists, idxs = self._tree_3d.query(pts, k=2)
        raw = self._select_output(dists[:, 0], dists[:, 1], idxs[:, 0], self._cell_ids_3d).reshape(x_arr.shape)
        return self._finalize(raw, is_scalar)


__all__ = ["RadialVoronoiNoise"]
