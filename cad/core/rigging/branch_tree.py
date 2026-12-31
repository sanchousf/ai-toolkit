"""
Geodesic Voxel Branch Tree (Reeb Graph) & Root-Outward Graph-Guided Template Matcher.

Extracts a pose- and direction-agnostic medial branch tree from any 3D mesh (single
watertight mesh or multi-part assembly) by sweeping geodesic distance shells outward
from a root anchor, then progressively matches a ``RigTemplate`` graph root-outward
via Hungarian assignment so arbitrary branching topologies (multi-armed creatures,
radial "ball of arms", limbs sprouting from other limbs) are detected automatically.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..math import (
    GridScalarField,
    LocalShapeInfo,
    ShapeType,
    classify_local_shape,
    descend_to_medial_ridge,
    multiscale_hessian_shape,
)
from .templates import RigTemplate


@dataclass
class MedialNode:
    """Single connected-component node in a geodesic Reeb-graph branch tree."""

    node_id: int
    shell_idx: int
    dist_mm: float
    center: np.ndarray
    radius_mm: float
    voxel_count: int
    parent_id: Optional[int] = None
    children: List[int] = field(default_factory=list)
    max_descendant_dist: float = 0.0
    tip_node_id: int = -1


class GeodesicBranchTree:
    """Rooted medial branch tree extracted from geodesic distance shells on a voxel grid."""

    def __init__(
        self,
        nodes: Dict[int, MedialNode],
        root_id: int,
        pitch_mm: float,
        *,
        occ: Optional[np.ndarray] = None,
        origin: Optional[np.ndarray] = None,
        edt: Optional[np.ndarray] = None,
    ) -> None:
        self.nodes: Dict[int, MedialNode] = nodes
        self.root_id: int = int(root_id)
        self.pitch_mm: float = float(pitch_mm)
        self.occ: Optional[np.ndarray] = occ
        self.origin: Optional[np.ndarray] = origin
        self.edt: Optional[np.ndarray] = edt
        self._occ_coords: Optional[np.ndarray] = None
        self._occ_kdtree: Optional[cKDTree] = None
        self._edt_out: Optional[np.ndarray] = None
        self._sdf_field: Optional[GridScalarField] = None
        self._node_shapes: Dict[int, LocalShapeInfo] = {}
        self._node_ids: List[int] = sorted(nodes.keys())
        if self._node_ids:
            self._centers = np.vstack([nodes[nid].center for nid in self._node_ids])
            self._kdtree = cKDTree(self._centers)
        else:
            self._centers = np.zeros((0, 3), dtype=np.float64)
            self._kdtree = None

    @property
    def sdf_field(self) -> Optional[GridScalarField]:
        """Lazily constructed continuous voxel SDF (``SDF < 0`` inside, ``> 0`` outside)."""
        if self._sdf_field is not None:
            return self._sdf_field
        if self.occ is None or self.origin is None:
            return None
        if self.edt is not None:
            if self._edt_out is None:
                self._edt_out = ndimage.distance_transform_edt(~self.occ) * self.pitch_mm
            half_p = 0.5 * self.pitch_mm
            sdf_vals = np.where(self.occ, -(self.edt - half_p), self._edt_out - half_p)
            # GeodesicBranchTree voxel (i, j, k) is centered at origin + (i+0.5)*pitch
            self._sdf_field = GridScalarField(
                sdf_vals,
                origin=self.origin + half_p,
                spacing=self.pitch_mm,
                interp_order=1,
            )
        else:
            self._sdf_field = GridScalarField.from_occupancy_sdf(
                self.occ,
                origin=self.origin + 0.5 * self.pitch_mm,
                spacing=self.pitch_mm,
                interp_order=1,
            )
        return self._sdf_field

    def center_point_on_sdf_ridge(
        self,
        point: np.ndarray,
        *,
        tangent: Optional[np.ndarray] = None,
        max_travel_mm: Optional[float] = None,
        sigma: float = 1.1,
        max_iters: int = 18,
    ) -> np.ndarray:
        """
        Center ``point`` onto the local SDF medial ridge (minimum of ``SDF < 0``) via
        constrained gradient descent. When ``tangent`` is provided, motion is restricted
        orthogonal to ``tangent`` so pins center cleanly inside limbs without sliding
        along the bone or jumping across air gaps.
        """
        p = np.asarray(point, dtype=np.float64).reshape(3)
        sdf = self.sdf_field
        if sdf is None or not self.is_inside(p):
            return p.copy()
        cap = float(max_travel_mm) if max_travel_mm is not None else (1.5 * self.pitch_mm)
        res = descend_to_medial_ridge(
            sdf,
            p,
            tangent=tangent,
            sigma=sigma,
            max_iters=max_iters,
            max_travel_mm=cap,
            stay_inside=True,
        )
        cand = res.point
        if not self.is_inside(cand):
            return p.copy()
        if float(sdf.sample(cand, sigma=0.0)) > float(sdf.sample(p, sigma=0.0)) + 1e-3:
            return p.copy()
        return cand

    def classify_point_shape(
        self,
        point: np.ndarray,
        *,
        sigmas: Sequence[float] = (1.1, 2.0),
    ) -> LocalShapeInfo:
        """
        Classify the local 3D geometry around ``point`` using the multi-scale Hessian
        of the interior SDF (``SPHERE``, ``CYLINDER``, ``PLANE``, ``SADDLE``, ``FLAT``),
        returning principal axes and cross-sectional symmetry ratio.
        """
        sdf = self.sdf_field
        if sdf is None:
            return classify_local_shape(np.zeros((3, 3), dtype=np.float64), mode="sdf_valley")
        return multiscale_hessian_shape(sdf, point, sigmas=sigmas, mode="sdf_valley")

    def classify_node_shape(
        self,
        node_id: int,
        *,
        sigmas: Sequence[float] = (1.1, 2.0),
    ) -> LocalShapeInfo:
        """Cached multi-scale Hessian shape classification for ``MedialNode`` ``node_id``."""
        cached = self._node_shapes.get(int(node_id))
        if cached is not None:
            return cached
        nd = self.nodes.get(int(node_id))
        if nd is None:
            return classify_local_shape(np.zeros((3, 3), dtype=np.float64), mode="sdf_valley")
        info = self.classify_point_shape(nd.center, sigmas=sigmas)
        self._node_shapes[int(node_id)] = info
        return info

    def path_shape_coherence(self, path: Sequence[int]) -> float:
        """
        Score in ``[0.0, 1.0]`` measuring how faithfully ``path`` follows a continuous
        cylindrical/planar SDF medial attractor (high when interior steps align with
        local ``CYLINDER`` axes or lie inside ``PLANE`` sheets; low when jumping across
        saddles or cutting perpendicular to a limb axis).
        """
        n = len(path)
        if n < 3 or self.sdf_field is None:
            return 1.0
        # Sample up to 5 evenly spaced interior nodes for speed
        interior = list(range(1, n - 1))
        if len(interior) > 5:
            pick = np.linspace(0, len(interior) - 1, 5).round().astype(int)
            interior = [interior[int(i)] for i in pick]

        scores: List[float] = []
        for idx in interior:
            p_prev = self.nodes[path[idx - 1]].center
            p_next = self.nodes[path[idx + 1]].center
            seg = p_next - p_prev
            sn = float(np.linalg.norm(seg))
            if sn < 1e-6:
                continue
            seg_u = seg / sn
            info = self.classify_node_shape(path[idx])
            if info.curvature_sign <= 0 or info.shape_type == ShapeType.SADDLE:
                scores.append(0.25)
            elif info.shape_type == ShapeType.CYLINDER and info.primary_axis is not None:
                scores.append(float(abs(np.dot(seg_u, info.primary_axis))))
            elif info.shape_type == ShapeType.PLANE and info.plane_normal is not None:
                scores.append(float(1.0 - abs(np.dot(seg_u, info.plane_normal))))
            elif info.shape_type == ShapeType.SPHERE:
                scores.append(0.85)
            else:
                scores.append(0.5)
        return float(np.mean(scores)) if scores else 1.0

    def estimate_branch_bend_normal(
        self,
        path: Sequence[int],
        *,
        ellipticity_threshold: float = 0.80,
    ) -> Optional[np.ndarray]:
        """
        Estimate the natural hinge / flap bend normal of a branch from its Hessian
        cross-section: returns the consensus ``plane_normal`` (narrowest curvature axis)
        when the branch is a ``PLANE`` (e.g. wing/fin/palm) or an elliptical ``CYLINDER``
        (``symmetry_ratio < ellipticity_threshold``), or ``None`` if circular/isotropic.
        """
        if len(path) < 2 or self.sdf_field is None:
            return None
        indices = list(range(1, len(path) - 1)) if len(path) >= 3 else [len(path) - 1]
        if len(indices) > 5:
            pick = np.linspace(0, len(indices) - 1, 5).round().astype(int)
            indices = [indices[int(i)] for i in pick]

        normals: List[np.ndarray] = []
        weights: List[float] = []
        for idx in indices:
            info = self.classify_node_shape(path[idx])
            if info.curvature_sign <= 0 or info.plane_normal is None:
                continue
            if info.shape_type == ShapeType.PLANE:
                normals.append(info.plane_normal)
                weights.append(max(0.2, info.planarity))
            elif info.shape_type == ShapeType.CYLINDER and info.symmetry_ratio < ellipticity_threshold:
                normals.append(info.plane_normal)
                weights.append(max(0.1, 1.0 - info.symmetry_ratio))

        if not normals:
            return None
        # Align signs consistently with the highest-weight normal before averaging
        ref_i = int(np.argmax(weights))
        ref = normals[ref_i]
        acc = np.zeros(3, dtype=np.float64)
        for n_vec, w in zip(normals, weights):
            s = 1.0 if float(np.dot(n_vec, ref)) >= 0.0 else -1.0
            acc += (s * w) * n_vec
        norm = float(np.linalg.norm(acc))
        return (acc / norm) if norm > 1e-6 else None

    def is_inside(self, point: np.ndarray) -> bool:
        """Return True if ``point`` falls inside an occupied mesh voxel."""
        if self.occ is None or self.origin is None:
            return True
        p = np.asarray(point, dtype=np.float64).reshape(3)
        ijk = np.floor((p - self.origin) / self.pitch_mm).astype(int)
        dims = self.occ.shape
        if ijk[0] < 0 or ijk[1] < 0 or ijk[2] < 0 or ijk[0] >= dims[0] or ijk[1] >= dims[1] or ijk[2] >= dims[2]:
            return False
        return bool(self.occ[ijk[0], ijk[1], ijk[2]])

    def distance_outside(self, point: np.ndarray) -> float:
        """Return distance in mm outside the mesh occupancy grid (0.0 if inside)."""
        if self.occ is None or self.origin is None or self.is_inside(point):
            return 0.0
        p = np.asarray(point, dtype=np.float64).reshape(3)
        ijk = np.floor((p - self.origin) / self.pitch_mm).astype(int)
        dims = self.occ.shape
        if ijk[0] < 0 or ijk[1] < 0 or ijk[2] < 0 or ijk[0] >= dims[0] or ijk[1] >= dims[1] or ijk[2] >= dims[2]:
            clamped = self.clamp_point_inside(p)
            return float(np.linalg.norm(p - clamped))
        if self._edt_out is None:
            self._edt_out = ndimage.distance_transform_edt(~self.occ) * self.pitch_mm
        return float(self._edt_out[ijk[0], ijk[1], ijk[2]])

    def clamp_point_inside(self, point: np.ndarray) -> np.ndarray:
        """If ``point`` is outside the mesh occupancy grid, snap it to the nearest interior voxel."""
        p = np.asarray(point, dtype=np.float64).reshape(3)
        if self.occ is None or self.origin is None or self.is_inside(p):
            return p.copy()
        if self._occ_kdtree is None:
            coords = np.argwhere(self.occ)
            if len(coords) == 0:
                return p.copy()
            # Prefer interior voxels (edt > 1 voxel) when available so clamped pins sit inside limbs
            if self.edt is not None:
                e_vals = self.edt[coords[:, 0], coords[:, 1], coords[:, 2]]
                deep = coords[e_vals >= self.pitch_mm * 1.05]
                if len(deep) >= 16:
                    coords = deep
            self._occ_coords = self.origin[None, :] + (coords + 0.5) * self.pitch_mm
            self._occ_kdtree = cKDTree(self._occ_coords)
        if self._occ_coords is None:
            return p.copy()
        _, idx = self._occ_kdtree.query(p)
        return self._occ_coords[int(idx)].copy()

    def nearest_node(self, point: np.ndarray) -> Optional[int]:
        if self._kdtree is None or not self._node_ids:
            return None
        _, idx = self._kdtree.query(np.asarray(point, dtype=np.float64).reshape(3))
        return self._node_ids[int(idx)]

    def path_between(self, anc_id: int, desc_id: int) -> List[int]:
        """Return node IDs from ``anc_id`` down to ``desc_id`` (or empty if not ancestor)."""
        path: List[int] = []
        cur: Optional[int] = desc_id
        while cur is not None:
            path.append(cur)
            if cur == anc_id:
                path.reverse()
                return path
            cur = self.nodes[cur].parent_id
        return []

    def path_arc_points(self, node_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(points (N,3), cumulative_arc_mm (N,))`` along ``node_ids``."""
        if not node_ids:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        pts = np.vstack([self.nodes[nid].center for nid in node_ids])
        if len(pts) == 1:
            return pts, np.array([0.0], dtype=np.float64)
        segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        return pts, cum

    def sample_path_at_fraction(self, node_ids: Sequence[int], frac: float) -> Tuple[np.ndarray, int]:
        """Interpolate a 3D point and nearest ``MedialNode`` ID at arc-length fraction ``frac``."""
        pts, cum = self.path_arc_points(node_ids)
        if len(pts) == 0:
            raise ValueError("Cannot sample empty medial path.")
        if len(pts) == 1 or cum[-1] < 1e-6:
            return pts[0].copy(), int(node_ids[0])
        target = float(np.clip(frac, 0.0, 1.0)) * float(cum[-1])
        idx = int(np.searchsorted(cum, target, side="right")) - 1
        idx = max(0, min(len(pts) - 2, idx))
        seg_len = float(cum[idx + 1] - cum[idx])
        t = (target - float(cum[idx])) / max(1e-9, seg_len)
        pos = (1.0 - t) * pts[idx] + t * pts[idx + 1]
        nearest_nid = int(node_ids[idx if t < 0.5 else idx + 1])
        return pos, nearest_nid


# ----------------------------------------------------------------------
# Step 1: Fast Voxelization + Multi-Part Bridging
# ----------------------------------------------------------------------


def _rasterize_mesh_to_voxels(
    all_v: np.ndarray,
    all_f: np.ndarray,
    resolution: int = 44,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Rasterize mesh vertices and triangles into a padded 3D boolean voxel grid,
    filling closed interiors and bridging disconnected touching/nearby parts.
    """
    bmin = np.min(all_v, axis=0).astype(np.float64)
    bmax = np.max(all_v, axis=0).astype(np.float64)
    ext = np.maximum(bmax - bmin, 1e-3)
    res = max(16, int(resolution))
    pitch = float(np.max(ext)) / float(res - 2)
    origin = bmin - pitch

    dims = np.ceil((bmax - origin) / pitch).astype(int) + 2
    dims = np.maximum(dims, 4)
    occ = np.zeros(tuple(int(d) for d in dims), dtype=bool)

    def _mark_points(pts: np.ndarray) -> None:
        if len(pts) == 0:
            return
        ijk = np.floor((pts - origin[None, :]) / pitch).astype(int)
        ijk = np.clip(ijk, 0, dims[None, :] - 1)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    _mark_points(all_v)

    if len(all_f) > 0:
        v0 = all_v[all_f[:, 0]]
        v1 = all_v[all_f[:, 1]]
        v2 = all_v[all_f[:, 2]]
        _mark_points((v0 + v1 + v2) / 3.0)
        _mark_points(0.5 * (v0 + v1))
        _mark_points(0.5 * (v1 + v2))
        _mark_points(0.5 * (v2 + v0))

        # Subdivide triangles larger than 1.2 * pitch so thin long tubes have zero voxel gaps
        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        max_e = np.maximum(np.maximum(e01, e12), e20)
        big = np.where(max_e > 1.2 * pitch)[0]
        if len(big) > 0:
            max_steps = min(48, max(2, int(np.ceil(float(np.max(max_e[big])) / (0.75 * pitch)))))
            bv0, bv1, bv2 = v0[big], v1[big], v2[big]
            # Vectorized barycentric grid sampling for oversized triangles (e.g. low-poly boxes/limbs)
            us = np.linspace(0.0, 1.0, max_steps + 1)
            for u in us:
                vs = np.linspace(0.0, 1.0 - u, max(1, int(round((1.0 - u) * max_steps)) + 1))
                for v in vs:
                    w = 1.0 - u - v
                    _mark_points(u * bv0 + v * bv1 + w * bv2)

    # Fill closed interiors
    occ = ndimage.binary_fill_holes(occ)

    # Bridge disconnected multi-part assemblies (e.g. separate touching limbs/hands)
    struct26 = np.ones((3, 3, 3), dtype=int)
    labeled, n_comp = ndimage.label(occ, structure=struct26)
    if n_comp > 1:
        # Iteratively connect each smaller component to the main component via a 1-voxel line bridge
        comp_sizes = ndimage.sum(occ, labeled, index=range(1, n_comp + 1))
        main_cid = int(np.argmax(comp_sizes)) + 1
        main_coords = np.argwhere(labeled == main_cid)
        main_tree = cKDTree(main_coords)
        for cid in range(1, n_comp + 1):
            if cid == main_cid:
                continue
            c_coords = np.argwhere(labeled == cid)
            if len(c_coords) == 0:
                continue
            dists, idxs = main_tree.query(c_coords)
            best = int(np.argmin(dists))
            p_from = c_coords[best]
            p_to = main_coords[int(idxs[best])]
            n_steps = max(2, int(np.ceil(float(dists[best]) * 2.0)) + 1)
            ts = np.linspace(0.0, 1.0, n_steps)[:, None]
            line = np.round((1.0 - ts) * p_from[None, :] + ts * p_to[None, :]).astype(int)
            line = np.clip(line, 0, dims[None, :] - 1)
            occ[line[:, 0], line[:, 1], line[:, 2]] = True

    return occ, origin, pitch


# ----------------------------------------------------------------------
# Step 2 & 3: Geodesic Distance Field + Reeb-Graph Branch Tree
# ----------------------------------------------------------------------


def build_geodesic_branch_tree(
    all_v: np.ndarray,
    all_f: np.ndarray,
    *,
    root_point: Optional[np.ndarray] = None,
    resolution: int = 44,
    shell_step_voxels: float = 2.0,
    min_branch_voxels: float = 2.5,
) -> GeodesicBranchTree:
    """
    Build a rooted ``GeodesicBranchTree`` by running 26-neighbor Dijkstra outward from
    ``root_point`` across the voxelized mesh and tracking connected components per shell.
    """
    occ, origin, pitch = _rasterize_mesh_to_voxels(all_v, all_f, resolution=resolution)
    coords = np.argwhere(occ)  # (M, 3)
    if len(coords) == 0:
        return GeodesicBranchTree({}, root_id=0, pitch_mm=pitch)

    M = len(coords)
    dims = occ.shape
    vox_to_idx = np.full(dims, -1, dtype=np.int32)
    vox_to_idx[coords[:, 0], coords[:, 1], coords[:, 2]] = np.arange(M, dtype=np.int32)

    # Interior distance transform (for estimating limb radius & default root)
    edt = ndimage.distance_transform_edt(occ) * pitch
    vox_edt = edt[coords[:, 0], coords[:, 1], coords[:, 2]]

    # Choose root voxel
    if root_point is not None:
        rp = np.asarray(root_point, dtype=np.float64).reshape(3)
        world_centers = origin[None, :] + (coords + 0.5) * pitch
        root_idx = int(np.argmin(np.sum((world_centers - rp[None, :]) ** 2, axis=1)))
    else:
        # Deepest interior voxel closest to mesh centroid
        world_centers = origin[None, :] + (coords + 0.5) * pitch
        centroid = np.mean(world_centers, axis=0)
        d_ctr = np.linalg.norm(world_centers - centroid[None, :], axis=1)
        score = vox_edt - 0.15 * d_ctr
        root_idx = int(np.argmax(score))

    # Build sparse 26-neighbor graph over occupied voxels
    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if (dx, dy, dz) < (0, 0, 0):
                    continue
                w = float(np.sqrt(dx * dx + dy * dy + dz * dz)) * pitch
                nx_c = coords[:, 0] + dx
                ny_c = coords[:, 1] + dy
                nz_c = coords[:, 2] + dz
                valid = (
                    (nx_c >= 0) & (nx_c < dims[0])
                    & (ny_c >= 0) & (ny_c < dims[1])
                    & (nz_c >= 0) & (nz_c < dims[2])
                )
                src = np.where(valid)[0]
                if len(src) == 0:
                    continue
                dst = vox_to_idx[nx_c[src], ny_c[src], nz_c[src]]
                keep = dst >= 0
                if np.any(keep):
                    s_k = src[keep]
                    d_k = dst[keep]
                    rows_list.append(s_k)
                    cols_list.append(d_k)
                    vals_list.append(np.full(len(s_k), w, dtype=np.float64))

    if rows_list:
        r_all = np.concatenate(rows_list)
        c_all = np.concatenate(cols_list)
        v_all = np.concatenate(vals_list)
        graph = coo_matrix((v_all, (r_all, c_all)), shape=(M, M)).tocsr()
        dist_field = dijkstra(graph, directed=False, indices=root_idx)
    else:
        dist_field = np.zeros(M, dtype=np.float64)

    finite = np.isfinite(dist_field)
    if not np.all(finite):
        max_fin = float(np.max(dist_field[finite])) if np.any(finite) else 0.0
        dist_field = np.where(finite, dist_field, max_fin + pitch)

    # Slice into concentric geodesic shells
    step_mm = max(1e-3, float(shell_step_voxels) * pitch)
    shell_ids = np.floor(dist_field / step_mm).astype(np.int32)
    max_shell = int(np.max(shell_ids))

    struct26 = np.ones((3, 3, 3), dtype=int)
    vox_node_grid = np.full(dims, -1, dtype=np.int32)

    nodes: Dict[int, MedialNode] = {}
    shell_to_nodes: Dict[int, List[int]] = {}
    next_nid = 0

    for sh in range(max_shell + 1):
        sh_vox = np.where(shell_ids == sh)[0]
        if len(sh_vox) == 0:
            continue
        sh_coords = coords[sh_vox]
        sh_mask = np.zeros(dims, dtype=bool)
        sh_mask[sh_coords[:, 0], sh_coords[:, 1], sh_coords[:, 2]] = True
        labeled, n_comp = ndimage.label(sh_mask, structure=struct26)

        for cid in range(1, n_comp + 1):
            c_coords = np.argwhere(labeled == cid)
            if len(c_coords) == 0:
                continue
            c_vox_idx = vox_to_idx[c_coords[:, 0], c_coords[:, 1], c_coords[:, 2]]
            c_world = origin[None, :] + (c_coords + 0.5) * pitch
            center = np.mean(c_world, axis=0)
            mean_dist = float(np.mean(dist_field[c_vox_idx]))
            rad = float(np.max(vox_edt[c_vox_idx])) if len(c_vox_idx) > 0 else pitch

            parent_id: Optional[int] = None
            if sh > 0:
                # Find parent component in shell sh-1 with most 26-neighbor contacts
                votes: Dict[int, int] = {}
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            nx_c = c_coords[:, 0] + dx
                            ny_c = c_coords[:, 1] + dy
                            nz_c = c_coords[:, 2] + dz
                            ok = (
                                (nx_c >= 0) & (nx_c < dims[0])
                                & (ny_c >= 0) & (ny_c < dims[1])
                                & (nz_c >= 0) & (nz_c < dims[2])
                            )
                            if not np.any(ok):
                                continue
                            p_nids = vox_node_grid[nx_c[ok], ny_c[ok], nz_c[ok]]
                            p_nids = p_nids[p_nids >= 0]
                            for pn in p_nids:
                                pn_i = int(pn)
                                votes[pn_i] = votes.get(pn_i, 0) + 1
                if votes:
                    parent_id = max(votes.items(), key=lambda kv: kv[1])[0]
                else:
                    # Fallback to nearest node in previous non-empty shell
                    prev_sh = sh - 1
                    while prev_sh >= 0 and not shell_to_nodes.get(prev_sh):
                        prev_sh -= 1
                    if prev_sh >= 0:
                        cands = shell_to_nodes[prev_sh]
                        parent_id = min(cands, key=lambda pid: float(np.linalg.norm(nodes[pid].center - center)))

            nid = next_nid
            next_nid += 1
            nd = MedialNode(
                node_id=nid,
                shell_idx=sh,
                dist_mm=mean_dist,
                center=center,
                radius_mm=rad,
                voxel_count=len(c_coords),
                parent_id=parent_id,
            )
            nodes[nid] = nd
            shell_to_nodes.setdefault(sh, []).append(nid)
            vox_node_grid[c_coords[:, 0], c_coords[:, 1], c_coords[:, 2]] = nid
            if parent_id is not None:
                nodes[parent_id].children.append(nid)

    if not nodes:
        return GeodesicBranchTree({}, root_id=0, pitch_mm=pitch)

    root_nid = shell_to_nodes[0][0] if shell_to_nodes.get(0) else next(iter(nodes))

    # Compute max_descendant_dist & tip_node_id bottom-up, then prune tiny noise stubs
    def _compute_subtree_stats() -> None:
        order: List[int] = []
        q = deque([root_nid])
        while q:
            u = q.popleft()
            order.append(u)
            for ch in nodes[u].children:
                q.append(ch)
        for u in reversed(order):
            nd = nodes[u]
            best_d = nd.dist_mm
            best_tip = u
            for ch in nd.children:
                cnd = nodes[ch]
                if cnd.max_descendant_dist > best_d:
                    best_d = cnd.max_descendant_dist
                    best_tip = cnd.tip_node_id
            nd.max_descendant_dist = best_d
            nd.tip_node_id = best_tip

    _compute_subtree_stats()

    min_branch_mm = float(min_branch_voxels) * pitch
    # Prune short non-primary stubs at bifurcations
    to_remove: Set[int] = set()
    for u, nd in list(nodes.items()):
        if len(nd.children) <= 1 or u in to_remove:
            continue
        # Keep the longest child always; prune sibling stubs shorter than min_branch_mm
        longest_ch = max(nd.children, key=lambda c: nodes[c].max_descendant_dist)
        for ch in list(nd.children):
            if ch == longest_ch:
                continue
            span = nodes[ch].max_descendant_dist - nd.dist_mm
            if span < min_branch_mm:
                # Drop entire stub subtree
                dq = deque([ch])
                while dq:
                    cur = dq.popleft()
                    to_remove.add(cur)
                    for gc in nodes[cur].children:
                        dq.append(gc)
                nd.children.remove(ch)

    for rid in to_remove:
        nodes.pop(rid, None)

    _compute_subtree_stats()
    return GeodesicBranchTree(nodes, root_id=root_nid, pitch_mm=pitch, occ=occ, origin=origin, edt=edt)


# ----------------------------------------------------------------------
# Step 4: Root-Outward Graph-Guided Template Matcher
# ----------------------------------------------------------------------


def _subtree_hint_vector(tpl: RigTemplate, start_key: str) -> np.ndarray:
    """
    Compute the cumulative ``rel_offset`` vector along the primary chain starting at
    ``start_key`` so short connector nodes (clavicle/coxa) still point along the limb.
    """
    vec = np.zeros(3, dtype=np.float64)
    cur: Optional[str] = start_key
    visited: Set[str] = set()
    while cur is not None and cur not in visited:
        visited.add(cur)
        nd = tpl.nodes.get(cur)
        if nd is None:
            break
        if nd.rel_offset is not None:
            vec += np.asarray(nd.rel_offset, dtype=np.float64)
        children = tpl.children_of(cur)
        if len(children) == 1:
            cur = children[0]
        elif len(children) > 1:
            # Midline trunks (side is None) prefer midline continuation (e.g. chest -> neck)
            # over lateral limbs (e.g. chest -> wing_l / arm_l)
            mid_children = [c for c in children if tpl.nodes[c].side is None] if nd.side is None else []
            pool = mid_children if mid_children else children
            cur = max(
                pool,
                key=lambda c: float(np.linalg.norm(tpl.nodes[c].rel_offset)) if tpl.nodes[c].rel_offset else 0.0,
            )
        else:
            break
    return vec


def _linear_chain_from(tpl: RigTemplate, start_key: str) -> List[str]:
    """
    Extract the primary continuation chain starting at ``start_key``:
    follows single children, or when a node branches (e.g., an arm sprouting from an
    elbow), continues along the child most aligned with the incoming chain direction
    while leaving the other children to be matched to secondary bifurcations.
    """
    chain = [start_key]
    cur = start_key
    nd0 = tpl.nodes.get(start_key)
    prev_dir = np.asarray(nd0.rel_offset, dtype=np.float64) if (nd0 and nd0.rel_offset) else np.zeros(3)

    while True:
        children = tpl.children_of(cur)
        if not children:
            break
        if len(children) == 1:
            nxt = children[0]
        else:
            # Pick the child most aligned with prev_dir (only if strongly collinear, else stop chain at fork)
            p_norm = float(np.linalg.norm(prev_dir))
            if p_norm < 1e-6:
                break
            p_u = prev_dir / p_norm
            best_c = None
            best_dot = 0.65
            for c in children:
                c_vec = _subtree_hint_vector(tpl, c)
                c_n = float(np.linalg.norm(c_vec))
                if c_n > 1e-6:
                    d = float(np.dot(p_u, c_vec / c_n))
                    if d > best_dot:
                        best_dot = d
                        best_c = c
            if best_c is None:
                break
            nxt = best_c
        if nxt in chain:
            break
        chain.append(nxt)
        nd_n = tpl.nodes.get(nxt)
        if nd_n and nd_n.rel_offset is not None:
            v = np.asarray(nd_n.rel_offset, dtype=np.float64)
            if float(np.linalg.norm(v)) > 1e-6:
                prev_dir = v
        cur = nxt
    return chain


def _mark_exclusive_limb_nodes(
    tree: GeodesicBranchTree,
    leaf_id: int,
    owner: str,
    claimed_tips: Set[int],
    claimed_limb_nodes: Dict[int, str],
) -> None:
    """
    Mark ``leaf_id`` and its exclusive unshared limb trunk (walking upward until a
    bifurcation with >1 children or the root) as owned by ``owner``.

    This prevents any other template branch from claiming the same limb segment while
    keeping shared body/fork shells traversable for sibling limbs.
    """
    claimed_tips.add(leaf_id)
    cur: Optional[int] = leaf_id
    while cur is not None and cur != tree.root_id:
        nd = tree.nodes[cur]
        if cur != leaf_id and len(nd.children) > 1:
            break
        claimed_limb_nodes[cur] = owner
        cur = nd.parent_id


def _collect_unclaimed_leaf_paths(
    tree: GeodesicBranchTree,
    start_nid: int,
    claimed_tips: Set[int],
    claimed_limb_nodes: Optional[Dict[int, str]] = None,
    *,
    min_len_mm: float = 0.0,
    neighbor_hops: int = 2,
) -> List[List[int]]:
    """
    Collect all paths from ``start_nid`` (and up to ``neighbor_hops`` along the local
    trunk so slight shell-offset at a fork never misses a sprouted side-branch) to
    unclaimed leaf tips in the medial tree.

    Never enters any node already exclusively owned by another limb in
    ``claimed_limb_nodes``, guaranteeing two branches cannot claim the same limb and
    a branch cannot jump across into an already-claimed limb.
    """
    owned = claimed_limb_nodes or {}
    paths: List[List[int]] = []
    seen_tips: Set[int] = set()

    def _dfs(cur: int, path: List[int]) -> None:
        children = [ch for ch in tree.nodes[cur].children if ch not in owned]
        if not children:
            # Only accept true tree leaves (not truncated internal nodes whose children were all claimed)
            if not tree.nodes[cur].children and len(path) >= 2 and cur not in claimed_tips and cur not in seen_tips:
                _, cum = tree.path_arc_points(path)
                if float(cum[-1]) >= min_len_mm:
                    seen_tips.add(cur)
                    paths.append(list(path))
            return
        for ch in children:
            path.append(ch)
            _dfs(ch, path)
            path.pop()

    _dfs(start_nid, [start_nid])

    if neighbor_hops > 0:
        local_anchors: List[int] = []
        visited_local: Set[int] = {start_nid}
        q = deque([(start_nid, 0)])
        while q:
            cur, depth = q.popleft()
            if depth >= neighbor_hops:
                continue
            nd = tree.nodes[cur]
            nbrs = list(nd.children)
            if nd.parent_id is not None:
                nbrs.append(nd.parent_id)
            for nb in nbrs:
                if nb not in visited_local and nb not in owned:
                    visited_local.add(nb)
                    local_anchors.append(nb)
                    q.append((nb, depth + 1))
        for anc in local_anchors:
            _dfs(anc, [anc])

    return paths


def _subtree_max_offset_len(tpl: RigTemplate, start_key: str) -> float:
    """Maximum cumulative ``rel_offset`` length from ``start_key`` to any leaf descendant."""
    nd = tpl.nodes.get(start_key)
    own = max(0.02, float(np.linalg.norm(nd.rel_offset))) if (nd and nd.rel_offset is not None) else 0.12
    children = tpl.children_of(start_key)
    if not children:
        tip_extra = max(0.03, own * 0.5) if (nd and nd.tip_name) else 0.0
        return own + tip_extra
    return own + max(_subtree_max_offset_len(tpl, ch) for ch in children)


def _find_bend_corner_fraction(
    poly_pts: np.ndarray,
    poly_cum: np.ndarray,
    target_frac: float,
    *,
    window_frac: float = 0.16,
    min_angle_deg: float = 25.0,
) -> float:
    """
    If the 3D medial polyline has a sharp geometric bend (turning angle >= ``min_angle_deg``)
    within ``target_frac +/- window_frac``, return the arc-length fraction of the strongest
    bend peak so intermediate joints (knees, elbows, wing bends) snap to real anatomical corners.
    """
    n = len(poly_pts)
    total_l = float(poly_cum[-1]) if n > 0 else 0.0
    if n < 5 or total_l < 1e-6:
        return target_frac

    # Use a 2-step chord stride to ignore 1-voxel stair-stepping jitter
    stride = 2 if n >= 7 else 1
    lo_f = max(0.08, target_frac - window_frac)
    hi_f = min(0.92, target_frac + window_frac)

    best_frac = target_frac
    best_score = 0.0
    min_rad = float(np.deg2rad(min_angle_deg))

    for i in range(stride, n - stride):
        f_i = float(poly_cum[i]) / total_l
        if f_i < lo_f or f_i > hi_f:
            continue
        v_prev = poly_pts[i] - poly_pts[i - stride]
        v_next = poly_pts[i + stride] - poly_pts[i]
        n1 = float(np.linalg.norm(v_prev))
        n2 = float(np.linalg.norm(v_next))
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos_a = float(np.clip(np.dot(v_prev / n1, v_next / n2), -1.0, 1.0))
        ang = float(np.arccos(cos_a))
        if ang >= min_rad:
            # Mildly favor corners closer to target_frac when two bends are similar
            dist_pen = 1.0 - 0.35 * (abs(f_i - target_frac) / max(1e-6, window_frac))
            score = ang * dist_pen
            if score > best_score:
                best_score = score
                best_frac = f_i

    return best_frac


def _sample_limb_polyline(
    tree: GeodesicBranchTree,
    sample_path: Sequence[int],
    frac: float,
    socket_pt: Optional[np.ndarray] = None,
    *,
    snap_to_bend: bool = False,
    center_on_ridge: bool = False,
) -> Tuple[np.ndarray, int]:
    """Sample a 3D point along ``sample_path``, optionally prepending a body socket, snapping to 3D bend corners, and centering onto the SDF medial ridge."""
    sp_pts, sp_cum = tree.path_arc_points(sample_path)
    if socket_pt is not None:
        poly_pts = np.vstack([socket_pt[None, :], sp_pts])
        poly_segs = np.linalg.norm(np.diff(poly_pts, axis=0), axis=1)
        poly_cum = np.concatenate([[0.0], np.cumsum(poly_segs)])
    else:
        poly_pts = sp_pts
        poly_cum = sp_cum

    eff_frac = (
        _find_bend_corner_fraction(poly_pts, poly_cum, frac)
        if snap_to_bend
        else frac
    )
    if socket_pt is None:
        pt_s, nid = tree.sample_path_at_fraction(sample_path, eff_frac)
        tgt = float(np.clip(eff_frac, 0.0, 1.0)) * float(poly_cum[-1])
        i_s = max(0, min(len(poly_pts) - 2, int(np.searchsorted(poly_cum, tgt, side="right")) - 1))
    else:
        tgt = float(np.clip(eff_frac, 0.0, 1.0)) * float(poly_cum[-1])
        i_s = max(0, min(len(poly_pts) - 2, int(np.searchsorted(poly_cum, tgt, side="right")) - 1))
        t_s = (tgt - float(poly_cum[i_s])) / max(1e-9, float(poly_cum[i_s + 1] - poly_cum[i_s]))
        pt_s = (1.0 - t_s) * poly_pts[i_s] + t_s * poly_pts[i_s + 1]
        nid_idx = max(0, min(len(sample_path) - 1, i_s - 1))
        nid = int(sample_path[nid_idx])

    if center_on_ridge and len(poly_pts) >= 2 and 0.0 < eff_frac < 0.98:
        # Use symmetric central tangent (i_s - 1 -> i_s + 1) so bends (e.g. ankle->paw)
        # don't tilt the orthogonal plane upward into a thicker parent segment.
        i_prev = max(0, i_s - 1) if i_s > 0 else 0
        i_next = min(len(poly_pts) - 1, i_s + 1)
        tang = poly_pts[i_next] - poly_pts[i_prev]
        if float(np.linalg.norm(tang)) > 1e-6:
            local_rad = float(tree.nodes[nid].radius_mm) if nid in tree.nodes else tree.pitch_mm
            cap = min(1.0 * tree.pitch_mm, max(0.5 * tree.pitch_mm, 0.5 * local_rad))
            pt_s = tree.center_point_on_sdf_ridge(pt_s, tangent=tang, max_travel_mm=cap)

    return pt_s, nid


def match_template_to_branch_tree(
    tpl: RigTemplate,
    tree: GeodesicBranchTree,
    *,
    existing_landmarks: Optional[Dict[str, np.ndarray]] = None,
    height_mm: float = 100.0,
    symmetry_axis: int = 0,
    symmetry_center: float = 0.0,
    branch_claims_out: Optional[Dict[int, str]] = None,
    branch_shapes_out: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, np.ndarray]:
    """
    Progressively match ``tpl`` onto ``tree`` starting from the root and expanding
    outward along unclaimed branches via Hungarian assignment.

    Each placed pin anchors its children at the corresponding ``MedialNode`` and marks
    its exclusive unshared limb segment as claimed so no two branches ever claim the
    same part of the mesh and no branch jumps onto another limb.
    """
    if not tree.nodes:
        return {}

    placed_pos: Dict[str, np.ndarray] = {}
    placed_nid: Dict[str, int] = {}
    claimed_tips: Set[int] = set()
    claimed_limb_nodes: Dict[int, str] = {}

    if existing_landmarks:
        for k, v in existing_landmarks.items():
            k_low = str(k).strip().lower()
            pos = np.asarray(v, dtype=np.float64).reshape(3)
            placed_pos[k_low] = pos
            nid = tree.nearest_node(pos)
            if nid is not None:
                placed_nid[k_low] = nid

    # Pre-claim leaf tips AND exclusive limb trunks of already-placed terminal limbs
    # (e.g. upper arms, legs, head, abdomen) ONLY when the leaf tip is actually near
    # the placed pin so sibling limbs sharing early body shells remain reachable.
    leaf_ids = [nid for nid, nd in tree.nodes.items() if not nd.children]
    for k, nid in list(placed_nid.items()):
        nd_tpl = tpl.nodes.get(k)
        is_leaf_pin = (nd_tpl is None) or (len(tpl.children_of(k)) == 0)
        if is_leaf_pin and leaf_ids:
            pos_k = placed_pos[k]
            nearest_leaf = min(leaf_ids, key=lambda lid: float(np.linalg.norm(tree.nodes[lid].center - pos_k)))
            if float(np.linalg.norm(tree.nodes[nearest_leaf].center - pos_k)) <= max(3.5 * tree.pitch_mm, 0.20 * float(height_mm)):
                _mark_exclusive_limb_nodes(tree, nearest_leaf, k, claimed_tips, claimed_limb_nodes)

    # Place root(s)
    for rkey in tpl.roots():
        if rkey not in placed_pos:
            root_nd = tree.nodes[tree.root_id]
            placed_pos[rkey] = root_nd.center.copy()
            placed_nid[rkey] = tree.root_id

    # Root-outward BFS over template nodes
    queue = deque(tpl.roots())
    visited_parents: Set[str] = set()
    min_branch_len = max(1.5 * tree.pitch_mm, 0.04 * float(height_mm))

    while queue:
        pkey = queue.popleft()
        if pkey in visited_parents:
            continue
        visited_parents.add(pkey)

        p_nid = placed_nid.get(pkey)
        p_pos = placed_pos.get(pkey)
        if p_nid is None or p_pos is None:
            continue

        all_children = tpl.children_of(pkey)
        # Queue already-placed children so their own unplaced descendants get processed
        unplaced_children: List[str] = []
        for ch in all_children:
            if ch in placed_pos:
                queue.append(ch)
            else:
                unplaced_children.append(ch)

        if not unplaced_children:
            continue

        # Collect candidate unclaimed leaf paths emanating from p_nid
        cand_paths = _collect_unclaimed_leaf_paths(
            tree,
            p_nid,
            claimed_tips,
            claimed_limb_nodes,
            min_len_mm=min_branch_len,
        )

        # Compute direction hints for each unplaced child
        hint_vecs = [_subtree_hint_vector(tpl, ch) for ch in unplaced_children]
        hint_dirs = []
        for hv in hint_vecs:
            hn = float(np.linalg.norm(hv))
            hint_dirs.append(hv / hn if hn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64))

        matched_paths: Dict[int, List[int]] = {}
        if cand_paths:
            # Compute direction vector, arc length, midpoint, and branch fork position for each candidate path
            cand_dirs: List[np.ndarray] = []
            cand_lens: List[float] = []
            cand_mids: List[np.ndarray] = []
            cand_forks: List[np.ndarray] = []
            cand_coherences: List[float] = []
            for path in cand_paths:
                _, cum = tree.path_arc_points(path)
                cand_lens.append(float(cum[-1]))
                cand_coherences.append(tree.path_shape_coherence(path))
                tip_pt = tree.nodes[path[-1]].center
                mid_pt = tree.nodes[path[max(1, len(path) // 2)]].center
                cand_mids.append(mid_pt)
                fork_i = 0
                for pi in range(len(path) - 2, 0, -1):
                    if len(tree.nodes[path[pi]].children) > 1:
                        fork_i = pi
                        break
                cand_forks.append(tree.nodes[path[fork_i]].center)
                v_tip = tip_pt - p_pos
                v_mid = mid_pt - p_pos
                nt = float(np.linalg.norm(v_tip))
                nm = float(np.linalg.norm(v_mid))
                d_vec = (0.6 * (v_tip / max(1e-6, nt))) + (0.4 * (v_mid / max(1e-6, nm)))
                dn = float(np.linalg.norm(d_vec))
                cand_dirs.append(d_vec / dn if dn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64))

            max_cand_len = max(cand_lens) if cand_lens else 1.0
            sym_ax = int(symmetry_axis)
            sym_c = float(symmetry_center)

            cost = np.zeros((len(unplaced_children), len(cand_paths)), dtype=np.float64)
            ang_dots = np.zeros((len(unplaced_children), len(cand_paths)), dtype=np.float64)
            scale_denom = max(1.0, float(height_mm), float(max_cand_len))
            for ci, (ch, hd) in enumerate(zip(unplaced_children, hint_dirs)):
                ch_nd = tpl.nodes[ch]
                ch_side = ch_nd.side
                is_midline = (ch_side is None) and (abs(float(hd[sym_ax])) < 0.25)
                expected_len = _subtree_max_offset_len(tpl, ch) * float(height_mm)

                for pj, (cd, clen, cmid, cfork, ccoh) in enumerate(
                    zip(cand_dirs, cand_lens, cand_mids, cand_forks, cand_coherences)
                ):
                    dot = float(np.clip(np.dot(hd, cd), -1.0, 1.0))
                    ang_dots[ci, pj] = dot
                    c_val = (1.0 - dot) + 0.25 * (1.0 - ccoh)
                    # Prefer branches whose attachment fork is closest to this parent anchor
                    # (normalized by max(height, limb_len) so flat creatures like spiders aren't over-penalized).
                    fork_delta = cfork - p_pos
                    fork_delta_nonlat = fork_delta.copy()
                    if ch_side in ("l", "r"):
                        fork_delta_nonlat[sym_ax] = 0.0
                    fork_dist_frac = float(np.linalg.norm(fork_delta_nonlat)) / scale_denom
                    c_val += 1.2 * fork_dist_frac

                    # Side consistency: left limbs stay strictly on +sym_ax, right limbs strictly on -sym_ax
                    # (prevents a lateral arm/leg/wing from ever claiming a midline head or tail!)
                    lat = float(cmid[sym_ax]) - sym_c
                    lat_tip = float(tree.nodes[cand_paths[pj][-1]].center[sym_ax]) - sym_c
                    if ch_side == "l" and (lat < 0.5 * tree.pitch_mm or lat_tip < 0.5 * tree.pitch_mm):
                        c_val += 3.0
                    elif ch_side == "r" and (lat > -0.5 * tree.pitch_mm or lat_tip > -0.5 * tree.pitch_mm):
                        c_val += 3.0
                    elif is_midline:
                        # Penalize lateral limbs (wings/arms) when matching a midline spine/neck/tail
                        c_val += 2.0 * abs(float(cd[sym_ax]))

                    # Reject tiny stubs (e.g. spider fangs) when full-length limbs are available,
                    # without biasing against slightly shorter valid limbs (e.g. lower vs upper arms).
                    if len(cand_paths) > len(unplaced_children) and expected_len > 0.15 * float(height_mm):
                        len_ratio = clen / max(1e-6, max_cand_len)
                        if len_ratio < 0.50:
                            c_val += 2.0

                    cost[ci, pj] = c_val

            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_j in zip(row_ind, col_ind):
                if ang_dots[r_i, c_j] >= -0.25 and cost[r_i, c_j] < 2.2:
                    matched_paths[int(r_i)] = cand_paths[int(c_j)]

        # Place each child's linear continuation chain along its matched path (or rel_offset fallback)
        for ci, ch in enumerate(unplaced_children):
            chain = _linear_chain_from(tpl, ch)
            path = matched_paths.get(ci)

            if path is not None and len(path) >= 2:
                # Compute normalized cumulative offset fractions along the chain.
                # If the last node in `chain` still has further descendants (e.g., spine -> chest
                # before neck -> head), include the remaining descendant length in `total_l` so
                # the trunk doesn't stretch all the way to the leaf tip!
                last_nd = tpl.nodes[chain[-1]]
                last_children = tpl.children_of(chain[-1])
                has_tip = bool(last_nd.tip_name) and (last_nd.tip_name not in last_children)
                seg_lens: List[float] = []
                for nk in chain:
                    ro = tpl.nodes[nk].rel_offset
                    seg_lens.append(max(0.02, float(np.linalg.norm(ro))) if ro is not None else 0.15)
                if has_tip:
                    tip_mult = 1.0 if len(chain) == 2 else (0.65 if last_nd.side is None else 0.5)
                    seg_lens.append(max(0.03, seg_lens[-1] * tip_mult))
                elif last_children:
                    rem_len = max(_subtree_max_offset_len(tpl, gc) for gc in last_children)
                    seg_lens.append(rem_len)

                cum_l = np.cumsum(seg_lens)
                total_l = float(cum_l[-1]) if len(cum_l) > 0 else 1.0
                fracs = cum_l / max(1e-6, total_l)

                # For midline chains (e.g. spine -> neck -> head, or dorsal goatneck -> goathead),
                # trim any trailing off-midline horn/ear branch BEFORE searching for the base fork
                # so a bilateral horn/ear split at the top of the head is never mistaken for the
                # limb's attachment fork on the torso.
                trimmed_midline_tip = False
                eff_path = path
                is_midline_chain = (
                    last_nd.side is None
                    and abs(float(hint_dirs[ci][int(symmetry_axis)])) < 0.25
                )
                if is_midline_chain and len(eff_path) >= 3:
                    sym_ax_m = int(symmetry_axis)
                    sym_c_m = float(symmetry_center)
                    lat_hi = max(1.6 * tree.pitch_mm, 0.05 * float(height_mm))
                    lat_lo = max(1.2 * tree.pitch_mm, 0.035 * float(height_mm))
                    if abs(float(tree.nodes[eff_path[-1]].center[sym_ax_m]) - sym_c_m) > lat_hi:
                        # Walk back to the last genuinely midline node along the path
                        last_mid = len(eff_path) - 1
                        while (
                            last_mid >= 2
                            and abs(float(tree.nodes[eff_path[last_mid]].center[sym_ax_m]) - sym_c_m) > lat_lo
                        ):
                            last_mid -= 1
                        if (
                            last_mid < len(eff_path) - 1
                            and abs(float(tree.nodes[eff_path[last_mid]].center[sym_ax_m]) - sym_c_m) <= lat_lo
                        ):
                            eff_path = eff_path[: last_mid + 1]
                            trimmed_midline_tip = True

                # For unbranched terminal limbs (e.g. spider legs, arms, wings, tails), start
                # sampling at the limb's actual exclusive fork (last bifurcation on `eff_path`) so
                # the base joint (coxa/shoulder/frontupper) sits at the limb's true attachment
                # rather than inside a shared abdomen or halfway down the leg.
                has_mid_sprout = any(len(tpl.children_of(nk)) > 1 for nk in chain[:-1])
                sample_path = eff_path
                socket_pt: Optional[np.ndarray] = None
                if not last_children and not has_mid_sprout and len(eff_path) >= 3:
                    fork_idx = 0
                    for pi in range(len(eff_path) - 2, 0, -1):
                        if len(tree.nodes[eff_path[pi]].children) > 1:
                            fork_idx = pi
                            break
                    if fork_idx > 0 and len(eff_path) - fork_idx >= 2:
                        sample_path = eff_path[fork_idx:]
                    # If this is a lateral limb (L/R) and sample_path[0] still sits on the
                    # midline trunk fork, step 1 node outward into the lateral limb itself
                    # and prepend a lateral socket point at the fork's height/depth so
                    # frontupper/backupper sits inside the body socket rather than halfway
                    # down the leg.
                    ch_nd0 = tpl.nodes[chain[0]]
                    ch_side0 = ch_nd0.side
                    if ch_side0 in ("l", "r") and not ch_nd0.metadata.get("optional_in_fill") and len(sample_path) >= 3:
                        sym_ax_i = int(symmetry_axis)
                        lat0 = abs(float(tree.nodes[sample_path[0]].center[sym_ax_i]) - float(symmetry_center))
                        p_rad = max(float(tree.nodes[p_nid].radius_mm), 2.5 * tree.pitch_mm)
                        did_vert_sock = False
                        if lat0 < 0.75 * tree.pitch_mm:
                            fork_c = tree.nodes[sample_path[0]].center.copy()
                            entry_c = tree.nodes[sample_path[1]].center.copy()
                            # Vertical body socket for downward-hanging legs (e.g. quadruped legs)
                            if abs(float(entry_c[2] - fork_c[2])) > abs(float(entry_c[sym_ax_i] - fork_c[sym_ax_i])):
                                cand_sock = fork_c.copy()
                                cand_sock[sym_ax_i] = entry_c[sym_ax_i]
                                cand_sock = tree.clamp_point_inside(cand_sock)
                                if abs(float(cand_sock[sym_ax_i]) - float(symmetry_center)) >= 0.75 * tree.pitch_mm:
                                    socket_pt = cand_sock
                                sample_path = sample_path[1:]
                                did_vert_sock = True
                        if not did_vert_sock:
                            # Radial lateral limb whose fork/entry sits far from the parent body (e.g. spider
                            # legs merging near the cephalothorax or wings exiting at the upper chest fork):
                            # anchor at the midline trunk fork when it exits vertically above p_pos (wings/arms),
                            # otherwise anchor at p_pos (spider cephalothorax), aimed toward the limb's mid-curve.
                            fork_pt0 = tree.nodes[sample_path[0]].center
                            use_fork_origin = (
                                lat0 < 0.75 * tree.pitch_mm
                                and float(fork_pt0[2] - p_pos[2]) > 0.5 * p_rad
                            )
                            sock_origin = fork_pt0 if use_fork_origin else p_pos
                            sock_rad = max(
                                float(tree.nodes[sample_path[0]].radius_mm) if use_fork_origin else p_rad,
                                2.5 * tree.pitch_mm,
                            )
                            check_c = tree.nodes[sample_path[1 if lat0 < 0.75 * tree.pitch_mm else 0]].center
                            if float(np.linalg.norm(check_c - sock_origin)) > 1.35 * sock_rad or use_fork_origin:
                                aim_c = tree.nodes[sample_path[max(1, len(sample_path) // 3)]].center
                                dir_xy = aim_c - sock_origin
                                dir_xy[2] = 0.0
                                d_norm = float(np.linalg.norm(dir_xy))
                                if d_norm > 1e-6:
                                    cand_sock = sock_origin + (dir_xy / d_norm) * min(sock_rad * 1.05, 0.45 * d_norm)
                                    cand_sock = tree.clamp_point_inside(cand_sock)
                                    if abs(float(cand_sock[sym_ax_i]) - float(symmetry_center)) >= 0.75 * tree.pitch_mm:
                                        socket_pt = cand_sock
                                        if lat0 < 0.75 * tree.pitch_mm:
                                            sample_path = sample_path[1:]

                # When a lateral socket point was prepended at the limb's true body entry,
                # place chain[0] at fraction 0.0 (the socket) and distribute chain[1:] + tip across (0.0, 1.0].
                if socket_pt is not None and len(seg_lens) > 1:
                    rem = np.cumsum(seg_lens[1:])
                    rem_total = float(rem[-1]) if len(rem) > 0 else 1.0
                    fracs = np.concatenate([[0.0], rem / max(1e-6, rem_total)])

                # Sample strictly along this branch's own medial path (never clamping onto an adjacent branch!)
                # Snap intermediate joints (idx > 0) of multi-joint limbs to sharp 3D bend corners when present.
                for idx_c, nk in enumerate(chain):
                    is_mid_joint = (
                        (idx_c > 0)
                        and (not last_children)
                        and (len(chain) >= 3 or (len(chain) == 2 and has_tip))
                    )
                    pos, nid = _sample_limb_polyline(
                        tree,
                        sample_path,
                        float(fracs[idx_c]),
                        socket_pt,
                        snap_to_bend=is_mid_joint,
                        center_on_ridge=True,
                    )
                    if not tree.is_inside(pos):
                        pos = tree.nodes[nid].center.copy()
                    placed_pos[nk] = pos
                    placed_nid[nk] = nid
                    queue.append(nk)

                if has_tip and last_nd.tip_name:
                    tip_pos, tip_nid = _sample_limb_polyline(tree, sample_path, 1.0, socket_pt)
                    if trimmed_midline_tip and len(sample_path) >= 2:
                        # Advance from the trimmed midline snout node to the mesh front boundary
                        # along the local midline tangent (staying inside the mesh).
                        tang = tree.nodes[sample_path[-1]].center - tree.nodes[sample_path[-2]].center
                        tang[int(symmetry_axis)] = 0.0
                        tn = float(np.linalg.norm(tang))
                        if tn > 1e-6:
                            tang = tang / tn
                            best_p = tip_pos.copy()
                            step = 0.5 * tree.pitch_mm
                            for si in range(1, 14):
                                cand_p = tip_pos + tang * (si * step)
                                if tree.is_inside(cand_p):
                                    best_p = cand_p
                                else:
                                    break
                            tip_pos = best_p
                    if not tree.is_inside(tip_pos):
                        tip_pos = tree.nodes[tip_nid].center.copy()
                    placed_pos[last_nd.tip_name] = tip_pos

                # Claim this branch's leaf tip & exclusive limb trunk when the chain reached a
                # terminal limb, leaving shared body shells & sprouting forks open for children.
                if branch_shapes_out is not None and len(sample_path) >= 2:
                    mid_nid = sample_path[len(sample_path) // 2]
                    mid_shape = tree.classify_node_shape(mid_nid)
                    bend_n = tree.estimate_branch_bend_normal(sample_path)
                    branch_shapes_out[ch] = {
                        "shape_type": mid_shape.shape_type.value,
                        "curvature_sign": int(mid_shape.curvature_sign),
                        "symmetry_ratio": float(mid_shape.symmetry_ratio),
                        "coherence": float(tree.path_shape_coherence(sample_path)),
                        "bend_normal": bend_n.tolist() if bend_n is not None else None,
                    }
                if not last_children:
                    _mark_exclusive_limb_nodes(tree, path[-1], chain[-1], claimed_tips, claimed_limb_nodes)
            else:
                # Fallback: place by rel_offset relative to parent and clamp inside mesh
                nd = tpl.nodes[ch]
                off = np.asarray(nd.rel_offset, dtype=np.float64) * float(height_mm) if nd.rel_offset else np.zeros(3)
                raw_pos = p_pos + off
                was_outside = not tree.is_inside(raw_pos)
                pos = tree.clamp_point_inside(raw_pos)
                if was_outside:
                    pos = tree.center_point_on_sdf_ridge(pos, max_travel_mm=1.0 * tree.pitch_mm)
                placed_pos[ch] = pos
                nid = tree.nearest_node(pos)
                if nid is not None:
                    placed_nid[ch] = nid
                queue.append(ch)

    if branch_claims_out is not None:
        branch_claims_out.clear()
        branch_claims_out.update(claimed_limb_nodes)

    return placed_pos
