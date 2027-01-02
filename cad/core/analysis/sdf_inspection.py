"""
Realtime 3D Signed Distance Field (SDF) Inspection & Visualization Engine.

Generates OpenGL-ready geometry batches (opaque/transparent 3D voxel heatmaps,
3D grid point clouds, gradient-descent streamlines toward local minima,
marching-cubes isosurfaces in opaque/transparent/wireframe styles, 2D cross-section
heatmap + iso-contours, and Hessian local-minima markers) for any ``MeshObject``,
``ObjectGroup``, ``SDFObject``, or ``SDFGroup`` with smart caching for realtime
animation playback.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ..math import GridScalarField, ShapeType, classify_local_shape


class SDFDisplayMode(str, Enum):
    """Supported SDF visualization modes in the SDF Inspection panel."""

    OPAQUE_3D_HEATMAP = "Opaque 3D Heatmap"
    TRANSPARENT_3D_HEATMAP = "Transparent 3D Heatmap"
    GRID_POINTS = "3D Grid Points"
    STREAMLINES = "3D Streamlines (to Minima)"
    ISO_OPAQUE = "Isosurfaces (Opaque)"
    ISO_TRANSPARENT = "Isosurfaces (Transparent)"
    ISO_WIREFRAME = "Isosurfaces (Wireframe)"
    SLICE_2D_HEATMAP = "2D Slice Heatmap + Contours"


@dataclass
class SDFInspectionConfig:
    """User-configurable parameters for live SDF visualization."""

    enabled: bool = False
    mode: SDFDisplayMode = SDFDisplayMode.SLICE_2D_HEATMAP
    resolution: int = 28
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    opacity: float = 0.35
    opaque_threshold_enabled: bool = False
    opaque_threshold: float = -2.0
    iso_levels: int = 4
    point_size: float = 4.0
    hessian_point_size: float = 7.0
    streamline_stride: float = 3.0
    slice_with_live_slicer: bool = True
    hide_original_mesh: bool = False
    show_hessian_minima: bool = False


@dataclass
class SDFRenderData:
    """Pre-built OpenGL vertex/color buffers for a single SDF inspection frame."""

    opaque_tri_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    opaque_tri_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    trans_tri_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    trans_tri_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    line_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    line_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    point_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    point_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    point_size: float = 4.0
    # Highlight markers (e.g. Hessian minima / streamline endpoints) drawn larger
    marker_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    marker_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    marker_size: float = 7.0
    # Unclipped cross-section cap triangles drawn directly on the Live Slicer cut plane
    cap_opaque_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    cap_opaque_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    cap_trans_verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    cap_trans_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    actual_min: float = -10.0
    actual_max: float = 10.0
    effective_min: float = -10.0
    effective_max: float = 10.0
    target_name: str = ""
    grid_shape: Tuple[int, int, int] = (0, 0, 0)
    build_ms: float = 0.0
    slice_with_live_slicer: bool = True
    is_2d_slice: bool = False


def sdf_value_to_rgba(
    values: np.ndarray,
    vmin: float,
    vmax: float,
    *,
    alpha: float = 1.0,
    opaque_threshold: Optional[float] = None,
) -> np.ndarray:
    """
    Map SDF scalar values ``(N,)`` to diverging scientific RGBA ``(N, 4)`` float32 colors:
      - Negative (inside): deep indigo -> royal blue -> bright cyan -> white at ``0.0``
      - Positive (outside): white at ``0.0`` -> warm amber -> orange -> crimson

    When ``opaque_threshold`` is set, values ``<= opaque_threshold`` become fully opaque
    (``alpha = 1.0``), while values above use ``alpha``.
    """
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(vals)
    rgba = np.zeros((n, 4), dtype=np.float32)
    if n == 0:
        return rgba

    lo = float(min(vmin, vmax))
    hi = float(max(vmin, vmax))
    if hi - lo < 1e-6:
        hi = lo + 1.0

    # Diverging ramp anchored at 0.0 when 0 lies inside [lo, hi], else linear over [lo, hi]
    neg_span = max(abs(lo), 1e-6) if lo < 0.0 else 1.0
    pos_span = max(abs(hi), 1e-6) if hi > 0.0 else 1.0

    is_neg = vals < 0.0
    rgb = np.zeros((n, 3), dtype=np.float64)

    if np.any(is_neg):
        # t in [0, 1]: 0 at surface (0.0), 1 at deepest interior (lo)
        t = np.clip(-vals[is_neg] / neg_span, 0.0, 1.0)
        # 0.0 -> white (0.95, 0.98, 1.0), 0.45 -> cyan (0.10, 0.80, 0.95), 1.0 -> deep indigo (0.12, 0.12, 0.65)
        low_m = t <= 0.45
        t1 = np.clip(t / 0.45, 0.0, 1.0)
        t2 = np.clip((t - 0.45) / 0.55, 0.0, 1.0)
        r = np.where(low_m, 0.95 * (1.0 - t1) + 0.10 * t1, 0.10 * (1.0 - t2) + 0.14 * t2)
        g = np.where(low_m, 0.98 * (1.0 - t1) + 0.80 * t1, 0.80 * (1.0 - t2) + 0.12 * t2)
        b = np.where(low_m, 1.00 * (1.0 - t1) + 0.95 * t1, 0.95 * (1.0 - t2) + 0.68 * t2)
        rgb[is_neg, 0] = r
        rgb[is_neg, 1] = g
        rgb[is_neg, 2] = b

    if np.any(~is_neg):
        t = np.clip(vals[~is_neg] / pos_span, 0.0, 1.0)
        # 0.0 -> white (1.0, 0.97, 0.93), 0.45 -> warm amber (1.0, 0.68, 0.15), 1.0 -> crimson (0.82, 0.10, 0.12)
        low_m = t <= 0.45
        t1 = np.clip(t / 0.45, 0.0, 1.0)
        t2 = np.clip((t - 0.45) / 0.55, 0.0, 1.0)
        r = np.where(low_m, 1.00 * (1.0 - t1) + 1.00 * t1, 1.00 * (1.0 - t2) + 0.82 * t2)
        g = np.where(low_m, 0.97 * (1.0 - t1) + 0.68 * t1, 0.68 * (1.0 - t2) + 0.10 * t2)
        b = np.where(low_m, 0.93 * (1.0 - t1) + 0.15 * t1, 0.15 * (1.0 - t2) + 0.12 * t2)
        rgb[~is_neg, 0] = r
        rgb[~is_neg, 1] = g
        rgb[~is_neg, 2] = b

    rgba[:, :3] = rgb.astype(np.float32)
    base_a = float(np.clip(alpha, 0.02, 1.0))
    if opaque_threshold is not None:
        thr = float(opaque_threshold)
        rgba[:, 3] = np.where(vals <= thr, 1.0, base_a).astype(np.float32)
    else:
        rgba[:, 3] = base_a
    return rgba


def _collect_target_meshes_and_fingerprint(
    target: Any,
    transform: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Tuple[Any, ...], str]:
    """Extract exact world-space ``(verts, faces)`` matching ``gl_preview.py`` and an animation-aware fingerprint."""
    from ..spatial.raycast import collect_leaf_mesh_objects

    t_name = str(getattr(target, "name", type(target).__name__))
    leaves = collect_leaf_mesh_objects(target, parent_transform=transform)
    mesh_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    fp_parts: List[Any] = [id(target)]

    for leaf_obj, parent_mat, _ in leaves:
        verts = getattr(leaf_obj, "vertices", None)
        faces = getattr(leaf_obj, "faces", None)
        if verts is None or len(verts) == 0:
            continue
        v_arr = np.asarray(verts, dtype=np.float64)
        if parent_mat is not None:
            p_mat = np.asarray(parent_mat, dtype=np.float64)
            if p_mat.shape == (4, 4) and not np.allclose(p_mat, np.eye(4)):
                v_arr = (v_arr @ p_mat[:3, :3].T) + p_mat[:3, 3]
        f_arr = (
            np.asarray(faces, dtype=np.int32)
            if (faces is not None and len(faces) > 0)
            else np.zeros((0, 3), dtype=np.int32)
        )
        mesh_pairs.append((v_arr, f_arr))
        step = max(1, len(v_arr) // 4)
        samp = np.round(v_arr[::step][:4], 3).tobytes()
        fp_parts.append((len(v_arr), len(f_arr), samp))

    return mesh_pairs, tuple(fp_parts), t_name


def _rasterize_mesh_to_occupancy(
    all_v: np.ndarray,
    all_f: np.ndarray,
    resolution: int = 28,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact Z-column scanline parity voxelization of a triangle mesh into a padded 3D
    boolean occupancy grid.

    Unlike fixed-subdivision triangle point sampling (which leaves pinholes on large
    low-poly faces like Cube/Cylinder/Cone/Capsule and causes ``binary_fill_holes`` to
    leak and produce positive interior SDFs), vertical-ray parity tests every voxel
    column analytically against every non-vertical triangle — watertight at all
    resolutions ``16..128`` with zero artificial bridges between disconnected parts.
    """
    from scipy.ndimage import binary_fill_holes

    bmin = np.min(all_v, axis=0).astype(np.float64)
    bmax = np.max(all_v, axis=0).astype(np.float64)
    ext = np.maximum(bmax - bmin, 1e-3)
    res = max(12, min(128, int(resolution)))
    pitch = float(np.max(ext)) / float(max(8, res - 2))
    origin = bmin - pitch

    dims = np.maximum(np.ceil((bmax - origin) / pitch).astype(int) + 2, 4)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    if len(all_f) == 0:
        occ = np.zeros((nx, ny, nz), dtype=bool)
        ijk = np.clip(np.floor((all_v - origin[None, :]) / pitch).astype(int), 0, dims[None, :] - 1)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        return np.asarray(binary_fill_holes(occ), dtype=bool), origin, pitch

    # Voxel center X, Y coordinates with tiny irrational jitter so vertical rays
    # never strike exact shared triangle edges or vertices (eliminates double-hits).
    cx = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * pitch + 1.37e-5 * pitch
    cy = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * pitch + 2.71e-5 * pitch
    z0_center = origin[2] + 0.5 * pitch

    v0 = all_v[all_f[:, 0]]
    v1 = all_v[all_f[:, 1]]
    v2 = all_v[all_f[:, 2]]

    e1x = v1[:, 0] - v0[:, 0]
    e1y = v1[:, 1] - v0[:, 1]
    e2x = v2[:, 0] - v0[:, 0]
    e2y = v2[:, 1] - v0[:, 1]
    det = e1x * e2y - e2x * e1y

    valid_tri = np.abs(det) > 1e-12
    flips = np.zeros((nx, ny, nz), dtype=np.int32)

    tri_indices = np.where(valid_tri)[0]
    if len(tri_indices) > 0:
        inv_det = 1.0 / det[tri_indices]
        v0_v = v0[tri_indices]
        v1_v = v1[tri_indices]
        v2_v = v2[tri_indices]
        e1x_v = e1x[tri_indices]
        e1y_v = e1y[tri_indices]
        e2x_v = e2x[tri_indices]
        e2y_v = e2y[tri_indices]

        tri_xmin = np.minimum(v0_v[:, 0], np.minimum(v1_v[:, 0], v2_v[:, 0]))
        tri_xmax = np.maximum(v0_v[:, 0], np.maximum(v1_v[:, 0], v2_v[:, 0]))
        tri_ymin = np.minimum(v0_v[:, 1], np.minimum(v1_v[:, 1], v2_v[:, 1]))
        tri_ymax = np.maximum(v0_v[:, 1], np.maximum(v1_v[:, 1], v2_v[:, 1]))

        ix0_arr = np.maximum(0, np.searchsorted(cx, tri_xmin, side="left"))
        ix1_arr = np.minimum(nx, np.searchsorted(cx, tri_xmax, side="right"))
        iy0_arr = np.maximum(0, np.searchsorted(cy, tri_ymin, side="left"))
        iy1_arr = np.minimum(ny, np.searchsorted(cy, tri_ymax, side="right"))

        for k in range(len(tri_indices)):
            ix0, ix1 = int(ix0_arr[k]), int(ix1_arr[k])
            iy0, iy1 = int(iy0_arr[k]), int(iy1_arr[k])
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            px = cx[ix0:ix1][:, None] - v0_v[k, 0]
            py = cy[iy0:iy1][None, :] - v0_v[k, 1]
            id_k = inv_det[k]
            u = (px * e2y_v[k] - py * e2x_v[k]) * id_k
            v = (e1x_v[k] * py - e1y_v[k] * px) * id_k
            hit = (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)
            if not np.any(hit):
                continue
            hi_x, hi_y = np.where(hit)
            u_h = u[hi_x, hi_y]
            v_h = v[hi_x, hi_y]
            w_h = 1.0 - u_h - v_h
            z_hit = w_h * v0_v[k, 2] + u_h * v1_v[k, 2] + v_h * v2_v[k, 2]
            iz = np.ceil((z_hit - z0_center) / pitch).astype(np.int32)
            iz = np.clip(iz, 0, nz)
            in_z = iz < nz
            if np.any(in_z):
                np.add.at(flips, (ix0 + hi_x[in_z], iy0 + hi_y[in_z], iz[in_z]), 1)

    occ = (np.cumsum(flips, axis=2) & 1) != 0

    # Fallback for open / zero-thickness non-watertight shells
    if not np.any(occ):
        ijk = np.clip(np.floor((all_v - origin[None, :]) / pitch).astype(int), 0, dims[None, :] - 1)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        occ = np.asarray(binary_fill_holes(occ), dtype=bool)

    return occ, origin, pitch


def _has_fast_analytical_sdf(obj: Any) -> bool:
    """Return True if ``obj`` provides a fast, exact analytical ``signed_distance`` (not triangle-mesh fallback or skinned)."""
    if obj is None or not callable(getattr(obj, "signed_distance", None)):
        return False
    return bool(getattr(obj, "has_analytical_sdf", False))


def _eval_leaf_snapshot_analytical_sdf_f32(
    leaf_obj: Any,
    mat_f64: Optional[np.ndarray],
    is_composite: bool,
    world_pts_f32: np.ndarray,
) -> np.ndarray:
    """
    Evaluate ``leaf_obj``'s analytical SDF on ``world_pts_f32`` using a pre-snapshotted
    world transform matrix (safe to run on a background thread without reading live
    scene-graph transforms).
    """
    eye4 = np.eye(4, dtype=np.float64)
    if not is_composite and hasattr(leaf_obj, "signed_distance_local"):
        if mat_f64 is None or np.allclose(mat_f64, eye4, atol=1e-6):
            q_loc = world_pts_f32
            scale_factor = np.float32(1.0)
        else:
            inv_M = np.linalg.inv(mat_f64)
            inv_R_T = np.ascontiguousarray(inv_M[:3, :3].T, dtype=np.float32)
            inv_t = np.asarray(inv_M[:3, 3], dtype=np.float32)
            if np.allclose(inv_R_T, np.eye(3, dtype=np.float32), atol=1e-6):
                q_loc = world_pts_f32 + inv_t
                scale_factor = np.float32(1.0)
            else:
                q_loc = world_pts_f32 @ inv_R_T
                q_loc += inv_t
                col_scales = np.linalg.norm(mat_f64[:3, :3], axis=0)
                scale_factor = np.float32(float(np.min(col_scales)))
        d = np.asarray(leaf_obj.signed_distance_local(q_loc), dtype=np.float32)
        if scale_factor != 1.0:
            d = d * scale_factor
        return d

    q_pts = world_pts_f32
    scale_factor = np.float32(1.0)
    if mat_f64 is not None and not np.allclose(mat_f64, eye4, atol=1e-6):
        inv_p = np.linalg.inv(mat_f64)
        inv_R_T = np.ascontiguousarray(inv_p[:3, :3].T, dtype=np.float32)
        inv_t = np.asarray(inv_p[:3, 3], dtype=np.float32)
        if np.allclose(inv_R_T, np.eye(3, dtype=np.float32), atol=1e-6):
            q_pts = world_pts_f32 + inv_t
        else:
            q_pts = world_pts_f32 @ inv_R_T
            q_pts += inv_t
        col_scales = np.linalg.norm(mat_f64[:3, :3], axis=0)
        scale_factor = np.float32(float(np.min(col_scales)))
    d = np.asarray(leaf_obj.signed_distance(q_pts), dtype=np.float32)
    if scale_factor != 1.0:
        d = d * scale_factor
    return d


def _fast_target_state_key(
    target: Any,
    transform: Optional[np.ndarray] = None,
) -> Tuple[Any, ...]:
    """
    Ultra-lightweight (< 0.05 ms), zero-copy state key for ``target`` using object IDs,
    ``transform_version``, ``structure_version``, and bound bone world transforms.
    Avoids copying vertex/face arrays on every camera-orbit frame when geometry is unchanged.
    """
    parts: List[Any] = [id(target)]
    if transform is not None:
        arr = np.asarray(transform, dtype=np.float32)
        parts.append(tuple(np.round(arr.ravel(), 4).tolist()))

    stack: List[Any] = [target]
    visited: set[int] = set()
    while stack:
        node = stack.pop()
        if node is None:
            continue
        nid = id(node)
        if nid in visited:
            continue
        visited.add(nid)
        vis = bool(getattr(node, "visible", True))
        if not vis or type(node).__name__ == "Bone":
            continue

        tv = getattr(node, "transform_version", None)
        sv = getattr(node, "structure_version", None)
        if tv is None:
            # Fallback if custom object lacks transform_version
            tm = getattr(node, "transform_matrix", None)
            tv = tuple(np.round(np.asarray(tm, dtype=np.float32).ravel(), 4).tolist()) if tm is not None else 0

        sb = getattr(node, "_skin_binding", None)
        skin_sig: Any = None
        if sb is not None and getattr(sb, "bones", None):
            skin_sig = tuple(
                getattr(b, "transform_version", None)
                if getattr(b, "transform_version", None) is not None
                else tuple(np.round(np.asarray(b.world_transform_matrix, dtype=np.float32).ravel(), 3).tolist())
                for b in sb.bones
            )

        parts.append((nid, vis, tv, sv, skin_sig))

        children = getattr(node, "children", None)
        if children:
            # Preserve deterministic order
            for ch in reversed(children):
                stack.append(ch)

    return tuple(parts)


def _snapshot_target_for_sdf(
    target: Any,
    transform: Optional[np.ndarray] = None,
) -> Tuple[
    List[Tuple[np.ndarray, np.ndarray]],
    Tuple[Any, ...],
    str,
    bool,
    List[Tuple[Any, Optional[np.ndarray], bool, np.ndarray, np.ndarray, np.ndarray]],
]:
    """
    Capture an immutable main-thread snapshot of ``target`` for either synchronous or
    background-thread SDF grid evaluation.

    Returns ``(mesh_pairs, fingerprint, target_name, all_analytical, leaf_snapshots)``
    where each entry in ``leaf_snapshots`` is
    ``(leaf_obj, world_or_parent_mat_copy, is_composite, lmin, lmax, anchor_pt)``.
    """
    from ..geometry.transform import combine_transforms
    from ..spatial.raycast import collect_leaf_mesh_objects

    t_name = str(getattr(target, "name", type(target).__name__))
    leaves = collect_leaf_mesh_objects(target, parent_transform=transform)
    mesh_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    fp_parts: List[Any] = [id(target), t_name]
    leaf_snapshots: List[Tuple[Any, Optional[np.ndarray], bool, np.ndarray, np.ndarray, np.ndarray]] = []
    all_analytical = True
    eye4 = np.eye(4, dtype=np.float64)

    for leaf_obj, parent_mat, _ in leaves:
        if not getattr(leaf_obj, "visible", True) or type(leaf_obj).__name__ == "Bone":
            continue
        sb = getattr(leaf_obj, "_skin_binding", None)
        if sb is not None:
            sb.ensure_updated(leaf_obj)
        v = leaf_obj.get_vertices(parent_transform=parent_mat)
        f = leaf_obj.get_faces()
        if v is None or len(v) == 0:
            continue
        v_arr = np.asarray(v, dtype=np.float32).copy()
        f_arr = np.asarray(f, dtype=np.int32).copy() if f is not None and len(f) > 0 else np.zeros((0, 3), dtype=np.int32)
        mesh_pairs.append((v_arr, f_arr))

        lmin = np.min(v_arr, axis=0)
        lmax = np.max(v_arr, axis=0)
        lmid = np.float32(0.5) * (lmin + lmax)
        anchor_idx = int(np.argmin(np.sum((v_arr - lmid) ** 2, axis=1)))
        anchor_pt = v_arr[anchor_idx].copy()

        # Sample deterministic checksum vertices so vertex skinning/deformation invalidates cache
        step = max(1, len(v_arr) // 32)
        v_sum = np.sum(v_arr[::step], axis=0)
        fp_parts.append((
            id(leaf_obj),
            len(v_arr),
            len(f_arr),
            tuple(np.round(lmin, 3).tolist()),
            tuple(np.round(lmax, 3).tolist()),
            tuple(np.round(v_sum, 2).tolist()),
        ))

        if not _has_fast_analytical_sdf(leaf_obj):
            all_analytical = False

        is_composite = hasattr(leaf_obj, "children") or hasattr(leaf_obj, "_base_object")
        p_mat: Optional[np.ndarray] = None
        if parent_mat is not None:
            pm = np.asarray(parent_mat, dtype=np.float64)
            if pm.shape == (4, 4) and not np.allclose(pm, eye4, atol=1e-6):
                p_mat = pm.copy()

        if not is_composite and hasattr(leaf_obj, "transform_matrix"):
            mat_copy: Optional[np.ndarray] = np.asarray(
                combine_transforms(p_mat, np.asarray(leaf_obj.transform_matrix, dtype=np.float64)),
                dtype=np.float64,
            ).copy()
        else:
            mat_copy = p_mat

        leaf_snapshots.append((leaf_obj, mat_copy, is_composite, lmin, lmax, anchor_pt))

    if not leaf_snapshots:
        all_analytical = False
    return mesh_pairs, tuple(fp_parts), t_name, all_analytical, leaf_snapshots


def _compute_sdf_grid_from_snapshot(
    mesh_pairs: List[Tuple[np.ndarray, np.ndarray]],
    all_analytical: bool,
    leaf_snapshots: List[Tuple[Any, Optional[np.ndarray], bool, np.ndarray, np.ndarray, np.ndarray]],
    resolution: int,
) -> Optional[GridScalarField]:
    """Build ``GridScalarField`` purely from an immutable main-thread snapshot (thread-safe)."""
    res = max(12, min(128, int(resolution)))
    if not mesh_pairs:
        return None

    if all_analytical and leaf_snapshots:
        try:
            bmin = np.min(np.vstack([e[3] for e in leaf_snapshots]), axis=0).astype(np.float64)
            bmax = np.max(np.vstack([e[4] for e in leaf_snapshots]), axis=0).astype(np.float64)
            ext = np.maximum(bmax - bmin, 1e-3)
            pitch = float(np.max(ext)) / float(max(8, res - 2))
            origin = bmin - pitch
            dims = np.maximum(np.ceil((bmax - origin) / pitch).astype(int) + 2, 4)
            nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

            xs = (origin[0] + (np.arange(nx, dtype=np.float32) + np.float32(0.5)) * np.float32(pitch))
            ys = (origin[1] + (np.arange(ny, dtype=np.float32) + np.float32(0.5)) * np.float32(pitch))
            zs = (origin[2] + (np.arange(nz, dtype=np.float32) + np.float32(0.5)) * np.float32(pitch))

            grid_pts = np.empty((nx, ny, nz, 3), dtype=np.float32)
            grid_pts[..., 0] = xs[:, None, None]
            grid_pts[..., 1] = ys[None, :, None]
            grid_pts[..., 2] = zs[None, None, :]
            world_pts = grid_pts.reshape(-1, 3)

            if len(leaf_snapshots) == 1:
                first_obj, first_mat, first_comp, _, _, _ = leaf_snapshots[0]
                combined = _eval_leaf_snapshot_analytical_sdf_f32(first_obj, first_mat, first_comp, world_pts)
            else:
                zero = np.float32(0.0)
                combined_3d = np.full((nx, ny, nz), np.float32(np.inf), dtype=np.float32)
                comb_sq_3d = np.full((nx, ny, nz), np.float32(np.inf), dtype=np.float32)
                for _, _, _, _, _, anchor in leaf_snapshots:
                    ax2 = (xs - anchor[0]) ** 2
                    ay2 = (ys - anchor[1]) ** 2
                    az2 = (zs - anchor[2]) ** 2
                    d_anc_sq = ax2[:, None, None] + ay2[None, :, None] + az2[None, None, :]
                    np.minimum(comb_sq_3d, d_anc_sq, out=comb_sq_3d)
                comb_sq_3d += np.float32(max(1e-2, (0.25 * pitch) ** 2))
                max_comb_sq = float(np.max(comb_sq_3d))

                ordered = sorted(
                    leaf_snapshots,
                    key=lambda e: float(np.prod(np.maximum(e[4] - e[3], 1e-3))),
                    reverse=True,
                )

                for leaf_obj, mat_copy, is_comp, lmin, lmax, _ in ordered:
                    dx = np.maximum(np.maximum(np.float32(lmin[0]) - xs, zero), xs - np.float32(lmax[0]))
                    dy = np.maximum(np.maximum(np.float32(lmin[1]) - ys, zero), ys - np.float32(lmax[1]))
                    dz = np.maximum(np.maximum(np.float32(lmin[2]) - zs, zero), zs - np.float32(lmax[2]))
                    dx2 = dx * dx
                    dy2 = dy * dy
                    dz2 = dz * dz

                    ix = np.flatnonzero(dx2 <= max_comb_sq)
                    iy = np.flatnonzero(dy2 <= max_comb_sq)
                    iz = np.flatnonzero(dz2 <= max_comb_sq)
                    if len(ix) == 0 or len(iy) == 0 or len(iz) == 0:
                        continue
                    i0, i1 = int(ix[0]), int(ix[-1]) + 1
                    j0, j1 = int(iy[0]), int(iy[-1]) + 1
                    k0, k1 = int(iz[0]), int(iz[-1]) + 1

                    sub_comb = combined_3d[i0:i1, j0:j1, k0:k1]
                    sub_sq = comb_sq_3d[i0:i1, j0:j1, k0:k1]
                    d_box_sq = dx2[i0:i1, None, None] + dy2[None, j0:j1, None] + dz2[None, None, k0:k1]
                    cand = (d_box_sq == zero) | (d_box_sq <= sub_sq)
                    if not np.any(cand):
                        continue

                    sub_pts = grid_pts[i0:i1, j0:j1, k0:k1]
                    d_sub = _eval_leaf_snapshot_analytical_sdf_f32(leaf_obj, mat_copy, is_comp, sub_pts[cand])
                    new_sub = np.minimum(sub_comb[cand], d_sub)
                    sub_comb[cand] = new_sub
                    new_pos = np.maximum(new_sub, zero)
                    sub_sq[cand] = np.minimum(sub_sq[cand], new_pos * new_pos)

                combined = combined_3d.ravel()

            return GridScalarField(
                combined.reshape((nx, ny, nz)),
                origin=origin + 0.5 * pitch,
                spacing=pitch,
                interp_order=1,
            )
        except Exception:
            pass

    v_list: List[np.ndarray] = []
    f_list: List[np.ndarray] = []
    offset = 0
    for v_arr, f_arr in mesh_pairs:
        v_list.append(v_arr)
        if len(f_arr) > 0:
            f_list.append(f_arr + offset)
        offset += len(v_arr)

    all_v = np.vstack(v_list)
    all_f = np.vstack(f_list) if f_list else np.zeros((0, 3), dtype=np.int32)

    occ, origin, pitch = _rasterize_mesh_to_occupancy(all_v, all_f, resolution=res)
    return GridScalarField.from_occupancy_sdf(occ, origin=origin + 0.5 * pitch, spacing=pitch, interp_order=1)


def compute_target_sdf_grid(
    target: Any,
    resolution: int = 28,
    *,
    transform: Optional[np.ndarray] = None,
) -> Optional[GridScalarField]:
    """
    Compute a ``GridScalarField`` (standard ``SDF < 0`` inside, ``> 0`` outside) over
    ``target``'s world-space AABB.

    Uses exact analytical ``signed_distance()`` directly whenever ``target`` (or all of its
    visible leaves, e.g. ``BoxModel``, ``CylinderModel``, ``CapsuleModel``, ``ConeModel``,
    ``SphereModel``, ``TorusModel``, ``RoundedBoxModel``, ``SDFGroup``) provides fast
    analytical SDFs (with float32 vectorized evaluation and exact 1-Lipschitz AABB pruning
    for multi-leaf scenes), and falls back to exact Z-column scanline parity voxelization +
    EDT for arbitrary/skinned triangle meshes.
    """
    mesh_pairs, _, _, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(target, transform=transform)
    return _compute_sdf_grid_from_snapshot(mesh_pairs, all_analytical, leaf_snapshots, resolution)


# ---------------------------------------------------------------------------
# Geometry Builders for All 8 SDF Display Modes + Hessian Minima Overlay
# ---------------------------------------------------------------------------


def _shade_triangles(
    verts: np.ndarray,
    rgba: np.ndarray,
    light_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply lightweight Lambertian face shading to unrolled triangle ``(3*T, 4)`` colors."""
    if len(verts) == 0:
        return rgba
    ld = light_dir if light_dir is not None else np.array([0.45, -0.55, 0.70], dtype=np.float64)
    ld = ld / max(1e-9, float(np.linalg.norm(ld)))
    tris = verts.reshape(-1, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nl > 1e-9, nrm / np.maximum(nl, 1e-9), 0.0)
    # Two-sided soft shading so interior/sliced faces are always legible
    ndotl = np.abs(nrm @ ld)
    shade = np.clip(0.45 + 0.55 * ndotl, 0.35, 1.0).astype(np.float32)
    shade_rep = np.repeat(shade, 3)[:, None]
    out = rgba.copy()
    out[:, :3] = np.clip(out[:, :3] * shade_rep, 0.0, 1.0)
    return out


def _build_voxel_boundary_faces(
    grid: GridScalarField,
    mask: np.ndarray,
    vmin: float,
    vmax: float,
    *,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build culled boundary quad faces (as triangles) for all ``mask == True`` voxels.
    Vectorized across all 6 face directions (zero Python voxel loops).
    """
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    vals = grid.values
    nx, ny, nz = grid.shape
    h = grid.spacing * 0.5
    orig = grid.origin
    sp = grid.spacing

    # 6 face directions: (axis, dir_sign, 4 corner offsets in unit half-voxel coords, face shade)
    face_defs = [
        (0, -1, [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)], 0.78),
        (0, +1, [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], 0.90),
        (1, -1, [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], 0.86),
        (1, +1, [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)], 0.72),
        (2, -1, [(-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)], 0.68),
        (2, +1, [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], 1.00),
    ]

    tri_v_parts: List[np.ndarray] = []
    tri_c_parts: List[np.ndarray] = []

    for axis, dsign, corners, fshade in face_defs:
        # Exposed face wherever mask is True and neighbor along (axis, dsign) is False (or out-of-bounds)
        exposed = mask.copy()
        if axis == 0:
            if dsign == -1:
                exposed[1:, :, :] &= ~mask[:-1, :, :]
            else:
                exposed[:-1, :, :] &= ~mask[1:, :, :]
        elif axis == 1:
            if dsign == -1:
                exposed[:, 1:, :] &= ~mask[:, :-1, :]
            else:
                exposed[:, :-1, :] &= ~mask[:, 1:, :]
        else:
            if dsign == -1:
                exposed[:, :, 1:] &= ~mask[:, :, :-1]
            else:
                exposed[:, :, :-1] &= ~mask[:, :, 1:]

        ijk = np.argwhere(exposed)
        if len(ijk) == 0:
            continue
        centers = orig[None, :] + ijk.astype(np.float64) * sp[None, :]
        v_s = vals[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        cols = sdf_value_to_rgba(v_s, vmin, vmax, alpha=alpha)
        cols[:, :3] *= float(fshade)

        c_arr = np.asarray(corners, dtype=np.float64) * h[None, :]  # (4, 3)
        q = centers[:, None, :] + c_arr[None, :, :]  # (M, 4, 3)
        # Split each quad (0,1,2,3) into 2 triangles: (0,1,2) and (0,2,3)
        t_verts = np.concatenate([q[:, [0, 1, 2], :], q[:, [0, 2, 3], :]], axis=1).reshape(-1, 3).astype(np.float32)
        t_cols = np.repeat(cols, 6, axis=0)
        tri_v_parts.append(t_verts)
        tri_c_parts.append(t_cols)

    if not tri_v_parts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    return np.vstack(tri_v_parts), np.vstack(tri_c_parts)


def build_opaque_3d_heatmap(
    grid: GridScalarField,
    vmin: float,
    vmax: float,
) -> SDFRenderData:
    mask = (grid.values >= vmin) & (grid.values <= vmax)
    tv, tc = _build_voxel_boundary_faces(grid, mask, vmin, vmax, alpha=1.0)
    return SDFRenderData(opaque_tri_verts=tv, opaque_tri_colors=tc)


def build_transparent_3d_heatmap(
    grid: GridScalarField,
    vmin: float,
    vmax: float,
    *,
    opacity: float = 0.35,
    opaque_threshold: Optional[float] = None,
) -> SDFRenderData:
    vals = grid.values
    in_range = (vals >= vmin) & (vals <= vmax)
    if opaque_threshold is not None:
        opaque_mask = in_range & (vals <= float(opaque_threshold))
        trans_mask = in_range & (vals > float(opaque_threshold))
    else:
        opaque_mask = np.zeros_like(in_range)
        trans_mask = in_range

    ov, oc = _build_voxel_boundary_faces(grid, opaque_mask, vmin, vmax, alpha=1.0)
    tv, tc = _build_voxel_boundary_faces(grid, trans_mask, vmin, vmax, alpha=opacity)
    return SDFRenderData(
        opaque_tri_verts=ov,
        opaque_tri_colors=oc,
        trans_tri_verts=tv,
        trans_tri_colors=tc,
    )


def build_grid_points(
    grid: GridScalarField,
    vmin: float,
    vmax: float,
    *,
    opacity: float = 0.85,
    opaque_threshold: Optional[float] = None,
    point_size: float = 4.0,
) -> SDFRenderData:
    mask = (grid.values >= vmin) & (grid.values <= vmax)
    ijk = np.argwhere(mask)
    if len(ijk) == 0:
        return SDFRenderData(point_size=point_size)
    pts = (grid.origin[None, :] + ijk.astype(np.float64) * grid.spacing[None, :]).astype(np.float32)
    vals = grid.values[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    cols = sdf_value_to_rgba(vals, vmin, vmax, alpha=opacity, opaque_threshold=opaque_threshold)
    return SDFRenderData(point_verts=pts, point_colors=cols, point_size=float(point_size))


def build_streamlines(
    grid: GridScalarField,
    vmin: float,
    vmax: float,
    *,
    stride: float = 3.0,
    max_steps: int = 22,
    opacity: float = 0.90,
    opaque_threshold: Optional[float] = None,
) -> SDFRenderData:
    """
    Integrate 3D streamlines along ``dx/dt = -grad(SDF)`` toward local minima from
    a strided 3D seed grid inside ``[vmin, vmax]`` (supports fractional ``stride >= 0.5``).
    """
    st = max(0.5, float(stride))
    nx, ny, nz = grid.shape
    xs = np.arange(0.0, float(nx - 1) + 1e-6, st, dtype=np.float64)
    ys = np.arange(0.0, float(ny - 1) + 1e-6, st, dtype=np.float64)
    zs = np.arange(0.0, float(nz - 1) + 1e-6, st, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    cand_pts = (
        grid.origin[None, :]
        + np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * grid.spacing[None, :]
    )
    cand_vals = np.asarray(grid.sample(cand_pts, sigma=0.0), dtype=np.float64)
    in_range = (cand_vals >= vmin) & (cand_vals <= vmax)
    cur = cand_pts[in_range]
    if len(cur) == 0:
        return SDFRenderData()

    step_mm = 0.65 * grid.pitch_mm
    active = np.ones(len(cur), dtype=bool)
    cur_val = np.asarray(grid.sample(cur, sigma=1.0), dtype=np.float64)

    seg_starts: List[np.ndarray] = []
    seg_ends: List[np.ndarray] = []
    seg_v0: List[np.ndarray] = []
    seg_v1: List[np.ndarray] = []

    for _ in range(max(4, int(max_steps))):
        act_idx = np.where(active)[0]
        if len(act_idx) == 0:
            break
        p_act = cur[act_idx]
        g = grid.gradient(p_act, sigma=1.1)
        gn = np.linalg.norm(g, axis=1)
        moving = gn > 1e-3
        if not np.any(moving):
            break
        m_idx = act_idx[moving]
        p_m = p_act[moving]
        d_m = -g[moving] / gn[moving, None]
        nxt = p_m + d_m * step_mm
        nxt_val = np.asarray(grid.sample(nxt, sigma=1.0), dtype=np.float64)
        improved = nxt_val < (cur_val[m_idx] - 1e-3)
        if not np.any(improved):
            break
        imp_idx = m_idx[improved]
        seg_starts.append(p_m[improved])
        seg_ends.append(nxt[improved])
        seg_v0.append(cur_val[imp_idx])
        seg_v1.append(nxt_val[improved])
        cur[imp_idx] = nxt[improved]
        cur_val[imp_idx] = nxt_val[improved]
        # Deactivate seeds that reached a local minimum
        active[act_idx] = False
        active[imp_idx] = True

    if not seg_starts:
        return SDFRenderData()

    p0 = np.vstack(seg_starts)
    p1 = np.vstack(seg_ends)
    v0 = np.concatenate(seg_v0)
    v1 = np.concatenate(seg_v1)

    n_seg = len(p0)
    line_v = np.empty((n_seg * 2, 3), dtype=np.float32)
    line_v[0::2] = p0.astype(np.float32)
    line_v[1::2] = p1.astype(np.float32)

    c0 = sdf_value_to_rgba(v0, vmin, vmax, alpha=opacity, opaque_threshold=opaque_threshold)
    c1 = sdf_value_to_rgba(v1, vmin, vmax, alpha=opacity, opaque_threshold=opaque_threshold)
    line_c = np.empty((n_seg * 2, 4), dtype=np.float32)
    line_c[0::2] = c0
    line_c[1::2] = c1

    # Terminal local minima endpoints (gold dots)
    end_pts = cur.astype(np.float32)
    end_cols = np.tile(np.array([1.0, 0.92, 0.25, 1.0], dtype=np.float32), (len(end_pts), 1))
    return SDFRenderData(
        line_verts=line_v,
        line_colors=line_c,
        marker_verts=end_pts,
        marker_colors=end_cols,
        marker_size=5.0,
    )


def build_isosurfaces(
    grid: GridScalarField,
    vmin: float,
    vmax: float,
    *,
    n_levels: int = 4,
    style: SDFDisplayMode = SDFDisplayMode.ISO_OPAQUE,
    opacity: float = 0.35,
    opaque_threshold: Optional[float] = None,
) -> SDFRenderData:
    """Extract ``n_levels`` marching-cubes isosurfaces across ``[vmin, vmax]``."""
    from skimage.measure import marching_cubes

    vals = grid.values
    g_min = float(np.min(vals))
    g_max = float(np.max(vals))
    lo = max(float(vmin), g_min + 1e-4)
    hi = min(float(vmax), g_max - 1e-4)
    if hi <= lo:
        return SDFRenderData()

    k = max(1, min(16, int(n_levels)))
    levels = np.linspace(lo, hi, k + 2)[1:-1] if k > 1 else np.array([0.5 * (lo + hi)])

    op_v: List[np.ndarray] = []
    op_c: List[np.ndarray] = []
    tr_v: List[np.ndarray] = []
    tr_c: List[np.ndarray] = []
    ln_v: List[np.ndarray] = []
    ln_c: List[np.ndarray] = []

    for lvl in levels:
        lvl_f = float(lvl)
        if lvl_f <= g_min or lvl_f >= g_max:
            continue
        try:
            verts_idx, faces, _, _ = marching_cubes(vals, level=lvl_f)
        except Exception:
            continue
        if len(faces) == 0:
            continue
        verts_w = grid.origin[None, :] + verts_idx.astype(np.float64) * grid.spacing[None, :]
        tri_v = verts_w[faces.ravel()].astype(np.float32)

        if style == SDFDisplayMode.ISO_WIREFRAME:
            # Emit 3 triangle edges per face as GL_LINES
            e01 = faces[:, [0, 1]]
            e12 = faces[:, [1, 2]]
            e20 = faces[:, [2, 0]]
            edges = np.vstack([e01, e12, e20])
            lv = verts_w[edges.ravel()].astype(np.float32)
            col = sdf_value_to_rgba(
                np.array([lvl_f]),
                vmin,
                vmax,
                alpha=1.0,
                opaque_threshold=opaque_threshold,
            )[0]
            lc = np.tile(col, (len(lv), 1))
            ln_v.append(lv)
            ln_c.append(lc)
        else:
            is_opaque_level = (
                style == SDFDisplayMode.ISO_OPAQUE
                or (opaque_threshold is not None and lvl_f <= float(opaque_threshold))
            )
            a_val = 1.0 if is_opaque_level else float(opacity)
            col = sdf_value_to_rgba(np.array([lvl_f]), vmin, vmax, alpha=a_val)[0]
            tc = np.tile(col, (len(tri_v), 1))
            tc = _shade_triangles(tri_v, tc)
            if is_opaque_level:
                op_v.append(tri_v)
                op_c.append(tc)
            else:
                tr_v.append(tri_v)
                tr_c.append(tc)

    return SDFRenderData(
        opaque_tri_verts=np.vstack(op_v) if op_v else np.zeros((0, 3), dtype=np.float32),
        opaque_tri_colors=np.vstack(op_c) if op_c else np.zeros((0, 4), dtype=np.float32),
        trans_tri_verts=np.vstack(tr_v) if tr_v else np.zeros((0, 3), dtype=np.float32),
        trans_tri_colors=np.vstack(tr_c) if tr_c else np.zeros((0, 4), dtype=np.float32),
        line_verts=np.vstack(ln_v) if ln_v else np.zeros((0, 3), dtype=np.float32),
        line_colors=np.vstack(ln_c) if ln_c else np.zeros((0, 4), dtype=np.float32),
    )


def build_2d_slice_heatmap(
    grid: GridScalarField,
    clip_plane: Optional[Tuple[np.ndarray, float]],
    vmin: float,
    vmax: float,
    *,
    slice_res: int = 56,
    n_contours: int = 8,
    opacity: float = 0.92,
    opaque_threshold: Optional[float] = None,
) -> SDFRenderData:
    """
    Build a high-resolution 2D SDF heatmap quad + crisp iso-contour lines directly on
    the active Live Slicer plane (or the mid-Z plane of the AABB if Live Slicer is off).
    """
    from skimage.measure import find_contours
    from ..math import orthonormal_basis_from_normal

    dims = np.array(grid.shape, dtype=np.float64)
    bmin = grid.origin
    bmax = grid.origin + (dims - 1.0) * grid.spacing
    center = 0.5 * (bmin + bmax)
    half_ext = 0.5 * (bmax - bmin)

    if clip_plane is not None:
        n_vec = np.asarray(clip_plane[0], dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n_vec))
        n_unit = n_vec / max(1e-9, n_norm)
        d_val = float(clip_plane[1])
        # Project AABB center onto the plane n . x = d
        p0 = center + (d_val - float(np.dot(n_unit, center))) * n_unit
    else:
        n_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        p0 = center.copy()

    _, u_vec, v_vec = orthonormal_basis_from_normal(n_unit)
    # Project AABB half-extents onto u and v
    u_span = float(np.sum(np.abs(u_vec) * half_ext))
    v_span = float(np.sum(np.abs(v_vec) * half_ext))
    r = max(16, int(slice_res))
    us = np.linspace(-u_span, u_span, r)
    vs = np.linspace(-v_span, v_span, r)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    pts = p0[None, :] + uu.ravel()[:, None] * u_vec[None, :] + vv.ravel()[:, None] * v_vec[None, :]

    sdf_2d = np.asarray(grid.sample(pts, sigma=0.5), dtype=np.float64).reshape(r, r)

    # Cell centers for range masking (and strict AABB clipping so diagonal slices have no overhang)
    c_vals = 0.25 * (sdf_2d[:-1, :-1] + sdf_2d[1:, :-1] + sdf_2d[1:, 1:] + sdf_2d[:-1, 1:])
    p_grid = pts.reshape(r, r, 3)
    c_pts = 0.25 * (p_grid[:-1, :-1] + p_grid[1:, :-1] + p_grid[1:, 1:] + p_grid[:-1, 1:])
    half_sp = 0.5 * grid.spacing
    in_aabb = (
        np.all(c_pts >= (bmin - half_sp)[None, None, :], axis=2)
        & np.all(c_pts <= (bmax + half_sp)[None, None, :], axis=2)
    )
    cell_mask = in_aabb & (c_vals >= vmin) & (c_vals <= vmax)
    ii, jj = np.where(cell_mask)
    if len(ii) == 0:
        return SDFRenderData(is_2d_slice=True)

    q0 = p_grid[ii, jj]
    q1 = p_grid[ii + 1, jj]
    q2 = p_grid[ii + 1, jj + 1]
    q3 = p_grid[ii, jj + 1]
    quad_tris = np.concatenate(
        [
            np.stack([q0, q1, q2], axis=1),
            np.stack([q0, q2, q3], axis=1),
        ],
        axis=1,
    ).astype(np.float32)  # (M, 6, 3)

    cell_vals = c_vals[ii, jj]
    cell_cols = sdf_value_to_rgba(
        cell_vals,
        vmin,
        vmax,
        alpha=opacity,
        opaque_threshold=opaque_threshold,
    )
    is_op_cell = (cell_cols[:, 3] >= 0.99)
    op_v = quad_tris[is_op_cell].reshape(-1, 3) if np.any(is_op_cell) else np.zeros((0, 3), dtype=np.float32)
    op_c = np.repeat(cell_cols[is_op_cell], 6, axis=0) if np.any(is_op_cell) else np.zeros((0, 4), dtype=np.float32)
    tr_v = quad_tris[~is_op_cell].reshape(-1, 3) if np.any(~is_op_cell) else np.zeros((0, 3), dtype=np.float32)
    tr_c = np.repeat(cell_cols[~is_op_cell], 6, axis=0) if np.any(~is_op_cell) else np.zeros((0, 4), dtype=np.float32)

    # Crisp iso-contour lines (zero level-set in bright white, other levels in dark charcoal)
    ln_v_list: List[np.ndarray] = []
    ln_c_list: List[np.ndarray] = []
    s_min, s_max = float(np.min(sdf_2d)), float(np.max(sdf_2d))
    lo_c = max(vmin, s_min + 1e-4)
    hi_c = min(vmax, s_max - 1e-4)
    if hi_c > lo_c:
        c_levels = list(np.linspace(lo_c, hi_c, max(2, int(n_contours))))
        if lo_c < 0.0 < hi_c:
            c_levels.append(0.0)
        du = (2.0 * u_span) / float(r - 1)
        dv = (2.0 * v_span) / float(r - 1)
        eps_n = n_unit * (0.04 * grid.pitch_mm)
        for lvl in c_levels:
            is_zero = abs(float(lvl)) < 1e-3
            col_arr = np.array([1.0, 1.0, 1.0, 1.0] if is_zero else [0.10, 0.12, 0.16, 0.90], dtype=np.float32)
            for contour in find_contours(sdf_2d, float(lvl)):
                if len(contour) < 2:
                    continue
                cu = -u_span + contour[:, 0] * du
                cv = -v_span + contour[:, 1] * dv
                cp = p0[None, :] + cu[:, None] * u_vec[None, :] + cv[:, None] * v_vec[None, :] + eps_n[None, :]
                segs = np.empty(((len(cp) - 1) * 2, 3), dtype=np.float32)
                segs[0::2] = cp[:-1].astype(np.float32)
                segs[1::2] = cp[1:].astype(np.float32)
                ln_v_list.append(segs)
                ln_c_list.append(np.tile(col_arr, (len(segs), 1)))

    return SDFRenderData(
        opaque_tri_verts=op_v,
        opaque_tri_colors=op_c,
        trans_tri_verts=tr_v,
        trans_tri_colors=tr_c,
        line_verts=np.vstack(ln_v_list) if ln_v_list else np.zeros((0, 3), dtype=np.float32),
        line_colors=np.vstack(ln_c_list) if ln_c_list else np.zeros((0, 4), dtype=np.float32),
        is_2d_slice=True,
    )


def build_hessian_minima_overlay(
    grid: GridScalarField,
    vmin: float,
    vmax: float,
    *,
    stride: float = 1.0,
    settle_iters: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract continuous sub-voxel interior medial points (0D minima, 1D limb ridges, 2D sheet
    mid-planes) by probing interior points at spacing ``stride`` (supports sub-voxel
    ``stride < 1.0``), settling them onto the exact SDF medial attractor via vectorized
    gradient descent, deduplicating converged clusters, and coloring each point by its
    Hessian ``ShapeType`` (Gold=SPHERE, Cyan=CYLINDER, Magenta=PLANE, Orange=SADDLE).
    """
    st = max(0.5, float(stride))
    nx, ny, nz = grid.shape
    xs = np.arange(0.0, float(nx - 1) + 1e-6, st, dtype=np.float64)
    ys = np.arange(0.0, float(ny - 1) + 1e-6, st, dtype=np.float64)
    zs = np.arange(0.0, float(nz - 1) + 1e-6, st, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    cand_pts = (
        grid.origin[None, :]
        + np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * grid.spacing[None, :]
    )

    hi_cap = min(float(vmax), -0.15 * grid.pitch_mm)
    if hi_cap < float(vmin):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    cand_vals = np.asarray(grid.sample(cand_pts, sigma=0.0), dtype=np.float64)
    in_mask = (cand_vals >= float(vmin)) & (cand_vals <= hi_cap)
    pts = cand_pts[in_mask].copy()
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    # Vectorized gradient descent with adaptive step shrinking so points settle smoothly
    # onto the continuous sub-voxel SDF medial ridge / local minima without overshooting.
    cur_vals = np.asarray(grid.sample(pts, sigma=1.0), dtype=np.float64)
    step_sizes = np.full(len(pts), 0.55 * grid.pitch_mm, dtype=np.float64)
    for _ in range(max(4, int(settle_iters))):
        g = grid.gradient(pts, sigma=1.0)
        gn = np.linalg.norm(g, axis=1)
        moving = (gn > 1e-3) & (step_sizes > 0.04 * grid.pitch_mm)
        if not np.any(moving):
            break
        m_idx = np.where(moving)[0]
        step_dir = -g[m_idx] / gn[m_idx, None]
        nxt = pts[m_idx] + step_dir * step_sizes[m_idx, None]
        nxt_vals = np.asarray(grid.sample(nxt, sigma=1.0), dtype=np.float64)
        improved = nxt_vals < (cur_vals[m_idx] - 1e-4)
        imp_idx = m_idx[improved]
        fail_idx = m_idx[~improved]
        if len(imp_idx) > 0:
            pts[imp_idx] = nxt[improved]
            cur_vals[imp_idx] = nxt_vals[improved]
        if len(fail_idx) > 0:
            step_sizes[fail_idx] *= 0.5

    # Keep only points that actually settled on an interior medial attractor (low residual gradient)
    # and stay inside [vmin, min(vmax, 0)].
    final_raw = np.asarray(grid.sample(pts, sigma=0.0), dtype=np.float64)
    final_g = np.linalg.norm(grid.gradient(pts, sigma=1.0), axis=1)
    settled = (final_raw >= float(vmin)) & (final_raw <= min(float(vmax), 0.0)) & (final_g <= 0.65)
    pts = pts[settled]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    # Deduplicate points that converged to the same medial locus using a sub-voxel spatial hash
    dedup_cell = max(1e-4, min(0.5, 0.55 * st) * grid.pitch_mm)
    keys = np.floor((pts - grid.origin[None, :]) / dedup_cell).astype(np.int64)
    # Average positions within each unique spatial cell for extra-smooth centerlines
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_uniq = len(counts)
    uniq_pts = np.zeros((n_uniq, 3), dtype=np.float64)
    np.add.at(uniq_pts, inv, pts)
    uniq_pts /= counts[:, None]

    # Classify each settled sub-voxel medial point via its 3x3 Hessian
    H_batch = grid.hessian(uniq_pts, sigma=1.3)
    cols = np.zeros((n_uniq, 4), dtype=np.float32)
    palette = {
        ShapeType.SPHERE: (1.00, 0.85, 0.15, 1.0),
        ShapeType.CYLINDER: (0.15, 0.95, 1.00, 1.0),
        ShapeType.PLANE: (1.00, 0.25, 0.85, 1.0),
        ShapeType.SADDLE: (1.00, 0.45, 0.20, 0.9),
        ShapeType.FLAT: (0.80, 0.80, 0.80, 0.6),
    }
    for i in range(n_uniq):
        info = classify_local_shape(H_batch[i], mode="sdf_valley")
        cols[i] = palette.get(info.shape_type, (0.9, 0.9, 0.9, 1.0))

    return uniq_pts.astype(np.float32), cols


class SDFInspectionCache:
    """
    Two-tier realtime cache for SDF inspection:
      1. Caches the computed ``GridScalarField`` by ``(fingerprint, resolution)``.
      2. Caches the built ``SDFRenderData`` by ``(grid_key, display_params, clip_plane)``.
    """

    def __init__(self) -> None:
        self._grid_key: Optional[Tuple[Any, ...]] = None
        self._grid: Optional[GridScalarField] = None
        self._target_name: str = ""
        self._actual_min: float = -10.0
        self._actual_max: float = 10.0
        self._hessian_key: Optional[Tuple[Any, ...]] = None
        self._hessian_pts: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._hessian_cols: np.ndarray = np.zeros((0, 4), dtype=np.float32)
        self._hessian_vals: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._render_key: Optional[Tuple[Any, ...]] = None
        self._render_data: Optional[SDFRenderData] = None

        # Single-flight latest-only async worker state (zero frame queue, zero busy snapshots)
        self._lock = threading.Lock()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._generation: int = 0
        self._worker_running: bool = False
        self._needs_recheck: bool = False
        self._completed_fast_key: Optional[Tuple[Any, ...]] = None
        self._completed_request_key: Optional[Tuple[Any, ...]] = None
        self._on_ready_cb: Optional[Callable[[], None]] = None

    @property
    def is_busy(self) -> bool:
        """Return True while a background SDF update is running or a recheck is queued."""
        with self._lock:
            return self._worker_running or self._needs_recheck

    def wait_idle(self, timeout: Optional[float] = None) -> bool:
        """Block until the background SDF worker finishes (useful in tests)."""
        return self._idle_event.wait(timeout=timeout)

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._needs_recheck = False
            self._completed_fast_key = None
            self._completed_request_key = None
            self._render_data = None
            self._on_ready_cb = None
        self._grid_key = None
        self._grid = None
        self._hessian_key = None
        self._hessian_pts = np.zeros((0, 3), dtype=np.float32)
        self._hessian_cols = np.zeros((0, 4), dtype=np.float32)
        self._hessian_vals = np.zeros((0,), dtype=np.float64)
        self._render_key = None

    @staticmethod
    def _make_request_key(
        fp: Tuple[Any, ...],
        config: SDFInspectionConfig,
        clip_plane: Optional[Tuple[np.ndarray, float]],
        clip_plane_active: bool,
    ) -> Tuple[Any, ...]:
        needs_slice_cap = (
            bool(clip_plane_active)
            and bool(config.slice_with_live_slicer)
            and clip_plane is not None
            and config.mode in (SDFDisplayMode.OPAQUE_3D_HEATMAP, SDFDisplayMode.TRANSPARENT_3D_HEATMAP)
        )
        cp_key = (
            (tuple(np.round(clip_plane[0], 4).tolist()), round(float(clip_plane[1]), 3), bool(needs_slice_cap))
            if (clip_plane is not None and (config.mode == SDFDisplayMode.SLICE_2D_HEATMAP or needs_slice_cap))
            else None
        )
        return (
            fp,
            bool(config.enabled),
            int(config.resolution),
            config.mode.value,
            round(float(config.min_val), 3) if config.min_val is not None else None,
            round(float(config.max_val), 3) if config.max_val is not None else None,
            round(float(config.opacity), 3),
            bool(config.opaque_threshold_enabled),
            round(float(config.opaque_threshold), 3),
            int(config.iso_levels),
            round(float(config.point_size), 2),
            round(float(config.hessian_point_size), 2),
            round(float(config.streamline_stride), 2),
            bool(config.show_hessian_minima),
            bool(config.slice_with_live_slicer),
            cp_key,
        )

    def _build_from_snapshot(
        self,
        mesh_pairs: List[Tuple[np.ndarray, np.ndarray]],
        fp: Tuple[Any, ...],
        t_name: str,
        all_analytical: bool,
        leaf_snapshots: List[Tuple[Any, Optional[np.ndarray], bool, np.ndarray, np.ndarray, np.ndarray]],
        config: SDFInspectionConfig,
        *,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        clip_plane_active: bool = False,
    ) -> Optional[SDFRenderData]:
        t0 = time.perf_counter()
        grid_key = (fp, int(config.resolution))

        if grid_key != self._grid_key or self._grid is None:
            grid = _compute_sdf_grid_from_snapshot(
                mesh_pairs,
                all_analytical,
                leaf_snapshots,
                resolution=config.resolution,
            )
            if grid is None:
                return None
            self._grid = grid
            self._grid_key = grid_key
            self._target_name = t_name
            self._actual_min = float(np.min(grid.values))
            self._actual_max = float(np.max(grid.values))
            self._hessian_key = None
            self._render_key = None

        grid = self._grid
        eff_min = float(np.clip(config.min_val, self._actual_min, self._actual_max)) if config.min_val is not None else self._actual_min
        eff_max = float(np.clip(config.max_val, self._actual_min, self._actual_max)) if config.max_val is not None else self._actual_max
        if eff_max < eff_min:
            eff_min, eff_max = eff_max, eff_min

        op_thr: Optional[float] = (
            float(np.clip(config.opaque_threshold, self._actual_min, self._actual_max))
            if config.opaque_threshold_enabled
            else None
        )
        needs_slice_cap = (
            bool(clip_plane_active)
            and bool(config.slice_with_live_slicer)
            and clip_plane is not None
            and config.mode in (SDFDisplayMode.OPAQUE_3D_HEATMAP, SDFDisplayMode.TRANSPARENT_3D_HEATMAP)
        )
        cp_key = (
            (tuple(np.round(clip_plane[0], 4).tolist()), round(float(clip_plane[1]), 3), bool(needs_slice_cap))
            if (clip_plane is not None and (config.mode == SDFDisplayMode.SLICE_2D_HEATMAP or needs_slice_cap))
            else None
        )

        render_key = (
            grid_key,
            bool(config.enabled),
            config.mode.value,
            round(eff_min, 3),
            round(eff_max, 3),
            round(float(config.opacity), 3),
            round(op_thr, 3) if op_thr is not None else None,
            int(config.iso_levels),
            round(float(config.point_size), 2),
            round(float(config.hessian_point_size), 2),
            round(float(config.streamline_stride), 2),
            bool(config.show_hessian_minima),
            bool(config.slice_with_live_slicer),
            cp_key,
        )
        if render_key == self._render_key and self._render_data is not None:
            return self._render_data

        if not config.enabled:
            data = SDFRenderData()
        elif config.mode == SDFDisplayMode.OPAQUE_3D_HEATMAP:
            data = build_opaque_3d_heatmap(grid, eff_min, eff_max)
            if needs_slice_cap and clip_plane is not None:
                cap = build_2d_slice_heatmap(
                    grid,
                    clip_plane,
                    eff_min,
                    eff_max,
                    slice_res=max(16, min(128, int(config.resolution))),
                    n_contours=max(1, min(16, int(config.iso_levels))),
                    opacity=1.0,
                    opaque_threshold=None,
                )
                data.cap_opaque_verts = cap.opaque_tri_verts
                data.cap_opaque_colors = cap.opaque_tri_colors
                data.line_verts = cap.line_verts
                data.line_colors = cap.line_colors
        elif config.mode == SDFDisplayMode.TRANSPARENT_3D_HEATMAP:
            data = build_transparent_3d_heatmap(
                grid, eff_min, eff_max, opacity=config.opacity, opaque_threshold=op_thr
            )
            if needs_slice_cap and clip_plane is not None:
                cap = build_2d_slice_heatmap(
                    grid,
                    clip_plane,
                    eff_min,
                    eff_max,
                    slice_res=max(16, min(128, int(config.resolution))),
                    n_contours=max(1, min(16, int(config.iso_levels))),
                    opacity=config.opacity,
                    opaque_threshold=op_thr,
                )
                data.cap_opaque_verts = cap.opaque_tri_verts
                data.cap_opaque_colors = cap.opaque_tri_colors
                data.cap_trans_verts = cap.trans_tri_verts
                data.cap_trans_colors = cap.trans_tri_colors
                data.line_verts = cap.line_verts
                data.line_colors = cap.line_colors
        elif config.mode == SDFDisplayMode.GRID_POINTS:
            data = build_grid_points(
                grid, eff_min, eff_max, opacity=max(0.4, config.opacity),
                opaque_threshold=op_thr, point_size=config.point_size,
            )
        elif config.mode == SDFDisplayMode.STREAMLINES:
            data = build_streamlines(
                grid, eff_min, eff_max, stride=config.streamline_stride,
                opacity=max(0.5, config.opacity), opaque_threshold=op_thr,
            )
        elif config.mode in (SDFDisplayMode.ISO_OPAQUE, SDFDisplayMode.ISO_TRANSPARENT, SDFDisplayMode.ISO_WIREFRAME):
            data = build_isosurfaces(
                grid, eff_min, eff_max, n_levels=config.iso_levels,
                style=config.mode, opacity=config.opacity, opaque_threshold=op_thr,
            )
        else:
            data = build_2d_slice_heatmap(
                grid,
                clip_plane,
                eff_min,
                eff_max,
                slice_res=max(16, min(128, int(config.resolution))),
                n_contours=max(1, min(16, int(config.iso_levels))),
                opacity=max(0.65, config.opacity),
                opaque_threshold=op_thr,
            )

        if config.show_hessian_minima:
            h_key = (grid_key, round(float(config.streamline_stride), 2))
            if h_key != self._hessian_key:
                full_mv, full_mc = build_hessian_minima_overlay(
                    grid,
                    self._actual_min,
                    0.0,
                    stride=config.streamline_stride,
                )
                self._hessian_pts = full_mv
                self._hessian_cols = full_mc
                self._hessian_vals = (
                    np.asarray(grid.sample(full_mv.astype(np.float64), sigma=0.0), dtype=np.float64)
                    if len(full_mv) > 0
                    else np.zeros((0,), dtype=np.float64)
                )
                self._hessian_key = h_key

            # Local minima markers are NOT filtered by Min/Max SDF so deep interior minima
            # remain visible regardless of the SDF display range (still clipped by Live Slicer).
            mv = self._hessian_pts
            mc = self._hessian_cols

            if len(mv) > 0:
                data.marker_size = float(config.hessian_point_size)
                if len(data.marker_verts) > 0:
                    data.marker_verts = np.vstack([data.marker_verts, mv])
                    data.marker_colors = np.vstack([data.marker_colors, mc])
                else:
                    data.marker_verts = mv
                    data.marker_colors = mc

        data.actual_min = self._actual_min
        data.actual_max = self._actual_max
        data.effective_min = eff_min
        data.effective_max = eff_max
        data.target_name = self._target_name
        data.grid_shape = grid.shape
        data.build_ms = (time.perf_counter() - t0) * 1000.0
        data.slice_with_live_slicer = bool(config.slice_with_live_slicer)

        self._render_key = render_key
        return data

    def get_or_build(
        self,
        target: Any,
        config: SDFInspectionConfig,
        *,
        transform: Optional[np.ndarray] = None,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        clip_plane_active: bool = False,
    ) -> Optional[SDFRenderData]:
        if target is None or (not config.enabled and not config.show_hessian_minima):
            return None

        mesh_pairs, fp, t_name, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(
            target, transform=transform
        )
        data = self._build_from_snapshot(
            mesh_pairs,
            fp,
            t_name,
            all_analytical,
            leaf_snapshots,
            config,
            clip_plane=clip_plane,
            clip_plane_active=clip_plane_active,
        )
        with self._lock:
            self._render_data = data
            self._completed_request_key = self._make_request_key(fp, config, clip_plane, clip_plane_active)
        return data

    def _run_single_build(self, req: Tuple[Any, ...]) -> None:
        (
            req_gen,
            req_fast_key,
            req_key,
            mesh_pairs,
            fp,
            t_name,
            all_analytical,
            leaf_snapshots,
            cfg_copy,
            cp_copy,
            cp_active,
        ) = req

        try:
            data = self._build_from_snapshot(
                mesh_pairs,
                fp,
                t_name,
                all_analytical,
                leaf_snapshots,
                cfg_copy,
                clip_plane=cp_copy,
                clip_plane_active=cp_active,
            )
        except Exception:
            data = None

        cb: Optional[Callable[[], None]] = None
        with self._lock:
            if req_gen == self._generation:
                if data is not None:
                    self._render_data = data
                self._completed_fast_key = req_fast_key
                self._completed_request_key = req_key
                cb = self._on_ready_cb

        if cb is not None:
            try:
                cb()
            except Exception:
                pass

        # Brief GIL-free breath so the main GUI/OpenGL thread always gets smooth frames
        # between consecutive SDF updates during continuous dragging or animation.
        time.sleep(0.016)

        recheck_cb: Optional[Callable[[], None]] = None
        with self._lock:
            self._worker_running = False
            needs_recheck = self._needs_recheck
            self._needs_recheck = False
            if needs_recheck and req_gen == self._generation:
                recheck_cb = self._on_ready_cb
            self._idle_event.set()

        if recheck_cb is not None:
            try:
                recheck_cb()
            except Exception:
                pass

    def get_or_build_async(
        self,
        target: Any,
        config: SDFInspectionConfig,
        *,
        transform: Optional[np.ndarray] = None,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        clip_plane_active: bool = False,
        on_ready: Optional[Callable[[], None]] = None,
    ) -> Optional[SDFRenderData]:
        """
        Non-blocking, single-flight SDF update for realtime viewports.

        - While a background build is in flight, immediately returns the last completed
          ``SDFRenderData`` with zero vertex copying and marks ``_needs_recheck`` so the
          main thread captures the latest state once the current build finishes.
        - When idle, performs a zero-copy fast key check (< 0.05 ms) first so camera
          orbiting never copies vertices; only snapshots and spawns a worker when the
          scene or SDF parameters actually changed.
        """
        if target is None or (not config.enabled and not config.show_hessian_minima):
            self.clear()
            return None

        with self._lock:
            if on_ready is not None:
                self._on_ready_cb = on_ready
            if self._worker_running:
                self._needs_recheck = True
                return self._render_data

        # Idle fast-path: zero-copy check of transform/structure versions + config + clip plane
        fast_state = _fast_target_state_key(target, transform=transform)
        fast_key = self._make_request_key(fast_state, config, clip_plane, clip_plane_active)

        with self._lock:
            if fast_key == self._completed_fast_key and self._render_data is not None:
                return self._render_data

        # State changed while idle -> take ONE snapshot of the current state and start worker
        mesh_pairs, fp, t_name, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(
            target, transform=transform
        )
        req_key = self._make_request_key(fp, config, clip_plane, clip_plane_active)

        with self._lock:
            if req_key == self._completed_request_key and self._render_data is not None:
                self._completed_fast_key = fast_key
                return self._render_data
            if self._worker_running:
                self._needs_recheck = True
                return self._render_data

            cfg_copy = replace(config)
            cp_copy = (
                (np.asarray(clip_plane[0], dtype=np.float32).copy(), float(clip_plane[1]))
                if clip_plane is not None
                else None
            )
            req = (
                self._generation,
                fast_key,
                req_key,
                mesh_pairs,
                fp,
                t_name,
                all_analytical,
                leaf_snapshots,
                cfg_copy,
                cp_copy,
                bool(clip_plane_active),
            )
            self._worker_running = True
            self._needs_recheck = False
            self._idle_event.clear()
            t = threading.Thread(target=self._run_single_build, args=(req,), name="SDFInspectionWorker", daemon=True)
            t.start()
            return self._render_data


# ---------------------------------------------------------------------------
# High-Level Programmatic & Bridge SDF Inspection Queries
# ---------------------------------------------------------------------------

_MODE_ALIASES: Dict[str, SDFDisplayMode] = {
    "opaque": SDFDisplayMode.OPAQUE_3D_HEATMAP,
    "opaque_3d": SDFDisplayMode.OPAQUE_3D_HEATMAP,
    "opaque-3d": SDFDisplayMode.OPAQUE_3D_HEATMAP,
    "opaque_3d_heatmap": SDFDisplayMode.OPAQUE_3D_HEATMAP,
    "transparent": SDFDisplayMode.TRANSPARENT_3D_HEATMAP,
    "transparent_3d": SDFDisplayMode.TRANSPARENT_3D_HEATMAP,
    "transparent-3d": SDFDisplayMode.TRANSPARENT_3D_HEATMAP,
    "transparent_3d_heatmap": SDFDisplayMode.TRANSPARENT_3D_HEATMAP,
    "points": SDFDisplayMode.GRID_POINTS,
    "grid": SDFDisplayMode.GRID_POINTS,
    "grid_points": SDFDisplayMode.GRID_POINTS,
    "grid-points": SDFDisplayMode.GRID_POINTS,
    "streamlines": SDFDisplayMode.STREAMLINES,
    "flows": SDFDisplayMode.STREAMLINES,
    "flow": SDFDisplayMode.STREAMLINES,
    "iso": SDFDisplayMode.ISO_OPAQUE,
    "iso_opaque": SDFDisplayMode.ISO_OPAQUE,
    "iso-opaque": SDFDisplayMode.ISO_OPAQUE,
    "iso_transparent": SDFDisplayMode.ISO_TRANSPARENT,
    "iso-transparent": SDFDisplayMode.ISO_TRANSPARENT,
    "iso_wireframe": SDFDisplayMode.ISO_WIREFRAME,
    "iso-wireframe": SDFDisplayMode.ISO_WIREFRAME,
    "wireframe": SDFDisplayMode.ISO_WIREFRAME,
    "slice": SDFDisplayMode.SLICE_2D_HEATMAP,
    "2d": SDFDisplayMode.SLICE_2D_HEATMAP,
    "2d_slice": SDFDisplayMode.SLICE_2D_HEATMAP,
    "2d-slice": SDFDisplayMode.SLICE_2D_HEATMAP,
    "slice_2d": SDFDisplayMode.SLICE_2D_HEATMAP,
    "slice-2d": SDFDisplayMode.SLICE_2D_HEATMAP,
    "slice_2d_heatmap": SDFDisplayMode.SLICE_2D_HEATMAP,
}


def resolve_sdf_display_mode(mode: Any) -> SDFDisplayMode:
    """Resolve an ``SDFDisplayMode`` from an enum, full UI label, or short CLI slug."""
    if isinstance(mode, SDFDisplayMode):
        return mode
    raw = str(mode or "").strip()
    if not raw:
        return SDFDisplayMode.SLICE_2D_HEATMAP
    for m in SDFDisplayMode:
        if raw.lower() in (m.value.lower(), m.name.lower()):
            return m
    key = raw.lower().replace(" ", "_")
    if key in _MODE_ALIASES:
        return _MODE_ALIASES[key]
    valid = ", ".join(sorted({"2d_slice", "opaque_3d", "transparent_3d", "grid_points", "streamlines", "iso_opaque", "iso_transparent", "iso_wireframe"}))
    raise ValueError(f"Unknown SDF display mode '{mode}'. Valid modes: {valid}")


def _critical_type_from_shape(shape_type: ShapeType, curvature_sign: int) -> str:
    if curvature_sign > 0:
        return "attractor"
    if curvature_sign < 0:
        return "repeller"
    if shape_type == ShapeType.SADDLE:
        return "saddle"
    return "flat"


def summarize_target_sdf(
    target: Any,
    *,
    resolution: int = 28,
) -> Dict[str, Any]:
    """Compute a summary of the 3D SDF over ``target`` (bounds, global min/max, interior volume, analytical flag)."""
    mesh_pairs, _, t_name, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(target)
    grid = _compute_sdf_grid_from_snapshot(mesh_pairs, all_analytical, leaf_snapshots, resolution)
    if grid is None:
        raise ValueError("Target has no valid geometry for SDF evaluation.")

    vals = grid.values
    min_flat = int(np.argmin(vals))
    max_flat = int(np.argmax(vals))
    min_ijk = np.unravel_index(min_flat, vals.shape)
    max_ijk = np.unravel_index(max_flat, vals.shape)
    min_pos = grid.origin + np.asarray(min_ijk, dtype=np.float64) * grid.spacing
    max_pos = grid.origin + np.asarray(max_ijk, dtype=np.float64) * grid.spacing

    voxel_vol = float(np.prod(grid.spacing))
    interior_mask = vals <= 0.0
    interior_voxels = int(np.count_nonzero(interior_mask))
    total_voxels = int(vals.size)

    bmin = grid.origin
    bmax = grid.origin + (np.asarray(grid.shape, dtype=np.float64) - 1.0) * grid.spacing

    return {
        "target": t_name,
        "analytical_sdf": bool(all_analytical),
        "grid_shape": [int(s) for s in grid.shape],
        "voxel_spacing_mm": [round(float(s), 4) for s in grid.spacing],
        "pitch_mm": round(float(grid.pitch_mm), 4),
        "bbox_min": [round(float(v), 4) for v in bmin],
        "bbox_max": [round(float(v), 4) for v in bmax],
        "global_min": {
            "value_mm": round(float(vals[min_ijk]), 5),
            "position": [round(float(c), 4) for c in min_pos],
        },
        "global_max": {
            "value_mm": round(float(vals[max_ijk]), 5),
            "position": [round(float(c), 4) for c in max_pos],
        },
        "interior_voxels": interior_voxels,
        "total_voxels": total_voxels,
        "interior_fraction": round(float(interior_voxels / max(1, total_voxels)), 5),
        "estimated_volume_mm3": round(float(interior_voxels * voxel_vol), 3),
    }


def probe_target_sdf(
    target: Any,
    points: Any,
    *,
    resolution: int = 32,
    include_hessian: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate SDF value, gradient, Laplacian, and optional Hessian shape/critical classification
    at one or more 3D world-space query points.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("points must have shape (3,) or (N, 3) with N >= 1.")

    mesh_pairs, _, t_name, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(target)
    grid = _compute_sdf_grid_from_snapshot(mesh_pairs, all_analytical, leaf_snapshots, resolution)
    if grid is None:
        raise ValueError("Target has no valid geometry for SDF probing.")

    # Use exact analytical SDF values when available; otherwise sample the grid
    exact_used = False
    if all_analytical and hasattr(target, "signed_distance"):
        try:
            raw_d = target.signed_distance(pts.astype(np.float32))
            sdf_vals = np.asarray(raw_d, dtype=np.float64).reshape(-1)
            if len(sdf_vals) == len(pts) and np.all(np.isfinite(sdf_vals)):
                exact_used = True
            else:
                sdf_vals = np.asarray(grid.sample(pts, sigma=0.0), dtype=np.float64).reshape(-1)
        except Exception:
            sdf_vals = np.asarray(grid.sample(pts, sigma=0.0), dtype=np.float64).reshape(-1)
    else:
        sdf_vals = np.asarray(grid.sample(pts, sigma=0.0), dtype=np.float64).reshape(-1)

    grads = np.asarray(grid.gradient(pts, sigma=1.0), dtype=np.float64).reshape(len(pts), 3)
    grad_norms = np.linalg.norm(grads, axis=1)
    hessians = np.asarray(grid.hessian(pts, sigma=1.2), dtype=np.float64).reshape(len(pts), 3, 3) if include_hessian else None

    bmin = grid.origin
    bmax = grid.origin + (np.asarray(grid.shape, dtype=np.float64) - 1.0) * grid.spacing
    results: List[Dict[str, Any]] = []
    for i in range(len(pts)):
        p = pts[i]
        val = float(sdf_vals[i])
        g = grads[i]
        gn = float(grad_norms[i])
        in_bbox = bool(np.all((p >= bmin) & (p <= bmax)))
        region = "surface" if abs(val) <= 1e-4 else ("inside" if val < 0.0 else "outside")
        entry: Dict[str, Any] = {
            "point": [round(float(c), 4) for c in p],
            "sdf_mm": round(val, 5),
            "region": region,
            "in_bbox": in_bbox,
            "gradient": [round(float(c), 5) for c in g],
            "gradient_norm": round(gn, 5),
        }
        if hessians is not None:
            H = hessians[i]
            lap = float(np.trace(H))
            info = classify_local_shape(H, mode="sdf_valley")
            entry["laplacian"] = round(lap, 5)
            entry["shape_type"] = info.shape_type.value
            entry["critical_type"] = _critical_type_from_shape(info.shape_type, info.curvature_sign)
            entry["curvature_sign"] = int(info.curvature_sign)
            entry["eigenvalues"] = [round(float(e), 5) for e in info.eigenvalues]
            entry["sphericity"] = round(float(info.sphericity), 4)
            entry["cylindricity"] = round(float(info.cylindricity), 4)
            entry["planarity"] = round(float(info.planarity), 4)
            if info.primary_axis is not None:
                entry["primary_axis"] = [round(float(c), 4) for c in info.primary_axis]
            if info.plane_normal is not None:
                entry["plane_normal"] = [round(float(c), 4) for c in info.plane_normal]
        results.append(entry)

    return {
        "target": t_name,
        "analytical_sdf": exact_used,
        "grid_shape": [int(s) for s in grid.shape],
        "count": len(results),
        "probes": results,
    }


def extract_target_sdf_flows(
    target: Any,
    *,
    seeds: Any = None,
    direction: str = "descent",
    resolution: int = 28,
    stride: float = 3.0,
    max_steps: int = 32,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    max_paths: int = 200,
) -> Dict[str, Any]:
    """
    Trace 3D SDF gradient flow streamlines (``descent`` toward local minima or ``ascent``
    toward local maxima) from explicit seed points or a strided 3D grid inside ``[min_val, max_val]``.
    """
    dir_key = str(direction or "descent").strip().lower()
    if dir_key not in ("descent", "ascent"):
        raise ValueError(f"direction must be 'descent' or 'ascent', got '{direction}'")
    sign = -1.0 if dir_key == "descent" else 1.0

    mesh_pairs, _, t_name, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(target)
    grid = _compute_sdf_grid_from_snapshot(mesh_pairs, all_analytical, leaf_snapshots, resolution)
    if grid is None:
        raise ValueError("Target has no valid geometry for SDF flow tracing.")

    actual_min = float(np.min(grid.values))
    actual_max = float(np.max(grid.values))
    vmin = float(min_val) if min_val is not None else actual_min
    vmax = float(max_val) if max_val is not None else min(0.0, actual_max) if dir_key == "descent" else actual_max
    if vmax < vmin:
        vmin, vmax = actual_min, actual_max

    if seeds is not None:
        seed_pts = np.asarray(seeds, dtype=np.float64)
        if seed_pts.ndim == 1:
            seed_pts = seed_pts.reshape(1, -1)
        if seed_pts.ndim != 2 or seed_pts.shape[1] != 3:
            raise ValueError("seeds must have shape (3,) or (N, 3).")
    else:
        st = max(0.5, float(stride))
        nx, ny, nz = grid.shape
        xs = np.arange(0.0, float(nx - 1) + 1e-6, st, dtype=np.float64)
        ys = np.arange(0.0, float(ny - 1) + 1e-6, st, dtype=np.float64)
        zs = np.arange(0.0, float(nz - 1) + 1e-6, st, dtype=np.float64)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        cand = grid.origin[None, :] + np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * grid.spacing[None, :]
        cvals = np.asarray(grid.sample(cand, sigma=0.0), dtype=np.float64)
        seed_pts = cand[(cvals >= vmin) & (cvals <= vmax)]

    limit = max(1, int(max_paths))
    truncated = len(seed_pts) > limit
    if truncated:
        idx = np.linspace(0, len(seed_pts) - 1, limit, dtype=np.int64)
        seed_pts = seed_pts[idx]

    if len(seed_pts) == 0:
        return {
            "target": t_name,
            "direction": dir_key,
            "grid_shape": [int(s) for s in grid.shape],
            "count": 0,
            "truncated": False,
            "flows": [],
        }

    step_mm = 0.65 * grid.pitch_mm
    n_steps = max(2, int(max_steps))
    cur = seed_pts.copy()
    cur_val = np.asarray(grid.sample(cur, sigma=1.0), dtype=np.float64)
    start_vals = np.asarray(grid.sample(cur, sigma=0.0), dtype=np.float64)
    trajectories: List[List[List[float]]] = [[[round(float(c), 4) for c in p]] for p in cur]
    active = np.ones(len(cur), dtype=bool)
    converged = np.zeros(len(cur), dtype=bool)

    for _ in range(n_steps):
        act_idx = np.where(active)[0]
        if len(act_idx) == 0:
            break
        p_act = cur[act_idx]
        g = grid.gradient(p_act, sigma=1.1)
        gn = np.linalg.norm(g, axis=1)
        moving = gn > 1e-3
        if not np.any(moving):
            converged[act_idx] = True
            break
        m_idx = act_idx[moving]
        stopped_grad = act_idx[~moving]
        converged[stopped_grad] = True
        active[stopped_grad] = False

        p_m = p_act[moving]
        d_m = sign * g[moving] / gn[moving, None]
        nxt = p_m + d_m * step_mm
        nxt_val = np.asarray(grid.sample(nxt, sigma=1.0), dtype=np.float64)
        if dir_key == "descent":
            improved = nxt_val < (cur_val[m_idx] - 1e-3)
        else:
            improved = nxt_val > (cur_val[m_idx] + 1e-3)

        imp_idx = m_idx[improved]
        fail_idx = m_idx[~improved]
        converged[fail_idx] = True
        active[fail_idx] = False
        if len(imp_idx) == 0:
            break

        cur[imp_idx] = nxt[improved]
        cur_val[imp_idx] = nxt_val[improved]
        for local_k, global_i in enumerate(imp_idx):
            trajectories[int(global_i)].append([round(float(c), 4) for c in nxt[improved][local_k]])

    end_vals = np.asarray(grid.sample(cur, sigma=0.0), dtype=np.float64)
    flows: List[Dict[str, Any]] = []
    for i in range(len(cur)):
        path = trajectories[i]
        flows.append({
            "start": path[0],
            "end": path[-1],
            "start_sdf_mm": round(float(start_vals[i]), 5),
            "end_sdf_mm": round(float(end_vals[i]), 5),
            "steps": len(path) - 1,
            "converged": bool(converged[i]),
            "path": path,
        })

    return {
        "target": t_name,
        "direction": dir_key,
        "grid_shape": [int(s) for s in grid.shape],
        "count": len(flows),
        "truncated": truncated,
        "flows": flows,
    }


def extract_target_sdf_extrema(
    target: Any,
    *,
    resolution: int = 28,
    kind: str = "all",
    stride: float = 1.0,
    settle_iters: int = 10,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    max_points: int = 250,
) -> Dict[str, Any]:
    """
    Extract SDF global extrema, settled interior local minima / medial attractors (classified by
    Hessian ``ShapeType``), discrete 26-neighbor local maxima (e.g. trapped interior voids or peaks),
    and saddle points.
    """
    kind_key = str(kind or "all").strip().lower()
    if kind_key not in ("all", "minima", "maxima", "saddles"):
        raise ValueError(f"kind must be 'all', 'minima', 'maxima', or 'saddles', got '{kind}'")

    mesh_pairs, _, t_name, all_analytical, leaf_snapshots = _snapshot_target_for_sdf(target)
    grid = _compute_sdf_grid_from_snapshot(mesh_pairs, all_analytical, leaf_snapshots, resolution)
    if grid is None:
        raise ValueError("Target has no valid geometry for SDF extrema extraction.")

    vals = grid.values
    actual_min = float(np.min(vals))
    actual_max = float(np.max(vals))
    vmin = float(min_val) if min_val is not None else actual_min
    vmax = float(max_val) if max_val is not None else actual_max

    min_ijk = np.unravel_index(int(np.argmin(vals)), vals.shape)
    max_ijk = np.unravel_index(int(np.argmax(vals)), vals.shape)
    global_min = {
        "value_mm": round(float(vals[min_ijk]), 5),
        "position": [round(float(c), 4) for c in (grid.origin + np.asarray(min_ijk, dtype=np.float64) * grid.spacing)],
    }
    global_max = {
        "value_mm": round(float(vals[max_ijk]), 5),
        "position": [round(float(c), 4) for c in (grid.origin + np.asarray(max_ijk, dtype=np.float64) * grid.spacing)],
    }

    limit = max(1, int(max_points))
    minima_list: List[Dict[str, Any]] = []
    saddles_list: List[Dict[str, Any]] = []
    maxima_list: List[Dict[str, Any]] = []

    if kind_key in ("all", "minima", "saddles"):
        med_pts, _ = build_hessian_minima_overlay(
            grid,
            vmin,
            min(vmax, 0.0),
            stride=stride,
            settle_iters=settle_iters,
        )
        if len(med_pts) > 0:
            med_d = np.asarray(grid.sample(med_pts, sigma=0.0), dtype=np.float64)
            med_H = np.asarray(grid.hessian(med_pts, sigma=1.3), dtype=np.float64)
            order = np.argsort(med_d)
            for idx in order:
                p = med_pts[int(idx)]
                info = classify_local_shape(med_H[int(idx)], mode="sdf_valley")
                rec: Dict[str, Any] = {
                    "position": [round(float(c), 4) for c in p],
                    "sdf_mm": round(float(med_d[int(idx)]), 5),
                    "shape_type": info.shape_type.value,
                    "critical_type": _critical_type_from_shape(info.shape_type, info.curvature_sign),
                    "eigenvalues": [round(float(e), 5) for e in info.eigenvalues],
                }
                if info.primary_axis is not None:
                    rec["primary_axis"] = [round(float(c), 4) for c in info.primary_axis]
                if info.shape_type == ShapeType.SADDLE:
                    if len(saddles_list) < limit:
                        saddles_list.append(rec)
                elif len(minima_list) < limit:
                    minima_list.append(rec)

    if kind_key in ("all", "maxima"):
        # 26-neighbor discrete local maxima inside the interior of the grid (excluding outer border)
        nx, ny, nz = vals.shape
        if nx >= 3 and ny >= 3 and nz >= 3:
            center = vals[1:-1, 1:-1, 1:-1]
            is_max = np.ones_like(center, dtype=bool)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        if di == 0 and dj == 0 and dk == 0:
                            continue
                        nb = vals[1 + di : nx - 1 + di, 1 + dj : ny - 1 + dj, 1 + dk : nz - 1 + dk]
                        is_max &= center >= nb
            # Require strict superiority over at least one neighbor to skip flat regions
            strict = np.zeros_like(center, dtype=bool)
            for di, dj, dk in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                nb = vals[1 + di : nx - 1 + di, 1 + dj : ny - 1 + dj, 1 + dk : nz - 1 + dk]
                strict |= center > (nb + 1e-6)
            is_max &= strict & (center >= vmin) & (center <= vmax)
            coords = np.argwhere(is_max)
            if len(coords) > 0:
                ijk = coords + 1
                max_pts = grid.origin[None, :] + ijk.astype(np.float64) * grid.spacing[None, :]
                max_vals = vals[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
                order_mx = np.argsort(-max_vals)[:limit]
                sel_pts = max_pts[order_mx]
                sel_vals = max_vals[order_mx]
                sel_H = np.asarray(grid.hessian(sel_pts, sigma=1.2), dtype=np.float64)
                for k in range(len(sel_pts)):
                    info = classify_local_shape(sel_H[k], mode="sdf_valley")
                    maxima_list.append({
                        "position": [round(float(c), 4) for c in sel_pts[k]],
                        "sdf_mm": round(float(sel_vals[k]), 5),
                        "shape_type": info.shape_type.value,
                        "critical_type": _critical_type_from_shape(info.shape_type, info.curvature_sign),
                        "eigenvalues": [round(float(e), 5) for e in info.eigenvalues],
                    })

    return {
        "target": t_name,
        "kind": kind_key,
        "grid_shape": [int(s) for s in grid.shape],
        "global_min": global_min,
        "global_max": global_max,
        "minima_count": len(minima_list),
        "maxima_count": len(maxima_list),
        "saddles_count": len(saddles_list),
        "minima": minima_list,
        "maxima": maxima_list,
        "saddles": saddles_list,
    }


def render_sdf_screenshot_to_file(
    filepath: Any,
    model: Any,
    *,
    target: Any = None,
    config: Optional[SDFInspectionConfig] = None,
    clip_plane: Optional[Tuple[np.ndarray, float]] = None,
    clip_enabled: bool = False,
    cap: bool = True,
    view: str = "iso",
    width: int = 800,
    height: int = 600,
    render_mode: str = "Shaded",
    live_camera: Any = None,
) -> Dict[str, Any]:
    """
    Render an offscreen OpenGL PNG/JPEG screenshot of ``model`` with an SDF inspection overlay
    (2D slice heatmap, 3D opaque/transparent heatmap, streamlines, isosurfaces, grid points,
    Hessian minima markers, and optional live-slicer clipping plane).
    """
    import copy
    from pathlib import Path
    from PIL import Image

    from ..rendering.gl_preview import HAS_OPENGL, OpenGLOffscreenRenderer
    from ..rendering.image_renderer import setup_camera_for_scene

    if not HAS_OPENGL:
        raise RuntimeError("OpenGL offscreen renderer is required for SDF inspection screenshots.")

    cfg = replace(config) if config is not None else SDFInspectionConfig(enabled=True)
    cfg.enabled = True
    sdf_target = target if target is not None else model

    cache = SDFInspectionCache()
    sdf_data = cache.get_or_build(
        sdf_target,
        cfg,
        clip_plane=clip_plane,
        clip_plane_active=bool(clip_enabled and clip_plane is not None),
    )

    w = max(64, int(width))
    h = max(64, int(height))
    if live_camera is not None and str(view or "").strip().lower() in ("live", "viewport", "current"):
        cam = copy.deepcopy(live_camera)
    else:
        cam = setup_camera_for_scene(
            model=sdf_target,
            orientation=str(view or "iso"),
            aspect=float(w) / float(h),
        )

    glr = OpenGLOffscreenRenderer(width=w, height=h)
    try:
        if clip_plane is not None and clip_enabled:
            n_vec, d_val = clip_plane
            glr.set_clip_plane(axis=n_vec, offset=float(d_val), flip=False, enabled=True, cap=bool(cap))
        else:
            glr.clear_clip_plane()

        px = glr.render(
            camera=cam,
            model=model,
            render_mode=str(render_mode or "Shaded"),
            selected_object=target if target is not None and target is not model else None,
            sdf_data=sdf_data,
            hide_model=bool(cfg.hide_original_mesh),
        )
        if px is None:
            raise RuntimeError("OpenGL offscreen renderer returned no framebuffer.")
        rgba = np.clip(
            np.asarray(px, dtype=np.float32).reshape((h, w, 4)) * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)
    finally:
        glr.cleanup()

    out_path = Path(str(filepath)).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgba, mode="RGBA")
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        img = img.convert("RGB")
    img.save(str(out_path))

    return {
        "status": "ok",
        "filepath": str(out_path),
        "width": w,
        "height": h,
        "view": str(view or "iso"),
        "mode": cfg.mode.value,
        "resolution": int(cfg.resolution),
        "target": sdf_data.target_name if sdf_data is not None else "",
        "actual_min": round(float(sdf_data.actual_min), 5) if sdf_data is not None else None,
        "actual_max": round(float(sdf_data.actual_max), 5) if sdf_data is not None else None,
        "show_hessian_minima": bool(cfg.show_hessian_minima),
        "hide_original_mesh": bool(cfg.hide_original_mesh),
        "clip_enabled": bool(clip_enabled and clip_plane is not None),
    }


__all__ = [
    "SDFDisplayMode",
    "SDFInspectionCache",
    "SDFInspectionConfig",
    "SDFRenderData",
    "build_2d_slice_heatmap",
    "build_grid_points",
    "build_hessian_minima_overlay",
    "build_isosurfaces",
    "build_opaque_3d_heatmap",
    "build_streamlines",
    "build_transparent_3d_heatmap",
    "compute_target_sdf_grid",
    "extract_target_sdf_extrema",
    "extract_target_sdf_flows",
    "probe_target_sdf",
    "render_sdf_screenshot_to_file",
    "resolve_sdf_display_mode",
    "sdf_value_to_rgba",
    "summarize_target_sdf",
]
