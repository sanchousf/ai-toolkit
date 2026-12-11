"""
Mesh Subdivision & Tessellation Module.

Provides watertight-preserving mesh tessellation to increase polygon density:
- Uniform 1-to-4 midpoint subdivision (`method="midpoint"`).
- Adaptive Red-Green conforming edge-length subdivision (`max_edge_length=...`)
  with zero T-junctions.
- Smooth Loop subdivision (`method="loop"`).
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np

from ..geometry.object import MeshObject
from ..geometry.part import CADPart


def _subdivide_midpoint_once(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 1-to-4 midpoint subdivision preserving exact watertight 2-manifold topology."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    m = len(f)
    if m == 0:
        return v, f

    edges = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1).reshape(-1, 2)
    edges_sorted = np.sort(edges, axis=1)
    unique_edges, inverse = np.unique(edges_sorted, axis=0, return_inverse=True)

    mids = 0.5 * (v[unique_edges[:, 0]] + v[unique_edges[:, 1]])
    new_verts = np.vstack([v, mids])

    mid_ids = (len(v) + inverse).reshape(m, 3)
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    ab, bc, ca = mid_ids[:, 0], mid_ids[:, 1], mid_ids[:, 2]

    new_faces = np.vstack([
        np.stack([a, ab, ca], axis=-1),
        np.stack([ab, b, bc], axis=-1),
        np.stack([ca, bc, c], axis=-1),
        np.stack([ab, bc, ca], axis=-1),
    ]).astype(np.int32)

    return new_verts, new_faces


def _subdivide_conforming_max_edge(
    verts: np.ndarray,
    faces: np.ndarray,
    max_edge_length: float,
    max_iterations: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adaptive Red-Green conforming subdivision that splits all edges longer than
    `max_edge_length` with zero T-junctions, preserving watertightness on every pass.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if len(f) == 0 or max_edge_length <= 0.0:
        return v, f

    for _ in range(max(1, int(max_iterations))):
        m = len(f)
        edges = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1).reshape(-1, 2)
        edges_sorted = np.sort(edges, axis=1)
        unique_edges, inverse = np.unique(edges_sorted, axis=0, return_inverse=True)

        edge_lens = np.linalg.norm(v[unique_edges[:, 1]] - v[unique_edges[:, 0]], axis=-1)
        split_edge_mask = edge_lens > max_edge_length
        if not np.any(split_edge_mask):
            break

        split_edge_indices = np.where(split_edge_mask)[0]
        mids = 0.5 * (v[unique_edges[split_edge_indices, 0]] + v[unique_edges[split_edge_indices, 1]])

        edge_to_mid = np.full(len(unique_edges), -1, dtype=np.int32)
        edge_to_mid[split_edge_indices] = np.arange(len(v), len(v) + len(mids), dtype=np.int32)

        v = np.vstack([v, mids])
        f_mids = edge_to_mid[inverse].reshape(m, 3)  # (ab, bc, ca)
        is_split = f_mids >= 0
        split_count = is_split.sum(axis=1)

        out_chunks = []

        # Case 0: unsplit triangles
        c0 = split_count == 0
        if np.any(c0):
            out_chunks.append(f[c0])

        # Case 3: all 3 edges split -> 1-to-4
        c3 = split_count == 3
        if np.any(c3):
            fc = f[c3]
            mc = f_mids[c3]
            a, b, c = fc[:, 0], fc[:, 1], fc[:, 2]
            ab, bc, ca = mc[:, 0], mc[:, 1], mc[:, 2]
            out_chunks.append(np.stack([a, ab, ca], axis=-1))
            out_chunks.append(np.stack([ab, b, bc], axis=-1))
            out_chunks.append(np.stack([ca, bc, c], axis=-1))
            out_chunks.append(np.stack([ab, bc, ca], axis=-1))

        # Case 1: 1 edge split -> 1-to-2
        c1 = split_count == 1
        if np.any(c1):
            fc = f[c1]
            mc = f_mids[c1]
            sc = is_split[c1]
            for e_idx, (r0, r1, r2) in enumerate(((0, 1, 2), (1, 2, 0), (2, 0, 1))):
                sub = sc[:, e_idx]
                if np.any(sub):
                    fs = fc[sub]
                    mid_v = mc[sub, e_idx]
                    a, b, c = fs[:, r0], fs[:, r1], fs[:, r2]
                    out_chunks.append(np.stack([a, mid_v, c], axis=-1))
                    out_chunks.append(np.stack([mid_v, b, c], axis=-1))

        # Case 2: 2 edges split -> 1-to-3
        c2 = split_count == 2
        if np.any(c2):
            fc = f[c2]
            mc = f_mids[c2]
            sc = is_split[c2]
            for e_unsplit, (r0, r1, r2, m_ab_i, m_ca_i) in enumerate((
                (2, 0, 1, 2, 1),
                (0, 1, 2, 0, 2),
                (1, 2, 0, 1, 0),
            )):
                sub = ~sc[:, e_unsplit]
                if np.any(sub):
                    fs = fc[sub]
                    ms = mc[sub]
                    a, b, c = fs[:, r0], fs[:, r1], fs[:, r2]
                    ab = ms[:, m_ab_i]
                    ca = ms[:, m_ca_i]
                    out_chunks.append(np.stack([a, ab, ca], axis=-1))
                    d_ab_c = np.linalg.norm(v[ab] - v[c], axis=-1)
                    d_b_ca = np.linalg.norm(v[b] - v[ca], axis=-1)
                    use_ab_c = d_ab_c <= d_b_ca
                    if np.any(use_ab_c):
                        out_chunks.append(np.stack([ab[use_ab_c], b[use_ab_c], c[use_ab_c]], axis=-1))
                        out_chunks.append(np.stack([ab[use_ab_c], c[use_ab_c], ca[use_ab_c]], axis=-1))
                    use_b_ca = ~use_ab_c
                    if np.any(use_b_ca):
                        out_chunks.append(np.stack([ab[use_b_ca], b[use_b_ca], ca[use_b_ca]], axis=-1))
                        out_chunks.append(np.stack([b[use_b_ca], c[use_b_ca], ca[use_b_ca]], axis=-1))

        f = np.vstack(out_chunks).astype(np.int32)

    return v, f


def subdivide_mesh(
    source: MeshObject,
    iterations: int = 1,
    max_edge_length: Optional[float] = None,
    method: str = "midpoint",
    max_iterations: int = 8,
    copy_object: bool = True,
    name: Optional[str] = None,
) -> MeshObject:
    """
    Tessellate / subdivide a MeshObject to increase triangle resolution while
    preserving watertight 2-manifold topology.

    Args:
        source: Input MeshObject.
        iterations: Number of uniform subdivision passes (used when `max_edge_length` is None).
        max_edge_length: Optional target maximum edge length in mm. When set, performs
            adaptive Red-Green conforming subdivision (zero T-junctions) until all edges
            are <= `max_edge_length` (up to `max_iterations` passes).
        method: Subdivision scheme when `max_edge_length` is None:
            - "midpoint" (default): Flat 1-to-4 midpoint split (exact shape preservation).
            - "loop": Smooth Loop subdivision (via trimesh) for organic smoothing.
        max_iterations: Maximum passes for `max_edge_length` adaptive subdivision.
        copy_object: If True (default), returns a new CADPart preserving source transform.
            If False, mutates `source` vertices/faces in place.
        name: Optional name for the resulting object.

    Returns:
        Subdivided MeshObject / CADPart.
    """
    _ = source.get_faces()
    verts = np.asarray(source._vertices, dtype=np.float64)
    faces = np.asarray(source._faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        return copy.deepcopy(source) if copy_object else source

    if max_edge_length is not None:
        new_verts, new_faces = _subdivide_conforming_max_edge(
            verts,
            faces,
            max_edge_length=float(max_edge_length),
            max_iterations=max_iterations,
        )
    else:
        m_str = str(method).lower().strip()
        iters = max(0, int(iterations))
        if m_str == "loop" and iters > 0:
            import trimesh
            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            tm_sub = tm.subdivide_loop(iterations=iters)
            new_verts = np.asarray(tm_sub.vertices, dtype=np.float64)
            new_faces = np.asarray(tm_sub.faces, dtype=np.int32)
        elif m_str == "midpoint":
            new_verts, new_faces = verts, faces
            for _ in range(iters):
                new_verts, new_faces = _subdivide_midpoint_once(new_verts, new_faces)
        else:
            raise ValueError(f"Unknown subdivide_mesh method '{method}'. Use 'midpoint' or 'loop'.")

    if not copy_object:
        source.vertices = new_verts.astype(np.float32)
        source.faces = new_faces.astype(np.int32)
        source._mesh_cached = True
        source._mesh_sdf = None
        source.recompute_normals()
        if name is not None:
            source.name = name
        return source

    part = CADPart(
        name=name or f"{getattr(source, 'name', 'Mesh')}_Subdivided",
        vertices=new_verts.astype(np.float32),
        faces=new_faces.astype(np.int32),
        color=getattr(source, "color", (64, 150, 240, 255)),
        material=getattr(source, "material", "Generic"),
    )
    part.position = np.asarray(source.position, dtype=np.float32).copy()
    part.quaternion = np.asarray(source.quaternion, dtype=np.float32).copy()
    part.scale = np.asarray(source.scale, dtype=np.float32).copy()
    return part


tessellate_mesh = subdivide_mesh


__all__ = [
    "subdivide_mesh",
    "tessellate_mesh",
]
