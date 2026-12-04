"""
Surface Displacement Modifier Module.

Deforms any MeshObject surface using 2D/3D NoiseGenerators, 2D float textures/heightmaps,
or custom callables across 3D local/world coordinates, seamless triplanar projection,
planar (XY/XZ/YZ), cylindrical, or spherical UV mapping.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

from ..geometry.object import MeshObject
from ..geometry.part import CADPart
from ..noise_generator.base import NoiseGenerator
from .subdivide import subdivide_mesh


DisplacementSource = Union[NoiseGenerator, np.ndarray, Callable[..., Any]]


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth outward vertex normals of shape (N, 3)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n_verts = len(v)
    normals = np.zeros((n_verts, 3), dtype=np.float64)
    if n_verts == 0 or len(f) == 0:
        return normals

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    face_cross = np.cross(v1 - v0, v2 - v0)

    np.add.at(normals, f[:, 0], face_cross)
    np.add.at(normals, f[:, 1], face_cross)
    np.add.at(normals, f[:, 2], face_cross)

    lens = np.linalg.norm(normals, axis=-1, keepdims=True)
    safe = np.where(lens > 1e-12, lens, 1.0)
    return normals / safe


def _sample_texture_2d(
    texture: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    tile: bool = True,
) -> np.ndarray:
    """Bilinearly sample a 2D float map (H, W) or image (H, W, C) at coordinates (u, v)."""
    tex = np.asarray(texture, dtype=np.float64)
    if tex.ndim == 3:
        tex = tex[..., :3].mean(axis=-1)
    if tex.ndim != 2 or tex.shape[0] == 0 or tex.shape[1] == 0:
        raise ValueError(f"2D displacement texture must have shape (H, W) or (H, W, C), got {tex.shape}.")

    h, w = tex.shape
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    if tile:
        u_norm = np.mod(u_arr, 1.0)
        v_norm = np.mod(v_arr, 1.0)
        fx = u_norm * w
        fy = v_norm * h
        x0 = np.floor(fx).astype(np.int64) % w
        y0 = np.floor(fy).astype(np.int64) % h
        x1 = (x0 + 1) % w
        y1 = (y0 + 1) % h
    else:
        u_norm = np.clip(u_arr, 0.0, 1.0)
        v_norm = np.clip(v_arr, 0.0, 1.0)
        fx = u_norm * (w - 1)
        fy = v_norm * (h - 1)
        x0 = np.clip(np.floor(fx).astype(np.int64), 0, w - 1)
        y0 = np.clip(np.floor(fy).astype(np.int64), 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)

    tx = fx - np.floor(fx)
    ty = fy - np.floor(fy)

    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]

    c0 = c00 * (1.0 - tx) + c10 * tx
    c1 = c01 * (1.0 - tx) + c11 * tx
    return c0 * (1.0 - ty) + c1 * ty


def _eval_source_2d(
    source: DisplacementSource,
    u: np.ndarray,
    v: np.ndarray,
    tile: bool,
) -> np.ndarray:
    if isinstance(source, NoiseGenerator):
        return np.asarray(source.generate2d(u, v), dtype=np.float64)
    if isinstance(source, np.ndarray):
        return _sample_texture_2d(source, u, v, tile=tile)
    if callable(source):
        res = source(u, v)
        arr = np.asarray(res, dtype=np.float64)
        return np.broadcast_to(arr, u.shape).copy()
    raise TypeError(f"Unsupported displacement source type: {type(source).__name__}")


def _eval_source_3d(
    source: DisplacementSource,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    if isinstance(source, NoiseGenerator):
        return np.asarray(source.generate3d(x, y, z), dtype=np.float64)
    if callable(source):
        res = source(x, y, z)
        arr = np.asarray(res, dtype=np.float64)
        return np.broadcast_to(arr, x.shape).copy()
    raise TypeError(
        "2D numpy array textures cannot be sampled directly in 3D 'local'/'world' mode; "
        "use mapping='triplanar', 'xy', 'xz', 'yz', 'cylindrical', or 'spherical'."
    )


def _infer_mapping(source: DisplacementSource) -> str:
    if isinstance(source, NoiseGenerator):
        return "local"
    if isinstance(source, np.ndarray):
        return "triplanar"
    if callable(source):
        try:
            sig = inspect.signature(source)
            positional = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if len(positional) == 2:
                return "xy"
        except (ValueError, TypeError):
            pass
        return "local"
    return "local"


def displace_mesh(
    source: MeshObject,
    displacement: DisplacementSource,
    amplitude: float = 1.0,
    midlevel: float = 0.0,
    mapping: str = "auto",
    uv_scale: Union[float, Tuple[float, float]] = 1.0,
    uv_offset: Tuple[float, float] = (0.0, 0.0),
    tile: bool = True,
    triplanar_sharpness: float = 4.0,
    direction: Optional[Sequence[float]] = None,
    mask_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Any]] = None,
    keep_flat_bottom: bool = False,
    flat_bottom_fade: float = 1.5,
    subdivide_iterations: int = 0,
    max_edge_length: Optional[float] = None,
    subdivide_method: str = "midpoint",
    copy_object: bool = True,
    name: Optional[str] = None,
) -> MeshObject:
    """
    Deform any MeshObject surface using a 2D/3D NoiseGenerator, a 2D float texture/heightmap
    array, or a custom callable.

    Supports both 3D spatial sampling (`mapping="local"` or `"world"` — seamless on arbitrary
    closed 3D solids like rocks with zero UV seams) and 2D UV/texture projections
    (`"triplanar"`, `"xy"`, `"xz"`, `"yz"`, `"cylindrical"`, `"spherical"`).
    """
    if max_edge_length is not None or subdivide_iterations > 0:
        target = subdivide_mesh(
            source,
            iterations=subdivide_iterations,
            max_edge_length=max_edge_length,
            method=subdivide_method,
            copy_object=copy_object,
            name=name or f"{getattr(source, 'name', 'Mesh')}_Displaced",
        )
    elif copy_object:
        _ = source.get_faces()
        target = CADPart(
            name=name or f"{getattr(source, 'name', 'Mesh')}_Displaced",
            vertices=np.asarray(source._vertices, dtype=np.float32).copy(),
            faces=np.asarray(source._faces, dtype=np.int32).copy(),
            color=getattr(source, "color", (64, 150, 240, 255)),
            material=getattr(source, "material", "Generic"),
        )
        target.position = np.asarray(source.position, dtype=np.float32).copy()
        target.quaternion = np.asarray(source.quaternion, dtype=np.float32).copy()
        target.scale = np.asarray(source.scale, dtype=np.float32).copy()
    else:
        target = source
        if name is not None:
            target.name = name

    _ = target.get_faces()
    verts_local = np.asarray(target._vertices, dtype=np.float64)
    faces = np.asarray(target._faces, dtype=np.int32)
    if len(verts_local) == 0 or len(faces) == 0:
        return target

    normals = _compute_vertex_normals(verts_local, faces)
    mode = _infer_mapping(displacement) if str(mapping).lower().strip() == "auto" else str(mapping).lower().strip()

    if isinstance(uv_scale, (int, float, np.number)):
        su, sv = float(uv_scale), float(uv_scale)
    else:
        su, sv = float(uv_scale[0]), float(uv_scale[1])
    ou, ov = float(uv_offset[0]), float(uv_offset[1])

    is_tex = isinstance(displacement, np.ndarray)
    v_min = verts_local.min(axis=0)
    v_max = verts_local.max(axis=0)
    v_span = np.maximum(v_max - v_min, 1e-6)
    v_center = 0.5 * (v_min + v_max)

    if mode == "local":
        raw = _eval_source_3d(displacement, verts_local[:, 0], verts_local[:, 1], verts_local[:, 2])
    elif mode == "world":
        verts_world = np.asarray(target.get_vertices(), dtype=np.float64)
        raw = _eval_source_3d(displacement, verts_world[:, 0], verts_world[:, 1], verts_world[:, 2])
    elif mode == "triplanar":
        scale_base = float(np.max(v_span)) if is_tex else 1.0
        px = (verts_local[:, 0] - (v_min[0] if is_tex else 0.0)) / scale_base
        py = (verts_local[:, 1] - (v_min[1] if is_tex else 0.0)) / scale_base
        pz = (verts_local[:, 2] - (v_min[2] if is_tex else 0.0)) / scale_base

        val_xy = _eval_source_2d(displacement, px * su + ou, py * sv + ov, tile=tile)
        val_yz = _eval_source_2d(displacement, py * su + ou, pz * sv + ov, tile=tile)
        val_xz = _eval_source_2d(displacement, px * su + ou, pz * sv + ov, tile=tile)

        w = np.abs(normals) ** max(1.0, float(triplanar_sharpness))
        w_sum = np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
        w = w / w_sum
        raw = w[:, 0] * val_yz + w[:, 1] * val_xz + w[:, 2] * val_xy
    elif mode in ("xy", "xz", "yz"):
        ax_u, ax_v = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[mode]
        if is_tex:
            u = (verts_local[:, ax_u] - v_min[ax_u]) / v_span[ax_u]
            v = (verts_local[:, ax_v] - v_min[ax_v]) / v_span[ax_v]
        else:
            u = verts_local[:, ax_u]
            v = verts_local[:, ax_v]
        raw = _eval_source_2d(displacement, u * su + ou, v * sv + ov, tile=tile)
    elif mode == "cylindrical":
        rel = verts_local - v_center
        theta = (np.arctan2(rel[:, 1], rel[:, 0]) + math.pi) / (2.0 * math.pi)
        v_coord = (verts_local[:, 2] - v_min[2]) / v_span[2]
        raw = _eval_source_2d(displacement, theta * su + ou, v_coord * sv + ov, tile=tile)
    elif mode == "spherical":
        rel = verts_local - v_center
        r = np.maximum(np.linalg.norm(rel, axis=-1), 1e-9)
        u_coord = (np.arctan2(rel[:, 1], rel[:, 0]) + math.pi) / (2.0 * math.pi)
        v_coord = np.arccos(np.clip(rel[:, 2] / r, -1.0, 1.0)) / math.pi
        raw = _eval_source_2d(displacement, u_coord * su + ou, v_coord * sv + ov, tile=tile)
    else:
        raise ValueError(
            f"Unknown displace_mesh mapping '{mapping}'. "
            "Use 'auto', 'local', 'world', 'triplanar', 'xy', 'xz', 'yz', 'cylindrical', or 'spherical'."
        )

    disp = (raw - float(midlevel)) * float(amplitude)

    if keep_flat_bottom:
        z_rel = verts_local[:, 2] - v_min[2]
        fade = max(1e-6, float(flat_bottom_fade))
        t = np.clip(z_rel / fade, 0.0, 1.0)
        disp = disp * (t * t * (3.0 - 2.0 * t))

    if mask_fn is not None:
        mask = np.asarray(
            mask_fn(verts_local[:, 0], verts_local[:, 1], verts_local[:, 2]),
            dtype=np.float64,
        )
        disp = disp * np.broadcast_to(mask, disp.shape)

    if direction is not None:
        d_vec = np.asarray(direction, dtype=np.float64).reshape(3)
        d_norm = float(np.linalg.norm(d_vec))
        d_unit = d_vec / d_norm if d_norm > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        new_verts = verts_local + disp[:, None] * d_unit[None, :]
    else:
        new_verts = verts_local + disp[:, None] * normals

    target.vertices = new_verts.astype(np.float32)
    target._mesh_cached = True
    target._mesh_sdf = None
    target.recompute_normals()
    return target


__all__ = [
    "DisplacementSource",
    "displace_mesh",
]
