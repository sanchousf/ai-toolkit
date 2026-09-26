"""
Signed Distance Field (SDF) Mesher Module.
Uses Marching / Walking Cubes algorithm with SDF evaluations and spatial gradients
to extract 3D isosurface meshes (vertices, faces, vertex/face normals).
Supports isotropic scalar resolution as well as anisotropic 3D vector resolution (nx, ny, nz).
"""

from __future__ import annotations
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple, Optional, Callable, Union, Sequence
import numpy as np

try:
    from skimage.measure import marching_cubes as _skimage_marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    from ..common.progress import ProgressManager
    from ..common.constants import DEFAULT_GRADIENT_EPS, GEOMETRIC_TOLERANCE
except ImportError:
    from core.common.progress import ProgressManager
    from core.common.constants import DEFAULT_GRADIENT_EPS, GEOMETRIC_TOLERANCE




ResolutionType = Union[int, Tuple[int, int, int], Sequence[int], np.ndarray]


def normalize_resolution(res: Optional[ResolutionType], default: Tuple[int, int, int] = (32, 32, 32)) -> Tuple[int, int, int]:
    """
    Normalize scalar integer or 3D sequence resolution into a validated (nx, ny, nz) tuple.
    """
    if res is None:
        return default
    if isinstance(res, (int, np.integer)):
        n = max(3, int(res))
        return (n, n, n)
    try:
        seq = list(res)
        if len(seq) >= 3:
            return (max(3, int(seq[0])), max(3, int(seq[1])), max(3, int(seq[2])))
        elif len(seq) == 1:
            n = max(3, int(seq[0]))
            return (n, n, n)
        elif len(seq) == 2:
            return (max(3, int(seq[0])), max(3, int(seq[1])), default[2])
    except Exception:
        pass
    return default


class SDFMesher:
    """
    Marching Cubes / Walking Cubes Isosurface Extractor for Signed Distance Fields.
    Evaluates signed distance fields over 3D voxel grids and computes analytical
    surface normals via SDF gradient evaluations.
    Supports anisotropic 3D vector resolution (nx, ny, nz) for optimized slicing & extrusion.
    """

    def __init__(
        self,
        default_resolution: ResolutionType = (32, 32, 32),
        padding_factor: float = 0.15,
        chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
        max_dense_voxels: int = 2_000_000,
        workers: Optional[int] = None,
    ):
        self.default_resolution: Tuple[int, int, int] = normalize_resolution(default_resolution, (32, 32, 32))
        self.padding_factor: float = max(0.0, padding_factor)
        self.chunk_size = chunk_size
        self.max_dense_voxels = max_dense_voxels
        self.workers = workers

    def mesh(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        bounding_box: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        resolution: Optional[ResolutionType] = None,
        gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        iso_level: float = 0.0,
        chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
        workers: Optional[int] = None,
        verbose: bool = False,
        progress: Optional[ProgressManager] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract 3D polygonal mesh from a Signed Distance Field function.

        Automatically selects dense Marching Cubes for small-to-moderate resolutions,
        or Chunked Domain Decomposition (with narrow-band culling) when voxel count
        exceeds max_dense_voxels or when chunk_size is requested, preventing OOM.
        """
        nx, ny, nz = normalize_resolution(resolution, self.default_resolution)
        pm = progress or ProgressManager.get_current()
        num_workers = workers if workers is not None else self.workers

        # 1. Determine evaluation bounds with padding
        if bounding_box is not None and not np.all(bounding_box[2] == 0):
            min_p = np.array(bounding_box[0], dtype=np.float32)
            max_p = np.array(bounding_box[1], dtype=np.float32)
            size = max_p - min_p
            pad = np.maximum(size * self.padding_factor, 2.0)
            min_p -= pad
            max_p += pad
        else:
            min_p = np.array([-30.0, -30.0, -30.0], dtype=np.float32)
            max_p = np.array([ 30.0,  30.0,  30.0], dtype=np.float32)

        total_voxels = nx * ny * nz
        eff_chunk_size = chunk_size if chunk_size is not None else self.chunk_size
        use_chunked = eff_chunk_size is not None or total_voxels > self.max_dense_voxels

        if use_chunked:
            return self._mesh_chunked(
                sdf_func=sdf_func,
                min_p=min_p,
                max_p=max_p,
                resolution=(nx, ny, nz),
                gradient_func=gradient_func,
                iso_level=iso_level,
                chunk_size=eff_chunk_size,
                workers=num_workers,
                verbose=verbose,
                progress=pm,
            )
        else:
            return self._mesh_dense(
                sdf_func=sdf_func,
                min_p=min_p,
                max_p=max_p,
                resolution=(nx, ny, nz),
                gradient_func=gradient_func,
                iso_level=iso_level,
                progress=pm,
            )

    def _mesh_dense(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        min_p: np.ndarray,
        max_p: np.ndarray,
        resolution: Tuple[int, int, int],
        gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        iso_level: float = 0.0,
        progress: Optional[ProgressManager] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Dense Marching Cubes over a contiguous 3D coordinate grid."""
        nx, ny, nz = resolution
        if progress:
            progress.set_stage(f"Evaluating SDF grid ({nx}x{ny}x{nz})", total=3, unit="steps")
            progress.update(completed=1, message="Generating sampling coordinates", unit="steps")

        x = np.linspace(min_p[0], max_p[0], nx, dtype=np.float32)
        y = np.linspace(min_p[1], max_p[1], ny, dtype=np.float32)
        z = np.linspace(min_p[2], max_p[2], nz, dtype=np.float32)

        dx = float((max_p[0] - min_p[0]) / (nx - 1))
        dy = float((max_p[1] - min_p[1]) / (ny - 1))
        dz = float((max_p[2] - min_p[2]) / (nz - 1))
        spacing = (dx, dy, dz)

        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        grid_pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

        scalar_values = np.asarray(sdf_func(grid_pts), dtype=np.float32).reshape(nx, ny, nz)

        if progress:
            progress.update(completed=2, message="Running Marching Cubes", unit="steps")

        min_val, max_val = float(np.min(scalar_values)), float(np.max(scalar_values))
        if min_val > iso_level or max_val < iso_level:
            empty_verts = np.empty((0, 3), dtype=np.float32)
            empty_faces = np.empty((0, 3), dtype=np.int32)
            empty_normals = np.empty((0, 3), dtype=np.float32)
            return empty_verts, empty_faces, empty_normals, empty_normals

        if HAS_SKIMAGE:
            try:
                verts, faces, _, _ = _skimage_marching_cubes(
                    scalar_values, level=iso_level, spacing=spacing
                )
                verts = (verts + min_p).astype(np.float32)
                faces = faces.astype(np.int32)
            except (RuntimeError, ValueError):
                empty_verts = np.empty((0, 3), dtype=np.float32)
                empty_faces = np.empty((0, 3), dtype=np.int32)
                empty_normals = np.empty((0, 3), dtype=np.float32)
                return empty_verts, empty_faces, empty_normals, empty_normals
        else:
            verts, faces = self._fallback_marching_cubes(scalar_values, min_p, spacing, iso_level)

        if len(verts) == 0 or len(faces) == 0:
            empty_verts = np.empty((0, 3), dtype=np.float32)
            empty_faces = np.empty((0, 3), dtype=np.int32)
            empty_normals = np.empty((0, 3), dtype=np.float32)
            return empty_verts, empty_faces, empty_normals, empty_normals

        if progress:
            progress.update(completed=3, message="Computing surface normals", unit="steps")

        v_normals, f_normals = self._compute_normals(sdf_func, verts, faces, gradient_func)
        return verts, faces, v_normals, f_normals

    def _mesh_chunked(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        min_p: np.ndarray,
        max_p: np.ndarray,
        resolution: Tuple[int, int, int],
        gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        iso_level: float = 0.0,
        chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
        workers: Optional[int] = None,
        verbose: bool = False,
        progress: Optional[ProgressManager] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Chunked Domain Decomposition (Block-Wise Marching Cubes) with
        Lipschitz Narrow-Band Culling, multithreaded evaluation, and seamless seam boundary welding.
        """
        nx, ny, nz = resolution
        dx = float((max_p[0] - min_p[0]) / (nx - 1))
        dy = float((max_p[1] - min_p[1]) / (ny - 1))
        dz = float((max_p[2] - min_p[2]) / (nz - 1))
        spacing = (dx, dy, dz)

        cs_x, cs_y, cs_z = normalize_resolution(chunk_size, (64, 64, 64))
        cs_x = max(8, min(nx - 1, cs_x))
        cs_y = max(8, min(ny - 1, cs_y))
        cs_z = max(8, min(nz - 1, cs_z))

        def get_splits(n: int, step: int):
            splits = []
            i = 0
            while i < n - 1:
                next_i = min(n - 1, i + step)
                splits.append((i, next_i))
                i = next_i
            return splits

        x_splits = get_splits(nx, cs_x)
        y_splits = get_splits(ny, cs_y)
        z_splits = get_splits(nz, cs_z)
        total_chunks = len(x_splits) * len(y_splits) * len(z_splits)

        chunks_info = []
        chunk_centers = []
        for i0, i1 in x_splits:
            for j0, j1 in y_splits:
                for k0, k1 in z_splits:
                    c_min = min_p + np.array([i0 * dx, j0 * dy, k0 * dz], dtype=np.float32)
                    c_max = min_p + np.array([i1 * dx, j1 * dy, k1 * dz], dtype=np.float32)
                    c_center = (c_min + c_max) / 2.0
                    c_radius = float(np.linalg.norm(c_max - c_min) / 2.0)
                    chunks_info.append((i0, i1, j0, j1, k0, k1, c_min, c_max, c_radius))
                    chunk_centers.append(c_center)

        chunk_centers_arr = np.array(chunk_centers, dtype=np.float32)

        batch_size = 5000
        cull_batches = max(1, (len(chunk_centers_arr) + batch_size - 1) // batch_size)
        if progress:
            progress.set_stage(f"Culling domain blocks ({total_chunks} total)", total=cull_batches, unit="batches")

        # Batch evaluate SDF at all chunk centers for Lipschitz narrow-band culling
        center_dists = []
        for start in range(0, len(chunk_centers_arr), batch_size):
            end = min(len(chunk_centers_arr), start + batch_size)
            center_dists.append(np.asarray(sdf_func(chunk_centers_arr[start:end]), dtype=np.float32).reshape(-1))
            if progress:
                progress.update(advance=1, unit="batches")

        all_dists = np.concatenate(center_dists) if center_dists else np.empty((0,), dtype=np.float32)

        margin = max(dx, dy, dz) * 2.0 + 2.0

        active_indices = []
        for idx, (_, _, _, _, _, _, _, _, c_radius) in enumerate(chunks_info):
            d = float(all_dists[idx])
            if abs(d - iso_level) <= c_radius + margin:
                active_indices.append(idx)

        if verbose or total_chunks > 20:
            print(f"[SDFMesher] Chunked domain: {len(x_splits)}x{len(y_splits)}x{len(z_splits)} = {total_chunks} blocks. "
                  f"Active surface blocks: {len(active_indices)} ({len(active_indices)/max(1, total_chunks)*100:.1f}%)")

        if not active_indices:
            empty_verts = np.empty((0, 3), dtype=np.float32)
            empty_faces = np.empty((0, 3), dtype=np.int32)
            empty_normals = np.empty((0, 3), dtype=np.float32)
            return empty_verts, empty_faces, empty_normals, empty_normals

        chunk_verts_list = []
        chunk_faces_list = []
        vert_offset = 0

        if progress:
            progress.set_stage(
                f"Meshing surface blocks ({len(active_indices)} of {total_chunks} blocks)",
                total=len(active_indices),
                unit="blocks",
            )

        def _process_single_chunk(idx: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
            i0, i1, j0, j1, k0, k1, c_min, c_max, _ = chunks_info[idx]
            cx, cy, cz = (i1 - i0 + 1), (j1 - j0 + 1), (k1 - k0 + 1)
            x_l = min_p[0] + np.arange(i0, i1 + 1, dtype=np.float32) * dx
            y_l = min_p[1] + np.arange(j0, j1 + 1, dtype=np.float32) * dy
            z_l = min_p[2] + np.arange(k0, k1 + 1, dtype=np.float32) * dz
            cX, cY, cZ = np.meshgrid(x_l, y_l, z_l, indexing="ij")
            c_pts = np.stack([cX, cY, cZ], axis=-1).reshape(-1, 3)

            if getattr(sdf_func, "supports_chunk_bbox", False):
                c_scalars = np.asarray(sdf_func(c_pts, chunk_bbox=(c_min, c_max)), dtype=np.float32).reshape(cx, cy, cz)
            else:
                c_scalars = np.asarray(sdf_func(c_pts), dtype=np.float32).reshape(cx, cy, cz)

            if not (np.any(c_scalars < iso_level) and np.any(c_scalars > iso_level)):
                return None

            try:
                if HAS_SKIMAGE:
                    v_c, f_c, _, _ = _skimage_marching_cubes(c_scalars, level=iso_level, spacing=spacing)
                    v_c = (v_c + c_min).astype(np.float32)
                    f_c = f_c.astype(np.int32)
                else:
                    v_c, f_c = self._fallback_marching_cubes(c_scalars, c_min, spacing, iso_level)
            except (RuntimeError, ValueError):
                return None

            if len(v_c) == 0 or len(f_c) == 0:
                return None

            return (v_c, f_c)

        effective_workers = workers if workers is not None else self.workers
        if effective_workers is None:
            effective_workers = min(os.cpu_count() or 4, 8)
        effective_workers = max(1, effective_workers)

        if effective_workers > 1 and len(active_indices) > 1:
            completed_count = 0
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                futures = {executor.submit(_process_single_chunk, idx): idx for idx in active_indices}
                for future in as_completed(futures):
                    completed_count += 1
                    if progress:
                        progress.update(advance=1, message=f"Block {completed_count}/{len(active_indices)}", unit="blocks")
                    res = future.result()
                    if res is not None:
                        v_c, f_c = res
                        chunk_verts_list.append(v_c)
                        chunk_faces_list.append(f_c + vert_offset)
                        vert_offset += len(v_c)
        else:
            for block_num, idx in enumerate(active_indices, 1):
                if progress:
                    progress.update(advance=1, message=f"Block {block_num}/{len(active_indices)}", unit="blocks")
                res = _process_single_chunk(idx)
                if res is not None:
                    v_c, f_c = res
                    chunk_verts_list.append(v_c)
                    chunk_faces_list.append(f_c + vert_offset)
                    vert_offset += len(v_c)

        if not chunk_verts_list:
            empty_verts = np.empty((0, 3), dtype=np.float32)
            empty_faces = np.empty((0, 3), dtype=np.int32)
            empty_normals = np.empty((0, 3), dtype=np.float32)
            return empty_verts, empty_faces, empty_normals, empty_normals

        all_v = np.vstack(chunk_verts_list)
        all_f = np.vstack(chunk_faces_list)

        # Weld boundary seam vertices across adjacent chunks
        if progress:
            progress.set_stage("Welding chunk seams & calculating normals", total=2, unit="steps")
            progress.update(completed=1, message="Deduplicating interface vertices", unit="steps")

        tol = min(dx, dy, dz) * GEOMETRIC_TOLERANCE
        quantized = np.round(all_v / tol).astype(np.int64)
        _, unique_idx, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
        welded_v = all_v[unique_idx]
        welded_f = inverse[all_f]

        # Filter any degenerate faces
        valid = (welded_f[:, 0] != welded_f[:, 1]) & \
                (welded_f[:, 1] != welded_f[:, 2]) & \
                (welded_f[:, 2] != welded_f[:, 0])
        welded_f = welded_f[valid]

        if progress:
            progress.update(completed=2, message="Computing surface normals", unit="steps")

        v_normals, f_normals = self._compute_normals(sdf_func, welded_v, welded_f, gradient_func)
        return welded_v, welded_f, v_normals, f_normals

    def _compute_normals(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        verts: np.ndarray,
        faces: np.ndarray,
        gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact, fast vertex and face normal vectors directly from mesh topology."""
        if len(verts) == 0 or len(faces) == 0:
            empty_normals = np.empty((0, 3), dtype=np.float32)
            return empty_normals, empty_normals

        # Compute face normals via vectorized triangle cross products (fast & exact)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        cross_norms = np.linalg.norm(cross, axis=1, keepdims=True)
        cross_norms[cross_norms == 0] = 1.0
        face_normals = (cross / cross_norms).astype(np.float32)

        # Compute area-weighted vertex normals directly from mesh topology
        v_norms = np.zeros_like(verts, dtype=np.float32)
        np.add.at(v_norms, faces[:, 0], cross)
        np.add.at(v_norms, faces[:, 1], cross)
        np.add.at(v_norms, faces[:, 2], cross)
        vn_norms = np.linalg.norm(v_norms, axis=1, keepdims=True)
        vn_norms[vn_norms == 0] = 1.0
        vertex_normals = (v_norms / vn_norms).astype(np.float32)

        return vertex_normals, face_normals

    def _compute_numerical_gradient(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        pts: np.ndarray,
        eps: float = DEFAULT_GRADIENT_EPS,
        batch_size: int = 50_000,
    ) -> np.ndarray:
        """Evaluate numerical gradient in batches to maintain small memory footprint."""
        n = len(pts)
        if n == 0:
            return np.empty((0, 3), dtype=np.float32)
        grads = np.zeros_like(pts, dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_pts = pts[start:end]
            for i in range(3):
                d_p = np.zeros_like(batch_pts)
                d_p[:, i] = eps
                dist_plus = np.asarray(sdf_func(batch_pts + d_p), dtype=np.float32).reshape(-1)
                dist_minus = np.asarray(sdf_func(batch_pts - d_p), dtype=np.float32).reshape(-1)
                grads[start:end, i] = (dist_plus - dist_minus) / (2.0 * eps)
        norms = np.linalg.norm(grads, axis=-1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        return (grads / safe_norms).astype(np.float32)

    def _fallback_marching_cubes(
        self,
        volume: np.ndarray,
        min_p: np.ndarray,
        spacing: Tuple[float, float, float],
        level: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simple walking cubes cell-based surface extractor when skimage is unavailable."""
        nx, ny, nz = volume.shape
        dx, dy, dz = spacing
        verts = []
        faces = []

        for ix in range(nx - 1):
            for iy in range(ny - 1):
                for iz in range(nz - 1):
                    c_vals = [
                        volume[ix,   iy,   iz],
                        volume[ix+1, iy,   iz],
                        volume[ix+1, iy+1, iz],
                        volume[ix,   iy+1, iz],
                        volume[ix,   iy,   iz+1],
                        volume[ix+1, iy,   iz+1],
                        volume[ix+1, iy+1, iz+1],
                        volume[ix,   iy+1, iz+1],
                    ]
                    has_inside = any(v <= level for v in c_vals)
                    has_outside = any(v > level for v in c_vals)
                    if has_inside and has_outside:
                        cx = min_p[0] + (ix + 0.5) * dx
                        cy = min_p[1] + (iy + 0.5) * dy
                        cz = min_p[2] + (iz + 0.5) * dz
                        base_idx = len(verts)
                        verts.append([cx - dx*0.4, cy - dy*0.4, cz])
                        verts.append([cx + dx*0.4, cy - dy*0.4, cz])
                        verts.append([cx + dx*0.4, cy + dy*0.4, cz])
                        verts.append([cx - dx*0.4, cy + dy*0.4, cz])
                        faces.append([base_idx, base_idx + 1, base_idx + 2])
                        faces.append([base_idx, base_idx + 2, base_idx + 3])

        if not verts:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
        return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


__all__ = ["SDFMesher", "normalize_resolution", "ResolutionType"]
