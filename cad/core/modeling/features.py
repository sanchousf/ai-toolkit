"""
Parametric Feature Tree & Exact 3D Boolean Operations.
Powered by Manifold3D for robust 2-manifold exact mesh booleans (cuts, unions, intersections),
with automatic fallback to core.sdf for smooth organic fillets.
"""

from __future__ import annotations
import uuid
import copy
from typing import List, Dict, Any, Optional, Union, Sequence, Callable
import numpy as np
import manifold3d

from ..geometry.object import MeshObject, ObjectGroup
from ..geometry.part import CADPart
from ..geometry.enums import OriginMode, CSGOperation, EvaluationPath, BooleanPath
from ..geometry.vector import Vector3, Axis
from ..common.constants import BLEND_EPSILON
from .sketch import Sketch2D
from .operations import ExtrusionModel, RevolveModel, SweepModel



def to_manifold(obj: MeshObject, parent_transform: Optional[np.ndarray] = None) -> manifold3d.Manifold:
    """
    Convert a MeshObject (or ObjectGroup) into a Manifold3D geometry representation
    taking into account compound world transformations.
    """
    if isinstance(obj, ObjectGroup):
        # If obj is an SDFGroup with a sharp operation, construct manifold directly from operation
        if hasattr(obj, "_op") and getattr(obj._op, "is_sharp", False):
            child_M = obj.get_child_transform(parent_transform)
            m = obj._op.construct_manifold(obj, parent_transform=child_M)
            if m is not None and not m.is_empty():
                return m

        # If obj has a synthesized mesh (e.g. SDFGroup with custom/smooth op), use its own mesh directly
        if hasattr(obj, "_op") or (hasattr(obj, "_mesh_cached") and getattr(obj, "_vertices", None) is not None and len(obj._vertices) > 0):
            verts = np.asarray(obj.get_vertices(parent_transform), dtype=np.float32)
            faces = np.asarray(obj.faces, dtype=np.int32)
            if len(verts) == 0 or len(faces) == 0:
                return manifold3d.Manifold()
            try:
                mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
                return manifold3d.Manifold(mesh)
            except Exception:
                return manifold3d.Manifold()

        # Cumulative transform for children of this group
        child_M = obj.get_child_transform(parent_transform)
        manis: List[manifold3d.Manifold] = []
        for child in obj.children:
            if child is None or getattr(child, "face_count", 0) == 0:
                continue
            m = to_manifold(child, parent_transform=child_M)
            if not m.is_empty():
                manis.append(m)

        if not manis:
            # Empty dummy manifold
            return manifold3d.Manifold()
        if len(manis) == 1:
            return manis[0]
        # Batch union of children via C++ Manifold3D engine
        try:
            return manifold3d.Manifold.batch_boolean(manis, manifold3d.OpType.Add)
        except Exception:
            res = manis[0]
            for m in manis[1:]:
                res = res + m
            return res

    verts = np.asarray(obj.get_vertices(parent_transform), dtype=np.float32)
    faces = np.asarray(obj.faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        return manifold3d.Manifold()

    try:
        mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
        return manifold3d.Manifold(mesh)
    except Exception:
        return manifold3d.Manifold()


def exact_mesh_merge(
    model: MeshObject,
    op: Union[CSGOperation, str] = CSGOperation.UNION,
    name: Optional[str] = None,
) -> CADPart:
    """
    Perform exact 2-manifold CSG boolean merge across all objects in a model or ObjectGroup
    using Manifold3D (no voxelization, no resolution loss, preserving crisp edges and planar faces).

    Args:
        model: MeshObject or ObjectGroup to merge.
        op: CSG operation (defaults to CSGOperation.UNION).
        name: Optional name for the resulting CADPart.

    Returns:
        Watertight CADPart containing the exact merged geometry.
    """
    csg_op = CSGOperation.from_value(op, default=CSGOperation.UNION)
    mani = to_manifold(model)
    status = mani.status()
    if status != manifold3d.Error.NoError:
        import warnings
        warnings.warn(f"Manifold3D exact boolean merge reported status: {status.name}", RuntimeWarning)

    mesh = mani.to_mesh()
    res_verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    res_faces = np.asarray(mesh.tri_verts, dtype=np.int32)

    part_name = name or f"{getattr(model, 'name', 'Model')}_Exact_Merged"
    part = CADPart(
        name=part_name,
        vertices=res_verts,
        faces=res_faces,
        color=getattr(model, "color", (200, 200, 210, 255)),
        material=getattr(model, "material", "Generic"),
    )
    return part


def mesh_boolean(
    op: str,
    a: MeshObject,
    b: MeshObject,
    blend_radius: float = 0.0,
    name: Optional[str] = None,
    path: Union[EvaluationPath, str] = EvaluationPath.AUTO,
) -> Union[CADPart, Any]:
    """
    Perform exact 3D boolean operation between two mesh objects.

    Args:
        op: Operation type: 'cut' / 'difference', 'union' / 'add', 'intersect' / 'intersection'.
        a: Primary operand object.
        b: Tool operand object (e.g. cutting body or added body).
        blend_radius: If > 0, performs smooth volumetric polynomial fillet via core.sdf.
        name: Name of resulting CADPart.

    Returns:
        Resulting watertight CADPart.
    """
    op_clean = str(op).lower().strip()
    part_name = name or f"{a.name}_{op_clean}_{b.name}"

    from ..geometry.enums import EvaluationPath
    from ..sdf.sdf import (
        SDFGroup,
        SDFOps,
        UnionOp,
        DifferenceOp,
        IntersectionOp,
        resolve_evaluation_path,
        is_sdf_object,
    )

    # Determine SDF combination functor
    if op_clean in ("cut", "difference", "subtract", "sub", "-"):
        if blend_radius > BLEND_EPSILON:
            sdf_op = SDFOps.smooth_difference(blend_radius)
        else:
            sdf_op = DifferenceOp()
    elif op_clean in ("union", "add", "merge", "+"):
        if blend_radius > BLEND_EPSILON:
            sdf_op = SDFOps.smooth_union(blend_radius)
        else:
            sdf_op = UnionOp()
    elif op_clean in ("intersect", "intersection", "common", "&"):
        if blend_radius > BLEND_EPSILON:
            sdf_op = SDFOps.smooth_intersection(blend_radius)
        else:
            sdf_op = IntersectionOp()
    else:
        sdf_op = UnionOp()

    # Universal path resolution: auto, CSG, SDF
    active_path = resolve_evaluation_path(sdf_op, [a, b], requested_path=path)

    # If SDF path chosen or smooth blend requested, return SDF object
    if active_path == EvaluationPath.SDF or blend_radius > BLEND_EPSILON:
        sdf_group = SDFGroup(
            name=f"SDF_{part_name}",
            objects=[a, b],
            op=sdf_op,
            path=EvaluationPath.SDF,
        )
        sdf_group.construct_mesh()
        return sdf_group

    # Exact Manifold3D Boolean (CSG path)
    mani_a = to_manifold(a)
    mani_b = to_manifold(b)

    if op_clean in ("cut", "difference", "subtract", "sub", "-"):
        res_mani = mani_a - mani_b
    elif op_clean in ("union", "add", "merge", "+"):
        res_mani = mani_a + mani_b
    elif op_clean in ("intersect", "intersection", "common", "&"):
        res_mani = mani_a ^ mani_b
    else:
        raise ValueError(f"Unknown boolean operation: '{op}'")

    res_mesh = res_mani.to_mesh()
    res_verts = np.asarray(res_mesh.vert_properties[:, :3], dtype=np.float32)
    res_faces = np.asarray(res_mesh.tri_verts, dtype=np.int32)

    part = CADPart(
        name=part_name,
        vertices=res_verts,
        faces=res_faces,
        color=a.color,
        material=getattr(a, "material", "Generic"),
    )
    part._evaluated_path = EvaluationPath.CSG
    return part


def remove_floating_slivers(
    model: MeshObject,
    min_volume: float = 1.0,
    min_ratio: float = 0.001,
    min_volume_ratio: Optional[float] = None,
    name: Optional[str] = None,
) -> CADPart:
    """
    Decompose model into connected 3D bodies and remove detached floating slivers,
    small numerical boolean debris, and stray fragments.

    Args:
        model: Input mesh object or CAD part.
        min_volume: Minimum solid volume (mm³) to keep.
        min_ratio: Minimum ratio relative to largest component volume (defaults to 0.1%).
        min_volume_ratio: Alias for min_ratio.
        name: Optional name for cleaned output part.

    Returns:
        Watertight CADPart containing only primary functional solid bodies.
    """
    if min_volume_ratio is not None:
        min_ratio = min_volume_ratio
    mani = to_manifold(model)
    if mani.is_empty():
        return CADPart(name=name or f"{getattr(model, 'name', 'Model')}_Clean", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))

    parts = mani.decompose()
    if len(parts) <= 1:
        clean_mani = mani
    else:
        vols = [float(abs(p.volume())) for p in parts]
        max_v = max(vols) if vols else 0.0
        threshold = max(min_volume, max_v * min_ratio)
        kept = [p for i, p in enumerate(parts) if vols[i] >= threshold]
        if not kept:
            # Fallback to largest body
            kept = [parts[int(np.argmax(vols))]]
        if len(kept) == 1:
            clean_mani = kept[0]
        else:
            try:
                clean_mani = manifold3d.Manifold.batch_boolean(kept, manifold3d.OpType.Add)
            except Exception:
                res = kept[0]
                for k in kept[1:]:
                    res = res + k
                clean_mani = res

    mesh = clean_mani.to_mesh()
    return CADPart(
        name=name or f"{getattr(model, 'name', 'Model')}_Cleaned",
        vertices=np.asarray(mesh.vert_properties[:, :3], dtype=np.float32),
        faces=np.asarray(mesh.tri_verts, dtype=np.int32),
        color=getattr(model, "color", (64, 150, 240, 255)),
        material=getattr(model, "material", "Generic"),
    )


def unpinch_duplicate_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    tol: float = 1e-5,
    offset: float = 2e-3,
) -> Tuple[np.ndarray, int]:
    """
    Separate pinched duplicate-coordinate vertices so binary STL export does not weld
    distinct manifold vertices into non-manifold edges or vertices.

    manifold3d guarantees 2-manifold topology by splitting pinched vertices into multiple
    indices sharing identical (x, y, z) coordinates. Binary STL discards vertex indices,
    causing slicers to re-weld those coincident coordinates into non-manifold edges.
    This helper nudges each duplicate vertex slightly toward the centroid of its own
    incident faces (clamped to <= 10% of its shortest incident edge), preserving
    2-manifold topology across STL round-trips without visible geometry distortion.

    Args:
        vertices: (N, 3) float vertex coordinate array.
        faces: (M, 3) int triangle index array.
        tol: Coordinate quantization tolerance (mm) for detecting coincident vertices.
        offset: Maximum inward displacement (mm) applied to each pinched vertex.

    Returns:
        Tuple of (unpinched_vertices float32 array, number_of_unpinched_vertices).
    """
    from scipy.spatial import cKDTree

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if len(verts) == 0 or len(tris) == 0 or tol <= 0.0 or offset <= 0.0:
        return verts.astype(np.float32), 0

    pairs = cKDTree(verts).query_pairs(r=float(tol))
    if not pairs:
        return verts.astype(np.float32), 0

    dup_mask = np.zeros(len(verts), dtype=bool)
    for i, j in pairs:
        dup_mask[i] = True
        dup_mask[j] = True

    out = verts.copy()
    # Filter only faces touching at least one pinched vertex
    face_has_dup = np.any(dup_mask[tris], axis=1)
    dup_tris = tris[face_has_dup]
    if len(dup_tris) == 0:
        return out.astype(np.float32), 0

    # Build neighbor lookup only for pinched vertex indices
    neighbors: Dict[int, List[int]] = {}
    for f in dup_tris:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        if dup_mask[a]:
            neighbors.setdefault(a, []).extend((b, c))
        if dup_mask[b]:
            neighbors.setdefault(b, []).extend((a, c))
        if dup_mask[c]:
            neighbors.setdefault(c, []).extend((a, b))

    def _float32_min_step(pt: np.ndarray) -> float:
        ulp = float(np.max(np.spacing(np.maximum(1.0, np.abs(pt)).astype(np.float32))))
        return max(2.0 * float(tol), 4.0 * ulp)

    unpinched = 0
    for vi, nbr_list in neighbors.items():
        nbr_arr = np.asarray(nbr_list, dtype=np.int32)
        diffs = verts[nbr_arr] - verts[vi]
        lens = np.linalg.norm(diffs, axis=-1)
        valid = lens > 1e-9
        if not np.any(valid):
            continue
        dir_vec = diffs[valid].mean(axis=0)
        d_norm = float(np.linalg.norm(dir_vec))
        if d_norm <= 1e-12:
            dir_vec = diffs[valid][0]
            d_norm = float(np.linalg.norm(dir_vec))
        min_edge = float(np.min(lens[valid]))
        min_step = _float32_min_step(verts[vi])
        step = min(float(offset), max(0.1 * min_edge, min_step))
        if step > 0.0:
            out[vi] += (dir_vec / d_norm) * step
            unpinched += 1

    # Verify in float32 that no coincident pair remains (e.g. co-directional shifts or zero-neighbor vertices)
    out_f32 = out.astype(np.float32)
    dup_indices = np.flatnonzero(dup_mask)
    remaining = cKDTree(out_f32[dup_indices]).query_pairs(r=float(tol))
    for li, lj in remaining:
        vi = int(dup_indices[li])
        vj = int(dup_indices[lj])
        if np.linalg.norm(out_f32[vi].astype(np.float64) - out_f32[vj].astype(np.float64)) > float(tol):
            continue
        min_step = _float32_min_step(out[vj])
        step = min(float(offset), max(min_step, 1e-4))
        nudge = None
        if vj in neighbors:
            nbr_arr = np.asarray(neighbors[vj], dtype=np.int32)
            diffs = verts[nbr_arr] - verts[vj]
            lens = np.linalg.norm(diffs, axis=-1)
            valid = lens > 1e-9
            if np.any(valid):
                nudge = -diffs[valid].mean(axis=0)
                if np.linalg.norm(nudge) <= 1e-12:
                    nudge = diffs[valid][0]
        if nudge is None or np.linalg.norm(nudge) <= 1e-12:
            nudge = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        nudge = nudge / float(np.linalg.norm(nudge))
        out[vj] += nudge * step
        out_f32[vj] = out[vj].astype(np.float32)
        unpinched += 1

    return out_f32, unpinched


def unpinch_mesh(
    model: MeshObject,
    offset: float = 2e-3,
    tol: float = 1e-5,
    name: Optional[str] = None,
) -> CADPart:
    """
    Return a copy of the model with pinched duplicate-coordinate vertices separated
    for clean binary STL export.
    """
    verts = np.asarray(model.get_vertices(), dtype=np.float32)
    faces = np.asarray(model.get_faces(), dtype=np.int32)
    clean_verts, _ = unpinch_duplicate_vertices(verts, faces, tol=tol, offset=offset)
    return CADPart(
        name=name or f"{getattr(model, 'name', 'Model')}_Unpinched",
        vertices=clean_verts,
        faces=faces.copy(),
        color=getattr(model, "color", (64, 150, 240, 255)),
        material=getattr(model, "material", "Generic"),
    )


def cleanup_mesh(
    model: MeshObject,
    unpinch: bool = True,
    prune_slivers: bool = True,
    min_volume: float = 1.0,
    min_ratio: float = 0.001,
    unpinch_offset: float = 2e-3,
    unpinch_tol: float = 1e-5,
    name: Optional[str] = None,
) -> CADPart:
    """
    Post-boolean STL cleanup pipeline combining disconnected sliver pruning
    (via manifold3d.Manifold.decompose() & min_volume) and pinched duplicate-vertex
    separation so exported STL files slice cleanly with zero non-manifold edges.

    Args:
        model: Input MeshObject / CADPart / ObjectGroup.
        unpinch: If True, separate duplicate-coordinate vertices before export.
        prune_slivers: If True, decompose connected shells and drop slivers below min_volume / min_ratio.
        min_volume: Minimum shell volume (mm³) to keep when prune_slivers=True.
        min_ratio: Minimum relative volume ratio vs largest shell when prune_slivers=True.
        unpinch_offset: Maximum inward displacement (mm) for pinched vertices.
        unpinch_tol: Coordinate tolerance (mm) for duplicate-vertex detection.
        name: Optional name for the cleaned CADPart.

    Returns:
        Cleaned watertight CADPart ready for STL export and slicing.
    """
    current: MeshObject = model
    if prune_slivers:
        current = remove_floating_slivers(
            current,
            min_volume=min_volume,
            min_ratio=min_ratio,
            name=name or f"{getattr(model, 'name', 'Model')}_Cleaned",
        )
    if unpinch:
        current = unpinch_mesh(
            current,
            offset=unpinch_offset,
            tol=unpinch_tol,
            name=name or f"{getattr(model, 'name', 'Model')}_Cleaned",
        )
    if isinstance(current, CADPart):
        return current
    return CADPart(
        name=name or f"{getattr(model, 'name', 'Model')}_Cleaned",
        vertices=np.asarray(current.get_vertices(), dtype=np.float32),
        faces=np.asarray(current.get_faces(), dtype=np.int32),
        color=getattr(model, "color", (64, 150, 240, 255)),
        material=getattr(model, "material", "Generic"),
    )


def fuzzy_union(
    a: MeshObject,
    b: MeshObject,
    overlap: float = 0.5,
    tolerance: Optional[float] = None,
    name: Optional[str] = None,
) -> CADPart:
    """
    Penetrating CSG Boolean Union that resolves zero-tolerance coincident boundary seams
    and eliminates internal coplanar face artifacts.

    Args:
        a: Base target solid object.
        b: Tool / mating solid object.
        overlap: Small penetration buffer / overlap expansion in mm to eliminate zero-tolerance seams.
        tolerance: Alias for overlap.
        name: Name for merged CADPart.

    Returns:
        Watertight CADPart with internal seam walls dissolved and slivers filtered.
    """
    if tolerance is not None:
        overlap = tolerance
    mani_a = to_manifold(a)
    mani_b = to_manifold(b)

    unified = mani_a + mani_b

    # Filter any numerical slivers created during boolean union
    parts = [p for p in unified.decompose() if p.volume() > 1.0]
    if len(parts) == 1:
        clean_mani = parts[0]
    elif len(parts) > 1:
        vols = [p.volume() for p in parts]
        max_v = max(vols)
        kept = [p for p in parts if p.volume() >= max(1.0, max_v * 0.001)]
        try:
            clean_mani = manifold3d.Manifold.batch_boolean(kept, manifold3d.OpType.Add)
        except Exception:
            clean_mani = kept[0]
            for extra in kept[1:]:
                clean_mani = clean_mani + extra
    else:
        clean_mani = unified

    mesh = clean_mani.to_mesh()
    return CADPart(
        name=name or f"{a.name}_Fused_{b.name}",
        vertices=np.asarray(mesh.vert_properties[:, :3], dtype=np.float32),
        faces=np.asarray(mesh.tri_verts, dtype=np.int32),
        color=getattr(a, "color", (64, 150, 240, 255)),
        material=getattr(a, "material", "Generic"),
    )


def extract_cavity(
    model: MeshObject,
    direction: Union[Vector3, Sequence[float], np.ndarray, str] = Axis.DOWN,
    height: Optional[float] = None,
    close_internal_holes: bool = True,
    buffer_overlap: float = 0.5,
    min_sliver_volume: float = 1.0,
    name: Optional[str] = None,
) -> CADPart:
    """
    Automatically extract the underside void cavity / hollow pocket of a 3D model into a solid plug.
    Solves the hollow-shell 3D printing prep problem in a single high-level CAD operation.

    Args:
        model: Input hollow model (MeshObject, CADPart, or STL mesh).
        direction: Normal pointing out from the cavity opening (default: Axis.DOWN / (0, 0, -1) for bed-level base).
        height: Depth of extrusion bounding prism (defaults to part height along direction).
        close_internal_holes: If True, closes central hub / internal openings down to the contact bed plane.
        buffer_overlap: Small expansion buffer (mm) to eliminate coincident surface artifacts.
        min_sliver_volume: Minimum volume threshold (mm³) to filter floating numerical slivers.
        name: Name for the resulting plug CADPart.

    Returns:
        Watertight CADPart representing the cavity plug.
    """
    import shapely.geometry as sg
    from shapely.ops import unary_union

    verts = np.asarray(model.get_vertices(), dtype=np.float32)
    faces = np.asarray(model.get_faces(), dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("Cannot extract cavity from empty model.")

    m_model = to_manifold(model)

    # 1. Coordinate alignment: if direction is not -Z, align direction to [0, 0, -1]
    d = Axis.to_np_array(direction)
    is_bottom_z = np.allclose(d, [0.0, 0.0, -1.0], atol=1e-3)

    if not is_bottom_z:
        target_d = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        v_cross = np.cross(d, target_d)
        v_dot = np.dot(d, target_d)
        if np.linalg.norm(v_cross) < 1e-5:
            R = -np.eye(3, dtype=np.float32) if v_dot < 0 else np.eye(3, dtype=np.float32)
        else:
            v_skew = np.array([
                [0, -v_cross[2], v_cross[1]],
                [v_cross[2], 0, -v_cross[0]],
                [-v_cross[1], v_cross[0], 0],
            ], dtype=np.float32)
            R = np.eye(3, dtype=np.float32) + v_skew + (v_skew @ v_skew) / (1.0 + v_dot)
        aligned_verts = verts @ R.T
    else:
        R = None
        aligned_verts = verts

    z_min = float(np.min(aligned_verts[:, 2]))
    z_max = float(np.max(aligned_verts[:, 2]))
    part_h = z_max - z_min
    extrude_h = float(height) if height is not None else float(part_h)

    # 2. Extract contact footprint at base contact plane
    bed_thresh = z_min + max(0.02, part_h * 0.005)
    flat_faces = faces[np.all(aligned_verts[faces, 2] <= bed_thresh, axis=1)]
    if len(flat_faces) == 0:
        flat_faces = faces[np.any(aligned_verts[faces, 2] <= bed_thresh + 0.1, axis=1)]

    poly_list = []
    for face in flat_faces:
        pts2d = aligned_verts[face, :2]
        p = sg.Polygon(pts2d)
        if p.is_valid and p.area > 1e-4:
            poly_list.append(p)

    if not poly_list:
        from scipy.spatial import ConvexHull
        bottom_pts = aligned_verts[aligned_verts[:, 2] <= bed_thresh + 0.5, :2]
        if len(bottom_pts) >= 3:
            hull = ConvexHull(bottom_pts)
            union_poly = sg.Polygon(bottom_pts[hull.vertices])
        else:
            raise ValueError("Could not find bottom contact footprint to isolate cavity.")
    else:
        union_poly = unary_union(poly_list)

    # 3. Determine outer perimeter and cavity gap
    if union_poly.geom_type == "Polygon":
        outer_poly = sg.Polygon(union_poly.exterior)
    elif hasattr(union_poly, "geoms"):
        geoms = sorted(list(union_poly.geoms), key=lambda p: sg.Polygon(p.exterior).area, reverse=True)
        outer_poly = sg.Polygon(geoms[0].exterior)
    else:
        outer_poly = sg.Polygon(union_poly.convex_hull.exterior)

    if close_internal_holes:
        gap_poly = outer_poly
    else:
        gap_poly = outer_poly.difference(union_poly)

    # 4. Convert 2D Shapely geometry to Manifold CrossSection
    polys = [gap_poly] if gap_poly.geom_type == "Polygon" else list(gap_poly.geoms)
    cs_list = []
    for p in polys:
        if p.area < 1e-4:
            continue
        ext = list(p.exterior.coords)
        if not p.exterior.is_ccw:
            ext = ext[::-1]
        rings = [ext]
        for hole in p.interiors:
            h = list(hole.coords)
            if sg.Polygon(h).exterior.is_ccw:
                h = h[::-1]
            rings.append(h)
        cs_list.append(manifold3d.CrossSection(rings))

    if not cs_list:
        raise ValueError("Failed to construct 2D CrossSection from cavity gap.")

    cs_gap = cs_list[0]
    for p in cs_list[1:]:
        cs_gap = cs_gap + p

    # 5. Extrude bounding column and isolate bed-level void
    column = manifold3d.Manifold.extrude(cs_gap, extrude_h)
    if z_min != 0.0:
        column = column.translate([0.0, 0.0, z_min])

    # If coordinates were rotated, align column back to world space before boolean
    if R is not None:
        m_rot = np.zeros((3, 4), dtype=np.float64)
        m_rot[:3, :3] = R.T
        column = column.transform(m_rot)

    void = column - m_model
    parts = void.decompose()

    # Isolate component touching the contact plane
    touching = [p for p in parts if p.bounding_box()[2] <= z_min + 0.1]
    if touching:
        cavity_plug = touching[0]
        for extra in touching[1:]:
            if extra.volume() > min_sliver_volume:
                cavity_plug = cavity_plug + extra
    elif parts:
        parts.sort(key=lambda p: p.volume(), reverse=True)
        cavity_plug = parts[0]
    else:
        raise ValueError("No void cavity found inside model.")

    # 6. Clean floating slivers
    clean_plug = remove_floating_slivers(
        CADPart(
            name="PlugTemp",
            vertices=cavity_plug.to_mesh().vert_properties[:, :3],
            faces=cavity_plug.to_mesh().tri_verts,
        ),
        min_volume=min_sliver_volume,
    )

    clean_plug.name = name or f"{getattr(model, 'name', 'Model')}_Cavity_Plug"
    clean_plug.color = (255, 140, 40, 255)
    return clean_plug


def fill_cavity(
    model: MeshObject,
    direction: Union[Vector3, Sequence[float], np.ndarray, str] = Axis.DOWN,
    height: Optional[float] = None,
    close_internal_holes: bool = True,
    buffer_overlap: float = 0.0,
    min_sliver_volume: float = 1.0,
    name: Optional[str] = None,
) -> CADPart:
    """
    Solidify a hollow CAD model by automatically extracting its cavity plug
    and performing a penetrating boolean fusion to create a watertight solid.

    Args:
        model: Input hollow model (MeshObject, CADPart, or STL mesh).
        direction: Normal pointing out from the cavity opening (default: (0, 0, -1) for bed plane).
        height: Depth of cavity extrusion.
        close_internal_holes: If True, closes any core holes/hubs completely.
        buffer_overlap: Overlap buffer in mm to eliminate internal seam walls.
        min_sliver_volume: Minimum volume threshold (mm³) to filter floating numerical slivers.
        name: Name for the resulting solid CADPart.

    Returns:
        Watertight solid CADPart ready for slicing and 3D printing.
    """
    plug = extract_cavity(
        model=model,
        direction=direction,
        height=height,
        close_internal_holes=close_internal_holes,
        buffer_overlap=buffer_overlap,
        min_sliver_volume=min_sliver_volume,
        name=f"{getattr(model, 'name', 'Model')}_Plug",
    )
    solid = fuzzy_union(
        a=model,
        b=plug,
        overlap=buffer_overlap,
        name=name or f"{getattr(model, 'name', 'Model')}_Solid",
    )
    return solid


class Feature:
    """Base class for a parametric feature in a CADPart's feature tree."""

    def __init__(self, name: str, feature_type: str, parameters: Optional[Dict[str, Any]] = None):
        self.id: str = f"{feature_type.lower()}_{uuid.uuid4().hex[:6]}"
        self.name: str = name
        self.feature_type: str = feature_type
        self.parameters: Dict[str, Any] = parameters or {}
        self.suppressed: bool = False

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        """Execute this feature, returning the updated MeshObject geometry."""
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """Serialize feature metadata for UI inspector and AI bridge."""
        params_clean = {}
        for k, v in self.parameters.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                params_clean[k] = v
            elif hasattr(v, "tolist"):
                params_clean[k] = v.tolist()
            else:
                params_clean[k] = str(v)
        return {
            "id": self.id,
            "name": self.name,
            "type": self.feature_type,
            "suppressed": self.suppressed,
            "parameters": params_clean,
        }


class BaseBodyFeature(Feature):
    """Feature providing the initial base solid body."""

    def __init__(self, name: str = "BaseBody", body: Optional[MeshObject] = None):
        super().__init__(name=name, feature_type="BaseBody", parameters={})
        self.body: Optional[MeshObject] = body

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if self.body is not None:
            return copy.deepcopy(self.body)
        return current_body or CADPart(name=self.name)


class ExtrudeFeature(Feature):
    """Parametric Extrusion Feature."""

    def __init__(
        self,
        name: str = "Extrude",
        sketch: Optional[Sketch2D] = None,
        height: float = 10.0,
        taper_angle: float = 0.0,
        both_directions: bool = False,
        origin_mode: str = "ground",
    ):
        params = {
            "height": float(height),
            "taper_angle": float(taper_angle),
            "both_directions": bool(both_directions),
            "origin_mode": str(origin_mode),
        }
        super().__init__(name=name, feature_type="Extrude", parameters=params)
        self.sketch: Optional[Sketch2D] = sketch

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if self.sketch is None:
            return current_body or CADPart(name=self.name)
        ext = ExtrusionModel(
            sketch=self.sketch,
            height=self.parameters["height"],
            taper_angle=self.parameters["taper_angle"],
            both_directions=self.parameters["both_directions"],
            origin_mode=self.parameters["origin_mode"],
            name=self.name,
        )
        if current_body is not None and len(current_body.faces) > 0:
            return mesh_boolean("union", current_body, ext, name=self.name)
        return ext


class RevolveFeature(Feature):
    """Parametric Revolve Feature."""

    def __init__(
        self,
        name: str = "Revolve",
        sketch: Optional[Sketch2D] = None,
        axis: str = "Z",
        angle_deg: float = 360.0,
        sections: int = 64,
        origin_mode: str = "ground",
    ):
        params = {
            "axis": str(axis),
            "angle_deg": float(angle_deg),
            "sections": int(sections),
            "origin_mode": str(origin_mode),
        }
        super().__init__(name=name, feature_type="Revolve", parameters=params)
        self.sketch: Optional[Sketch2D] = sketch

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if self.sketch is None:
            return current_body or CADPart(name=self.name)
        rev = RevolveModel(
            sketch=self.sketch,
            axis=self.parameters["axis"],
            angle_deg=self.parameters["angle_deg"],
            sections=self.parameters["sections"],
            origin_mode=self.parameters["origin_mode"],
            name=self.name,
        )
        if current_body is not None and len(current_body.faces) > 0:
            return mesh_boolean("union", current_body, rev, name=self.name)
        return rev


class CutFeature(Feature):
    """Parametric Boolean Cut / Hole Feature."""

    def __init__(
        self,
        name: str = "Cut",
        tool: Optional[MeshObject] = None,
        tool_mesh: Optional[MeshObject] = None,
        tool_factory: Optional[Callable[[], MeshObject]] = None,
        blend_radius: float = 0.0,
        **kwargs: Any,
    ):
        params = {"blend_radius": float(blend_radius)}
        params.update(kwargs)
        super().__init__(name=name, feature_type="Cut", parameters=params)
        self.tool: Optional[MeshObject] = tool or tool_mesh
        self.tool_factory: Optional[Callable[[], MeshObject]] = tool_factory

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if current_body is None:
            return CADPart(name=self.name)
        cutting_tool = self.tool_factory() if self.tool_factory else self.tool
        if cutting_tool is None:
            return current_body

        for k, v in self.parameters.items():
            if k != "blend_radius":
                if hasattr(cutting_tool, "update_parameters"):
                    try:
                        cutting_tool.update_parameters(**{k: v})
                    except Exception:
                        pass
                if hasattr(cutting_tool, k):
                    try:
                        setattr(cutting_tool, k, v)
                    except Exception:
                        pass

        return mesh_boolean(
            op="cut",
            a=current_body,
            b=cutting_tool,
            blend_radius=self.parameters.get("blend_radius", 0.0),
            name=current_body.name,
        )


class AddFeature(Feature):
    """Parametric Boolean Union / Join Feature."""

    def __init__(
        self,
        name: str = "Add",
        tool: Optional[MeshObject] = None,
        tool_mesh: Optional[MeshObject] = None,
        tool_factory: Optional[Callable[[], MeshObject]] = None,
        blend_radius: float = 0.0,
        **kwargs: Any,
    ):
        params = {"blend_radius": float(blend_radius)}
        params.update(kwargs)
        super().__init__(name=name, feature_type="Add", parameters=params)
        self.tool: Optional[MeshObject] = tool or tool_mesh
        self.tool_factory: Optional[Callable[[], MeshObject]] = tool_factory

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if current_body is None:
            tool = self.tool_factory() if self.tool_factory else self.tool
            return tool or CADPart(name=self.name)
        adding_tool = self.tool_factory() if self.tool_factory else self.tool
        if adding_tool is None:
            return current_body

        for k, v in self.parameters.items():
            if k != "blend_radius":
                if hasattr(adding_tool, "update_parameters"):
                    try:
                        adding_tool.update_parameters(**{k: v})
                    except Exception:
                        pass
                if hasattr(adding_tool, k):
                    try:
                        setattr(adding_tool, k, v)
                    except Exception:
                        pass
        return mesh_boolean(
            op="union",
            a=current_body,
            b=adding_tool,
            blend_radius=self.parameters.get("blend_radius", 0.0),
            name=current_body.name,
        )


class FeatureTree:
    """
    Sequential parametric feature history stack for a CADPart.
    Allows dynamic parameter modifications and automatic geometric re-evaluation.
    """

    def __init__(self, owner: Optional[CADPart] = None):
        self.owner: Optional[CADPart] = owner
        self.features: List[Feature] = []

    def add(self, feature: Feature) -> FeatureTree:
        """Append a feature to the parametric history."""
        self.features.append(feature)
        return self

    def get(self, name_or_id: str) -> Optional[Feature]:
        """Look up a feature by name or unique ID."""
        s = str(name_or_id).lower()
        for f in self.features:
            if f.name.lower() == s or f.id.lower() == s:
                return f
        return None

    def set_param(self, feature_name: str, param_name: str, value: Any, rebuild: bool = True) -> bool:
        """Set a parameter on a feature and optionally trigger re-evaluation."""
        feat = self.get(feature_name)
        if feat is None:
            return False
        feat.parameters[param_name] = value
        if rebuild and self.owner is not None:
            self.owner.rebuild()
        return True

    def evaluate(self) -> Optional[MeshObject]:
        """Evaluate the entire feature tree from root to leaf in sequential order."""
        body: Optional[MeshObject] = None
        for feat in self.features:
            if not feat.suppressed:
                body = feat.apply(body)
        return body

    def to_dict(self) -> List[Dict[str, Any]]:
        """Serialize feature stack for UI inspector and CollabBridge."""
        return [f.to_dict() for f in self.features]

    def __len__(self) -> int:
        return len(self.features)

    def __iter__(self):
        return iter(self.features)


__all__ = [
    "to_manifold",
    "exact_mesh_merge",
    "mesh_boolean",
    "remove_floating_slivers",
    "unpinch_duplicate_vertices",
    "unpinch_mesh",
    "cleanup_mesh",
    "fuzzy_union",
    "extract_cavity",
    "fill_cavity",
    "Feature",
    "BaseBodyFeature",
    "ExtrudeFeature",
    "RevolveFeature",
    "CutFeature",
    "AddFeature",
    "FeatureTree",
]
