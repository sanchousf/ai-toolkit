"""
3D Mesh Topology & Internal Defect Diagnostics Module.
Analyzes watertightness, 2-manifold integrity, Euler characteristic, genus (handles/tunnels),
connected shells, floating debris/slivers, non-manifold edges, and internal coplanar seam faces.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Union, Sequence, Any, Set
import numpy as np
import trimesh
import manifold3d

try:
    from ..geometry.object import MeshObject
    from ..geometry.vector import Vector3, Axis
except ImportError:
    from core.geometry.object import MeshObject
    from core.geometry.vector import Vector3, Axis


@dataclass
class TopologyReport:
    """Comprehensive diagnostic report for 3D mesh topology and internal defects."""
    part_name: str
    is_watertight: bool
    is_manifold: bool
    euler_number: int
    genus: int
    shells_count: int
    floating_debris_count: int
    floating_debris_volume: float
    non_manifold_edges_count: int
    open_boundary_edges_count: int
    self_intersections_count: int
    coplanar_seam_faces_count: int
    volume_mm3: float
    surface_area_mm2: float
    warnings: List[str] = field(default_factory=list)
    shell_count: Optional[int] = None
    non_manifold_edges: Optional[int] = None

    def __post_init__(self) -> None:
        if self.shell_count is not None and self.shells_count == 0:
            self.shells_count = self.shell_count
        elif self.shell_count is None:
            self.shell_count = self.shells_count
        if self.non_manifold_edges is not None and self.non_manifold_edges_count == 0:
            self.non_manifold_edges_count = self.non_manifold_edges
        elif self.non_manifold_edges is None:
            self.non_manifold_edges = self.non_manifold_edges_count

    @property
    def is_clean(self) -> bool:
        """True if mesh is a single-shell, watertight 2-manifold without floating debris or internal defects."""
        return (
            self.is_watertight
            and self.is_manifold
            and self.shells_count == 1
            and self.floating_debris_count == 0
            and self.non_manifold_edges_count == 0
            and self.open_boundary_edges_count == 0
            and self.coplanar_seam_faces_count == 0
        )

    def summary(self) -> str:
        """Alias for summary_text()."""
        return self.summary_text()

    def summary_text(self) -> str:
        """Formatted human-readable summary of topology diagnostic findings."""
        status = "CLEAN SOLID" if self.is_clean else "DEFECTS DETECTED"
        genus_desc = "Sphere/Solid (g=0)" if self.genus == 0 else f"{self.genus} Tunnels/Handles"
        shells_desc = "1 continuous solid body" if self.shells_count == 1 else f"{self.shells_count} disconnected shells"
        lines = [
            f"=== 3D Topology Diagnostics: {self.part_name} [{status}] ===",
            f"  * Watertight / Closed: {self.is_watertight} | 2-Manifold: {self.is_manifold}",
            f"  * Euler Characteristic: {self.euler_number} | Genus: {self.genus} ({genus_desc})",
            f"  * Connected Shells: {self.shells_count} ({shells_desc})",
            f"  * Floating Debris: {self.floating_debris_count} fragments ({self.floating_debris_volume:.2f} mm³ total)",
            f"  * Non-Manifold Edges: {self.non_manifold_edges_count} | Open Boundary Edges: {self.open_boundary_edges_count}",
            f"  * Internal / Coplanar Seam Faces: {self.coplanar_seam_faces_count}",
            f"  * Volume: {self.volume_mm3:.2f} mm³ | Surface Area: {self.surface_area_mm2:.2f} mm²",
        ]
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ! {w}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report to JSON-compatible dictionary."""
        d = asdict(self)
        d["shell_count"] = self.shells_count
        d["non_manifold_edges"] = self.non_manifold_edges_count
        d["summary"] = self.summary_text()
        return d


def analyze_topology(
    mesh_or_part: Union[MeshObject, trimesh.Trimesh, Any],
    min_debris_volume: float = 1.0,
    name: Optional[str] = None,
) -> TopologyReport:
    """
    Perform deep topological and internal defect inspection on a 3D model.

    Args:
        mesh_or_part: MeshObject, CADPart, ObjectGroup, or trimesh.Trimesh instance.
        min_debris_volume: Minimum volume in mm³ below which disconnected shells are classified as debris.
        name: Optional label for the analyzed object.

    Returns:
        TopologyReport with Euler number, genus, shell count, debris breakdown, and warnings.
    """
    if isinstance(mesh_or_part, trimesh.Trimesh):
        verts = np.asarray(mesh_or_part.vertices, dtype=np.float32)
        faces = np.asarray(mesh_or_part.faces, dtype=np.int32)
        part_name = name or "Trimesh_Model"
    else:
        part_name = name or getattr(mesh_or_part, "name", "CAD_Model")
        verts = np.asarray(mesh_or_part.get_vertices(), dtype=np.float32)
        faces = np.asarray(mesh_or_part.get_faces(), dtype=np.int32)

    if len(verts) == 0 or len(faces) == 0:
        return TopologyReport(
            part_name=part_name,
            is_watertight=False,
            is_manifold=False,
            euler_number=0,
            genus=0,
            shells_count=0,
            floating_debris_count=0,
            floating_debris_volume=0.0,
            non_manifold_edges_count=0,
            open_boundary_edges_count=0,
            self_intersections_count=0,
            coplanar_seam_faces_count=0,
            volume_mm3=0.0,
            surface_area_mm2=0.0,
            warnings=["Model geometry is empty (0 vertices or 0 faces)."],
        )

    warnings: List[str] = []

    # 1. Trimesh Representation & Analysis
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    is_watertight = bool(tm.is_watertight)
    euler_number = int(tm.euler_number)
    vol_mm3 = float(abs(tm.volume)) if is_watertight else 0.0
    area_mm2 = float(tm.area)

    # Boundary edges & non-manifold edges
    edges_sorted = tm.edges_sorted
    if len(edges_sorted) > 0:
        _, edge_counts = np.unique(edges_sorted, axis=0, return_counts=True)
        open_edges_count = int(np.sum(edge_counts == 1))
        non_manifold_edges_count = int(np.sum(edge_counts > 2))
    else:
        open_edges_count = 0
        non_manifold_edges_count = 0

    # 2. Manifold3D Diagnostics (Genus & Watertight 2-Manifold Status)
    is_manifold = False
    genus = 0
    try:
        m_mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
        mani = manifold3d.Manifold(m_mesh)
        status = mani.status()
        is_manifold = (status == manifold3d.Error.NoError) and not mani.is_empty()
        if is_manifold:
            genus = int(mani.genus())
            if not is_watertight and is_manifold:
                is_watertight = True
                vol_mm3 = float(abs(mani.volume()))
    except Exception:
        # Fallback genus estimation from Euler characteristic: chi = 2 - 2g => g = (2 - chi) / 2
        genus = max(0, int((2 - euler_number) // 2))

    # 3. Disconnected Shells and Floating Debris Breakdown
    try:
        comps = tm.split(only_watertight=False)
        shells_count = len(comps)
    except Exception:
        comps = [tm]
        shells_count = 1

    floating_debris_count = 0
    floating_debris_volume = 0.0

    if shells_count > 1:
        comp_vols = [float(abs(c.volume)) if c.is_watertight else 0.0 for c in comps]
        max_v = max(comp_vols) if comp_vols else 0.0
        for i, c in enumerate(comps):
            c_vol = comp_vols[i]
            # Debris: volume < min_debris_volume or tiny relative sliver (<0.1% of max)
            if c_vol < min_debris_volume or (max_v > 0 and c_vol < max_v * 0.001):
                floating_debris_count += 1
                floating_debris_volume += c_vol

    # 4. Internal / Coplanar Seam Faces Detection
    # Detect coincident or opposed triangle face pairs inside the mesh (common artifact of coincident CSG unions)
    coplanar_seam_faces = 0
    if len(faces) > 2:
        try:
            face_centers = verts[faces].mean(axis=1)
            # Find duplicate or near-duplicate face centers (distance < 0.01mm)
            quantized = np.round(face_centers / 0.02).astype(np.int64)
            _, counts = np.unique(quantized, axis=0, return_counts=True)
            dups = counts[counts > 1]
            coplanar_seam_faces = int(np.sum(dups))
        except Exception:
            coplanar_seam_faces = 0

    # 5. Populate Diagnostic Warnings
    if not is_watertight:
        warnings.append("Mesh is not watertight (contains holes or non-enclosed boundary edges).")
    if not is_manifold:
        warnings.append("Mesh is not a 2-manifold solid (contains self-intersections or degenerate topology).")
    if shells_count > 1:
        if floating_debris_count > 0:
            warnings.append(
                f"Mesh contains {floating_debris_count} floating sliver/debris fragments ({floating_debris_volume:.2f} mm³ total). Use remove_floating_slivers() to clean."
            )
        else:
            warnings.append(f"Mesh consists of {shells_count} separate disconnected solid bodies.")
    if genus > 0:
        warnings.append(
            f"Mesh has genus={genus} ({genus} through-holes, handles, or coincident internal seam tunnels)."
        )
    if non_manifold_edges_count > 0:
        warnings.append(f"Found {non_manifold_edges_count} non-manifold edges with >2 adjacent faces.")
    if coplanar_seam_faces > 0:
        warnings.append(f"Detected approximately {coplanar_seam_faces} coincident / coplanar seam faces.")

    return TopologyReport(
        part_name=part_name,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        euler_number=euler_number,
        genus=genus,
        shells_count=shells_count,
        floating_debris_count=floating_debris_count,
        floating_debris_volume=float(floating_debris_volume),
        non_manifold_edges_count=non_manifold_edges_count,
        open_boundary_edges_count=open_edges_count,
        self_intersections_count=0,
        coplanar_seam_faces_count=coplanar_seam_faces,
        volume_mm3=vol_mm3,
        surface_area_mm2=area_mm2,
        warnings=warnings,
    )


@dataclass
class CavityInfo:
    """Diagnostic and geometric info for an identified hollow cavity or trapped void."""
    index: int
    volume: float
    bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
    centroid: Tuple[float, float, float]
    mesh: Any  # CADPart
    is_watertight: bool = True

    @property
    def volume_mm3(self) -> float:
        return self.volume

    @property
    def part(self) -> Any:
        return self.mesh

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "volume_mm3": round(self.volume, 2),
            "bounds": [
                [round(float(v), 2) for v in self.bounds[0]],
                [round(float(v), 2) for v in self.bounds[1]],
            ],
            "centroid": [round(float(c), 2) for c in self.centroid],
            "is_watertight": self.is_watertight,
        }


def resolve_planar_solid_polygons(polygons_closed: Sequence[Any]) -> List[Any]:
    """
    Given a list of 2D closed polygon boundaries from a cross-section slice,
    resolve the containment hierarchy (even-odd winding rule) to return true solid polygons with holes.

    Solves the nested boundary problem without requiring external spatial index dependencies (rtree).
    - Depth 0 (outer shell) minus Depth 1 (cavities)
    - Depth 2 (internal islands / bosses) minus Depth 3 (hollow cores)
    """
    from shapely.geometry import Point, Polygon

    raw_polys = [p for p in polygons_closed if p is not None and getattr(p, "is_valid", False) and getattr(p, "area", 0.0) > 1e-4]
    if not raw_polys:
        return []

    raw_polys = sorted(raw_polys, key=lambda p: float(p.area), reverse=True)
    n = len(raw_polys)
    contains_mat = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                try:
                    coords = getattr(raw_polys[j].exterior, "coords", [])
                    if len(coords) > 0:
                        pt = Point(coords[0])
                        if raw_polys[i].contains(pt):
                            contains_mat[i][j] = True
                except Exception:
                    pass

    depths = [sum(contains_mat[j][i] for j in range(n)) for i in range(n)]

    solid_polys: List[Polygon] = []
    for i in range(n):
        if depths[i] % 2 == 0:  # Solid domain
            cur = raw_polys[i]
            for j in range(n):
                if depths[j] == depths[i] + 1 and contains_mat[i][j]:
                    try:
                        cur = cur.difference(raw_polys[j])
                    except Exception:
                        pass
            if isinstance(cur, Polygon):
                if cur.is_valid and cur.area > 1e-4:
                    solid_polys.append(cur)
            elif hasattr(cur, "geoms"):
                for g in cur.geoms:
                    if isinstance(g, Polygon) and g.is_valid and g.area > 1e-4:
                        solid_polys.append(g)

    return solid_polys


def detect_hollow_spaces(
    model: Any,
    axis: Union[Vector3, Sequence[float], np.ndarray, str] = Axis.Z,
    step: float = 0.5,
    min_volume: float = 50.0,
    min_coord: Optional[float] = None,
    max_coord: Optional[float] = None,
) -> List[CavityInfo]:
    """
    Detect enclosed hollow spaces and internal cavities inside a 3D model or ObjectGroup.

    Args:
        model: Input mesh object or ObjectGroup.
        axis: Slicing normal direction vector (e.g. Axis.Z, Axis.X, (0, 0, 1), or "Z").
        step: Slicing distance step in mm.
        min_volume: Minimum cavity volume in mm³ to keep.
        min_coord: Optional lower bound cutoff along axis direction vector.
        max_coord: Optional upper bound cutoff along axis direction vector.

    Returns a list of CavityInfo descriptors containing the extracted CADPart solid plug,
    exact volume (mm³), bounding box extents, and 3D centroid coordinates.
    """
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    try:
        from ...scene import CADPart
        from ..io.exporter import CADExporter
        from ..modeling.features import to_manifold
    except (ImportError, ValueError):
        from scene import CADPart
        from core.io.exporter import CADExporter
        from core.modeling.features import to_manifold

    # 1. First check if exact Manifold has internal cavities (negative volume components)
    try:
        m = to_manifold(model)
        decomp = m.decompose()
        manifold_cavities: List[CavityInfo] = []
        for d in decomp:
            vol = float(d.volume())
            if vol < -min_volume:
                dm = d.to_mesh()
                inv_faces = dm.tri_verts[:, [0, 2, 1]]
                verts = np.asarray(dm.vert_properties[:, :3], dtype=np.float32)
                faces = np.asarray(inv_faces, dtype=np.int32)
                part = CADPart(
                    name=f"Plug_{len(manifold_cavities)+1}",
                    vertices=verts,
                    faces=faces,
                    color=(255, 140, 40, 255),
                )
                min_b = tuple(float(x) for x in np.min(verts, axis=0))
                max_b = tuple(float(x) for x in np.max(verts, axis=0))
                centroid = tuple(float(x) for x in np.mean(verts, axis=0))
                manifold_cavities.append(
                    CavityInfo(
                        index=len(manifold_cavities),
                        volume=abs(vol),
                        bounds=(min_b, max_b),
                        centroid=centroid,
                        mesh=part,
                        is_watertight=True,
                    )
                )
        if manifold_cavities:
            return manifold_cavities
    except Exception:
        pass

    # 2. Slicing-based trapped void detection along axis vector
    leaf_meshes = CADExporter._to_trimesh_leaves(model) if hasattr(CADExporter, "_to_trimesh_leaves") else [CADExporter._to_trimesh(model)]
    if not leaf_meshes:
        return []

    combined_tm = trimesh.util.concatenate(leaf_meshes) if len(leaf_meshes) > 1 else leaf_meshes[0]
    all_verts = getattr(combined_tm, "vertices", None)
    if all_verts is None or len(all_verts) == 0:
        return []

    # Coerce axis parameter to unit direction vector
    normal = Axis.to_np_array(axis)

    # Project vertices onto slicing direction normal
    projections = all_verts @ normal
    min_val = float(np.min(projections))
    max_val = float(np.max(projections))
    if min_coord is not None:
        min_val = max(min_val, float(min_coord))
    if max_coord is not None:
        max_val = min(max_val, float(max_coord))

    if min_val >= max_val:
        return []

    pos_list = [min_val + min(step * 0.4, 0.08)]
    p = min_val + step
    while p < max_val - min(step * 0.4, 0.08):
        pos_list.append(round(p, 4))
        p += step
    pos_list.append(max_val - min(step * 0.4, 0.08))
    positions = np.array(sorted(list(set(pos_list))), dtype=np.float32)
    if len(positions) < 3:
        return []

    layer_data: List[Tuple[float, Any, List[Polygon], Optional[np.ndarray]]] = []
    for pos in positions:
        origin = normal * float(pos)
        sec = combined_tm.section(plane_normal=normal, plane_origin=origin)
        if sec is None:
            layer_data.append((pos, None, [], None))
            continue
        try:
            s2d_res = sec.to_2D()
            s2d = s2d_res[0] if isinstance(s2d_res, tuple) else s2d_res
            to_3d = s2d_res[1] if isinstance(s2d_res, tuple) and len(s2d_res) > 1 else None
            if to_3d is not None and np.dot(to_3d[:3, 2], normal) < 0:
                # Ensure local Z aligns along slicing direction normal (maintaining det(R)=+1)
                to_3d = to_3d.copy()
                to_3d[:3, 2] = -to_3d[:3, 2]
                to_3d[:3, 0] = -to_3d[:3, 0]
        except Exception:
            layer_data.append((pos, None, [], None))
            continue

        raw = getattr(s2d, "polygons_closed", [])
        solids = resolve_planar_solid_polygons(raw)
        solid_union = unary_union(solids) if solids else None
        holes: List[Polygon] = []
        for s in solids:
            for h in s.interiors:
                h_poly = Polygon(h.coords)
                if solid_union is not None:
                    try:
                        diff = h_poly.difference(solid_union)
                        if isinstance(diff, Polygon) and diff.area > min_volume:
                            holes.append(diff)
                        elif hasattr(diff, "geoms"):
                            for g in diff.geoms:
                                if isinstance(g, Polygon) and g.area > min_volume:
                                    holes.append(g)
                    except Exception:
                        if h_poly.area > min_volume:
                            holes.append(h_poly)
                else:
                    if h_poly.area > min_volume:
                        holes.append(h_poly)
        layer_data.append((pos, solid_union, holes, to_3d))

    # Trace connected components of overlapping holes across layers
    components: List[Set[Tuple[int, int]]] = []
    for k in range(len(layer_data) - 1):
        holes_k = layer_data[k][2]
        holes_next = layer_data[k + 1][2]
        for i, ha in enumerate(holes_k):
            for j, hb in enumerate(holes_next):
                if ha.intersects(hb) and ha.intersection(hb).area > 0.05 * min(ha.area, hb.area):
                    ca = next((c for c in components if (k, i) in c), None)
                    cb = next((c for c in components if (k + 1, j) in c), None)
                    if ca is None and cb is None:
                        components.append({(k, i), (k + 1, j)})
                    elif ca is not None and cb is None:
                        ca.add((k + 1, j))
                    elif ca is None and cb is not None:
                        cb.add((k, i))
                    elif ca is not cb:
                        ca.update(cb)
                        components.remove(cb)

    for k in range(len(layer_data)):
        for i in range(len(layer_data[k][2])):
            if not any((k, i) in c for c in components):
                components.append({(k, i)})

    plugs: List[CavityInfo] = []
    for c in components:
        min_k = min(k for k, _ in c)
        max_k = max(k for k, _ in c)

        # Check bottom boundary: a cavity is open if it extends to the very bottom boundary (min_k == 0)
        # or if the slice below it (min_k - 1) has no solid floor
        if min_k == 0:
            if min_coord is None:
                continue
        elif layer_data[min_k - 1][1] is None:
            if min_coord is None:
                continue

        # Check top boundary: a cavity is open if it extends to the very top boundary (max_k == len(layer_data) - 1)
        # or if the slice above it (max_k + 1) has no solid ceiling
        if max_k >= len(layer_data) - 1:
            if max_coord is None:
                continue
        elif layer_data[max_k + 1][1] is None:
            if max_coord is None:
                continue

        # Construct 3D solid plug for this enclosed cavity component
        comp_slabs: List[manifold3d.Manifold] = []
        for k, i in c:
            h = layer_data[k][2][i]
            to_3d = layer_data[k][3]
            if to_3d is None:
                continue

            ext_coords = list(h.exterior.coords)
            if not h.exterior.is_ccw:
                ext_coords = ext_coords[::-1]
            rings = [ext_coords]
            for hole in h.interiors:
                h_coords = list(hole.coords)
                if Polygon(h_coords).exterior.is_ccw:
                    h_coords = h_coords[::-1]
                rings.append(h_coords)
            try:
                cs = manifold3d.CrossSection(rings)
                slab = manifold3d.Manifold.extrude(cs, step)
                slab_mesh = slab.to_mesh()
                slab_verts = trimesh.transformations.transform_points(
                    slab_mesh.vert_properties[:, :3], to_3d
                )
                m_slab = manifold3d.Manifold(
                    manifold3d.Mesh(
                        vert_properties=np.ascontiguousarray(slab_verts, dtype=np.float32),
                        tri_verts=np.ascontiguousarray(slab_mesh.tri_verts, dtype=np.uint32),
                    )
                )
                comp_slabs.append(m_slab)
            except Exception:
                pass

        if not comp_slabs:
            continue

        try:
            unified = manifold3d.Manifold.batch_boolean(comp_slabs, manifold3d.OpType.Add)
            vol = float(unified.volume())
            if vol >= min_volume:
                dm = unified.to_mesh()
                verts = np.asarray(dm.vert_properties[:, :3], dtype=np.float32)
                faces = np.asarray(dm.tri_verts, dtype=np.int32)
                part = CADPart(
                    name=f"Plug_{len(plugs)+1}",
                    vertices=verts,
                    faces=faces,
                    color=(255, 140, 40, 255),
                )
                min_b = tuple(float(x) for x in np.min(verts, axis=0))
                max_b = tuple(float(x) for x in np.max(verts, axis=0))
                centroid = tuple(float(x) for x in np.mean(verts, axis=0))
                plugs.append(
                    CavityInfo(
                        index=len(plugs),
                        volume=vol,
                        bounds=(min_b, max_b),
                        centroid=centroid,
                        mesh=part,
                        is_watertight=True,
                    )
                )
        except Exception:
            pass

    return plugs


# Alias matching API documentation and CLI references
detect_cavities = detect_hollow_spaces
