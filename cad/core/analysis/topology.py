"""
3D Mesh Topology & Internal Defect Diagnostics Module.
Analyzes watertightness, 2-manifold integrity, Euler characteristic, genus (handles/tunnels),
connected shells, floating debris/slivers, non-manifold edges, and internal coplanar seam faces.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Union, Sequence, Any
import numpy as np
import trimesh
import manifold3d

try:
    from ..geometry.object import MeshObject
except ImportError:
    from core.geometry.object import MeshObject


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
