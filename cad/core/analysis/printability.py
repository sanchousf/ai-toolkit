"""
3D Printability Analyzer & Auto-Orientation Optimizer Module.
Evaluates mesh watertightness, non-manifold geometry, FDM overhang support requirements (>45°),
bed envelope dimensions, and optimizes part build plate orientation for 3D printing.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Union, Sequence, Any
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

try:
    from ..geometry.object import MeshObject, ObjectGroup, CADPart
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup, CADPart


@dataclass
class PrinterBedSpec:
    """3D Printer build volume specification."""
    name: str = "Bambu Lab X1/P1/A1"
    size_x: float = 256.0
    size_y: float = 256.0
    size_z: float = 256.0
    shape: str = "rect"  # 'rect' or 'round'

    @property
    def dimensions(self) -> Tuple[float, float, float]:
        return (self.size_x, self.size_y, self.size_z)

    def fits(self, extents: Sequence[float]) -> bool:
        """Check if 3D extents (dx, dy, dz) fit within bed envelope."""
        dx, dy, dz = float(extents[0]), float(extents[1]), float(extents[2])
        if self.shape == "round":
            radius = min(self.size_x, self.size_y) / 2.0
            return (math.hypot(dx, dy) / 2.0 <= radius) and (dz <= self.size_z)
        return (dx <= self.size_x) and (dy <= self.size_y) and (dz <= self.size_z)

    @classmethod
    def from_name_or_dimensions(cls, val: Union[str, Sequence[float], PrinterBedSpec]) -> PrinterBedSpec:
        if isinstance(val, PrinterBedSpec):
            return val
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            return cls(name="Custom Bed", size_x=float(val[0]), size_y=float(val[1]), size_z=float(val[2]))
        if isinstance(val, dict):
            sx = float(val.get("width", val.get("size_x", val.get("x", 256.0))))
            sy = float(val.get("depth", val.get("size_y", val.get("y", 256.0))))
            sz = float(val.get("height", val.get("size_z", val.get("z", 256.0))))
            name = str(val.get("name", f"Custom ({sx:g}x{sy:g}x{sz:g})"))
            shape = str(val.get("shape", "rect")).lower()
            return cls(name=name, size_x=sx, size_y=sy, size_z=sz, shape=shape)
        
        s = str(val).lower().strip()
        if "bambu" in s:
            return cls(name="Bambu Lab X1/P1/A1", size_x=256.0, size_y=256.0, size_z=256.0)
        elif "mini" in s and "prusa" in s:
            return cls(name="Prusa Mini", size_x=180.0, size_y=180.0, size_z=180.0)
        elif "prusa" in s:
            return cls(name="Prusa MK3/MK4", size_x=250.0, size_y=210.0, size_z=220.0)
        elif "k1 max" in s:
            return cls(name="Creality K1 Max", size_x=300.0, size_y=300.0, size_z=300.0)
        elif "k1" in s:
            return cls(name="Creality K1", size_x=220.0, size_y=220.0, size_z=250.0)
        elif "ender" in s:
            return cls(name="Creality Ender-3", size_x=220.0, size_y=220.0, size_z=250.0)
        elif "voron" in s:
            return cls(name="Voron 2.4 (350)", size_x=350.0, size_y=350.0, size_z=350.0)
        
        # Try parse '250x210x220'
        if "x" in s:
            parts = s.split("x")
            try:
                return cls(
                    name=f"Custom ({s})",
                    size_x=float(parts[0]),
                    size_y=float(parts[1]),
                    size_z=float(parts[2]),
                )
            except Exception:
                pass

        return cls(name="Bambu Lab X1/P1/A1", size_x=256.0, size_y=256.0, size_z=256.0)


# Standard Printer Presets
PRINTER_PRESETS = {
    "k1": PrinterBedSpec("Creality K1", 220.0, 220.0, 250.0),
    "k1_max": PrinterBedSpec("Creality K1 Max", 300.0, 300.0, 300.0),
    "bambu": PrinterBedSpec("Bambu Lab X1/P1/A1", 256.0, 256.0, 256.0),
    "prusa": PrinterBedSpec("Prusa MK3/MK4", 250.0, 210.0, 220.0),
    "prusa_mini": PrinterBedSpec("Prusa Mini", 180.0, 180.0, 180.0),
    "ender3": PrinterBedSpec("Creality Ender-3", 220.0, 220.0, 250.0),
    "voron350": PrinterBedSpec("Voron 2.4 (350)", 350.0, 350.0, 350.0),
}


@dataclass
class PrintabilityReport:
    """Comprehensive diagnostic report for 3D printability."""
    part_name: str
    is_watertight: bool
    is_manifold: bool
    euler_number: int
    dimensions_mm: Tuple[float, float, float]
    bed_spec: PrinterBedSpec
    fits_bed: bool
    total_surface_area_mm2: float
    overhang_angle_threshold_deg: float
    overhang_area_mm2: float
    overhang_percentage: float
    overhang_faces_count: int
    estimated_support_volume_mm3: float
    bed_contact_area_mm2: float
    min_wall_thickness_mm: float
    has_thin_walls: bool
    warnings: List[str] = field(default_factory=list)

    @property
    def is_printable(self) -> bool:
        return self.is_watertight and self.is_manifold and self.fits_bed

    def summary_text(self) -> str:
        status = "PASSED" if self.is_printable else "WARNINGS FOUND"
        lines = [
            f"=== 3D Printability Diagnostics: {self.part_name} [{status}] ===",
            f"  * Watertight / Manifold: {self.is_watertight} (Euler: {self.euler_number})",
            f"  * Dimensions (LxWxH): {self.dimensions_mm[0]:.1f} x {self.dimensions_mm[1]:.1f} x {self.dimensions_mm[2]:.1f} mm",
            f"  * Bed Envelope ({self.bed_spec.name}): {'Fits' if self.fits_bed else 'EXCEEDS BED LIMITS'}",
            f"  * Overhang Area (> {self.overhang_angle_threshold_deg:.0f}°): {self.overhang_area_mm2:.1f} mm² ({self.overhang_percentage:.1f}% of surface)",
            f"  * Est. Support Volume: {self.estimated_support_volume_mm3:.1f} mm³",
            f"  * First-Layer Bed Contact: {self.bed_contact_area_mm2:.1f} mm²",
            f"  * Min Estimated Wall: {self.min_wall_thickness_mm:.2f} mm ({'THIN WALL DETECTED' if self.has_thin_walls else 'Safe > 0.8mm'})",
        ]
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ! {w}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "part_name": self.part_name,
            "is_printable": self.is_printable,
            "is_watertight": self.is_watertight,
            "is_manifold": self.is_manifold,
            "euler_number": self.euler_number,
            "dimensions_mm": list(self.dimensions_mm),
            "bed_spec": {
                "name": self.bed_spec.name,
                "dimensions": list(self.bed_spec.dimensions),
            },
            "fits_bed": self.fits_bed,
            "total_surface_area_mm2": self.total_surface_area_mm2,
            "overhang_angle_threshold_deg": self.overhang_angle_threshold_deg,
            "overhang_area_mm2": self.overhang_area_mm2,
            "overhang_percentage": self.overhang_percentage,
            "overhang_faces_count": self.overhang_faces_count,
            "estimated_support_volume_mm3": self.estimated_support_volume_mm3,
            "bed_contact_area_mm2": self.bed_contact_area_mm2,
            "min_wall_thickness_mm": self.min_wall_thickness_mm,
            "has_thin_walls": self.has_thin_walls,
            "warnings": self.warnings,
        }


def _extract_trimesh(mesh_or_part: Union[MeshObject, trimesh.Trimesh]) -> Tuple[trimesh.Trimesh, str]:
    """Convert MeshObject, CADPart, or ObjectGroup to a merged world-space trimesh.Trimesh."""
    if isinstance(mesh_or_part, trimesh.Trimesh):
        return mesh_or_part, "Trimesh"

    name = getattr(mesh_or_part, "name", "Part")
    verts = mesh_or_part.get_vertices()
    faces = mesh_or_part.get_faces()

    if len(verts) == 0 or len(faces) == 0:
        return trimesh.Trimesh(), name

    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return tm, name


def analyze_printability(
    mesh_or_part: Union[MeshObject, trimesh.Trimesh],
    bed_spec: Optional[Union[str, Sequence[float], PrinterBedSpec]] = None,
    max_overhang_angle_deg: float = 45.0,
    min_wall_thickness: float = 0.8,
) -> PrintabilityReport:
    """
    Analyze 3D printability of a solid CAD body or mesh.
    
    Args:
        mesh_or_part: CADPart, MeshObject, or trimesh.Trimesh entity.
        bed_spec: Target printer bed spec (name string, dimensions sequence, or PrinterBedSpec).
        max_overhang_angle_deg: Critical FDM overhang angle from vertical (typically 45° to 50°).
        min_wall_thickness: Minimum acceptable shell/wall thickness in mm.
        
    Returns:
        PrintabilityReport containing watertight status, overhang surface area,
        estimated support volume, bed fit status, and wall thickness diagnostics.
    """
    tm, part_name = _extract_trimesh(mesh_or_part)
    spec = PrinterBedSpec.from_name_or_dimensions(bed_spec or "bambu")
    warnings: List[str] = []

    if len(tm.vertices) == 0 or len(tm.faces) == 0:
        return PrintabilityReport(
            part_name=part_name,
            is_watertight=False,
            is_manifold=False,
            euler_number=0,
            dimensions_mm=(0.0, 0.0, 0.0),
            bed_spec=spec,
            fits_bed=True,
            total_surface_area_mm2=0.0,
            overhang_angle_threshold_deg=max_overhang_angle_deg,
            overhang_area_mm2=0.0,
            overhang_percentage=0.0,
            overhang_faces_count=0,
            estimated_support_volume_mm3=0.0,
            bed_contact_area_mm2=0.0,
            min_wall_thickness_mm=0.0,
            has_thin_walls=False,
            warnings=["Mesh has 0 vertices or faces."],
        )

    # 1. Watertight & Manifold check
    is_watertight = bool(tm.is_watertight)
    is_manifold = bool(tm.is_winding_consistent and len(tm.edges_face) > 0)
    euler_num = int(tm.euler_number)

    if not is_watertight:
        warnings.append("Mesh is NOT watertight (contains open boundary edges or holes).")

    # 2. Dimensions and Bed Fit
    bounds = tm.bounds
    extents = (bounds[1] - bounds[0]).astype(float)
    dimensions_mm = (float(extents[0]), float(extents[1]), float(extents[2]))
    fits_bed = spec.fits(dimensions_mm)

    if not fits_bed:
        warnings.append(
            f"Object dimensions ({extents[0]:.1f} x {extents[1]:.1f} x {extents[2]:.1f} mm) exceed build bed limits ({spec.size_x:g} x {spec.size_y:g} x {spec.size_z:g} mm). "
            "Hint: Pass --bed <preset|WxHxD> or set 'printer_bed' in cad.config.json."
        )

    # 3. Overhang Analysis (Build direction: +Z)
    normals = tm.face_normals
    areas = tm.area_faces
    total_area = float(np.sum(areas))

    z_min = float(bounds[0][2])
    face_centers = tm.triangles.mean(axis=1)

    # Faces resting directly on build plate (z ~ z_min within 0.1mm and pointing down)
    on_bed_mask = (np.abs(face_centers[:, 2] - z_min) < 0.15) & (normals[:, 2] < -0.5)
    bed_contact_area = float(np.sum(areas[on_bed_mask]))

    # Overhang calculation:
    # A downward-facing face has normal_z < -0.05.
    # Angle from vertical (downward -Z): cos(alpha) = -normal_z.
    # If angle from vertical > max_overhang_angle_deg, normal_z < -cos(radians(max_overhang_angle_deg))
    # E.g. at 45 degrees: normal_z < -cos(45°) = -0.7071
    crit_cos = math.cos(math.radians(max_overhang_angle_deg))
    is_downward = normals[:, 2] < -0.05
    is_overhang = is_downward & (normals[:, 2] < -crit_cos) & (~on_bed_mask)

    overhang_area = float(np.sum(areas[is_overhang]))
    overhang_count = int(np.sum(is_overhang))
    overhang_pct = (overhang_area / total_area * 100.0) if total_area > 0 else 0.0

    # Approximate support volume: integrate overhang face area * height above bed
    overhang_heights = np.maximum(face_centers[is_overhang, 2] - z_min, 0.0) if overhang_count > 0 else np.empty(0)
    support_vol = float(np.sum(areas[is_overhang] * overhang_heights)) if overhang_count > 0 else 0.0

    if overhang_area > 0:
        warnings.append(
            f"Overhang regions requiring support: {overhang_area:.1f} mm² ({overhang_pct:.1f}% of surface area)."
        )

    # 4. Wall Thickness Estimation
    # Probe sample points using ray-mesh intersection along inverted surface normals
    min_thickness = float("inf")
    has_thin = False

    sample_size = min(len(tm.faces), 150)
    if sample_size > 0:
        sample_indices = np.linspace(0, len(tm.faces) - 1, sample_size, dtype=int)
        sample_origins = face_centers[sample_indices] + normals[sample_indices] * (-1e-3)
        sample_dirs = -normals[sample_indices]

        try:
            locations, index_ray, _ = tm.ray.intersects_location(
                ray_origins=sample_origins,
                ray_directions=sample_dirs,
                multiple_hits=False,
            )
            if len(locations) > 0:
                dists = np.linalg.norm(locations - sample_origins[index_ray], axis=1)
                valid_dists = dists[dists > 1e-3]
                if len(valid_dists) > 0:
                    min_thickness = float(np.min(valid_dists))
        except Exception:
            min_thickness = float(min_wall_thickness)

    if min_thickness == float("inf"):
        min_thickness = float(min_wall_thickness)

    if min_thickness < min_wall_thickness:
        has_thin = True
        warnings.append(
            f"Minimum estimated wall thickness is {min_thickness:.2f} mm (below {min_wall_thickness:.2f} mm recommended for standard 0.4mm nozzle)."
        )

    return PrintabilityReport(
        part_name=part_name,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        euler_number=euler_num,
        dimensions_mm=dimensions_mm,
        bed_spec=spec,
        fits_bed=fits_bed,
        total_surface_area_mm2=total_area,
        overhang_angle_threshold_deg=max_overhang_angle_deg,
        overhang_area_mm2=overhang_area,
        overhang_percentage=overhang_pct,
        overhang_faces_count=overhang_count,
        estimated_support_volume_mm3=support_vol,
        bed_contact_area_mm2=bed_contact_area,
        min_wall_thickness_mm=min_thickness,
        has_thin_walls=has_thin,
        warnings=warnings,
    )


def find_optimal_print_orientation(
    mesh_or_part: Union[MeshObject, trimesh.Trimesh],
    bed_spec: Optional[Union[str, Sequence[float], PrinterBedSpec]] = None,
    max_overhang_angle_deg: float = 45.0,
) -> Tuple[np.ndarray, CADPart, PrintabilityReport]:
    """
    Find optimal 3D print build plate orientation that minimizes support overhang volume,
    maximizes first-layer bed contact area, and minimizes print Z-height.
    
    Args:
        mesh_or_part: CADPart or MeshObject to optimize.
        bed_spec: Target printer bed spec.
        max_overhang_angle_deg: Overhang angle threshold from vertical.
        
    Returns:
        Tuple of (optimal_3x3_rotation_matrix, oriented_CADPart, best_PrintabilityReport).
    """
    tm, part_name = _extract_trimesh(mesh_or_part)
    spec = PrinterBedSpec.from_name_or_dimensions(bed_spec or "bambu")

    if len(tm.vertices) == 0:
        dummy = CADPart(name=f"{part_name}_Oriented")
        return np.eye(3), dummy, analyze_printability(dummy, spec)

    # Generate candidate orientations:
    # 1. 6 Cardinal directions (+Z, -Z, +X, -X, +Y, -Y)
    candidate_rotations: List[np.ndarray] = [
        np.eye(3),
        Rotation.from_euler("x", 180, degrees=True).as_matrix(),
        Rotation.from_euler("x", 90, degrees=True).as_matrix(),
        Rotation.from_euler("x", -90, degrees=True).as_matrix(),
        Rotation.from_euler("y", 90, degrees=True).as_matrix(),
        Rotation.from_euler("y", -90, degrees=True).as_matrix(),
    ]

    # 2. Planar faces of the convex hull (natural resting facets)
    try:
        hull = tm.convex_hull
        if len(hull.faces) > 0:
            normals = hull.face_normals
            areas = hull.area_faces
            # Take top 10 largest convex hull faces
            top_indices = np.argsort(areas)[::-1][:10]
            for idx in top_indices:
                fn = normals[idx]
                if np.linalg.norm(fn) > 1e-4:
                    fn = fn / np.linalg.norm(fn)
                    # We want this face normal to point straight down: [0, 0, -1]
                    target = np.array([0.0, 0.0, -1.0])
                    dot = np.clip(np.dot(fn, target), -1.0, 1.0)
                    if dot < -0.99999:
                        rot = Rotation.from_euler("x", 180, degrees=True).as_matrix()
                    elif dot > 0.99999:
                        rot = np.eye(3)
                    else:
                        axis = np.cross(fn, target)
                        axis /= np.linalg.norm(axis)
                        rot = Rotation.from_rotvec(axis * math.acos(dot)).as_matrix()
                    candidate_rotations.append(rot)
    except Exception:
        pass

    best_score = float("inf")
    best_rot = np.eye(3)
    best_report: Optional[PrintabilityReport] = None
    best_mesh: Optional[trimesh.Trimesh] = None

    for rot in candidate_rotations:
        candidate_tm = tm.copy()
        candidate_tm.apply_transform(trimesh.transformations.compose_matrix(
            angles=trimesh.transformations.euler_from_matrix(rot)
        ))
        # Ground bottom at z=0
        z_min = float(candidate_tm.bounds[0][2])
        candidate_tm.apply_translation([0.0, 0.0, -z_min])

        report = analyze_printability(
            candidate_tm,
            bed_spec=spec,
            max_overhang_angle_deg=max_overhang_angle_deg,
        )

        # Multi-objective optimization cost:
        # Overhang area (heavy penalty) + Z height (print time) - bed contact (adhesion bonus)
        extents = report.dimensions_mm
        height = extents[2]
        
        # Bed fit penalty
        bed_penalty = 1e6 if not report.fits_bed else 0.0

        score = (
            bed_penalty
            + (report.overhang_area_mm2 * 2.0)
            + (report.estimated_support_volume_mm3 * 0.05)
            + (height * 0.5)
            - (report.bed_contact_area_mm2 * 0.8)
        )

        if score < best_score:
            best_score = score
            best_rot = rot
            best_report = report
            best_mesh = candidate_tm

    if best_mesh is None:
        best_mesh = tm
        best_rot = np.eye(3)
        best_report = analyze_printability(tm, spec)

    oriented_part = CADPart(
        name=f"{part_name}_OptimalPrint",
        vertices=best_mesh.vertices.copy(),
        faces=best_mesh.faces.copy(),
    )
    oriented_part.user_data = {
        "type": "OptimalPrintOrientation",
        "optimal_rotation_matrix": best_rot.tolist(),
        "printability": best_report.to_dict(),
    }

    return best_rot, oriented_part, best_report


__all__ = [
    "PrinterBedSpec",
    "PRINTER_PRESETS",
    "PrintabilityReport",
    "analyze_printability",
    "find_optimal_print_orientation",
]

