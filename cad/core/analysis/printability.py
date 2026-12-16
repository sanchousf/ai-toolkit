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

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.part import CADPart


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
        s_norm = s.replace("-", "_").replace(" ", "_")

        if s in PRINTER_PRESETS:
            return PRINTER_PRESETS[s]
        if s_norm in PRINTER_PRESETS:
            return PRINTER_PRESETS[s_norm]
        for preset in PRINTER_PRESETS.values():
            if preset.name.lower() == s:
                return preset

        for key, preset in sorted(
            PRINTER_PRESETS.items(),
            key=lambda kv: (len(kv[0]), len(kv[1].name)),
            reverse=True,
        ):
            key_words = key.lower().replace("_", " ")
            if key.lower() in s_norm or key_words in s or preset.name.lower() in s:
                return preset

        if s:
            for key, preset in PRINTER_PRESETS.items():
                if s in key.lower() or s in preset.name.lower():
                    return preset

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

        return next(iter(PRINTER_PRESETS.values()), cls())


# Standard Printer Presets
PRINTER_PRESETS = {
    # Creality K-Series, Multicolor & Flagships
    "k1": PrinterBedSpec("Creality K1", 220.0, 220.0, 250.0),
    "k1c": PrinterBedSpec("Creality K1C", 220.0, 220.0, 250.0),
    "k1_se": PrinterBedSpec("Creality K1 SE", 220.0, 220.0, 250.0),
    "k1_max": PrinterBedSpec("Creality K1 Max", 300.0, 300.0, 300.0),
    "k2": PrinterBedSpec("Creality K2", 260.0, 260.0, 260.0),
    "k2_pro": PrinterBedSpec("Creality K2 Pro", 300.0, 300.0, 300.0),
    "k2_plus": PrinterBedSpec("Creality K2 Plus", 350.0, 350.0, 350.0),
    "k3": PrinterBedSpec("Creality K3", 260.0, 260.0, 260.0),
    "creality_hi": PrinterBedSpec("Creality Hi", 260.0, 260.0, 300.0),
    "sparkx_i7": PrinterBedSpec("Creality SparkX i7", 260.0, 260.0, 255.0),
    # Creality Ender Series
    "ender3": PrinterBedSpec("Creality Ender-3", 220.0, 220.0, 250.0),
    "ender3_v2": PrinterBedSpec("Creality Ender-3 V2 / Neo", 220.0, 220.0, 250.0),
    "ender3_s1": PrinterBedSpec("Creality Ender-3 S1 / Pro", 220.0, 220.0, 270.0),
    "ender3_s1_plus": PrinterBedSpec("Creality Ender-3 S1 Plus", 300.0, 300.0, 300.0),
    "ender3_v3": PrinterBedSpec("Creality Ender-3 V3 / KE / SE", 220.0, 220.0, 250.0),
    "ender3_v3_plus": PrinterBedSpec("Creality Ender-3 V3 Plus", 300.0, 300.0, 330.0),
    "ender3_max": PrinterBedSpec("Creality Ender-3 Max / Neo", 300.0, 300.0, 320.0),
    "ender5": PrinterBedSpec("Creality Ender-5 / Pro / S1", 220.0, 220.0, 280.0),
    "ender5_plus": PrinterBedSpec("Creality Ender-5 Plus", 350.0, 350.0, 400.0),
    "ender5_max": PrinterBedSpec("Creality Ender-5 Max", 400.0, 400.0, 400.0),
    # Creality CR Series
    "cr10_se": PrinterBedSpec("Creality CR-10 SE", 220.0, 220.0, 265.0),
    "cr10": PrinterBedSpec("Creality CR-10 / Smart Pro", 300.0, 300.0, 400.0),
    "cr10_max": PrinterBedSpec("Creality CR-10 Max", 450.0, 450.0, 470.0),
    "cr_m4": PrinterBedSpec("Creality CR-M4", 450.0, 450.0, 470.0),
    # Bambu Lab
    "bambu": PrinterBedSpec("Bambu Lab X1/P1/A1", 256.0, 256.0, 256.0),
    "bambu_a1_mini": PrinterBedSpec("Bambu Lab A1 Mini", 180.0, 180.0, 180.0),
    "bambu_h2d": PrinterBedSpec("Bambu Lab H2D", 350.0, 320.0, 325.0),
    # Prusa Research
    "prusa": PrinterBedSpec("Prusa MK3/MK4", 250.0, 210.0, 220.0),
    "prusa_core_one": PrinterBedSpec("Prusa CORE One", 250.0, 220.0, 270.0),
    "prusa_mini": PrinterBedSpec("Prusa Mini", 180.0, 180.0, 180.0),
    "prusa_xl": PrinterBedSpec("Prusa XL", 360.0, 360.0, 360.0),
    # Voron Design
    "voron350": PrinterBedSpec("Voron 2.4 (350)", 350.0, 350.0, 350.0),
    "voron300": PrinterBedSpec("Voron 2.4 / Trident (300)", 300.0, 300.0, 300.0),
    "voron250": PrinterBedSpec("Voron 2.4 / Trident (250)", 250.0, 250.0, 250.0),
    "voron0": PrinterBedSpec("Voron 0.2 (120)", 120.0, 120.0, 120.0),
    # Elegoo
    "elegoo_centauri_carbon": PrinterBedSpec("Elegoo Centauri Carbon", 256.0, 256.0, 256.0),
    "elegoo_neptune4": PrinterBedSpec("Elegoo Neptune 4 / Pro", 225.0, 225.0, 265.0),
    "elegoo_neptune4_plus": PrinterBedSpec("Elegoo Neptune 4 Plus", 320.0, 320.0, 385.0),
    "elegoo_neptune4_max": PrinterBedSpec("Elegoo Neptune 4 Max", 420.0, 420.0, 480.0),
    # Anycubic, Qidi, Sovol, Flashforge, RatRig
    "anycubic_kobra3": PrinterBedSpec("Anycubic Kobra 3", 250.0, 250.0, 260.0),
    "anycubic_kobra_max": PrinterBedSpec("Anycubic Kobra 2 / 3 Max", 420.0, 420.0, 500.0),
    "qidi_plus4": PrinterBedSpec("Qidi Plus 4", 305.0, 305.0, 280.0),
    "sovol_sv08": PrinterBedSpec("Sovol SV08", 350.0, 350.0, 345.0),
    "flashforge_ad5m": PrinterBedSpec("Flashforge Adventurer 5M", 220.0, 220.0, 220.0),
    "ratrig_vcore400": PrinterBedSpec("RatRig V-Core (400)", 400.0, 400.0, 400.0),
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
    non_manifold_edges_count: int = 0
    component_count: int = 1
    warnings: List[str] = field(default_factory=list)
    defect_details: Optional[Dict[str, Any]] = None

    @property
    def floating_objects_count(self) -> int:
        return max(0, int(self.component_count) - 1)

    @property
    def is_printable(self) -> bool:
        return self.is_watertight and self.is_manifold and self.fits_bed

    def summary_text(self) -> str:
        status = "PASSED" if self.is_printable else "WARNINGS FOUND"
        lines = [
            f"=== 3D Printability Diagnostics: {self.part_name} [{status}] ===",
            f"  * Watertight: {self.is_watertight} (Euler: {self.euler_number})",
            f"  * Manifold: {self.is_manifold} (Non-manifold edges: {self.non_manifold_edges_count})",
            f"  * Connected Shells: {self.component_count} (Floating objects: {self.floating_objects_count})",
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
        if self.defect_details:
            for key, label in (("open_boundary_edges", "Open Boundary Edges"), ("non_manifold_edges", "Non-Manifold Edges")):
                info = self.defect_details.get(key)
                if info and info.get("count", 0) > 0:
                    b_min, b_max = info["bounds"]["min"], info["bounds"]["max"]
                    c = info["centroid"]
                    lines.append(
                        f"  {label}: {info['count']} | Centroid: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) | "
                        f"Bounds: [{b_min[0]:.2f}, {b_min[1]:.2f}, {b_min[2]:.2f}] to [{b_max[0]:.2f}, {b_max[1]:.2f}, {b_max[2]:.2f}]"
                    )
                    for pt in info.get("sample_midpoints", [])[:5]:
                        lines.append(f"    - Sample edge midpoint: ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})")
            shells = self.defect_details.get("shells") or []
            if len(shells) > 1:
                lines.append(f"  Shell Breakdown ({len(shells)} shown):")
                for sh in shells:
                    b_min, b_max = sh["bounds"]["min"], sh["bounds"]["max"]
                    lines.append(
                        f"    - Shell #{sh['index']}: {sh['triangles']} tris | Watertight: {sh['is_watertight']} | "
                        f"Vol: {sh['volume_mm3']:.2f} mm³ | Bounds: [{b_min[0]:.2f}, {b_min[1]:.2f}, {b_min[2]:.2f}] to [{b_max[0]:.2f}, {b_max[1]:.2f}, {b_max[2]:.2f}]"
                    )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        d = {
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
            "non_manifold_edges_count": self.non_manifold_edges_count,
            "component_count": self.component_count,
            "floating_objects_count": self.floating_objects_count,
            "warnings": self.warnings,
        }
        if self.defect_details is not None:
            d["defect_details"] = self.defect_details
        return d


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
    detailed: bool = False,
    max_defect_samples: int = 10,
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
            non_manifold_edges_count=0,
            component_count=0,
            warnings=["Mesh has 0 vertices or faces."],
        )

    # 1. Watertight, Manifold & Floating Objects check
    # Weld identical coordinates (matching STL export behavior) to catch pinched non-manifold edges
    tm_welded = trimesh.Trimesh(vertices=tm.vertices, faces=tm.faces, process=True)
    if len(tm_welded.edges_sorted) > 0:
        unique_edges, edge_counts = np.unique(tm_welded.edges_sorted, axis=0, return_counts=True)
        non_manifold_edges_count = int(np.sum(edge_counts > 2))
        has_open_edges = bool(np.any(edge_counts < 2))
    else:
        unique_edges = np.zeros((0, 2), dtype=np.int64)
        edge_counts = np.zeros((0,), dtype=np.int64)
        non_manifold_edges_count = 0
        has_open_edges = True

    is_watertight = bool(tm.is_watertight and tm_welded.is_watertight and not has_open_edges and non_manifold_edges_count == 0)
    is_manifold = bool(tm.is_winding_consistent and len(tm.edges_face) > 0 and non_manifold_edges_count == 0)
    euler_num = int(tm.euler_number)

    components: List[trimesh.Trimesh] = []
    try:
        components = list(tm_welded.split(only_watertight=False))
        component_count = len(components) if len(components) > 0 else 1
    except Exception:
        component_count = 1
    floating_count = max(0, component_count - 1)

    defect_details: Optional[Dict[str, Any]] = None
    if detailed:
        def _summarize_edge_group(edge_mask: np.ndarray) -> Dict[str, Any]:
            cnt = int(np.sum(edge_mask))
            if cnt == 0 or len(unique_edges) == 0:
                return {"count": 0, "bounds": None, "centroid": None, "sample_midpoints": []}
            sel = unique_edges[edge_mask]
            mids = 0.5 * (tm_welded.vertices[sel[:, 0]] + tm_welded.vertices[sel[:, 1]])
            b_min = np.min(mids, axis=0)
            b_max = np.max(mids, axis=0)
            cent = np.mean(mids, axis=0)
            step = max(1, cnt // max(1, int(max_defect_samples)))
            samples = mids[::step][:max_defect_samples]
            return {
                "count": cnt,
                "bounds": {
                    "min": [round(float(v), 3) for v in b_min],
                    "max": [round(float(v), 3) for v in b_max],
                },
                "centroid": [round(float(v), 3) for v in cent],
                "sample_midpoints": [[round(float(v), 3) for v in pt] for pt in samples],
            }

        shells_info: List[Dict[str, Any]] = []
        sorted_comps = sorted(components, key=lambda c: len(c.faces), reverse=True)
        for idx, comp in enumerate(sorted_comps[:15], start=1):
            cb = comp.bounds
            c_vol = float(comp.volume) if comp.is_watertight else 0.0
            shells_info.append({
                "index": idx,
                "vertices": int(len(comp.vertices)),
                "triangles": int(len(comp.faces)),
                "is_watertight": bool(comp.is_watertight),
                "volume_mm3": round(c_vol, 2),
                "bounds": {
                    "min": [round(float(v), 2) for v in cb[0]],
                    "max": [round(float(v), 2) for v in cb[1]],
                },
            })

        defect_details = {
            "open_boundary_edges": _summarize_edge_group(edge_counts == 1),
            "non_manifold_edges": _summarize_edge_group(edge_counts > 2),
            "shells": shells_info,
        }

    if not is_watertight:
        warnings.append("Mesh is NOT watertight (contains open boundary edges or holes).")
    if non_manifold_edges_count > 0:
        warnings.append(
            f"Mesh has {non_manifold_edges_count} non-manifold edge(s) (>2 faces sharing an edge)."
        )
    if floating_count > 0:
        warnings.append(
            f"Mesh has {floating_count} floating/disconnected object(s) ({component_count} separate shells)."
        )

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
        non_manifold_edges_count=non_manifold_edges_count,
        component_count=component_count,
        warnings=warnings,
        defect_details=defect_details,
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

