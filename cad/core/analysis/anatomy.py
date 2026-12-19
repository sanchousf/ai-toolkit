"""
Automated Mesh Anatomy Scanner & Numeric Rig Placement Validator.

Provides:
- ``scan_sections(mesh, axis="Z", num_slices=20)``: Sweeps cross-sections across a 3D mesh,
  tracking contour loop counts, area profiles, topological split/merge transitions (e.g., legs ->
  pelvis, torso -> arms, palm -> fingers), anatomical pinches (neck/waist/wrists), disconnected
  islands, and FBX material groups.
- ``verify_rig(mesh_or_group, bones=None)``: Quantitatively validates bone placement inside the
  mesh (via exact TriangleMeshSDF), bilateral ``_L``/``_R`` mirror symmetry, and skinning weight
  integrity (unweighted vertices, NaNs, cross-side leakage).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import trimesh

from ..geometry.bone import Bone
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.skinning import _classify_bone_side
from .slice import _extract_trimesh, _parse_normal, _plane_basis, _segments_to_polygons


def _axis_index(axis: str) -> int:
    key = str(axis or "Z").strip().upper().lstrip("+-")
    if key == "X":
        return 0
    if key == "Y":
        return 1
    if key == "Z":
        return 2
    raise ValueError(f"Unsupported scan axis {axis!r}. Expected 'X', 'Y', or 'Z'.")


def _collect_meshes_and_bones(
    root: Any,
    explicit_bones: Optional[Union[Bone, Sequence[Bone]]] = None,
) -> Tuple[List[MeshObject], List[Bone]]:
    """Walk a CAD hierarchy and separate geometric MeshObjects from Bone nodes."""
    meshes: List[MeshObject] = []
    found_bones: List[Bone] = []
    seen_bones: set = set()
    seen_meshes: set = set()

    def _walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, Bone):
            if id(node) not in seen_bones:
                seen_bones.add(id(node))
                found_bones.append(node)
            for child in getattr(node, "children", []):
                _walk(child)
            return
        if isinstance(node, ObjectGroup):
            for child in getattr(node, "children", []):
                _walk(child)
            return
        if isinstance(node, MeshObject):
            if id(node) not in seen_meshes and len(node.get_faces()) > 0:
                seen_meshes.add(id(node))
                meshes.append(node)

    _walk(root)

    if explicit_bones is not None:
        if isinstance(explicit_bones, Bone):
            bone_list = explicit_bones.get_all_bones()
        else:
            bone_list = list(explicit_bones)
    else:
        bone_list = found_bones

    return meshes, bone_list


def _pair_lateral_key(bone_name: str) -> Optional[Tuple[str, str]]:
    """Normalize a lateral bone name into (canonical_base, 'L'|'R'), or None for midline bones."""
    name = str(bone_name or "").strip()
    patterns = [
        (r"^(.*?)([_\.\-\s])L$", "L"),
        (r"^(.*?)([_\.\-\s])R$", "R"),
        (r"^(.*?)([_\.\-\s])Left$", "L"),
        (r"^(.*?)([_\.\-\s])Right$", "R"),
        (r"^Left([_\.\-\s])(.*)$", "L"),
        (r"^Right([_\.\-\s])(.*)$", "R"),
    ]
    for pat, side in patterns:
        m = re.match(pat, name, re.IGNORECASE)
        if m:
            if pat.startswith("^Left") or pat.startswith("^Right"):
                base = m.group(2).lower()
            else:
                base = m.group(1).lower()
            return base, side
    return None


@dataclass
class AnatomyScanReport:
    """Structured multi-slice cross-section & structural report for a 3D mesh."""

    axis: str
    bounds_min_mm: List[float]
    bounds_max_mm: List[float]
    extents_mm: List[float]
    symmetry_x_mm: float
    slice_count: int
    slices: List[Dict[str, Any]] = field(default_factory=list)
    transitions: List[Dict[str, Any]] = field(default_factory=list)
    area_minima: List[Dict[str, Any]] = field(default_factory=list)
    islands: List[Dict[str, Any]] = field(default_factory=list)
    materials: List[Dict[str, Any]] = field(default_factory=list)
    normal: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis,
            "normal": list(self.normal),
            "bounds_min_mm": list(self.bounds_min_mm),
            "bounds_max_mm": list(self.bounds_max_mm),
            "extents_mm": list(self.extents_mm),
            "symmetry_x_mm": self.symmetry_x_mm,
            "slice_count": self.slice_count,
            "slices": list(self.slices),
            "transitions": list(self.transitions),
            "area_minima": list(self.area_minima),
            "islands": list(self.islands),
            "materials": list(self.materials),
        }

    def summary_text(self) -> str:
        lines = [
            f"=== Mesh Cross-Section Scan (Axis: {self.axis}, {self.slice_count} slices) ===",
            f"  * Bounds (mm)    : {self.bounds_min_mm} .. {self.bounds_max_mm}",
            f"  * Extents (mm)   : {self.extents_mm} | Est. Symmetry X: {self.symmetry_x_mm:.2f} mm",
            f"  * Islands        : {len(self.islands)} | Material Groups: {len(self.materials)}",
        ]
        if self.transitions:
            lines.append("  * Loop Transitions:")
            for tr in self.transitions:
                lines.append(
                    f"      {self.axis}={tr['from_coord_mm']:.1f}->{tr['to_coord_mm']:.1f} mm: "
                    f"{tr['from_loops']} -> {tr['to_loops']} loops"
                )
        if self.area_minima:
            lines.append("  * Cross-Section Pinches (Local Area Minima):")
            for m in self.area_minima:
                lines.append(
                    f"      {self.axis}={m['coord_mm']:.1f} mm: area={m['total_area_mm2']:.1f} mm², "
                    f"loops={m['loop_count']}"
                )
        return "\n".join(lines)


def scan_sections(
    mesh: Union[MeshObject, trimesh.Trimesh],
    axis: Union[str, Sequence[float], np.ndarray] = "Z",
    num_slices: int = 20,
    min_coord: Optional[float] = None,
    max_coord: Optional[float] = None,
    max_islands: int = 20,
    origin: Optional[Sequence[float]] = None,
    radius_mm: Optional[float] = None,
) -> AnatomyScanReport:
    """
    Sweep ``num_slices`` planar cross-sections across ``mesh`` along ``axis`` — either a
    cardinal axis ('X', 'Y', 'Z') or any arbitrary 3D direction vector (e.g. ``[0.7, 0.0, -0.7]``
    or ``"0.7,0,-0.7"``) for oblique/diagonal limbs and angled fingers.

    When ``origin`` and ``radius_mm`` are supplied, loops whose 3D centroid lies farther than
    ``radius_mm`` from the ray ``origin + t * normal`` are filtered out to isolate a single limb.
    """
    n_vec = _parse_normal(axis)
    # Canonical axis label for cardinal directions, formatted vector for oblique axes
    axis_label: str
    if isinstance(axis, str) and axis.strip().upper().lstrip("+-") in ("X", "Y", "Z"):
        axis_label = axis.strip().upper().lstrip("+-")
    elif np.allclose(np.abs(n_vec), [1.0, 0.0, 0.0], atol=1e-6):
        axis_label = "X"
    elif np.allclose(np.abs(n_vec), [0.0, 1.0, 0.0], atol=1e-6):
        axis_label = "Y"
    elif np.allclose(np.abs(n_vec), [0.0, 0.0, 1.0], atol=1e-6):
        axis_label = "Z"
    else:
        axis_label = f"[{n_vec[0]:.3f},{n_vec[1]:.3f},{n_vec[2]:.3f}]"

    normal_list = [round(float(x), 6) for x in n_vec]
    u, v = _plane_basis(n_vec)

    tm = _extract_trimesh(mesh)
    if len(tm.vertices) == 0 or len(tm.faces) == 0:
        return AnatomyScanReport(
            axis=axis_label,
            normal=normal_list,
            bounds_min_mm=[0.0, 0.0, 0.0],
            bounds_max_mm=[0.0, 0.0, 0.0],
            extents_mm=[0.0, 0.0, 0.0],
            symmetry_x_mm=0.0,
            slice_count=0,
        )

    bmin = tm.bounds[0].astype(np.float64)
    bmax = tm.bounds[1].astype(np.float64)
    ext = bmax - bmin
    center = 0.5 * (bmin + bmax)
    sym_x = round(float(center[0]), 4)

    ref_origin = np.asarray(origin, dtype=np.float64).reshape(3) if origin is not None else None
    filt_radius = float(radius_mm) if (radius_mm is not None and float(radius_mm) > 0.0) else None

    verts_f64 = np.asarray(tm.vertices, dtype=np.float64)
    if ref_origin is not None:
        proj = (verts_f64 - ref_origin[None, :]) @ n_vec
    else:
        proj = verts_f64 @ n_vec

    proj_min = float(np.min(proj))
    proj_max = float(np.max(proj))
    span = max(1e-6, proj_max - proj_min)
    lo = float(min_coord) if min_coord is not None else (proj_min + span * 0.01)
    hi = float(max_coord) if max_coord is not None else (proj_max - span * 0.01)
    n_slices = max(2, int(num_slices))
    coords = np.linspace(lo, hi, n_slices)

    # Base point on the zero-plane perpendicular to n_vec
    base_perp = ref_origin if ref_origin is not None else (center - float(np.dot(center, n_vec)) * n_vec)

    slices_out: List[Dict[str, Any]] = []
    for coord in coords:
        plane_origin = base_perp + float(coord) * n_vec
        segs_3d = trimesh.intersections.mesh_plane(tm, plane_normal=n_vec, plane_origin=plane_origin)
        loops_out: List[Dict[str, Any]] = []
        total_area = 0.0

        if segs_3d is not None and len(segs_3d) > 0:
            rel = segs_3d - plane_origin[None, None, :]
            segs_2d = np.stack([rel @ u, rel @ v], axis=-1)
            polys = _segments_to_polygons(segs_2d)
            for poly in polys:
                c2d = poly.centroid
                if not poly.covers(c2d):
                    c2d = poly.representative_point()
                c3d = plane_origin + float(c2d.x) * u + float(c2d.y) * v

                # Optional cylindrical limb isolation around origin + t * n_vec
                if ref_origin is not None and filt_radius is not None:
                    radial_dist = float(np.linalg.norm(c3d - plane_origin))
                    if radial_dist > filt_radius:
                        continue

                coords_2d = np.asarray(poly.exterior.coords, dtype=np.float64)
                coords_3d = plane_origin[None, :] + coords_2d[:, 0:1] * u[None, :] + coords_2d[:, 1:2] * v[None, :]
                lmin = coords_3d.min(axis=0)
                lmax = coords_3d.max(axis=0)
                area = float(poly.area)
                total_area += area
                loops_out.append({
                    "centroid": [round(float(x), 3) for x in c3d],
                    "area_mm2": round(area, 3),
                    "radius_mm": round(math.sqrt(max(0.0, area) / math.pi), 3),
                    "bounds_min_mm": [round(float(x), 3) for x in lmin],
                    "bounds_max_mm": [round(float(x), 3) for x in lmax],
                })
            # Sort loops deterministically by X then Y centroid
            loops_out.sort(key=lambda item: (item["centroid"][0], item["centroid"][1]))

        slices_out.append({
            "coord_mm": round(float(coord), 3),
            "loop_count": len(loops_out),
            "total_area_mm2": round(total_area, 3),
            "loops": loops_out,
        })

    # Detect loop-count transitions (splits & merges)
    transitions: List[Dict[str, Any]] = []
    for i in range(1, len(slices_out)):
        prev_s = slices_out[i - 1]
        curr_s = slices_out[i]
        if prev_s["loop_count"] != curr_s["loop_count"] and (prev_s["loop_count"] > 0 or curr_s["loop_count"] > 0):
            transitions.append({
                "from_coord_mm": prev_s["coord_mm"],
                "to_coord_mm": curr_s["coord_mm"],
                "midpoint_coord_mm": round(0.5 * (prev_s["coord_mm"] + curr_s["coord_mm"]), 3),
                "from_loops": prev_s["loop_count"],
                "to_loops": curr_s["loop_count"],
            })

    # Detect local cross-section area minima (pinches such as neck, waist, wrist, ankle),
    # including flat-bottomed valleys (e.g. uniform-radius cylindrical necks or wrists).
    area_minima: List[Dict[str, Any]] = []
    areas = [float(s["total_area_mm2"]) for s in slices_out]
    n_s = len(areas)
    i = 1
    while i < n_s - 1:
        a_curr = areas[i]
        if a_curr <= 0.0:
            i += 1
            continue
        # Advance across flat plateau of equal area (within 0.5% tolerance)
        j = i
        tol_a = max(1e-3, a_curr * 0.005)
        while j + 1 < n_s - 1 and abs(areas[j + 1] - a_curr) <= tol_a:
            j += 1
        a_left = areas[i - 1]
        a_right = areas[j + 1]
        if a_left > a_curr + tol_a and a_right > a_curr + tol_a:
            mid_idx = (i + j) // 2
            area_minima.append({
                "coord_mm": slices_out[mid_idx]["coord_mm"],
                "total_area_mm2": slices_out[mid_idx]["total_area_mm2"],
                "loop_count": slices_out[mid_idx]["loop_count"],
                "loops": slices_out[mid_idx]["loops"],
            })
        i = j + 1

    # Collect disconnected islands & material groups from MeshObject hierarchy
    islands_out: List[Dict[str, Any]] = []
    materials_out: List[Dict[str, Any]] = []
    if isinstance(mesh, MeshObject):
        meshes, _ = _collect_meshes_and_bones(mesh)
        for m in meshes:
            for isl in m.get_islands_info()[:max_islands]:
                entry = dict(isl)
                entry["mesh_name"] = m.name
                islands_out.append(entry)
            m_verts = m.get_vertices()
            for mat_name, minfo in getattr(m, "material_groups", {}).items():
                v_idx = np.asarray(minfo.get("vertex_indices", ()), dtype=np.int64)
                valid_v = v_idx[(v_idx >= 0) & (v_idx < len(m_verts))]
                if len(valid_v) > 0:
                    pts = m_verts[valid_v]
                    mmin = pts.min(axis=0).round(3).tolist()
                    mmax = pts.max(axis=0).round(3).tolist()
                    mctr = pts.mean(axis=0).round(3).tolist()
                else:
                    mmin = mmax = mctr = [0.0, 0.0, 0.0]
                materials_out.append({
                    "mesh_name": m.name,
                    "name": mat_name,
                    "face_count": int(minfo.get("face_count", 0)),
                    "vertex_count": int(minfo.get("vertex_count", 0)),
                    "bounds_min_mm": mmin,
                    "bounds_max_mm": mmax,
                    "center_mm": mctr,
                })
        islands_out.sort(key=lambda x: x["face_count"], reverse=True)
        islands_out = islands_out[:max_islands]

    return AnatomyScanReport(
        axis=axis_label,
        normal=normal_list,
        bounds_min_mm=[round(float(x), 3) for x in bmin],
        bounds_max_mm=[round(float(x), 3) for x in bmax],
        extents_mm=[round(float(x), 3) for x in ext],
        symmetry_x_mm=sym_x,
        slice_count=len(slices_out),
        slices=slices_out,
        transitions=transitions,
        area_minima=area_minima,
        islands=islands_out,
        materials=materials_out,
    )


@dataclass
class RigVerificationReport:
    """Quantitative placement, symmetry, and skinning-weight validation report for a rigged model."""

    passed: bool
    bone_count: int
    mesh_count: int
    is_mesh_watertight: bool
    bones: List[Dict[str, Any]] = field(default_factory=list)
    outside_bones: List[str] = field(default_factory=list)
    symmetry_pairs: List[Dict[str, Any]] = field(default_factory=list)
    symmetry_warnings: List[str] = field(default_factory=list)
    hinge_checks: List[Dict[str, Any]] = field(default_factory=list)
    hinge_warnings: List[str] = field(default_factory=list)
    skinning_checks: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "bone_count": self.bone_count,
            "mesh_count": self.mesh_count,
            "is_mesh_watertight": self.is_mesh_watertight,
            "bones": list(self.bones),
            "outside_bones": list(self.outside_bones),
            "symmetry_pairs": list(self.symmetry_pairs),
            "symmetry_warnings": list(self.symmetry_warnings),
            "hinge_checks": list(self.hinge_checks),
            "hinge_warnings": list(self.hinge_warnings),
            "skinning_checks": list(self.skinning_checks),
            "warnings": list(self.warnings),
        }

    def summary_text(self) -> str:
        status = "PASSED" if self.passed else "WARNINGS FOUND"
        lines = [
            f"=== Rig Placement Verification [{status}] ===",
            f"  * Bones Checked   : {self.bone_count} | Meshes: {self.mesh_count} (watertight={self.is_mesh_watertight})",
            f"  * Outside Bones   : {len(self.outside_bones)}"
            + (f" ({', '.join(self.outside_bones)})" if self.outside_bones else ""),
            f"  * Symmetry Pairs  : {len(self.symmetry_pairs)} | Symmetry Warnings: {len(self.symmetry_warnings)}",
            f"  * Hinge Checks    : {len(self.hinge_checks)} | Hinge Warnings: {len(self.hinge_warnings)}",
        ]
        for sc in self.skinning_checks:
            lines.append(
                f"  * Skinning [{sc['mesh']}]: verts={sc['vertex_count']}, bones={sc['bone_count']}, "
                f"unweighted={sc['unweighted_vertices']}, max_infl={sc['max_influences']}, "
                f"cross_side_leaks={sc['cross_side_leak_vertices']}"
            )
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ! {w}")
        return "\n".join(lines)


def verify_rig(
    mesh_or_group: Any,
    bones: Optional[Union[Bone, Sequence[Bone]]] = None,
    *,
    symmetry_axis: int = 0,
    symmetry_center: Optional[float] = None,
    symmetry_tolerance_mm: float = 2.0,
    surface_tolerance_mm: float = 0.25,
    max_chain_twist_deg: float = 35.0,
    finger_hinge_tolerance_deg: float = 25.0,
) -> RigVerificationReport:
    """
    Validate skeletal bone placement, bilateral symmetry, and skinning weights on a rigged model.

    Accepts either a combined ``ObjectGroup`` containing both meshes and ``Bone``s, or a
    ``MeshObject`` alongside an explicit root ``Bone`` or ``Sequence[Bone]``.
    """
    meshes, bone_list = _collect_meshes_and_bones(mesh_or_group, explicit_bones=bones)
    warnings: List[str] = []

    if not bone_list:
        return RigVerificationReport(
            passed=False,
            bone_count=0,
            mesh_count=len(meshes),
            is_mesh_watertight=False,
            warnings=["No Bone objects found in target scene or argument."],
        )

    # Combine geometry for SDF interior checks
    sdf_eval = None
    is_watertight = False
    mesh_bmin: Optional[np.ndarray] = None
    mesh_bmax: Optional[np.ndarray] = None

    if meshes:
        v_list = []
        f_list = []
        v_offset = 0
        for m in meshes:
            mv = m.get_vertices()
            mf = m.get_faces()
            if len(mv) > 0 and len(mf) > 0:
                v_list.append(mv)
                f_list.append(mf + v_offset)
                v_offset += len(mv)
        if v_list:
            all_v = np.vstack(v_list).astype(np.float32)
            all_f = np.vstack(f_list).astype(np.int32)
            mesh_bmin = all_v.min(axis=0).astype(np.float64)
            mesh_bmax = all_v.max(axis=0).astype(np.float64)
            from ..sdf.mesh_sdf import TriangleMeshSDF

            sdf_eval = TriangleMeshSDF(all_v, all_f)
            is_watertight = bool(sdf_eval.is_watertight)
    else:
        warnings.append("No geometric meshes found; skipped interior SDF containment checks.")

    # 1. Per-bone interior & clearance diagnostics
    bones_out: List[Dict[str, Any]] = []
    outside_bones: List[str] = []
    tol = float(max(0.0, surface_tolerance_mm))

    for bone in bone_list:
        head = np.asarray(bone.world_head, dtype=np.float64)
        tail = np.asarray(bone.world_tail, dtype=np.float64)
        mid = 0.5 * (head + tail)
        length = float(np.linalg.norm(tail - head))

        head_sd = mid_sd = tail_sd = None
        head_in = mid_in = tail_in = None
        bone_outside = False

        if sdf_eval is not None:
            pts = np.vstack([head, mid, tail]).astype(np.float32)
            sds = np.asarray(sdf_eval(pts), dtype=np.float64).reshape(-1)
            head_sd, mid_sd, tail_sd = round(float(sds[0]), 4), round(float(sds[1]), 4), round(float(sds[2]), 4)
            if is_watertight:
                head_in = bool(sds[0] <= tol)
                mid_in = bool(sds[1] <= tol)
                tail_in = bool(sds[2] <= tol)
                bone_outside = not (head_in and mid_in and tail_in)
            elif mesh_bmin is not None and mesh_bmax is not None:
                head_in = bool(np.all((head >= mesh_bmin - tol) & (head <= mesh_bmax + tol)))
                mid_in = bool(np.all((mid >= mesh_bmin - tol) & (mid <= mesh_bmax + tol)))
                tail_in = bool(np.all((tail >= mesh_bmin - tol) & (tail <= mesh_bmax + tol)))
                bone_outside = not (head_in and mid_in and tail_in)

        if bone_outside:
            outside_bones.append(bone.name)
            warnings.append(
                f"Bone '{bone.name}' extends outside mesh "
                f"(sd head={head_sd}, mid={mid_sd}, tail={tail_sd} mm)."
            )
        if length < 0.05:
            warnings.append(f"Bone '{bone.name}' has near-zero length ({length:.4f} mm).")

        bones_out.append({
            "name": bone.name,
            "parent": bone.parent_bone.name if bone.parent_bone is not None else None,
            "length_mm": round(length, 4),
            "head_mm": [round(float(x), 4) for x in head],
            "tail_mm": [round(float(x), 4) for x in tail],
            "head_sd_mm": head_sd,
            "mid_sd_mm": mid_sd,
            "tail_sd_mm": tail_sd,
            "head_inside": head_in,
            "mid_inside": mid_in,
            "tail_inside": tail_in,
            "is_inside": (not bone_outside) if sdf_eval is not None else None,
        })

    # 2. Bilateral symmetry validation (_L vs _R)
    ax = int(symmetry_axis)
    if symmetry_center is None:
        midline_coords = [
            float(0.5 * (b.world_head[ax] + b.world_tail[ax]))
            for b in bone_list
            if _pair_lateral_key(b.name) is None
        ]
        if midline_coords:
            sym_c = float(np.median(midline_coords))
        elif mesh_bmin is not None and mesh_bmax is not None:
            sym_c = 0.5 * float(mesh_bmin[ax] + mesh_bmax[ax])
        else:
            sym_c = 0.0
    else:
        sym_c = float(symmetry_center)

    lateral_map: Dict[str, Dict[str, Bone]] = {}
    for b in bone_list:
        parsed = _pair_lateral_key(b.name)
        if parsed is not None:
            base, side = parsed
            lateral_map.setdefault(base, {})[side] = b

    symmetry_pairs: List[Dict[str, Any]] = []
    symmetry_warnings: List[str] = []
    sym_tol = float(max(0.0, symmetry_tolerance_mm))

    for base, sides in sorted(lateral_map.items()):
        if "L" not in sides or "R" not in sides:
            present_side = "L" if "L" in sides else "R"
            missing_side = "R" if present_side == "L" else "L"
            msg = f"Unpaired lateral bone '{sides[present_side].name}' (missing '{missing_side}' counterpart)."
            symmetry_warnings.append(msg)
            warnings.append(msg)
            continue

        b_l, b_r = sides["L"], sides["R"]
        h_l = np.asarray(b_l.world_head, dtype=np.float64)
        t_l = np.asarray(b_l.world_tail, dtype=np.float64)
        h_r = np.asarray(b_r.world_head, dtype=np.float64)
        t_r = np.asarray(b_r.world_tail, dtype=np.float64)

        h_l_mir = h_l.copy()
        t_l_mir = t_l.copy()
        h_l_mir[ax] = 2.0 * sym_c - h_l_mir[ax]
        t_l_mir[ax] = 2.0 * sym_c - t_l_mir[ax]

        h_err = float(np.linalg.norm(h_l_mir - h_r))
        t_err = float(np.linalg.norm(t_l_mir - t_r))
        is_sym = (h_err <= sym_tol) and (t_err <= sym_tol)
        if not is_sym:
            msg = (
                f"Symmetry drift between '{b_l.name}' and '{b_r.name}': "
                f"head={h_err:.2f} mm, tail={t_err:.2f} mm (tol={sym_tol:.2f} mm)."
            )
            symmetry_warnings.append(msg)
            warnings.append(msg)

        symmetry_pairs.append({
            "left": b_l.name,
            "right": b_r.name,
            "head_error_mm": round(h_err, 4),
            "tail_error_mm": round(t_err, 4),
            "symmetric": is_sym,
        })

    # 3. Skinning weight diagnostics on bound meshes
    skinning_checks: List[Dict[str, Any]] = []
    for m in meshes:
        binding = getattr(m, "skin_binding", None)
        if binding is None or getattr(binding, "weights", None) is None:
            continue
        W = np.asarray(binding.weights, dtype=np.float64)
        n_v, n_b = W.shape
        has_nan = bool(np.any(~np.isfinite(W)))
        row_sums = np.sum(np.where(np.isfinite(W), W, 0.0), axis=1)
        unweighted = int(np.sum((row_sums < 0.99) | (row_sums > 1.01)))
        max_infl = int(np.max(np.sum(W > 1e-5, axis=1))) if n_v > 0 else 0
        unused_bones = [
            binding.bones[j].name for j in range(n_b) if float(np.max(W[:, j])) <= 1e-6
        ]

        # Cross-side leakage check: vertices clearly on one side with > 0.05 weight on opposite-side bone
        verts = np.asarray(m.get_vertices(), dtype=np.float64)
        leak_mask = np.zeros(n_v, dtype=bool)
        if len(verts) == n_v:
            v_rel = verts[:, ax] - sym_c
            for j, b in enumerate(binding.bones):
                side = _classify_bone_side(b.name)
                if side is None:
                    continue
                b_rel = float(0.5 * (b.world_head[ax] + b.world_tail[ax])) - sym_c
                if abs(b_rel) <= 1e-3:
                    continue
                if b_rel > 0.0:
                    opposite = v_rel < -max(1.0, sym_tol)
                else:
                    opposite = v_rel > max(1.0, sym_tol)
                leak_mask |= opposite & (W[:, j] > 0.05)

        leak_count = int(np.sum(leak_mask))
        if has_nan:
            warnings.append(f"Mesh '{m.name}' skin weights contain NaN/Inf values.")
        if unweighted > 0:
            warnings.append(f"Mesh '{m.name}' has {unweighted} vertices with non-unit weight sum.")
        if leak_count > 0:
            warnings.append(f"Mesh '{m.name}' has {leak_count} vertices with cross-side weight leakage (>0.05).")

        skinning_checks.append({
            "mesh": m.name,
            "vertex_count": n_v,
            "bone_count": n_b,
            "has_nan": has_nan,
            "unweighted_vertices": unweighted,
            "max_influences": max_infl,
            "unused_bones": unused_bones,
            "cross_side_leak_vertices": leak_count,
        })

    # 4. Hinge orientation, chain twist continuity, and finger palm-plane checks
    hinge_checks: List[Dict[str, Any]] = []
    hinge_warnings: List[str] = []
    bone_id_set = {id(b) for b in bone_list}
    chain_twist_lim = float(max(1.0, max_chain_twist_deg))
    finger_hinge_lim = float(max(1.0, finger_hinge_tolerance_deg))

    # 4a. Serial chain axial twist jumps (e.g. Index_01 -> Index_02 -> Index_03, UpperArm -> Forearm)
    for parent in bone_list:
        cbs = [c for c in parent.child_bones if id(c) in bone_id_set]
        if len(cbs) != 1:
            continue
        child = cbs[0]
        R_p = np.asarray(parent.world_rotation_matrix, dtype=np.float64)
        R_c = np.asarray(child.world_rotation_matrix, dtype=np.float64)
        x_p = R_p[:, 0]
        x_c = R_c[:, 0]
        z_c = R_c[:, 2]

        x_exp = x_p - float(np.dot(x_p, z_c)) * z_c
        x_exp_norm = float(np.linalg.norm(x_exp))
        if x_exp_norm <= 0.25:
            continue
        x_exp = x_exp / x_exp_norm
        twist_deg = math.degrees(math.acos(float(np.clip(np.dot(x_c, x_exp), -1.0, 1.0))))
        ok_twist = twist_deg <= chain_twist_lim
        hinge_checks.append({
            "type": "chain_twist",
            "parent": parent.name,
            "bone": child.name,
            "twist_jump_deg": round(twist_deg, 2),
            "aligned": ok_twist,
        })
        if not ok_twist:
            msg = (
                f"Chain hinge twist jump between '{parent.name}' and '{child.name}': "
                f"{twist_deg:.1f} deg (max {chain_twist_lim:.1f} deg). "
                f"Use Bone.orient_chain_hinges(...) to align hinge axes."
            )
            hinge_warnings.append(msg)
            warnings.append(msg)

    # 4b. Hand / finger palm-plane hinge alignment (catches diagonally twisted A-pose digit hinges)
    digit_keywords = ("index", "middle", "ring", "pinky", "little", "finger")
    hand_keywords = ("hand", "palm", "wrist")
    for hand in bone_list:
        cbs = [c for c in hand.child_bones if id(c) in bone_id_set]
        if len(cbs) < 2:
            continue
        is_hand_named = any(kw in hand.name.lower() for kw in hand_keywords)
        finger_roots = []
        for cb in cbs:
            low = cb.name.lower()
            if "thumb" in low:
                continue
            if is_hand_named or any(kw in low for kw in digit_keywords):
                finger_roots.append(cb)
        if len(finger_roots) < 2:
            continue

        # Sort anatomically when named
        def _drank(b: Bone) -> Tuple[int, str]:
            low = b.name.lower()
            for idx, kw in enumerate(("index", "middle", "ring", "pinky", "little")):
                if kw in low:
                    return (idx, low)
            return (99, low)
        finger_roots.sort(key=_drank)

        knuckle_heads = np.array([b.world_head for b in finger_roots], dtype=np.float64)
        span_vec = knuckle_heads[-1] - knuckle_heads[0]
        if len(knuckle_heads) >= 3:
            centered = knuckle_heads - np.mean(knuckle_heads, axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            spread = vt[0]
            if float(np.dot(spread, span_vec)) < 0.0:
                spread = -spread
        else:
            spread = span_vec
        if float(np.linalg.norm(spread)) < 1e-5:
            continue
        spread = spread / float(np.linalg.norm(spread))

        ref_prox_x: Optional[np.ndarray] = None
        ref_prox_name: str = ""
        for froot in finger_roots:
            chain = [b for b in Bone._extract_serial_chain(froot) if id(b) in bone_id_set]
            for idx_in_chain, b in enumerate(chain):
                R_b = np.asarray(b.world_rotation_matrix, dtype=np.float64)
                x_b = R_b[:, 0]
                z_b = R_b[:, 2]
                x_ideal = spread - float(np.dot(spread, z_b)) * z_b
                if float(np.linalg.norm(x_ideal)) <= 0.2:
                    continue
                x_ideal = x_ideal / float(np.linalg.norm(x_ideal))
                diag_err_deg = math.degrees(math.acos(float(np.clip(abs(np.dot(x_b, x_ideal)), 0.0, 1.0))))
                ok_digit = diag_err_deg <= finger_hinge_lim
                hinge_checks.append({
                    "type": "digit_hinge",
                    "hand": hand.name,
                    "bone": b.name,
                    "diagonal_error_deg": round(diag_err_deg, 2),
                    "aligned": ok_digit,
                })
                if not ok_digit:
                    msg = (
                        f"Finger bone '{b.name}' hinge (+X) is twisted {diag_err_deg:.1f} deg off "
                        f"the '{hand.name}' palm knuckle plane (tol={finger_hinge_lim:.1f} deg). "
                        f"Call Bone.orient_hand_digits({hand.name}) or pass bend_axis."
                    )
                    hinge_warnings.append(msg)
                    warnings.append(msg)

                if idx_in_chain == 0:
                    if ref_prox_x is None:
                        ref_prox_x = x_b
                        ref_prox_name = b.name
                    elif float(np.dot(x_b, ref_prox_x)) < -0.25:
                        msg = (
                            f"Finger bone '{b.name}' hinge (+X) opposes sibling '{ref_prox_name}' "
                            f"(opposite curl signs on '{hand.name}'). Call Bone.orient_hand_digits({hand.name})."
                        )
                        hinge_warnings.append(msg)
                        warnings.append(msg)

    passed = (
        (len(outside_bones) == 0)
        and (len(symmetry_warnings) == 0)
        and (len(hinge_warnings) == 0)
        and (len(warnings) == 0)
    )
    return RigVerificationReport(
        passed=passed,
        bone_count=len(bone_list),
        mesh_count=len(meshes),
        is_mesh_watertight=is_watertight,
        bones=bones_out,
        outside_bones=outside_bones,
        symmetry_pairs=symmetry_pairs,
        symmetry_warnings=symmetry_warnings,
        hinge_checks=hinge_checks,
        hinge_warnings=hinge_warnings,
        skinning_checks=skinning_checks,
        warnings=warnings,
    )


@dataclass
class SkeletonGraphReport:
    """
    Pose-agnostic 1D curve-skeleton & anatomical feature graph extracted from an untagged 3D mesh
    using mesh-surface geodesic distances (Reeb graph + farthest-point extremities + limb curvature).
    """

    vertex_count: int
    welded_vertex_count: int
    island_count: int
    bounds_min_mm: List[float]
    bounds_max_mm: List[float]
    symmetry_x_mm: float
    root_position: List[float]
    max_geodesic_mm: float
    extremities: List[Dict[str, Any]] = field(default_factory=list)
    junctions: List[Dict[str, Any]] = field(default_factory=list)
    bend_joints: List[Dict[str, Any]] = field(default_factory=list)
    pinch_joints: List[Dict[str, Any]] = field(default_factory=list)
    chains: List[Dict[str, Any]] = field(default_factory=list)
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[List[int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vertex_count": self.vertex_count,
            "welded_vertex_count": self.welded_vertex_count,
            "island_count": self.island_count,
            "bounds_min_mm": list(self.bounds_min_mm),
            "bounds_max_mm": list(self.bounds_max_mm),
            "symmetry_x_mm": self.symmetry_x_mm,
            "root_position": list(self.root_position),
            "max_geodesic_mm": self.max_geodesic_mm,
            "extremities": list(self.extremities),
            "junctions": list(self.junctions),
            "bend_joints": list(self.bend_joints),
            "pinch_joints": list(self.pinch_joints),
            "chains": list(self.chains),
            "nodes": list(self.nodes),
            "edges": [list(e) for e in self.edges],
        }

    def summary_text(self) -> str:
        lines = [
            f"=== Geodesic Curve-Skeleton Graph ({len(self.nodes)} nodes, {len(self.edges)} edges) ===",
            f"  * Mesh           : {self.vertex_count} verts ({self.welded_vertex_count} welded, {self.island_count} islands)",
            f"  * Root Center    : {self.root_position} | Max Geodesic: {self.max_geodesic_mm:.1f} mm | Sym X: {self.symmetry_x_mm:.2f}",
            f"  * Extremities    : {len(self.extremities)} | Junctions: {len(self.junctions)} | Bends: {len(self.bend_joints)} | Pinches: {len(self.pinch_joints)}",
        ]
        if self.extremities:
            lines.append("  * Detected Extremities (Tips):")
            for ex in self.extremities:
                lines.append(
                    f"      [{ex['side']:>7}] pos={ex['position']}  geo={ex['geodesic_dist_mm']:.1f} mm"
                )
        if self.junctions:
            lines.append("  * Detected Branch Junctions:")
            for j in self.junctions:
                lines.append(
                    f"      [{j['side']:>7}] pos={j['position']}  deg={j['degree']}  r={j['radius_mm']:.1f} mm"
                )
        if self.bend_joints:
            lines.append("  * Detected Mid-Limb Bend Joints:")
            for b in self.bend_joints:
                lines.append(
                    f"      [{b['side']:>7}] pos={b['position']}  angle={b['bend_angle_deg']:.1f} deg  r={b['radius_mm']:.1f} mm"
                )
        if self.pinch_joints:
            lines.append("  * Detected Limb Pinches:")
            for p in self.pinch_joints:
                lines.append(
                    f"      [{p['side']:>7}] pos={p['position']}  r={p['radius_mm']:.1f} mm"
                )
        return "\n".join(lines)


def _classify_side_x(x: float, sym_x: float, tol: float) -> str:
    if x > sym_x + tol:
        return "L"
    if x < sym_x - tol:
        return "R"
    return "midline"


def extract_skeleton_graph(
    mesh: Union[MeshObject, trimesh.Trimesh],
    num_bands: int = 24,
    min_branch_ratio: float = 0.18,
    max_extremities: int = 12,
    bend_angle_deg: float = 18.0,
    weld_decimals: int = 3,
) -> SkeletonGraphReport:
    """
    Extract a pose-agnostic 1D curve-skeleton graph, anatomical extremities (tips),
    branch junctions (pelvis/chest/palm), mid-limb bend joints (elbows/knees), and
    radius pinches (neck/waist/wrists/ankles) directly from an untagged 3D mesh.

    Operates purely on mesh surface topology & geodesic distances (welding UV seams
    automatically), so it works regardless of pose (T-pose, A-pose, bent limbs, fingers).
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    tm = _extract_trimesh(mesh)
    raw_verts = np.asarray(tm.vertices, dtype=np.float64)
    raw_faces = np.asarray(tm.faces, dtype=np.int32)
    if len(raw_verts) == 0 or len(raw_faces) == 0:
        return SkeletonGraphReport(
            vertex_count=0,
            welded_vertex_count=0,
            island_count=0,
            bounds_min_mm=[0.0, 0.0, 0.0],
            bounds_max_mm=[0.0, 0.0, 0.0],
            symmetry_x_mm=0.0,
            root_position=[0.0, 0.0, 0.0],
            max_geodesic_mm=0.0,
        )

    bmin = raw_verts.min(axis=0)
    bmax = raw_verts.max(axis=0)
    ext = bmax - bmin
    sym_x = round(float(0.5 * (bmin[0] + bmax[0])), 4)
    side_tol = max(1.0, float(ext[0]) * 0.04)

    # 1. Weld coincident vertices (merges UV seams in FBX/OBJ so surface topology is contiguous)
    scale = 10.0 ** int(weld_decimals)

    def _weld(v_in: np.ndarray, f_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = np.round(v_in * scale).astype(np.int64)
        _, u_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        vw = v_in[u_idx]
        fw = inv[f_in]
        ok = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 2] != fw[:, 0])
        return vw, fw[ok]

    w_verts, w_faces = _weld(raw_verts, raw_faces)
    n_welded_initial = len(w_verts)

    if len(w_faces) == 0 or n_welded_initial < 4:
        return SkeletonGraphReport(
            vertex_count=len(raw_verts),
            welded_vertex_count=n_welded_initial,
            island_count=0,
            bounds_min_mm=[round(float(x), 3) for x in bmin],
            bounds_max_mm=[round(float(x), 3) for x in bmax],
            symmetry_x_mm=sym_x,
            root_position=[round(float(x), 3) for x in w_verts.mean(axis=0)] if n_welded_initial else [0.0, 0.0, 0.0],
            max_geodesic_mm=0.0,
        )

    # 1b. Subdivide overly long triangle edges on coarse CAD meshes so every geodesic band is well-sampled
    diag = float(np.linalg.norm(ext))
    n_bands = max(6, min(80, int(num_bands)))
    target_edge = max(1e-3, diag / max(24.0, float(n_bands) * 1.6))
    if len(w_faces) < 12000 and diag > 1e-5:
        e0 = np.linalg.norm(w_verts[w_faces[:, 1]] - w_verts[w_faces[:, 0]], axis=1)
        e1 = np.linalg.norm(w_verts[w_faces[:, 2]] - w_verts[w_faces[:, 1]], axis=1)
        e2 = np.linalg.norm(w_verts[w_faces[:, 0]] - w_verts[w_faces[:, 2]], axis=1)
        max_e = float(max(np.max(e0), np.max(e1), np.max(e2)))
        if max_e > target_edge * 1.5:
            try:
                sub_v, sub_f = trimesh.remesh.subdivide_to_size(
                    w_verts, w_faces, max_edge=target_edge, max_iter=6
                )
                w_verts, w_faces = _weld(np.asarray(sub_v, dtype=np.float64), np.asarray(sub_f, dtype=np.int32))
            except Exception:
                pass
    n_w = len(w_verts)

    # 2. Build symmetric weighted surface edge graph & select primary connected island
    e_a = np.concatenate([w_faces[:, 0], w_faces[:, 1], w_faces[:, 2]])
    e_b = np.concatenate([w_faces[:, 1], w_faces[:, 2], w_faces[:, 0]])
    rows = np.concatenate([e_a, e_b])
    cols = np.concatenate([e_b, e_a])
    lens = np.linalg.norm(w_verts[rows] - w_verts[cols], axis=1)
    lens = np.maximum(lens, 1e-6)
    G_all = csr_matrix((lens, (rows, cols)), shape=(n_w, n_w))
    G_all.sum_duplicates()
    # Keep minimum edge weight when duplicate face edges share vertices
    edge_pairs = np.stack([np.minimum(e_a, e_b), np.maximum(e_a, e_b)], axis=1)
    edge_pairs = np.unique(edge_pairs, axis=0)
    u_a, u_b = edge_pairs[:, 0], edge_pairs[:, 1]
    u_len = np.maximum(np.linalg.norm(w_verts[u_a] - w_verts[u_b], axis=1), 1e-6)
    G_all = csr_matrix(
        (np.concatenate([u_len, u_len]), (np.concatenate([u_a, u_b]), np.concatenate([u_b, u_a]))),
        shape=(n_w, n_w),
    )

    n_islands, comp_labels = connected_components(G_all, directed=False)
    comp_counts = np.bincount(comp_labels)
    main_comp_id = int(np.argmax(comp_counts))
    main_mask = comp_labels == main_comp_id
    main_indices = np.where(main_mask)[0]

    # Remap primary component to 0..M-1
    old_to_new = np.full(n_w, -1, dtype=np.int32)
    old_to_new[main_indices] = np.arange(len(main_indices), dtype=np.int32)
    V_main = w_verts[main_indices]
    m_edge_mask = main_mask[u_a] & main_mask[u_b]
    ma = old_to_new[u_a[m_edge_mask]]
    mb = old_to_new[u_b[m_edge_mask]]
    mlen = u_len[m_edge_mask]
    n_m = len(V_main)
    G_main = csr_matrix(
        (np.concatenate([mlen, mlen]), (np.concatenate([ma, mb]), np.concatenate([mb, ma]))),
        shape=(n_m, n_m),
    )

    # 3. Root vertex near central torso + geodesic distance field from root
    centroid = V_main.mean(axis=0)
    v_root = int(np.argmin(np.linalg.norm(V_main - centroid[None, :], axis=1)))
    d_root = dijkstra(G_main, directed=False, indices=v_root)
    finite_mask = np.isfinite(d_root)
    max_geo = float(np.max(d_root[finite_mask])) if np.any(finite_mask) else 0.0
    if max_geo < 1e-6:
        return SkeletonGraphReport(
            vertex_count=len(raw_verts),
            welded_vertex_count=n_w,
            island_count=int(n_islands),
            bounds_min_mm=[round(float(x), 3) for x in bmin],
            bounds_max_mm=[round(float(x), 3) for x in bmax],
            symmetry_x_mm=sym_x,
            root_position=[round(float(x), 3) for x in V_main[v_root]],
            max_geodesic_mm=0.0,
        )

    # 4. Pose-agnostic geodesic farthest-point sampling (seeded by d_root) -> limb extremities
    thresh = max(1e-4, float(min_branch_ratio) * max_geo)
    d_pool = d_root.copy()
    extremities_out: List[Dict[str, Any]] = []
    tip_vertex_ids: List[int] = []
    for _ in range(max(1, int(max_extremities))):
        v_tip = int(np.argmax(d_pool))
        clearance = float(d_pool[v_tip])
        if not math.isfinite(clearance) or clearance < thresh:
            break
        if float(d_root[v_tip]) < thresh:
            break
        pos_tip = V_main[v_tip]
        tip_vertex_ids.append(v_tip)
        extremities_out.append({
            "index": len(extremities_out),
            "position": [round(float(x), 3) for x in pos_tip],
            "geodesic_dist_mm": round(float(d_root[v_tip]), 3),
            "branch_clearance_mm": round(clearance, 3),
            "side": _classify_side_x(float(pos_tip[0]), sym_x, side_tol),
        })
        d_tip = dijkstra(G_main, directed=False, indices=v_tip)
        d_pool = np.minimum(d_pool, d_tip)

    # 5. Geodesic Level-Set Reeb Curve-Skeleton Graph
    band_ids = np.clip((d_root / max_geo * n_bands).astype(np.int32), 0, n_bands - 1)

    vert_to_node = np.full(n_m, -1, dtype=np.int32)
    nodes_raw: List[Dict[str, Any]] = []
    node_positions: List[np.ndarray] = []

    for b in range(n_bands):
        b_verts = np.where(band_ids == b)[0]
        if len(b_verts) == 0:
            continue
        sub_G = G_main[b_verts][:, b_verts]
        n_sub, sub_labels = connected_components(sub_G, directed=False)
        for cid in range(n_sub):
            c_verts = b_verts[sub_labels == cid]
            if len(c_verts) == 0:
                continue
            pts = V_main[c_verts]
            pos = pts.mean(axis=0)
            rad = float(np.median(np.linalg.norm(pts - pos[None, :], axis=1)))
            geo_val = float(d_root[c_verts].mean())
            nid = len(nodes_raw)
            vert_to_node[c_verts] = nid
            node_positions.append(pos)
            nodes_raw.append({
                "id": nid,
                "band": int(b),
                "position": [round(float(x), 3) for x in pos],
                "radius_mm": round(rad, 3),
                "geodesic_mm": round(geo_val, 3),
                "vertex_count": int(len(c_verts)),
                "side": _classify_side_x(float(pos[0]), sym_x, side_tol),
            })

    # Connect nodes in adjacent bands bridged by mesh edges
    na = vert_to_node[ma]
    nb = vert_to_node[mb]
    diff_nodes = (na >= 0) & (nb >= 0) & (na != nb)
    edge_set: set = set()
    if np.any(diff_nodes):
        pairs = np.unique(
            np.stack([np.minimum(na[diff_nodes], nb[diff_nodes]), np.maximum(na[diff_nodes], nb[diff_nodes])], axis=1),
            axis=0,
        )
        for p0, p1 in pairs:
            edge_set.add((int(p0), int(p1)))

    # Build adjacency list
    adj: Dict[int, List[int]] = {n["id"]: [] for n in nodes_raw}
    for u_id, v_id in sorted(edge_set):
        adj[u_id].append(v_id)
        adj[v_id].append(u_id)

    # Map FPS tip vertices to their containing Reeb nodes so real limb tips are never pruned
    tip_node_ids = {int(vert_to_node[vt]) for vt in tip_vertex_ids if vert_to_node[vt] >= 0}
    root_node_id = int(vert_to_node[v_root]) if vert_to_node[v_root] >= 0 else 0

    # Prune tiny 1-band noise spurs that do not contain an FPS extremity
    active_nodes = set(adj.keys())
    changed = True
    while changed:
        changed = False
        for nid in list(active_nodes):
            nbrs = [k for k in adj[nid] if k in active_nodes]
            if len(nbrs) == 1 and nid != root_node_id and nid not in tip_node_ids:
                parent_id = nbrs[0]
                parent_nbrs = [k for k in adj[parent_id] if k in active_nodes]
                seg_len = float(np.linalg.norm(node_positions[nid] - node_positions[parent_id]))
                if len(parent_nbrs) >= 3 and seg_len < max_geo * 0.12:
                    active_nodes.remove(nid)
                    changed = True

    # Filtered adjacency
    f_adj: Dict[int, List[int]] = {
        nid: [k for k in adj[nid] if k in active_nodes] for nid in sorted(active_nodes)
    }
    edges_out = [
        [u_id, v_id] for (u_id, v_id) in sorted(edge_set) if u_id in active_nodes and v_id in active_nodes
    ]
    nodes_out: List[Dict[str, Any]] = []
    for n in nodes_raw:
        nid = n["id"]
        if nid not in active_nodes:
            continue
        deg = len(f_adj[nid])
        n_copy = dict(n)
        n_copy["degree"] = deg
        n_copy["is_junction"] = deg >= 3
        n_copy["is_tip"] = (deg == 1 and nid != root_node_id) or (nid in tip_node_ids)
        nodes_out.append(n_copy)

    # 6. Identify Branch Junctions (degree >= 3)
    junctions_out: List[Dict[str, Any]] = []
    for n in nodes_out:
        if n["is_junction"]:
            junctions_out.append({
                "node_id": n["id"],
                "position": n["position"],
                "degree": n["degree"],
                "radius_mm": n["radius_mm"],
                "geodesic_mm": n["geodesic_mm"],
                "side": n["side"],
            })

    # 7. Decompose graph into limb chains between key nodes (root / junctions / tips)
    key_nodes = {n["id"] for n in nodes_out if n["degree"] != 2 or n["id"] == root_node_id or n["is_tip"]}
    visited_edges: set = set()
    chains_out: List[Dict[str, Any]] = []
    bend_joints_out: List[Dict[str, Any]] = []
    pinch_joints_out: List[Dict[str, Any]] = []
    seen_bend_nodes: set = set()
    seen_pinch_nodes: set = set()

    for start_id in sorted(key_nodes):
        for nxt in f_adj.get(start_id, []):
            ekey = (min(start_id, nxt), max(start_id, nxt))
            if ekey in visited_edges:
                continue
            path = [start_id, nxt]
            visited_edges.add(ekey)
            curr = nxt
            prev = start_id
            while curr not in key_nodes:
                nbrs = [k for k in f_adj.get(curr, []) if k != prev]
                if not nbrs:
                    break
                nxt2 = nbrs[0]
                ekey2 = (min(curr, nxt2), max(curr, nxt2))
                if ekey2 in visited_edges:
                    break
                visited_edges.add(ekey2)
                path.append(nxt2)
                prev, curr = curr, nxt2

            # Orient chain outward (increasing geodesic distance)
            if nodes_raw[path[0]]["geodesic_mm"] > nodes_raw[path[-1]]["geodesic_mm"]:
                path.reverse()

            pts_chain = np.array([node_positions[pid] for pid in path], dtype=np.float64)
            seg_lens = np.linalg.norm(np.diff(pts_chain, axis=0), axis=1) if len(pts_chain) >= 2 else np.zeros(0)
            chain_len = float(np.sum(seg_lens))
            chain_idx = len(chains_out)
            end_node = nodes_raw[path[-1]]

            chains_out.append({
                "chain_index": chain_idx,
                "node_ids": path,
                "start_position": [round(float(x), 3) for x in pts_chain[0]],
                "end_position": [round(float(x), 3) for x in pts_chain[-1]],
                "length_mm": round(chain_len, 3),
                "points": [[round(float(x), 3) for x in p] for p in pts_chain],
                "radii_mm": [nodes_raw[pid]["radius_mm"] for pid in path],
                "side": end_node["side"],
                "reaches_tip": path[-1] in tip_node_ids or len(f_adj.get(path[-1], [])) == 1,
            })

            # Detect mid-limb bend joints (discrete turning angle peaks) & radius pinches
            m_pts = len(path)
            if m_pts >= 4 and chain_len >= max_geo * 0.12:
                span_k = 2 if m_pts >= 6 else 1
                angles = np.zeros(m_pts, dtype=np.float64)
                for i in range(span_k, m_pts - span_k):
                    v1 = pts_chain[i] - pts_chain[i - span_k]
                    v2 = pts_chain[i + span_k] - pts_chain[i]
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 > 1e-6 and n2 > 1e-6:
                        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                        angles[i] = math.degrees(math.acos(cos_a))

                for i in range(span_k, m_pts - span_k):
                    ang = float(angles[i])
                    if ang >= float(bend_angle_deg) and ang >= angles[i - 1] and ang >= angles[i + 1]:
                        pid = path[i]
                        if pid not in seen_bend_nodes:
                            seen_bend_nodes.add(pid)
                            bend_joints_out.append({
                                "node_id": pid,
                                "chain_index": chain_idx,
                                "position": nodes_raw[pid]["position"],
                                "bend_angle_deg": round(ang, 2),
                                "radius_mm": nodes_raw[pid]["radius_mm"],
                                "geodesic_mm": nodes_raw[pid]["geodesic_mm"],
                                "side": nodes_raw[pid]["side"],
                            })

                # Local radius minima along chain (pinches: neck, waist, wrists, ankles)
                radii = np.array([nodes_raw[pid]["radius_mm"] for pid in path], dtype=np.float64)
                for i in range(1, m_pts - 1):
                    r_cur = float(radii[i])
                    r_prev = float(radii[i - 1])
                    r_next = float(radii[i + 1])
                    if r_cur > 0.0 and r_cur <= r_prev and r_cur <= r_next:
                        neighbor_avg = 0.5 * (r_prev + r_next)
                        if neighbor_avg > 1e-6 and (neighbor_avg - r_cur) / neighbor_avg >= 0.12:
                            pid = path[i]
                            if pid not in seen_pinch_nodes:
                                seen_pinch_nodes.add(pid)
                                pinch_joints_out.append({
                                    "node_id": pid,
                                    "chain_index": chain_idx,
                                    "position": nodes_raw[pid]["position"],
                                    "radius_mm": nodes_raw[pid]["radius_mm"],
                                    "geodesic_mm": nodes_raw[pid]["geodesic_mm"],
                                    "side": nodes_raw[pid]["side"],
                                })

    return SkeletonGraphReport(
        vertex_count=len(raw_verts),
        welded_vertex_count=n_welded_initial,
        island_count=int(n_islands),
        bounds_min_mm=[round(float(x), 3) for x in bmin],
        bounds_max_mm=[round(float(x), 3) for x in bmax],
        symmetry_x_mm=sym_x,
        root_position=[round(float(x), 3) for x in V_main[v_root]],
        max_geodesic_mm=round(max_geo, 3),
        extremities=extremities_out,
        junctions=junctions_out,
        bend_joints=bend_joints_out,
        pinch_joints=pinch_joints_out,
        chains=chains_out,
        nodes=nodes_out,
        edges=edges_out,
    )


__all__ = [
    "AnatomyScanReport",
    "RigVerificationReport",
    "SkeletonGraphReport",
    "scan_sections",
    "verify_rig",
    "extract_skeleton_graph",
]
