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
from ..geometry.object import MeshObject, ObjectGroup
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis,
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
    axis: str = "Z",
    num_slices: int = 20,
    min_coord: Optional[float] = None,
    max_coord: Optional[float] = None,
    max_islands: int = 20,
) -> AnatomyScanReport:
    """
    Sweep ``num_slices`` planar cross-sections across ``mesh`` along ``axis`` ('X', 'Y', or 'Z'),
    returning per-slice closed contour centroids/radii, topological loop-count transitions,
    cross-section area pinches, disconnected mesh islands, and FBX material groups.
    """
    ax_idx = _axis_index(axis)
    axis_label = ("X", "Y", "Z")[ax_idx]
    n_vec = _parse_normal(axis_label)
    u, v = _plane_basis(n_vec)

    tm = _extract_trimesh(mesh)
    if len(tm.vertices) == 0 or len(tm.faces) == 0:
        return AnatomyScanReport(
            axis=axis_label,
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

    span = float(ext[ax_idx])
    lo = float(min_coord) if min_coord is not None else float(bmin[ax_idx] + span * 0.01)
    hi = float(max_coord) if max_coord is not None else float(bmax[ax_idx] - span * 0.01)
    n_slices = max(2, int(num_slices))
    coords = np.linspace(lo, hi, n_slices)

    slices_out: List[Dict[str, Any]] = []
    for coord in coords:
        origin = center.copy()
        origin[ax_idx] = float(coord)
        segs_3d = trimesh.intersections.mesh_plane(tm, plane_normal=n_vec, plane_origin=origin)
        loops_out: List[Dict[str, Any]] = []
        total_area = 0.0

        if segs_3d is not None and len(segs_3d) > 0:
            rel = segs_3d - origin[None, None, :]
            segs_2d = np.stack([rel @ u, rel @ v], axis=-1)
            polys = _segments_to_polygons(segs_2d)
            for poly in polys:
                c2d = poly.centroid
                if not poly.covers(c2d):
                    c2d = poly.representative_point()
                c3d = origin + float(c2d.x) * u + float(c2d.y) * v
                coords_2d = np.asarray(poly.exterior.coords, dtype=np.float64)
                coords_3d = origin[None, :] + coords_2d[:, 0:1] * u[None, :] + coords_2d[:, 1:2] * v[None, :]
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

    passed = (len(outside_bones) == 0) and (len(symmetry_warnings) == 0) and (len(warnings) == 0)
    return RigVerificationReport(
        passed=passed,
        bone_count=len(bone_list),
        mesh_count=len(meshes),
        is_mesh_watertight=is_watertight,
        bones=bones_out,
        outside_bones=outside_bones,
        symmetry_pairs=symmetry_pairs,
        symmetry_warnings=symmetry_warnings,
        skinning_checks=skinning_checks,
        warnings=warnings,
    )


__all__ = [
    "AnatomyScanReport",
    "RigVerificationReport",
    "scan_sections",
    "verify_rig",
]
