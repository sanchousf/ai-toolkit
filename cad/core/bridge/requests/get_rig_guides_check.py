"""GET /rig/guides/check — validate active Auto-Rig Guide Pins against mesh containment and L/R symmetry."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BridgeRequest, RequestContext


def evaluate_rig_guides(
    model: Any,
    guides: Any,
    *,
    symmetry_tolerance_mm: float = 2.0,
    surface_tolerance_mm: float = 0.25,
) -> Dict[str, Any]:
    """Check every pin in ``guides`` for mesh interior containment, containing sub-part, and L/R symmetry."""
    from ...analysis.anatomy import _collect_meshes_and_bones

    pins_raw: Dict[str, Any] = getattr(guides, "pins", {}) or {}
    sym_axis = int(getattr(guides, "symmetry_axis", 0))
    sym_center = float(getattr(guides, "symmetry_center", 0.0))

    meshes, _ = _collect_meshes_and_bones(model)
    warnings: List[str] = []

    sdf_eval = None
    is_watertight = False
    mesh_bmin: Optional[np.ndarray] = None
    mesh_bmax: Optional[np.ndarray] = None
    part_boxes: List[Tuple[str, np.ndarray, np.ndarray, float]] = []

    if meshes:
        v_list = []
        f_list = []
        v_offset = 0
        for m in meshes:
            mv = m.get_vertices()
            mf = m.get_faces()
            if len(mv) > 0 and len(mf) > 0:
                mv_f32 = np.asarray(mv, dtype=np.float32)
                mf_i32 = np.asarray(mf, dtype=np.int32)
                v_list.append(mv_f32)
                f_list.append(mf_i32 + v_offset)
                v_offset += len(mv_f32)
                pmin = mv_f32.min(axis=0).astype(np.float64)
                pmax = mv_f32.max(axis=0).astype(np.float64)
                vol = float(np.prod(np.maximum(pmax - pmin, 1e-3)))
                part_boxes.append((getattr(m, "name", None) or "Mesh", pmin, pmax, vol))
        if v_list:
            all_v = np.vstack(v_list).astype(np.float32)
            all_f = np.vstack(f_list).astype(np.int32)
            mesh_bmin = all_v.min(axis=0).astype(np.float64)
            mesh_bmax = all_v.max(axis=0).astype(np.float64)
            from ...sdf.mesh_sdf import TriangleMeshSDF

            sdf_eval = TriangleMeshSDF(all_v, all_f)
            is_watertight = bool(sdf_eval.is_watertight)
    else:
        warnings.append("No geometric meshes found; skipped interior SDF containment checks.")

    tol = float(max(0.0, surface_tolerance_mm))
    pin_names = sorted(pins_raw.keys())
    pin_pts = (
        np.asarray([pins_raw[k] for k in pin_names], dtype=np.float64).reshape(-1, 3)
        if pin_names
        else np.zeros((0, 3), dtype=np.float64)
    )

    sds: Optional[np.ndarray] = None
    if sdf_eval is not None and len(pin_pts) > 0:
        sds = np.asarray(sdf_eval(pin_pts.astype(np.float32)), dtype=np.float64).reshape(-1)

    pins_report: Dict[str, Dict[str, Any]] = {}
    outside_pins: List[str] = []

    for idx, name in enumerate(pin_names):
        pt = pin_pts[idx]
        sd_val: Optional[float] = round(float(sds[idx]), 4) if sds is not None else None
        inside: Optional[bool] = None
        if sds is not None:
            if is_watertight:
                inside = bool(sds[idx] <= tol)
            elif mesh_bmin is not None and mesh_bmax is not None:
                inside = bool(np.all((pt >= mesh_bmin - tol) & (pt <= mesh_bmax + tol)))

        if inside is False:
            outside_pins.append(name)
            warnings.append(f"Pin '{name}' at {[round(float(c), 2) for c in pt]} is outside mesh (sd={sd_val} mm).")

        # Find smallest bounding-box child part containing this pin (or nearest part if outside)
        containing = [
            (vol, pname)
            for pname, pmin, pmax, vol in part_boxes
            if np.all((pt >= pmin - tol) & (pt <= pmax + tol))
        ]
        part_name: Optional[str] = None
        if containing:
            containing.sort(key=lambda item: item[0])
            part_name = containing[0][1]
        elif part_boxes:
            nearest_d = float("inf")
            for pname, pmin, pmax, _ in part_boxes:
                clamped = np.clip(pt, pmin, pmax)
                d = float(np.linalg.norm(pt - clamped))
                if d < nearest_d:
                    nearest_d = d
                    part_name = pname

        pins_report[name] = {
            "position": [round(float(c), 4) for c in pt],
            "sd_mm": sd_val,
            "inside": inside,
            "part": part_name,
        }

    # L/R bilateral symmetry check
    asymmetric_pairs: List[Dict[str, Any]] = []
    sym_tol = float(max(0.0, symmetry_tolerance_mm))
    for name in pin_names:
        low = name.lower()
        if not low.endswith("_l"):
            continue
        opp = name[:-2] + ("_R" if name.endswith("_L") else "_r")
        if opp not in pins_raw:
            opp = low[:-2] + "_r"
        if opp not in pins_raw:
            continue
        pl = np.asarray(pins_raw[name], dtype=np.float64).reshape(3)
        pr = np.asarray(pins_raw[opp], dtype=np.float64).reshape(3)
        expected_r = pl.copy()
        expected_r[sym_axis] = 2.0 * sym_center - expected_r[sym_axis]
        delta = float(np.linalg.norm(pr - expected_r))
        if delta > sym_tol:
            entry = {
                "left": name,
                "right": opp,
                "delta_mm": round(delta, 4),
                "left_pos": [round(float(c), 4) for c in pl],
                "right_pos": [round(float(c), 4) for c in pr],
            }
            asymmetric_pairs.append(entry)
            warnings.append(f"Asymmetric pair '{name}' / '{opp}' differs by {delta:.2f} mm across mirror plane.")

    passed = (len(outside_pins) == 0) and (len(pin_names) > 0)
    return {
        "active": True,
        "passed": passed,
        "pin_count": len(pin_names),
        "mesh_count": len(meshes),
        "is_mesh_watertight": is_watertight,
        "symmetry_axis": sym_axis,
        "symmetry_center": sym_center,
        "outside_pins": outside_pins,
        "asymmetric_pairs": asymmetric_pairs,
        "pins": pins_report,
        "warnings": warnings,
    }


class GetRigGuidesCheckRequest(BridgeRequest):
    method = "GET"
    paths = ("/rig/guides/check", "/rig-guides/check", "/analysis/rig_guides_check")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        app = ctx.bridge.app
        renderer = getattr(app, "renderer", None) if app is not None else None
        guides = getattr(renderer, "rig_guides", None) if renderer is not None else None

        if guides is None:
            return HTTPStatus.OK, {
                "active": False,
                "passed": False,
                "pin_count": 0,
                "message": "No active rig guides. Run 'cad-bridge rig-guides auto' or click '1. Auto Guides'.",
            }

        target_name = ctx.query.get("target", [None])[0] or ctx.query.get("name", [None])[0]
        model = ctx.bridge.get_active_model()
        if target_name and model is not None:
            found = ctx.bridge._find_object_by_name(model, target_name)
            if found is not None:
                model = found
        if model is None:
            return HTTPStatus.NOT_FOUND, {"error": "No model active"}

        sym_tol = float(ctx.query.get("symmetry_tol", [2.0])[0])
        surf_tol = float(ctx.query.get("surface_tol", [0.25])[0])
        try:
            report = evaluate_rig_guides(
                model,
                guides,
                symmetry_tolerance_mm=sym_tol,
                surface_tolerance_mm=surf_tol,
            )
            return HTTPStatus.OK, report
        except Exception as e:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)}
