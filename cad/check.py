"""
Dedicated Headless CAD Scene Validator & Geometry Health Analyzer.
Supports automated verification of imports, BaseScene instantiation,
headless DearPyGui UI setup, geometry construction, watertightness, manifold integrity,
and 3D printer bed envelope clearance.
"""

from __future__ import annotations
import os
import sys
import time
import json
import argparse
import traceback
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List, Tuple, Union

import numpy as np

# Ensure workspace root is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
parent_root = WORKSPACE_ROOT.parent
if str(parent_root) not in sys.path:
    sys.path.insert(0, str(parent_root))

from cad.scene import (
    BaseScene,
    SceneEntry,
    discover_scenes,
    load_scene_from_file,
    load_scene_from_code,
    headless_ui,
    MockDearPyGui,
)
from cad.core.config import (
    resolve_scenes_dir,
    resolve_scenes_dirs,
    get_printer_bed,
    load_workspace_config,
    resolve_scene_and_dir,
    resolve_scene_and_dirs,
)
from cad.core.analysis import analyze_printability, PrinterBedSpec
from cad.core.geometry import MeshObject, ObjectGroup
from cad.core.common import (
    CADDomainError,
    CADSceneError,
    CADGeometryError,
    CADUIError,
    extract_location_from_exc,
)


@dataclass
class GeometryHealth:
    """Detailed geometric analysis for a validated 3D scene."""
    vertices: int
    triangles: int
    is_watertight: bool
    is_manifold: bool
    dimensions_mm: List[float]
    bounding_box: Dict[str, List[float]]
    volume_mm3: float
    surface_area_mm2: float
    fits_bed: bool
    bed_name: str
    overhang_percentage: float
    euler_number: Optional[int] = None
    genus: Optional[int] = None
    warnings: List[str] = field(default_factory=list)
    defect_details: Optional[Dict[str, Any]] = None
    component_topology: Optional[List[Dict[str, Any]]] = None


@dataclass
class SceneValidationResult:
    """Complete validation record for a CAD scene."""
    scene_name: str
    file_path: Optional[str]
    success: bool
    import_ok: bool
    instantiation_ok: bool
    model_eval_ok: bool
    ui_eval_ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ui_controls: Dict[str, Any] = field(default_factory=dict)
    geometry: Optional[GeometryHealth] = None
    cavities: Optional[List[Dict[str, Any]]] = None
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def validate_scene(
    scene_source: Union[str, Path, SceneEntry, BaseScene],
    bed_spec: Optional[str] = None,
    params_override: Optional[Dict[str, Any]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    debug: bool = False,
    check_cavities: bool = False,
    cavity_min_vol: float = 50.0,
    cavity_axis: str = "Z",
    cavity_algorithm: str = "manifold",
    cavity_auto_cap: bool = False,
    cavity_max_coord: Optional[float] = None,
    cavity_min_coord: Optional[float] = None,
    cavity_step: float = 0.5,
    details: bool = False,
) -> SceneValidationResult:
    """
    Run complete headless validation on a single CAD scene.
    
    Args:
        scene_source: File path (.py), scene name, SceneEntry, or BaseScene instance.
        bed_spec: Target 3D printer bed name or dimensions (e.g. 'bambu', 'prusa', '250x210x220').
        params_override: Optional dictionary of parameters to test via scene.set_param().
        config_dir: Optional directory containing workspace configuration (.cadrc, cad.config.json, pyproject.toml).
        config_file: Optional direct path to configuration file.
        debug: If True, prints verbose step-by-step diagnostic traces and full stack traces on error.
    """
    t_start = time.perf_counter()
    if debug:
        print(f"[DEBUG] [cad check] Validating scene target: {scene_source}")
    file_path_str: Optional[str] = None
    scene_name: str = "Unknown"
    errors: List[str] = []
    warnings: List[str] = []
    import_ok = False
    instantiation_ok = False
    model_eval_ok = False
    ui_eval_ok = False
    ui_controls_summary: Dict[str, Any] = {}
    geom_health: Optional[GeometryHealth] = None
    cavities_data: Optional[List[Dict[str, Any]]] = None
    target_bed = get_printer_bed(bed_spec, config_dir=config_dir, config_file=config_file)

    scene: Optional[BaseScene] = None

    try:
        # 1. Resolve Scene Source
        if isinstance(scene_source, BaseScene):
            scene = scene_source
            scene_name = getattr(scene, "name", scene.__class__.__name__)
            import_ok = True
            instantiation_ok = True
        elif isinstance(scene_source, (MeshObject, ObjectGroup)):
            from cad.scene.base import ModelWrapperScene
            scene = ModelWrapperScene(scene_source, name=getattr(scene_source, "name", "Model"))
            scene_name = scene.name
            import_ok = True
            instantiation_ok = True
        elif isinstance(scene_source, SceneEntry):
            scene_name = scene_source.display_name
            file_path_str = str(scene_source.file_path) if scene_source.file_path else None
            import_ok = True
            try:
                scene = scene_source.factory()
                instantiation_ok = True
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADSceneError(code=101, title="Scene Instantiation Failed", message=str(e), location=loc, original_exc=e)
                if debug:
                    print(cad_err.format_diagnostic(show_traceback=True), file=sys.stderr)
                errors.append(cad_err.format_diagnostic(show_traceback=debug))
        else:
            # Path or string name
            path_candidate = Path(str(scene_source)).expanduser().resolve()
            if path_candidate.is_file() or str(scene_source).endswith(".py"):
                file_path_str = str(path_candidate)
                scene_name = path_candidate.stem
                try:
                    entry = load_scene_from_file(path_candidate)
                    import_ok = True
                    scene = entry.factory()
                    instantiation_ok = True
                    scene_name = entry.display_name
                except Exception as e:
                    loc = extract_location_from_exc(e)
                    cad_err = CADSceneError(code=101, title="Import / Instantiation Error", message=f"Error in {path_candidate.name}: {e}", location=loc, original_exc=e)
                    if debug:
                        print(cad_err.format_diagnostic(show_traceback=True), file=sys.stderr)
                    errors.append(cad_err.format_diagnostic(show_traceback=debug))
            else:
                # Resolve by scene key from discovered scenes
                scenes_dirs, _ = resolve_scene_and_dirs(config_dir=config_dir, config_file=config_file)
                discovered = discover_scenes(directories=[d for d in scenes_dirs if d and d.is_dir()])
                matched_entry = None
                query = str(scene_source).lower()
                for k, entry in discovered.items():
                    if query in k.lower() or query in entry.stem.lower() or query in entry.display_name.lower():
                        matched_entry = entry
                        break
                if matched_entry:
                    file_path_str = str(matched_entry.file_path) if matched_entry.file_path else None
                    scene_name = matched_entry.display_name
                    import_ok = True
                    try:
                        scene = matched_entry.factory()
                        instantiation_ok = True
                    except Exception as e:
                        loc = extract_location_from_exc(e)
                        cad_err = CADSceneError(code=101, title="Scene Instantiation Failed", message=str(e), location=loc, original_exc=e)
                        if debug:
                            print(cad_err.format_diagnostic(show_traceback=True), file=sys.stderr)
                        errors.append(cad_err.format_diagnostic(show_traceback=debug))
                else:
                    errors.append(f"Scene '{scene_source}' not found.")

        # 2. Dry-run UI Setup inside headless_ui context
        if scene is not None:
            try:
                with headless_ui(scene=scene) as mock_dpg:
                    scene.setup_ui(parent_tag="headless_root", on_change_callback=lambda: None)
                    scene._ui_controls = dict(mock_dpg.controls)
                    ui_eval_ok = True
                    # 3. Apply parameter overrides if provided (within active headless_ui context)
                    if params_override:
                        for pk, pv in params_override.items():
                            try:
                                scene.set_param(pk, pv)
                            except Exception as pe:
                                warnings.append(f"Error applying param '{pk}={pv}': {pe}")

                    for tag, ctrl in mock_dpg.controls.items():
                        ui_controls_summary[ctrl.label or tag] = {
                            "type": ctrl.control_type,
                            "value": ctrl.value,
                            "default": ctrl.default_value,
                            "min": ctrl.min_value,
                            "max": ctrl.max_value,
                        }
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADUIError(code=301, title="UI Setup Dry-Run Failed", message=str(e), location=loc, original_exc=e)
                if debug:
                    print(cad_err.format_diagnostic(show_traceback=True), file=sys.stderr)
                warnings.append(f"UI setup dry-run encountered error: {e}")

            # Fallback for param overrides if UI setup failed
            if params_override and not ui_eval_ok:
                for pk, pv in params_override.items():
                    try:
                        scene.set_param(pk, pv)
                    except Exception as pe:
                        warnings.append(f"Error applying param '{pk}={pv}': {pe}")

            # 4. Model Construction & Geometry Evaluation
            try:
                model = scene.construct_model()
                if model is None:
                    model = scene.get_model()

                if model is None:
                    errors.append("Scene returned None for 3D model.")
                else:
                    model_eval_ok = True
                    # Run printability and geometry health check
                    report = analyze_printability(model, bed_spec=target_bed, detailed=details)
                    bbox_min = [float(x) for x in report.dimensions_mm]
                    
                    # Extract bounding box
                    verts = getattr(model, "get_vertices", lambda: np.zeros((0, 3)))()
                    if len(verts) > 0:
                        b_min = np.min(verts, axis=0).tolist()
                        b_max = np.max(verts, axis=0).tolist()
                    else:
                        b_min = [0.0, 0.0, 0.0]
                        b_max = [0.0, 0.0, 0.0]

                    # Estimate volume
                    vol = 0.0
                    if report.is_watertight and len(verts) > 0:
                        try:
                            import trimesh
                            faces = getattr(model, "get_faces", lambda: np.zeros((0, 3)))()
                            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                            vol = float(tm.volume) if tm.is_watertight else 0.0
                        except Exception:
                            pass

                    # Geometry health warnings
                    if len(verts) == 0:
                        warnings.append("Model has 0 vertices (empty mesh).")
                    elif not report.is_watertight:
                        warnings.append("Model is not watertight (open mesh boundaries detected).")
                    if not report.is_manifold:
                        warnings.append("Model contains non-manifold edges or vertices.")
                    if not report.fits_bed:
                        warnings.append(
                            f"Model dimensions exceed {report.bed_spec.name} bed volume ({report.bed_spec.size_x:g} x {report.bed_spec.size_y:g} x {report.bed_spec.size_z:g} mm). "
                            "Hint: Pass --bed <preset|WxHxD> or set 'printer_bed' in cad.config.json."
                        )

                    for w in report.warnings:
                        if w not in warnings:
                            warnings.append(w)

                    comp_topo: Optional[List[Dict[str, Any]]] = None
                    if details:
                        comp_topo = []
                        queue = [model]
                        while queue and len(comp_topo) < 64:
                            node = queue.pop(0)
                            children = getattr(node, "children", None)
                            if children:
                                queue.extend(children)
                            else:
                                try:
                                    rep = node.inspect_topology()
                                    comp_topo.append({
                                        "name": getattr(node, "name", type(node).__name__),
                                        "class": type(node).__name__,
                                        "is_watertight": bool(rep.is_watertight),
                                        "is_manifold": bool(rep.is_manifold),
                                        "non_manifold_edges": int(rep.non_manifold_edges_count),
                                        "open_boundary_edges": int(rep.open_boundary_edges_count),
                                        "shells": int(rep.shell_count),
                                    })
                                except Exception:
                                    pass

                    geom_health = GeometryHealth(
                        vertices=len(verts),
                        triangles=len(getattr(model, "get_faces", lambda: [] )()),
                        is_watertight=report.is_watertight,
                        is_manifold=report.is_manifold,
                        dimensions_mm=[round(x, 2) for x in report.dimensions_mm],
                        bounding_box={
                            "min": [round(x, 2) for x in b_min],
                            "max": [round(x, 2) for x in b_max],
                        },
                        volume_mm3=round(vol, 2),
                        surface_area_mm2=round(report.total_surface_area_mm2, 2),
                        fits_bed=report.fits_bed,
                        bed_name=report.bed_spec.name,
                        overhang_percentage=round(report.overhang_percentage, 1),
                        euler_number=getattr(report, "euler_number", None),
                        genus=max(0, int((2 - report.euler_number) // 2)) if hasattr(report, "euler_number") else None,
                        warnings=report.warnings,
                        defect_details=report.defect_details,
                        component_topology=comp_topo,
                    )

                    if check_cavities:
                        from cad.core.analysis.topology import detect_hollow_spaces
                        try:
                            cav_infos = detect_hollow_spaces(
                                model,
                                axis=cavity_axis,
                                step=cavity_step,
                                min_volume=cavity_min_vol,
                                min_coord=cavity_min_coord,
                                max_coord=cavity_max_coord,
                                algorithm=cavity_algorithm,
                                auto_cap=cavity_auto_cap,
                            )
                            cavities_data = []
                            for c in cav_infos:
                                cavities_data.append({
                                    "index": c.index,
                                    "volume_mm3": round(c.volume_mm3, 2),
                                    "bounds": [
                                        [round(float(x), 2) for x in c.bounds[0]],
                                        [round(float(x), 2) for x in c.bounds[1]],
                                    ],
                                    "centroid": [round(float(x), 2) for x in c.centroid],
                                })
                        except Exception as ce:
                            warnings.append(f"Cavity detection failed: {ce}")
            except Exception as e:
                loc = extract_location_from_exc(e)
                cad_err = CADGeometryError(code=201, title="Geometry Evaluation Failed", message=str(e), location=loc, original_exc=e)
                if debug:
                    print(cad_err.format_diagnostic(show_traceback=True), file=sys.stderr)
                errors.append(cad_err.format_diagnostic(show_traceback=debug))

    except Exception as e:
        loc = extract_location_from_exc(e)
        cad_err = CADSceneError(code=199, title="Unexpected Validator Failure", message=str(e), location=loc, original_exc=e)
        if debug:
            print(cad_err.format_diagnostic(show_traceback=True), file=sys.stderr)
        errors.append(cad_err.format_diagnostic(show_traceback=debug))

    t_end = time.perf_counter()
    duration_ms = round((t_end - t_start) * 1000.0, 2)
    success = (len(errors) == 0) and import_ok and instantiation_ok and model_eval_ok

    return SceneValidationResult(
        scene_name=scene_name,
        file_path=file_path_str,
        success=success,
        import_ok=import_ok,
        instantiation_ok=instantiation_ok,
        model_eval_ok=model_eval_ok,
        ui_eval_ok=ui_eval_ok,
        errors=errors,
        warnings=warnings,
        ui_controls=ui_controls_summary,
        geometry=geom_health,
        cavities=cavities_data,
        duration_ms=duration_ms,
    )


def validate_all_scenes(
    scenes_dir: Optional[Union[str, Path]] = None,
    bed_spec: Optional[str] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    debug: bool = False,
    check_cavities: bool = False,
    cavity_min_vol: float = 50.0,
    cavity_axis: str = "Z",
    cavity_algorithm: str = "manifold",
    cavity_auto_cap: bool = False,
    cavity_max_coord: Optional[float] = None,
    cavity_min_coord: Optional[float] = None,
    cavity_step: float = 0.5,
    details: bool = False,
) -> List[SceneValidationResult]:
    """Discover and validate all scenes in the target scenes director(y|ies)."""
    target_dirs = resolve_scenes_dirs(
        cli_scenes_dir=scenes_dir,
        config_dir=config_dir,
        config_file=config_file,
    )
    existing_dirs = [d for d in target_dirs if d and d.is_dir()]
    if not existing_dirs:
        return []

    discovered = discover_scenes(directories=existing_dirs)
    results: List[SceneValidationResult] = []
    for entry in discovered.values():
        results.append(validate_scene(
            entry,
            bed_spec=bed_spec,
            config_dir=config_dir,
            config_file=config_file,
            debug=debug,
            check_cavities=check_cavities,
            cavity_min_vol=cavity_min_vol,
            cavity_axis=cavity_axis,
            cavity_algorithm=cavity_algorithm,
            cavity_auto_cap=cavity_auto_cap,
            cavity_max_coord=cavity_max_coord,
            cavity_min_coord=cavity_min_coord,
            cavity_step=cavity_step,
            details=details,
        ))
    return results


def format_human_summary(result: SceneValidationResult) -> str:
    """Format single validation result with clean terminal output."""
    status_tag = "[PASS]" if result.success else "[FAIL]"
    target_name = result.file_path or result.scene_name
    lines = [f"{status_tag} {target_name} ({result.duration_ms:.1f}ms)"]

    if result.geometry:
        g = result.geometry
        lines.append(f"  * Geometry: {g.triangles} triangles, {g.vertices} vertices")
        lines.append(f"  * Dimensions: {g.dimensions_mm[0]} x {g.dimensions_mm[1]} x {g.dimensions_mm[2]} mm (Vol: {g.volume_mm3:.1f} mm³)")
        lines.append(f"  * Health: Watertight: {'YES' if g.is_watertight else 'NO'} | Manifold: {'YES' if g.is_manifold else 'NO'} | Bed Fit ({g.bed_name}): {'YES' if g.fits_bed else 'EXCEEDS'}")
        if g.defect_details:
            for key, label in (("open_boundary_edges", "Open Boundary Edges"), ("non_manifold_edges", "Non-Manifold Edges")):
                info = g.defect_details.get(key)
                if info and info.get("count", 0) > 0:
                    b_min, b_max = info["bounds"]["min"], info["bounds"]["max"]
                    c = info["centroid"]
                    lines.append(
                        f"  * {label}: {info['count']} | Centroid: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) | "
                        f"Bounds: [{b_min[0]:.2f}, {b_min[1]:.2f}, {b_min[2]:.2f}] to [{b_max[0]:.2f}, {b_max[1]:.2f}, {b_max[2]:.2f}]"
                    )
                    for pt in info.get("sample_midpoints", [])[:5]:
                        lines.append(f"    - Edge midpoint: ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})")
            shells = g.defect_details.get("shells") or []
            if len(shells) > 1:
                lines.append(f"  * Shell Breakdown ({len(shells)}):")
                for sh in shells:
                    b_min, b_max = sh["bounds"]["min"], sh["bounds"]["max"]
                    lines.append(
                        f"    - Shell #{sh['index']}: {sh['triangles']} tris | Watertight: {sh['is_watertight']} | "
                        f"Vol: {sh['volume_mm3']:.2f} mm³ | Bounds: [{b_min[0]:.2f}, {b_min[1]:.2f}, {b_min[2]:.2f}] to [{b_max[0]:.2f}, {b_max[1]:.2f}, {b_max[2]:.2f}]"
                    )
        if g.component_topology:
            bad = [c for c in g.component_topology if not c["is_watertight"] or not c["is_manifold"] or c["shells"] > 1]
            if bad:
                lines.append(f"  * Non-Clean Child Meshes ({len(bad)}/{len(g.component_topology)}):")
                for c in bad:
                    lines.append(
                        f"    - {c['name']} ({c['class']}): Watertight={c['is_watertight']}, Manifold={c['is_manifold']}, "
                        f"NonManifoldEdges={c['non_manifold_edges']}, OpenEdges={c['open_boundary_edges']}, Shells={c['shells']}"
                    )

    if result.cavities is not None:
        if len(result.cavities) == 0:
            lines.append("  * Enclosed Cavities: 0 detected (no internal hollow spaces)")
        else:
            lines.append(f"  * Enclosed Cavities: {len(result.cavities)} detected")
            for c in result.cavities:
                b_min, b_max = c["bounds"]
                centroid = c["centroid"]
                lines.append(
                    f"    - Cavity #{c['index']}: Vol: {c['volume_mm3']:.1f} mm³ | "
                    f"Centroid: ({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f}) | "
                    f"Bounds: [{b_min[0]:.1f}, {b_min[1]:.1f}, {b_min[2]:.1f}] to [{b_max[0]:.1f}, {b_max[1]:.1f}, {b_max[2]:.1f}]"
                )

    if result.ui_controls:
        lines.append(f"  * UI Dry-Run: {len(result.ui_controls)} controls registered")

    if result.warnings:
        for w in result.warnings:
            lines.append(f"  ! Warning: {w}")

    if result.errors:
        for e in result.errors:
            lines.append(f"  X Error: {e.strip()}")

    return "\n".join(lines)


from cad.version import __version__



def main(argv: Optional[List[str]] = None) -> int:
    """CLI Entrypoint for cad check / cad validate."""
    parser = argparse.ArgumentParser(
        prog="cad-check",
        description="Headless 3D CAD Scene Validator & Geometry Health Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  # Validate scene file with structured JSON summary
  cad-check scenes/parametric_demo.py --json

  # Validate in-memory Python scene code string (zero files created on disk)
  cad-check --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --json

  # Read in-memory scene from standard input
  cat my_scene.py | cad-check --code - --strict

  # Validate all scenes with strict watertight/manifold enforcement
  cad-check --all --strict

  # Headlessly test parameter overrides
  cad-check scenes/parametric_demo.py --param "plate_length=120"

  # Detect internal enclosed cavities and trapped void spaces
  cad-check scenes/housing.py --cavities --json

  # Detect cavities using exact Manifold3D decomposition with auto-capping
  cad-check scenes/housing.py --cavities --cavity-algorithm manifold --auto-cap --cavity-max-z 16.0

  # Detect cavities using smooth linear ruled surface slicing
  cad-check scenes/organic_shell.py --cavities --cavity-algorithm linear_slice --cavity-step 0.4
"""
    )
    parser.add_argument(
        "-v", "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit."
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to a scene file (.py), scene name, or directory to validate."
    )
    parser.add_argument(
        "--code",
        type=str,
        default=None,
        help="In-memory Python scene code string, or '-' to read from standard input."
    )
    parser.add_argument(
        "-a", "--all",
        action="store_true",
        help="Validate all scenes in workspace scenes directory."
    )
    parser.add_argument(
        "-d", "--scenes-dir",
        type=str,
        default=None,
        help="Directory to scan for scene files (overrides workspace config)."
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD workspace configuration (.cadrc, cad.config.json, pyproject.toml)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Direct path to configuration file (.cadrc, .json, .toml)."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in machine-parseable structured JSON format."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any warnings (watertight/manifold/bed limits) are found."
    )
    parser.add_argument(
        "--details", "--detailed",
        dest="details",
        action="store_true",
        help="Include exact coordinates/bounds of open/non-manifold edges, shell breakdown, and per-child topology."
    )
    parser.add_argument(
        "--bed",
        type=str,
        default=None,
        help="Target 3D printer bed envelope preset or dimensions (e.g. 'bambu', 'prusa', '250x210x220')."
    )
    parser.add_argument(
        "--param", "-p",
        action="append",
        default=[],
        help="Test parameter override in format 'key=val' or JSON string '{\"key\": val}'."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable step-by-step diagnostic tracing and verbose error stacks."
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Alias for --debug."
    )
    parser.add_argument(
        "--capabilities", "--caps",
        action="store_true",
        help="Display installed optional capabilities (e.g. Blender, Remesh) and exit."
    )
    parser.add_argument(
        "--cavities", "--detect-cavities",
        action="store_true",
        dest="cavities",
        help="Analyze and detect internal enclosed hollow spaces / cavities."
    )
    parser.add_argument(
        "--cavity-min-vol",
        type=float,
        default=50.0,
        help="Minimum cavity volume in mm³ to consider (default: 50.0 mm³)."
    )
    parser.add_argument(
        "--cavity-axis",
        type=str,
        default="Z",
        choices=["X", "Y", "Z"],
        help="Slicing axis for layer-based cavity detection (default: 'Z')."
    )
    parser.add_argument(
        "--cavity-algorithm", "--cavity-algo",
        dest="cavity_algorithm",
        type=str,
        default="manifold",
        choices=["manifold", "linear_slice", "step_slice"],
        help="Algorithm for cavity detection: 'manifold' (analytical B-Rep decomposition), "
             "'linear_slice' (smooth ruled lofts), or 'step_slice' (staircase extrusion). Default: 'manifold'."
    )
    parser.add_argument(
        "--auto-cap",
        dest="cavity_auto_cap",
        action="store_true",
        default=False,
        help="Automatically cap boundary openings at max-z/min-z with bounding cylinders in manifold cavity mode."
    )
    parser.add_argument(
        "--no-auto-cap",
        dest="cavity_auto_cap",
        action="store_false",
        help="Disable auto-capping of boundary openings (requires watertight enclosed voids or custom hole seals)."
    )
    parser.add_argument(
        "--cavity-max-z", "--max-coord",
        dest="cavity_max_coord",
        type=float,
        default=None,
        help="Upper bound coordinate cutoff along cavity slicing axis (e.g. ceiling cutoff in mm)."
    )
    parser.add_argument(
        "--cavity-min-z", "--min-coord",
        dest="cavity_min_coord",
        type=float,
        default=None,
        help="Lower bound coordinate cutoff along cavity slicing axis in mm."
    )
    parser.add_argument(
        "--cavity-step",
        dest="cavity_step",
        type=float,
        default=0.5,
        help="Layer slicing distance step in mm for slice-based cavity detection (default: 0.5 mm)."
    )

    args = parser.parse_args(argv)

    if getattr(args, "capabilities", False):
        from cad.core.common import get_installed_capabilities
        caps = get_installed_capabilities()

        if args.json:
            print(json.dumps(caps, indent=2))
        else:
            if not caps:
                print("No optional capabilities installed.")
            else:
                print("=== Installed Optional Capabilities ===")
                for name, info in caps.items():
                    backend = info.get("backend") or "available"
                    ver = f" v{info['version']}" if info.get("version") else ""
                    print(f"  * {name.capitalize()}: {backend}{ver} - {info.get('description', '')}")
        return 0

    is_debug = bool(args.debug or args.trace)

    # Parse parameter overrides
    params_override: Dict[str, Any] = {}
    for p_str in args.param:
        if "=" in p_str:
            k, v = p_str.split("=", 1)
            try:
                params_override[k.strip()] = json.loads(v)
            except Exception:
                params_override[k.strip()] = v.strip()
        elif p_str.startswith("{"):
            try:
                params_override.update(json.loads(p_str))
            except Exception:
                pass

    results: List[SceneValidationResult] = []

    if args.code or args.target == "-":
        code_input = args.code if args.code else args.target
        code_str = sys.stdin.read() if code_input == "-" else code_input
        try:
            entry = load_scene_from_code(code_str, name="in_memory_scene")
            results = [validate_scene(
                entry,
                bed_spec=args.bed,
                params_override=params_override,
                config_dir=args.config_dir,
                config_file=args.config,
                debug=is_debug,
                check_cavities=args.cavities,
                cavity_min_vol=args.cavity_min_vol,
                cavity_axis=args.cavity_axis,
                cavity_algorithm=args.cavity_algorithm,
                cavity_auto_cap=args.cavity_auto_cap,
                cavity_max_coord=args.cavity_max_coord,
                cavity_min_coord=args.cavity_min_coord,
                cavity_step=args.cavity_step,
                details=args.details,
            )]
        except Exception as e:
            res = SceneValidationResult(
                scene_name="in_memory_scene",
                file_path=None,
                success=False,
                import_ok=False,
                instantiation_ok=False,
                model_eval_ok=False,
                ui_eval_ok=False,
                errors=[f"In-memory scene compilation failed: {e}"],
            )
            results = [res]
    elif args.all or (not args.target and not args.scenes_dir):
        results = validate_all_scenes(
            scenes_dir=args.scenes_dir,
            bed_spec=args.bed,
            config_dir=args.config_dir,
            config_file=args.config,
            debug=is_debug,
            check_cavities=args.cavities,
            cavity_min_vol=args.cavity_min_vol,
            cavity_axis=args.cavity_axis,
            cavity_algorithm=args.cavity_algorithm,
            cavity_auto_cap=args.cavity_auto_cap,
            cavity_max_coord=args.cavity_max_coord,
            cavity_min_coord=args.cavity_min_coord,
            cavity_step=args.cavity_step,
            details=args.details,
        )
    elif args.target:
        target_path = Path(args.target).expanduser().resolve()
        if target_path.is_dir():
            results = validate_all_scenes(
                scenes_dir=target_path,
                bed_spec=args.bed,
                config_dir=args.config_dir,
                config_file=args.config,
                debug=is_debug,
                check_cavities=args.cavities,
                cavity_min_vol=args.cavity_min_vol,
                cavity_axis=args.cavity_axis,
                cavity_algorithm=args.cavity_algorithm,
                cavity_auto_cap=args.cavity_auto_cap,
                cavity_max_coord=args.cavity_max_coord,
                cavity_min_coord=args.cavity_min_coord,
                cavity_step=args.cavity_step,
                details=args.details,
            )
        else:
            results = [validate_scene(
                args.target,
                bed_spec=args.bed,
                params_override=params_override,
                config_dir=args.config_dir,
                config_file=args.config,
                debug=is_debug,
                check_cavities=args.cavities,
                cavity_min_vol=args.cavity_min_vol,
                cavity_axis=args.cavity_axis,
                cavity_algorithm=args.cavity_algorithm,
                cavity_auto_cap=args.cavity_auto_cap,
                cavity_max_coord=args.cavity_max_coord,
                cavity_min_coord=args.cavity_min_coord,
                cavity_step=args.cavity_step,
                details=args.details,
            )]
    else:
        results = validate_all_scenes(
            scenes_dir=args.scenes_dir,
            bed_spec=args.bed,
            config_dir=args.config_dir,
            config_file=args.config,
            debug=is_debug,
            check_cavities=args.cavities,
            cavity_min_vol=args.cavity_min_vol,
            cavity_axis=args.cavity_axis,
            cavity_algorithm=args.cavity_algorithm,
            cavity_auto_cap=args.cavity_auto_cap,
            cavity_max_coord=args.cavity_max_coord,
            cavity_min_coord=args.cavity_min_coord,
            cavity_step=args.cavity_step,
            details=args.details,
        )

    total = len(results)
    passed = sum(1 for r in results if r.success)
    failed = total - passed
    has_warnings = any(len(r.warnings) > 0 for r in results)

    if args.json:
        output_data = {
            "total_checked": total,
            "passed": passed,
            "failed": failed,
            "has_warnings": has_warnings,
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(output_data, indent=2))
    else:
        print(f"=== CAD Scene Validator: Checked {total} scene(s) ===")
        for r in results:
            print(format_human_summary(r))
            print()
        print(f"Summary: {passed} passed, {failed} failed.")

    if failed > 0:
        return 1
    if args.strict and has_warnings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
