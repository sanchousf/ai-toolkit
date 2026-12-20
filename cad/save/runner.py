"""
Execution runner for headless CAD Save CLI commands (`cad-save`).

Resolves active commands (either explicit subcommand or inferred from legacy
flags), prepares the shared :class:`SaveContext` (scene discovery, instantiation,
parameter overrides, boolean/SDF merging, cavity solidification, exploded view,
auto-orientation), executes the command pipeline, and emits structured JSON
summaries when ``--json`` is enabled.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time as _t
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

from cad.core.analysis import find_optimal_print_orientation
from cad.core.common import (
    CADGeometryError,
    CADSceneError,
    ProgressManager,
    extract_location_from_exc,
)
from cad.core.geometry import CSGOperation, ObjectGroup, OriginMode, SimplifierBackend
from cad.core.modeling import MeshSimplifier
from cad.core.sdf import SDFGroup, merge_to_sdf_group
from cad.scene import discover_scenes, load_scene_from_code, resolve_scene

from .api import WORKSPACE_ROOT
from .cli_parser import parse_save_args
from .commands import SaveCommand, SaveContext, get_command_map


def _resolve_requested_commands(
    args: argparse.Namespace,
    command_map: Mapping[str, SaveCommand],
) -> List[SaveCommand]:
    """Determine which SaveCommand(s) should execute for the parsed CLI namespace."""
    explicit = getattr(args, "command", None)
    if explicit:
        handler = command_map.get(explicit)
        if handler is None:
            raise ValueError(f"Unknown save command: '{explicit}'")
        return [handler]

    selected: List[SaveCommand] = []
    if getattr(args, "list_scenes", False):
        if "scenes" in command_map:
            return [command_map["scenes"]]

    if getattr(args, "analyze_print", False) and "analyze" in command_map:
        selected.append(command_map["analyze"])

    target_export = getattr(args, "export_path", None) or getattr(args, "stl_path", None)
    in_memory_export = bool(
        getattr(args, "in_memory", False)
        or getattr(args, "stdout", False)
        or target_export == "-"
    )
    if (in_memory_export or target_export) and "export" in command_map:
        selected.append(command_map["export"])

    if getattr(args, "image_path", None) and "preview" in command_map:
        selected.append(command_map["preview"])

    return selected


def _prepare_model(args: argparse.Namespace, ctx: SaveContext) -> None:
    """Resolve scene, apply parameters & geometry preprocessing, and populate ``ctx.model``."""
    from cad.core.config import get_printer_bed

    is_debug = ctx.is_debug
    cfg = ctx.cfg

    if args.code:
        code_str = sys.stdin.read() if args.code == "-" else args.code
        try:
            entry = load_scene_from_code(code_str, name="in_memory_scene")
            ctx.scene_entries[entry.key] = entry
            scene_display_name = entry.display_name
        except Exception as e:
            loc = extract_location_from_exc(e)
            cad_err = CADSceneError(
                code=101,
                title="In-Memory Scene Compilation Failed",
                message=str(e),
                location=loc,
                original_exc=e,
            )
            if args.json:
                print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
            else:
                print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
            sys.exit(1)
    else:
        query = args.scene_file if args.scene_file else (args.scene or ctx.extra.get("default_scene"))
        try:
            scene_display_name, entry = resolve_scene(ctx.scene_entries, str(query) if query else None)
        except Exception as e:
            loc = extract_location_from_exc(e)
            cad_err = CADSceneError(
                code=100,
                title="Scene Resolution Failed",
                message=str(e),
                location=loc,
                hint="Check that the scene name is spelled correctly or that the .py file exists.",
                original_exc=e,
            )
            if args.json:
                print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
            else:
                print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
            sys.exit(1)

    ctx.scene_display_name = scene_display_name
    ctx.target_printer_bed = get_printer_bed(
        args.printer_bed, config_dir=args.config_dir, config_file=args.config
    )

    if not args.json:
        print(f"[INFO] Active Scene: {scene_display_name}", flush=True)
        print("[INFO] [1/4] Instantiating scene and loading geometry...", flush=True)

    if is_debug:
        print(f"[DEBUG] Instantiating scene '{scene_display_name}' via {entry.factory}...", flush=True)
    try:
        scene = entry.factory()
    except Exception as e:
        loc = extract_location_from_exc(e)
        cad_err = CADSceneError(
            code=101,
            title="Scene Instantiation Failed",
            message=f"Failed to instantiate scene '{scene_display_name}': {e}",
            location=loc,
            hint="Check the scene __init__ method or global variables in the scene file.",
            original_exc=e,
        )
        if args.json:
            print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
        else:
            print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
        sys.exit(1)

    if args.primitive:
        prim_list = args.primitive if isinstance(args.primitive, list) else [args.primitive]
        if hasattr(scene, "primitives"):
            matched_objs = []
            matched_p = None
            for item in prim_list:
                item_str = str(item).strip()
                matched_p = None
                for p in scene.primitives:
                    if item_str.lower() == p.lower() or item_str.lower() in p.lower():
                        matched_p = p
                        break
                if matched_p:
                    if scene.primitives[matched_p] is not None:
                        matched_objs.append(scene.primitives[matched_p])
                    else:
                        scene.current_type = matched_p
                        scene.construct_primitive_callback()
                        if scene.primitives[matched_p] is not None:
                            matched_objs.append(scene.primitives[matched_p])

            if len(matched_objs) == 1:
                scene.current_type = matched_p
                scene.model = matched_objs[0]
            elif len(matched_objs) > 1:
                scene.model = ObjectGroup(name="Combined_Primitives", objects=matched_objs)

    if getattr(args, "param", None):
        for raw_param in args.param:
            if "=" not in str(raw_param):
                continue
            k, v_str = str(raw_param).split("=", 1)
            k = k.strip()
            v_str = v_str.strip()
            val: Any = v_str
            if v_str.lower() in ("true", "false"):
                val = v_str.lower() == "true"
            else:
                try:
                    val = int(v_str)
                except ValueError:
                    try:
                        val = float(v_str)
                    except ValueError:
                        val = v_str
            if hasattr(scene, k):
                setattr(scene, k, val)
        if hasattr(scene, "construct_model"):
            scene.model = scene.construct_model()

    ctx.scene = scene

    if is_debug:
        print(f"[DEBUG] Evaluating scene.get_model() for '{scene_display_name}'...", flush=True)
    try:
        model = scene.get_model()
    except Exception as e:
        loc = extract_location_from_exc(e)
        cad_err = CADGeometryError(
            code=201,
            title="Geometry Evaluation Failed",
            message=f"Error evaluating 3D geometry in scene '{scene_display_name}': {e}",
            location=loc,
            hint="Inspect CSG boolean operations, primitive parameters, or mesh construction logic in get_model().",
            original_exc=e,
        )
        if args.json:
            print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
        else:
            print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
        sys.exit(1)

    if model is None:
        cad_err = CADSceneError(
            code=102,
            title="Empty Scene Model",
            message=f"Scene '{scene_display_name}' returned None from get_model().",
            hint="Ensure scene.get_model() returns a MeshObject, ObjectGroup, or CSG node.",
        )
        if args.json:
            print(json.dumps({"status": "error", "error": cad_err.to_dict()}, indent=2))
        else:
            print(cad_err.format_diagnostic(show_traceback=is_debug), file=sys.stderr)
        sys.exit(1)

    if not args.json:
        child_count = len(getattr(model, "children", []))
        comp_desc = f" ({child_count} components)" if child_count > 0 else ""
        print(f"[INFO] [2/4] Scene model ready: '{model.name}'{comp_desc}", flush=True)

    if is_debug:
        print(
            f"[DEBUG] Model ready: '{model.name}' ({model.face_count:,} faces, {model.vertex_count:,} vertices)",
            flush=True,
        )

    do_boolean_merge = (
        bool(args.boolean_merge)
        if args.boolean_merge is not None
        else bool(cfg.get("merge") or cfg.get("boolean_merge", False))
    )

    sdf_merge_op = None
    sdf_val = getattr(args, "sdf_merge", None) or getattr(args, "sdf_op", None)
    if sdf_val is not None:
        sdf_merge_op = CSGOperation.from_value(sdf_val)

    if do_boolean_merge:
        if not args.json:
            print("[INFO] [3/4] Merging scene objects via exact Manifold3D boolean union...", flush=True)
        t_m_start = _t.perf_counter()
        from cad.core.modeling.features import exact_mesh_merge

        model = exact_mesh_merge(model, name=f"{model.name}_Merged")
        t_m_dur = _t.perf_counter() - t_m_start
        if not args.json:
            print(
                f"[SUCCESS] [3/4] Exact boolean union complete in {t_m_dur:.2f}s: "
                f"{model.face_count:,} faces, {model.vertex_count:,} vertices.",
                flush=True,
            )
    elif sdf_merge_op is not None:
        if not args.json:
            print(f"[INFO] Putting scene objects into SDFGroup and merging via {sdf_merge_op.value.upper()}...")
        explicit_res = None
        voxel_sz = args.sdf_voxel_size
        if voxel_sz is None:
            cfg_vs = cfg.get("voxel_size") or cfg.get("sdf_voxel_size")
            if cfg_vs is not None:
                try:
                    voxel_sz = float(cfg_vs)
                except (ValueError, TypeError):
                    voxel_sz = 0.5
            else:
                voxel_sz = 0.5
        if args.sdf_res:
            res_str = str(args.sdf_res).lower().replace("mm", "").strip()
            if "x" in res_str:
                parts = res_str.split("x")
                try:
                    explicit_res = (int(parts[0]), int(parts[1]), int(parts[2]))
                except ValueError:
                    explicit_res = None
            else:
                try:
                    val_num = float(res_str)
                    if val_num.is_integer() and val_num >= 6:
                        explicit_res = int(val_num)
                    else:
                        voxel_sz = val_num
                except ValueError:
                    pass

        origin_mode = (
            OriginMode.from_value(args.sdf_origin_mode)
            if args.sdf_origin_mode
            else getattr(model, "origin_mode", OriginMode.GROUND)
        )
        backend = SimplifierBackend.from_value(args.sdf_backend)
        simplifier = MeshSimplifier(backend=backend) if args.sdf_simplify else None

        model = merge_to_sdf_group(
            model=model,
            op=sdf_merge_op,
            voxel_size=voxel_sz,
            resolution=explicit_res,
            k=args.sdf_k,
            simplify=args.sdf_simplify,
            simplifier=simplifier,
            origin_mode=origin_mode,
            chunk_size=args.sdf_chunk_size,
            workers=args.workers,
            name=f"{model.name}_SDF_Merged",
            verbose=not args.json,
            progress=ctx.progress,
        )

    min_xyz, max_xyz, size_xyz = model.bounding_box
    if not args.json:
        print(
            f"[INFO] Model: '{model.name}' | Triangles: {model.face_count:,} | Vertices: {model.vertex_count:,}\n"
            f"       Dimensions: {size_xyz[0]:.1f} x {size_xyz[1]:.1f} x {size_xyz[2]:.1f} mm\n"
            f"       Bounding Box: Min=[{min_xyz[0]:.1f}, {min_xyz[1]:.1f}, {min_xyz[2]:.1f}] "
            f"Max=[{max_xyz[0]:.1f}, {max_xyz[1]:.1f}, {max_xyz[2]:.1f}]"
        )

    if args.solidify:
        plug_idx_list = None
        if args.plug_indices:
            try:
                plug_idx_list = [int(x.strip()) for x in args.plug_indices.split(",") if x.strip()]
            except ValueError:
                print(
                    f"[WARNING] Invalid --plug-indices '{args.plug_indices}'. Expected comma-separated integers.",
                    file=sys.stderr,
                )

        from cad.core.analysis.topology import detect_hollow_spaces

        if not args.json:
            print(
                f"[INFO] Detecting enclosed cavities along {args.cavity_axis} axis "
                f"(min vol: {args.cavity_min_vol:.1f} mm³, algo: {args.cavity_algorithm}, auto_cap: {args.cavity_auto_cap})..."
            )
        cav_infos = detect_hollow_spaces(
            model,
            axis=args.cavity_axis,
            step=args.cavity_step,
            min_volume=args.cavity_min_vol,
            min_coord=args.cavity_min_coord,
            max_coord=args.cavity_max_coord,
            algorithm=args.cavity_algorithm,
            auto_cap=args.cavity_auto_cap,
        )
        if not cav_infos:
            if not args.json:
                print("[INFO] No enclosed cavities detected. Model remains unchanged.")
        else:
            if plug_idx_list is not None and len(plug_idx_list) > 0:
                sel_set = set(plug_idx_list)
                cav_infos = [c for c in cav_infos if c.index in sel_set]
            if not cav_infos:
                if not args.json:
                    print(f"[INFO] None of the selected cavity indices {plug_idx_list} matched detected cavities.")
            else:
                if not args.json:
                    print(f"[INFO] Plugging {len(cav_infos)} cavity/cavities into SDFGroup union...")
                plug_parts = [c.part for c in cav_infos]
                model = SDFGroup(
                    objects=[model] + plug_parts,
                    op=CSGOperation.UNION,
                    name=f"{getattr(model, 'name', 'Model')}_Solidified",
                )

    if args.explode_ratio is not None and hasattr(model, "set_exploded_ratio"):
        ratio = float(args.explode_ratio)
        if not args.json:
            print(f"[INFO] Applying assembly exploded-view ratio: {ratio:.2f}")
        model.set_exploded_ratio(ratio)

    if args.auto_orient:
        if not args.json:
            print(f"[INFO] Optimizing build plate orientation for printer bed '{ctx.target_printer_bed}'...")
        _, model, orient_report = find_optimal_print_orientation(model, bed_spec=ctx.target_printer_bed)
        if not args.json:
            print(f"[INFO] Optimal orientation selected. Overhang area: {orient_report.overhang_area_mm2:.1f} mm²")

    ctx.model = model
    ctx.min_xyz, ctx.max_xyz, ctx.size_xyz = model.bounding_box


def run_commands(
    args: argparse.Namespace,
    command_map: Optional[Mapping[str, SaveCommand]] = None,
) -> Any:
    """Execute the resolved `cad-save` command(s) for a parsed :class:`argparse.Namespace`."""
    from cad.core.config import load_workspace_config, resolve_scene_and_dirs

    commands = command_map if command_map is not None else get_command_map()
    cfg = load_workspace_config(config_dir=args.config_dir, config_file=args.config)
    is_debug = bool(args.debug or args.trace)

    scenes_dirs, default_sc = resolve_scene_and_dirs(
        scenes_dir=args.scenes_dir,
        scene=args.scene,
        config_dir=args.config_dir,
        config_file=args.config,
        default_dir=WORKSPACE_ROOT,
    )
    scenes_dir = scenes_dirs[0]

    scene_val = getattr(args, "scene", None)
    explicit_files: List[Path] = []
    if scene_val and (Path(scene_val).is_file() or str(scene_val).endswith(".py")):
        explicit_files = [Path(scene_val).resolve()]
    elif getattr(args, "scene_file", None):
        explicit_files = [Path(args.scene_file).resolve()]

    if not hasattr(args, "scene_file"):
        args.scene_file = str(explicit_files[0]) if explicit_files else None
    if not hasattr(args, "stl_path"):
        args.stl_path = getattr(args, "export_path", None)
    if not hasattr(args, "sdf_op"):
        args.sdf_op = getattr(args, "sdf_merge", None)

    is_stdout_stream = bool(
        getattr(args, "stdout", False)
        or getattr(args, "export_path", None) == "-"
        or getattr(args, "stl_path", None) == "-"
    )
    orig_stdout = sys.stdout
    if is_stdout_stream and not args.json:
        sys.stdout = sys.stderr

    scene_entries = discover_scenes(
        directories=[d for d in scenes_dirs if d.is_dir()],
        explicit_files=explicit_files,
    )
    if is_debug:
        dirs_display = ", ".join(str(d) for d in scenes_dirs)
        print(f"[DEBUG] Discovered {len(scene_entries)} scene(s) in {dirs_display}.")

    selected_commands = _resolve_requested_commands(args, commands)

    ctx = SaveContext(
        scenes_dirs=scenes_dirs,
        scenes_dir=scenes_dir,
        scene_entries=scene_entries,
        cfg=cfg,
        is_debug=is_debug,
        orig_stdout=orig_stdout,
        extra={"default_scene": default_sc},
    )

    try:
        # Handle discovery-only commands without loading a 3D model
        if selected_commands and not any(cmd.requires_model for cmd in selected_commands):
            results = [cmd.execute(args, ctx) for cmd in selected_commands]
            if getattr(args, "list_scenes", False) and not getattr(args, "command", None):
                sys.exit(0)
            return results[0] if len(results) == 1 else results

        with ProgressManager(description="OfficePlan Pipeline", enabled=args.progress and not args.json) as pm:
            ctx.progress = pm
            _prepare_model(args, ctx)
            results = [cmd.execute(args, ctx) for cmd in selected_commands]

        # Emit structured JSON summary for export/preview actions
        if args.json and (ctx.in_memory_export or ctx.exports):
            summary: dict[str, Any] = {
                "status": "success",
                "scene": ctx.scene_display_name,
                "model": ctx.model.name,
                "triangles": ctx.model.face_count,
                "vertices": ctx.model.vertex_count,
                "dimensions_mm": [round(float(x), 2) for x in ctx.size_xyz],
                "bounding_box": {
                    "min": [round(float(x), 2) for x in ctx.min_xyz],
                    "max": [round(float(x), 2) for x in ctx.max_xyz],
                },
                "exports": dict(ctx.exports),
            }
            if ctx.in_memory_export and ctx.exported_bytes is not None:
                fmt = ctx.export_format or "stl"
                summary["in_memory"] = True
                summary["format"] = fmt
                summary["size_bytes"] = len(ctx.exported_bytes)
                is_text = False
                try:
                    text_str = ctx.exported_bytes.decode("utf-8")
                    summary["data_text"] = text_str
                    is_text = True
                except UnicodeDecodeError:
                    pass
                summary["is_ascii"] = bool(getattr(args, "ascii_stl", False) or (is_text and fmt == "stl"))
                summary["is_text"] = is_text
                summary["data_base64"] = base64.b64encode(ctx.exported_bytes).decode("ascii")
            print(json.dumps(summary, indent=2))

        should_start_viewer = args.start_viewer
        if should_start_viewer is None:
            should_start_viewer = (not ctx.did_save_action) and (not args.json)

        if should_start_viewer and not args.json:
            from cad.view import SceneViewerApp

            app = SceneViewerApp(
                initial_scene=ctx.scene_display_name,
                scenes_dir=scenes_dir,
                scene_file=args.scene_file,
                debug=is_debug,
            )
            app.run()
        else:
            if not args.json and not (
                ctx.in_memory_export and (getattr(args, "stdout", False) or getattr(args, "export_path", None) == "-")
            ):
                print("[INFO] Done.")

        if ctx.in_memory_export and ctx.exported_bytes is not None:
            return ctx.exported_bytes
        if len(results) == 1 and getattr(args, "command", None):
            return results[0]
        return 0
    finally:
        sys.stdout = orig_stdout


def main(argv: Optional[Sequence[str]] = None) -> Any:
    """CLI entrypoint for `cad-save`."""
    command_map = get_command_map()
    args = parse_save_args(argv, command_map=command_map)
    from cad.scene.loader import set_sandbox_mode, set_sandbox_strict
    set_sandbox_mode(not bool(getattr(args, "unsafe_no_sandbox", False)))
    set_sandbox_strict(bool(getattr(args, "sandbox_strict", False)))
    return run_commands(args, command_map=command_map)
