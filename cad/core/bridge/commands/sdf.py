"""Inspect Signed Distance Fields (SDF): stats, point probing, gradient flows, extrema, live config, and screenshots."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List

from .base import BridgeCommand, CommandContext


def _parse_points_spec(raw: str) -> List[List[float]]:
    """Parse either JSON coordinates or semicolon-separated 'x,y,z;x2,y2,z2' points."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty coordinate specification.")
    if text.startswith("["):
        parsed = json.loads(text)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], (int, float)):
            if len(parsed) != 3:
                raise ValueError(f"Expected 3 coordinates, got {len(parsed)}")
            return [[float(parsed[0]), float(parsed[1]), float(parsed[2])]]
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
            out: List[List[float]] = []
            for item in parsed:
                if not isinstance(item, list) or len(item) != 3:
                    raise ValueError(f"Each point must have 3 coordinates, got {item!r}")
                out.append([float(item[0]), float(item[1]), float(item[2])])
            return out
        raise ValueError("JSON points must be [x,y,z] or [[x,y,z], ...].")

    pts: List[List[float]] = []
    for chunk in text.split(";"):
        c = chunk.strip()
        if not c:
            continue
        parts = [float(p.strip()) for p in c.strip("[]() ").split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"Expected 3 coordinates 'x,y,z', got '{c}'")
        pts.append(parts)
    if not pts:
        raise ValueError(f"No valid 3D coordinates found in '{raw}'.")
    return pts


def _load_points_arg(inline: Any, points_file: Any) -> List[List[float]]:
    if points_file == "-" or inline == "-":
        raw = sys.stdin.read()
        return _parse_points_spec(raw)
    if points_file:
        raw = Path(str(points_file)).expanduser().read_text(encoding="utf-8")
        return _parse_points_spec(raw)
    if inline is not None:
        return _parse_points_spec(str(inline))
    raise ValueError("Provide 3D point(s) as 'x,y,z[;x2,y2,z2...]' or via --points-file <path|->.")


class SDFCommand(BridgeCommand):
    name = "sdf"
    aliases = ("sdf-inspect", "sdf-inspection")
    category = "Analysis & Operations"
    usage = (
        "sdf [status|stats|probe <x,y,z>|flows|extrema|minima|maxima|saddles|screenshot <out.png>|enable|disable|config]"
    )
    help = (
        "Inspect Signed Distance Fields: query stats, probe values/gradients/Hessians, "
        "trace gradient flows, find minima/maxima/saddles, configure live viewer overlay, or render SDF screenshots"
    )

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument("--object", dest="sdf_object", type=str, default=None, help="Target object name for SDF inspection")
        parser.add_argument(
            "--sdf-mode",
            dest="sdf_mode",
            type=str,
            default=None,
            help="SDF display mode (2d_slice, opaque_3d, transparent_3d, grid_points, streamlines, iso_opaque, iso_transparent, iso_wireframe)",
        )
        parser.add_argument("--sdf-res", dest="sdf_res", type=int, default=None, help="SDF 3D grid resolution (8..128)")
        parser.add_argument("--sdf-min", dest="sdf_min", type=float, default=None, help="SDF minimum display/filter value (mm)")
        parser.add_argument("--sdf-max", dest="sdf_max", type=float, default=None, help="SDF maximum display/filter value (mm)")
        parser.add_argument("--opacity", dest="opacity", type=float, default=None, help="SDF overlay opacity (0.02..1.0)")
        parser.add_argument(
            "--opaque-threshold",
            dest="opaque_threshold",
            type=float,
            default=None,
            help="SDF threshold (mm) below which transparent heatmap becomes fully opaque",
        )
        parser.add_argument("--iso-levels", dest="iso_levels", type=int, default=None, help="Number of isosurface or 2D contour levels (1..16)")
        parser.add_argument("--point-size", dest="point_size", type=float, default=None, help="SDF 3D grid point size in pixels (1..16)")
        parser.add_argument("--hessian-point-size", dest="hessian_point_size", type=float, default=None, help="Hessian minima marker size in pixels (1..20)")
        parser.add_argument("--stride", dest="stride", type=float, default=None, help="Voxel stride for streamlines or Hessian extrema (>= 0.5)")
        parser.add_argument("--max-steps", dest="max_steps", type=int, default=None, help="Max integration steps per SDF flow streamline")
        parser.add_argument("--max-paths", dest="max_paths", type=int, default=None, help="Max number of SDF flow trajectories to return")
        parser.add_argument("--max-points", dest="max_points", type=int, default=None, help="Max number of extrema points to return per category")
        parser.add_argument("--seeds", dest="seeds", type=str, default=None, help="Semicolon-separated 3D seed points 'x,y,z;...' for 'sdf flows'")
        parser.add_argument("--points-file", dest="points_file", type=str, default=None, help="JSON/CSV points file (or '-' for stdin) for 'sdf probe' or 'sdf flows'")
        parser.add_argument("--direction", dest="direction", type=str, default=None, help="Flow direction for 'sdf flows': 'descent' (to minima) or 'ascent' (to maxima)")
        parser.add_argument("--hessian", dest="hessian", action="store_true", help="Enable Hessian local minima overlay in SDF config/screenshot")
        parser.add_argument("--no-hessian", dest="no_hessian", action="store_true", help="Disable Hessian analysis in 'sdf probe' or overlay in 'sdf config'")
        parser.add_argument("--hide-mesh", dest="hide_mesh", action="store_true", help="Hide original mesh when rendering SDF inspection")
        parser.add_argument("--show-mesh", dest="show_mesh", action="store_true", help="Show original mesh in SDF inspection config")
        parser.add_argument("--no-slice-with-slicer", dest="no_slice_with_slicer", action="store_true", help="Do not slice 3D SDF inspection with the Live Slicer")
        parser.add_argument("--slice-axis", dest="slice_axis", type=str, default=None, help="Slice plane axis (X, Y, Z, -X, -Y, -Z) for 'sdf screenshot'")
        parser.add_argument("--slice-offset", dest="slice_offset", type=float, default=None, help="Slice plane offset (mm) for 'sdf screenshot'")
        parser.add_argument("--slice-flip", dest="slice_flip", action="store_true", help="Flip slice plane normal for 'sdf screenshot'")
        parser.add_argument("--no-cap", dest="no_cap", action="store_true", help="Disable slicing cap fill for 'sdf screenshot'")
        parser.add_argument("--view", dest="view", type=str, default=None, help="Camera view (iso, front, back, left, right, top, bottom, live) for 'sdf screenshot'")
        parser.add_argument("--width", dest="width", type=int, default=None, help="Image width in pixels for snapshot/screenshot")
        parser.add_argument("--height", dest="height", type=int, default=None, help="Image height in pixels for snapshot/screenshot")
        parser.add_argument("--render-mode", dest="render_mode", type=str, default=None, help="Render mode for snapshot/screenshot (e.g. 'Shaded', 'Wireframe', 'Shaded + Wireframe')")

    def _collect_config_fields(self, args: argparse.Namespace) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if getattr(args, "sdf_mode", None) is not None:
            payload["mode"] = str(args.sdf_mode)
        if getattr(args, "sdf_res", None) is not None:
            payload["resolution"] = int(args.sdf_res)
        if getattr(args, "sdf_min", None) is not None:
            payload["min_val"] = float(args.sdf_min)
        if getattr(args, "sdf_max", None) is not None:
            payload["max_val"] = float(args.sdf_max)
        if getattr(args, "opacity", None) is not None:
            payload["opacity"] = float(args.opacity)
        if getattr(args, "opaque_threshold", None) is not None:
            payload["opaque_threshold_enabled"] = True
            payload["opaque_threshold"] = float(args.opaque_threshold)
        if getattr(args, "iso_levels", None) is not None:
            payload["iso_levels"] = int(args.iso_levels)
        if getattr(args, "point_size", None) is not None:
            payload["point_size"] = float(args.point_size)
        if getattr(args, "hessian_point_size", None) is not None:
            payload["hessian_point_size"] = float(args.hessian_point_size)
        if getattr(args, "stride", None) is not None:
            payload["streamline_stride"] = float(args.stride)
        if getattr(args, "hessian", False):
            payload["show_hessian_minima"] = True
        elif getattr(args, "no_hessian", False):
            payload["show_hessian_minima"] = False
        if getattr(args, "hide_mesh", False):
            payload["hide_original_mesh"] = True
        elif getattr(args, "show_mesh", False):
            payload["hide_original_mesh"] = False
        if getattr(args, "no_slice_with_slicer", False):
            payload["slice_with_live_slicer"] = False
        return payload

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        sub = (getattr(args, "target", None) or "status").strip().lower()
        val = getattr(args, "value", None)
        as_json = bool(getattr(args, "json", False))
        obj_name = getattr(args, "sdf_object", None)

        # 1. Status / Stats (GET /sdf)
        if sub in ("status", "stats", "info"):
            params: Dict[str, str] = {}
            target_obj = obj_name or val
            if target_obj:
                params["target"] = str(target_obj)
            if getattr(args, "sdf_res", None) is not None:
                params["resolution"] = str(int(args.sdf_res))
            qs = f"?{urllib.parse.urlencode(params)}" if params else ""
            res = ctx.get_json(f"sdf/stats{qs}" if sub == "stats" else f"sdf{qs}")
            if as_json:
                print(json.dumps(res, indent=2))
            elif "error" in res:
                print(f"Error: {res['error']}")
            else:
                cfg = res.get("config")
                if cfg:
                    print(
                        f"SDF Config: enabled={cfg.get('enabled')} mode='{cfg.get('mode')}' "
                        f"res={cfg.get('resolution')} hessian={cfg.get('show_hessian_minima')}"
                    )
                st = res.get("stats")
                if st:
                    gmin = st.get("global_min", {})
                    gmax = st.get("global_max", {})
                    print(
                        f"SDF Stats [{st.get('target')}]: grid={st.get('grid_shape')} "
                        f"analytical={st.get('analytical_sdf')} "
                        f"range=[{gmin.get('value_mm')}, {gmax.get('value_mm')}] mm "
                        f"vol~{st.get('estimated_volume_mm3')} mm^3"
                    )
            return res

        # 2. Probe point(s) (POST /sdf/probe)
        if sub in ("probe", "sample", "query"):
            pts = _load_points_arg(val, getattr(args, "points_file", None))
            payload: Dict[str, Any] = {
                "points": pts,
                "include_hessian": not bool(getattr(args, "no_hessian", False)),
            }
            if obj_name:
                payload["target"] = str(obj_name)
            if getattr(args, "sdf_res", None) is not None:
                payload["resolution"] = int(args.sdf_res)
            res = ctx.send_command("sdf/probe", payload)
            if as_json:
                print(json.dumps(res, indent=2))
            elif "error" in res:
                print(f"Error: {res['error']}")
            else:
                print(f"SDF Probe [{res.get('target')}] ({res.get('count', 0)} point(s)):")
                for p in res.get("probes", []):
                    shape_s = f" shape={p['shape_type']}/{p['critical_type']}" if "shape_type" in p else ""
                    print(
                        f"  {p['point']} -> sdf={p['sdf_mm']:.4f} mm ({p['region']}) "
                        f"|grad|={p['gradient_norm']:.4f}{shape_s}"
                    )
            return res

        # 3. Gradient flows / streamlines (POST /sdf/flows)
        if sub in ("flows", "flow", "streamlines", "streamline"):
            payload = {}
            target_obj = obj_name or val
            if target_obj:
                payload["target"] = str(target_obj)
            if getattr(args, "seeds", None) or getattr(args, "points_file", None):
                payload["seeds"] = _load_points_arg(getattr(args, "seeds", None), getattr(args, "points_file", None))
            if getattr(args, "direction", None) is not None:
                payload["direction"] = str(args.direction)
            if getattr(args, "sdf_res", None) is not None:
                payload["resolution"] = int(args.sdf_res)
            if getattr(args, "stride", None) is not None:
                payload["stride"] = float(args.stride)
            if getattr(args, "max_steps", None) is not None:
                payload["max_steps"] = int(args.max_steps)
            if getattr(args, "sdf_min", None) is not None:
                payload["min_val"] = float(args.sdf_min)
            if getattr(args, "sdf_max", None) is not None:
                payload["max_val"] = float(args.sdf_max)
            if getattr(args, "max_paths", None) is not None:
                payload["max_paths"] = int(args.max_paths)
            res = ctx.send_command("sdf/flows", payload)
            if as_json:
                print(json.dumps(res, indent=2))
            elif "error" in res:
                print(f"Error: {res['error']}")
            else:
                print(
                    f"SDF Flows [{res.get('target')}] ({res.get('direction')}): "
                    f"{res.get('count', 0)} trajectory(s)"
                )
            return res

        # 4. Extrema: minima / maxima / saddles (POST /sdf/extrema)
        if sub in ("extrema", "minima", "maxima", "saddles", "critical"):
            kind = "all" if sub in ("extrema", "critical") else sub
            payload = {"kind": kind}
            target_obj = obj_name or val
            if target_obj:
                payload["target"] = str(target_obj)
            if getattr(args, "sdf_res", None) is not None:
                payload["resolution"] = int(args.sdf_res)
            if getattr(args, "stride", None) is not None:
                payload["stride"] = float(args.stride)
            if getattr(args, "sdf_min", None) is not None:
                payload["min_val"] = float(args.sdf_min)
            if getattr(args, "sdf_max", None) is not None:
                payload["max_val"] = float(args.sdf_max)
            if getattr(args, "max_points", None) is not None:
                payload["max_points"] = int(args.max_points)
            res = ctx.send_command("sdf/extrema", payload)
            if as_json:
                print(json.dumps(res, indent=2))
            elif "error" in res:
                print(f"Error: {res['error']}")
            else:
                gmin = res.get("global_min", {})
                gmax = res.get("global_max", {})
                print(
                    f"SDF Extrema [{res.get('target')}]: "
                    f"global_min={gmin.get('value_mm')} @ {gmin.get('position')}, "
                    f"global_max={gmax.get('value_mm')} @ {gmax.get('position')} | "
                    f"minima={res.get('minima_count', 0)}, maxima={res.get('maxima_count', 0)}, "
                    f"saddles={res.get('saddles_count', 0)}"
                )
            return res

        # 5. SDF Screenshot (POST /sdf/screenshot)
        if sub in ("screenshot", "snapshot", "render"):
            if not val:
                raise ValueError("sdf screenshot requires an output file path, e.g. 'sdf screenshot out.png'")
            payload = self._collect_config_fields(args)
            payload["filepath"] = str(val)
            if obj_name:
                payload["target"] = str(obj_name)
            if getattr(args, "view", None) is not None:
                payload["view"] = str(args.view)
            if getattr(args, "width", None) is not None:
                payload["width"] = int(args.width)
            if getattr(args, "height", None) is not None:
                payload["height"] = int(args.height)
            if getattr(args, "render_mode", None) is not None:
                payload["render_mode"] = str(args.render_mode)
            if getattr(args, "slice_axis", None) is not None:
                payload["slice_axis"] = str(args.slice_axis)
            if getattr(args, "slice_offset", None) is not None:
                payload["slice_offset"] = float(args.slice_offset)
            if getattr(args, "slice_flip", False):
                payload["slice_flip"] = True
            if getattr(args, "no_cap", False):
                payload["cap"] = False
            res = ctx.send_command("sdf/screenshot", payload)
            if as_json:
                print(json.dumps(res, indent=2))
            elif "error" in res:
                print(f"Error: {res['error']}")
            else:
                print(
                    f"SDF Screenshot saved: {res.get('filepath')} "
                    f"({res.get('width')}x{res.get('height')}, mode='{res.get('mode')}', view='{res.get('view')}')"
                )
            return res

        # 6. Enable / Disable / Configure live SDF inspection (POST /sdf/config)
        if sub in ("enable", "on", "disable", "off", "config", "configure", "set"):
            payload = self._collect_config_fields(args)
            if sub in ("enable", "on"):
                payload["enabled"] = True
                if val and "mode" not in payload:
                    payload["mode"] = str(val)
            elif sub in ("disable", "off"):
                payload["enabled"] = False
            elif val and "mode" not in payload:
                payload["mode"] = str(val)
            res = ctx.send_command("sdf/config", payload)
            if as_json:
                print(json.dumps(res, indent=2))
            elif "error" in res:
                print(f"Error: {res['error']}")
            else:
                print(f"SDF Config updated: {res.get('updated')}")
            return res

        raise ValueError(
            f"Unknown sdf subcommand '{sub}'. Expected one of: "
            "status, stats, probe, flows, extrema, minima, maxima, saddles, screenshot, enable, disable, config."
        )
