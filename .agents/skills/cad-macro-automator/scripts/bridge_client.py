#!/usr/bin/env python3
"""
bridge_client.py: Headless macro automation and REST/IPC client for CAD daemons.
Communicates with running CAD bridge servers, sends action commands, and audits telemetry.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import urllib.request
import urllib.parse
import urllib.error


def send_request(url: str, data: dict = None, method: str = "GET", timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, method=method)
    req.add_header("User-Agent", "CADMacroAutomator/1.0")
    if data is not None:
        req.add_header("Content-Type", "application/json")
        body = json.dumps(data).encode("utf-8")
    else:
        body = None

    try:
        with urllib.request.urlopen(req, data=body, timeout=timeout) as resp:
            content = resp.read().decode("utf-8")
            return json.loads(content)
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8")
        return {"status": "error", "code": e.code, "error": err_msg}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Headless IPC client for CAD bridge daemons.")
    parser.add_argument("--host", default="127.0.0.1", help="CAD daemon host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="CAD daemon port (default: 8765)")
    parser.add_argument(
        "command",
        choices=["status", "topology", "scenes", "section", "fill-cavity", "solidify", "plug", "export", "push-code"],
        help="Action to execute",
    )
    parser.add_argument("args", nargs="*", help="Optional positional arguments for the action")
    parser.add_argument("--close-holes", action="store_true", default=True, help="Close internal holes for fill-cavity")
    parser.add_argument("--flip", action="store_true", help="Flip section clipping plane normal")
    parser.add_argument("--plug-only", action="store_true", help="Return plug only without merging")
    parser.add_argument("--algorithm", choices=["manifold", "linear_slice", "step_slice"], default="manifold", help="Cavity algorithm")
    parser.add_argument("--auto-cap", dest="auto_cap", action="store_true", default=None, help="Auto-cap open boundaries")
    parser.add_argument("--no-auto-cap", dest="auto_cap", action="store_false", help="Disable boundary auto-capping")
    parser.add_argument("--axis", default="Z", choices=["Z", "X", "Y"], help="Cavity detection or slicing axis")
    parser.add_argument("--step", type=float, default=0.5, help="Slicing layer step in mm")
    parser.add_argument("--min-volume", "--min-vol", type=float, default=50.0, help="Minimum cavity volume in mm³")
    parser.add_argument("--min-z", "--min-coord", type=float, default=None, help="Lower boundary cutoff coordinate")
    parser.add_argument("--max-z", "--max-coord", type=float, default=None, help="Upper boundary cutoff coordinate")
    parser.add_argument("--buffer-overlap", type=float, default=0.5, help="Overlap buffer in mm")
    parser.add_argument("--format", default=None, help="Export format (stl, obj, glb, etc.)")
    parser.add_argument("--ascii", action="store_true", help="Export ASCII STL")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")

    args = parser.parse_args()
    base_url = f"http://{args.host}:{args.port}"

    if args.command == "status":
        res = send_request(f"{base_url}/status")
    elif args.command == "topology":
        res = send_request(f"{base_url}/analysis/topology")
    elif args.command == "scenes":
        res = send_request(f"{base_url}/scenes")
    elif args.command == "section":
        if args.args and args.args[0].lower() in ("clear", "reset", "off"):
            res = send_request(f"{base_url}/section", data={"action": "clear", "clear": True, "enabled": False}, method="POST")
        else:
            axis = args.args[0] if len(args.args) > 0 else args.axis
            offset = float(args.args[1]) if len(args.args) > 1 else 0.0
            res = send_request(f"{base_url}/section", data={"axis": axis, "offset": offset, "flip": args.flip, "enabled": True}, method="POST")
    elif args.command in ("fill-cavity", "solidify", "plug"):
        target = args.args[0] if len(args.args) > 0 else None
        is_plug_only = args.plug_only or (args.command == "plug")
        payload = {
            "target": target,
            "close_internal_holes": args.close_holes,
            "plug_only": is_plug_only,
            "algorithm": args.algorithm,
            "axis": args.axis,
            "step": args.step,
            "min_volume": args.min_volume,
            "buffer_overlap": args.buffer_overlap,
        }
        if args.auto_cap is not None:
            payload["auto_cap"] = args.auto_cap
        if args.min_z is not None:
            payload["min_coord"] = args.min_z
        if args.max_z is not None:
            payload["max_coord"] = args.max_z
        res = send_request(f"{base_url}/model/fill_cavity", data=payload, method="POST")
    elif args.command == "export":
        out_path = args.args[0] if len(args.args) > 0 else "export.stl"
        payload = {
            "file_path": out_path,
            "format": args.format,
            "ascii": args.ascii,
            "in_memory": out_path in ("memory", "-"),
        }
        res = send_request(f"{base_url}/export", data=payload, method="POST")
    elif args.command == "push-code":
        code_input = args.args[0] if len(args.args) > 0 else ""
        scene_name = args.args[1] if len(args.args) > 1 else "in_memory_scene"
        if code_input == "-":
            code_str = sys.stdin.read()
        elif "\n" not in code_input and (code_input.endswith(".py") or Path(code_input).exists()):
            code_str = Path(code_input).read_text(encoding="utf-8")
        else:
            code_str = code_input
        res = send_request(f"{base_url}/scene/code", data={"code": code_str, "name": scene_name}, method="POST")
    else:
        res = {"status": "unknown_command"}

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
