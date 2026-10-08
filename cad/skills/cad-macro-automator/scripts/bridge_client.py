#!/usr/bin/env python3
"""
bridge_client.py: Headless macro automation and REST/IPC client for CAD daemons.
Communicates with running CAD bridge servers, sends action commands, and audits telemetry.
"""

from __future__ import annotations
import argparse
import json
import sys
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
    parser.add_argument("command", choices=["status", "topology", "section", "fill-cavity", "solidify", "plug"], help="Action to execute")
    parser.add_argument("args", nargs="*", help="Optional arguments for the action")
    parser.add_argument("--close-holes", action="store_true", help="Close internal holes for fill-cavity")
    parser.add_argument("--flip", action="store_true", help="Flip section clipping plane normal")
    parser.add_argument("--plug-only", action="store_true", help="Return plug only without merging")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")

    args = parser.parse_args()
    base_url = f"http://{args.host}:{args.port}"

    if args.command == "status":
        res = send_request(f"{base_url}/status")
    elif args.command == "topology":
        res = send_request(f"{base_url}/analysis/topology")
    elif args.command == "section":
        axis = args.args[0] if len(args.args) > 0 else "Z"
        offset = float(args.args[1]) if len(args.args) > 1 else 0.0
        res = send_request(f"{base_url}/section", data={"axis": axis, "offset": offset, "flip": args.flip, "enabled": True}, method="POST")
    elif args.command in ("fill-cavity", "solidify", "plug"):
        target = args.args[0] if len(args.args) > 0 else None
        res = send_request(f"{base_url}/model/fill_cavity", data={"target": target, "close_holes": args.close_holes, "plug_only": args.plug_only}, method="POST")
    else:
        res = {"status": "unknown_command"}

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
