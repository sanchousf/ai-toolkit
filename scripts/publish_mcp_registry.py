#!/usr/bin/env python3
"""
Validate and publish MCP server manifests (`server.json`) to the Official MCP Registry.

Designed for CI/CD (`.github/workflows/release.yml`) after PyPI publishing:
1. Validates each manifest with `mcp-publisher validate`.
2. Checks if the exact `(name, version)` is already live on the Official MCP Registry
   (skipping cleanly so multi-package releases where only one subproject bumped remain idempotent).
3. Polls PyPI JSON metadata until the target package version and its `mcp-name:` ownership
   marker are visible (avoiding PyPI CDN propagation races).
4. Publishes the manifest with `mcp-publisher publish`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REGISTRY_BASE_URL = "https://registry.modelcontextprotocol.io"
PYPI_BASE_URL = "https://pypi.org"


def _fetch_json(url: str, timeout: float = 10.0) -> Optional[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "ai-toolkit-mcp-publisher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def is_already_published(
    server_name: str,
    version: str,
    *,
    fetch_json: Callable[[str], Optional[dict[str, Any]]] = _fetch_json,
    registry_base_url: str = REGISTRY_BASE_URL,
) -> bool:
    """Return True if ``(server_name, version)`` already exists in the Official MCP Registry."""
    quoted = urllib.parse.quote(server_name, safe="")
    url = f"{registry_base_url.rstrip('/')}/v0/servers?search={quoted}"
    try:
        data = fetch_json(url)
    except Exception as exc:
        print(f"[WARN] Could not query MCP Registry for {server_name}@{version}: {exc}", file=sys.stderr)
        return False

    if not isinstance(data, dict):
        return False

    servers = data.get("servers") or []
    for entry in servers:
        if not isinstance(entry, dict):
            continue
        srv = entry.get("server") if isinstance(entry.get("server"), dict) else entry
        if srv.get("name") == server_name and srv.get("version") == version:
            return True
    return False


def wait_for_pypi_package(
    identifier: str,
    version: str,
    server_name: str,
    *,
    timeout_seconds: float = 90.0,
    poll_interval: float = 5.0,
    fetch_json: Callable[[str], Optional[dict[str, Any]]] = _fetch_json,
    sleep_fn: Callable[[float], None] = time.sleep,
    pypi_base_url: str = PYPI_BASE_URL,
) -> bool:
    """Poll PyPI until ``identifier==version`` is indexed and contains ``mcp-name: <server_name>``."""
    url = f"{pypi_base_url.rstrip('/')}/pypi/{identifier}/{version}/json"
    marker = f"mcp-name: {server_name}"
    deadline = time.monotonic() + max(0.0, timeout_seconds)

    while True:
        try:
            data = fetch_json(url)
        except Exception as exc:
            print(f"[WARN] PyPI query error for {identifier}=={version}: {exc}", file=sys.stderr)
            data = None

        if isinstance(data, dict):
            info = data.get("info") or {}
            description = str(info.get("description") or "")
            if marker in description:
                print(f"[OK] PyPI metadata ready for {identifier}=={version} (ownership marker verified).")
                return True
            print(
                f"[WAIT] {identifier}=={version} is on PyPI, but ownership marker '{marker}' not yet visible...",
                flush=True,
            )
        else:
            print(f"[WAIT] Waiting for {identifier}=={version} to appear on PyPI...", flush=True)

        if time.monotonic() >= deadline:
            return False
        sleep_fn(poll_interval)


def _default_run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True)


def publish_manifest(
    manifest_path: Path,
    *,
    publisher_bin: str = "mcp-publisher",
    timeout_seconds: float = 90.0,
    poll_interval: float = 5.0,
    dry_run: bool = False,
    fetch_json: Callable[[str], Optional[dict[str, Any]]] = _fetch_json,
    run_cmd: Callable[[list[str]], subprocess.CompletedProcess[str]] = _default_run_cmd,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Validate and publish a single ``server.json`` manifest. Returns status string."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    server_name = str(manifest["name"])
    version = str(manifest["version"])
    packages = manifest.get("packages") or []

    print(f"=== MCP Registry: {server_name}@{version} ({manifest_path}) ===", flush=True)

    # 1. Validate manifest locally via mcp-publisher
    val_res = run_cmd([publisher_bin, "validate", str(manifest_path)])
    if val_res.returncode != 0:
        raise RuntimeError(
            f"mcp-publisher validate failed for {manifest_path}:\n{val_res.stdout}\n{val_res.stderr}"
        )

    # 2. Skip if exact version is already published
    if is_already_published(server_name, version, fetch_json=fetch_json):
        print(f"[SKIP] {server_name}@{version} is already published on the Official MCP Registry.")
        return "skipped"

    # 3. Verify PyPI package propagation before publishing
    for pkg in packages:
        if pkg.get("registryType") == "pypi":
            identifier = str(pkg["identifier"])
            pkg_version = str(pkg["version"])
            ready = wait_for_pypi_package(
                identifier,
                pkg_version,
                server_name,
                timeout_seconds=timeout_seconds,
                poll_interval=poll_interval,
                fetch_json=fetch_json,
                sleep_fn=sleep_fn,
            )
            if not ready:
                raise RuntimeError(
                    f"Timed out waiting for PyPI package {identifier}=={pkg_version} "
                    f"with ownership marker 'mcp-name: {server_name}'."
                )

    if dry_run:
        print(f"[DRY-RUN] Would run: {publisher_bin} publish {manifest_path}")
        return "dry-run"

    # 4. Publish to Official MCP Registry
    pub_res = run_cmd([publisher_bin, "publish", str(manifest_path)])
    combined = f"{pub_res.stdout}\n{pub_res.stderr}".strip()
    if pub_res.returncode != 0:
        lower = combined.lower()
        if "already exists" in lower or "already published" in lower or "409" in lower:
            print(f"[SKIP] {server_name}@{version} already exists in the Official MCP Registry.")
            return "skipped"
        raise RuntimeError(f"mcp-publisher publish failed for {manifest_path}:\n{combined}")

    if combined:
        print(combined)
    print(f"[SUCCESS] Published {server_name}@{version} to the Official MCP Registry.")
    return "published"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and publish server.json manifests to the Official MCP Registry."
    )
    parser.add_argument(
        "manifests",
        nargs="+",
        type=Path,
        help="Path(s) to server.json manifest file(s).",
    )
    parser.add_argument(
        "--publisher",
        default="mcp-publisher",
        help="Path to the mcp-publisher executable (default: mcp-publisher).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Max seconds to wait for PyPI propagation per package (default: 90).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between PyPI propagation checks (default: 5).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and check PyPI/registry state without publishing.",
    )
    args = parser.parse_args(argv)

    for path in args.manifests:
        publish_manifest(
            path,
            publisher_bin=args.publisher,
            timeout_seconds=args.timeout,
            poll_interval=args.poll_interval,
            dry_run=args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
