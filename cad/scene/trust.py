"""
Central Trusted Project Folder registry, broad-path guardrails, and Windows
Mark-of-the-Web (``Zone.Identifier``) detection.

Trust state is NEVER stored inside project folders (so downloaded archives cannot
self-trust). All trusted project folders still execute inside the OS sandbox,
scoped strictly to their own folder.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cad.core.common.paths import CADPaths


SENSITIVE_DIR_NAMES = frozenset({
    "downloads",
    "desktop",
    "documents",
    "my documents",
    "pictures",
    "videos",
    "music",
    "appdata",
    "temp",
    "tmp",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "users",
    "system32",
})

SENSITIVE_CHILD_MARKERS = frozenset({
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".azure",
    ".gcloud",
})


def get_trust_registry_path() -> Path:
    """Return the central, host-owned path to the Trusted Project Folder registry."""
    return CADPaths.trust_registry_path()


def _norm_path(p: Path) -> str:
    return os.path.normcase(os.path.abspath(str(p.resolve())))


def validate_trustable_directory(directory: Path) -> Path:
    """
    Validate that ``directory`` is a safe, dedicated project directory that may be trusted.
    Raises ``ValueError`` for filesystem roots, home dir, Downloads/Desktop/Documents, or
    directories containing sensitive credential subfolders.

    Args:
        directory: Path to a project directory.
    """
    resolved = directory.resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"Directory does not exist: {resolved}")

    # Reject drive / filesystem roots (e.g. C:\ or /)
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to trust filesystem root directory: {resolved}")

    home = Path.home().resolve()
    if _norm_path(resolved) == _norm_path(home):
        raise ValueError(f"Refusing to trust user home directory: {resolved}")

    # Reject standard broad user/system folders (e.g. ~/Downloads, ~/Desktop, C:\Windows)
    if resolved.name.lower() in SENSITIVE_DIR_NAMES:
        if resolved.parent == home or resolved.parent == resolved.parent.parent:
            raise ValueError(
                f"Refusing to trust broad system/user directory '{resolved}'. "
                "Create a dedicated project subfolder (e.g. `cad project init ./my_project`)."
            )

    # Reject any directory directly containing sensitive credential folders
    for marker in SENSITIVE_CHILD_MARKERS:
        if (resolved / marker).exists():
            raise ValueError(
                f"Refusing to trust directory '{resolved}' because it contains sensitive folder '{marker}'."
            )

    return resolved


def _load_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    reg_path = registry_path or get_trust_registry_path()
    if not reg_path.exists():
        return {"version": 1, "trusted_projects": []}
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("trusted_projects"), list):
            return data
    except Exception:
        pass
    return {"version": 1, "trusted_projects": []}


def _save_registry(data: Dict[str, Any], registry_path: Optional[Path] = None) -> None:
    reg_path = registry_path or get_trust_registry_path()
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = CADPaths.temp_file_for(reg_path)
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(reg_path)


def list_trusted_projects(registry_path: Optional[Path] = None) -> List[Path]:
    """
    Return all registered Trusted Project Folder paths from the host trust registry.

    Args:
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    data = _load_registry(registry_path)
    result: List[Path] = []
    for entry in data.get("trusted_projects", []):
        if isinstance(entry, str) and entry.strip():
            result.append(Path(entry))
    return result


def add_trusted_project(directory: Path, registry_path: Optional[Path] = None) -> Path:
    """
    Validate and register ``directory`` as a Trusted Project Folder.

    Args:
        directory: Path to a project directory.
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    resolved = validate_trustable_directory(directory)
    data = _load_registry(registry_path)
    entries = list(data.get("trusted_projects", []))
    norm_target = _norm_path(resolved)
    if not any(_norm_path(Path(e)) == norm_target for e in entries if isinstance(e, str)):
        entries.append(str(resolved))
    data["trusted_projects"] = entries
    _save_registry(data, registry_path)
    return resolved


def remove_trusted_project(directory: Path, registry_path: Optional[Path] = None) -> bool:
    """
    Remove ``directory`` from the Trusted Project Folder registry.

    Args:
        directory: Path to a project directory.
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    resolved = directory.resolve()
    norm_target = _norm_path(resolved)
    data = _load_registry(registry_path)
    entries = list(data.get("trusted_projects", []))
    filtered = [e for e in entries if not (isinstance(e, str) and _norm_path(Path(e)) == norm_target)]
    removed = len(filtered) != len(entries)
    if removed:
        data["trusted_projects"] = filtered
        _save_registry(data, registry_path)
    return removed


def find_trusted_project_root(target_path: Path, registry_path: Optional[Path] = None) -> Optional[Path]:
    """
    If ``target_path`` resides inside a registered Trusted Project Folder,
    return the most specific (deepest) trusted project root; otherwise ``None``.

    Args:
        target_path: Path to a file or directory to check against registered Trusted Project Folders.
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    resolved = target_path.resolve()
    norm_target = _norm_path(resolved)
    best: Optional[Path] = None
    best_len = -1
    for root in list_trusted_projects(registry_path):
        try:
            root_res = root.resolve()
        except Exception:
            continue
        norm_root = _norm_path(root_res)
        prefix = norm_root if norm_root.endswith(os.sep) else (norm_root + os.sep)
        if norm_target == norm_root or norm_target.startswith(prefix):
            if len(norm_root) > best_len:
                best = root_res
                best_len = len(norm_root)
    return best


def has_mark_of_the_web(file_path: Path) -> bool:
    """
    Detect Windows Mark of the Web (NTFS ``Zone.Identifier`` stream with ``ZoneId >= 3``).
    Returns False on non-Windows or if the file has no internet download marker.

    Args:
        file_path: Path to a scene file, asset file, or config file.
    """
    if sys.platform != "win32":
        return False
    ads_path = f"{file_path.resolve()}:Zone.Identifier"
    try:
        with open(ads_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(1024)
        for line in content.splitlines():
            line_s = line.strip()
            if line_s.lower().startswith("zoneid="):
                zone_id = int(line_s.split("=", 1)[1].strip())
                return zone_id >= 3
    except (OSError, ValueError):
        return False
    return False


__all__ = [
    "SENSITIVE_DIR_NAMES",
    "SENSITIVE_CHILD_MARKERS",
    "get_trust_registry_path",
    "validate_trustable_directory",
    "list_trusted_projects",
    "add_trusted_project",
    "remove_trusted_project",
    "find_trusted_project_root",
    "has_mark_of_the_web",
]
