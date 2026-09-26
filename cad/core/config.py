"""
Workspace Configuration Loader for CAD Tool.
Supports discovering and parsing workspace-level settings from .cadrc (JSON/TOML),
cad.config.json, or pyproject.toml ([tool.cad]).
"""

from __future__ import annotations
import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple

# Python 3.11+ tomllib with fallbacks
try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        try:
            from pip._vendor import tomli as tomllib
        except ImportError:
            tomllib = None


CONFIG_FILENAMES = (
    ".cadrc",
    "cad.config.json",
    "pyproject.toml",
)


def _parse_file(file_path: Path) -> Dict[str, Any]:
    """Parse JSON or TOML config file safely."""
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    # Try JSON first
    if file_path.suffix == ".json" or text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    # Try TOML
    if tomllib is not None and (file_path.suffix == ".toml" or "=" in text):
        try:
            data = tomllib.loads(text)
            if file_path.name == "pyproject.toml":
                return data.get("tool", {}).get("cad", {})
            return data
        except Exception:
            pass

    return {}


def load_workspace_config(
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Load and parse workspace configuration.

    Discovery Priority:
    1. Explicit config_file (or config_dir pointing to a file) is parsed directly.
    2. Explicit config_dir (directory) is scanned for .cadrc, cad.config.json, or pyproject.toml.
    3. Search upwards from start_path (or Path.cwd()) to the Git repository root.

    All relative directory paths (e.g. scenes_dir, export_dir) inside the configuration
    are resolved strictly relative to the directory containing the configuration file.
    """
    config_data: Dict[str, Any] = {}
    actual_config_dir: Optional[Path] = None

    # Priority 1: Explicit config_file
    if config_file:
        cf = Path(config_file).expanduser().resolve()
        if cf.is_file():
            config_data = _parse_file(cf)
            actual_config_dir = cf.parent

    # Priority 2: Explicit config_dir (can be a folder or direct file)
    elif config_dir:
        cd = Path(config_dir).expanduser().resolve()
        if cd.is_file():
            config_data = _parse_file(cd)
            actual_config_dir = cd.parent
        elif cd.is_dir():
            # Check specifically in the user-specified config directory
            for fname in CONFIG_FILENAMES:
                candidate = cd / fname
                if candidate.is_file():
                    parsed = _parse_file(candidate)
                    if parsed:
                        config_data = parsed
                        actual_config_dir = cd
                        break

    # Priority 3: Search upwards from start_path or cwd to repository boundary
    else:
        current = Path(start_path or Path.cwd()).resolve()
        if current.is_file():
            current = current.parent

        for parent in [current, *current.parents]:
            for fname in CONFIG_FILENAMES:
                candidate = parent / fname
                if candidate.is_file():
                    parsed = _parse_file(candidate)
                    if parsed:
                        config_data = parsed
                        actual_config_dir = parent
                        break
            if actual_config_dir is not None:
                break
            if (parent / ".git").exists():
                break

    result: Dict[str, Any] = {}
    if config_data:
        for k, v in config_data.items():
            norm_k = k.lower().replace("-", "_")
            result[norm_k] = v

    # Resolve paths strictly relative to the config file's directory
    if actual_config_dir is not None:
        result["_config_dir"] = str(actual_config_dir)
        for path_key in ("scenes_dir", "export_dir"):
            if path_key in result and isinstance(result[path_key], str):
                p = Path(result[path_key])
                if not p.is_absolute():
                    result[path_key] = str((actual_config_dir / p).resolve())

    return result


def resolve_scene_and_dir(
    scenes_dir: Optional[Union[str, Path]] = None,
    scene: Optional[str] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    default_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Optional[str]]:
    """
    Resolve effective scenes_dir and scene by checking:
    1. Explicit arguments (scenes_dir, scene).
    2. Workspace configuration (.cadrc, cad.config.json, pyproject.toml).
    3. Fallback to default_dir (or Path.cwd().resolve()).

    Returns:
        Tuple of (effective_scenes_dir: Path, effective_scene: Optional[str])
    """
    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)

    # 1. Resolve scenes_dir: explicit arg -> config -> default_dir -> cwd
    if scenes_dir:
        resolved_dir = Path(scenes_dir).expanduser().resolve()
    elif cfg.get("scenes_dir"):
        resolved_dir = Path(cfg["scenes_dir"]).expanduser().resolve()
    elif default_dir is not None:
        resolved_dir = Path(default_dir).expanduser().resolve()
    else:
        resolved_dir = Path.cwd().resolve()

    # 2. Resolve scene name: explicit arg -> config default_scene
    resolved_scene: Optional[str] = None
    if scene:
        resolved_scene = scene
    elif cfg.get("default_scene"):
        resolved_scene = cfg["default_scene"]

    return resolved_dir, resolved_scene


def get_bridge_port(
    cli_port: Optional[Union[int, str]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    default: int = 8765,
) -> int:
    """
    Resolve CollabBridge port by checking:
    1. Explicit CLI argument (cli_port).
    2. Workspace configuration (bridge_port, port, or bridge.port).
    3. Default fallback (8765).
    """
    if cli_port is not None:
        try:
            return int(cli_port)
        except (ValueError, TypeError):
            pass

    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)
    val = cfg.get("bridge_port") or cfg.get("port")
    if val is None and isinstance(cfg.get("bridge"), dict):
        val = cfg["bridge"].get("port")

    if val is not None:
        try:
            return int(val)
        except (ValueError, TypeError):
            pass

    return default


def resolve_scenes_dir(
    cli_scenes_dir: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Resolve target scenes directory checking CLI override, config file, then common defaults."""
    if cli_scenes_dir:
        return Path(cli_scenes_dir).expanduser().resolve()

    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)
    if cfg.get("scenes_dir"):
        return Path(cfg["scenes_dir"]).expanduser().resolve()

    # If explicit config_file was specified, check scenes folder relative to it without leaking to cwd
    if config_file:
        cf = Path(config_file).expanduser().resolve()
        parent_dir = cf.parent if cf.is_file() or cf.suffix else cf
        if (parent_dir / "scenes").is_dir():
            return parent_dir / "scenes"
        return None

    # If explicit config_dir was specified, check scenes folder inside it without leaking to cwd
    if config_dir:
        cd = Path(config_dir).expanduser().resolve()
        if cd.is_dir() and (cd / "scenes").is_dir():
            return cd / "scenes"
        return None

    # Heuristics: cwd / scenes, cwd / cad / scenes, package root / scenes
    cwd = Path.cwd().resolve()
    if (cwd / "scenes").is_dir():
        return cwd / "scenes"
    if (cwd / "cad" / "scenes").is_dir():
        return cwd / "cad" / "scenes"

    pkg_scenes = Path(__file__).resolve().parent.parent / "scenes"
    if pkg_scenes.is_dir():
        return pkg_scenes

    return None


WORKSPACE_CONFIG_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "CADWorkspaceConfig",
    "description": "Workspace-level configuration schema for sanchousf-ai-toolkit-cad.",
    "type": "object",
    "properties": {
        "$schema": {"type": "string"},
        "name": {
            "type": "string",
            "description": "Human-readable project name."
        },
        "version": {
            "type": "string",
            "description": "Project version string (e.g. '1.0.0')."
        },
        "description": {
            "type": "string",
            "description": "Short description of this CAD project."
        },
        "scenes_dir": {
            "type": "string",
            "default": "scenes",
            "description": "Directory containing .py CAD scene scripts (relative to project root)."
        },
        "default_scene": {
            "type": "string",
            "description": "Stem or class name of default scene to load automatically."
        },
        "units": {
            "type": "string",
            "enum": ["mm", "cm", "m", "in"],
            "default": "mm",
            "description": "Linear measurement units."
        },
        "export_dir": {
            "type": "string",
            "default": "output",
            "description": "Directory for headless 3D export files (.stl, .glb, etc.)."
        },
        "printer_bed": {
            "description": "Target 3D printer build envelope preset or dimensions (e.g. 'bambu', 'prusa', '300x300x300', or {width, depth, height}).",
            "oneOf": [
                {"type": "string"},
                {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                {
                    "type": "object",
                    "properties": {
                        "width": {"type": "number"},
                        "depth": {"type": "number"},
                        "height": {"type": "number"},
                        "name": {"type": "string"}
                    }
                }
            ],
            "default": "bambu"
        },
        "bridge_port": {
            "type": "integer",
            "default": 8765,
            "description": "TCP port for CollabBridge HTTP / REST IPC service."
        },
        "merge": {
            "type": "boolean",
            "default": False,
            "description": "Whether to perform exact Manifold3D boolean union merge on export by default."
        },
        "boolean_merge": {
            "type": "boolean",
            "default": False,
            "description": "Alias for merge (exact Manifold3D boolean union)."
        },
        "voxel_size": {
            "type": "number",
            "description": "Default voxel grid sampling size in millimeters for SDF meshing."
        },
        "sdf_voxel_size": {
            "type": "number",
            "description": "Alias for voxel_size in millimeters for SDF meshing."
        }
    }
}


def find_workspace_config_file(
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Find the exact path of the active workspace configuration file, if one exists."""
    if config_file:
        cf = Path(config_file).expanduser().resolve()
        if cf.is_file():
            return cf
        return None

    if config_dir:
        cd = Path(config_dir).expanduser().resolve()
        if cd.is_file():
            return cd
        if cd.is_dir():
            for fname in CONFIG_FILENAMES:
                candidate = cd / fname
                if candidate.is_file():
                    return candidate
            return None

    current = Path(start_path or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent

    for parent in [current, *current.parents]:
        for fname in CONFIG_FILENAMES:
            candidate = parent / fname
            if candidate.is_file():
                return candidate
        if (parent / ".git").exists():
            break

    return None


def get_default_scene(
    cli_scene: Optional[str] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Resolve default scene name or path checking CLI override then workspace config with zero-config auto-discovery."""
    if cli_scene:
        return cli_scene
    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)
    scene = cfg.get("default_scene")
    if scene:
        return scene

    # Zero-config heuristic: inspect discovered scenes directory
    s_dir = resolve_scenes_dir(config_dir=config_dir, config_file=config_file)
    if s_dir and s_dir.is_dir():
        py_files = sorted(s_dir.glob("*.py"))
        ignored_substrings = ("backup", "test", "err", "__", "check", "save", "view", "bridge", "remesh")
        candidates = [f for f in py_files if not any(sub in f.stem.lower() for sub in ignored_substrings)]
        if candidates:
            return candidates[0].stem
        non_dunder = [f for f in py_files if not f.stem.startswith("__")]
        if non_dunder:
            return non_dunder[0].stem

    return None


def get_printer_bed(
    cli_bed: Optional[str] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Union[str, Dict[str, Any], Sequence[float]]:
    """Resolve printer bed specifier checking CLI override, config file, then fallback to 'bambu'."""
    if cli_bed:
        return cli_bed
    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)
    return cfg.get("printer_bed") or cfg.get("print_bed") or "bambu"


