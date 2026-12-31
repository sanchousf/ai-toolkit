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
from typing import Dict, Any, List, Optional, Sequence, Union, Tuple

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


def _normalize_dir_entries(
    raw_value: Any,
    base_dir: Optional[Path] = None,
) -> List[Path]:
    """Normalize a single path or sequence of paths into deduplicated resolved Paths."""
    if raw_value is None:
        return []
    if isinstance(raw_value, (str, Path)):
        items: Sequence[Any] = [raw_value]
    elif isinstance(raw_value, (list, tuple)):
        items = raw_value
    else:
        return []

    resolved: List[Path] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, (str, Path)):
            continue
        text = str(item).strip()
        if not text:
            continue
        p = Path(text).expanduser()
        if base_dir is not None and not p.is_absolute():
            p = (base_dir / p).resolve()
        else:
            p = p.resolve()
        key = str(p)
        if key not in seen:
            seen.add(key)
            resolved.append(p)
    return resolved


def _extract_scenes_dirs_from_config(cfg: Dict[str, Any]) -> List[Path]:
    """Extract deduplicated resolved scene directories from config (``scenes_dir`` and/or ``scenes_dirs``)."""
    base_dir_raw = cfg.get("_config_dir")
    base_dir = Path(base_dir_raw) if base_dir_raw else None
    combined: List[Path] = []
    seen: set[str] = set()
    for key in ("scenes_dir", "scenes_dirs"):
        for p in _normalize_dir_entries(cfg.get(key), base_dir=base_dir):
            s = str(p)
            if s not in seen:
                seen.add(s)
                combined.append(p)
    return combined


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
            if path_key not in result:
                continue
            val = result[path_key]
            if isinstance(val, str):
                p = Path(val)
                if not p.is_absolute():
                    result[path_key] = str((actual_config_dir / p).resolve())
            elif path_key == "scenes_dir" and isinstance(val, (list, tuple)):
                result[path_key] = [
                    str(p) for p in _normalize_dir_entries(val, base_dir=actual_config_dir)
                ]
        if "scenes_dirs" in result:
            result["scenes_dirs"] = [
                str(p) for p in _normalize_dir_entries(result["scenes_dirs"], base_dir=actual_config_dir)
            ]

    return result


def resolve_scene_and_dirs(
    scenes_dir: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    scene: Optional[str] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    default_dir: Optional[Union[str, Path]] = None,
) -> Tuple[List[Path], Optional[str]]:
    """
    Resolve effective scene directories (one or more) and default scene by checking:
    1. Explicit arguments (``scenes_dir`` as single path or sequence, ``scene``).
    2. Workspace configuration (``scenes_dir`` / ``scenes_dirs`` in ``.cadrc``, ``cad.config.json``, ``pyproject.toml``).
    3. Fallback to ``[default_dir]`` (or ``[Path.cwd().resolve()]``).

    Returns:
        Tuple of ``(effective_scenes_dirs: List[Path], effective_scene: Optional[str])``
    """
    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)

    # 1. Resolve scenes_dirs: explicit arg -> config -> default_dir -> cwd
    explicit_dirs = _normalize_dir_entries(scenes_dir)
    if explicit_dirs:
        resolved_dirs = explicit_dirs
    else:
        cfg_dirs = _extract_scenes_dirs_from_config(cfg)
        if cfg_dirs:
            resolved_dirs = cfg_dirs
        elif default_dir is not None:
            resolved_dirs = [Path(default_dir).expanduser().resolve()]
        else:
            resolved_dirs = [Path.cwd().resolve()]

    # 2. Resolve scene name: explicit arg -> config default_scene
    resolved_scene: Optional[str] = None
    if scene:
        resolved_scene = scene
    elif cfg.get("default_scene"):
        resolved_scene = cfg["default_scene"]

    return resolved_dirs, resolved_scene


def resolve_scene_and_dir(
    scenes_dir: Optional[Union[str, Path]] = None,
    scene: Optional[str] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    default_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Optional[str]]:
    """
    Resolve primary effective scenes_dir and scene (backwards-compatible single-dir wrapper
    around :func:`resolve_scene_and_dirs`).
    """
    resolved_dirs, resolved_scene = resolve_scene_and_dirs(
        scenes_dir=scenes_dir,
        scene=scene,
        config_dir=config_dir,
        config_file=config_file,
        default_dir=default_dir,
    )
    return resolved_dirs[0], resolved_scene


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


def resolve_scenes_dirs(
    cli_scenes_dir: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> List[Path]:
    """Resolve all target scene directories checking CLI override, config file (``scenes_dir`` / ``scenes_dirs``), then common defaults."""
    explicit = _normalize_dir_entries(cli_scenes_dir)
    if explicit:
        return explicit

    cfg = load_workspace_config(config_dir=config_dir, config_file=config_file)
    cfg_dirs = _extract_scenes_dirs_from_config(cfg)
    if cfg_dirs:
        return cfg_dirs

    # If explicit config_file was specified, check scenes folder relative to it without leaking to cwd
    if config_file:
        cf = Path(config_file).expanduser().resolve()
        parent_dir = cf.parent if cf.is_file() or cf.suffix else cf
        if (parent_dir / "scenes").is_dir():
            return [parent_dir / "scenes"]
        return []

    # If explicit config_dir was specified, check scenes folder inside it without leaking to cwd
    if config_dir:
        cd = Path(config_dir).expanduser().resolve()
        if cd.is_dir() and (cd / "scenes").is_dir():
            return [cd / "scenes"]
        return []

    # Heuristics: cwd / scenes, cwd / cad / scenes, package root / scenes
    cwd = Path.cwd().resolve()
    if (cwd / "scenes").is_dir():
        return [cwd / "scenes"]
    if (cwd / "cad" / "scenes").is_dir():
        return [cwd / "cad" / "scenes"]

    pkg_scenes = Path(__file__).resolve().parent.parent / "scenes"
    if pkg_scenes.is_dir():
        return [pkg_scenes]

    return []


def resolve_scenes_dir(
    cli_scenes_dir: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Resolve primary target scenes directory (backwards-compatible single-dir wrapper around :func:`resolve_scenes_dirs`)."""
    dirs = resolve_scenes_dirs(
        cli_scenes_dir=cli_scenes_dir,
        config_dir=config_dir,
        config_file=config_file,
    )
    return dirs[0] if dirs else None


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
            "oneOf": [
                {"type": "string"},
                {"type": "array", "items": {"type": "string"}, "minItems": 1}
            ],
            "default": "scenes",
            "description": "Directory or list of directories containing .py CAD scene scripts (relative to project root)."
        },
        "scenes_dirs": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "List of directories containing .py CAD scene scripts (relative to project root)."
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

    # Zero-config heuristic: inspect discovered scenes directories
    s_dirs = resolve_scenes_dirs(config_dir=config_dir, config_file=config_file)
    ignored_substrings = ("backup", "test", "err", "__", "check", "save", "view", "bridge", "remesh")
    fallback_non_dunder: Optional[str] = None
    for s_dir in s_dirs:
        if not s_dir.is_dir():
            continue
        py_files = sorted(s_dir.glob("*.py"))
        candidates = [f for f in py_files if not any(sub in f.stem.lower() for sub in ignored_substrings)]
        if candidates:
            return candidates[0].stem
        if fallback_non_dunder is None:
            non_dunder = [f for f in py_files if not f.stem.startswith("__")]
            if non_dunder:
                fallback_non_dunder = non_dunder[0].stem
    return fallback_non_dunder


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


# ---------------- Layered Editor Settings (Built-in -> Global -> Workspace) ----------------

from cad.core.common.paths import CADPaths

WORKSPACE_SETTINGS_RELPATH = CADPaths.settings_relpath()

DEFAULT_EDITOR_SETTINGS: Dict[str, Any] = {
    # Viewport & Display
    "render_mode": "Shaded + Wireframe",
    "selection_highlight_mode": "AABB Box",
    "show_selection_badge": True,
    "show_grid": True,
    "show_axes": True,
    "show_bbox": True,
    "show_hud": True,
    "backface_culling": True,
    # Camera & Navigation
    "invert_x": True,
    "invert_y": True,
    "orbit_selected_object": True,
    "camera_speed_coef": 1.0,
    # Gizmo, Grid & Snapping
    "gizmo_space": "WORLD",
    "gizmo_snap_enabled": True,
    "gizmo_snap_step_translate": 5.0,
    "gizmo_snap_step_rotate_deg": 15.0,
    "grid_snap_enabled": True,
    "grid_plane": "XY (Ground)",
    "grid_elevation": 0.0,
    # Rigging & Skeleton
    "show_skeleton_gizmos": True,
    "show_bone_axes": False,
    "bone_max_distance": 0.0,
    "rig_mirror_x": False,
    "rig_recompute_weights_on_exit": False,
    # Scratchpad & Measurements
    "show_drawings": True,
    "scratchpad_eraser_radius_px": 14.0,
    "measure_snap_to_vertices": True,
    "measure_show_bbox_dims": False,
    # SDF Inspection
    "sdf_enabled": False,
    "sdf_mode": "2D Slice Heatmap + Contours",
    "sdf_slice_with_slicer": True,
    "sdf_hide_mesh": False,
    "sdf_min_val": None,
    "sdf_max_val": None,
    "sdf_opacity": 0.35,
    "sdf_opaque_threshold_enabled": False,
    "sdf_opaque_threshold": -2.0,
    "sdf_resolution": 28,
    "sdf_iso_levels": 4,
    "sdf_point_size": 4.0,
    "sdf_hessian_point_size": 7.0,
    "sdf_streamline_stride": 3.0,
    "sdf_show_hessian_minima": False,
    # Properties Panel Folded / Expanded Section States ({header_tag: bool})
    "panel_sections": {},
}


def get_global_settings_path() -> Path:
    """
    Resolve the cross-platform global user editor settings file path.
    Can be overridden via ``CAD_GLOBAL_CONFIG_DIR`` environment variable.
    """
    env_dir = os.environ.get("CAD_GLOBAL_CONFIG_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve() / "settings.json"

    if sys.platform == "win32":
        base = os.environ.get("APPDATA", "").strip()
        root = Path(base) if base else (Path.home() / "AppData" / "Roaming")
        return root / "ai-toolkit-cad" / "settings.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ai-toolkit-cad" / "settings.json"

    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(xdg) if xdg else (Path.home() / ".config")
    return root / "ai-toolkit-cad" / "settings.json"


def resolve_workspace_root(
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the active workspace root directory for storing ``.cad/settings.json``."""
    if config_file:
        cf = Path(config_file).expanduser().resolve()
        return cf.parent if (cf.is_file() or cf.suffix) else cf
    if config_dir:
        cd = Path(config_dir).expanduser().resolve()
        return cd.parent if cd.is_file() else cd

    found_cfg = find_workspace_config_file(start_path=start_path)
    if found_cfg is not None:
        return found_cfg.parent

    base = Path(start_path).expanduser().resolve() if start_path else Path.cwd().resolve()
    if base.is_file():
        base = base.parent
    return base


def get_workspace_settings_path(
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Path:
    """Return ``<workspace_root>/.cad/settings.json`` for the active workspace."""
    root = resolve_workspace_root(
        start_path=start_path,
        config_dir=config_dir,
        config_file=config_file,
    )
    return root / WORKSPACE_SETTINGS_RELPATH


def _read_json_dict(path: Path) -> Dict[str, Any]:
    """Safely read a JSON object file, returning ``{}`` if missing or invalid."""
    try:
        if not path.is_file():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        return dict(raw) if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_json_dict(path: Path, data: Dict[str, Any]) -> Path:
    """Atomically write a formatted JSON object file, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def load_global_editor_settings() -> Dict[str, Any]:
    """Load global user-wide editor default overrides."""
    return _read_json_dict(get_global_settings_path())


def load_workspace_editor_settings(
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load workspace-local editor settings from ``<workspace>/.cad/settings.json``."""
    ws_path = get_workspace_settings_path(
        start_path=start_path,
        config_dir=config_dir,
        config_file=config_file,
    )
    return _read_json_dict(ws_path)


def load_editor_settings(
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Load effective editor settings by layering:
      1. ``DEFAULT_EDITOR_SETTINGS`` (built-in defaults)
      2. Global user settings (``get_global_settings_path()``)
      3. Optional ``editor`` section in workspace config (``.cadrc`` / ``cad.config.json`` / ``pyproject.toml``)
      4. Workspace editor settings (``<workspace>/.cad/settings.json``)
    """
    def _merge_layer(target: Dict[str, Any], layer: Dict[str, Any]) -> None:
        for k, v in layer.items():
            if k == "panel_sections" and isinstance(v, dict):
                merged_sections = dict(target.get("panel_sections") or {})
                for sec_k, sec_v in v.items():
                    merged_sections[str(sec_k)] = bool(sec_v)
                target["panel_sections"] = merged_sections
            else:
                target[k] = v

    effective = dict(DEFAULT_EDITOR_SETTINGS)
    effective["panel_sections"] = dict(DEFAULT_EDITOR_SETTINGS.get("panel_sections") or {})
    _merge_layer(effective, load_global_editor_settings())

    ws_cfg = load_workspace_config(
        start_path=start_path,
        config_dir=config_dir,
        config_file=config_file,
    )
    editor_block = ws_cfg.get("editor")
    if isinstance(editor_block, dict):
        norm_block = {str(k).lower().replace("-", "_"): v for k, v in editor_block.items()}
        _merge_layer(effective, norm_block)

    _merge_layer(
        effective,
        load_workspace_editor_settings(
            start_path=start_path,
            config_dir=config_dir,
            config_file=config_file,
        ),
    )
    return effective


def save_editor_settings(
    updates: Dict[str, Any],
    *,
    scope: str = "workspace",
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
    prune_workspace_overrides: bool = False,
) -> Path:
    """
    Persist one or more editor settings to either the active workspace
    (``scope="workspace"`` -> ``<workspace>/.cad/settings.json``) or global user defaults
    (``scope="global"`` -> user config dir ``settings.json``).

    When ``scope="global"`` and ``prune_workspace_overrides=True``, removes any matching keys
    from the workspace overrides file so the new global default immediately takes effect.
    """
    scope_key = str(scope or "workspace").strip().lower()
    if scope_key not in ("workspace", "global"):
        raise ValueError(f"Unsupported settings scope {scope!r}. Expected 'workspace' or 'global'.")

    ws_path = get_workspace_settings_path(
        start_path=start_path,
        config_dir=config_dir,
        config_file=config_file,
    )
    target_path = get_global_settings_path() if scope_key == "global" else ws_path

    current = _read_json_dict(target_path)
    for k, v in updates.items():
        if v is None:
            current.pop(k, None)
        else:
            current[str(k)] = v
    _write_json_dict(target_path, current)

    if scope_key == "global" and prune_workspace_overrides and ws_path.is_file():
        ws_cur = _read_json_dict(ws_path)
        changed = False
        for k in updates.keys():
            if k in ws_cur:
                ws_cur.pop(k, None)
                changed = True
        if changed:
            if ws_cur:
                _write_json_dict(ws_path, ws_cur)
            else:
                try:
                    ws_path.unlink()
                except Exception:
                    pass

    return target_path


def reset_editor_settings(
    *,
    scope: str = "workspace",
    start_path: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> Path:
    """Clear saved editor overrides for ``scope`` (``'workspace'`` or ``'global'``)."""
    scope_key = str(scope or "workspace").strip().lower()
    if scope_key not in ("workspace", "global"):
        raise ValueError(f"Unsupported settings scope {scope!r}. Expected 'workspace' or 'global'.")
    target_path = (
        get_global_settings_path()
        if scope_key == "global"
        else get_workspace_settings_path(
            start_path=start_path,
            config_dir=config_dir,
            config_file=config_file,
        )
    )
    if target_path.is_file():
        try:
            target_path.unlink()
        except Exception:
            _write_json_dict(target_path, {})
    return target_path


