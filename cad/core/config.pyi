from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

CONFIG_FILENAMES: Tuple[str, ...]

def load_workspace_config(
    start_dir: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Dict[str, Any]: ...

def resolve_scenes_dir(
    start_dir: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Optional[Path]: ...

def get_bridge_port(
    cli_port: Optional[int] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
    default: int = ...,
) -> int: ...

def resolve_scene_and_dir(
    scenes_dir: Optional[Union[str, Path]] = ...,
    scene: Optional[str] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
    default_dir: Optional[Union[str, Path]] = ...,
) -> Tuple[Path, Optional[str]]: ...

def get_default_scene(
    cli_scene: Optional[str] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Optional[str]: ...

WORKSPACE_CONFIG_SCHEMA: Dict[str, Any]

def find_workspace_config_file(
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Optional[Path]: ...

def get_printer_bed(
    cli_bed: Optional[str] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Union[str, Dict[str, Any], Sequence[float]]: ...

WORKSPACE_SETTINGS_RELPATH: Path
DEFAULT_EDITOR_SETTINGS: Dict[str, Any]

def get_global_settings_path() -> Path: ...
def resolve_workspace_root(
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Path: ...
def get_workspace_settings_path(
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Path: ...
def load_global_editor_settings() -> Dict[str, Any]: ...
def load_workspace_editor_settings(
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Dict[str, Any]: ...
def load_editor_settings(
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Dict[str, Any]: ...
def save_editor_settings(
    updates: Dict[str, Any],
    *,
    scope: str = ...,
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
    prune_workspace_overrides: bool = ...,
) -> Path: ...
def reset_editor_settings(
    *,
    scope: str = ...,
    start_path: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
) -> Path: ...

__all__: Sequence[str]

