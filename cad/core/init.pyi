from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from dataclasses import dataclass

@dataclass
class ProjectInitResult:
    project_name: str
    project_dir: str
    scenes_dir: str
    export_dir: str
    default_scene: Optional[str]
    printer_bed: Any
    config_file: str
    created_files: List[str] = ...
    skipped_files: List[str] = ...
    scenes_discovered: List[str] = ...
    skill_installed: Optional[str] = ...
    def to_dict(self) -> Dict[str, Any]: ...

def generate_launcher_scripts(
    target_dir: Path,
    scenes_dir_name: str = ...,
    export_dir_name: str = ...,
    default_scene_stem: str = ...,
    force: bool = ...,
) -> Tuple[List[str], List[str]]: ...

def init_project(
    target_dir: Optional[Union[str, Path]] = ...,
    name: Optional[str] = ...,
    scenes_dir: Optional[str] = ...,
    export_dir: Optional[str] = ...,
    units: str = ...,
    printer_bed: Union[str, Dict[str, Any]] = ...,
    default_scene: Optional[str] = ...,
    bridge_port: int = ...,
    wrappers: bool = ...,
    create_example_scene: bool = ...,
    install_skill: Optional[str] = ...,
    agent: str = ...,
    force: bool = ...,
    create_cadrc: bool = ...,
) -> ProjectInitResult: ...

def run_init_cli(argv: Optional[Sequence[str]] = ...) -> int: ...
def run_config_cli(argv: Optional[Sequence[str]] = ...) -> int: ...
def main(argv: Optional[Sequence[str]] = ...) -> None: ...

__all__ = [
    "ProjectInitResult",
    "init_project",
    "generate_launcher_scripts",
    "run_init_cli",
    "run_config_cli",
    "main",
]
