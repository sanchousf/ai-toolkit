"""Type stubs for cad.skills."""

from pathlib import Path
from typing import Optional, Union, List

def install_skill(
    destination: str = ...,
    target_path: Optional[Union[str, Path]] = ...,
    agent: str = ...,
    folder_name: Optional[str] = ...,
    skill_name: str = ...,
) -> Path: ...

def install_all_skills(
    destination: str = ...,
    agent: str = ...,
) -> List[Path]: ...

def get_skill_dir(skill_name: str = ...) -> Path: ...
def list_agents() -> List[str]: ...
def list_bundled_skills() -> List[str]: ...

__all__ = [
    "install_skill",
    "install_all_skills",
    "get_skill_dir",
    "list_agents",
    "list_bundled_skills",
]

