"""Type stubs for cad.skills."""

from pathlib import Path
from typing import Optional, Union, List

def install_skill(
    destination: str = ...,
    target_path: Optional[Union[str, Path]] = ...,
    agent: str = ...,
    folder_name: str = ...,
) -> Path: ...

def get_skill_dir() -> Path: ...
def list_agents() -> List[str]: ...

__all__ = ["install_skill", "get_skill_dir", "list_agents"]

