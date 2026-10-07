"""Type stubs for cad.skills.install."""

from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple, Sequence

_AGENT_PATHS: Dict[str, Tuple[str, Optional[str]]]
DEFAULT_AGENT: str
DEFAULT_FOLDER_NAME: str

def get_skill_dir(skill_name: str = ...) -> Path: ...
def list_bundled_skills() -> List[str]: ...
def find_workspace_root(start_dir: Optional[Union[str, Path]] = ...) -> Path: ...
def list_agents() -> List[str]: ...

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

def main(args_list: Optional[Sequence[str]] = ...) -> None: ...

