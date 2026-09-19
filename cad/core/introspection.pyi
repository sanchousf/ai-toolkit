from __future__ import annotations
from typing import Any, Dict, Optional, Sequence

def get_primitives_schema() -> Dict[str, Dict[str, Any]]: ...
def get_operations_schema() -> Dict[str, Dict[str, Any]]: ...
def get_schema_for_type(type_name: str) -> Optional[Dict[str, Any]]: ...
def generate_scene_template(template_type: str = ..., scene_name: Optional[str] = ...) -> str: ...
def run_introspection_cli(argv: Optional[Sequence[str]] = ...) -> int: ...

__all__ = [
    "get_primitives_schema",
    "get_operations_schema",
    "get_schema_for_type",
    "generate_scene_template",
    "run_introspection_cli",
]

