from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any, Optional, Sequence, Union
from .scene.base import BaseScene
from .core.geometry.object import MeshObject, ObjectGroup

def save_scene(
    scene: Optional[Union[str, Path, BaseScene, MeshObject, ObjectGroup]] = ...,
    output_path: Optional[Union[str, Path]] = ...,
    *,
    code: Optional[str] = ...,
    format: Optional[str] = ...,
    file_format: Optional[str] = ...,
    in_memory: bool = ...,
    boolean_merge: Optional[bool] = ...,
    sdf_merge: Optional[Any] = ...,
    sdf_voxel_size: Optional[float] = ...,
    sdf_res: Optional[Any] = ...,
    sdf_k: float = ...,
    sdf_simplify: bool = ...,
    sdf_backend: str = ...,
    sdf_origin_mode: Optional[str] = ...,
    sdf_chunk_size: Optional[int] = ...,
    workers: Optional[int] = ...,
    ascii_stl: bool = ...,
    ascii: bool = ...,
    cleanup: bool = ...,
    unpinch: bool = ...,
    prune_slivers: bool = ...,
    min_volume: float = ...,
    unpinch_offset: float = ...,
    auto_orient: bool = ...,
    explode_ratio: Optional[float] = ...,
    printer_bed: Optional[str] = ...,
    config_dir: Optional[str] = ...,
    config_file: Optional[str] = ...,
    scenes_dir: Optional[Union[str, Path]] = ...,
    debug: bool = ...,
    **kwargs: Any,
) -> Union[Path, bytes]: ...

def save_to_memory(
    scene: Optional[Union[str, Path, BaseScene, MeshObject, ObjectGroup]] = ...,
    *,
    code: Optional[str] = ...,
    format: str = ...,
    file_format: Optional[str] = ...,
    boolean_merge: Optional[bool] = ...,
    sdf_merge: Optional[Any] = ...,
    sdf_voxel_size: Optional[float] = ...,
    sdf_res: Optional[Any] = ...,
    sdf_k: float = ...,
    sdf_simplify: bool = ...,
    sdf_backend: str = ...,
    sdf_origin_mode: Optional[str] = ...,
    sdf_chunk_size: Optional[int] = ...,
    workers: Optional[int] = ...,
    ascii_stl: bool = ...,
    ascii: bool = ...,
    cleanup: bool = ...,
    unpinch: bool = ...,
    prune_slivers: bool = ...,
    min_volume: float = ...,
    unpinch_offset: float = ...,
    auto_orient: bool = ...,
    explode_ratio: Optional[float] = ...,
    printer_bed: Optional[str] = ...,
    config_dir: Optional[str] = ...,
    config_file: Optional[str] = ...,
    scenes_dir: Optional[Union[str, Path]] = ...,
    debug: bool = ...,
    **kwargs: Any,
) -> bytes: ...

def build_arg_parser() -> argparse.ArgumentParser: ...
def main(argv: Optional[Sequence[str]] = ...) -> Union[int, bytes]: ...

__all__ = ["build_arg_parser", "main", "save_scene", "save_to_memory"]

