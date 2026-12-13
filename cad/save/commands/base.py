"""
Base abstractions for headless CAD Save CLI commands (`cad-save`).
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple


@dataclass
class SaveContext:
    """Shared execution context passed into each :class:`SaveCommand`."""

    scenes_dirs: List[Path]
    scenes_dir: Path
    scene_entries: Dict[str, Any]
    cfg: Dict[str, Any]
    is_debug: bool = False
    orig_stdout: Any = None
    progress: Any = None
    scene_display_name: str = "Model"
    scene: Any = None
    model: Any = None
    target_printer_bed: Any = None
    min_xyz: Any = None
    max_xyz: Any = None
    size_xyz: Any = None
    did_save_action: bool = False
    exported_bytes: Optional[bytes] = None
    in_memory_export: bool = False
    export_format: Optional[str] = None
    exports: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


class SaveCommand(ABC):
    """Base class implemented by every `cad-save` CLI command."""

    name: ClassVar[str]
    aliases: ClassVar[Tuple[str, ...]] = ()
    category: ClassVar[str] = "General"
    usage: ClassVar[str] = ""
    help: ClassVar[str] = ""
    requires_model: ClassVar[bool] = True

    @classmethod
    def all_names(cls) -> Tuple[str, ...]:
        """Return primary command name followed by all aliases."""
        return (cls.name, *cls.aliases)

    @classmethod
    def help_label(cls) -> str:
        """Return formatted label shown in CLI help text."""
        if cls.usage:
            return cls.usage
        return ", ".join(cls.all_names())

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        """Register CLI flags specific to this command on the given parser/registrar."""
        return None

    @abstractmethod
    def execute(self, args: argparse.Namespace, ctx: SaveContext) -> Any:
        """Execute this command using parsed CLI arguments and shared :class:`SaveContext`."""
