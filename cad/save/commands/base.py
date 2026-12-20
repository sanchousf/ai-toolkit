"""
Base abstractions for headless CAD Save CLI commands (`cad-save`).

Defines:
- :class:`SaveCommand`: base class for all `cad-save` commands, declaring shared
  discovery/configuration/output flags once for all commands.
- :class:`ModelSaveCommand`: intermediate base class for commands that load and
  preprocess a 3D CAD scene/model (export, preview, analyze), declaring all
  scene selection, merge, SDF, and cavity-solidification flags once for the
  whole group.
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
    requires_model: ClassVar[bool] = False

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
        """Register CLI flags common to every `cad-save` command."""
        parser.add_argument(
            "-d",
            "--scenes-dir",
            type=str,
            default=None,
            help="Directory to scan for scene files (default: cad/scenes).",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            help="Output results, scene lists, and diagnostics in structured JSON format.",
        )
        parser.add_argument(
            "--sandbox-strict",
            dest="sandbox_strict",
            action="store_true",
            default=False,
            help="Strict sandbox isolation: contain all temp/env/cache files inside .cad/tmp and mount project dirs read-only.",
        )
        parser.add_argument(
            "--unsafe-no-sandbox",
            dest="unsafe_no_sandbox",
            action="store_true",
            default=False,
            help="Disable OS-level scene sandboxing (UNSAFE: runs scene code directly in-process).",
        )
        parser.add_argument(
            "--view",
            "--gui",
            "--start-viewer",
            dest="start_viewer",
            action="store_true",
            default=None,
            help="Launch the interactive Dear PyGui 3D viewer after operations.",
        )
        parser.add_argument(
            "--no-view",
            dest="start_viewer",
            action="store_false",
            help="Do not launch the 3D viewer (default when saving STL or image).",
        )
        parser.add_argument(
            "--no-progress",
            dest="progress",
            action="store_false",
            default=True,
            help="Disable live terminal progress bar.",
        )
        parser.add_argument(
            "--config-dir",
            type=str,
            default=None,
            help="Directory containing CAD workspace configuration (.cadrc, cad.config.json, pyproject.toml).",
        )
        parser.add_argument(
            "--config",
            type=str,
            default=None,
            help="Direct path to configuration file (.cadrc, .json, .toml).",
        )
        parser.add_argument(
            "--debug",
            action="store_true",
            help="Enable step-by-step diagnostic pipeline tracing and print full call stacks on errors.",
        )
        parser.add_argument(
            "--trace",
            action="store_true",
            help="Alias for --debug.",
        )

    @classmethod
    def register_all_arguments(cls, parser: Any) -> None:
        """Register arguments from every base class in ``cls.__mro__`` up to ``cls``."""
        for base in reversed(cls.__mro__):
            if (
                isinstance(base, type)
                and issubclass(base, SaveCommand)
                and "register_arguments" in base.__dict__
            ):
                base.register_arguments(parser)

    @abstractmethod
    def execute(self, args: argparse.Namespace, ctx: SaveContext) -> Any:
        """Execute this command using parsed CLI arguments and shared :class:`SaveContext`."""


class ModelSaveCommand(SaveCommand):
    """Base class for `cad-save` commands that evaluate and process a 3D scene model."""

    requires_model: ClassVar[bool] = True

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        """Register scene selection and geometry preprocessing flags shared by model commands."""
        parser.add_argument(
            "-s",
            "-f",
            "--scene",
            "--scene-file",
            dest="scene",
            type=str,
            default=None,
            help="Scene name, stem, or direct file path (.py) to start or load.",
        )
        parser.add_argument(
            "--code",
            type=str,
            default=None,
            help="In-memory Python scene code string, or '-' to read from standard input.",
        )
        parser.add_argument(
            "--primitive",
            "--primitives",
            nargs="+",
            default=None,
            help="Target primitive name(s) when loading test scene (e.g. 'Box', 'Sphere').",
        )
        parser.add_argument(
            "--param",
            action="append",
            default=[],
            help="Override a scene parameter before evaluation (repeatable, e.g. --param pose='Wave Hello').",
        )
        parser.add_argument(
            "--printer-bed",
            type=str,
            default=None,
            help="Target 3D printer bed preset or dimensions ('bambu', 'prusa', 'k1', 'ender3', 'voron350', or '250x210x220').",
        )
        parser.add_argument(
            "--auto-orient",
            action="store_true",
            help="Optimize 3D print orientation to minimize support volume and maximize bed contact before export.",
        )
        parser.add_argument(
            "--exploded",
            "--explode-ratio",
            dest="explode_ratio",
            type=float,
            default=None,
            help="Set assembly exploded view ratio between 0.0 (fully assembled) and 1.0 (fully exploded).",
        )

        exact_group = parser.add_argument_group("Exact Mesh Boolean Merging (Manifold3D)")
        exact_group.add_argument(
            "-m",
            "--merge",
            "--boolean-merge",
            "--exact-merge",
            dest="boolean_merge",
            action="store_true",
            default=None,
            help="Perform exact 2-manifold CSG boolean union across all objects using Manifold3D.",
        )

        sdf_group = parser.add_argument_group("SDF Group Meshing & CSG Operations")
        sdf_group.add_argument(
            "--sdf-merge",
            "--merge-sdf",
            "--sdf-op",
            "--sdf-operation",
            dest="sdf_merge",
            nargs="?",
            const="union",
            default=None,
            help="Put all objects into an SDFGroup and merge them (union, smooth_union, difference, etc.).",
        )
        sdf_group.add_argument(
            "--sdf-voxel-size",
            "--voxel-size",
            dest="sdf_voxel_size",
            type=float,
            default=None,
            help="Voxel sampling step size in millimeters (default: from config or 0.5 mm).",
        )
        sdf_group.add_argument(
            "--sdf-res",
            "--sdf-resolution",
            dest="sdf_res",
            type=str,
            default=None,
            help="Optional explicit grid resolution count (e.g. 48 or '48x48x48').",
        )
        sdf_group.add_argument(
            "--sdf-k",
            "--sdf-radius",
            "--sdf-smoothness",
            dest="sdf_k",
            type=float,
            default=4.0,
            help="Smooth blend radius (k) or chamfer radius (r) in millimeters. Default: 4.0 mm.",
        )
        sdf_group.add_argument(
            "--sdf-simplify",
            dest="sdf_simplify",
            action="store_true",
            default=True,
            help="Enable post-meshing mesh decimation via MeshSimplifier (default: True).",
        )
        sdf_group.add_argument(
            "--no-sdf-simplify",
            dest="sdf_simplify",
            action="store_false",
            help="Disable post-meshing mesh decimation.",
        )
        sdf_group.add_argument(
            "--sdf-backend",
            dest="sdf_backend",
            type=str,
            default="auto",
            choices=["auto", "pyvista", "custom"],
            help="Simplifier backend after SDF meshing ('auto', 'pyvista', 'custom').",
        )
        sdf_group.add_argument(
            "--sdf-origin-mode",
            dest="sdf_origin_mode",
            type=str,
            default=None,
            choices=["ground", "center"],
            help="Origin alignment for the merged SDF mesh: 'ground' or 'center'.",
        )
        sdf_group.add_argument(
            "--sdf-chunk-size",
            "--chunk-size",
            dest="sdf_chunk_size",
            type=int,
            default=None,
            help="Chunk block size in cells (e.g. 64) for bounded memory meshing.",
        )
        sdf_group.add_argument(
            "--workers",
            dest="workers",
            type=int,
            default=None,
            help="Number of parallel worker threads for chunk meshing.",
        )

        solidify_group = parser.add_argument_group("Cavity Detection & Solidify Plugging")
        solidify_group.add_argument(
            "--solidify",
            "--fill-cavity",
            "--plug-cavity",
            dest="solidify",
            action="store_true",
            default=False,
            help="Detect internal enclosed cavities/hollow spaces and plug them with boolean union before export.",
        )
        solidify_group.add_argument(
            "--plug-indices",
            "--plug-index",
            dest="plug_indices",
            type=str,
            default=None,
            help="Comma-separated list of 1-based cavity indices to plug (e.g. '1' or '1,3').",
        )
        solidify_group.add_argument(
            "--cavity-min-vol",
            dest="cavity_min_vol",
            type=float,
            default=50.0,
            help="Minimum cavity volume in mm³ to detect/plug (default: 50.0 mm³).",
        )
        solidify_group.add_argument(
            "--cavity-axis",
            dest="cavity_axis",
            type=str,
            default="Z",
            choices=["X", "Y", "Z"],
            help="Slicing axis for layer-based cavity detection (default: 'Z').",
        )
        solidify_group.add_argument(
            "--cavity-algorithm",
            "--cavity-algo",
            dest="cavity_algorithm",
            type=str,
            default="manifold",
            choices=["manifold", "linear_slice", "step_slice"],
            help="Algorithm for cavity detection: 'manifold', 'linear_slice', or 'step_slice'.",
        )
        solidify_group.add_argument(
            "--auto-cap",
            dest="cavity_auto_cap",
            action="store_true",
            default=False,
            help="Automatically cap boundary openings at max-z/min-z in manifold cavity mode.",
        )
        solidify_group.add_argument(
            "--no-auto-cap",
            dest="cavity_auto_cap",
            action="store_false",
            help="Disable auto-capping of boundary openings.",
        )
        solidify_group.add_argument(
            "--cavity-max-z",
            "--max-coord",
            dest="cavity_max_coord",
            type=float,
            default=None,
            help="Upper bound coordinate cutoff along cavity slicing axis in mm.",
        )
        solidify_group.add_argument(
            "--cavity-min-z",
            "--min-coord",
            dest="cavity_min_coord",
            type=float,
            default=None,
            help="Lower bound coordinate cutoff along cavity slicing axis in mm.",
        )
        solidify_group.add_argument(
            "--cavity-step",
            dest="cavity_step",
            type=float,
            default=0.5,
            help="Layer slicing distance step in mm for slice-based cavity detection (default: 0.5 mm).",
        )
