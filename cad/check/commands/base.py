"""
Base abstractions for headless CAD Check CLI commands (`cad-check`).

Defines:
- :class:`CheckCommand`: base class for all `cad-check` commands, declaring
  shared output/configuration/debug flags once for all commands.
- :class:`ValidationCheckCommand`: intermediate base class for scene validation
  commands (`validate`, `all`), declaring all printer-bed, parameter, detail,
  strict, and cavity-detection flags once for the whole group.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple


@dataclass
class CheckContext:
    """Shared execution context passed into each :class:`CheckCommand`."""

    is_debug: bool = False
    params_override: Dict[str, Any] = field(default_factory=dict)
    results: List[Any] = field(default_factory=list)
    exit_code: int = 0


class CheckCommand(ABC):
    """Base class implemented by every `cad-check` CLI command."""

    name: ClassVar[str]
    aliases: ClassVar[Tuple[str, ...]] = ()
    category: ClassVar[str] = "Validation"
    usage: ClassVar[str] = ""
    help: ClassVar[str] = ""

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
        """Register CLI flags common to every `cad-check` command."""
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
            "--json",
            action="store_true",
            help="Output results in machine-parseable structured JSON format.",
        )
        parser.add_argument(
            "--debug",
            action="store_true",
            help="Enable step-by-step diagnostic tracing and verbose error stacks.",
        )
        parser.add_argument(
            "--trace",
            action="store_true",
            help="Alias for --debug.",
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

    @classmethod
    def register_all_arguments(cls, parser: Any) -> None:
        """Register arguments from every base class in ``cls.__mro__`` up to ``cls``."""
        for base in reversed(cls.__mro__):
            if (
                isinstance(base, type)
                and issubclass(base, CheckCommand)
                and "register_arguments" in base.__dict__
            ):
                base.register_arguments(parser)

    @abstractmethod
    def execute(self, args: argparse.Namespace, ctx: CheckContext) -> Any:
        """Execute this command using parsed CLI arguments and shared :class:`CheckContext`."""


class ValidationCheckCommand(CheckCommand):
    """Base class for `cad-check` commands that validate 3D CAD scenes."""

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        """Register validation, printability, and cavity analysis flags shared by validation commands."""
        parser.add_argument(
            "-d",
            "--scenes-dir",
            type=str,
            default=None,
            help="Directory to scan for scene files (overrides workspace config).",
        )
        parser.add_argument(
            "--strict",
            action="store_true",
            help="Exit with code 1 if any warnings (watertight/manifold/bed limits) are found.",
        )
        parser.add_argument(
            "--details",
            "--detailed",
            dest="details",
            action="store_true",
            help="Include exact coordinates/bounds of open/non-manifold edges, shell breakdown, and per-child topology.",
        )
        parser.add_argument(
            "--bed",
            type=str,
            default=None,
            help="Target 3D printer bed envelope preset or dimensions (e.g. 'bambu', 'prusa', '250x210x220').",
        )
        parser.add_argument(
            "--param",
            "-p",
            action="append",
            default=[],
            help="Test parameter override in format 'key=val' or JSON string '{\"key\": val}'.",
        )
        parser.add_argument(
            "--cavities",
            "--detect-cavities",
            action="store_true",
            dest="cavities",
            help="Analyze and detect internal enclosed hollow spaces / cavities.",
        )
        parser.add_argument(
            "--cavity-min-vol",
            type=float,
            default=50.0,
            help="Minimum cavity volume in mm³ to consider (default: 50.0 mm³).",
        )
        parser.add_argument(
            "--cavity-axis",
            type=str,
            default="Z",
            choices=["X", "Y", "Z"],
            help="Slicing axis for layer-based cavity detection (default: 'Z').",
        )
        parser.add_argument(
            "--cavity-algorithm",
            "--cavity-algo",
            dest="cavity_algorithm",
            type=str,
            default="manifold",
            choices=["manifold", "linear_slice", "step_slice"],
            help="Algorithm for cavity detection: 'manifold', 'linear_slice', or 'step_slice'. Default: 'manifold'.",
        )
        parser.add_argument(
            "--auto-cap",
            dest="cavity_auto_cap",
            action="store_true",
            default=False,
            help="Automatically cap boundary openings at max-z/min-z with bounding cylinders in manifold cavity mode.",
        )
        parser.add_argument(
            "--no-auto-cap",
            dest="cavity_auto_cap",
            action="store_false",
            help="Disable auto-capping of boundary openings.",
        )
        parser.add_argument(
            "--cavity-max-z",
            "--max-coord",
            dest="cavity_max_coord",
            type=float,
            default=None,
            help="Upper bound coordinate cutoff along cavity slicing axis in mm.",
        )
        parser.add_argument(
            "--cavity-min-z",
            "--min-coord",
            dest="cavity_min_coord",
            type=float,
            default=None,
            help="Lower bound coordinate cutoff along cavity slicing axis in mm.",
        )
        parser.add_argument(
            "--cavity-step",
            type=float,
            default=0.5,
            help="Layer slicing distance step in mm for slice-based cavity detection (default: 0.5 mm).",
        )
