"""
Registry of AI-Toolkit subprojects and helpers for resolving/inspecting them.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import re


@dataclass(frozen=True)
class Subproject:
    """Metadata describing an installable AI-Toolkit subproject."""

    name: str
    package: str
    description: str
    commands: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()
    skill_install_args: tuple[str, ...] = ()

    def format_skill_install_args(self, scope: str, agent: str) -> list[str]:
        """Build Python CLI arguments (excluding sys.executable) to install this subproject's skills."""
        return [arg.format(scope=scope, agent=agent) for arg in self.skill_install_args]


SUBPROJECTS: dict[str, Subproject] = {
    "cad": Subproject(
        name="cad",
        package="sanchousf-ai-toolkit-cad",
        description="Modular 3D CAD modeling, procedural synthesis, and interactive scene viewer",
        commands=("cad", "cad-view", "cad-save", "cad-bridge", "cad-check", "cad-mcp"),
        extras=("brep", "remesh", "blender", "all"),
        skill_install_args=("-m", "cad.view", "--install-skill", "{scope}", "--agent", "{agent}", "--all"),
    ),
    "video": Subproject(
        name="video",
        package="sanchousf-ai-toolkit-video",
        description="Fast, lossless (zero-reencode) video container & track manipulation toolkit",
        commands=("video", "video-tracks", "video-mcp"),
        extras=(),
        skill_install_args=("-m", "video.cli", "install-skills", "{scope}", "--agent", "{agent}", "--all"),
    ),
}

_TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+)(?:\[([a-zA-Z0-9_,.-]+)\])?$")


def parse_target(spec: str) -> tuple[Subproject, str]:
    """Parse a subproject target like 'cad' or 'cad[remesh]' into (Subproject, pip_spec).

    Raises:
        ValueError: If the spec syntax is invalid or the subproject is unknown.
    """
    match = _TARGET_RE.match(spec.strip())
    if not match:
        raise ValueError(f"Invalid subproject specification: {spec!r}")

    key = match.group(1).lower()
    extras = match.group(2)

    subproject = SUBPROJECTS.get(key)
    if subproject is None:
        available = ", ".join(sorted(SUBPROJECTS))
        raise ValueError(f"Unknown subproject {key!r}. Available: {available}")

    pip_spec = f"{subproject.package}[{extras}]" if extras else subproject.package
    return subproject, pip_spec


def get_installed_version(package_name: str) -> str | None:
    """Return the installed version of a distribution, or None if not installed."""
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None
