"""
Root setup.py for ai-toolkit.
Dynamically discovers and aggregates subprojects (e.g. cad/) from their own pyproject.toml files,
ensuring zero dependency mirroring across the repository.
"""

from __future__ import annotations
import sys
from pathlib import Path
from setuptools import setup, find_packages

ROOT = Path(__file__).resolve().parent

# Use standard library tomllib (Python 3.11+) or tomli fallback
try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        from pip._vendor import tomli as tomllib


def load_subproject(subfolder_name: str) -> dict:
    """Load [project] table from a subproject's pyproject.toml."""
    toml_path = ROOT / subfolder_name / "pyproject.toml"
    if not toml_path.exists():
        return {}
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)
    return data.get("project", {})


cad_project = load_subproject("cad")
cad_deps = cad_project.get("dependencies", [])
cad_opt_deps = cad_project.get("optional-dependencies", {})
cad_scripts = cad_project.get("scripts", {})

# 2. Aggregate dependencies and extras
install_requires = list(cad_deps)
extras_require = {
    "cad": list(cad_deps),
    **{k: list(v) for k, v in cad_opt_deps.items()},
}

# 3. Aggregate console scripts
console_scripts = [f"{name} = {target}" for name, target in cad_scripts.items()]

# 4. Read long description
readme_file = ROOT / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="sanchousf-ai-toolkit",
    version="0.1.0",
    description="AI-Toolkit: Modular CAD, AI, and Engineering Tools",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="AI-Toolkit Contributors",
    python_requires=">=3.9",
    packages=find_packages(where=".", include=["cad*"], exclude=["cad.tests*", "cad.build*", "cad.dist*", "cad.*egg-info*", "output*", "ci*"]),
    package_data={
        "cad": ["**/*.md", "**/*.txt"],
    },
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        "console_scripts": console_scripts,
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Computer Aided Design (CAD)",
        "Topic :: Multimedia :: Graphics :: 3D Modeling",
    ],
)

