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

video_project = load_subproject("video")
video_deps = video_project.get("dependencies", [])
video_scripts = video_project.get("scripts", {})

cad_license = cad_project.get("license", "MIT")
cad_classifiers = cad_project.get("classifiers", [])
cad_authors = cad_project.get("authors", [])
cad_author_name = "sanchousf"
cad_author_email = "sanchousf@gmail.com"
for a in cad_authors:
    if "name" in a:
        cad_author_name = a["name"]
    if "email" in a:
        cad_author_email = a["email"]
cad_urls = cad_project.get("urls", {})

# 2. Aggregate dependencies and extras
install_requires = list(dict.fromkeys([*cad_deps, *video_deps]))
extras_require = {
    "cad": list(cad_deps),
    "video": list(video_deps),
    **{k: list(v) for k, v in cad_opt_deps.items()},
}

# 3. Aggregate console scripts
console_scripts = [
    *[f"{name} = {target}" for name, target in cad_scripts.items()],
    *[f"{name} = {target}" for name, target in video_scripts.items()],
]

# 4. Read long description & version
readme_file = ROOT / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

version_file = ROOT / "version.py"
pkg_version = "invalid"
if version_file.exists():
    for line in version_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            pkg_version = line.split("=")[1].strip().strip('"').strip("'")
            break

if pkg_version == "invalid":
    raise RuntimeError(f"Could not determine valid __version__ from {version_file}")

setup(
    name="sanchousf-ai-toolkit",
    version=pkg_version,
    description="AI-Toolkit: Modular CAD, AI, and Engineering Tools",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author=cad_author_name,
    author_email=cad_author_email,
    url=cad_urls.get("Homepage", "https://github.com/sanchousf/ai-toolkit"),
    project_urls=cad_urls,
    license=cad_license,
    python_requires=">=3.9",
    packages=find_packages(
        where=".",
        include=["cad*", "video*"],
        exclude=[
            "cad.tests*",
            "cad.build*",
            "cad.dist*",
            "cad.*egg-info*",
            "video.tests*",
            "video.build*",
            "video.dist*",
            "video.*egg-info*",
            "output*",
            "ci*",
        ],
    ),
    package_data={
        "cad": ["**/*.md", "**/*.txt", "**/*.pyi", "py.typed"],
        "video": ["**/*.md", "**/*.txt", "skills/**/*"],
    },
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        "console_scripts": console_scripts,
    },
    classifiers=cad_classifiers,
)

