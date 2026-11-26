"""
Root setup.py for sanchousf-ai-toolkit.
Lightweight meta-package and CLI manager for installing/updating AI-Toolkit subprojects.
"""

from __future__ import annotations

from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent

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
    description="AI-Toolkit: Manager CLI and meta-package for modular CAD, video, and engineering tools",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="sanchousf",
    author_email="sanchousf@gmail.com",
    url="https://github.com/sanchousf/ai-toolkit",
    project_urls={
        "Homepage": "https://github.com/sanchousf/ai-toolkit",
        "Repository": "https://github.com/sanchousf/ai-toolkit",
        "Issues": "https://github.com/sanchousf/ai-toolkit/issues",
        "Documentation": "https://github.com/sanchousf/ai-toolkit#readme",
    },
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(
        where=".",
        include=["ai_toolkit*"],
    ),
    install_requires=[],
    extras_require={
        "cad": ["sanchousf-ai-toolkit-cad"],
        "cad-all": ["sanchousf-ai-toolkit-cad[all]"],
        "video": ["sanchousf-ai-toolkit-video"],
        "all": [
            "sanchousf-ai-toolkit-cad",
            "sanchousf-ai-toolkit-video",
        ],
        "dev": [
            "pytest>=8.0.0",
            "build",
            "twine",
        ],
    },
    entry_points={
        "console_scripts": [
            "ai-toolkit = ai_toolkit.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
        "Topic :: Software Development",
        "Topic :: Utilities",
    ],
)
