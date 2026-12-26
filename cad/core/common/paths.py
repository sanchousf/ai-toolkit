"""
Centralized, project-wide registry for internal CAD directory names, filenames,
extensions, and path helpers.

All CAD-internal storage (cache, ephemeral sandbox temp files, workspace settings,
package manifests/params, project metadata, and trust registry) should resolve
through ``CADPaths`` instead of hardcoding literals across modules.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Union


class CADPaths:
    """Single source of truth for internal CAD directory names, filenames, and extensions."""

    # Internal .cad directory & subdirectories
    DIR_NAME: str = ".cad"
    CACHE_SUBDIR: str = "cache"
    TMP_SUBDIR: str = "tmp"

    # Standard project layout subdirectories
    SCENES_SUBDIR: str = "scenes"
    ASSETS_SUBDIR: str = "assets"

    # Host app-data namespace
    APP_VENDOR_DIR: str = "ai-toolkit"
    APP_NAME_DIR: str = "cad"

    # File extensions
    PACKAGE_EXT: str = ".cadpkg"
    PYTHON_EXT: str = ".py"
    CACHE_FILE_EXT: str = ".npz"
    CACHE_GLOB: str = f"*{CACHE_FILE_EXT}"
    TEMP_SUFFIX: str = ".tmp"

    # Canonical filenames
    SETTINGS_FILE: str = "settings.json"
    MANIFEST_FILE: str = "manifest.json"
    PARAMS_FILE: str = "params.json"
    PROJECT_FILE: str = "cad_project.json"
    IGNORE_FILE: str = ".cadignore"
    TRUST_REGISTRY_FILE: str = "trusted_projects.json"
    TRUSTED_KEYS_FILE: str = "trusted_keys.json"
    DEFAULT_PRIVATE_KEY_FILE: str = ".cadkey.json"
    DEFAULT_PUBLIC_KEY_FILE: str = ".cadpub"
    APPROVALS_FILE: str = "approved_targets.json"
    SANDBOX_CONFIG_FILE: str = "sandbox.json"
    DEFAULT_ENTRY_SCENE_FILE: str = "main.py"

    # Ephemeral sandbox & package session prefixes / subdirs
    SANDBOX_CACHE_PREFIX: str = "cad_sbx_cache_"
    SANDBOX_TMP_PREFIX: str = "cad_sbx_tmp_"
    SANDBOX_CWD_PREFIX: str = "cad_sbx_cwd_"
    SANDBOX_RUN_PREFIX: str = "run_"
    SANDBOX_RUN_CWD_SUBDIR: str = "cwd"
    SANDBOX_RUN_ENV_TMP_SUBDIR: str = "env_tmp"
    PACKAGE_EXTRACT_PREFIX: str = "cad_pkg_ro_"
    PACKAGE_CACHE_PREFIX: str = "cad_pkg_cache_"

    # ------------------------------------------------------------------
    # Directory helpers
    # ------------------------------------------------------------------

    @classmethod
    def home_dir(cls) -> Path:
        """Return the user-level internal CAD directory (``~/.cad``)."""
        return Path.home() / cls.DIR_NAME

    @classmethod
    def home_cache_dir(cls) -> Path:
        """Return the user-level default geometry cache directory (``~/.cad/cache``)."""
        return cls.home_dir() / cls.CACHE_SUBDIR

    @classmethod
    def home_tmp_dir(cls) -> Path:
        """Return the user-level temporary directory (``~/.cad/tmp``)."""
        return cls.home_dir() / cls.TMP_SUBDIR

    @classmethod
    def app_data_dir(cls) -> Path:
        """Return the host-owned per-user application data directory."""
        if sys.platform == "win32":
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
            return base / cls.APP_VENDOR_DIR / cls.APP_NAME_DIR
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else (Path.home() / ".config")
        return base / cls.APP_VENDOR_DIR / cls.APP_NAME_DIR

    @classmethod
    def trust_registry_path(cls) -> Path:
        """Return the host-owned path to the Trusted Project Folder registry."""
        override = os.environ.get("CAD_TRUST_REGISTRY_PATH")
        if override:
            return Path(override).resolve()
        return cls.app_data_dir() / cls.TRUST_REGISTRY_FILE

    @classmethod
    def trusted_keys_path(cls) -> Path:
        """Return the host-owned path to the trusted Ed25519 author/library public keyring."""
        override = os.environ.get("CAD_TRUSTED_KEYS_PATH")
        if override:
            return Path(override).resolve()
        return cls.app_data_dir() / cls.TRUSTED_KEYS_FILE

    @classmethod
    def default_private_key_path(cls) -> Path:
        """Return the default Ed25519 private signing key path (``~/.cad/.cadkey.json``)."""
        override = os.environ.get("CAD_DEFAULT_SIGNING_KEY_PATH")
        if override:
            return Path(override).resolve()
        return cls.home_dir() / cls.DEFAULT_PRIVATE_KEY_FILE

    @classmethod
    def default_public_key_path(cls) -> Path:
        """Return the default Ed25519 public key path paired with ``default_private_key_path()``."""
        priv = cls.default_private_key_path()
        if priv.name == cls.DEFAULT_PRIVATE_KEY_FILE:
            return priv.with_name(cls.DEFAULT_PUBLIC_KEY_FILE)
        stem = priv.name[: -len(cls.DEFAULT_PRIVATE_KEY_FILE)] if priv.name.endswith(cls.DEFAULT_PRIVATE_KEY_FILE) else priv.stem
        return priv.with_name(f"{stem}{cls.DEFAULT_PUBLIC_KEY_FILE}")

    @classmethod
    def approvals_registry_path(cls) -> Path:
        """Return the host-owned path to content-hashed pre-flight security approvals."""
        override = os.environ.get("CAD_APPROVALS_REGISTRY_PATH")
        if override:
            return Path(override).resolve()
        return cls.app_data_dir() / cls.APPROVALS_FILE

    @classmethod
    def sandbox_config_path(cls) -> Path:
        """Return the host-owned global sandbox config file path (never inside a project)."""
        override = os.environ.get("CAD_SANDBOX_CONFIG_PATH")
        if override:
            return Path(override).resolve()
        return cls.app_data_dir() / cls.SANDBOX_CONFIG_FILE

    @classmethod
    def data_dir(cls, root: Optional[Union[str, Path]] = None) -> Path:
        """Return ``<root>/.cad`` (defaults to ``Path.cwd() / ".cad"`` when ``root`` is None)."""
        base = Path(root).resolve() if root is not None else Path.cwd().resolve()
        return base / cls.DIR_NAME

    @classmethod
    def cache_dir(cls, root: Optional[Union[str, Path]] = None) -> Path:
        """Return ``<root>/.cad/cache`` when ``root`` is given, or ``~/.cad/cache`` otherwise."""
        if root is None:
            return cls.home_cache_dir()
        return cls.data_dir(root) / cls.CACHE_SUBDIR

    @classmethod
    def tmp_dir(cls, root: Optional[Union[str, Path]] = None) -> Path:
        """Return ``<root>/.cad/tmp`` (defaults to ``Path.cwd() / ".cad/tmp"`` when ``root`` is None)."""
        return cls.data_dir(root) / cls.TMP_SUBDIR

    @classmethod
    def scenes_dir(cls, root: Union[str, Path]) -> Path:
        """Return ``<root>/scenes`` for a CAD project directory."""
        return Path(root) / cls.SCENES_SUBDIR

    @classmethod
    def assets_dir(cls, root: Union[str, Path]) -> Path:
        """Return ``<root>/assets`` for a CAD project directory."""
        return Path(root) / cls.ASSETS_SUBDIR

    # ------------------------------------------------------------------
    # File & relative path helpers
    # ------------------------------------------------------------------

    @classmethod
    def settings_relpath(cls) -> Path:
        """Return relative workspace settings path (``.cad/settings.json``)."""
        return Path(cls.DIR_NAME) / cls.SETTINGS_FILE

    @classmethod
    def cache_relpath(cls) -> Path:
        """Return relative cache directory path (``.cad/cache``)."""
        return Path(cls.DIR_NAME) / cls.CACHE_SUBDIR

    @classmethod
    def tmp_relpath(cls) -> Path:
        """Return relative temporary directory path (``.cad/tmp``)."""
        return Path(cls.DIR_NAME) / cls.TMP_SUBDIR

    @classmethod
    def manifest_path(cls, root: Union[str, Path]) -> Path:
        """Return ``<root>/manifest.json`` for a CAD package or project."""
        return Path(root) / cls.MANIFEST_FILE

    @classmethod
    def params_path(cls, root: Union[str, Path]) -> Path:
        """Return ``<root>/params.json`` for persisted scene parameters."""
        return Path(root) / cls.PARAMS_FILE

    @classmethod
    def project_file_path(cls, root: Union[str, Path]) -> Path:
        """Return ``<root>/cad_project.json`` for project metadata."""
        return Path(root) / cls.PROJECT_FILE

    @classmethod
    def ignore_file_path(cls, root: Union[str, Path]) -> Path:
        """Return ``<root>/.cadignore`` for packaging exclusion rules."""
        return Path(root) / cls.IGNORE_FILE

    @classmethod
    def default_entry_scene_relpath(cls) -> str:
        """Return default relative entry scene path (``scenes/main.py``)."""
        return f"{cls.SCENES_SUBDIR}/{cls.DEFAULT_ENTRY_SCENE_FILE}"

    @classmethod
    def cache_file_name(cls, key_hash: str) -> str:
        """Return the filename for a cached geometry entry (``<key_hash>.npz``)."""
        return f"{key_hash}{cls.CACHE_FILE_EXT}"

    @classmethod
    def cache_archive_path(cls, filename: str) -> str:
        """Return normalized POSIX archive member path for a cached file inside ``.cadpkg``."""
        return f"{cls.DIR_NAME}/{cls.CACHE_SUBDIR}/{filename}"

    @classmethod
    def temp_file_for(cls, path: Union[str, Path]) -> Path:
        """Return an atomic-write sibling temporary path (e.g. ``foo.cadpkg.tmp``)."""
        p = Path(path)
        return p.with_name(f"{p.name}{cls.TEMP_SUFFIX}")

    @classmethod
    def sandbox_run_dir_name(cls, pid: int, nonce: str) -> str:
        """Return strict-mode session directory name (``run_<pid>_<nonce>``)."""
        return f"{cls.SANDBOX_RUN_PREFIX}{pid}_{nonce}"


__all__ = ["CADPaths"]
