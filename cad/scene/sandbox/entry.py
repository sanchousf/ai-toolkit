"""
Unified high-level entrypoints for loading any CAD scene, ``.cadpkg`` package,
pushed code snippet, or static 3D asset (``.fbx``, ``.stl``, ``.step``, ...)
inside an isolated OS-sandboxed worker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from cad.core.common.paths import CADPaths
from cad.scene.package import CADPKG_EXTENSION, ExtractedPackage, extract_package_to_session
from cad.scene.trust import find_trusted_project_root, has_mark_of_the_web
from .backends import SandboxBackend, SandboxPolicy
from .proxy import SandboxSceneProxy
from .runner import SceneSandboxRunner


def is_package_file(path: Path) -> bool:
    """
    Return True if ``path`` has the ``.cadpkg`` package extension.

    Args:
        path: Filesystem path to inspect.
    """
    return path.suffix.lower() == CADPaths.PACKAGE_EXT


def is_static_3d_asset(path: Path) -> bool:
    """
    Return True if ``path`` has an importable 3D/B-rep asset extension from ``cad.core.io.formats``.

    Args:
        path: Filesystem path to inspect.
    """
    ext = path.suffix.lower()
    if not ext:
        return False
    from cad.core.io.formats import get_supported_extensions
    supported = get_supported_extensions(
        available_only=False,
        can_import=True,
        categories=("3d", "brep"),
        include_dot=True,
    )
    return ext in supported


def load_sandboxed_scene_from_code(
    code: str,
    *,
    name: str = "in_memory_scene",
    initial_params: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    timeout_s: Optional[float] = None,
    strict: Optional[bool] = None,
    backend: Optional[SandboxBackend] = None,
    progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
) -> SandboxSceneProxy:
    """
    Execute standalone Python scene code in an OS-sandboxed worker.

    When ``project_root`` is provided **and** verified against the host-owned
    Trusted Project Folders registry, the worker runs in ``trusted_project``
    tier scoped to that project folder (giving in-memory scenes access to
    project assets, sibling scenes, and ``.cad/cache`` while remaining isolated
    from the rest of the host). Untrusted or omitted ``project_root`` always
    falls back to the zero-FS ``untrusted_py`` sandbox.

    Args:
        code: Python scene source code string.
        name: Display name for the project, package, scene, or trusted key.
        initial_params: Optional dictionary of initial parameter overrides applied before first build.
        project_root: Optional active project directory; only granted scoped access if trusted.
        registry_path: Optional override path to the host-owned trust registry JSON file.
        timeout_s: Optional wall-clock timeout in seconds (``None`` uses the active sandbox profile).
        strict: Optional strict-mode override (``None`` uses global sandbox configuration).
        backend: Optional explicit ``SandboxBackend`` instance (defaults to auto-detected OS backend).
        progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
    """
    from cad.scene.loader import is_sandbox_strict
    eff_strict = is_sandbox_strict() if strict is None else bool(strict)

    trusted_root: Optional[Path] = None
    if project_root is not None:
        trusted_root = find_trusted_project_root(Path(project_root), registry_path=registry_path)

    if trusted_root is not None:
        proj_cache = CADPaths.cache_dir(trusted_root)
        proj_cache.mkdir(parents=True, exist_ok=True)
        policy = SandboxPolicy(
            tier="trusted_project",
            read_only_dirs=(trusted_root,),
            read_write_dirs=() if eff_strict else (trusted_root,),
            project_root=trusted_root,
            cache_rw_dir=proj_cache,
            timeout_s=timeout_s,
            strict=eff_strict,
        )
    else:
        policy = SandboxPolicy(tier="untrusted_py", timeout_s=timeout_s, strict=eff_strict)

    runner = SceneSandboxRunner(policy=policy, backend=backend)
    try:
        init_data = runner.init_scene(
            mode="code",
            scene_name=name,
            code=code,
            initial_params=initial_params,
            progress_cb=progress_cb,
        )
        return SandboxSceneProxy(runner, init_data, scene_key=name)
    except Exception:
        runner.close()
        raise


def load_sandboxed_scene_from_package(
    pkg_path: Path,
    *,
    scene_rel: Optional[str] = None,
    initial_params: Optional[Dict[str, Any]] = None,
    extracted: Optional[ExtractedPackage] = None,
    timeout_s: Optional[float] = None,
    strict: Optional[bool] = None,
    backend: Optional[SandboxBackend] = None,
    progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
) -> SandboxSceneProxy:
    """
    Load a scene from a ``.cadpkg`` archive inside an isolated package sandbox.

    Args:
        pkg_path: Path to the ``.cadpkg`` archive.
        scene_rel: Optional relative path of a specific scene inside a project or ``.cadpkg`` archive.
        initial_params: Optional dictionary of initial parameter overrides applied before first build.
        extracted: Optional already-extracted ``ExtractedPackage`` session to reuse.
        timeout_s: Optional wall-clock timeout in seconds (``None`` uses the active sandbox profile).
        strict: Optional strict-mode override (``None`` uses global sandbox configuration).
        backend: Optional explicit ``SandboxBackend`` instance (defaults to auto-detected OS backend).
        progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
    """
    from cad.scene.loader import is_sandbox_strict
    eff_strict = is_sandbox_strict() if strict is None else bool(strict)
    owns_extracted = extracted is None
    session_root = CADPaths.tmp_dir() if eff_strict else None
    pkg = extracted if extracted is not None else extract_package_to_session(pkg_path, session_root=session_root)

    try:
        if scene_rel is not None and scene_rel in pkg.scene_files:
            target_file = pkg.scene_files[scene_rel]
            chosen_key = scene_rel
        else:
            target_file = pkg.entry_scene_path
            chosen_key = str(pkg.manifest.get("entry_scene", target_file.name))

        merged_params: Dict[str, Any] = {}
        if chosen_key in pkg.saved_params:
            merged_params.update(pkg.saved_params[chosen_key])
        if initial_params:
            merged_params.update(initial_params)

        cache_ro = (pkg.prepacked_cache_dir,) if pkg.prepacked_cache_dir is not None else ()
        policy = SandboxPolicy(
            tier="package",
            read_only_dirs=(pkg.extract_dir,),
            project_root=pkg.extract_dir,
            cache_ro_dirs=cache_ro,
            cache_rw_dir=pkg.session_cache_dir,
            timeout_s=timeout_s,
            strict=eff_strict,
        )
        ephemeral = (pkg.extract_dir, pkg.session_cache_dir) if owns_extracted else ()
        runner = SceneSandboxRunner(policy=policy, backend=backend, ephemeral_dirs=ephemeral)
        try:
            init_data = runner.init_scene(
                mode="file",
                scene_name=target_file.stem,
                file_path=target_file,
                initial_params=merged_params or None,
                progress_cb=progress_cb,
            )
            proxy = SandboxSceneProxy(
                runner,
                init_data,
                source_path=target_file,
                package_path=pkg.package_path,
                scene_key=chosen_key,
                integrity_status=pkg.integrity_status,
                signature_status=pkg.signature_status,
                signature_signer=pkg.signature_signer,
            )
            proxy._extracted_package = pkg  # type: ignore[attr-defined]
            return proxy
        except Exception:
            runner.close()
            raise
    except Exception:
        if owns_extracted:
            pkg.cleanup()
        raise


def load_sandboxed_scene_from_file(
    file_path: Path,
    *,
    scene_rel: Optional[str] = None,
    initial_params: Optional[Dict[str, Any]] = None,
    registry_path: Optional[Path] = None,
    timeout_s: Optional[float] = None,
    strict: Optional[bool] = None,
    backend: Optional[SandboxBackend] = None,
    progress_cb: Optional[Callable[[Optional[float], Optional[str]], None]] = None,
) -> SandboxSceneProxy:
    """
    Unified sandboxed loader for any path on disk:
    - ``.cadpkg`` archive -> Package sandbox (RO extracted dir + prepacked/session cache)
    - Static 3D asset (``.fbx``, ``.stl``, ``.step``, ...) -> Single-file RO sandbox
    - ``.py`` inside Trusted Project Folder -> Project-scoped sandbox (unless Mark-of-the-Web downgrades it)
    - ``.py`` outside Trusted Project Folder -> Zero-FS untrusted sandbox

    Args:
        file_path: Path to a scene file, asset file, or config file.
        scene_rel: Optional relative path of a specific scene inside a project or ``.cadpkg`` archive.
        initial_params: Optional dictionary of initial parameter overrides applied before first build.
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
        timeout_s: Optional wall-clock timeout in seconds (``None`` uses the active sandbox profile).
        strict: Optional strict-mode override (``None`` uses global sandbox configuration).
        backend: Optional explicit ``SandboxBackend`` instance (defaults to auto-detected OS backend).
        progress_cb: Optional callback receiving ``(progress, stage)`` updates during execution.
    """
    from cad.scene.loader import is_sandbox_strict
    eff_strict = is_sandbox_strict() if strict is None else bool(strict)
    resolved = Path(file_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Scene or asset file not found: {resolved}")

    if is_package_file(resolved):
        return load_sandboxed_scene_from_package(
            resolved,
            scene_rel=scene_rel,
            initial_params=initial_params,
            timeout_s=timeout_s,
            strict=eff_strict,
            backend=backend,
            progress_cb=progress_cb,
        )

    if is_static_3d_asset(resolved):
        policy = SandboxPolicy(
            tier="static_asset",
            read_only_files=(resolved,),
            timeout_s=timeout_s,
            strict=eff_strict,
        )
        runner = SceneSandboxRunner(policy=policy, backend=backend)
        try:
            init_data = runner.init_scene(
                mode="asset",
                scene_name=resolved.stem,
                file_path=resolved,
                progress_cb=progress_cb,
            )
            return SandboxSceneProxy(runner, init_data, source_path=resolved, scene_key=resolved.name)
        except Exception:
            runner.close()
            raise

    # Python scene file: check Trusted Project Folder + Mark of the Web
    trusted_root = find_trusted_project_root(resolved, registry_path=registry_path)
    warning_banner: Optional[str] = None

    if trusted_root is not None and has_mark_of_the_web(resolved):
        trusted_root = None
        warning_banner = (
            f"'{resolved.name}' was downloaded from the internet, so it was opened in extra-safe mode "
            "without folder access. If you trust this file, right-click it in Explorer -> Properties -> Unblock."
        )

    if trusted_root is not None:
        proj_cache = CADPaths.cache_dir(trusted_root)
        proj_cache.mkdir(parents=True, exist_ok=True)
        policy = SandboxPolicy(
            tier="trusted_project",
            read_only_dirs=(trusted_root,),
            read_write_dirs=() if eff_strict else (trusted_root,),
            project_root=trusted_root,
            cache_rw_dir=proj_cache,
            timeout_s=timeout_s,
            strict=eff_strict,
        )
        runner = SceneSandboxRunner(policy=policy, backend=backend)
        try:
            init_data = runner.init_scene(
                mode="file",
                scene_name=resolved.stem,
                file_path=resolved,
                initial_params=initial_params,
                progress_cb=progress_cb,
            )
            return SandboxSceneProxy(
                runner,
                init_data,
                source_path=resolved,
                scene_key=resolved.relative_to(trusted_root).as_posix(),
                warning_banner=warning_banner,
            )
        except Exception:
            runner.close()
            raise

    # Untrusted naked .py -> host reads source text and feeds over IPC (zero external FS)
    source_code = resolved.read_text(encoding="utf-8")
    proxy = load_sandboxed_scene_from_code(
        source_code,
        name=resolved.stem,
        initial_params=initial_params,
        timeout_s=timeout_s,
        strict=eff_strict,
        backend=backend,
        progress_cb=progress_cb,
    )
    proxy.source_path = resolved
    if warning_banner:
        proxy.add_warning(warning_banner)
    return proxy


__all__ = [
    "is_package_file",
    "is_static_3d_asset",
    "load_sandboxed_scene_from_code",
    "load_sandboxed_scene_from_package",
    "load_sandboxed_scene_from_file",
]
