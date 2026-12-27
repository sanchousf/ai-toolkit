"""
Universal Scene Loader and Dynamic Reloader.
Allows CAD viewers, CLI exporters, and headless runners to discover and dynamically
load scenes from anywhere on disk (inside or outside the repository) with live hot-reloading.
"""

from __future__ import annotations
import os
import sys
import time
import inspect
import importlib
import importlib.util
from pathlib import Path
import types
from typing import Dict, Any, Optional, Type, Callable, List, Tuple, Sequence, Union

from cad.core.common.paths import CADPaths
from .base import BaseScene, EmptyScene, ErrorScene, ModelWrapperScene

_CAD_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_CAD_CORE_PREFIX = os.path.normcase(str((_CAD_PACKAGE_ROOT / "core").resolve())) + os.sep
_CAD_SCENE_PREFIX = os.path.normcase(str((_CAD_PACKAGE_ROOT / "scene").resolve())) + os.sep

_SANDBOX_MODE_ENABLED: bool = True
_SANDBOX_STRICT_ENABLED: bool = False


def set_sandbox_mode(enabled: bool) -> None:
    """Enable or disable out-of-process OS sandboxing for scene/asset loading."""
    global _SANDBOX_MODE_ENABLED
    _SANDBOX_MODE_ENABLED = bool(enabled)


def set_sandbox_strict(enabled: bool) -> None:
    """Enable or disable strict sandbox containment (all temp/env isolated inside .cad/tmp)."""
    global _SANDBOX_STRICT_ENABLED
    _SANDBOX_STRICT_ENABLED = bool(enabled)


def is_sandbox_strict() -> bool:
    """Return True if strict sandbox containment is active."""
    env_strict = os.environ.get("CAD_SANDBOX_STRICT", "").strip().lower()
    if env_strict in ("1", "true", "yes"):
        return True
    return _SANDBOX_STRICT_ENABLED


def is_inside_sandbox_worker() -> bool:
    """Return True if the current process is already running inside an OS-sandboxed worker."""
    return os.environ.get("CAD_SANDBOX_WORKER", "").strip().lower() in ("1", "true", "yes")


def is_sandbox_enabled() -> bool:
    """Return True if host-side out-of-process sandboxed scene loading is currently active."""
    if is_inside_sandbox_worker():
        # Already inside an isolated OS sandbox worker; never spawn nested workers.
        return False
    env_unsafe = os.environ.get("CAD_UNSAFE_NO_SANDBOX", "").strip().lower()
    if env_unsafe in ("1", "true", "yes"):
        return False
    env_force = os.environ.get("CAD_SANDBOX", "").strip().lower()
    if env_force in ("1", "true", "yes"):
        return True
    return _SANDBOX_MODE_ENABLED


def _normalize_dir_prefixes(directories: Sequence[Path]) -> Tuple[str, ...]:
    """Pre-compute normalized directory prefixes for fast in-memory module filtering."""
    prefixes: List[str] = []
    for d in directories:
        norm = os.path.normcase(os.path.abspath(str(d)))
        if not norm.endswith(os.sep):
            norm += os.sep
        if norm not in prefixes:
            prefixes.append(norm)
    return tuple(prefixes)


def _iter_local_modules(
    directories: Sequence[Path],
    exclude_files: Optional[set[Path]] = None,
) -> List[Tuple[str, Any, Path]]:
    """Return ``(mod_name, module, resolved_path)`` for user .py modules inside ``directories``."""
    dir_prefixes = _normalize_dir_prefixes(directories)
    if not dir_prefixes:
        return []

    excluded_norm = (
        {os.path.normcase(os.path.abspath(str(p))) for p in exclude_files}
        if exclude_files
        else set()
    )

    matches: List[Tuple[str, Any, Path]] = []
    for mod_name, mod in list(sys.modules.items()):
        if not mod or not mod_name:
            continue
        if mod_name == "cad" or mod_name.startswith(("cad.", "tests.", "_pytest.", "pytest")):
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file or not isinstance(mod_file, (str, os.PathLike)):
            continue
        mod_file_str = os.fspath(mod_file)
        if not mod_file_str.lower().endswith(".py"):
            continue
        norm_file = os.path.normcase(os.path.abspath(mod_file_str))
        if not norm_file.startswith(dir_prefixes):
            continue
        if norm_file in excluded_norm:
            continue
        if "site-packages" in norm_file or "dist-packages" in norm_file:
            continue
        if norm_file.startswith(_CAD_CORE_PREFIX) or norm_file.startswith(_CAD_SCENE_PREFIX):
            continue
        p = Path(mod_file_str)
        if p.is_file():
            matches.append((mod_name, mod, p))
    return matches


def _file_signature(path: Optional[Path]) -> Optional[Tuple[int, int]]:
    """Return ``(st_mtime_ns, st_size)`` signature for ``path``, or None if missing."""
    if path is None:
        return None
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _scene_watch_dirs(file_path: Path) -> List[Path]:
    """Return local directories to watch for helper .py modules used by a scene file."""
    parent = file_path.parent.resolve()
    dirs = [parent]
    if parent.name == "scenes":
        grandparent = parent.parent.resolve()
        if grandparent != _CAD_PACKAGE_ROOT and grandparent != _CAD_PACKAGE_ROOT.parent:
            dirs.append(grandparent)
    return dirs


def _snapshot_local_module_mtimes(
    directories: Sequence[Path],
    exclude_files: Optional[set[Path]] = None,
) -> Dict[str, Tuple[Path, Tuple[int, int]]]:
    """Capture ``module_name -> (path, (mtime_ns, size))`` for currently imported local modules."""
    snapshot: Dict[str, Tuple[Path, Tuple[int, int]]] = {}
    for m_name, m_val, p in _iter_local_modules(directories, exclude_files=exclude_files):
        sig = getattr(m_val, "__cad_loaded_sig__", None)
        if sig is None:
            sig = _file_signature(p)
            if sig is not None:
                setattr(m_val, "__cad_loaded_sig__", sig)
        if sig is not None:
            snapshot[m_name] = (p, sig)
    return snapshot


def reload_changed_local_modules(
    directories: Sequence[Path],
    exclude_files: Optional[set[Path]] = None,
) -> List[str]:
    """
    Reload already-imported local helper ``.py`` modules under ``directories``
    whose file signature (mtime_ns or size) on disk changed since they were last loaded.
    Core ``cad.*`` framework modules are never reloaded.
    """
    reloaded: List[str] = []
    local_mods = _iter_local_modules(directories, exclude_files=exclude_files)
    if not local_mods:
        return reloaded

    importlib.invalidate_caches()
    for m_name, m_val, p in local_mods:
        current_sig = _file_signature(p)
        if current_sig is None:
            continue
        loaded_sig = getattr(m_val, "__cad_loaded_sig__", None)
        if loaded_sig is None:
            setattr(m_val, "__cad_loaded_sig__", current_sig)
            continue
        if current_sig != loaded_sig:
            try:
                new_mod = importlib.reload(m_val)
                setattr(new_mod, "__cad_loaded_sig__", current_sig)
                reloaded.append(m_name)
            except Exception:
                pass
    return reloaded


def _is_scene_class(attr: Any) -> bool:
    """Check if attr is a BaseScene subclass (supporting duck typing across packages)."""
    if not isinstance(attr, type):
        return False
    if attr.__name__ in ("BaseScene", "CadScene", "ErrorScene", "EmptyScene", "ModelWrapperScene"):
        return False
    if issubclass(attr, BaseScene):
        return True
    return any(base.__name__ in ("BaseScene", "CadScene") for base in attr.__mro__)


def _extract_scene_from_module(
    mod: Any,
    fallback_name: str,
) -> Tuple[Optional[Type[BaseScene]], Callable[[], BaseScene], str]:
    """Helper to extract a BaseScene subclass, create_scene factory, or model object from a module."""
    scene_cls: Optional[Type[BaseScene]] = None
    if hasattr(mod, "Scene") and _is_scene_class(mod.Scene):
        scene_cls = mod.Scene
    else:
        for attr_name in dir(mod):
            attr = getattr(mod, attr_name)
            if _is_scene_class(attr):
                scene_cls = attr
                break

    display_name = fallback_name
    factory: Optional[Callable[[], BaseScene]] = None
    if scene_cls is not None:
        display_name = getattr(scene_cls, "name", fallback_name)
        factory = getattr(mod, "create_scene", lambda cls=scene_cls: cls())
    elif hasattr(mod, "create_scene") and callable(mod.create_scene):
        display_name = getattr(mod.create_scene, "name", fallback_name)
        orig_factory = mod.create_scene

        def wrapped_factory() -> BaseScene:
            res = orig_factory()
            if isinstance(res, BaseScene):
                return res
            return ModelWrapperScene(res, name=display_name)

        factory = wrapped_factory
    elif hasattr(mod, "model"):
        model_obj = getattr(mod, "model")
        display_name = getattr(model_obj, "name", fallback_name)
        factory = lambda: ModelWrapperScene(getattr(mod, "model"), name=display_name)
    else:
        raise ValueError(
            f"Module '{fallback_name}' does not define a BaseScene subclass, 'create_scene()', or 'model' object."
        )

    return scene_cls, factory, display_name


def _snapshot_sandbox_project_py_mtimes(
    file_path: Path,
    *,
    max_files: int = 500,
) -> Dict[str, Tuple[Path, Tuple[int, int]]]:
    """
    Snapshot ``rel_path -> (path, (mtime_ns, size))`` for helper ``.py`` files inside a
    sandboxed Trusted Project Folder (respecting ``.cadignore`` / default exclusions).
    """
    resolved = file_path.resolve()
    if resolved.suffix.lower() != CADPaths.PYTHON_EXT:
        return {}
    try:
        from .trust import find_trusted_project_root
        from .package import is_ignored_by_patterns, load_pack_ignore_rules

        trusted_root = find_trusted_project_root(resolved)
        if trusted_root is None or not trusted_root.is_dir():
            return {}
        ignore_rules, _ = load_pack_ignore_rules(trusted_root)
        has_negations = any(neg for neg, _, _ in ignore_rules)
    except Exception:
        return {}

    snapshot: Dict[str, Tuple[Path, Tuple[int, int]]] = {}
    for dirpath, dirnames, filenames in os.walk(trusted_root, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs: List[str] = []
        for d in dirnames:
            d_path = cur_dir / d
            if d_path.is_symlink() or d == CADPaths.DIR_NAME:
                continue
            d_rel = d_path.relative_to(trusted_root).as_posix()
            if not has_negations and is_ignored_by_patterns(d_rel, True, ignore_rules):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in filenames:
            if not fname.endswith(CADPaths.PYTHON_EXT):
                continue
            fpath = cur_dir / fname
            if fpath.is_symlink():
                continue
            try:
                f_res = fpath.resolve()
            except OSError:
                continue
            if f_res == resolved:
                continue
            rel = f_res.relative_to(trusted_root).as_posix()
            if is_ignored_by_patterns(rel, False, ignore_rules):
                continue
            sig = _file_signature(f_res)
            if sig is not None:
                snapshot[rel] = (f_res, sig)
                if len(snapshot) >= max_files:
                    return snapshot
    return snapshot


class SceneEntry:
    """Metadata container and dynamic module reloader for a loaded CAD scene."""

    def __init__(
        self,
        key: str,
        display_name: str,
        stem: str,
        module_name: str,
        file_path: Optional[Path],
        factory: Callable[[], BaseScene],
        scene_cls: Optional[Type[BaseScene]] = None,
        code: Optional[str] = None,
        sandboxed: bool = False,
        project_root: Optional[Path] = None,
    ):
        self.key: str = key
        self.display_name: str = display_name
        self.stem: str = stem
        self.module_name: str = module_name
        self.file_path: Optional[Path] = file_path
        self.factory: Callable[[], BaseScene] = factory
        self.scene_cls: Optional[Type[BaseScene]] = scene_cls
        self.code: Optional[str] = code
        self.sandboxed: bool = bool(sandboxed)
        self.project_root: Optional[Path] = Path(project_root).resolve() if project_root is not None else None
        self.last_mtime: float = (
            file_path.stat().st_mtime
            if (file_path and file_path.exists())
            else (time.time() if code is not None else 0.0)
        )
        self._last_file_sig: Optional[Tuple[int, int]] = (
            _file_signature(file_path) if (file_path and file_path.exists()) else None
        )
        self._dependency_mtimes: Dict[str, Tuple[Path, Tuple[int, int]]] = (
            self._capture_dependency_mtimes()
            if (file_path and file_path.exists())
            else {}
        )

    def _capture_dependency_mtimes(self) -> Dict[str, Tuple[Path, Tuple[int, int]]]:
        if not self.file_path or not self.file_path.exists():
            return {}
        if self.sandboxed:
            return _snapshot_sandbox_project_py_mtimes(self.file_path)
        return _snapshot_local_module_mtimes(
            _scene_watch_dirs(self.file_path),
            exclude_files={self.file_path.resolve()},
        )

    def mark_file_seen(self) -> None:
        """Record current on-disk signatures for this scene file and its local helper modules."""
        if self.file_path and self.file_path.exists():
            try:
                st = self.file_path.stat()
                self.last_mtime = st.st_mtime
                self._last_file_sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                pass
            self._dependency_mtimes = self._capture_dependency_mtimes()

    def has_file_changed(self) -> bool:
        """Return True if this scene's .py file or any tracked local helper .py module changed on disk."""
        if self.file_path and self.file_path.exists():
            try:
                st = self.file_path.stat()
                cur_sig = (st.st_mtime_ns, st.st_size)
                if self._last_file_sig is not None and cur_sig != self._last_file_sig:
                    return True
                if st.st_mtime > self.last_mtime:
                    return True
            except OSError:
                pass
        for _, (dep_path, dep_sig) in list(self._dependency_mtimes.items()):
            cur_dep_sig = _file_signature(dep_path)
            if cur_dep_sig is not None and cur_dep_sig != dep_sig:
                return True
        return False

    @property
    def cls(self) -> Optional[Type[BaseScene]]:
        """Convenience alias for self.scene_cls."""
        return self.scene_cls

    def get_code(self) -> Optional[str]:
        """Return the source code string of this scene (if loaded in-memory or from file on disk)."""
        if self.code is not None:
            return self.code
        if self.file_path and self.file_path.exists():
            try:
                return self.file_path.read_text(encoding="utf-8")
            except Exception:
                return None
        return None

    def update_code(self, new_code: str) -> BaseScene:
        """Update the in-memory Python code string and immediately reload scene geometry."""
        self.code = new_code
        return self.reload()

    def reload(self) -> BaseScene:
        """Reload underlying python module from disk or in-memory code and return a fresh scene instance."""
        if getattr(self, "sandboxed", False):
            self.mark_file_seen()
            if self.code is not None:
                from .sandbox.entry import load_sandboxed_scene_from_code
                return load_sandboxed_scene_from_code(
                    self.code,
                    name=self.stem,
                    project_root=self.project_root,
                )
            return self.factory()

        if self.code is not None:
            mod = sys.modules.get(self.module_name)
            if mod is None:
                mod = types.ModuleType(self.module_name)
                mod.__file__ = f"<in-memory:{self.stem}>"
                mod.__loader__ = None
                sys.modules[self.module_name] = mod
            compiled = compile(self.code, f"<in-memory:{self.stem}>", "exec")
            exec(compiled, mod.__dict__)

            scene_cls, factory, disp_name = _extract_scene_from_module(mod, self.stem)
            if scene_cls is not None:
                self.scene_cls = scene_cls
            if factory is not None:
                self.factory = factory
            if disp_name:
                self.display_name = disp_name
            self.last_mtime = time.time()
            return self.factory()

        if not self.file_path or not self.file_path.exists():
            return self.factory()

        parent_dir_path = self.file_path.parent.resolve()
        watch_dirs = _scene_watch_dirs(self.file_path)
        for d in watch_dirs:
            d_str = str(d)
            if d_str not in sys.path:
                sys.path.insert(0, d_str)

        importlib.invalidate_caches()
        reload_changed_local_modules(
            watch_dirs,
            exclude_files={self.file_path.resolve()},
        )

        # If this entry previously failed and was an ErrorScene, try re-importing fresh via load_scene_from_file
        if self.scene_cls is ErrorScene or not hasattr(sys.modules.get(self.module_name, None), "__file__"):
            sys.modules.pop(self.module_name, None)
            fresh_entry = load_scene_from_file(self.file_path)
            self.key = fresh_entry.key
            self.display_name = fresh_entry.display_name
            self.stem = fresh_entry.stem
            self.module_name = fresh_entry.module_name
            self.factory = fresh_entry.factory
            self.scene_cls = fresh_entry.scene_cls
            self.mark_file_seen()
            return self.factory()

        # Dynamic loading via spec for files anywhere on disk
        try:
            spec = importlib.util.spec_from_file_location(self.module_name, str(self.file_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[self.module_name] = mod
                spec.loader.exec_module(mod)
            elif self.module_name in sys.modules:
                mod = importlib.reload(sys.modules[self.module_name])
            else:
                mod = importlib.import_module(self.module_name)
        except Exception:
            if self.module_name in sys.modules:
                mod = importlib.reload(sys.modules[self.module_name])
            else:
                raise

        file_sig = _file_signature(self.file_path)
        if file_sig is not None:
            setattr(mod, "__cad_loaded_sig__", file_sig)

        scene_cls, factory, disp_name = _extract_scene_from_module(mod, self.stem)
        if scene_cls is not None:
            self.scene_cls = scene_cls
            self.factory = factory
        elif factory is not None:
            self.factory = factory

        self.mark_file_seen()
        return self.factory()


def _extract_display_name_via_ast(py_path: Path, fallback: str) -> str:
    """Safely inspect a .py scene file with AST (zero execution) to extract ``class ...: name = '...'``."""
    try:
        import ast
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.Assign):
                        for tgt in item.targets:
                            if isinstance(tgt, ast.Name) and tgt.id == "name":
                                if isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                                    val = item.value.value.strip()
                                    if val:
                                        return val
                    elif isinstance(item, ast.AnnAssign):
                        if isinstance(item.target, ast.Name) and item.target.id == "name":
                            if isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                                val = item.value.value.strip()
                                if val:
                                    return val
    except Exception:
        pass
    return fallback


def load_scene_from_file(
    file_path: Union[str, Path],
    sandbox: Optional[bool] = None,
) -> SceneEntry:
    """
    Load an arbitrary standalone scene Python file from anywhere on disk.
    
    Args:
        file_path: Absolute or relative path to a .py file defining a BaseScene or create_scene().
        
    Returns:
        SceneEntry wrapping the loaded scene with live reload capability.
    """
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Scene file not found: {p}")

    stem = p.stem
    ext = p.suffix.lower()

    in_worker = is_inside_sandbox_worker()
    use_sandbox = (ext == CADPaths.PACKAGE_EXT) or (
        False if in_worker else (sandbox if sandbox is not None else is_sandbox_enabled())
    )
    if use_sandbox:
        from .sandbox.entry import load_sandboxed_scene_from_file

        display_name = stem
        if ext == CADPaths.PACKAGE_EXT:
            try:
                import json, zipfile
                with zipfile.ZipFile(p, "r") as zf:
                    if CADPaths.MANIFEST_FILE in zf.namelist():
                        m = json.loads(zf.read(CADPaths.MANIFEST_FILE).decode("utf-8"))
                        if isinstance(m, dict) and m.get("name"):
                            display_name = str(m["name"])
            except Exception:
                pass
        elif ext == CADPaths.PYTHON_EXT:
            display_name = _extract_display_name_via_ast(p, stem)

        key = f"{display_name} ({p.name})" if ext != CADPaths.PYTHON_EXT else f"{display_name} ({stem})"

        def _sandbox_factory(target: Path = p) -> BaseScene:
            return load_sandboxed_scene_from_file(target)

        return SceneEntry(
            key=key,
            display_name=display_name,
            stem=stem,
            module_name=f"sandbox_{stem}_{abs(hash(str(p))) % 100000}",
            file_path=p,
            factory=_sandbox_factory,
            sandboxed=True,
        )

    # Direct 3D / B-rep model loading into a scene (derived from central format registry)
    from ..core.io.formats import get_supported_extensions
    model_exts = set(get_supported_extensions(available_only=False, can_import=True, categories=("3d", "brep")))
    if ext in model_exts:
        from ..core.io.loader import CADLoader
        if not in_worker:
            from .sandbox.backends.base import emit_sandbox_warning

            emit_sandbox_warning(
                f"Opening 3D model '{p.name}' with safety sandbox OFF. Avoid opening untrusted files in this mode."
            )
        model = CADLoader.load(p)
        display_name = getattr(model, "name", stem) or stem
        key = f"{display_name} ({p.name})"
        return SceneEntry(
            key=key,
            display_name=display_name,
            stem=stem,
            module_name=f"mesh_{stem}_{abs(hash(str(p))) % 100000}",
            file_path=p,
            factory=lambda: ModelWrapperScene(CADLoader.load(p), name=display_name),
        )

    if not in_worker:
        from .sandbox.backends.base import emit_sandbox_warning
        emit_sandbox_warning(
            f"Opening scene '{p.name}' with safety sandbox OFF — it has full access to your files and internet. "
            "Avoid opening untrusted scenes."
        )

    parent_dir = str(p.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    # Check if this exact file is already imported in sys.modules
    existing_mod_name = None
    p_resolved_str = str(p)
    for m_name, m_val in list(sys.modules.items()):
        if m_val and getattr(m_val, "__file__", None):
            try:
                m_file = m_val.__file__
                if m_file == p_resolved_str or os.path.abspath(m_file) == p_resolved_str:
                    existing_mod_name = m_name
                    break
            except Exception:
                pass

    if existing_mod_name:
        module_name = existing_mod_name
    elif p.parent.name == "scenes":
        module_name = f"scenes.{stem}"
    else:
        module_name = f"scene_{stem}_{abs(hash(str(p))) % 100000}"

    file_sig = _file_signature(p)
    reloaded_deps = reload_changed_local_modules(_scene_watch_dirs(p), exclude_files={p})

    mod = None
    if existing_mod_name and existing_mod_name in sys.modules and not reloaded_deps:
        candidate_mod = sys.modules[existing_mod_name]
        loaded_sig = getattr(candidate_mod, "__cad_loaded_sig__", None)
        if loaded_sig is None and file_sig is not None:
            # First time loader sees a module already imported via standard import:
            # record its current signature as baseline and reuse it until the file changes on disk.
            setattr(candidate_mod, "__cad_loaded_sig__", file_sig)
            loaded_sig = file_sig
        if file_sig is not None and file_sig == loaded_sig:
            has_scene = hasattr(candidate_mod, "Scene") and _is_scene_class(candidate_mod.Scene)
            if not has_scene:
                for attr_name in dir(candidate_mod):
                    attr = getattr(candidate_mod, attr_name, None)
                    if _is_scene_class(attr):
                        has_scene = True
                        break
            if not has_scene and hasattr(candidate_mod, "create_scene") and callable(candidate_mod.create_scene):
                has_scene = True
            if has_scene:
                mod = candidate_mod

    if mod is None:
        importlib.invalidate_caches()
        spec = importlib.util.spec_from_file_location(module_name, str(p))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module specification from {p}")

        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        if file_sig is not None:
            setattr(mod, "__cad_loaded_sig__", file_sig)

    scene_cls, factory, display_name = _extract_scene_from_module(mod, stem)
    key = f"{display_name} ({stem})"
    return SceneEntry(
        key=key,
        display_name=display_name,
        stem=stem,
        module_name=module_name,
        file_path=p,
        factory=factory,
        scene_cls=scene_cls,
    )


def load_scene_from_code(
    code: str,
    name: str = "in_memory_scene",
    module_name: Optional[str] = None,
    sandbox: Optional[bool] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> SceneEntry:
    """
    Compile and load a standalone scene from an in-memory Python script string.
    
    Args:
        code: Python source code string defining a BaseScene subclass, create_scene() function,
              or a model object.
        name: Logical name/stem for the in-memory scene.
        module_name: Optional custom module name in sys.modules.
        sandbox: Override whether to run inside an isolated OS-sandboxed worker.
        project_root: Optional active project root directory. In sandbox mode, scoped
            project access is granted **only** if this directory is verified in the
            Trusted Project Folders registry; untrusted folders fall back to zero-FS mode.
        
    Returns:
        SceneEntry wrapping the in-memory scene with live reload capability.
    """
    resolved_project_root = Path(project_root).expanduser().resolve() if project_root is not None else None
    in_worker = is_inside_sandbox_worker()
    use_sandbox = False if in_worker else (sandbox if sandbox is not None else is_sandbox_enabled())
    if use_sandbox:
        from .sandbox.entry import load_sandboxed_scene_from_code

        stem = name
        mod_name = module_name or f"sandbox_mem_{stem}_{abs(hash(code + stem)) % 1000000}"
        key = f"{stem} ({stem})"
        return SceneEntry(
            key=key,
            display_name=stem,
            stem=stem,
            module_name=mod_name,
            file_path=None,
            factory=lambda c=code, n=stem, pr=resolved_project_root: load_sandboxed_scene_from_code(
                c,
                name=n,
                project_root=pr,
            ),
            code=code,
            sandboxed=True,
            project_root=resolved_project_root,
        )

    if not in_worker:
        from .sandbox.backends.base import emit_sandbox_warning
        emit_sandbox_warning(
            f"Running scene '{name}' with safety sandbox OFF — it has full access to your files and internet. "
            "Avoid running untrusted scenes."
        )

    stem = name
    mod_name = module_name or f"in_memory_{stem}_{abs(hash(code + stem)) % 1000000}"
    mod = types.ModuleType(mod_name)
    mod.__file__ = f"<in-memory:{stem}>"
    mod.__loader__ = None
    sys.modules[mod_name] = mod

    compiled = compile(code, f"<in-memory:{stem}>", "exec")
    exec(compiled, mod.__dict__)

    scene_cls, factory, display_name = _extract_scene_from_module(mod, stem)
    key = f"{display_name} ({stem})"

    return SceneEntry(
        key=key,
        display_name=display_name,
        stem=stem,
        module_name=mod_name,
        file_path=None,
        factory=factory,
        scene_cls=scene_cls,
        code=code,
    )


def _extract_display_name_from_source(source: str, fallback: str) -> str:
    """Safely extract a BaseScene subclass ``name = '...'`` attribute from Python source text via AST."""
    import ast
    try:
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if isinstance(target, ast.Name) and target.id == "name":
                                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                                    val = stmt.value.value.strip()
                                    if val:
                                        return val
    except Exception:
        pass
    return fallback


def _read_zip_member_bounded(zf: Any, member_name: str, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` from a ZIP member to prevent host OOM on zip bombs."""
    chunks: List[bytes] = []
    total = 0
    with zf.open(member_name, "r") as src:
        while True:
            chunk = src.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"Package entry {member_name!r} exceeds {max_bytes} bytes inspection limit."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def load_scenes_from_package(pkg_path: Union[str, Path]) -> List[SceneEntry]:
    """
    Inspect a ``.cadpkg`` archive and return a ``SceneEntry`` for every scene inside it,
    with the package's ``entry_scene`` ordered first.
    """
    import json
    import zipfile
    from .package import validate_package_manifest
    from .sandbox.entry import load_sandboxed_scene_from_package

    p = Path(pkg_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Package file not found: {p}")

    entry_rel: Optional[str] = None
    scene_rels: List[str] = []
    source_by_rel: Dict[str, str] = {}

    with zipfile.ZipFile(p, "r") as zf:
        names = zf.namelist()
        if CADPaths.MANIFEST_FILE not in names:
            raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT} archive (missing {CADPaths.MANIFEST_FILE}): {p.name}")
        try:
            raw_manifest = json.loads(
                _read_zip_member_bounded(zf, CADPaths.MANIFEST_FILE, max_bytes=1024 * 1024).decode("utf-8")
            )
        except Exception as exc:
            raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT} archive (corrupt {CADPaths.MANIFEST_FILE}): {p.name}") from exc
        manifest = validate_package_manifest(raw_manifest, p.name)

        if isinstance(manifest.get("entry_scene"), str) and manifest["entry_scene"].strip():
            entry_rel = manifest["entry_scene"].replace("\\", "/").lstrip("/")
        raw_scenes = manifest.get("scenes")
        if isinstance(raw_scenes, list):
            for s in raw_scenes:
                if isinstance(s, str) and s.strip():
                    norm_s = s.replace("\\", "/").lstrip("/")
                    if norm_s in names and norm_s not in scene_rels:
                        scene_rels.append(norm_s)

        if not scene_rels:
            for n in sorted(names):
                norm_n = n.replace("\\", "/")
                if norm_n.endswith(CADPaths.PYTHON_EXT) and not Path(norm_n).name.startswith("_"):
                    scene_rels.append(norm_n)

        if entry_rel and entry_rel in names:
            if entry_rel in scene_rels:
                scene_rels.remove(entry_rel)
            scene_rels.insert(0, entry_rel)

        for rel in scene_rels:
            try:
                source_by_rel[rel] = _read_zip_member_bounded(
                    zf, rel, max_bytes=4 * 1024 * 1024
                ).decode("utf-8", errors="replace")
            except Exception:
                pass

    if not scene_rels:
        raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT} archive (contains no .py scene files): {p.name}")

    entries: List[SceneEntry] = []
    used_keys: set[str] = set()
    for idx, rel in enumerate(scene_rels):
        sc_stem = Path(rel).stem
        display = _extract_display_name_from_source(source_by_rel.get(rel, ""), sc_stem)
        key = f"{display} ({sc_stem})"
        if key in used_keys:
            key = f"{display} ({rel})"
        used_keys.add(key)

        def _pkg_scene_factory(target: Path = p, rel_path: str = rel) -> BaseScene:
            return load_sandboxed_scene_from_package(target, scene_rel=rel_path)

        entries.append(
            SceneEntry(
                key=key,
                display_name=display,
                stem=sc_stem,
                module_name=f"cadpkg_{p.stem}_{idx}_{abs(hash(rel)) % 100000}",
                file_path=p,
                factory=_pkg_scene_factory,
                sandboxed=True,
            )
        )
    return entries


def discover_scenes(
    directories: Optional[Sequence[Union[str, Path]]] = None,
    explicit_files: Optional[Sequence[Union[str, Path]]] = None,
) -> Dict[str, SceneEntry]:
    """
    Dynamically discover all available scenes across one or more directories
    plus any explicitly specified individual scene files.
    
    Returns:
        Dict mapping display key -> SceneEntry.
    """
    scenes: Dict[str, SceneEntry] = {}

    if isinstance(directories, (str, Path)):
        directories = [directories]
    if isinstance(explicit_files, (str, Path)):
        explicit_files = [explicit_files]

    # 1. Load explicit scene files
    if explicit_files:
        for f in explicit_files:
            try:
                f_resolved = Path(f).expanduser().resolve()
                if f_resolved.suffix.lower() == CADPaths.PACKAGE_EXT:
                    for pkg_entry in load_scenes_from_package(f_resolved):
                        scenes[pkg_entry.key] = pkg_entry
                else:
                    entry = load_scene_from_file(f)
                    scenes[entry.key] = entry
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"[WARN] Failed to load explicit scene file '{f}': {e}")
                f_path = Path(f).expanduser().resolve()
                err_entry = SceneEntry(
                    key=f"[!] {f_path.stem} (broken)",
                    display_name=f"[!] {f_path.stem}",
                    stem=f_path.stem,
                    module_name=f"error_{f_path.stem}",
                    file_path=f_path,
                    factory=lambda p=f_path, err=e, trace=tb: ErrorScene(
                        scene_name=p.stem,
                        error=err,
                        traceback_str=trace,
                        file_path=p,
                    ),
                    scene_cls=ErrorScene,
                )
                scenes[err_entry.key] = err_entry

    # 2. Scan directories
    if directories:
        for d in directories:
            dir_path = Path(d).expanduser().resolve()
            if not dir_path.is_dir():
                continue

            if str(dir_path) not in sys.path:
                sys.path.insert(0, str(dir_path))

            scan_dirs = []
            for sub_name in ["scenes", "cad/scenes"]:
                sub_scenes = dir_path / sub_name
                if sub_scenes.is_dir() and sub_scenes != dir_path and sub_scenes not in scan_dirs:
                    scan_dirs.append(sub_scenes)
                    if str(sub_scenes) not in sys.path:
                        sys.path.insert(0, str(sub_scenes))

            if not scan_dirs:
                scan_dirs = [dir_path]

            ignored_stems = {"view", "save", "check", "remesh", "setup", "conftest"}
            for s_dir in scan_dirs:
                for py_file in sorted(s_dir.glob("*.py")):
                    if py_file.stem.startswith("__") or py_file.stem.lower() in ignored_stems:
                        continue
                    try:
                        entry = load_scene_from_file(py_file)
                        scenes[entry.key] = entry
                    except Exception:
                        # Silently ignore non-scene helper scripts in scene directory
                        pass

    return scenes


def resolve_scene(
    scene_entries: Dict[str, SceneEntry],
    query: Optional[str] = None,
) -> Tuple[str, SceneEntry]:
    """
    Resolve a matching SceneEntry from discovered scenes or an on-the-fly file path.
    
    Resolution order:
    1. If query is a direct existing file path or ends with '.py': load on the fly.
    2. Exact display key or name match.
    3. Stem match inside parentheses or file stem.
    4. Substring match.
    5. First available scene.
    """
    if query:
        q_path = Path(query.strip()).expanduser().resolve()
        from ..core.io.formats import get_supported_extensions
        all_import_exts = tuple(get_supported_extensions(available_only=False, can_import=True))
        if q_path.is_file() or query.strip().lower().endswith(all_import_exts):
            if q_path.suffix.lower() == CADPaths.PACKAGE_EXT:
                # Reuse already-discovered package scenes (entry_scene is first)
                for k, existing in scene_entries.items():
                    if existing.file_path is not None and existing.file_path.resolve() == q_path:
                        return k, existing
                try:
                    pkg_entries = load_scenes_from_package(q_path)
                    for pe in pkg_entries:
                        scene_entries[pe.key] = pe
                    return pkg_entries[0].key, pkg_entries[0]
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc()
                    print(f"[WARN] Failed to load package '{q_path}': {e}")
                    err_entry = SceneEntry(
                        key=f"[!] {q_path.stem} (broken)",
                        display_name=f"[!] {q_path.stem}",
                        stem=q_path.stem,
                        module_name=f"error_{q_path.stem}",
                        file_path=q_path,
                        factory=lambda p=q_path, err=e, trace=tb: ErrorScene(
                            scene_name=p.stem,
                            error=err,
                            traceback_str=trace,
                            file_path=p,
                        ),
                        scene_cls=ErrorScene,
                    )
                    scene_entries[err_entry.key] = err_entry
                    return err_entry.key, err_entry
            try:
                entry = load_scene_from_file(q_path)
                scene_entries[entry.key] = entry
                return entry.key, entry
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"[WARN] Failed to load scene from '{q_path}': {e}")
                err_entry = SceneEntry(
                    key=f"[!] {q_path.stem} (broken)",
                    display_name=f"[!] {q_path.stem}",
                    stem=q_path.stem,
                    module_name=f"error_{q_path.stem}",
                    file_path=q_path,
                    factory=lambda p=q_path, err=e, trace=tb: ErrorScene(
                        scene_name=p.stem,
                        error=err,
                        traceback_str=trace,
                        file_path=p,
                    ),
                    scene_cls=ErrorScene,
                )
                scene_entries[err_entry.key] = err_entry
                return err_entry.key, err_entry

    if not scene_entries:
        empty_entry = SceneEntry(
            key="Empty Scene (empty)",
            display_name="Empty Scene",
            stem="empty",
            module_name="empty",
            file_path=None,
            factory=EmptyScene,
            scene_cls=EmptyScene,
        )
        scene_entries[empty_entry.key] = empty_entry
        return empty_entry.key, empty_entry

    names = list(scene_entries.keys())

    if not query:
        # Default: first discovered scene
        return names[0], scene_entries[names[0]]

    q = query.strip().lower()

    # 1. Exact match
    for name in names:
        if q == name.lower():
            return name, scene_entries[name]

    # 2. Match stem inside parentheses, e.g. "test" from "3D Primitives & SDF (test)"
    for name in names:
        if f"({q})" in name.lower() or name.lower().endswith(f"({q})"):
            return name, scene_entries[name]

    # 3. Match stem attribute directly
    for name, entry in scene_entries.items():
        if q == entry.stem.lower():
            return name, entry

    # 4. Substring match
    for name in names:
        if q in name.lower():
            return name, scene_entries[name]

    avail = "\n  - " + "\n  - ".join(names)
    raise ValueError(f"Scene '{query}' not found. Available scenes:{avail}")


class SceneLoader:
    """
    Universal Scene Loader and Manager.
    Provides directory scanning, file loading, scene resolving, and live reloading.
    """

    def __init__(
        self,
        directories: Optional[Sequence[Union[str, Path]]] = None,
        explicit_files: Optional[Sequence[Union[str, Path]]] = None,
    ):
        self.directories: List[Path] = [Path(d).expanduser().resolve() for d in (directories or [])]
        self.explicit_files: List[Path] = [Path(f).expanduser().resolve() for f in (explicit_files or [])]
        self.scenes: Dict[str, SceneEntry] = {}
        if self.directories or self.explicit_files:
            self.discover()

    def discover(self) -> Dict[str, SceneEntry]:
        """Discover scenes across all configured directories and explicit files."""
        self.scenes = discover_scenes(
            directories=self.directories,
            explicit_files=self.explicit_files,
        )
        return self.scenes

    def load_file(self, file_path: Union[str, Path]) -> SceneEntry:
        """Dynamically load an individual scene file from disk."""
        entry = load_scene_from_file(file_path)
        self.scenes[entry.key] = entry
        return entry

    def load_code(self, code: str, name: str = "in_memory_scene") -> SceneEntry:
        """Dynamically load an in-memory scene from Python code string."""
        entry = load_scene_from_code(code, name=name)
        self.scenes[entry.key] = entry
        return entry

    def resolve(self, query: Optional[str] = None) -> Tuple[str, SceneEntry]:
        """Resolve a scene entry matching query."""
        return resolve_scene(self.scenes, query)

    # Static convenience methods
    load_from_file = staticmethod(load_scene_from_file)
    load_from_code = staticmethod(load_scene_from_code)
    discover_scenes = staticmethod(discover_scenes)
    resolve_scene = staticmethod(resolve_scene)


__all__ = [
    "BaseScene",
    "SceneEntry",
    "SceneLoader",
    "load_scene_from_file",
    "load_scene_from_code",
    "discover_scenes",
    "resolve_scene",
]

