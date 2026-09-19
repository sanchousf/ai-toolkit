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
from typing import Dict, Any, Optional, Type, Callable, List, Tuple, Sequence, Union

from .base import BaseScene, EmptyScene, ErrorScene


def _is_scene_class(attr: Any) -> bool:
    """Check if attr is a BaseScene subclass (supporting duck typing across packages)."""
    if not isinstance(attr, type):
        return False
    if attr.__name__ in ("BaseScene", "ErrorScene", "EmptyScene"):
        return False
    if issubclass(attr, BaseScene):
        return True
    return any(base.__name__ == "BaseScene" for base in attr.__mro__)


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
    ):
        self.key: str = key
        self.display_name: str = display_name
        self.stem: str = stem
        self.module_name: str = module_name
        self.file_path: Optional[Path] = file_path
        self.factory: Callable[[], BaseScene] = factory
        self.scene_cls: Optional[Type[BaseScene]] = scene_cls
        self.last_mtime: float = (
            file_path.stat().st_mtime if (file_path and file_path.exists()) else 0.0
        )

    @property
    def cls(self) -> Optional[Type[BaseScene]]:
        """Convenience alias for self.scene_cls."""
        return self.scene_cls

    def reload(self) -> BaseScene:
        """Reload underlying python module from disk and return a fresh scene instance."""
        if not self.file_path or not self.file_path.exists():
            return self.factory()

        parent_dir = str(self.file_path.parent.resolve())
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)

        importlib.invalidate_caches()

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
            self.last_mtime = self.file_path.stat().st_mtime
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

        scene_cls: Optional[Type[BaseScene]] = None
        if hasattr(mod, "Scene") and isinstance(mod.Scene, type) and issubclass(mod.Scene, BaseScene):
            scene_cls = mod.Scene
        else:
            for attr_name in dir(mod):
                attr = getattr(mod, attr_name)
                if isinstance(attr, type) and issubclass(attr, BaseScene) and attr is not BaseScene:
                    scene_cls = attr
                    break

        if scene_cls is not None:
            self.scene_cls = scene_cls
            self.factory = getattr(mod, "create_scene", lambda cls=scene_cls: cls())
        elif hasattr(mod, "create_scene") and callable(mod.create_scene):
            self.factory = mod.create_scene

        self.last_mtime = self.file_path.stat().st_mtime
        return self.factory()


def load_scene_from_file(file_path: Union[str, Path]) -> SceneEntry:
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

    parent_dir = str(p.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    stem = p.stem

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

    mod = None
    if existing_mod_name and existing_mod_name in sys.modules:
        candidate_mod = sys.modules[existing_mod_name]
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

    scene_cls: Optional[Type[BaseScene]] = None
    if hasattr(mod, "Scene") and _is_scene_class(mod.Scene):
        scene_cls = mod.Scene
    else:
        for attr_name in dir(mod):
            attr = getattr(mod, attr_name)
            if _is_scene_class(attr):
                scene_cls = attr
                break

    display_name = stem
    factory = None
    if scene_cls is not None:
        display_name = getattr(scene_cls, "name", stem)
        factory = getattr(mod, "create_scene", lambda cls=scene_cls: cls())
    elif hasattr(mod, "create_scene") and callable(mod.create_scene):
        display_name = getattr(mod.create_scene, "name", stem)
        factory = mod.create_scene
    else:
        raise ValueError(
            f"Scene file '{p.name}' does not define a BaseScene subclass or a 'create_scene()' function."
        )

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
        if q_path.is_file() or query.strip().endswith(".py"):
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

    def resolve(self, query: Optional[str] = None) -> Tuple[str, SceneEntry]:
        """Resolve a scene entry matching query."""
        return resolve_scene(self.scenes, query)

    # Static convenience methods
    load_from_file = staticmethod(load_scene_from_file)
    discover_scenes = staticmethod(discover_scenes)
    resolve_scene = staticmethod(resolve_scene)


__all__ = [
    "BaseScene",
    "SceneEntry",
    "SceneLoader",
    "load_scene_from_file",
    "discover_scenes",
    "resolve_scene",
]

