"""
Automatic Geometry Caching & Memoization Module for CAD Scenes.
Provides instant O(1) loading of heavy procedural geometry (CSG booleans, high-poly remeshing)
using in-memory caching and persistent binary NPZ disk storage with automatic cache invalidation.
"""

from __future__ import annotations
import os
import sys
import hashlib
import functools
import inspect
from pathlib import Path
from typing import Callable, Any, Optional, Union, Dict, Tuple, Sequence, List
import numpy as np

from cad.core.common.paths import CADPaths
from cad.core.geometry.object import MeshObject
from cad.core.geometry.part import CADPart

MAX_CACHE_ENTRY_BYTES = 128 * 1024 * 1024  # 128 MiB per .npz entry
DEFAULT_CACHE_QUOTA_BYTES = 512 * 1024 * 1024  # 512 MiB per scoped cache dir


def _hash_file_portable(p: Path, root_dir: Optional[Path] = None) -> str:
    """Compute a portable content hash for ``p`` using relative path + SHA-256."""
    resolved = p.resolve()
    rel_label: str
    if root_dir is not None:
        try:
            rel_label = resolved.relative_to(root_dir.resolve()).as_posix()
        except ValueError:
            rel_label = resolved.name
    else:
        rel_label = resolved.name

    h = hashlib.sha256()
    with open(resolved, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return f"file_sha256:{rel_label}:{h.hexdigest()}"


def _hash_argument(val: Any, root_dir: Optional[Path] = None) -> str:
    """Compute a deterministic hash token for an argument value."""
    if isinstance(val, (str, Path)):
        p = Path(val)
        if p.exists() and p.is_file():
            eff_root = root_dir if root_dir is not None else GeometryCache._sandbox_root_dir
            if eff_root is not None:
                return _hash_file_portable(p, root_dir=eff_root)
            stat = p.stat()
            token = f"file:{p.resolve()}:{stat.st_size}:{stat.st_mtime}"
        else:
            token = f"str:{val}"
    elif isinstance(val, (int, float, bool, type(None))):
        token = f"prim:{type(val).__name__}:{val}"
    elif isinstance(val, (list, tuple)):
        token = f"seq:{[_hash_argument(x, root_dir=root_dir) for x in val]}"
    elif isinstance(val, dict):
        token = f"dict:{sorted([(k, _hash_argument(v, root_dir=root_dir)) for k, v in val.items()])}"
    elif isinstance(val, np.ndarray):
        token = f"arr:{val.shape}:{val.dtype}:{hashlib.sha256(val.tobytes()[:1024]).hexdigest()}"
    elif hasattr(val, "name"):
        token = f"named:{val.name}"
    else:
        token = f"obj:{type(val).__name__}"
    return token


def validate_npz_cache_file(c_path: Path, max_bytes: int = MAX_CACHE_ENTRY_BYTES) -> Tuple[np.ndarray, np.ndarray, str, Tuple[int, int, int, int]]:
    """
    Safely load and validate a cached ``.npz`` geometry file without pickle.
    Raises ``ValueError`` if oversized, corrupted, or missing required arrays.
    """
    if not c_path.is_file():
        raise ValueError(f"Cache entry not found: {c_path}")
    if c_path.stat().st_size > max_bytes:
        raise ValueError(f"Cache entry exceeds max allowed size ({max_bytes} bytes): {c_path.name}")
    with np.load(str(c_path), allow_pickle=False) as data:
        if "vertices" not in data or "faces" not in data:
            raise ValueError(f"Cache entry missing vertices/faces arrays: {c_path.name}")
        verts = np.asarray(data["vertices"], dtype=np.float32)
        faces = np.asarray(data["faces"], dtype=np.int32)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(f"Invalid cached vertices shape: {verts.shape}")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"Invalid cached faces shape: {faces.shape}")
        if verts.nbytes + faces.nbytes > max_bytes:
            raise ValueError(f"Uncompressed cache arrays exceed max allowed size ({max_bytes} bytes).")
        name = str(data["name"]) if "name" in data else "Cached_Model"
        if "color" in data:
            c_raw = np.asarray(data["color"]).reshape(-1)
            color = tuple(int(max(0, min(255, int(c)))) for c in c_raw[:4])
            if len(color) == 3:
                color = (color[0], color[1], color[2], 255)
            elif len(color) != 4:
                color = (64, 150, 240, 255)
        else:
            color = (64, 150, 240, 255)
        return verts.copy(), faces.copy(), name, color


class GeometryCache:
    """
    Two-tier (Memory + Scoped Persistent Disk) geometry cache for expensive procedural CAD models.
    Supports read-only prepacked cache layers (e.g. inside ``.cadpkg``) combined with a
    writable session or project cache layer and LRU quota enforcement.
    """

    _default_instance: Optional[GeometryCache] = None
    _sandbox_write_dir: Optional[Path] = None
    _sandbox_ro_dirs: Tuple[Path, ...] = ()
    _sandbox_root_dir: Optional[Path] = None

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        in_memory: bool = True,
        read_only_dirs: Optional[Sequence[Union[str, Path]]] = None,
        max_bytes: int = DEFAULT_CACHE_QUOTA_BYTES,
    ):
        if cache_dir is not None:
            self.cache_dir: Optional[Path] = Path(cache_dir)
        elif GeometryCache._sandbox_write_dir is not None:
            self.cache_dir = GeometryCache._sandbox_write_dir
        elif GeometryCache._sandbox_ro_dirs:
            self.cache_dir = None
        else:
            self.cache_dir = CADPaths.home_cache_dir()

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        if read_only_dirs is not None:
            self.read_only_dirs: Tuple[Path, ...] = tuple(Path(d) for d in read_only_dirs)
        else:
            self.read_only_dirs = GeometryCache._sandbox_ro_dirs

        self.in_memory = in_memory
        self.max_bytes = int(max_bytes)
        self._mem_store: Dict[str, Any] = {}

    @classmethod
    def configure_sandbox(
        cls,
        write_dir: Optional[Union[str, Path]] = None,
        read_only_dirs: Optional[Sequence[Union[str, Path]]] = None,
        root_dir: Optional[Union[str, Path]] = None,
    ) -> GeometryCache:
        """Configure scoped cache directories for a sandboxed scene or package session."""
        cls._sandbox_write_dir = Path(write_dir) if write_dir is not None else None
        cls._sandbox_ro_dirs = tuple(Path(d) for d in (read_only_dirs or ()))
        cls._sandbox_root_dir = Path(root_dir) if root_dir is not None else None
        cls._default_instance = cls(
            cache_dir=cls._sandbox_write_dir,
            read_only_dirs=cls._sandbox_ro_dirs,
        )
        return cls._default_instance

    @classmethod
    def reset_sandbox(cls) -> None:
        """Reset sandbox cache overrides back to default behavior."""
        cls._sandbox_write_dir = None
        cls._sandbox_ro_dirs = ()
        cls._sandbox_root_dir = None
        cls._default_instance = None

    @classmethod
    def get_default(cls) -> GeometryCache:
        """Access singleton default cache manager."""
        if cls._default_instance is None:
            cls._default_instance = cls()
        return cls._default_instance

    def _safe_filename(self, cache_key: str) -> str:
        safe_key = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return CADPaths.cache_file_name(safe_key)

    def _get_cache_path(self, cache_key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / self._safe_filename(cache_key)

    def _enforce_quota(self) -> None:
        """Evict oldest .npz files in ``self.cache_dir`` if total size exceeds ``self.max_bytes``."""
        if self.cache_dir is None or self.max_bytes <= 0 or not self.cache_dir.exists():
            return
        try:
            entries = []
            total = 0
            for f in self.cache_dir.glob(CADPaths.CACHE_GLOB):
                st = f.stat()
                total += st.st_size
                entries.append((st.st_mtime, st.st_size, f))
            if total <= self.max_bytes:
                return
            entries.sort(key=lambda item: item[0])
            for _, sz, f in entries:
                if total <= self.max_bytes:
                    break
                try:
                    f.unlink()
                    total -= sz
                except OSError:
                    pass
        except Exception:
            pass

    def get(self, cache_key: str) -> Optional[CADPart]:
        """Retrieve precomputed CADPart from memory, writable disk cache, or read-only prepacked layers."""
        # 1. Memory check
        if self.in_memory and cache_key in self._mem_store:
            return self._mem_store[cache_key]

        fname = self._safe_filename(cache_key)
        candidate_paths: List[Tuple[Path, bool]] = []
        if self.cache_dir is not None:
            candidate_paths.append((self.cache_dir / fname, True))
        for ro_dir in self.read_only_dirs:
            candidate_paths.append((ro_dir / fname, False))

        # 2. Disk check (writable session layer first, then read-only prepacked layers)
        for c_path, can_unlink in candidate_paths:
            if c_path.exists():
                try:
                    verts, faces, name, color = validate_npz_cache_file(c_path)
                    part = CADPart(
                        name=name,
                        vertices=verts,
                        faces=faces,
                        color=color,
                    )
                    if self.in_memory:
                        self._mem_store[cache_key] = part
                    return part
                except Exception:
                    if can_unlink:
                        try:
                            c_path.unlink()
                        except Exception:
                            pass
        return None

    def set(self, cache_key: str, model: Union[MeshObject, Tuple[np.ndarray, np.ndarray]]) -> None:
        """Store CADPart or vertex/face arrays in cache."""
        if isinstance(model, tuple):
            verts, faces = model
            part_name = "Model"
            color = (64, 150, 240, 255)
        else:
            verts = model.get_vertices()
            faces = model.get_faces()
            part_name = getattr(model, "name", "Model")
            color = getattr(model, "color", (64, 150, 240, 255))

        v_arr = np.ascontiguousarray(verts, dtype=np.float32)
        f_arr = np.ascontiguousarray(faces, dtype=np.int32)
        c_arr = np.array(color[:4], dtype=np.uint8)

        part = CADPart(
            name=part_name,
            vertices=v_arr,
            faces=f_arr,
            color=color,
        )

        if self.in_memory:
            self._mem_store[cache_key] = part

        c_path = self._get_cache_path(cache_key)
        if c_path is not None:
            try:
                np.savez_compressed(
                    str(c_path),
                    vertices=v_arr,
                    faces=f_arr,
                    name=part_name,
                    color=c_arr,
                )
                self._enforce_quota()
            except Exception:
                pass

    def get_or_compute(
        self,
        cache_key: str,
        compute_fn: Callable[[], Union[MeshObject, Tuple[np.ndarray, np.ndarray]]],
    ) -> CADPart:
        """Fetch cached geometry or execute compute_fn once and cache the result."""
        cached = self.get(cache_key)
        if cached is not None:
            return cached

        res = compute_fn()
        self.set(cache_key, res)
        stored = self.get(cache_key)
        return stored if stored is not None else CADPart(name="Result", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))

    def invalidate(self, cache_key: str) -> None:
        """Evict a specific cache key."""
        self._mem_store.pop(cache_key, None)
        c_path = self._get_cache_path(cache_key)
        if c_path is not None and c_path.exists():
            try:
                c_path.unlink()
            except Exception:
                pass

    def clear_memory(self) -> None:
        """Purge in-memory cache while preserving persistent disk cache."""
        self._mem_store.clear()

    def clear(self) -> None:
        """Purge all in-memory and writable disk cached geometry files."""
        self._mem_store.clear()
        if self.cache_dir is not None and self.cache_dir.exists():
            for f in self.cache_dir.glob(CADPaths.CACHE_GLOB):
                try:
                    f.unlink()
                except Exception:
                    pass


def memoize_geometry(
    key: Optional[str] = None,
    version: int = 1,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Decorator for automatic geometry memoization.
    Caches the returned MeshObject or (vertices, faces) in memory and binary NPZ on disk.
    Subsequent invocations execute in O(1) time (<15 ms).

    Example:
        @memoize_geometry(version=2)
        def generate_bracket(width: float, hole_radius: float):
            return BoxModel(width, 50, 10).difference(CylinderModel(hole_radius, 20))
    """
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn_name = fn.__qualname__
        cache_mgr = GeometryCache(cache_dir=cache_dir)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Build deterministic composite cache key
            sig = inspect.signature(fn)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()

            tokens = [f"fn:{fn_name}", f"v:{version}"]
            if key is not None:
                tokens.append(f"custom_key:{key}")

            for param_name, param_val in bound.arguments.items():
                if param_name in ("self", "cls"):
                    # For methods, include class name and any public geometry-affecting attrs
                    cls_name = type(param_val).__name__
                    tokens.append(f"class:{cls_name}")
                    for attr_k, attr_v in getattr(param_val, "__dict__", {}).items():
                        if not attr_k.startswith("_") and not callable(attr_v):
                            tokens.append(f"self.{attr_k}:{_hash_argument(attr_v)}")
                else:
                    tokens.append(f"arg:{param_name}:{_hash_argument(param_val)}")

            composite_key = "|".join(tokens)
            return cache_mgr.get_or_compute(composite_key, lambda: fn(*args, **kwargs))

        wrapper.cache = cache_mgr  # type: ignore
        return wrapper

    return decorator
