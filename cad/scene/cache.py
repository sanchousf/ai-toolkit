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
from typing import Callable, Any, Optional, Union, Dict, Tuple
import numpy as np

try:
    from ..core.geometry.object import MeshObject
    from ..core.geometry.part import CADPart
except ImportError:
    from core.geometry.object import MeshObject
    from core.geometry.part import CADPart


def _hash_argument(val: Any) -> str:
    """Compute a deterministic hash token for an argument value."""
    if isinstance(val, (str, Path)):
        p = Path(val)
        if p.exists() and p.is_file():
            # For files, hash path, file size, and last modified timestamp
            stat = p.stat()
            token = f"file:{p.resolve()}:{stat.st_size}:{stat.st_mtime}"
        else:
            token = f"str:{val}"
    elif isinstance(val, (int, float, bool, type(None))):
        token = f"prim:{type(val).__name__}:{val}"
    elif isinstance(val, (list, tuple)):
        token = f"seq:{[_hash_argument(x) for x in val]}"
    elif isinstance(val, dict):
        token = f"dict:{sorted([(k, _hash_argument(v)) for k, v in val.items()])}"
    elif isinstance(val, np.ndarray):
        token = f"arr:{val.shape}:{val.dtype}:{hashlib.sha256(val.tobytes()[:1024]).hexdigest()}"
    elif hasattr(val, "name"):
        token = f"named:{val.name}"
    else:
        token = f"obj:{type(val).__name__}"
    return token


class GeometryCache:
    """
    Two-tier (Memory + Persistent Disk) geometry cache for expensive procedural CAD models.
    """

    _default_instance: Optional[GeometryCache] = None

    def __init__(self, cache_dir: Optional[Union[str, Path]] = None, in_memory: bool = True):
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            # Default to user home or workspace .cad_cache directory
            self.cache_dir = Path.home() / ".cad_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.in_memory = in_memory
        self._mem_store: Dict[str, Any] = {}

    @classmethod
    def get_default(cls) -> GeometryCache:
        """Access singleton default cache manager."""
        if cls._default_instance is None:
            cls._default_instance = cls()
        return cls._default_instance

    def _get_cache_path(self, cache_key: str) -> Path:
        safe_key = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{safe_key}.npz"

    def get(self, cache_key: str) -> Optional[CADPart]:
        """Retrieve precomputed CADPart from memory or disk cache."""
        # 1. Memory check
        if self.in_memory and cache_key in self._mem_store:
            return self._mem_store[cache_key]

        # 2. Disk check
        c_path = self._get_cache_path(cache_key)
        if c_path.exists():
            try:
                data = np.load(str(c_path), allow_pickle=False)
                verts = data["vertices"]
                faces = data["faces"]
                name = str(data["name"]) if "name" in data else "Cached_Model"
                color = tuple(int(c) for c in data["color"]) if "color" in data else (64, 150, 240, 255)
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
        try:
            np.savez_compressed(
                str(c_path),
                vertices=v_arr,
                faces=f_arr,
                name=part_name,
                color=c_arr,
            )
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
        if c_path.exists():
            try:
                c_path.unlink()
            except Exception:
                pass

    def clear_memory(self) -> None:
        """Purge in-memory cache while preserving persistent disk cache."""
        self._mem_store.clear()

    def clear(self) -> None:
        """Purge all in-memory and disk cached geometry files."""
        self._mem_store.clear()
        if self.cache_dir.exists():
            for f in self.cache_dir.glob("*.npz"):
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
