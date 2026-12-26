"""
Unit tests for Automatic Geometry Memoization & Multi-Tier Caching.
Module: cad.scene.cache (GeometryCache, memoize_geometry, BaseScene.memoize)
"""

from __future__ import annotations
import sys
from pathlib import Path
import tempfile
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.object import MeshObject
from cad.core.primitives import BoxModel, SphereModel
from cad.scene.cache import GeometryCache, memoize_geometry
from cad.scene.base import BaseScene


def test_geometry_cache_basic_and_npz_persistence():
    """Verify GeometryCache computes on miss and reloads deterministically from cache."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_dir = Path(tmp_dir)
        cache = GeometryCache(cache_dir=cache_dir)
        eval_count = 0

        def expensive_generator():
            nonlocal eval_count
            eval_count += 1
            return BoxModel(15.0, 15.0, 15.0)

        # First call: cache miss, runs generator
        m1 = cache.get_or_compute("box_key_1", expensive_generator)
        assert eval_count == 1
        assert len(m1.vertices) > 0
        assert len(m1.faces) > 0

        # Second call: cache hit from memory LRU
        m2 = cache.get_or_compute("box_key_1", expensive_generator)
        assert eval_count == 1
        assert np.allclose(m1.vertices, m2.vertices)

        # Clear memory LRU to force loading from disk NPZ
        cache.clear_memory()
        m3 = cache.get_or_compute("box_key_1", expensive_generator)
        assert eval_count == 1
        assert np.allclose(m1.vertices, m3.vertices)


def test_memoize_geometry_decorator():
    """Verify @memoize_geometry decorator caches function calls with composite argument hashing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        eval_count = 0

        @memoize_geometry(cache_dir=Path(tmp_dir))
        def generate_custom_sphere(radius: float, rings: int = 16):
            nonlocal eval_count
            eval_count += 1
            return SphereModel(radius=radius, rings=rings, sectors=rings)

        # Initial call: cache miss
        m1 = generate_custom_sphere(10.0, rings=16)
        assert eval_count == 1
        assert len(m1.vertices) > 0

        # Repeated call with identical args: cache hit
        m2 = generate_custom_sphere(10.0, rings=16)
        assert eval_count == 1
        assert len(m2.vertices) == len(m1.vertices)
        assert np.allclose(m1.vertices, m2.vertices)

        # Different parameter: cache miss
        m3 = generate_custom_sphere(20.0, rings=16)
        assert eval_count == 2
        assert len(m3.vertices) > 0


def test_scene_memoize_integration():
    """Verify BaseScene.memoize() helper seamlessly integrates with scene construction."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        class CachedScene(BaseScene):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def build(self):
                def make_box(size: float):
                    self.calls += 1
                    return BoxModel(size, size, size)

                # Memoize via scene helper
                box1 = self.memoize("my_box", lambda: make_box(10.0), cache_dir=Path(tmp_dir))
                box2 = self.memoize("my_box", lambda: make_box(10.0), cache_dir=Path(tmp_dir))
                return box1

        scene = CachedScene()
        res = scene.build()
        assert scene.calls == 1
        assert res is not None
        assert len(res.vertices) > 0


def test_geometry_cache_hashing_validation_quota_and_corrupt_cleanup(tmp_path):
    import time
    import numpy as np
    from cad.scene.cache import (
        GeometryCache,
        _hash_argument,
        _hash_file_portable,
        validate_npz_cache_file,
    )

    # _hash_argument across all supported types
    f = tmp_path / "data.txt"
    f.write_text("hello", encoding="utf-8")
    assert _hash_file_portable(f, root_dir=tmp_path).startswith("file_sha256:data.txt:")
    assert _hash_file_portable(f, root_dir=tmp_path / "other").startswith("file_sha256:data.txt:")
    assert _hash_file_portable(f, root_dir=None).startswith("file_sha256:data.txt:")
    assert _hash_argument(f).startswith("file:")
    assert _hash_argument("missing_str") == "str:missing_str"
    assert _hash_argument([1, 2.5, True, None]).startswith("seq:")
    assert _hash_argument({"b": 2, "a": 1}).startswith("dict:")
    assert _hash_argument(np.zeros((2, 3), dtype=np.float32)).startswith("arr:")

    class _Named:
        name = "obj_n"

    class _Plain:
        pass

    assert _hash_argument(_Named()) == "named:obj_n"
    assert _hash_argument(_Plain()) == "obj:_Plain"

    # validate_npz_cache_file error branches
    with pytest.raises(ValueError, match="not found"):
        validate_npz_cache_file(tmp_path / "nope.npz")

    bad_missing = tmp_path / "missing_keys.npz"
    np.savez(bad_missing, foo=np.array([1, 2]))
    with pytest.raises(ValueError, match="missing vertices/faces"):
        validate_npz_cache_file(bad_missing)

    bad_v = tmp_path / "bad_v.npz"
    np.savez(bad_v, vertices=np.zeros((4, 2), dtype=np.float32), faces=np.zeros((1, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="Invalid cached vertices"):
        validate_npz_cache_file(bad_v)

    bad_f = tmp_path / "bad_f.npz"
    np.savez(bad_f, vertices=np.zeros((4, 3), dtype=np.float32), faces=np.zeros((1, 2), dtype=np.int32))
    with pytest.raises(ValueError, match="Invalid cached faces"):
        validate_npz_cache_file(bad_f)

    # RGB color (3 components) and invalid color fallback + max_bytes limit
    rgb_npz = tmp_path / "rgb.npz"
    np.savez(
        rgb_npz,
        vertices=np.zeros((3, 3), dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        color=np.array([10, 20, 30], dtype=np.int32),
    )
    _, _, _, col3 = validate_npz_cache_file(rgb_npz)
    assert col3 == (10, 20, 30, 255)
    with pytest.raises(ValueError, match="exceeds max allowed size"):
        validate_npz_cache_file(rgb_npz, max_bytes=10)

    bad_col_npz = tmp_path / "bad_col.npz"
    np.savez(
        bad_col_npz,
        vertices=np.zeros((3, 3), dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        color=np.array([10], dtype=np.int32),
    )
    _, _, _, col_fb = validate_npz_cache_file(bad_col_npz)
    assert col_fb == (64, 150, 240, 255)

    # Quota eviction + corrupt writable file cleanup + tuple set + clear()
    cache_dir = tmp_path / "qcache"
    cache = GeometryCache(cache_dir=cache_dir, in_memory=False, max_bytes=1200)
    v = np.zeros((30, 3), dtype=np.float32)
    fc = np.array([[0, 1, 2]], dtype=np.int32)
    cache.set("k1", (v, fc))
    time.sleep(0.02)
    cache.set("k2", (v, fc))
    time.sleep(0.02)
    cache.set("k3", (v, fc))
    # Quota should have evicted oldest entry(ies)
    remaining = list(cache_dir.glob("*.npz"))
    assert len(remaining) < 3

    # Corrupt entry in writable cache is unlinked on get()
    corrupt_path = cache._get_cache_path("corrupt_key")
    assert corrupt_path is not None
    corrupt_path.write_bytes(b"not a zip")
    assert cache.get("corrupt_key") is None
    assert not corrupt_path.exists()

    # Clear removes all files
    cache.clear()
    assert list(cache_dir.glob("*.npz")) == []

    # Memory-only cache (_get_cache_path returns None)
    mem_cache = GeometryCache(cache_dir=None, in_memory=True)
    mem_cache.cache_dir = None
    assert mem_cache._get_cache_path("x") is None
    mem_cache.set("x", BoxModel(4, 4, 4))
    assert mem_cache.get("x") is not None
    mem_cache.clear()
    assert mem_cache.get("x") is None

    # Default singleton + @memoize_geometry on a method with self attributes
    GeometryCache._default_instance = None
    assert GeometryCache.get_default() is not None

    class _Builder:
        def __init__(self, sz: float):
            self.sz = sz
            self._runs = 0

        @memoize_geometry(cache_dir=tmp_path / "method_cache")
        def make(self, scale: float = 1.0):
            self._runs += 1
            return BoxModel(self.sz * scale, self.sz, self.sz)

    b = _Builder(6.0)
    m1 = b.make(scale=1.0)
    m2 = b.make(scale=1.0)
    assert b._runs == 1 and len(m1.vertices) == len(m2.vertices)
