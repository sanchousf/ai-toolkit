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
from cad.core.primitives.primitives import BoxModel, SphereModel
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
