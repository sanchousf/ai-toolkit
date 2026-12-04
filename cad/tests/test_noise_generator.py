"""
Unit tests for cad.core.noise_generator subpackage:
NoiseGenerator base class, PerlinNoise, SimplexNoise, ValueNoise, VoronoiNoise,
FBMNoise, WhiteNoise, CompositeNoise, and HeightfieldModel integration.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from cad.core.noise_generator import (
    CompositeNoise,
    FBMNoise,
    NoiseGenerator,
    PerlinNoise,
    SimplexNoise,
    ValueNoise,
    VoronoiNoise,
    WhiteNoise,
)
from cad.scene import HeightfieldModel


ALL_GENERATORS = [
    PerlinNoise,
    SimplexNoise,
    ValueNoise,
    VoronoiNoise,
    FBMNoise,
    WhiteNoise,
]


class TestNoiseGeneratorsCore:
    @pytest.mark.parametrize("cls", ALL_GENERATORS)
    def test_interface_scalar_and_vectorized_2d_3d(self, cls):
        gen = cls(seed=123, frequency=0.25, amplitude=2.0, offset=5.0)
        assert isinstance(gen, NoiseGenerator)

        # Scalar 2D & 3D
        s2 = gen.generate2d(1.5, -2.3)
        s2_alias = gen.generate2D(1.5, -2.3)
        s2_disp = gen.generate(1.5, -2.3)
        s2_call = gen(1.5, -2.3)
        assert isinstance(s2, float)
        assert s2 == pytest.approx(s2_alias) == pytest.approx(s2_disp) == pytest.approx(s2_call)

        s3 = gen.generate3d(1.5, -2.3, 4.1)
        s3_alias = gen.generate3D(1.5, -2.3, 4.1)
        s3_disp = gen.generate(1.5, -2.3, 4.1)
        s3_call = gen(1.5, -2.3, 4.1)
        assert isinstance(s3, float)
        assert s3 == pytest.approx(s3_alias) == pytest.approx(s3_disp) == pytest.approx(s3_call)

        # Vectorized 2D & 3D
        xs = np.linspace(-5.0, 5.0, 12)
        ys = np.linspace(-4.0, 4.0, 10)
        X, Y = np.meshgrid(xs, ys)
        Z = np.full_like(X, 1.25)

        out2 = gen.generate2d(X, Y)
        out3 = gen.generate3d(X, Y, Z)
        assert isinstance(out2, np.ndarray) and out2.shape == X.shape
        assert isinstance(out3, np.ndarray) and out3.shape == X.shape
        assert np.all(np.isfinite(out2))
        assert np.all(np.isfinite(out3))
        assert float(np.std(out2)) > 1e-4
        assert float(np.std(out3)) > 1e-4

        # Determinism: same seed produces identical values; different seed differs
        gen_same = cls(seed=123, frequency=0.25, amplitude=2.0, offset=5.0)
        gen_diff = cls(seed=999, frequency=0.25, amplitude=2.0, offset=5.0)
        np.testing.assert_allclose(out2, gen_same.generate2d(X, Y), atol=1e-12)
        assert not np.allclose(out2, gen_diff.generate2d(X, Y))

    def test_scale_parameter_sets_inverse_frequency(self):
        p = PerlinNoise(seed=7, scale=10.0)
        assert p.frequency == pytest.approx(0.1)
        with pytest.raises(ValueError):
            PerlinNoise(scale=0.0)


class TestVoronoiNoise:
    @pytest.mark.parametrize("mode", ["f1", "f2", "f2_minus_f1", "cell_id", "crack"])
    @pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
    def test_modes_and_metrics_2d_and_3d(self, mode, metric):
        v = VoronoiNoise(seed=42, frequency=0.5, mode=mode, metric=metric, crack_width=0.15)
        xs = np.linspace(-3.0, 3.0, 16)
        ys = np.linspace(-3.0, 3.0, 16)
        X, Y = np.meshgrid(xs, ys)
        Z = np.sin(X)

        out2 = v.generate2d(X, Y)
        out3 = v.generate3d(X, Y, Z)
        assert out2.shape == X.shape
        assert out3.shape == X.shape
        assert np.all(np.isfinite(out2))
        assert np.all(np.isfinite(out3))

        if mode == "f2_minus_f1":
            assert np.all(out2 >= -1e-12)
            assert np.all(out3 >= -1e-12)
        elif mode in ("cell_id", "crack"):
            assert np.all((out2 >= 0.0) & (out2 <= 1.0))
            assert np.all((out3 >= 0.0) & (out3 <= 1.0))

    def test_invalid_mode_or_metric_raises(self):
        with pytest.raises(ValueError):
            VoronoiNoise(mode="unknown")
        with pytest.raises(ValueError):
            VoronoiNoise(metric="minkowski")


class TestFBMNoise:
    @pytest.mark.parametrize("variant", ["fbm", "ridged", "billow"])
    def test_variants_and_custom_base(self, variant):
        base = SimplexNoise(seed=11)
        fbm = FBMNoise(base_noise=base, octaves=4, lacunarity=2.1, persistence=0.5, variant=variant, frequency=0.1)
        xs = np.linspace(0.0, 10.0, 20)
        ys = np.linspace(0.0, 10.0, 20)
        X, Y = np.meshgrid(xs, ys)

        out2 = fbm.generate2d(X, Y)
        out3 = fbm.generate3d(X, Y, np.zeros_like(X))
        assert np.all(np.isfinite(out2))
        assert np.all(np.isfinite(out3))
        if variant in ("ridged", "billow"):
            assert np.all(out2 >= -1e-6)


class TestCompositeNoise:
    def test_combine_list_of_generators_with_lambda(self):
        p = PerlinNoise(seed=1, frequency=0.1)
        v = VoronoiNoise(seed=2, frequency=0.15, mode="crack")
        comp = CompositeNoise(
            generators=[p, v],
            combiner=lambda a, b: 10.0 + 3.0 * a - 2.0 * b,
        )

        xs = np.linspace(-10.0, 10.0, 15)
        ys = np.linspace(-10.0, 10.0, 15)
        X, Y = np.meshgrid(xs, ys)
        Z = np.full_like(X, 2.0)

        expected_2d = 10.0 + 3.0 * p.generate2d(X, Y) - 2.0 * v.generate2d(X, Y)
        np.testing.assert_allclose(comp.generate2d(X, Y), expected_2d, atol=1e-12)

        expected_3d = 10.0 + 3.0 * p.generate3d(X, Y, Z) - 2.0 * v.generate3d(X, Y, Z)
        np.testing.assert_allclose(comp.generate3d(X, Y, Z), expected_3d, atol=1e-12)

    def test_single_generator_custom_function_and_map(self):
        p = PerlinNoise(seed=5, frequency=0.2)
        terraced = CompositeNoise(p, lambda n: np.floor(n * 4.0) / 4.0)
        mapped = p.map(lambda n: np.floor(n * 4.0) / 4.0)

        X, Y = np.meshgrid(np.linspace(0, 5, 10), np.linspace(0, 5, 10))
        np.testing.assert_allclose(terraced(X, Y), mapped(X, Y), atol=1e-12)

    def test_pass_coords_and_weighted_sum_and_operators(self):
        p = PerlinNoise(seed=3, frequency=0.1)
        s = SimplexNoise(seed=4, frequency=0.2)

        # pass_coords=True
        masked = CompositeNoise(
            generators=[p],
            combiner=lambda n, x, y: n * np.exp(-0.01 * (x * x + y * y)),
            pass_coords=True,
        )
        X, Y = np.meshgrid(np.linspace(-5, 5, 8), np.linspace(-5, 5, 8))
        expected = p(X, Y) * np.exp(-0.01 * (X * X + Y * Y))
        np.testing.assert_allclose(masked(X, Y), expected, atol=1e-12)

        # Weighted sum (combiner=None)
        wsum = CompositeNoise([p, s], weights=[0.7, 0.3], offset=2.0)
        np.testing.assert_allclose(wsum(X, Y), 2.0 + 0.7 * p(X, Y) + 0.3 * s(X, Y), atol=1e-12)

        # Arithmetic operators
        expr = (p * 2.0) + s - 1.0
        np.testing.assert_allclose(expr(X, Y), 2.0 * p(X, Y) + s(X, Y) - 1.0, atol=1e-12)

    def test_direct_heightfield_integration(self):
        terrain_noise = CompositeNoise(
            generators=[
                FBMNoise(PerlinNoise(seed=42), octaves=3, frequency=0.05),
                VoronoiNoise(seed=7, frequency=0.08, mode="crack", crack_width=0.12),
            ],
            combiner=lambda h, crack: 12.0 + 4.0 * h - 2.5 * crack,
        )
        hf = HeightfieldModel(
            height_fn=terrain_noise,
            mode="polar",
            radius=40.0,
            radial_segments=14,
            angular_segments=36,
        )
        tm = trimesh.Trimesh(vertices=hf.get_vertices(), faces=hf.get_faces(), process=False)
        assert tm.is_watertight
        assert tm.volume > 25000.0
