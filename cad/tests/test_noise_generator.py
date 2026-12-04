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
    RadialVoronoiNoise,
    SimplexNoise,
    ValueNoise,
    VoronoiNoise,
    WhiteNoise,
)
from cad.scene import HeightfieldModel, TerrainModel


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

    def test_voronoi_physical_units_scales_distances_to_mm(self):
        v_norm = VoronoiNoise(seed=7, scale=20.0, mode="f2_minus_f1", physical_units=False)
        v_phys = VoronoiNoise(seed=7, scale=20.0, mode="f2_minus_f1", physical_units=True)
        X, Y = np.meshgrid(np.linspace(-30, 30, 12), np.linspace(-30, 30, 12))
        np.testing.assert_allclose(v_phys(X, Y), v_norm(X, Y) * 20.0, atol=1e-10)


class TestRadialVoronoiNoise:
    @pytest.mark.parametrize("mode", ["f1", "f2", "f2_minus_f1", "edge_dist", "cell_id", "crack"])
    def test_modes_and_no_center_singularity(self, mode):
        rv = RadialVoronoiNoise(
            max_radius=70.0,
            ring_spacing=15.0,
            include_hub=True,
            mode=mode,
            crack_width=2.0,
            physical_units=True,
            seed=42,
        )
        assert isinstance(rv, NoiseGenerator)
        assert len(rv.sites) > 20

        # Center hub must NOT pinch at r = 0
        c_val = rv.generate2d(0.0, 0.0)
        assert isinstance(c_val, float) and np.isfinite(c_val)
        if mode == "crack":
            assert c_val == pytest.approx(0.0, abs=1e-6)
        elif mode == "edge_dist":
            assert c_val > 4.0  # well inside the 15mm hub cell

        xs = np.linspace(-65.0, 65.0, 32)
        ys = np.linspace(-65.0, 65.0, 32)
        X, Y = np.meshgrid(xs, ys)
        out2 = rv.generate2d(X, Y)
        out3 = rv.generate3d(X, Y, np.zeros_like(X))
        assert out2.shape == X.shape
        assert out3.shape == X.shape
        assert np.all(np.isfinite(out2))
        if mode in ("cell_id", "crack"):
            assert np.all((out2 >= 0.0) & (out2 <= 1.0))

    def test_physical_mm_crack_width_is_uniform_from_center_to_rim(self):
        # Deterministic zero-jitter rings at r = 20, 40, 60 mm so bisectors are exact circles at r=10, 30, 50 mm
        rv = RadialVoronoiNoise(
            ring_radii=[20.0, 40.0, 60.0],
            ring_counts=[12, 24, 36],
            include_hub=True,
            radial_jitter=0.0,
            angular_jitter=0.0,
            mode="crack",
            crack_width=2.0,
            physical_units=True,
            seed=1,
        )
        # Sample along a ray through a seed on the 20mm ring (so crack bisector is at r=10mm)
        s_ring1 = rv.sites[1]  # first seed on ring 1 (r=20)
        ang = np.arctan2(s_ring1[1], s_ring1[0])
        rs = np.linspace(0.0, 20.0, 401)  # 0.05 mm step
        vals_inner = rv.generate2d(rs * np.cos(ang), rs * np.sin(ang))
        # Physical width of crack where mask > 0 should be ~2.0 mm (within step tolerance)
        inner_width_mm = float(np.sum(vals_inner > 0.0)) * 0.05
        assert inner_width_mm == pytest.approx(2.0, abs=0.15)

        # Now sample across an outer-ring bisector near r = 50 mm (between 40 and 60 mm rings)
        rs_outer = np.linspace(45.0, 55.0, 201)  # 0.05 mm step
        # Find a ray angle passing through a ring-2 seed (r=40) and measure crack width across bisector
        r_dists = np.linalg.norm(rv.sites, axis=-1)
        s_ring3 = rv.sites[np.argmin(np.abs(r_dists - 60.0))]
        ang3 = np.arctan2(s_ring3[1], s_ring3[0])
        vals_outer = rv.generate2d(rs_outer * np.cos(ang3), rs_outer * np.sin(ang3))
        outer_width_mm = float(np.sum(vals_outer > 0.0)) * 0.05
        # Outer crack width must stay ~2.0 mm (not stretched 3x wider like polar coordinates!)
        assert outer_width_mm <= 2.4
        assert outer_width_mm >= 1.6

    def test_3d_layered_mode_and_terrain_integration(self):
        rv3 = RadialVoronoiNoise(
            max_radius=50.0,
            ring_spacing=14.0,
            z_spacing=12.0,
            z_bounds=(0.0, 30.0),
            mode="crack",
            crack_width=2.0,
            seed=11,
        )
        X, Y = np.meshgrid(np.linspace(-20, 20, 10), np.linspace(-20, 20, 10))
        z0 = rv3.generate3d(X, Y, np.full_like(X, 2.0))
        z1 = rv3.generate3d(X, Y, np.full_like(X, 18.0))
        # Different Z layers have distinct 3D cells
        assert not np.allclose(z0, z1)

        deck = TerrainModel(
            noise=RadialVoronoiNoise(max_radius=50.0, ring_spacing=14.0, mode="crack", crack_width=2.2, amplitude=-2.5),
            mode="polar",
            radius=50.0,
            height=12.0,
            radial_segments=20,
            angular_segments=48,
        )
        tm = trimesh.Trimesh(vertices=deck.get_vertices(), faces=deck.get_faces(), process=False)
        assert tm.is_watertight
        assert tm.volume > 40000.0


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
