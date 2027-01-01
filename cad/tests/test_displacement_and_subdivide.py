"""
Tests for mesh tessellation (subdivide_mesh / tessellate_mesh) and
surface displacement (displace_mesh / MeshObject.displace) across 3D local/world
coordinates, triplanar, planar XY/XZ/YZ, cylindrical, and spherical projections.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from cad.scene import (
    BoxModel,
    CylinderModel,
    FBMNoise,
    OriginMode,
    PerlinNoise,
    RockModel,
    SimplexNoise,
    SphereModel,
    displace_mesh,
    subdivide_mesh,
    tessellate_mesh,
)


def _as_trimesh(obj) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=np.asarray(obj.vertices, dtype=np.float64),
        faces=np.asarray(obj.faces, dtype=np.int32),
        process=False,
    )


def _max_edge_len(obj) -> float:
    v = np.asarray(obj.vertices, dtype=np.float64)
    f = np.asarray(obj.faces, dtype=np.int32)
    e0 = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=-1)
    e1 = np.linalg.norm(v[f[:, 2]] - v[f[:, 1]], axis=-1)
    e2 = np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=-1)
    return float(max(e0.max(), e1.max(), e2.max()))


class TestSubdivideAndTessellate:
    def test_uniform_midpoint_subdivision_preserves_watertightness_and_volume(self):
        box = BoxModel(20.0, 20.0, 20.0, origin_mode=OriginMode.GROUND)
        sub1 = box.tessellate(iterations=1)
        sub2 = tessellate_mesh(box, iterations=2)

        assert len(sub1.faces) == 12 * 4
        assert len(sub2.faces) == 12 * 16

        tm1 = _as_trimesh(sub1)
        tm2 = _as_trimesh(sub2)
        assert tm1.is_watertight
        assert tm2.is_watertight
        assert pytest.approx(tm1.volume, rel=1e-4) == 8000.0
        assert pytest.approx(tm2.volume, rel=1e-4) == 8000.0

    def test_adaptive_conforming_max_edge_length_zero_tjunctions(self):
        rock = RockModel(size=(30.0, 22.0, 24.0), num_planes=16, flat_bottom=True, seed=42)
        orig_vol = _as_trimesh(rock).volume

        hi_rock = subdivide_mesh(rock, max_edge_length=3.0)
        tm = _as_trimesh(hi_rock)
        assert tm.is_watertight
        assert _max_edge_len(hi_rock) <= 3.01
        assert len(hi_rock.faces) > len(rock.faces) * 4
        assert pytest.approx(tm.volume, rel=1e-3) == orig_vol

    def test_loop_smooth_subdivision(self):
        box = BoxModel(20.0, 20.0, 20.0, origin_mode=OriginMode.CENTER)
        smooth = box.tessellate(iterations=2, method="loop")
        tm = _as_trimesh(smooth)
        assert tm.is_watertight
        assert len(smooth.faces) == 12 * 16


class TestDisplaceMesh:
    def test_3d_local_noise_on_rock_with_keep_flat_bottom(self):
        rock = RockModel(size=(28.0, 22.0, 26.0), num_planes=16, flat_bottom=True, seed=7)
        noise3d = FBMNoise(SimplexNoise(seed=99), octaves=3, frequency=0.14, variant="ridged")

        detailed = rock.displace(
            noise3d,
            amplitude=1.2,
            mapping="local",
            max_edge_length=2.8,
            keep_flat_bottom=True,
            flat_bottom_fade=2.0,
        )
        tm = _as_trimesh(detailed)
        assert tm.is_watertight
        assert len(detailed.faces) > len(rock.faces) * 5

        # Bottom must stay flat at z == 0.0
        v_min, _, _ = detailed.bounding_box
        assert pytest.approx(v_min[2], abs=1e-4) == 0.0
        bottom_verts = detailed.vertices[detailed.vertices[:, 2] <= 1e-3]
        assert len(bottom_verts) >= 6

    def test_3d_world_vs_local_mapping(self):
        noise3d = PerlinNoise(seed=12, frequency=0.15)
        b_a = BoxModel(16.0, 16.0, 16.0).translate(0.0, 0.0, 0.0)
        b_b = BoxModel(16.0, 16.0, 16.0).translate(25.0, -15.0, 10.0)

        d_local_a = b_a.displace(noise3d, amplitude=1.0, mapping="local", subdivide_iterations=2)
        d_local_b = b_b.displace(noise3d, amplitude=1.0, mapping="local", subdivide_iterations=2)
        # Local mapping depends only on local coords, so local _vertices match identically
        np.testing.assert_allclose(d_local_a._vertices, d_local_b._vertices, atol=1e-5)

        d_world_b = b_b.displace(noise3d, amplitude=1.0, mapping="world", subdivide_iterations=2)
        # World mapping evaluates at translated world coords -> different surface pattern
        assert not np.allclose(d_local_a._vertices, d_world_b._vertices)

    def test_2d_float_texture_cloth_weave_and_triplanar_rock(self):
        # Generate a 2D float weave heightmap (32x32) in [0, 1]
        u = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        v = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        U, V = np.meshgrid(u, v)
        weave_tex = 0.5 + 0.5 * np.sin(U * 2.0) * np.cos(V * 2.0)

        # 1. Planar XY cloth sheet with fixed +Z displacement
        cloth = BoxModel(40.0, 40.0, 1.5, origin_mode=OriginMode.GROUND)
        textured_cloth = displace_mesh(
            cloth,
            weave_tex,
            amplitude=0.4,
            midlevel=0.5,
            mapping="xy",
            uv_scale=3.0,
            direction=(0.0, 0.0, 1.0),
            max_edge_length=2.5,
            keep_flat_bottom=True,
            flat_bottom_fade=0.5,
        )
        tm_cloth = _as_trimesh(textured_cloth)
        assert tm_cloth.is_watertight
        assert float(textured_cloth.vertices[:, 2].max()) > 1.6

        # 2. Triplanar 2D texture projection seamlessly onto a 3D rock
        rock = RockModel(size=(24.0, 20.0, 22.0), seed=5)
        textured_rock = rock.displace(
            weave_tex,
            amplitude=0.6,
            midlevel=0.5,
            mapping="auto",  # auto-selects triplanar for 2D numpy array
            uv_scale=2.0,
            max_edge_length=3.0,
        )
        assert _as_trimesh(textured_rock).is_watertight

    def test_cylindrical_spherical_and_custom_callable_with_mask(self):
        cyl = CylinderModel(radius=12.0, height=30.0, segments=24, origin_mode=OriginMode.GROUND)
        cyl_disp = cyl.displace(
            lambda u, v: np.sin(u * 2.0 * np.pi * 8.0) * np.sin(v * np.pi),
            amplitude=0.8,
            mapping="cylindrical",
            max_edge_length=3.0,
        )
        assert _as_trimesh(cyl_disp).is_watertight

        sph = SphereModel(radius=15.0, origin_mode=OriginMode.CENTER)
        sph_disp = sph.displace(
            lambda x, y, z: np.sin(0.4 * x) * np.cos(0.4 * y) * np.sin(0.4 * z),
            amplitude=1.0,
            mapping="local",
            mask_fn=lambda x, y, z: np.where(z > 0.0, 1.0, 0.0),
            subdivide_iterations=1,
        )
        assert _as_trimesh(sph_disp).is_watertight
        # Lower hemisphere (z < -1) should remain at original sphere radius ~15.0
        lower = sph_disp.vertices[sph_disp.vertices[:, 2] < -1.0]
        radii_lower = np.linalg.norm(lower, axis=-1)
        np.testing.assert_allclose(radii_lower, 15.0, atol=0.3)


class TestSmoothEdges:
    def test_smooth_edges_preserves_watertightness_and_flat_bottom(self):
        rock = RockModel(size=(28.0, 22.0, 26.0), num_planes=16, flat_bottom=True, seed=7).tessellate(
            max_edge_length=2.5
        )
        smoothed = rock.smooth_edges(passes=3, angle_deg=14.0, keep_flat_bottom=True)

        assert _as_trimesh(smoothed).is_watertight
        assert not np.allclose(smoothed.vertices, rock.vertices)

        v_min, _, _ = smoothed.bounding_box
        assert pytest.approx(v_min[2], abs=1e-4) == 0.0

    def test_smooth_edges_cos_ramp_width_controls_transition_strength(self):
        rock = RockModel(size=(28.0, 22.0, 26.0), num_planes=20, flat_bottom=True, seed=11).tessellate(
            max_edge_length=2.5
        )
        narrow = rock.smooth_edges(passes=3, angle_deg=14.0, cos_ramp_width=0.05)
        wide = rock.smooth_edges(passes=3, angle_deg=14.0, cos_ramp_width=0.50)

        assert _as_trimesh(narrow).is_watertight
        assert _as_trimesh(wide).is_watertight
        assert not np.allclose(narrow.vertices, wide.vertices)

        disp_narrow = float(np.linalg.norm(narrow.vertices - rock.vertices, axis=-1).mean())
        disp_wide = float(np.linalg.norm(wide.vertices - rock.vertices, axis=-1).mean())
        assert disp_narrow > disp_wide

    def test_smooth_edges_cos_ramp_width_clamps_non_positive_values(self):
        rock = RockModel(size=(20.0, 20.0, 20.0), num_planes=12, seed=3).tessellate(max_edge_length=3.0)
        for bad_width in (0.0, -0.25):
            out = rock.smooth_edges(passes=2, angle_deg=14.0, cos_ramp_width=bad_width)
            assert np.all(np.isfinite(out.vertices))
            assert _as_trimesh(out).is_watertight


def test_displacement_all_mappings_textures_and_errors():
    from cad.core.modeling.displacement import (
        _eval_source_2d,
        _eval_source_3d,
        _infer_mapping,
        _sample_texture_2d,
        displace_mesh,
    )
    from cad.core.noise_generator import PerlinNoise
    from cad.core.primitives import BoxModel

    tex_rgb = np.linspace(0.0, 1.0, 16 * 16 * 3, dtype=np.float64).reshape(16, 16, 3)
    u = np.array([0.25, 1.5])
    v = np.array([0.5, -0.2])
    assert _sample_texture_2d(tex_rgb, u, v, tile=True).shape == (2,)
    assert _sample_texture_2d(tex_rgb, u, v, tile=False).shape == (2,)
    with pytest.raises(ValueError):
        _sample_texture_2d(np.zeros((0, 0)), u, v, tile=True)

    assert _eval_source_2d(lambda a, b: a + b, u, v, tile=True).shape == (2,)
    with pytest.raises(TypeError):
        _eval_source_2d(123, u, v, tile=True)  # type: ignore[arg-type]
    assert _eval_source_3d(lambda a, b, c: a + b + c, u, v, u).shape == (2,)
    with pytest.raises(TypeError):
        _eval_source_3d(tex_rgb, u, v, u)
    assert _infer_mapping(lambda a, b: a + b) == "xy"
    assert _infer_mapping(lambda a, b, c: a) == "local"
    assert _infer_mapping(tex_rgb) == "triplanar"

    box = BoxModel(20.0, 20.0, 20.0)
    noise = PerlinNoise(seed=1)
    for mapping in ("world", "triplanar", "xy", "xz", "yz", "cylindrical", "spherical"):
        src = tex_rgb if mapping == "triplanar" else noise
        res = displace_mesh(
            box,
            src,
            amplitude=0.5,
            mapping=mapping,
            uv_scale=(0.1, 0.2),
            tile=False,
            keep_flat_bottom=True,
            mask_fn=lambda x, y, z: np.ones_like(x),
        )
        assert len(res.vertices) > 0

    box_inplace = BoxModel(10.0, 10.0, 10.0)
    res_in = displace_mesh(box_inplace, lambda x, y: x * 0.01, amplitude=0.2, mapping="auto", direction=(0, 0, 1), copy_object=False, name="InPlace")
    assert res_in is box_inplace and res_in.name == "InPlace"

    with pytest.raises(ValueError):
        displace_mesh(box, noise, mapping="unknown_mapping")
