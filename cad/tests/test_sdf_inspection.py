"""Unit tests for the realtime SDF Inspection engine and all 8 visualization modes."""

from __future__ import annotations

import numpy as np
import pytest

from cad.core import BoxModel, CylinderModel, ObjectGroup, SphereModel
from cad.core.analysis.sdf_inspection import (
    SDFDisplayMode,
    SDFInspectionCache,
    SDFInspectionConfig,
    sdf_value_to_rgba,
)


def test_sdf_value_to_rgba_diverging_and_opaque_threshold():
    """Negative values map to cool tones, positive to warm tones, and <= opaque_threshold becomes opaque."""
    vals = np.array([-10.0, -3.0, 0.0, 5.0, 10.0], dtype=np.float64)
    cols = sdf_value_to_rgba(vals, -10.0, 10.0, alpha=0.3, opaque_threshold=-2.0)
    assert cols.shape == (5, 4)
    # Deep interior (-10, -3) <= -2.0 -> alpha == 1.0; >= 0.0 -> alpha == 0.3
    np.testing.assert_allclose(cols[:2, 3], [1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(cols[2:, 3], [0.3, 0.3, 0.3], atol=1e-5)
    # Deep interior is blue-dominant, far exterior is red-dominant
    assert cols[0, 2] > cols[0, 0]
    assert cols[-1, 0] > cols[-1, 2]


@pytest.mark.parametrize("mode", list(SDFDisplayMode))
def test_all_sdf_display_modes_produce_valid_geometry(mode: SDFDisplayMode):
    """Every SDF display mode generates non-empty, valid float32 buffers for a closed mesh."""
    sph = SphereModel(radius=16.0, name="TestSphere")
    cache = SDFInspectionCache()
    cfg = SDFInspectionConfig(
        enabled=True,
        mode=mode,
        resolution=20,
        min_val=-20.0,
        max_val=0.0,
        opacity=0.35,
        opaque_threshold_enabled=True,
        opaque_threshold=-6.0,
        iso_levels=3,
        streamline_stride=2,
        show_hessian_minima=True,
    )
    clip = (np.array([0.0, 0.0, 1.0]), 16.0)
    data = cache.get_or_build(sph, cfg, clip_plane=clip)
    assert data is not None
    assert data.actual_min < -10.0
    assert data.actual_max > 0.0
    # Effective range must be clamped inside [actual_min, actual_max]
    assert data.effective_min >= data.actual_min - 1e-6
    assert data.effective_max <= data.actual_max + 1e-6
    # Hessian minima overlay should be populated
    assert len(data.marker_verts) > 0 and len(data.marker_verts) == len(data.marker_colors)

    if mode == SDFDisplayMode.OPAQUE_3D_HEATMAP:
        assert len(data.opaque_tri_verts) > 0
        assert len(data.opaque_tri_verts) == len(data.opaque_tri_colors)
    elif mode == SDFDisplayMode.TRANSPARENT_3D_HEATMAP:
        # Both opaque core (<= -6) and translucent outer shell (> -6) present
        assert len(data.opaque_tri_verts) > 0
        assert len(data.trans_tri_verts) > 0
    elif mode == SDFDisplayMode.GRID_POINTS:
        assert len(data.point_verts) > 0
        assert np.any(data.point_colors[:, 3] > 0.95)  # opaque core points
        assert np.any(data.point_colors[:, 3] < 0.85)  # translucent outer points
    elif mode == SDFDisplayMode.STREAMLINES:
        assert len(data.line_verts) > 0 and len(data.line_verts) % 2 == 0
    elif mode == SDFDisplayMode.ISO_OPAQUE:
        assert len(data.opaque_tri_verts) > 0
    elif mode == SDFDisplayMode.ISO_TRANSPARENT:
        assert len(data.opaque_tri_verts) > 0 or len(data.trans_tri_verts) > 0
    elif mode == SDFDisplayMode.ISO_WIREFRAME:
        assert len(data.line_verts) > 0 and len(data.line_verts) % 2 == 0
    elif mode == SDFDisplayMode.SLICE_2D_HEATMAP:
        assert data.is_2d_slice
        assert len(data.trans_tri_verts) > 0 or len(data.opaque_tri_verts) > 0
        assert len(data.line_verts) > 0  # iso-contour lines


def test_sdf_cache_hit_and_realtime_animation_invalidation():
    """Cache returns identical object when static, and recomputes automatically when mesh animates or selection changes."""
    cyl = CylinderModel(radius=10.0, height=40.0, name="AnimLimb")
    box = BoxModel(20.0, 20.0, 20.0, name="OtherBox").translate(35.0, 0.0, 0.0)
    grp = ObjectGroup(name="SceneGrp", objects=[cyl, box])

    cache = SDFInspectionCache()
    cfg = SDFInspectionConfig(enabled=True, mode=SDFDisplayMode.GRID_POINTS, resolution=18, max_val=0.0)

    # 1. Full scene AABB
    d1 = cache.get_or_build(grp, cfg)
    d2 = cache.get_or_build(grp, cfg)
    assert d1 is not None and d2 is d1  # cache hit!
    assert d1.target_name == "SceneGrp"

    # 2. Mutate vertices (simulating realtime skeletal animation) -> cache invalidates automatically
    cyl.vertices = cyl.vertices + np.array([5.0, 0.0, 0.0], dtype=cyl.vertices.dtype)
    d3 = cache.get_or_build(grp, cfg)
    assert d3 is not None and d3 is not d1

    # 3. Single selected object -> inspects only that object's AABB
    d_sel = cache.get_or_build(box, cfg)
    assert d_sel is not None
    assert d_sel.target_name == "OtherBox"
    assert float(np.min(d_sel.point_verts[:, 0])) > 15.0


def test_sdf_inspection_no_double_transform_and_no_bridges():
    """Translated ObjectGroup children match exact world vertices without double-transform or artificial bridges."""
    left_box = BoxModel(12.0, 12.0, 12.0, name="Left").translate(-25.0, 0.0, 0.0)
    right_box = BoxModel(12.0, 12.0, 12.0, name="Right").translate(25.0, 0.0, 0.0)
    grp = ObjectGroup(name="SplitAssembly", objects=[left_box, right_box])

    cache = SDFInspectionCache()
    cfg = SDFInspectionConfig(enabled=True, mode=SDFDisplayMode.GRID_POINTS, resolution=28, max_val=0.0)
    data = cache.get_or_build(grp, cfg)
    assert data is not None

    # SDF interior points must match exact world bbox (no double-translation to +-50)
    xs = data.point_verts[:, 0]
    assert float(np.min(xs)) > -35.0 and float(np.max(xs)) < 35.0
    # Empty gap in the middle (-10 < x < 10) must NOT have artificial rigging bridge voxels!
    assert not np.any((xs > -10.0) & (xs < 10.0))


def test_hessian_overlay_not_recomputed_on_slice_or_minmax_change(monkeypatch):
    """Changing slice plane, min/max range, opacity, or mode reuses cached Hessian minima without recomputation."""
    import cad.core.analysis.sdf_inspection as si

    calls = {"count": 0}
    orig = si.build_hessian_minima_overlay

    def _counted(*args, **kwargs):
        calls["count"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(si, "build_hessian_minima_overlay", _counted)

    sph = SphereModel(radius=16.0, name="CachedSphere")
    cache = SDFInspectionCache()
    cfg = SDFInspectionConfig(
        enabled=True,
        mode=SDFDisplayMode.SLICE_2D_HEATMAP,
        resolution=20,
        min_val=-20.0,
        max_val=0.0,
        streamline_stride=2.0,
        show_hessian_minima=True,
    )

    d1 = cache.get_or_build(sph, cfg, clip_plane=(np.array([0.0, 0.0, 1.0]), 16.0))
    assert d1 is not None and calls["count"] == 1

    # Move slice plane -> Hessian must NOT recompute!
    d2 = cache.get_or_build(sph, cfg, clip_plane=(np.array([0.0, 0.0, 1.0]), 12.0))
    assert d2 is not None and calls["count"] == 1

    # Tighten min/max range -> filters cached Hessian points without recomputing!
    cfg.min_val = -12.0
    cfg.max_val = -4.0
    d3 = cache.get_or_build(sph, cfg, clip_plane=(np.array([0.0, 0.0, 1.0]), 12.0))
    assert d3 is not None and calls["count"] == 1

    # Change display mode -> still reuses cached Hessian points!
    cfg.mode = SDFDisplayMode.ISO_WIREFRAME
    d4 = cache.get_or_build(sph, cfg)
    assert d4 is not None and calls["count"] == 1

    # Only changing stride (or mesh/resolution) recomputes Hessian
    cfg.streamline_stride = 1.5
    d5 = cache.get_or_build(sph, cfg)
    assert d5 is not None and calls["count"] == 2


def test_sliced_3d_heatmap_populates_solid_cross_section_cap():
    """Sliced Opaque/Transparent 3D heatmaps emit unclipped cross-section cap geometry on the cut plane."""
    sph = SphereModel(radius=16.0, name="CappedSphere")
    cache = SDFInspectionCache()
    clip = (np.array([0.0, 0.0, 1.0]), 16.0)

    cfg = SDFInspectionConfig(
        enabled=True,
        mode=SDFDisplayMode.OPAQUE_3D_HEATMAP,
        resolution=20,
        min_val=-20.0,
        max_val=20.0,
        slice_with_live_slicer=True,
    )
    d_unsliced = cache.get_or_build(sph, cfg, clip_plane=clip, clip_plane_active=False)
    assert d_unsliced is not None and len(d_unsliced.cap_opaque_verts) == 0

    d_sliced = cache.get_or_build(sph, cfg, clip_plane=clip, clip_plane_active=True)
    assert d_sliced is not None and len(d_sliced.cap_opaque_verts) > 0
    assert len(d_sliced.line_verts) > 0  # iso-contours on the cut cap

    # Transparent 3D heatmap with opaque core threshold populates both opaque and translucent cap parts
    cfg.mode = SDFDisplayMode.TRANSPARENT_3D_HEATMAP
    cfg.opacity = 0.4
    cfg.opaque_threshold_enabled = True
    cfg.opaque_threshold = -4.0
    d_trans = cache.get_or_build(sph, cfg, clip_plane=clip, clip_plane_active=True)
    assert d_trans is not None
    assert len(d_trans.cap_opaque_verts) > 0
    assert len(d_trans.cap_trans_verts) > 0


def test_all_primitives_have_negative_interior_sdf():
    """All closed primitives (Box, RoundedBox, Cylinder, Capsule, Cone, Sphere, Torus) produce strictly negative interior SDFs at low and high resolutions."""
    from cad.core.analysis.sdf_inspection import compute_target_sdf_grid
    from cad.core.primitives import (
        BoxModel,
        CapsuleModel,
        ConeModel,
        CylinderModel,
        RoundedBoxModel,
        SphereModel,
        TorusModel,
    )

    cases = [
        ("Box", BoxModel(30.0, 30.0, 30.0), [0.0, 0.0, 15.0], -10.0),
        ("RoundedBox", RoundedBoxModel(30.0, 30.0, 30.0, 3.0), [0.0, 0.0, 15.0], -10.0),
        ("Cylinder", CylinderModel(15.0, 30.0), [0.0, 0.0, 15.0], -10.0),
        ("Capsule", CapsuleModel(10.0, 30.0), [0.0, 0.0, 25.0], -6.0),
        ("Cone", ConeModel(15.0, 30.0), [0.0, 0.0, 10.0], -6.0),
        ("Sphere", SphereModel(15.0), [0.0, 0.0, 15.0], -10.0),
        ("Torus", TorusModel(20.0, 6.0), [20.0, 0.0, 6.0], -3.0),
    ]
    for res in (28, 64):
        for name, obj, probe, max_expected in cases:
            grid = compute_target_sdf_grid(obj, resolution=res)
            assert grid is not None, f"{name} returned None grid at res={res}"
            val = float(grid.sample(np.array(probe, dtype=np.float64)))
            assert val < max_expected, f"{name} at res={res}: expected interior SDF < {max_expected}, got {val:.2f}"

    # Verify exact analytical signed_distance() precision on Box, Cylinder, Capsule, Cone
    for obj, probe in [
        (BoxModel(30.0, 30.0, 30.0), [0.0, 0.0, 15.0]),
        (CylinderModel(15.0, 30.0), [0.0, 0.0, 15.0]),
        (CapsuleModel(10.0, 30.0), [0.0, 0.0, 25.0]),
        (ConeModel(15.0, 0.0, 30.0), [0.0, 0.0, 10.0]),
    ]:
        grid = compute_target_sdf_grid(obj, resolution=32)
        assert grid is not None
        exact = float(obj.signed_distance(np.array(probe, dtype=np.float32)))
        sampled = float(grid.sample(np.array(probe, dtype=np.float64)))
        assert abs(sampled - exact) <= 0.8 * grid.pitch_mm, f"{obj.name}: sampled {sampled:.3f} vs exact {exact:.3f}"
        # At an actual grid node, values match analytical signed_distance() to float32 precision
        mid_ijk = tuple(s // 2 for s in grid.shape)
        node_world = grid.origin + np.array(mid_ijk, dtype=np.float64) * grid.spacing
        exact_node = float(obj.signed_distance(node_world.astype(np.float32)))
        assert abs(float(grid.values[mid_ijk]) - exact_node) < 1e-4


def test_sdf_inspection_cache_async_latest_only_coalescing():
    """
    Verify get_or_build_async() never blocks the caller, coalesces rapid updates into
    a single latest pending slot (dropping intermediate frames), invokes on_ready(),
    and converges to the final target state.
    """
    import threading
    import time

    cache = SDFInspectionCache()
    box = BoxModel(20.0, 20.0, 20.0)
    cfg = SDFInspectionConfig(enabled=True, mode=SDFDisplayMode.OPAQUE_3D_HEATMAP, resolution=16, max_val=0.0)

    ready_count = 0
    ready_lock = threading.Lock()

    def _on_ready():
        nonlocal ready_count
        with ready_lock:
            ready_count += 1

    # First call starts async build and returns None (no previous frame yet)
    first = cache.get_or_build_async(box, cfg, on_ready=_on_ready)
    assert cache.wait_idle(timeout=5.0) is True
    assert ready_count >= 1

    # Subsequent call with unchanged state returns cached result immediately without launching work
    data1 = cache.get_or_build_async(box, cfg, on_ready=_on_ready)
    assert data1 is not None
    assert len(data1.opaque_tri_verts) > 0
    assert not cache.is_busy

    # Simulate slow worker by wrapping _build_from_snapshot to count actual builds
    build_positions = []
    orig_build = cache._build_from_snapshot

    def _slow_build(*args, **kwargs):
        time.sleep(0.03)
        res = orig_build(*args, **kwargs)
        if res is not None and len(res.opaque_tri_verts) > 0:
            build_positions.append(float(np.mean(res.opaque_tri_verts[:, 0])))
        return res

    cache._build_from_snapshot = _slow_build  # type: ignore[method-assign]

    # Rapidly move box across 12 positions faster than the worker can finish
    for i in range(1, 13):
        box.position = [float(i * 10.0), 0.0, 0.0]
        cur = cache.get_or_build_async(box, cfg, on_ready=_on_ready)
        # Never flickers to None while updating!
        assert cur is not None

    assert cache.wait_idle(timeout=5.0) is True
    # Trigger the post-completion recheck (simulating the repaint triggered by on_ready)
    cache.get_or_build_async(box, cfg, on_ready=_on_ready)
    assert cache.wait_idle(timeout=5.0) is True
    final_data = cache.get_or_build_async(box, cfg, on_ready=_on_ready)
    assert final_data is not None
    # Final SDF vertices must be centered at the last position (x = 120 mm)
    assert abs(float(np.mean(final_data.opaque_tri_verts[:, 0])) - 120.0) < 3.0
    # Single-flight coalescing must have dropped intermediate frames (far fewer builds than 12)
    assert len(build_positions) < 6

    # Disabling clears cache cleanly
    cfg_off = SDFInspectionConfig(enabled=False)
    assert cache.get_or_build_async(box, cfg_off) is None



def test_sdf_inspection_probe_flows_extrema_stats_and_screenshot(tmp_path):
    from cad.core.analysis.sdf_inspection import (
        SDFDisplayMode,
        SDFInspectionConfig,
        extract_target_sdf_extrema,
        extract_target_sdf_flows,
        probe_target_sdf,
        render_sdf_screenshot_to_file,
        resolve_sdf_display_mode,
        summarize_target_sdf,
    )
    from cad.core.rendering.gl_preview import HAS_OPENGL

    # Mode resolution (enum, full label, CLI slugs, invalid)
    assert resolve_sdf_display_mode(SDFDisplayMode.STREAMLINES) == SDFDisplayMode.STREAMLINES
    assert resolve_sdf_display_mode("2d_slice") == SDFDisplayMode.SLICE_2D_HEATMAP
    assert resolve_sdf_display_mode("opaque_3d") == SDFDisplayMode.OPAQUE_3D_HEATMAP
    assert resolve_sdf_display_mode("Isosurfaces (Wireframe)") == SDFDisplayMode.ISO_WIREFRAME
    assert resolve_sdf_display_mode("") == SDFDisplayMode.SLICE_2D_HEATMAP
    with pytest.raises(ValueError):
        resolve_sdf_display_mode("not_a_real_mode")

    # Summary stats on a centered box
    box = BoxModel(20.0, 20.0, 20.0, origin_mode="center", name="ProbeBox")
    stats = summarize_target_sdf(box, resolution=16)
    assert stats["target"] == "ProbeBox"
    assert stats["analytical_sdf"] is True
    assert stats["global_min"]["value_mm"] < -5.0
    assert stats["global_max"]["value_mm"] > 0.0
    assert stats["estimated_volume_mm3"] > 0.0

    # Probe inside, on-surface, and outside points with and without Hessian
    probe_res = probe_target_sdf(
        box,
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        resolution=18,
        include_hessian=True,
    )
    assert probe_res["count"] == 3
    assert probe_res["probes"][0]["region"] == "inside"
    assert probe_res["probes"][0]["sdf_mm"] == pytest.approx(-10.0, abs=0.05)
    assert "shape_type" in probe_res["probes"][0] and "laplacian" in probe_res["probes"][0]
    assert probe_res["probes"][1]["region"] == "surface"
    assert probe_res["probes"][2]["region"] == "outside"

    probe_no_h = probe_target_sdf(box, [0.0, 0.0, 0.0], resolution=14, include_hessian=False)
    assert probe_no_h["count"] == 1 and "shape_type" not in probe_no_h["probes"][0]
    with pytest.raises(ValueError):
        probe_target_sdf(box, [])

    # Flows: explicit descent seed toward center, ascent seed outward, and strided grid
    flows_desc = extract_target_sdf_flows(box, seeds=[[5.0, 0.0, 0.0]], direction="descent", resolution=18, max_steps=20)
    assert flows_desc["count"] == 1
    assert flows_desc["flows"][0]["end_sdf_mm"] < flows_desc["flows"][0]["start_sdf_mm"]

    flows_asc = extract_target_sdf_flows(box, seeds=[[5.0, 0.0, 0.0]], direction="ascent", resolution=18, max_steps=10)
    assert flows_asc["count"] == 1
    assert flows_asc["flows"][0]["end_sdf_mm"] > flows_asc["flows"][0]["start_sdf_mm"]

    flows_grid = extract_target_sdf_flows(box, direction="descent", resolution=14, stride=4.0, max_paths=10)
    assert flows_grid["count"] >= 1
    with pytest.raises(ValueError):
        extract_target_sdf_flows(box, direction="sideways")

    # Extrema: all, minima, maxima (hollow box has an interior local maximum!), saddles
    hollow = BoxModel(24.0, 24.0, 24.0, origin_mode="center").difference(
        BoxModel(12.0, 12.0, 12.0, origin_mode="center")
    )
    ext_all = extract_target_sdf_extrema(hollow, resolution=18, kind="all", stride=2.0, max_points=50)
    assert ext_all["global_min"]["value_mm"] < 0.0
    assert ext_all["minima_count"] >= 1
    assert ext_all["maxima_count"] >= 1
    with pytest.raises(ValueError):
        extract_target_sdf_extrema(box, kind="unknown_kind")

    # Offscreen SDF screenshot
    if HAS_OPENGL:
        out_png = tmp_path / "sdf_slice.png"
        cfg = SDFInspectionConfig(
            enabled=True,
            mode=SDFDisplayMode.SLICE_2D_HEATMAP,
            resolution=16,
            show_hessian_minima=True,
        )
        res_ss = render_sdf_screenshot_to_file(
            out_png,
            box,
            config=cfg,
            clip_plane=(np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0),
            clip_enabled=True,
            view="iso",
            width=128,
            height=96,
        )
        assert res_ss["status"] == "ok"
        assert out_png.is_file() and out_png.stat().st_size > 100


def test_hessian_minima_independent_of_show_sdf_and_min_max_range():
    """Verify Show Local Minima works even when Show SDF is off and is unaffected by Min/Max SDF."""
    box = BoxModel(20.0, 20.0, 20.0, origin_mode="center")
    cache = SDFInspectionCache()

    # 1. Show SDF disabled, Show Local Minima enabled -> markers present, no SDF triangles/lines
    cfg_only_minima = SDFInspectionConfig(
        enabled=False,
        show_hessian_minima=True,
        resolution=16,
        streamline_stride=1.0,
        min_val=-1.0,
        max_val=0.0,
    )
    d1 = cache.get_or_build(box, cfg_only_minima)
    assert d1 is not None
    assert len(d1.opaque_tri_verts) == 0 and len(d1.trans_tri_verts) == 0
    assert len(d1.marker_verts) > 0

    # 2. Narrowing Min/Max SDF range does NOT cut out deep interior Hessian minima
    cfg_full = SDFInspectionConfig(
        enabled=True,
        mode=SDFDisplayMode.SLICE_2D_HEATMAP,
        show_hessian_minima=True,
        resolution=16,
        streamline_stride=1.0,
        min_val=-15.0,
        max_val=15.0,
    )
    cfg_narrow = SDFInspectionConfig(
        enabled=True,
        mode=SDFDisplayMode.SLICE_2D_HEATMAP,
        show_hessian_minima=True,
        resolution=16,
        streamline_stride=1.0,
        min_val=-1.0,
        max_val=1.0,
    )
    d_full = cache.get_or_build(box, cfg_full)
    d_narrow = cache.get_or_build(box, cfg_narrow)
    assert d_full is not None and d_narrow is not None
    assert len(d_full.marker_verts) == len(d_narrow.marker_verts) and len(d_full.marker_verts) > 0

    # 3. Both disabled -> returns None
    assert cache.get_or_build(box, SDFInspectionConfig(enabled=False, show_hessian_minima=False)) is None
