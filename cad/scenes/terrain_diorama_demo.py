"""
High-Detail Fractured Terrain & Cleaved Rocks Diorama Example Scene.

Showcases:
1. Multi-frequency procedural noise composition (`CompositeNoise` combining
   ridged `FBMNoise(SimplexNoise)`, `VoronoiNoise` plate steps + fracture cracks,
   and fine `FBMNoise(PerlinNoise)` micro-roughness).
2. High-resolution closed polar `TerrainModel` with central impact crater and rim falloff.
3. Faceted planar-cleavage `RockModel` shards & rubble boulders.
4. Impact-oriented `radial_pattern` and `radial_tilt` placement in local (radial, tangent, up) frames.
5. Optional exact manifold boolean union + `cleanup_for_export()` for watertight 3D printing.
"""

from __future__ import annotations

import math
from typing import Any, Callable, List

import numpy as np

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

from cad.scene import (
    BaseScene,
    CompositeNoise,
    FBMNoise,
    ObjectGroup,
    OriginMode,
    PerlinNoise,
    RockModel,
    SDFGroup,
    SimplexNoise,
    TerrainModel,
    UnionOp,
    VoronoiNoise,
    radial_pattern,
    radial_tilt,
)


class TerrainDioramaDemoScene(BaseScene):
    """
    High-detail fractured stone diorama base with layered noise terrain,
    impact crater, flared rock shards, and accent rubble boulders.
    """

    __test__: bool = False
    name: str = "Terrain & Rocks Diorama"

    def __init__(self) -> None:
        super().__init__()

        # Terrain geometry & resolution
        self.deck_radius: float = 72.0
        self.deck_height: float = 15.0
        self.radial_segments: int = 56
        self.angular_segments: int = 144

        # Layered noise controls
        self.relief_amplitude: float = 2.6
        self.plate_step_amplitude: float = 1.6
        self.crack_depth: float = 3.2
        self.crack_width: float = 0.075
        self.micro_roughness: float = 0.45
        self.crater_depth: float = 4.2
        self.crater_radius: float = 30.0
        self.edge_falloff: float = 5.0

        # Rock rings & rubble controls
        self.shard_count: int = 10
        self.shard_flare_deg: float = 28.0
        self.rubble_count: int = 8
        self.rock_detail_amplitude: float = 0.85
        self.rock_detail_max_edge: float = 2.6
        self.seed: int = 42
        self.boolean_fuse: bool = False

        # Cache initial model in __init__ for 60 FPS viewport rendering
        self.model: Any = self.construct_model()

    def _build_terrain_noise(self) -> CompositeNoise:
        """Layer 4 procedural noise generators across macro, meso, and micro frequencies."""
        macro_ridges = FBMNoise(
            base_noise=SimplexNoise(seed=self.seed),
            octaves=4,
            lacunarity=2.05,
            persistence=0.5,
            variant="ridged",
            frequency=0.028,
            amplitude=self.relief_amplitude,
            offset=-0.45 * self.relief_amplitude,
        )
        voronoi_plates = VoronoiNoise(
            seed=self.seed + 13,
            frequency=0.048,
            mode="cell_id",
            amplitude=self.plate_step_amplitude,
            offset=-0.5 * self.plate_step_amplitude,
        )
        voronoi_cracks = VoronoiNoise(
            seed=self.seed + 13,
            frequency=0.048,
            mode="crack",
            crack_width=self.crack_width,
            amplitude=self.crack_depth,
        )
        micro_grit = FBMNoise(
            base_noise=PerlinNoise(seed=self.seed + 101),
            octaves=3,
            lacunarity=2.2,
            persistence=0.5,
            variant="fbm",
            frequency=0.14,
            amplitude=self.micro_roughness,
        )

        return CompositeNoise(
            generators=[macro_ridges, voronoi_plates, voronoi_cracks, micro_grit],
            combiner=lambda ridges, plates, cracks, grit: ridges + plates - cracks + grit,
        )

    def construct_model(self) -> Any:
        rng = np.random.default_rng(self.seed)
        self.report_progress(0.10, "Generating fractured terrain deck...")
        terrain_noise = self._build_terrain_noise()

        # 1. High-detail fractured stone terrain deck
        deck = TerrainModel(
            noise=terrain_noise,
            mode="polar",
            radius=self.deck_radius,
            height=self.deck_height,
            crater_depth=self.crater_depth,
            crater_radius=self.crater_radius,
            edge_falloff=self.edge_falloff,
            radial_segments=self.radial_segments,
            angular_segments=self.angular_segments,
            min_thickness=2.0,
            origin_mode=OriginMode.GROUND,
            color=(138, 134, 128, 255),
            name="Fractured_Terrain_Deck",
        )

        # 2. Outer ring of dramatic flared planar-cleavage rock shards with 3D stone surface detail
        self.report_progress(0.35, "Sculpting cleaved rock shards...")
        rock_detail_noise = CompositeNoise(
            generators=[
                FBMNoise(
                    base_noise=SimplexNoise(seed=self.seed + 77),
                    octaves=3,
                    variant="ridged",
                    frequency=0.14,
                    amplitude=0.75,
                    offset=-0.35,
                ),
                VoronoiNoise(
                    seed=self.seed + 89,
                    frequency=0.18,
                    mode="crack",
                    crack_width=0.12,
                    amplitude=0.45,
                ),
            ],
            combiner=lambda strata, micro_crack: strata - micro_crack,
        )

        n_shards = max(3, int(self.shard_count))
        shards: List[Any] = []
        shard_radii: List[float] = []
        shard_tilts: List[float] = []
        shard_rolls: List[float] = []
        shard_yaws: List[float] = []
        shard_angles: List[float] = []

        base_angle_step = 360.0 / n_shards
        for i in range(n_shards):
            # Alternate tall dramatic spires with broader medium crags
            is_tall = (i % 2 == 0)
            sx = float(rng.uniform(16.0, 24.0) if is_tall else rng.uniform(14.0, 20.0))
            sy = float(rng.uniform(13.0, 19.0))
            sz = float(rng.uniform(26.0, 38.0) if is_tall else rng.uniform(16.0, 24.0))
            shade = int(rng.integers(106, 132))
            rock: Any = RockModel(
                size=(sx, sy, sz),
                num_planes=20,
                angularity=0.68,
                flat_bottom=True,
                taper_top=0.38 if is_tall else 0.22,
                seed=self.seed * 31 + 100 + i,
                origin_mode=OriginMode.GROUND,
                color=(shade, shade - 4, shade - 9, 255),
                name=f"Outer_Shard_{i + 1}",
            )
            if self.rock_detail_amplitude > 1e-4:
                rock = rock.displace(
                    rock_detail_noise,
                    amplitude=self.rock_detail_amplitude,
                    mapping="local",
                    max_edge_length=self.rock_detail_max_edge,
                    keep_flat_bottom=True,
                    flat_bottom_fade=2.0,
                    name=f"Outer_Shard_{i + 1}",
                )
            shards.append(rock)
            shard_angles.append(i * base_angle_step + float(rng.uniform(-9.0, 9.0)))
            shard_radii.append(self.deck_radius * float(rng.uniform(0.68, 0.80)))
            shard_tilts.append(self.shard_flare_deg + float(rng.uniform(-8.0, 10.0)))
            shard_rolls.append(float(rng.uniform(-12.0, 12.0)))
            shard_yaws.append(float(rng.uniform(-25.0, 25.0)))

        outer_ring = radial_pattern(
            shards,
            angles_deg=shard_angles,
            radius=shard_radii,
            z=max(2.0, self.deck_height * 0.42),
            tilt_out_deg=shard_tilts,
            roll_deg=shard_rolls,
            yaw_offset_deg=shard_yaws,
            name="Outer_Shard_Ring",
        )

        # 3. Inner rubble chunks & accent boulders scattered around the crater rim
        self.report_progress(0.75, "Placing crater rubble boulders...")
        n_rubble = max(0, int(self.rubble_count))
        rubble_objs: List[RockModel] = []
        for j in range(n_rubble):
            angle = (j + 0.5) * (360.0 / max(1, n_rubble)) + float(rng.uniform(-14.0, 14.0))
            rad = self.deck_radius * float(rng.uniform(0.42, 0.62))
            sx = float(rng.uniform(8.0, 14.0))
            sy = float(rng.uniform(7.0, 12.0))
            sz = float(rng.uniform(6.5, 13.0))
            shade = int(rng.integers(116, 144))

            # Sample local terrain height so each boulder sits firmly embedded in the deck
            a_rad = math.radians(angle)
            tx = rad * math.cos(a_rad)
            ty = rad * math.sin(a_rad)
            local_z = float(deck._terrain_height_fn(np.array([tx]), np.array([ty]))[0])

            boulder = RockModel(
                size=(sx, sy, sz),
                num_planes=16,
                angularity=0.62,
                flat_bottom=True,
                taper_top=0.15,
                seed=self.seed * 53 + 300 + j,
                origin_mode=OriginMode.GROUND,
                color=(shade, shade - 3, shade - 7, 255),
                name=f"Rubble_Boulder_{j + 1}",
            )
            placed_boulder = radial_tilt(
                boulder,
                angle_deg=angle,
                radius=rad,
                z=max(2.0, local_z - sz * 0.35),
                tilt_out_deg=float(rng.uniform(8.0, 24.0)),
                roll_deg=float(rng.uniform(-18.0, 18.0)),
                yaw_offset_deg=float(rng.uniform(0.0, 360.0)),
                copy_object=False,
            )
            rubble_objs.append(placed_boulder)

        if self.boolean_fuse:
            self.report_progress(0.88, "Running manifold boolean union & cleanup...")
            all_parts = [deck, *outer_ring.children, *rubble_objs]
            fused = SDFGroup("Terrain_Diorama_Fused", all_parts, op=UnionOp())
            res = fused.cleanup_for_export(min_volume=2.0, unpinch_offset=2e-3)
            self.report_progress(1.0, "Done")
            return res

        self.report_progress(1.0, "Done")
        groups = [deck, outer_ring]
        if rubble_objs:
            groups.append(ObjectGroup("Crater_Rubble", rubble_objs))
        return ObjectGroup("Terrain_Rocks_Diorama", groups)

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        if dpg is None:
            return

        def _on_float(sender: Any, app_data: Any, user_data: str) -> None:
            setattr(self, user_data, float(app_data))
            self.model = self.construct_model()
            on_change_callback()

        def _on_int(sender: Any, app_data: Any, user_data: str) -> None:
            setattr(self, user_data, int(app_data))
            self.model = self.construct_model()
            on_change_callback()

        def _on_bool(sender: Any, app_data: Any, user_data: str) -> None:
            setattr(self, user_data, bool(app_data))
            self.model = self.construct_model()
            on_change_callback()

        dpg.add_text("Terrain & Noise Parameters", parent=parent_tag)
        dpg.add_slider_float(
            label="Deck Radius",
            tag="td_deck_radius",
            default_value=self.deck_radius,
            min_value=35.0,
            max_value=120.0,
            callback=_on_float,
            user_data="deck_radius",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Deck Height",
            tag="td_deck_height",
            default_value=self.deck_height,
            min_value=6.0,
            max_value=30.0,
            callback=_on_float,
            user_data="deck_height",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Ridge Relief",
            tag="td_relief_amp",
            default_value=self.relief_amplitude,
            min_value=0.0,
            max_value=8.0,
            callback=_on_float,
            user_data="relief_amplitude",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Crack Depth",
            tag="td_crack_depth",
            default_value=self.crack_depth,
            min_value=0.0,
            max_value=6.0,
            callback=_on_float,
            user_data="crack_depth",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Crater Depth",
            tag="td_crater_depth",
            default_value=self.crater_depth,
            min_value=0.0,
            max_value=10.0,
            callback=_on_float,
            user_data="crater_depth",
            parent=parent_tag,
        )

        dpg.add_separator(parent=parent_tag)
        dpg.add_text("Cleaved Rocks & Layout", parent=parent_tag)
        dpg.add_slider_int(
            label="Outer Shards",
            tag="td_shard_count",
            default_value=self.shard_count,
            min_value=3,
            max_value=18,
            callback=_on_int,
            user_data="shard_count",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Shard Flare (deg)",
            tag="td_shard_flare",
            default_value=self.shard_flare_deg,
            min_value=-15.0,
            max_value=55.0,
            callback=_on_float,
            user_data="shard_flare_deg",
            parent=parent_tag,
        )
        dpg.add_slider_int(
            label="Rubble Boulders",
            tag="td_rubble_count",
            default_value=self.rubble_count,
            min_value=0,
            max_value=16,
            callback=_on_int,
            user_data="rubble_count",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Rock Surface Detail",
            tag="td_rock_detail_amp",
            default_value=self.rock_detail_amplitude,
            min_value=0.0,
            max_value=2.5,
            callback=_on_float,
            user_data="rock_detail_amplitude",
            parent=parent_tag,
        )
        dpg.add_slider_int(
            label="Random Seed",
            tag="td_seed",
            default_value=self.seed,
            min_value=1,
            max_value=500,
            callback=_on_int,
            user_data="seed",
            parent=parent_tag,
        )
        dpg.add_checkbox(
            label="Boolean Fuse (Watertight STL)",
            tag="td_boolean_fuse",
            default_value=self.boolean_fuse,
            callback=_on_bool,
            user_data="boolean_fuse",
            parent=parent_tag,
        )


__all__ = ["TerrainDioramaDemoScene"]
