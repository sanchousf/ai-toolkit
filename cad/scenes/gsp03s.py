from __future__ import annotations
from typing import Callable, Tuple

import dearpygui.dearpygui as dpg
import numpy as np

from utils.scene import BaseScene
from utils.object import MeshObject, ObjectGroup
from utils.primitives import BoxModel

class GSP03SScene(BaseScene):
    """
    GSP03S Office Plan Scene.
    """

    name: str = "GSP03S Office Plan"

    COLOR_FLOOR_BASE = (242, 244, 246, 255)
    COLOR_WALL_EXT = (80, 110, 145, 255)
    COLOR_FLOOR_CORE = (218, 222, 226, 255)
    COLOR_FLOOR_TEAL = (168, 232, 222, 255)
    COLOR_FLOOR_GOLD = (232, 208, 142, 255)
    COLOR_FLOOR_DARK = (130, 140, 150, 255)

    def __init__(self):
        super().__init__()
        # Sizing: 280.0 mm x 148.8 mm (aspect ratio matches map_gsp03s.png, fits A4 bed)
        self.room_length: float = 280.0
        self.room_width: float = 148.8
        self.floor_thickness: float = 1.0
        self.ext_wall_height: float = 12.0
        self.ext_wall_thickness: float = 2.0
        self.carpet_thickness: float = 0.2
        
        # Floor Zones Configuration: { name: [u, v, width, height, color] }
        # Accessible as properties for manual tweaking
        self.floor_zones = {
            "work_area_top_left": [0.005, 0.012, 0.325, 0.448, self.COLOR_FLOOR_TEAL],
            "work_area_bottom_left": [0.090, 0.465, 0.145, 0.525, self.COLOR_FLOOR_TEAL],
            "work_area_top_right": [0.675, 0.012, 0.320, 0.343, self.COLOR_FLOOR_TEAL],
            "work_area_bottom_right": [0.835, 0.355, 0.160, 0.500, self.COLOR_FLOOR_TEAL],
            
            "dining_south_canteen": [0.402, 0.725, 0.215, 0.270, self.COLOR_FLOOR_GOLD],
            "dining_north_kitchenette": [0.385, 0.040, 0.230, 0.210, self.COLOR_FLOOR_GOLD],
            
            "meeting_far_west_top": [0.002, 0.465, 0.086, 0.126, self.COLOR_FLOOR_CORE],
            "meeting_far_west_middle": [0.002, 0.591, 0.086, 0.201, self.COLOR_FLOOR_CORE],
            "meeting_far_west_bottom": [0.002, 0.792, 0.086, 0.203, self.COLOR_FLOOR_CORE],
            "meeting_mid_west": [0.235, 0.465, 0.050, 0.265, self.COLOR_FLOOR_CORE],
            "meeting_south_west": [0.240, 0.760, 0.161, 0.195, self.COLOR_FLOOR_CORE],
            "meeting_center_west_top": [0.3060, 0.5713, 0.0833, 0.0736, self.COLOR_FLOOR_CORE],
            "meeting_center_west_bottom": [0.3060, 0.6470, 0.0833, 0.0730, self.COLOR_FLOOR_CORE],
            "meeting_mid_west_tech_room": [0.3893, 0.5713, 0.0172, 0.0736, self.COLOR_FLOOR_CORE],
            "meeting_north_west": [0.335, 0.040, 0.050, 0.200, self.COLOR_FLOOR_CORE],
            "meeting_north_east": [0.615, 0.040, 0.060, 0.200, self.COLOR_FLOOR_CORE],
            "meeting_central_boardroom": [0.335, 0.330, 0.105, 0.090, self.COLOR_FLOOR_CORE],
            "meeting_center_north": [0.525, 0.330, 0.150, 0.090, self.COLOR_FLOOR_CORE],
            "meeting_east_collab_west_block": [0.620, 0.640, 0.080, 0.170, self.COLOR_FLOOR_CORE],
            "meeting_east_collab_east_block": [0.720, 0.570, 0.100, 0.240, self.COLOR_FLOOR_CORE],
            "meeting_east_flank_tech_rooms": [0.440, 0.330, 0.030, 0.090, self.COLOR_FLOOR_CORE],
            "meeting_east_wing_tech_room": [0.710, 0.410, 0.115, 0.120, self.COLOR_FLOOR_CORE],
            
            "core_restroom_men": [0.3360, 0.4331, 0.0640, 0.0977, self.COLOR_FLOOR_DARK],
            "core_restroom_women": [0.4028, 0.4331, 0.0667, 0.0977, self.COLOR_FLOOR_DARK],
            "core_elevator_1": [0.4939, 0.4401, 0.0257, 0.0507, self.COLOR_FLOOR_DARK],
            "core_elevator_2": [0.5261, 0.4401, 0.0257, 0.0507, self.COLOR_FLOOR_DARK],
            "core_elevator_3": [0.5600, 0.4401, 0.0254, 0.0507, self.COLOR_FLOOR_DARK],
            "core_elevator_service": [0.5894, 0.4350, 0.0312, 0.0558, self.COLOR_FLOOR_CORE],
            "core_elevator_4": [0.6247, 0.4407, 0.0257, 0.0501, self.COLOR_FLOOR_DARK],
            "core_elevator_5": [0.6562, 0.4401, 0.0261, 0.0507, self.COLOR_FLOOR_DARK],
            "core_elevator_shaft": [0.5330, 0.4180, 0.0500, 0.0180, self.COLOR_FLOOR_CORE],
            "meeting_central_tech_room": [0.490, 0.565, 0.080, 0.030, self.COLOR_FLOOR_CORE],
            "core_lower_elevators": [0.490, 0.595, 0.080, 0.090, self.COLOR_FLOOR_DARK],
            "core_small_toilets": [0.620, 0.565, 0.080, 0.040, self.COLOR_FLOOR_DARK],
            "core_staircase_1": [0.4065, 0.5745, 0.0635, 0.0647, self.COLOR_FLOOR_DARK],
            "core_staircase_2": [0.570, 0.565, 0.050, 0.145, self.COLOR_FLOOR_DARK],
        }

        self._zone_tiles: Dict[str, BoxModel] = {}
        self._root_group = ObjectGroup(name="GSP03S Root")
        self.construct_model()

    def update_zone_geometry(self, zone_name: str) -> None:
        """Rapidly update a single zone's dimensions and position in-place without rebuilding the scene."""
        if zone_name not in self.floor_zones:
            return
        props = self.floor_zones[zone_name]
        u0, v0, du, dv = props[0], props[1], props[2], props[3]
        th = props[5] if len(props) > 5 else self.carpet_thickness
        tile = self._zone_tiles.get(zone_name)
        if tile is not None:
            x0, y0 = self.uv_to_xy(u0 + du / 2.0, v0 + dv / 2.0)
            dx, dy = self.uv_size_to_xy(du, dv)
            tile.update_parameters(length=dx, width=dy, height=th)
            tile.position = np.array([x0, y0, self.floor_thickness], dtype=np.float32)
            self._root_group.invalidate_cache()
        else:
            self.construct_model()

    def construct_model(self) -> MeshObject:
        """Rebuild the scene model."""
        self._root_group.clear()
        self._zone_tiles.clear()
        self._build_floors()
        self._build_exterior_walls()
        return self._root_group

    def _on_zone_param_changed(self, sender: str | int, app_data: float, user_data: Tuple[str, int]) -> None:
        """Callback when a zone parameter slider is adjusted."""
        zone_name, param_index = user_data
        self.floor_zones[zone_name][param_index] = float(app_data)
        self.update_zone_geometry(zone_name)
        if hasattr(self, '_on_change') and self._on_change:
            self._on_change()

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """Build scene-specific controls."""
        self._on_change = on_change_callback
        dpg.add_text("GSP03S Scene Controls", parent=parent_tag)
        dpg.add_separator(parent=parent_tag)

        with dpg.collapsing_header(label="Floor Zones Configuration", parent=parent_tag, default_open=True):
            for zone_name, props in self.floor_zones.items():
                with dpg.tree_node(label=zone_name):
                    dpg.add_slider_float(label="U", default_value=props[0], min_value=0.0, max_value=1.0, format="%.3f", callback=self._on_zone_param_changed, user_data=(zone_name, 0))
                    dpg.add_slider_float(label="V", default_value=props[1], min_value=0.0, max_value=1.0, format="%.3f", callback=self._on_zone_param_changed, user_data=(zone_name, 1))
                    dpg.add_slider_float(label="Width", default_value=props[2], min_value=0.01, max_value=1.0, format="%.3f", callback=self._on_zone_param_changed, user_data=(zone_name, 2))
                    dpg.add_slider_float(label="Height", default_value=props[3], min_value=0.01, max_value=1.0, format="%.3f", callback=self._on_zone_param_changed, user_data=(zone_name, 3))

    def get_model(self) -> MeshObject:
        """Return the root object group."""
        return self._root_group

    def uv_to_xy(self, u: float, v: float) -> Tuple[float, float]:
        """Convert normalized image UV coordinates [0..1, 0..1] to world [X, Y] in mm."""
        x = (u - 0.5) * self.room_length
        y = (0.5 - v) * self.room_width
        return float(x), float(y)

    def uv_size_to_xy(self, du: float, dv: float) -> Tuple[float, float]:
        """Convert normalized UV dimensions (du, dv) to millimeter dimensions (dx, dy)."""
        return float(du * self.room_length), float(dv * self.room_width)

    def _add_floor_tile(
        self,
        name: str,
        u0: float,
        v0: float,
        du: float,
        dv: float,
        color: Tuple[int, int, int, int],
        thickness: Optional[float] = None
    ) -> None:
        """Add a carpet overlay tile."""
        x0, y0 = self.uv_to_xy(u0 + du / 2.0, v0 + dv / 2.0)
        dx, dy = self.uv_size_to_xy(du, dv)
        tile_height = thickness if thickness is not None else self.carpet_thickness
        tile = BoxModel(
            length=dx,
            width=dy,
            height=tile_height,
            origin_mode="ground",
            color=color,
            user_data={"name": name, "type": "FloorZone"}
        )
        tile.name = name
        tile.position = np.array([x0, y0, self.floor_thickness], dtype=np.float32)
        self._zone_tiles[name] = tile
        self._root_group.add(tile)

    def _build_floors(self) -> None:
        """Construct the stepped base floor slab."""
        # Slab 1: u in [0.0, 1.0], v in [0.0, 0.863]
        x1_l, y1_t = self.uv_to_xy(0.0, 0.0)
        x1_r, y1_b = self.uv_to_xy(1.0, 0.863)
        dx1 = abs(x1_r - x1_l)
        dy1 = abs(y1_t - y1_b)
        cx1 = (x1_l + x1_r) / 2.0
        cy1 = (y1_t + y1_b) / 2.0

        slab_main = BoxModel(
            length=dx1,
            width=dy1,
            height=self.floor_thickness,
            origin_mode="ground",
            color=self.COLOR_FLOOR_BASE,
            user_data={"name": "floor_slab_main"}
        )
        slab_main.name = "floor_slab_main"
        slab_main.position = np.array([cx1, cy1, 0.0], dtype=np.float32)
        self._root_group.add(slab_main)

        # Slab 2 (Bottom-Left extension): u in [0.0, 0.622], v in [0.863, 1.000]
        x2_l, y2_t = self.uv_to_xy(0.0, 0.863)
        x2_r, y2_b = self.uv_to_xy(0.622, 1.000)
        dx2 = abs(x2_r - x2_l)
        dy2 = abs(y2_t - y2_b)
        cx2 = (x2_l + x2_r) / 2.0
        cy2 = (y2_t + y2_b) / 2.0

        slab_ext = BoxModel(
            length=dx2,
            width=dy2,
            height=self.floor_thickness,
            origin_mode="ground",
            color=self.COLOR_FLOOR_BASE,
            user_data={"name": "floor_slab_ext"}
        )
        slab_ext.name = "floor_slab_ext"
        slab_ext.position = np.array([cx2, cy2, 0.0], dtype=np.float32)
        self._root_group.add(slab_ext)

        # ---- Add all configured floor zones dynamically ----
        for zone_name, props in self.floor_zones.items():
            self._add_floor_tile(zone_name, *props)

    def _build_exterior_walls(self) -> None:
        """
        Construct the authentic 6-vertex stepped outer perimeter boundary walls.
        """
        hw = self.ext_wall_height
        th = self.ext_wall_thickness
        z = self.floor_thickness

        x_l, y_t = self.uv_to_xy(0.0, 0.0)
        x_r, y_b = self.uv_to_xy(1.0, 1.0)
        x_s, y_s = self.uv_to_xy(0.622, 0.863)

        # 1. Top wall: along v=0.0, spans full length from left to right
        w_top_len = abs(x_r - x_l)
        wall_top = BoxModel(length=w_top_len, width=th, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                            user_data={"name": "outer_wall_top"})
        wall_top.name = "outer_wall_top"
        wall_top.position = np.array([(x_l + x_r) / 2.0, y_t - th / 2.0, z], dtype=np.float32)
        self._root_group.add(wall_top)

        # 2. Bottom-left wall: along v=1.0, from u=0.0 to u=0.622
        w_bl_len = abs(x_s - x_l)
        wall_bl = BoxModel(length=w_bl_len, width=th, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                           user_data={"name": "outer_wall_bottom_left"})
        wall_bl.name = "outer_wall_bottom_left"
        wall_bl.position = np.array([(x_l + x_s) / 2.0, y_b + th / 2.0, z], dtype=np.float32)
        self._root_group.add(wall_bl)

        # 3. Left wall: along u=0.0, from bottom to top
        w_left_len = abs(y_t - y_b) - 2.0 * th
        wall_left = BoxModel(length=th, width=w_left_len, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                             user_data={"name": "outer_wall_left"})
        wall_left.name = "outer_wall_left"
        wall_left.position = np.array([x_l + th / 2.0, (y_b + y_t) / 2.0, z], dtype=np.float32)
        self._root_group.add(wall_left)

        # 4. Bottom-right step wall: along v=0.863, from u=0.622 to u=1.0
        w_br_len = abs(x_r - x_s)
        wall_br = BoxModel(length=w_br_len, width=th, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                            user_data={"name": "outer_wall_bottom_right"})
        wall_br.name = "outer_wall_bottom_right"
        wall_br.position = np.array([(x_s + x_r) / 2.0, y_s + th / 2.0, z], dtype=np.float32)
        self._root_group.add(wall_br)

        # 5. Right wall: along u=1.0, from step up to top wall
        w_right_len = abs(y_t - y_s) - th
        wall_right = BoxModel(length=th, width=w_right_len, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                              user_data={"name": "outer_wall_right"})
        wall_right.name = "outer_wall_right"
        wall_right.position = np.array([x_r - th / 2.0, (y_s + th + y_t - th) / 2.0, z], dtype=np.float32)
        self._root_group.add(wall_right)

        # 6. Vertical step wall: along u=0.622, from bottom wall up to step wall
        w_step_len = abs(y_s - y_b) - th
        wall_step = BoxModel(length=th, width=w_step_len, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                             user_data={"name": "outer_wall_step"})
        wall_step.name = "outer_wall_step"
        wall_step.position = np.array([x_s - th / 2.0, (y_b + th + y_s) / 2.0, z], dtype=np.float32)
        self._root_group.add(wall_step)
