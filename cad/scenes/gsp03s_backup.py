"""
GSP03S Office Plan Scene Module.
High-fidelity 3D CAD Architectural Floor Plan reconstructed from raw/map_gsp03s.png.
Scaled for standard A4 page 3D printing (280.0 mm x 148.8 mm, aspect ratio 1.88:1).
Accurate outer boundary step polygon, zoned carpet overlays, exact desk pod counts,
door openings, and comprehensive parametric controls.
"""

from __future__ import annotations
import math
from typing import Optional, Callable, Any, List, Tuple, Dict, Union
import numpy as np
import dearpygui.dearpygui as dpg

from utils.scene import BaseScene
from utils.object import MeshObject, ObjectGroup
from utils.primitives import BoxModel, CylinderModel


class GSP03SScene(BaseScene):
    """
    Precision parametric 3D Office Plan for Room GSP03S (280.0 mm x 148.8 mm A4 print size).
    """

    name: str = "GSP03S Office Plan"

    # Precise Architectural Color Palette (RGBA)
    COLOR_FLOOR_BASE = (242, 244, 246, 255)
    COLOR_FLOOR_TEAL = (168, 232, 222, 255)
    COLOR_FLOOR_GOLD = (232, 208, 142, 255)
    COLOR_FLOOR_CORE = (218, 222, 226, 255)
    COLOR_FLOOR_DARK = (130, 140, 150, 255)

    COLOR_WALL_EXT = (80, 110, 145, 255)
    COLOR_WALL_INT = (135, 155, 175, 255)
    COLOR_WALL_GLASS = (185, 215, 235, 220)
    COLOR_DOOR = (215, 220, 225, 255)

    COLOR_DESK = (245, 242, 235, 255)
    COLOR_DESK_LEG = (180, 185, 190, 255)
    COLOR_SCREEN = (65, 170, 155, 255)
    COLOR_CHAIR = (50, 55, 65, 255)
    COLOR_CHAIR_GREEN = (45, 170, 110, 255)

    COLOR_TABLE_WOOD = (175, 125, 80, 255)
    COLOR_TABLE_LIGHT = (225, 220, 210, 255)
    COLOR_SOFA = (140, 155, 175, 255)
    COLOR_SOFA_DARK = (110, 125, 145, 255)
    COLOR_ELEVATOR = (95, 102, 112, 255)
    COLOR_ELEVATOR_DOOR = (185, 190, 200, 255)
    COLOR_STAIRS = (145, 150, 160, 255)
    COLOR_COUNTER = (210, 170, 105, 255)

    def __init__(self):
        super().__init__()
        # Sizing: 280.0 mm x 148.8 mm (Aspect Ratio ~1.88 matching map_gsp03s.png)
        self.room_length: float = 280.0   # X (mm)
        self.room_width: float = 148.8    # Y (mm)
        self.floor_thickness: float = 1.0 # Base slab Z: 0 to 1.0 mm
        self.carpet_thickness: float = 0.4 # Carpet overlay Z: 1.0 to 1.4 mm
        self.ext_wall_height: float = 12.0 # Ext walls Z: 1.0 to 13.0 mm
        self.int_wall_height: float = 9.0  # Partition walls Z: 1.0 to 10.0 mm
        self.ext_wall_thickness: float = 2.0 # 2.0 mm
        self.int_wall_thickness: float = 1.2 # 1.2 mm
        self.desk_height: float = 4.0      # Desks Z: 1.4 to 5.4 mm
        self.desk_length: float = 3.2      # 3.2 mm x 2.2 mm standard desk
        self.desk_width: float = 2.2
        self.screen_height: float = 1.6    # Screens Z: 5.4 to 7.0 mm
        self.chair_height: float = 2.5     # Chairs Z: 1.4 to 3.9 mm

        # Section Visibility Toggles
        self.show_floor: bool = True
        self.show_zone_accents: bool = True
        self.show_ext_walls: bool = True
        self.show_int_walls: bool = True

        # Area Toggles
        self.show_west_top_desks: bool = True
        self.show_west_bot_desks: bool = True
        self.show_west_meeting_rooms: bool = True
        self.show_center_meeting_rooms: bool = True

        self.show_central_core: bool = True
        self.show_elevators: bool = True
        self.show_stairwells: bool = True
        self.show_restrooms: bool = True
        self.show_boardroom: bool = True

        self.show_canteen: bool = True
        self.show_canteen_counter: bool = True
        self.show_canteen_tables: bool = True
        self.show_canteen_sofas: bool = True
        self.show_south_huddle_rooms: bool = True

        self.show_north_lounge: bool = True
        self.show_north_kitchenette: bool = True
        self.show_north_meeting_rooms: bool = True

        self.show_east_top_desks: bool = True
        self.show_east_bot_desks: bool = True
        self.show_east_team_rooms: bool = True

        self.show_chairs: bool = True
        self.show_screens: bool = True

        # Master Container Group
        self.group: ObjectGroup = ObjectGroup(name="GSP03S_Office_Layout")
        self._on_change: Optional[Callable[[], None]] = None
        self._build_geometry()

    def get_model(self) -> MeshObject:
        """Return the master office group model."""
        return self.group

    def uv_to_xy(self, u: float, v: float) -> Tuple[float, float]:
        """Convert normalized image UV coordinates [0..1, 0..1] to world [X, Y] in mm."""
        x = (u - 0.5) * self.room_length
        y = (0.5 - v) * self.room_width
        return float(x), float(y)

    def uv_size_to_xy(self, du: float, dv: float) -> Tuple[float, float]:
        """Convert normalized UV dimensions (du, dv) to millimeter dimensions (dx, dy)."""
        return float(du * self.room_length), float(dv * self.room_width)

    # ---------------- Master Geometry Construction ----------------

    def _build_geometry(self) -> None:
        """Rebuild all architectural layers and furniture in Room GSP03S."""
        self.group.clear()

        # 1. Base Floor Slab & Color Carpet Zones
        if self.show_floor:
            self._build_floors()

        # 2. Outer Stepped Boundary Walls
        if self.show_ext_walls:
            self._build_exterior_walls()

        # 3. West Wing (Top Desks, Bottom Desks, Far-West Rooms, Mid-West Rooms)
        self._build_west_wing()

        # 4. Central Service Core (Boardroom, Restrooms, Elevators, Stairwells)
        self._build_central_core()

        # 5. North Breakout & Kitchenette Lounge
        self._build_north_lounge()

        # 6. South Canteen & South-West Suite
        self._build_canteen_and_south_suite()

        # 7. East Wing (Top Desks, Bottom Desks, Collaboration Rooms)
        self._build_east_wing()

        self.status_message = f"GSP03S Layout: {self.group.face_count} faces across {len(self.group.children)} objects"

    # ---------------- 1. Floors & Carpet Accent Zones ----------------

    def _build_floors(self) -> None:
        """Construct the 6-vertex stepped base floor slab and colored zoning carpets."""
        # The floor slab follows the 6-vertex stepped polygon:
        # (0, 0) -> (1, 0) -> (1, 0.863) -> (0.622, 0.863) -> (0.622, 1.0) -> (0, 1.0) -> (0, 0)
        # Decomposed into 2 seamless non-overlapping boxes:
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
            user_data={"name": "floor_slab_main", "check_overlap": False, "category": "floor_base"}
        )
        slab_main.position = np.array([cx1, cy1, 0.0], dtype=np.float32)
        self.group.add(slab_main)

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
            user_data={"name": "floor_slab_ext", "check_overlap": False, "category": "floor_base"}
        )
        slab_ext.position = np.array([cx2, cy2, 0.0], dtype=np.float32)
        self.group.add(slab_ext)

        if not self.show_zone_accents:
            return

        # ---- Work Area Markings (Teal Carpet Color Zones: Z 1.0 to 1.4 mm) ----
        # Zone 1 (Top-Left): u from 0.005 to 0.330, v from 0.012 to 0.460
        self._add_floor_tile(0.005, 0.012, 0.325, 0.448, self.COLOR_FLOOR_TEAL)
        # Zone 2 (Bottom-Left): u from 0.090 to 0.235, v from 0.465 to 0.990
        self._add_floor_tile(0.090, 0.465, 0.145, 0.525, self.COLOR_FLOOR_TEAL)
        # Zone 3 (Top-Right): u from 0.675 to 0.995, v from 0.012 to 0.355
        self._add_floor_tile(0.675, 0.012, 0.320, 0.343, self.COLOR_FLOOR_TEAL)
        # Zone 4 (Bottom-Right): u from 0.835 to 0.995, v from 0.355 to 0.855
        self._add_floor_tile(0.835, 0.355, 0.160, 0.500, self.COLOR_FLOOR_TEAL)

        # ---- 2 Dining Areas (Orange Font: Dark Yellow / Gold Carpet Zones) ----
        # Dining Area 1 (South Canteen): u in [0.402, 0.617], v in [0.725, 0.995]
        self._add_floor_tile(0.402, 0.725, 0.215, 0.270, self.COLOR_FLOOR_GOLD)
        # Dining Area 2 (North Dining / Kitchenette Lounge): u in [0.385, 0.615], v in [0.040, 0.250] (leaves top hallway clear)
        self._add_floor_tile(0.385, 0.040, 0.230, 0.210, self.COLOR_FLOOR_GOLD)

        # ---- Office Room Area (Light Grey Zones: 29 Meeting Rooms) ----
        # Far-West conference & seminar rooms (Rooms 1, 2, 3: u in [0.002, 0.088], v in [0.465, 0.995])
        self._add_floor_tile(0.002, 0.465, 0.086, 0.530, self.COLOR_FLOOR_CORE)
        # Mid-West meeting rooms & copy room (Rooms 4, 5, 6: u in [0.235, 0.285], v in [0.465, 0.730])
        self._add_floor_tile(0.235, 0.465, 0.050, 0.265, self.COLOR_FLOOR_CORE)
        # South-West meeting suite & collaborative lounge (Rooms 7-11: u in [0.240, 0.405], v in [0.755, 0.955], leaves bottom hallway clear)
        self._add_floor_tile(0.240, 0.755, 0.165, 0.200, self.COLOR_FLOOR_CORE)
        # Center-West meeting rooms (Rooms 12, 13: u in [0.300, 0.390], v in [0.565, 0.705])
        self._add_floor_tile(0.300, 0.565, 0.090, 0.140, self.COLOR_FLOOR_CORE)
        # North-West breakout meeting rooms (Rooms 14, 15: u in [0.335, 0.385], v in [0.040, 0.240], leaves top hallway clear)
        self._add_floor_tile(0.335, 0.040, 0.050, 0.200, self.COLOR_FLOOR_CORE)
        # North-East breakout meeting suite (Room 17: u in [0.615, 0.675], v in [0.040, 0.240], leaves top hallway clear)
        self._add_floor_tile(0.615, 0.040, 0.060, 0.200, self.COLOR_FLOOR_CORE)
        # Central core boardroom (Room 16: u in [0.335, 0.440], v in [0.330, 0.420])
        self._add_floor_tile(0.335, 0.330, 0.105, 0.090, self.COLOR_FLOOR_CORE)
        # Center-North focus rooms (Rooms 18, 19, 20: u in [0.525, 0.675], v in [0.330, 0.420])
        self._add_floor_tile(0.525, 0.330, 0.150, 0.090, self.COLOR_FLOOR_CORE)
        # East collaboration suite - West block (Rooms 21, 22, 23: u in [0.620, 0.700], v in [0.640, 0.810], leaves toilet corridor clear)
        self._add_floor_tile(0.620, 0.640, 0.080, 0.170, self.COLOR_FLOOR_CORE)
        # East collaboration suite - East block (Rooms 24-29: u in [0.720, 0.820], v in [0.570, 0.810])
        self._add_floor_tile(0.720, 0.570, 0.100, 0.240, self.COLOR_FLOOR_CORE)

        # ---- Dark Grey Service & Technical Core Areas (6 Technical Rooms & 5 Toilets) ----
        # Central restrooms (Pink 1 & Pink 2 + Green 5): u in [0.335, 0.470], v in [0.420, 0.560]
        self._add_floor_tile(0.335, 0.420, 0.135, 0.140, self.COLOR_FLOOR_DARK)
        # Green 3 & 4 (East Flank Technical Rooms next to Boardroom 16): u in [0.440, 0.470], v in [0.330, 0.420]
        self._add_floor_tile(0.440, 0.330, 0.030, 0.090, self.COLOR_FLOOR_DARK)
        # Central elevator core (Top bank Blue 1-5, Bottom bank Blue 6-8 + Green 2 corridor)
        self._add_floor_tile(0.490, 0.420, 0.195, 0.260, self.COLOR_FLOOR_DARK)
        # Small Toilets Pink 3, 4, 5 (accessible directly from corridor): u in [0.620, 0.700], v in [0.565, 0.605]
        self._add_floor_tile(0.620, 0.565, 0.080, 0.040, self.COLOR_FLOOR_DARK)
        # Green 1 (East Wing Large Technical Room): u in [0.710, 0.825], v in [0.410, 0.530]
        self._add_floor_tile(0.710, 0.410, 0.115, 0.120, self.COLOR_FLOOR_DARK)
        # Staircases (Brown 1 & Brown 2)
        self._add_floor_tile(0.405, 0.570, 0.065, 0.075, self.COLOR_FLOOR_DARK)
        self._add_floor_tile(0.570, 0.565, 0.050, 0.145, self.COLOR_FLOOR_DARK)

    def _add_floor_tile(self, u0: float, v0: float, du: float, dv: float, color: Tuple[int, int, int, int]) -> None:
        """Add a carpet overlay tile at Z: 1.0 to 1.4 mm."""
        x0, y0 = self.uv_to_xy(u0 + du / 2.0, v0 + dv / 2.0)
        dx, dy = self.uv_size_to_xy(du, dv)
        tile = BoxModel(
            length=dx,
            width=dy,
            height=self.carpet_thickness,
            origin_mode="ground",
            color=color,
            user_data={"name": f"floor_tile_u{int(u0*1000)}_v{int(v0*1000)}", "check_overlap": False, "category": "floor_marking"}
        )
        tile.position = np.array([x0, y0, self.floor_thickness], dtype=np.float32)
        self.group.add(tile)

    # ---------------- 2. Outer Perimeter Boundary Walls ----------------

    def _build_exterior_walls(self) -> None:
        """
        Construct the authentic 6-vertex stepped outer perimeter boundary walls:
        1. Top wall: from u=0.0 to u=1.0 at v=0.0
        2. Right wall: from v=0.0 to v=0.863 at u=1.0
        3. Bottom-right step wall: from u=1.0 to u=0.622 at v=0.863
        4. Vertical step wall: from v=0.863 to v=1.000 at u=0.622
        5. Bottom-left wall: from u=0.622 to u=0.0 at v=1.000
        6. Left wall: from v=1.000 to v=0.0 at u=0.0
        Height = 12.0 mm, thickness = 2.0 mm (Z: 1.0 to 13.0 mm).
        """
        hw = self.ext_wall_height
        th = self.ext_wall_thickness
        z = self.floor_thickness

        x_l, y_t = self.uv_to_xy(0.0, 0.0)      # (-140.0, 74.4)
        x_r, y_b = self.uv_to_xy(1.0, 1.0)      # (140.0, -74.4)
        x_s, y_s = self.uv_to_xy(0.622, 0.863)  # (34.16, -54.0144)

        # 1. Top wall: along v=0.0, spans full length from left to right
        w_top_len = abs(x_r - x_l)
        wall_top = BoxModel(length=w_top_len, width=th, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                            user_data={"name": "outer_wall_top", "check_overlap": False, "category": "outer_wall"})
        wall_top.position = np.array([(x_l + x_r) / 2.0, y_t - th / 2.0, z], dtype=np.float32)
        self.group.add(wall_top)

        # 2. Bottom-left wall: along v=1.0, from u=0.0 to u=0.622
        w_bl_len = abs(x_s - x_l)
        wall_bl = BoxModel(length=w_bl_len, width=th, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                           user_data={"name": "outer_wall_bottom_left", "check_overlap": False, "category": "outer_wall"})
        wall_bl.position = np.array([(x_l + x_s) / 2.0, y_b + th / 2.0, z], dtype=np.float32)
        self.group.add(wall_bl)

        # 3. Left wall: along u=0.0, from bottom to top
        w_left_len = abs(y_t - y_b) - 2.0 * th
        wall_left = BoxModel(length=th, width=w_left_len, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                             user_data={"name": "outer_wall_left", "check_overlap": False, "category": "outer_wall"})
        wall_left.position = np.array([x_l + th / 2.0, (y_b + y_t) / 2.0, z], dtype=np.float32)
        self.group.add(wall_left)

        # 4. Bottom-right step wall: along v=0.863, from u=0.622 to u=1.0
        w_br_len = abs(x_r - x_s)
        wall_br = BoxModel(length=w_br_len, width=th, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                            user_data={"name": "outer_wall_bottom_right", "check_overlap": False, "category": "outer_wall"})
        wall_br.position = np.array([(x_s + x_r) / 2.0, y_s + th / 2.0, z], dtype=np.float32)
        self.group.add(wall_br)

        # 5. Right wall: along u=1.0, from step up to top wall
        w_right_len = abs(y_t - y_s) - th
        wall_right = BoxModel(length=th, width=w_right_len, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                              user_data={"name": "outer_wall_right", "check_overlap": False, "category": "outer_wall"})
        wall_right.position = np.array([x_r - th / 2.0, (y_s + th + y_t - th) / 2.0, z], dtype=np.float32)
        self.group.add(wall_right)

        # 6. Vertical step wall: along u=0.622, from bottom wall up to step wall
        w_step_len = abs(y_s - y_b) - th
        wall_step = BoxModel(length=th, width=w_step_len, height=hw, origin_mode="ground", color=self.COLOR_WALL_EXT,
                             user_data={"name": "outer_wall_step", "check_overlap": False, "category": "outer_wall"})
        wall_step.position = np.array([x_s - th / 2.0, (y_b + th + y_s) / 2.0, z], dtype=np.float32)
        self.group.add(wall_step)

    # ---------------- 3. West Wing ----------------

    def _build_west_wing(self) -> None:
        """
        Construct West Wing:
        - Top Desks (3 horizontal banks):
            Bank 1 (top): 6 blocks of 2x3 + 1 block of 1x3 = 39 desks
            Bank 2 (mid): 6 blocks of 2x3 + 1 block of 1x3 = 39 desks
            Bank 3 (bot): 5 blocks of 2x3 + 1 block of 1x3 = 33 desks
            Desks oriented vertically (longer in Y), center partition along Y, workers East/West.
        - Bottom Desks (2 vertical columns of pods):
            2 cols x 4 blocks of 3x2 desks = 48 desks.
            Desks oriented horizontally (longer in X), center partition along X, workers North/South.
        - Far-West Conference Rooms (3 rooms along left wall with doors on East walls).
        - Mid-West Meeting Rooms & Copy Room (doors on West walls).
        """
        # 1. Top-Left Desks (3 horizontal banks = 120 desks)
        if self.show_west_top_desks:
            tl_pods_u = [0.035, 0.077, 0.119, 0.161, 0.203, 0.246, 0.288]
            # Bank 1 (v ~ 0.088): Exactly 7 pods of 2x3 = 42 desks
            for u in tl_pods_u:
                self._add_vert_desk_pod(u, 0.088, num_cols=2, num_rows=3)

            # Bank 2 (v ~ 0.225): Exactly 7 pods of 2x3 = 42 desks
            for u in tl_pods_u:
                self._add_vert_desk_pod(u, 0.225, num_cols=2, num_rows=3)

            # Bank 3 (v ~ 0.362): Exactly 6 pods of 2x3 = 36 desks
            for u in tl_pods_u[:-1]:
                self._add_vert_desk_pod(u, 0.362, num_cols=2, num_rows=3)

        # 2. Bottom-Left Desks (2 vertical columns of 6 pods = 72 desks)
        if self.show_west_bot_desks:
            # 2 columns x 6 blocks of 3x2 desks = 12 blocks of 6 = 72 desks (u ~ 0.128 and u ~ 0.178)
            b_row_vs = [0.528, 0.608, 0.688, 0.768, 0.848, 0.928]
            for r_idx, v in enumerate(b_row_vs):
                green = (r_idx >= 3) # Bottom 3 rows have green chairs as in map
                for u in [0.128, 0.178]:
                    self._add_horiz_desk_pod(u, v, num_cols=3, num_rows=2, green_chairs=green)

        # 3. Far-West Conference & Seminar Rooms (Rooms 1, 2, 3: u in [0.0, 0.088], v in [0.465, 1.000])
        if self.show_west_meeting_rooms and self.show_int_walls:
            # North boundary wall of Far-West suite
            self._add_wall_x(0.0, 0.088, 0.465)
            # Internal divider 1 (between Lounge Room 1 and Mid Conf Room 2)
            self._add_wall_x(0.0, 0.088, 0.620)
            # Internal divider 2 (between Mid Conf Room 2 and Seminar Room 3)
            self._add_wall_x(0.0, 0.088, 0.800)
            # East interior wall with door openings at corners matching map
            self._add_wall_y(0.088, 0.465, 0.620, doors=[(0.485, 2.0)]) # Room 1 door
            self._add_wall_y(0.088, 0.620, 0.800, doors=[(0.780, 2.0)]) # Room 2 door
            self._add_wall_y(0.088, 0.800, 1.000, doors=[(0.960, 2.0)]) # Room 3 door

            # Furniture in Far-West rooms
            # Room 1: Lounge sofa & armchairs
            self._add_lounge_sofa(0.044, 0.540, du=0.050, dv=0.045)

            # Room 2: Large Executive Conference Table
            x2, y2 = self.uv_to_xy(0.044, 0.710)
            self._add_conference_table(x2, y2, length=12.0, width=5.0, num_chairs=12)

            # Room 3: Seminar / training U-table
            x3, y3 = self.uv_to_xy(0.044, 0.890)
            self._add_conference_table(x3, y3, length=12.0, width=5.0, num_chairs=12)

        # 4. Mid-West Meeting Rooms & Copy Room (Rooms 4, 5, 6: u in [0.235, 0.285], v in [0.480, 0.725])
        if self.show_center_meeting_rooms and self.show_int_walls:
            # North wall with door opening for Room 4 (EXIT corridor access)
            self._add_wall_x(0.235, 0.285, 0.480, doors=[(0.260, 2.0)])
            # Dividing walls
            self._add_wall_x(0.235, 0.285, 0.565)
            self._add_wall_x(0.235, 0.285, 0.645)
            # South wall
            self._add_wall_x(0.235, 0.285, 0.725)
            # West separation wall facing desks (solid, no doors)
            self._add_wall_y(0.235, 0.480, 0.725)
            # East corridor wall with doors for Room 5 and Room 6
            self._add_wall_y(0.285, 0.480, 0.565)
            self._add_wall_y(0.285, 0.565, 0.645, doors=[(0.605, 2.0)]) # Room 5 door into corridor
            self._add_wall_y(0.285, 0.645, 0.725, doors=[(0.685, 2.0)]) # Room 6 door into corridor

            # Furniture
            # Room 4: Conference table
            x_m1, y_m1 = self.uv_to_xy(0.260, 0.522)
            self._add_conference_table(x_m1, y_m1, length=5.5, width=3.4, num_chairs=6)
            # Room 5: Round meeting table
            x_m2, y_m2 = self.uv_to_xy(0.260, 0.605)
            self._add_round_meeting_table(x_m2, y_m2, radius=1.8, num_chairs=4)
            # Room 6: Copy machines & counters
            x_c, y_c = self.uv_to_xy(0.260, 0.685)
            z = self.floor_thickness + self.carpet_thickness
            copier = BoxModel(length=3.8, width=2.6, height=3.2, origin_mode="ground", color=(200, 205, 210, 255),
                              user_data={"name": "copier_printer", "check_overlap": True, "category": "equipment"})
            copier.position = np.array([x_c, y_c, z], dtype=np.float32)
            self.group.add(copier)

        # 5. Center-West Meeting Rooms (Rooms 12 & 13: u in [0.300, 0.390], v in [0.565, 0.705])
        if self.show_center_meeting_rooms and self.show_int_walls:
            # North wall
            self._add_wall_x(0.300, 0.390, 0.565)
            # Dividing wall between Room 13 (top) and Room 12 (bottom)
            self._add_wall_x(0.300, 0.390, 0.635)
            # South wall (facing corridor to Canteen)
            self._add_wall_x(0.300, 0.390, 0.705)
            # West wall with door openings
            self._add_wall_y(0.300, 0.565, 0.635, doors=[(0.600, 2.0)]) # Room 13 door
            self._add_wall_y(0.300, 0.635, 0.705, doors=[(0.670, 2.0)]) # Room 12 door
            # East wall
            self._add_wall_y(0.390, 0.565, 0.705)

            # Furniture in Room 12 & 13
            x_r13, y_r13 = self.uv_to_xy(0.345, 0.600)
            self._add_conference_table(x_r13, y_r13, length=6.5, width=3.8, num_chairs=6)

            x_r12, y_r12 = self.uv_to_xy(0.345, 0.670)
            self._add_conference_table(x_r12, y_r12, length=6.5, width=3.8, num_chairs=6)

            # West Corridor Partition Wall (Black line: separates West desks from Core and extends south to Room 13)
            self._add_wall_y(0.315, 0.330, 0.535, doors=[(0.340, 2.0), (0.485, 2.0)])

    def _build_central_core(self) -> None:
        """
        Construct Central Service Core:
        - Boardroom (u in [0.340, 0.460], v in [0.270, 0.420]) with double door on North wall.
        - Restrooms (u in [0.340, 0.490], v in [0.420, 0.560]) with corridor entrance openings.
        - Elevators: 5 shafts top, 3 shafts bottom.
        - Stairwells: 2 enclosed stairwells with stepped treads.
        - East accessible restrooms (u in [0.675, 0.718], v in [0.440, 0.560]).
        """
        z_carpet = self.floor_thickness + self.carpet_thickness

        # 1. Central Core Boardroom (Room 16: u in [0.335, 0.440], v in [0.330, 0.420])
        if self.show_boardroom and self.show_int_walls:
            # North wall with double door opening (gap = 3.5 mm)
            self._add_wall_x(0.335, 0.440, 0.330, doors=[(0.388, 3.5)])
            # South wall (shared with restrooms)
            self._add_wall_x(0.335, 0.440, 0.420)
            # West wall
            self._add_wall_y(0.335, 0.330, 0.420)
            # East wall
            self._add_wall_y(0.440, 0.330, 0.420)

            # Executive Boardroom Table & Chairs
            bx, by = self.uv_to_xy(0.388, 0.375)
            self._add_conference_table(bx, by, length=15.0, width=5.5, num_chairs=12)

        # 2. Technical Rooms Green 3 & Green 4 (u in [0.440, 0.470], v in [0.330, 0.420])
        if self.show_int_walls:
            # North wall
            self._add_wall_x(0.440, 0.470, 0.330)
            # Horizontal divider between Green 4 (top) and Green 3 (bottom)
            self._add_wall_x(0.440, 0.470, 0.375)
            # South wall
            self._add_wall_x(0.440, 0.470, 0.420)
            # East wall with service doors
            self._add_wall_y(0.470, 0.330, 0.420, doors=[(0.352, 1.8), (0.398, 1.8)])

        # 3. North Turnstile Area (Violet 2: u in [0.470, 0.525], v in [0.330, 0.420])
        if self.show_int_walls:
            # North Corridor Enclosure Wall (Black line: connects Green 4 to Room 18 with EXIT door)
            self._add_wall_x(0.470, 0.525, 0.330, doors=[(0.497, 2.0)])

        tx2, ty2 = self.uv_to_xy(0.497, 0.375)
        turnstile2 = BoxModel(length=1.2, width=6.5, height=2.6, origin_mode="ground", color=(170, 160, 190, 255),
                              user_data={"name": "turnstile_north_2", "check_overlap": True, "category": "turnstile"})
        turnstile2.position = np.array([tx2, ty2, z_carpet], dtype=np.float32)
        self.group.add(turnstile2)

        # 4. Center-North Focus Rooms (Rooms 18, 19, 20: u in [0.525, 0.675], v in [0.330, 0.420])
        if self.show_int_walls:
            # North wall
            self._add_wall_x(0.525, 0.675, 0.330)
            # South wall with doors
            self._add_wall_x(0.525, 0.675, 0.420, doors=[(0.545, 1.8), (0.600, 2.0), (0.655, 1.8)])
            # West wall
            self._add_wall_y(0.525, 0.330, 0.420)
            # East wall
            self._add_wall_y(0.675, 0.330, 0.420)
            # Dividers between Room 18, 19, 20
            self._add_wall_y(0.565, 0.330, 0.420)
            self._add_wall_y(0.635, 0.330, 0.420)

            # Furniture
            # Room 18: Focus round table
            r18x, r18y = self.uv_to_xy(0.545, 0.375)
            self._add_round_meeting_table(r18x, r18y, radius=1.4, num_chairs=2)
            # Room 19: Conference table
            r19x, r19y = self.uv_to_xy(0.600, 0.375)
            self._add_conference_table(r19x, r19y, length=5.5, width=3.2, num_chairs=4)
            # Room 20: Focus round table
            r20x, r20y = self.uv_to_xy(0.655, 0.375)
            self._add_round_meeting_table(r20x, r20y, radius=1.4, num_chairs=2)

        # 5. Central Restrooms (Pink 1 Men, Pink 2 Women, Green 5 Alcove: u in [0.335, 0.470], v in [0.420, 0.530])
        if self.show_restrooms and self.show_int_walls:
            # North wall (shared with Boardroom & Green 3/4)
            self._add_wall_x(0.335, 0.470, 0.420)
            # South wall wings
            self._add_wall_x(0.335, 0.390, 0.530)
            self._add_wall_x(0.415, 0.470, 0.530)
            # West wall
            self._add_wall_y(0.335, 0.420, 0.530)
            # East wall
            self._add_wall_y(0.470, 0.420, 0.530)
            # Divider between Men and Women
            self._add_wall_y(0.402, 0.420, 0.490)
            # Recessed entrance alcove (Green 5)
            self._add_wall_y(0.390, 0.490, 0.530, doors=[(0.510, 1.8)]) # Men entrance
            self._add_wall_y(0.415, 0.490, 0.530, doors=[(0.510, 1.8)]) # Women entrance
            self._add_wall_x(0.390, 0.415, 0.490)

            # Restroom partition stalls / fixtures
            rx1, ry1 = self.uv_to_xy(0.368, 0.465)
            stall1 = BoxModel(length=4.5, width=2.2, height=3.8, origin_mode="ground", color=(180, 185, 195, 255),
                              user_data={"name": "restroom_stall_men", "check_overlap": True, "category": "plumbing"})
            stall1.position = np.array([rx1, ry1, z_carpet], dtype=np.float32)
            self.group.add(stall1)

            rx2, ry2 = self.uv_to_xy(0.442, 0.465)
            stall2 = BoxModel(length=4.5, width=2.2, height=3.8, origin_mode="ground", color=(180, 185, 195, 255),
                              user_data={"name": "restroom_stall_women", "check_overlap": True, "category": "plumbing"})
            stall2.position = np.array([rx2, ry2, z_carpet], dtype=np.float32)
            self.group.add(stall2)

        # 6. Technical Room Green 6, Staircase 1 (Brown 1), and Turnstile 1 (Violet 1)
        if self.show_int_walls:
            # Green 6 (Small technical room: u in [0.390, 0.405], v in [0.565, 0.645])
            self._add_wall_x(0.390, 0.405, 0.565)
            self._add_wall_x(0.390, 0.405, 0.645)
            self._add_wall_y(0.405, 0.565, 0.645)

            # Staircase 1 (Brown 1: u in [0.405, 0.470], v in [0.570, 0.640])
            s1_x, s1_y = self.uv_to_xy(0.437, 0.605)
            s1_dx, s1_dy = self.uv_size_to_xy(0.065, 0.070)
            stair1 = BoxModel(length=s1_dx, width=s1_dy, height=self.ext_wall_height, origin_mode="ground", color=self.COLOR_STAIRS,
                              user_data={"name": "staircase_1_brown_1", "check_overlap": True, "category": "stairwell"})
            stair1.position = np.array([s1_x, s1_y, self.floor_thickness], dtype=np.float32)
            self.group.add(stair1)

            # Turnstile 1 (Violet 1: u in [0.405, 0.460], v in [0.645, 0.725])
            # North wall with EXIT door
            self._add_wall_x(0.405, 0.460, 0.645, doors=[(0.432, 2.0)])
            # West wall
            self._add_wall_y(0.405, 0.645, 0.725)
            # East wall
            self._add_wall_y(0.460, 0.645, 0.725)

            # Canteen North Boundary Wall (Black line: separating Canteen from central thoroughfare)
            self._add_wall_x(0.405, 0.615, 0.725, doors=[(0.432, 2.0), (0.535, 4.0)])

            tx1, ty1 = self.uv_to_xy(0.432, 0.685)
            turnstile1 = BoxModel(length=1.2, width=6.0, height=2.6, origin_mode="ground", color=(170, 160, 190, 255),
                                  user_data={"name": "turnstile_south_1", "check_overlap": True, "category": "turnstile"})
            turnstile1.position = np.array([tx1, ty1, z_carpet], dtype=np.float32)
            self.group.add(turnstile1)

        # 7. Elevators (Blue 1 to 8: Bank of 5 Top + Bank of 3 Bottom)
        if self.show_elevators:
            z_fl = self.floor_thickness
            hw = self.ext_wall_height
            # Top Bank: 5 elevator shafts (Blue 1 to 5: u from 0.505 to 0.655, v ~ 0.465)
            for i in range(5):
                u_el = 0.510 + i * 0.035
                ex, ey = self.uv_to_xy(u_el, 0.465)
                dx, dy = self.uv_size_to_xy(0.030, 0.060)
                el_group = ObjectGroup(name=f"elevator_top_{i+1}")
                el_group.user_data = {"name": el_group.name, "check_overlap": True, "category": "elevator"}
                # Outer shaft
                shaft = BoxModel(length=dx, width=dy, height=hw, origin_mode="ground", color=self.COLOR_ELEVATOR,
                                 user_data={"name": f"elevator_shaft_top_{i+1}", "check_overlap": False, "category": "elevator"})
                shaft.position = np.array([ex, ey, z_fl], dtype=np.float32)
                el_group.add(shaft)
                # Recessed Door facing South
                door = BoxModel(length=dx * 0.5, width=0.4, height=hw * 0.7, origin_mode="ground", color=self.COLOR_ELEVATOR_DOOR,
                                 user_data={"name": f"elevator_door_top_{i+1}", "check_overlap": False, "category": "elevator"})
                door.position = np.array([ex, ey - dy / 2.0 + 0.2, z_fl], dtype=np.float32)
                el_group.add(door)
                self.group.add(el_group)

            # Technical Room Green 2 (Corridor / room above bottom elevators: u in [0.490, 0.570], v in [0.565, 0.610])
            self._add_wall_x(0.490, 0.570, 0.565)
            self._add_wall_x(0.490, 0.570, 0.610)
            self._add_wall_y(0.490, 0.565, 0.610)
            self._add_wall_y(0.570, 0.565, 0.610)

            # Bottom Bank: 3 elevator shafts (Blue 6, 7, 8: u from 0.496 to 0.544, v ~ 0.635)
            for i in range(3):
                u_el = 0.496 + i * 0.024
                ex, ey = self.uv_to_xy(u_el, 0.635)
                dx, dy = self.uv_size_to_xy(0.022, 0.055)
                el_group = ObjectGroup(name=f"elevator_bot_{i+6}")
                el_group.user_data = {"name": el_group.name, "check_overlap": True, "category": "elevator"}
                shaft = BoxModel(length=dx, width=dy, height=hw, origin_mode="ground", color=self.COLOR_ELEVATOR,
                                 user_data={"name": f"elevator_shaft_bot_{i+6}", "check_overlap": False, "category": "elevator"})
                shaft.position = np.array([ex, ey, z_fl], dtype=np.float32)
                el_group.add(shaft)
                # Recessed Door facing North
                door = BoxModel(length=dx * 0.5, width=0.4, height=hw * 0.7, origin_mode="ground", color=self.COLOR_ELEVATOR_DOOR,
                                 user_data={"name": f"elevator_door_bot_{i+6}", "check_overlap": False, "category": "elevator"})
                door.position = np.array([ex, ey + dy / 2.0 - 0.2, z_fl], dtype=np.float32)
                el_group.add(door)
                self.group.add(el_group)

            # Staircase 2 (Brown 2: u in [0.570, 0.620], v in [0.565, 0.710])
            s2_x, s2_y = self.uv_to_xy(0.595, 0.637)
            s2_dx, s2_dy = self.uv_size_to_xy(0.050, 0.145)
            stair2 = BoxModel(length=s2_dx, width=s2_dy, height=hw, origin_mode="ground", color=self.COLOR_STAIRS,
                              user_data={"name": "staircase_2_brown_2", "check_overlap": True, "category": "stairwell"})
            stair2.position = np.array([s2_x, s2_y, z_fl], dtype=np.float32)
            self.group.add(stair2)

    # ---------------- 5. North Breakout & Kitchenette Lounge ----------------

    def _build_north_lounge(self) -> None:
        """
        Construct North Breakout Area:
        - West breakout meeting rooms (u in [0.335, 0.405], v in [0.012, 0.240])
        - East breakout meeting rooms (u in [0.615, 0.675], v in [0.012, 0.240])
        - Central Lounge & Kitchenette (Island counter, bistro tables, high tables, banquette sofa).
        """
        z_carpet = self.floor_thickness + self.carpet_thickness

        # 1. North-West Breakout Meeting Rooms (2 stacked rooms: u in [0.335, 0.385], v in [0.040, 0.240])
        if self.show_north_meeting_rooms and self.show_int_walls:
            # North wall (leaves top perimeter hallway clear along v in [0.000, 0.040])
            self._add_wall_x(0.335, 0.385, 0.040)
            # Internal divider between Room 14 & Room 15 (solid partition)
            self._add_wall_x(0.335, 0.385, 0.140)
            # South wall
            self._add_wall_x(0.335, 0.385, 0.240)
            # West wall
            self._add_wall_y(0.335, 0.040, 0.240)
            # East wall with corridor doors for each room into dining area
            self._add_wall_y(0.385, 0.040, 0.240, doors=[(0.090, 2.0), (0.190, 2.0)])

            # Furniture
            x1, y1 = self.uv_to_xy(0.360, 0.090)
            self._add_conference_table(x1, y1, length=6.0, width=3.4, num_chairs=6)
            x2, y2 = self.uv_to_xy(0.360, 0.190)
            self._add_conference_table(x2, y2, length=6.0, width=3.4, num_chairs=6)

        # 2. North-East Breakout Meeting Rooms (u in [0.615, 0.675], v in [0.040, 0.240])
        if self.show_north_meeting_rooms and self.show_int_walls:
            # North wall (leaves top perimeter hallway clear along v in [0.000, 0.040])
            self._add_wall_x(0.615, 0.675, 0.040)
            # Internal divider
            self._add_wall_x(0.615, 0.675, 0.140)
            # South wall
            self._add_wall_x(0.615, 0.675, 0.240)
            # West wall with corridor doors for each room
            self._add_wall_y(0.615, 0.040, 0.240, doors=[(0.090, 2.0), (0.190, 2.0)])
            # East wall
            self._add_wall_y(0.675, 0.040, 0.240)

            # Furniture
            x3, y3 = self.uv_to_xy(0.645, 0.090)
            self._add_conference_table(x3, y3, length=6.0, width=3.4, num_chairs=6)
            x4, y4 = self.uv_to_xy(0.645, 0.190)
            self._add_lounge_sofa(0.645, 0.190, du=0.035, dv=0.035)

        # 3. Kitchenette Serving Island & High Standing Tables
        if self.show_north_kitchenette:
            # Kitchenette Island counter
            ix, iy = self.uv_to_xy(0.500, 0.110)
            idx, idy = self.uv_size_to_xy(0.060, 0.035)
            island = BoxModel(length=idx, width=idy, height=4.0, origin_mode="ground", color=(215, 220, 225, 255),
                              user_data={"name": "kitchenette_island", "check_overlap": True, "category": "counter"})
            island.position = np.array([ix, iy, z_carpet], dtype=np.float32)
            self.group.add(island)

            # High Standing Tables
            for v_tab in [0.080, 0.180]:
                tx, ty = self.uv_to_xy(0.435, v_tab)
                t_high = BoxModel(length=2.6, width=6.5, height=4.2, origin_mode="ground", color=self.COLOR_TABLE_WOOD,
                                  user_data={"name": f"high_table_v{int(v_tab*1000)}", "check_overlap": True, "category": "table"})
                t_high.position = np.array([tx, ty, z_carpet], dtype=np.float32)
                self.group.add(t_high)

            # Circular Cafe Bistro Tables
            for u_c in [0.475, 0.500, 0.525]:
                cx, cy = self.uv_to_xy(u_c, 0.055)
                self._add_round_meeting_table(cx, cy, radius=1.8, num_chairs=4)

            # Long banquette sofa bench along corridor
            bx, by = self.uv_to_xy(0.500, 0.220)
            bdx, bdy = self.uv_size_to_xy(0.075, 0.016)
            bench = BoxModel(length=bdx, width=bdy, height=2.8, origin_mode="ground", color=self.COLOR_SOFA,
                             user_data={"name": "banquette_sofa_bench", "check_overlap": True, "category": "bench"})
            bench.position = np.array([bx, by, z_carpet], dtype=np.float32)
            self.group.add(bench)

        # 4. Acoustic Privacy Lounge Sofas
        if self.show_north_lounge:
            self._add_lounge_sofa(0.565, 0.125, du=0.030, dv=0.035)

    # ---------------- 6. South Canteen & South-West Suite ----------------

    def _build_canteen_and_south_suite(self) -> None:
        """
        Construct:
        - South-West Meeting Suite & Lounge (u in [0.240, 0.405], v in [0.740, 0.990])
        - Dining Area (Dark Yellow / Gold Carpet: u in [0.407, 0.620], v in [0.730, 0.990])
          with open access along corridor, long communal dining tables, buffet line, bistro tables.
        """
        z_gold = self.floor_thickness + self.carpet_thickness

        # 1. South-West Meeting Suite (Rooms 7, 8, 9, 10, 11: u in [0.240, 0.405], v in [0.755, 0.955])
        if self.show_south_huddle_rooms and self.show_int_walls:
            # North wall with entrance from corridor into Room 11
            self._add_wall_x(0.240, 0.405, 0.755, doors=[(0.365, 2.0)])
            # South wall (leaves bottom perimeter hallway clear along v in [0.955, 1.000])
            self._add_wall_x(0.240, 0.405, 0.955)
            # West separation wall along bottom-left open desk area
            self._add_wall_y(0.240, 0.755, 0.955)
            # East boundary wall along dining area
            self._add_wall_y(0.405, 0.755, 0.955)
            # Vertical divider 1: booths (Rooms 7/8) vs meeting rooms (Rooms 9/10) with doors opening East into Rooms 9 & 10
            self._add_wall_y(0.275, 0.755, 0.955, doors=[(0.805, 1.8), (0.905, 1.8)])
            # Vertical divider 2: meeting rooms (Rooms 9/10) vs team lounge (Room 11) with doors opening East into Room 11
            self._add_wall_y(0.330, 0.755, 0.955, doors=[(0.805, 1.8), (0.905, 1.8)])
            # Horizontal divider between top (Rooms 7 & 9) and bottom (Rooms 8 & 10)
            self._add_wall_x(0.240, 0.330, 0.855)

            # Furniture in South-West suite
            # Room 7: Phone / focus booth
            x7, y7 = self.uv_to_xy(0.258, 0.805)
            self._add_round_meeting_table(x7, y7, radius=1.0, num_chairs=1)

            # Room 8: Phone / focus booth
            x8, y8 = self.uv_to_xy(0.258, 0.905)
            self._add_round_meeting_table(x8, y8, radius=1.0, num_chairs=1)

            # Room 9: Conference room
            xt1, yt1 = self.uv_to_xy(0.302, 0.805)
            self._add_conference_table(xt1, yt1, length=5.5, width=3.4, num_chairs=6)

            # Room 10: Conference room
            xt2, yt2 = self.uv_to_xy(0.302, 0.905)
            self._add_conference_table(xt2, yt2, length=5.5, width=3.4, num_chairs=6)

            # Room 11: Team collaborative lounge
            self._add_lounge_sofa(0.368, 0.855, du=0.045, dv=0.045)

        # 2. Canteen Buffet Serving Counter Bar (u ~ 0.428, v in [0.760, 0.960])
        if self.show_canteen and self.show_canteen_counter:
            cx, cy = self.uv_to_xy(0.428, 0.860)
            cdx, cdy = self.uv_size_to_xy(0.024, 0.200)
            counter = BoxModel(length=cdx, width=cdy, height=4.0, origin_mode="ground", color=self.COLOR_COUNTER,
                               user_data={"name": "canteen_buffet_counter", "check_overlap": True, "category": "counter"})
            counter.position = np.array([cx, cy, z_gold], dtype=np.float32)
            self.group.add(counter)

        # 3. Canteen Long Communal Dining Tables (exactly 2 rows along V)
        if self.show_canteen and self.show_canteen_tables:
            table_vs = [0.880, 0.945]
            for v_tab in table_vs:
                tx, ty = self.uv_to_xy(0.510, v_tab)
                tdx, tdy = self.uv_size_to_xy(0.085, 0.022)
                t_group = ObjectGroup(name=f"communal_table_v{int(v_tab*1000)}")
                t_group.user_data = {"name": t_group.name, "check_overlap": True, "category": "dining_table"}

                table = BoxModel(length=tdx, width=tdy, height=3.5, origin_mode="ground", color=self.COLOR_TABLE_WOOD,
                                 user_data={"name": f"{t_group.name}_table", "check_overlap": False, "category": "table"})
                table.position = np.array([tx, ty, z_gold], dtype=np.float32)
                t_group.add(table)

                # 10 chairs along both North and South sides
                if self.show_chairs:
                    num_chairs = 10
                    chair_rad = 0.65
                    for c_i in range(num_chairs):
                        ox = (c_i - (num_chairs - 1) / 2.0) * (tdx / num_chairs)
                        for side in [-1.0, 1.0]:
                            oy = side * (tdy / 2.0 + chair_rad * 1.1)
                            chair = CylinderModel(
                                radius=chair_rad,
                                height=self.chair_height,
                                segments=10,
                                origin_mode="ground",
                                color=self.COLOR_CHAIR,
                                user_data={"name": f"{t_group.name}_chair", "check_overlap": False, "category": "chair"}
                            )
                            chair.position = np.array([tx + ox, ty + oy, z_gold], dtype=np.float32)
                            t_group.add(chair)
                self.group.add(t_group)

        # 4. Central Modular Lounge Snake Sofa (u ~ 0.495, v ~ 0.765)
        if self.show_canteen and self.show_canteen_sofas:
            sx, sy = self.uv_to_xy(0.495, 0.765)
            sdx, sdy = self.uv_size_to_xy(0.050, 0.030)
            sofa = BoxModel(length=sdx, width=sdy, height=2.8, origin_mode="ground", color=self.COLOR_SOFA,
                            user_data={"name": "canteen_snake_sofa", "check_overlap": True, "category": "sofa"})
            sofa.position = np.array([sx, sy, z_gold], dtype=np.float32)
            self.group.add(sofa)

        # 5. Bistro Cafe Tables on Right (4 circular tables)
        if self.show_canteen and self.show_canteen_tables:
            cafe_uvs = [(0.555, 0.755), (0.595, 0.755), (0.555, 0.825), (0.595, 0.825)]
            for u_c, v_c in cafe_uvs:
                bx, by = self.uv_to_xy(u_c, v_c)
                self._add_round_meeting_table(bx, by, radius=1.5, num_chairs=4)

    # ---------------- 7. East Wing ----------------

    def _build_east_wing(self) -> None:
        """
        Construct East Wing:
        - Top Desks (3 horizontal banks = 112 desks):
            Bank 1 (top): 7 pods of 2x3 = 42 desks
            Bank 2 (mid): 7 pods of 2x3 = 42 desks
            Bank 3 (bot): 7 pods of 2x2 = 28 desks
        - Bottom Desks (2 vertical columns of pods = 60 desks):
            2 cols x 5 blocks of 3x2 desks = 60 desks.
        - Green 1: Large Technical Room (v in [0.410, 0.525])
        - Small Toilets Pink 3, 4, 5 (v in [0.565, 0.615])
        - Rooms 21, 22, 23 (v in [0.615, 0.810])
        - Classroom Room 24, Phone booths 27, 28, 29, and Huddle rooms 25, 26
        """
        z_carpet = self.floor_thickness + self.carpet_thickness

        # 1. East Top Desks (3 horizontal banks = 112 desks)
        if self.show_east_top_desks:
            tr_pods_u = [0.702, 0.744, 0.786, 0.828, 0.884, 0.926, 0.968]

            # Bank 1 (v ~ 0.088): 7 pods of 2x3 = 42 desks
            for u in tr_pods_u:
                self._add_vert_desk_pod(u, 0.088, num_cols=2, num_rows=3)

            # Bank 2 (v ~ 0.190): 7 pods of 2x3 = 42 desks
            for u in tr_pods_u:
                self._add_vert_desk_pod(u, 0.190, num_cols=2, num_rows=3)

            # Bank 3 (v ~ 0.285): 7 pods of 2x2 = 28 desks
            for u in tr_pods_u:
                self._add_vert_desk_pod(u, 0.285, num_cols=2, num_rows=2)

        # 2. East Bottom Desks (2 vertical columns of pods = 60 desks)
        if self.show_east_bot_desks:
            e_row_vs = [0.467, 0.541, 0.615, 0.689, 0.764]
            for v in e_row_vs:
                for u in [0.878, 0.938]:
                    self._add_horiz_desk_pod(u, v, num_cols=3, num_rows=2)

        # 3. Small Toilets Pink 3, 4, 5 (u in [0.620, 0.700], v in [0.565, 0.605])
        if self.show_int_walls:
            # Room 3 (Accessible restroom - Green box: ONE ROOM, u in [0.620, 0.655])
            self._add_wall_x(0.620, 0.655, 0.565) # North wall
            self._add_wall_x(0.620, 0.655, 0.605, doors=[(0.637, 1.8)]) # South wall with entrance door
            self._add_wall_y(0.620, 0.565, 0.605) # West wall
            self._add_wall_y(0.655, 0.565, 0.605) # East wall / partition to 4/5

            # Room 4 & 5 (Restroom - ONE ROOM without dividing cubicles, u in [0.655, 0.700])
            self._add_wall_x(0.655, 0.700, 0.565) # North wall
            self._add_wall_x(0.655, 0.700, 0.605, doors=[(0.677, 1.8)]) # South wall with entrance door
            self._add_wall_y(0.700, 0.565, 0.605) # East wall

            # Red: Open pass in the wall at u=0.700 along v in [0.605, 0.640] connecting to east corridor (no solid wall!)

            # Fixtures in Pink 3 and Pink 4/5
            tx3, ty3 = self.uv_to_xy(0.637, 0.585)
            t_box3 = BoxModel(length=1.8, width=2.0, height=3.0, origin_mode="ground", color=(180, 185, 195, 255),
                              user_data={"name": "toilet_pink_3", "check_overlap": True, "category": "plumbing"})
            t_box3.position = np.array([tx3, ty3, z_carpet], dtype=np.float32)
            self.group.add(t_box3)

            for idx, u_t in enumerate([0.668, 0.688], 4):
                tx, ty = self.uv_to_xy(u_t, 0.585)
                t_box = BoxModel(length=1.5, width=1.8, height=3.0, origin_mode="ground", color=(180, 185, 195, 255),
                                 user_data={"name": f"toilet_pink_{idx}", "check_overlap": True, "category": "plumbing"})
                t_box.position = np.array([tx, ty, z_carpet], dtype=np.float32)
                self.group.add(t_box)

        # 4. Rooms 21, 22, 23 (West block of East wing: u in [0.620, 0.700], v in [0.640, 0.810])
        if self.show_int_walls:
            # North wall of Rooms 21 & 22 with entrance door into Room 22 from toilet corridor
            self._add_wall_x(0.620, 0.700, 0.640, doors=[(0.680, 1.8)])
            # Divider between 21/22 (top) and 23 (bottom)
            self._add_wall_x(0.620, 0.700, 0.725)
            # South wall of Room 23
            self._add_wall_x(0.620, 0.700, 0.810)
            # West wall with doors into corridor
            self._add_wall_y(0.620, 0.640, 0.725, doors=[(0.680, 2.0)]) # Room 21 door
            self._add_wall_y(0.620, 0.725, 0.810, doors=[(0.765, 2.0)]) # Room 23 door
            # East wall (solid, no door into classroom aisle)
            self._add_wall_y(0.700, 0.640, 0.810)
            # Divider between Room 21 & Room 22
            self._add_wall_y(0.660, 0.640, 0.725)

            # Furniture
            # Room 21: Office desk & chairs
            x21, y21 = self.uv_to_xy(0.640, 0.680)
            self._add_conference_table(x21, y21, length=5.0, width=3.2, num_chairs=4)
            # Room 22: First aid / office desk
            x22, y22 = self.uv_to_xy(0.680, 0.680)
            self._add_conference_table(x22, y22, length=5.0, width=3.2, num_chairs=4)
            # Room 23: Conference room
            x23, y23 = self.uv_to_xy(0.660, 0.765)
            self._add_conference_table(x23, y23, length=7.0, width=4.0, num_chairs=6)

        # 5. Green 1: Large Technical Room (u in [0.710, 0.825], v in [0.410, 0.525])
        if self.show_int_walls:
            # North wall with emergency exit door opening
            self._add_wall_x(0.710, 0.825, 0.410, doors=[(0.740, 2.0)])
            # South wall
            self._add_wall_x(0.710, 0.825, 0.525)
            # East wall
            self._add_wall_y(0.825, 0.410, 0.525)
            # West interior wall with double door opening (3.5 mm gap)
            self._add_wall_y(0.710, 0.410, 0.525, doors=[(0.465, 3.5)])
            # Corridor boundary wall extending to elevator core (Black line)
            self._add_wall_x(0.655, 0.710, 0.410, doors=[(0.680, 2.0)])

            # Technical equipment racks inside Green 1
            gx, gy = self.uv_to_xy(0.768, 0.465)
            gdx, gdy = self.uv_size_to_xy(0.080, 0.070)
            tech_rack = BoxModel(length=gdx, width=gdy, height=5.0, origin_mode="ground", color=(100, 120, 110, 255),
                                 user_data={"name": "technical_room_green_1_equipment", "check_overlap": True, "category": "technical_equipment"})
            tech_rack.position = np.array([gx, gy, z_carpet], dtype=np.float32)
            self.group.add(tech_rack)

        # 6. East Block: Classroom Room 24, Phone Booths 27-29, and Huddle Rooms 25 & 26 (u in [0.720, 0.825], v in [0.565, 0.810])
        if self.show_int_walls:
            # North wall of Classroom
            self._add_wall_x(0.720, 0.825, 0.565)
            # Divider between Classroom and South Huddle rooms
            self._add_wall_x(0.720, 0.825, 0.715)
            # South wall of Huddle rooms
            self._add_wall_x(0.720, 0.825, 0.810, doors=[(0.742, 2.0), (0.792, 2.0)])
            # West interior wall with door opening at v ~ 0.640 into Classroom
            self._add_wall_y(0.720, 0.565, 0.715, doors=[(0.640, 2.0)])
            self._add_wall_y(0.720, 0.715, 0.810, doors=[(0.760, 2.0)]) # Room 25 door
            # East wall
            self._add_wall_y(0.825, 0.565, 0.810)

            # Dividing wall between Room 24 (Classroom) and Phone Booths 27, 28, 29 (Doors open West into Classroom)
            self._add_wall_y(0.790, 0.565, 0.715, doors=[(0.590, 1.8), (0.640, 1.8), (0.690, 1.8)])
            # Phone Booth horizontal dividers
            self._add_wall_x(0.790, 0.825, 0.615)
            self._add_wall_x(0.790, 0.825, 0.665)

            # Divider between South Huddle Room 25 & Room 26
            self._add_wall_y(0.765, 0.715, 0.810)

            # Furniture
            # Room 24: Classroom training tables
            cx1, cy1 = self.uv_to_xy(0.755, 0.640)
            self._add_conference_table(cx1, cy1, length=9.0, width=4.5, num_chairs=8)

            # Rooms 27, 28, 29: Phone booths
            for vb in [0.582, 0.640, 0.690]:
                px, py = self.uv_to_xy(0.807, vb)
                self._add_round_meeting_table(px, py, radius=1.0, num_chairs=1)

            # Room 25 (SW Huddle):
            x25, y25 = self.uv_to_xy(0.742, 0.760)
            self._add_conference_table(x25, y25, length=5.0, width=3.2, num_chairs=4)

            # Room 26 (SE Huddle):
            x26, y26 = self.uv_to_xy(0.795, 0.760)
            self._add_conference_table(x26, y26, length=5.0, width=3.2, num_chairs=4)

    # ---------------- Architectural Wall Helpers with Door Openings ----------------

    def _add_wall_x(
        self,
        u0: float,
        u1: float,
        v: float,
        doors: Optional[List[Tuple[float, float]]] = None,
        thickness: Optional[float] = None,
        height: Optional[float] = None,
        z: Optional[float] = None,
        color: Optional[Tuple[int, int, int, int]] = None
    ) -> None:
        """Add horizontal wall along v from u0 to u1, with optional door openings [(center_u, width_mm), ...]."""
        th = thickness if thickness is not None else self.int_wall_thickness
        hw = height if height is not None else self.int_wall_height
        z_pos = z if z is not None else self.floor_thickness
        c = color if color is not None else self.COLOR_WALL_INT

        x0, y = self.uv_to_xy(u0, v)
        x1, _ = self.uv_to_xy(u1, v)
        x_min, x_max = min(x0, x1), max(x0, x1)

        door_gaps = []
        if doors:
            for d_u, d_w in doors:
                dx_center, _ = self.uv_to_xy(d_u, v)
                door_gaps.append((dx_center - d_w / 2.0, dx_center + d_w / 2.0))
        door_gaps.sort(key=lambda g: g[0])

        # Subdivide wall into solid segments between door gaps
        curr = x_min
        for g_start, g_end in door_gaps:
            g_start = max(x_min, min(x_max, g_start))
            g_end = max(x_min, min(x_max, g_end))
            if g_start > curr + 0.1:
                seg_len = g_start - curr
                seg = BoxModel(length=seg_len, width=th, height=hw, origin_mode="ground", color=c,
                               user_data={"name": f"interior_wall_x_u{int(u0*1000)}_v{int(v*1000)}", "check_overlap": False, "category": "interior_wall"})
                seg.position = np.array([(curr + g_start) / 2.0, y, z_pos], dtype=np.float32)
                self.group.add(seg)
            curr = max(curr, g_end)

        if curr < x_max - 0.1:
            seg_len = x_max - curr
            seg = BoxModel(length=seg_len, width=th, height=hw, origin_mode="ground", color=c,
                           user_data={"name": f"interior_wall_x_u{int(u1*1000)}_v{int(v*1000)}", "check_overlap": False, "category": "interior_wall"})
            seg.position = np.array([(curr + x_max) / 2.0, y, z_pos], dtype=np.float32)
            self.group.add(seg)

    def _add_wall_y(
        self,
        u: float,
        v0: float,
        v1: float,
        doors: Optional[List[Tuple[float, float]]] = None,
        thickness: Optional[float] = None,
        height: Optional[float] = None,
        z: Optional[float] = None,
        color: Optional[Tuple[int, int, int, int]] = None
    ) -> None:
        """Add vertical wall along u from v0 to v1, with optional door openings [(center_v, width_mm), ...]."""
        th = thickness if thickness is not None else self.int_wall_thickness
        hw = height if height is not None else self.int_wall_height
        z_pos = z if z is not None else self.floor_thickness
        c = color if color is not None else self.COLOR_WALL_INT

        x, y0 = self.uv_to_xy(u, v0)
        _, y1 = self.uv_to_xy(u, v1)
        y_min, y_max = min(y0, y1), max(y0, y1)

        door_gaps = []
        if doors:
            for d_v, d_w in doors:
                _, dy_center = self.uv_to_xy(u, d_v)
                door_gaps.append((dy_center - d_w / 2.0, dy_center + d_w / 2.0))
        door_gaps.sort(key=lambda g: g[0])

        # Subdivide wall into solid segments between door gaps
        curr = y_min
        for g_start, g_end in door_gaps:
            g_start = max(y_min, min(y_max, g_start))
            g_end = max(y_min, min(y_max, g_end))
            if g_start > curr + 0.1:
                seg_len = g_start - curr
                seg = BoxModel(length=th, width=seg_len, height=hw, origin_mode="ground", color=c,
                               user_data={"name": f"interior_wall_y_v{int(v0*1000)}_u{int(u*1000)}", "check_overlap": False, "category": "interior_wall"})
                seg.position = np.array([x, (curr + g_start) / 2.0, z_pos], dtype=np.float32)
                self.group.add(seg)
            curr = max(curr, g_end)

        if curr < y_max - 0.1:
            seg_len = y_max - curr
            seg = BoxModel(length=th, width=seg_len, height=hw, origin_mode="ground", color=c,
                           user_data={"name": f"interior_wall_y_v{int(v1*1000)}_u{int(u*1000)}", "check_overlap": False, "category": "interior_wall"})
            seg.position = np.array([x, (curr + y_max) / 2.0, z_pos], dtype=np.float32)
            self.group.add(seg)

    # ---------------- Work Desk Pod Helpers ----------------

    def _add_vert_desk_pod(
        self,
        u: float,
        v: float,
        num_cols: int = 2,
        num_rows: int = 3,
        workers_side: str = "both",
        green_chairs: bool = False
    ) -> None:
        """
        Add a desk pod oriented vertically (longer in Y, desk length in X = 2.2 mm, width in Y = 3.2 mm).
        Center partition screen along Y at Z: 5.4 to 7.0 mm.
        Workers sit on outer East/West sides at Z: 1.4 to 3.9 mm.
        """
        cx, cy = self.uv_to_xy(u, v)
        z_base = self.floor_thickness + self.carpet_thickness # 1.4 mm
        desk_w = self.desk_width   # 2.2 mm (along X)
        desk_d = self.desk_length  # 3.2 mm (along Y)
        h = self.desk_height       # 4.0 mm

        total_d = num_rows * desk_d
        pod = ObjectGroup(name=f"pod_vert_u{int(u*1000)}_v{int(v*1000)}")
        pod.user_data = {"name": pod.name, "check_overlap": True, "category": "work_desk_pod"}

        # Individual Desks
        if num_cols == 1:
            col_offsets = [0.0]
        else:
            col_offsets = [-desk_w / 2.0, desk_w / 2.0]

        for ox in col_offsets:
            for r in range(num_rows):
                oy = (r - (num_rows - 1) / 2.0) * desk_d
                desk = BoxModel(length=desk_w, width=desk_d, height=h, origin_mode="ground", color=self.COLOR_DESK)
                desk.position = np.array([cx + ox, cy + oy, z_base], dtype=np.float32)
                desk.user_data = {"name": f"{pod.name}_desk", "check_overlap": False, "category": "desk"}
                pod.add(desk)

        # Center Privacy Partition Screen along Y
        if self.show_screens:
            scr_th = 0.3
            scr_h = self.screen_height # 1.6 mm
            screen = BoxModel(length=scr_th, width=total_d, height=scr_h, origin_mode="ground", color=self.COLOR_SCREEN)
            scr_x = cx if num_cols == 2 else (cx - desk_w / 2.0 if workers_side == "east" else cx + desk_w / 2.0)
            screen.position = np.array([scr_x, cy, z_base + h], dtype=np.float32)
            screen.user_data = {"name": f"{pod.name}_screen", "check_overlap": False, "category": "screen"}
            pod.add(screen)

        # Ergonomic Task Chairs
        if self.show_chairs:
            chair_rad = 0.65
            chair_col = self.COLOR_CHAIR_GREEN if green_chairs else self.COLOR_CHAIR
            chair_sides = []
            if workers_side == "both":
                chair_sides = [-1.0, 1.0]
            elif workers_side == "west":
                chair_sides = [-1.0]
            elif workers_side == "east":
                chair_sides = [1.0]

            for side in chair_sides:
                chair_x = cx + side * (num_cols * desk_w / 2.0 + chair_rad * 1.1)
                for r in range(num_rows):
                    oy = (r - (num_rows - 1) / 2.0) * desk_d
                    chair = CylinderModel(
                        radius=chair_rad,
                        height=self.chair_height,
                        segments=10,
                        origin_mode="ground",
                        color=chair_col
                    )
                    chair.position = np.array([chair_x, cy + oy, z_base], dtype=np.float32)
                    chair.user_data = {"name": f"{pod.name}_chair", "check_overlap": False, "category": "chair"}
                    pod.add(chair)

        self.group.add(pod)

    def _add_horiz_desk_pod(
        self,
        u: float,
        v: float,
        num_cols: int = 3,
        num_rows: int = 2,
        green_chairs: bool = False
    ) -> None:
        """
        Add a desk pod oriented horizontally (longer in X, desk length in X = 3.2 mm, width in Y = 2.2 mm).
        Center partition screen along X at Z: 5.4 to 7.0 mm.
        Workers sit on North/South sides at Z: 1.4 to 3.9 mm.
        """
        cx, cy = self.uv_to_xy(u, v)
        z_base = self.floor_thickness + self.carpet_thickness # 1.4 mm
        desk_w = self.desk_length # 3.2 mm (along X)
        desk_d = self.desk_width  # 2.2 mm (along Y)
        h = self.desk_height      # 4.0 mm

        total_w = num_cols * desk_w
        total_d = num_rows * desk_d
        pod = ObjectGroup(name=f"pod_horiz_u{int(u*1000)}_v{int(v*1000)}")
        pod.user_data = {"name": pod.name, "check_overlap": True, "category": "work_desk_pod"}

        # Individual Desks
        row_offsets = [-desk_d / 2.0, desk_d / 2.0] if num_rows == 2 else [0.0]

        for oy in row_offsets:
            for c in range(num_cols):
                ox = (c - (num_cols - 1) / 2.0) * desk_w
                desk = BoxModel(length=desk_w, width=desk_d, height=h, origin_mode="ground", color=self.COLOR_DESK)
                desk.position = np.array([cx + ox, cy + oy, z_base], dtype=np.float32)
                desk.user_data = {"name": f"{pod.name}_desk", "check_overlap": False, "category": "desk"}
                pod.add(desk)

        # Center Privacy Partition Screen along X
        if self.show_screens:
            scr_th = 0.3
            scr_h = self.screen_height # 1.6 mm
            screen = BoxModel(length=total_w, width=scr_th, height=scr_h, origin_mode="ground", color=self.COLOR_SCREEN)
            screen.position = np.array([cx, cy, z_base + h], dtype=np.float32)
            screen.user_data = {"name": f"{pod.name}_screen", "check_overlap": False, "category": "screen"}
            pod.add(screen)

        # Ergonomic Task Chairs
        if self.show_chairs:
            chair_rad = 0.65
            chair_col = self.COLOR_CHAIR_GREEN if green_chairs else self.COLOR_CHAIR
            for side in [-1.0, 1.0]: # South (-1.0) and North (+1.0)
                chair_y = cy + side * (total_d / 2.0 + chair_rad * 1.1)
                for c in range(num_cols):
                    ox = (c - (num_cols - 1) / 2.0) * desk_w
                    chair = CylinderModel(
                        radius=chair_rad,
                        height=self.chair_height,
                        segments=10,
                        origin_mode="ground",
                        color=chair_col
                    )
                    chair.position = np.array([cx + ox, chair_y, z_base], dtype=np.float32)
                    chair.user_data = {"name": f"{pod.name}_chair", "check_overlap": False, "category": "chair"}
                    pod.add(chair)

        self.group.add(pod)

    # ---------------- Furniture Helpers ----------------

    def _add_conference_table(self, cx: float, cy: float, length: float, width: float, num_chairs: int = 8) -> None:
        """Add an executive conference table and surrounding meeting chairs."""
        z = self.floor_thickness + self.carpet_thickness
        h = 3.6
        group = ObjectGroup(name=f"conf_table_{cx:.1f}_{cy:.1f}")
        group.user_data = {"name": group.name, "check_overlap": True, "category": "conference_table"}

        table = BoxModel(length=length, width=width, height=h, origin_mode="ground", color=self.COLOR_TABLE_WOOD)
        table.position = np.array([cx, cy, z], dtype=np.float32)
        table.user_data = {"name": f"{group.name}_table", "check_overlap": False, "category": "table"}
        group.add(table)

        if self.show_chairs:
            chairs_per_side = max(2, num_chairs // 2)
            chair_rad = 0.65
            for i in range(chairs_per_side):
                ox = (i - (chairs_per_side - 1) / 2.0) * (length / chairs_per_side)
                for side in [-1.0, 1.0]:
                    oy = side * (width / 2.0 + chair_rad * 1.1)
                    chair = CylinderModel(
                        radius=chair_rad,
                        height=self.chair_height,
                        segments=10,
                        origin_mode="ground",
                        color=self.COLOR_CHAIR
                    )
                    chair.position = np.array([cx + ox, cy + oy, z], dtype=np.float32)
                    chair.user_data = {"name": f"{group.name}_chair", "check_overlap": False, "category": "chair"}
                    group.add(chair)

        self.group.add(group)

    def _add_round_meeting_table(self, cx: float, cy: float, radius: float = 2.2, num_chairs: int = 4) -> None:
        """Add a circular meeting / cafe table with radial chairs."""
        z = self.floor_thickness + self.carpet_thickness
        h = 3.4
        group = ObjectGroup(name=f"round_table_{cx:.1f}_{cy:.1f}")
        group.user_data = {"name": group.name, "check_overlap": True, "category": "round_table"}

        table = CylinderModel(radius=radius, height=h, segments=16, origin_mode="ground", color=self.COLOR_TABLE_WOOD)
        table.position = np.array([cx, cy, z], dtype=np.float32)
        table.user_data = {"name": f"{group.name}_table", "check_overlap": False, "category": "table"}
        group.add(table)

        if self.show_chairs:
            chair_rad = 0.65
            for i in range(num_chairs):
                angle = 2.0 * math.pi * i / num_chairs
                ox = math.cos(angle) * (radius + chair_rad * 1.2)
                oy = math.sin(angle) * (radius + chair_rad * 1.2)
                chair = CylinderModel(
                    radius=chair_rad,
                    height=self.chair_height,
                    segments=10,
                    origin_mode="ground",
                    color=self.COLOR_CHAIR
                )
                chair.position = np.array([cx + ox, cy + oy, z], dtype=np.float32)
                chair.user_data = {"name": f"{group.name}_chair", "check_overlap": False, "category": "chair"}
                group.add(chair)

        self.group.add(group)

    def _add_lounge_sofa(self, u: float, v: float, du: float = 0.040, dv: float = 0.040) -> None:
        """Add an L-shaped or linear sectional sofa with low coffee table."""
        z = self.floor_thickness + self.carpet_thickness
        cx, cy = self.uv_to_xy(u, v)
        dx, dy = self.uv_size_to_xy(du, dv)

        group = ObjectGroup(name=f"lounge_sofa_u{int(u*1000)}_v{int(v*1000)}")
        group.user_data = {"name": group.name, "check_overlap": True, "category": "lounge_furniture"}

        # Sofa back and seat
        sofa = BoxModel(length=dx, width=dy, height=2.6, origin_mode="ground", color=self.COLOR_SOFA)
        sofa.position = np.array([cx, cy, z], dtype=np.float32)
        sofa.user_data = {"name": f"{group.name}_seat", "check_overlap": False, "category": "sofa"}
        group.add(sofa)

        # Low coffee table
        t_w = min(dx * 0.45, 3.5)
        t_d = min(dy * 0.45, 3.5)
        table = BoxModel(length=t_w, width=t_d, height=1.6, origin_mode="ground", color=self.COLOR_TABLE_WOOD)
        table.position = np.array([cx, cy - dy * 0.6, z], dtype=np.float32)
        table.user_data = {"name": f"{group.name}_table", "check_overlap": False, "category": "table"}
        group.add(table)

        self.group.add(group)

    # ---------------- UI & Interactive Callbacks ----------------

    def on_param_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Update floor plan dimensions and layer toggles from DearPyGui controls."""
        if dpg.does_item_exist("gsp03s_len"):
            self.room_length = float(dpg.get_value("gsp03s_len"))
        if dpg.does_item_exist("gsp03s_wid"):
            self.room_width = float(dpg.get_value("gsp03s_wid"))
        if dpg.does_item_exist("gsp03s_ext_hgt"):
            self.ext_wall_height = float(dpg.get_value("gsp03s_ext_hgt"))
        if dpg.does_item_exist("gsp03s_int_hgt"):
            self.int_wall_height = float(dpg.get_value("gsp03s_int_hgt"))
        if dpg.does_item_exist("gsp03s_thick"):
            self.ext_wall_thickness = float(dpg.get_value("gsp03s_thick"))
        if dpg.does_item_exist("gsp03s_floor_th"):
            self.floor_thickness = float(dpg.get_value("gsp03s_floor_th"))

        # Architectural Toggles
        if dpg.does_item_exist("chk_floor"):
            self.show_floor = bool(dpg.get_value("chk_floor"))
        if dpg.does_item_exist("chk_accents"):
            self.show_zone_accents = bool(dpg.get_value("chk_accents"))
        if dpg.does_item_exist("chk_ext_walls"):
            self.show_ext_walls = bool(dpg.get_value("chk_ext_walls"))
        if dpg.does_item_exist("chk_int_walls"):
            self.show_int_walls = bool(dpg.get_value("chk_int_walls"))

        # Workspace Toggles
        if dpg.does_item_exist("chk_west_top_desks"):
            self.show_west_top_desks = bool(dpg.get_value("chk_west_top_desks"))
        if dpg.does_item_exist("chk_west_bot_desks"):
            self.show_west_bot_desks = bool(dpg.get_value("chk_west_bot_desks"))
        if dpg.does_item_exist("chk_west_conf"):
            self.show_west_meeting_rooms = bool(dpg.get_value("chk_west_conf"))
        if dpg.does_item_exist("chk_mid_west"):
            self.show_center_meeting_rooms = bool(dpg.get_value("chk_mid_west"))

        # Central Core Toggles
        if dpg.does_item_exist("chk_core_master"):
            self.show_central_core = bool(dpg.get_value("chk_core_master"))
        if dpg.does_item_exist("chk_elevators"):
            self.show_elevators = bool(dpg.get_value("chk_elevators"))
        if dpg.does_item_exist("chk_stairwells"):
            self.show_stairwells = bool(dpg.get_value("chk_stairwells"))
        if dpg.does_item_exist("chk_restrooms"):
            self.show_restrooms = bool(dpg.get_value("chk_restrooms"))
        if dpg.does_item_exist("chk_boardroom"):
            self.show_boardroom = bool(dpg.get_value("chk_boardroom"))

        # Canteen & Breakout Toggles
        if dpg.does_item_exist("chk_canteen_master"):
            self.show_canteen = bool(dpg.get_value("chk_canteen_master"))
        if dpg.does_item_exist("chk_canteen_counter"):
            self.show_canteen_counter = bool(dpg.get_value("chk_canteen_counter"))
        if dpg.does_item_exist("chk_canteen_tables"):
            self.show_canteen_tables = bool(dpg.get_value("chk_canteen_tables"))
        if dpg.does_item_exist("chk_canteen_sofas"):
            self.show_canteen_sofas = bool(dpg.get_value("chk_canteen_sofas"))
        if dpg.does_item_exist("chk_south_huddle"):
            self.show_south_huddle_rooms = bool(dpg.get_value("chk_south_huddle"))

        # North Lounge Toggles
        if dpg.does_item_exist("chk_north_lounge_master"):
            self.show_north_lounge = bool(dpg.get_value("chk_north_lounge_master"))
        if dpg.does_item_exist("chk_north_kitchen"):
            self.show_north_kitchenette = bool(dpg.get_value("chk_north_kitchen"))
        if dpg.does_item_exist("chk_north_meeting"):
            self.show_north_meeting_rooms = bool(dpg.get_value("chk_north_meeting"))

        # East Wing Toggles
        if dpg.does_item_exist("chk_east_top_desks"):
            self.show_east_top_desks = bool(dpg.get_value("chk_east_top_desks"))
        if dpg.does_item_exist("chk_east_bot_desks"):
            self.show_east_bot_desks = bool(dpg.get_value("chk_east_bot_desks"))
        if dpg.does_item_exist("chk_east_team_rooms"):
            self.show_east_team_rooms = bool(dpg.get_value("chk_east_team_rooms"))

        # Detail Toggles
        if dpg.does_item_exist("chk_chairs"):
            self.show_chairs = bool(dpg.get_value("chk_chairs"))
        if dpg.does_item_exist("chk_screens"):
            self.show_screens = bool(dpg.get_value("chk_screens"))

        self._build_geometry()

        if self._on_change is not None:
            self._on_change()

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """Build DearPyGui controls for Room GSP03S in the viewer sidebar."""
        self._on_change = on_change_callback

        with dpg.group(parent=parent_tag):
            dpg.add_text("Room GSP03S - Floor Plan Blueprint:", color=(100, 220, 255, 255))

            with dpg.collapsing_header(label="Dimensions & Wall Heights", default_open=True):
                dpg.add_slider_float(
                    label="Room Length X", tag="gsp03s_len", default_value=self.room_length,
                    min_value=100.0, max_value=400.0, format="%.1f mm",
                    callback=self.on_param_changed
                )
                dpg.add_slider_float(
                    label="Room Width Y", tag="gsp03s_wid", default_value=self.room_width,
                    min_value=60.0, max_value=300.0, format="%.1f mm",
                    callback=self.on_param_changed
                )
                dpg.add_slider_float(
                    label="Floor Thickness", tag="gsp03s_floor_th", default_value=self.floor_thickness,
                    min_value=0.5, max_value=4.0, format="%.1f mm",
                    callback=self.on_param_changed
                )
                dpg.add_slider_float(
                    label="Outer Wall Height", tag="gsp03s_ext_hgt", default_value=self.ext_wall_height,
                    min_value=2.0, max_value=30.0, format="%.1f mm",
                    callback=self.on_param_changed
                )
                dpg.add_slider_float(
                    label="Partition Wall Height", tag="gsp03s_int_hgt", default_value=self.int_wall_height,
                    min_value=2.0, max_value=20.0, format="%.1f mm",
                    callback=self.on_param_changed
                )
                dpg.add_slider_float(
                    label="Outer Wall Thickness", tag="gsp03s_thick", default_value=self.ext_wall_thickness,
                    min_value=1.0, max_value=5.0, format="%.1f mm",
                    callback=self.on_param_changed
                )

            with dpg.collapsing_header(label="Architectural Structure", default_open=True):
                dpg.add_checkbox(label="Floor Base Slab", tag="chk_floor", default_value=self.show_floor, callback=self.on_param_changed)
                dpg.add_checkbox(label="Zone Color Carpets (Teal/Gold/Grey)", tag="chk_accents", default_value=self.show_zone_accents, callback=self.on_param_changed)
                dpg.add_checkbox(label="Outer Stepped Boundary Walls", tag="chk_ext_walls", default_value=self.show_ext_walls, callback=self.on_param_changed)
                dpg.add_checkbox(label="Interior Partition Walls with Doors", tag="chk_int_walls", default_value=self.show_int_walls, callback=self.on_param_changed)

            with dpg.collapsing_header(label="West Wing (Desks & Conf Rooms)", default_open=True):
                dpg.add_checkbox(label="West Top Open Desks (111 Desks)", tag="chk_west_top_desks", default_value=self.show_west_top_desks, callback=self.on_param_changed)
                dpg.add_checkbox(label="West Bottom Open Desks (48 Desks)", tag="chk_west_bot_desks", default_value=self.show_west_bot_desks, callback=self.on_param_changed)
                dpg.add_checkbox(label="Far-West Conference Rooms (3 Rooms)", tag="chk_west_conf", default_value=self.show_west_meeting_rooms, callback=self.on_param_changed)
                dpg.add_checkbox(label="Mid-West Meeting & Copy Rooms", tag="chk_mid_west", default_value=self.show_center_meeting_rooms, callback=self.on_param_changed)

            with dpg.collapsing_header(label="Central Core & Restrooms", default_open=True):
                dpg.add_checkbox(label="Central Core Structure", tag="chk_core_master", default_value=self.show_central_core, callback=self.on_param_changed)
                dpg.add_checkbox(label="Elevator Shafts (5 Top + 3 Bot)", tag="chk_elevators", default_value=self.show_elevators, callback=self.on_param_changed)
                dpg.add_checkbox(label="Fire Stairwells (2 Enclosures)", tag="chk_stairwells", default_value=self.show_stairwells, callback=self.on_param_changed)
                dpg.add_checkbox(label="Restrooms & WC Stalls", tag="chk_restrooms", default_value=self.show_restrooms, callback=self.on_param_changed)
                dpg.add_checkbox(label="Executive Boardroom (Double Doors)", tag="chk_boardroom", default_value=self.show_boardroom, callback=self.on_param_changed)

            with dpg.collapsing_header(label="South Canteen & Dining Area (Gold)", default_open=True):
                dpg.add_checkbox(label="Canteen Area Master", tag="chk_canteen_master", default_value=self.show_canteen, callback=self.on_param_changed)
                dpg.add_checkbox(label="Buffet Serving Counter Bar", tag="chk_canteen_counter", default_value=self.show_canteen_counter, callback=self.on_param_changed)
                dpg.add_checkbox(label="Long Communal Dining Tables (3 Rows)", tag="chk_canteen_tables", default_value=self.show_canteen_tables, callback=self.on_param_changed)
                dpg.add_checkbox(label="Sectional Lounge Sofa & Cafe Tables", tag="chk_canteen_sofas", default_value=self.show_canteen_sofas, callback=self.on_param_changed)
                dpg.add_checkbox(label="South-West Meeting & Focus Pods", tag="chk_south_huddle", default_value=self.show_south_huddle_rooms, callback=self.on_param_changed)

            with dpg.collapsing_header(label="North Breakout & Lounge", default_open=True):
                dpg.add_checkbox(label="North Breakout Master", tag="chk_north_lounge_master", default_value=self.show_north_lounge, callback=self.on_param_changed)
                dpg.add_checkbox(label="Kitchenette Bar & High Tables", tag="chk_north_kitchen", default_value=self.show_north_kitchenette, callback=self.on_param_changed)
                dpg.add_checkbox(label="North Executive Meeting Suites", tag="chk_north_meeting", default_value=self.show_north_meeting_rooms, callback=self.on_param_changed)

            with dpg.collapsing_header(label="East Wing (Desks & Team Rooms)", default_open=True):
                dpg.add_checkbox(label="East Top Open Desks (96 Desks)", tag="chk_east_top_desks", default_value=self.show_east_top_desks, callback=self.on_param_changed)
                dpg.add_checkbox(label="East Bottom Open Desks (60 Desks)", tag="chk_east_bot_desks", default_value=self.show_east_bot_desks, callback=self.on_param_changed)
                dpg.add_checkbox(label="East Collaborative Team Rooms", tag="chk_east_team_rooms", default_value=self.show_east_team_rooms, callback=self.on_param_changed)

            with dpg.collapsing_header(label="Furniture & Fixtures Detail", default_open=True):
                dpg.add_checkbox(label="Task Chairs & Meeting Seating", tag="chk_chairs", default_value=self.show_chairs, callback=self.on_param_changed)
                dpg.add_checkbox(label="Acoustic Privacy Screens", tag="chk_screens", default_value=self.show_screens, callback=self.on_param_changed)

            dpg.add_spacer(height=6)
            dpg.add_button(
                label="Reconstruct Full Floor Plan",
                width=-1,
                height=30,
                callback=self.on_param_changed
            )


# Standard export
Scene = GSP03SScene

def create_scene() -> BaseScene:
    return GSP03SScene()

__all__ = ["GSP03SScene", "Scene", "create_scene"]
