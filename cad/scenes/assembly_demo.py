"""
Multi-Part CAD Assembly & Engineering Demo Scene.
Demonstrates:
1. Inward-shelled electronics enclosure base with internal mounting bosses and M3 holes.
2. Mating enclosure lid with M3 counterbore fastener holes.
3. 4x ISO standard socket head cap screws.
4. Kinematic constraint mates (Coincident, Concentric) solving part positions.
5. Interactive Exploded-View slider (0.0 to 1.0).
6. 3D Printability Diagnostics (watertight, overhang volume, bed envelope, auto-orientation).
"""

from __future__ import annotations
import math
import sys
from typing import Callable, Optional, Tuple, Dict, Any, List
import numpy as np
import trimesh

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

if "core.modeling.assembly" in sys.modules:
    from scene import (
        BaseScene,
        CADPart,
        OriginMode,
        BoxModel,
        CylinderModel,
    )
    from core.geometry.object import MeshObject
    from core.modeling.engineering import (
        create_hole_tool,
        create_shell,
        create_metric_thread,
        METRIC_FASTENERS,
        HoleType,
    )
    from core.modeling.assembly import (
        Assembly,
        CoincidentMate,
        ConcentricMate,
    )
    from core.analysis import (
        analyze_printability,
        find_optimal_print_orientation,
        PrinterBedSpec,
    )
else:
    try:
        from cad.scene import (
            BaseScene,
            CADPart,
            OriginMode,
            BoxModel,
            CylinderModel,
            MeshObject,
        )
        from cad.core.modeling.engineering import (
            create_hole_tool,
            create_shell,
            create_metric_thread,
            METRIC_FASTENERS,
            HoleType,
        )
        from cad.core.modeling.assembly import (
            Assembly,
            CoincidentMate,
            ConcentricMate,
        )
        from cad.core.analysis import (
            analyze_printability,
            find_optimal_print_orientation,
            PrinterBedSpec,
        )
    except ImportError:
        from scene import (
            BaseScene,
            CADPart,
            OriginMode,
            BoxModel,
            CylinderModel,
        )
        from core.geometry.object import MeshObject
        from core.modeling.engineering import (
            create_hole_tool,
            create_shell,
            create_metric_thread,
            METRIC_FASTENERS,
            HoleType,
        )
        from core.modeling.assembly import (
            Assembly,
            CoincidentMate,
            ConcentricMate,
        )
        from core.analysis import (
            analyze_printability,
            find_optimal_print_orientation,
            PrinterBedSpec,
        )


class AssemblyDemoScene(BaseScene):
    """
    Interactive demonstration of multi-part CAD assemblies, kinematic mates,
    exploded views, and 3D printability diagnostics.
    """

    __test__: bool = False
    name: str = "Electronics Enclosure Assembly"

    def __init__(self):
        super().__init__()
        self.enclosure_len: float = 80.0
        self.enclosure_width: float = 60.0
        self.enclosure_height: float = 24.0
        self.wall_thickness: float = 2.0
        self.standoff_inset: float = 8.0
        self.fastener_size: str = "M3"
        self.exploded_ratio: float = 0.0

        self.assembly: Optional[Assembly] = None
        self.base_part: Optional[CADPart] = None
        self.lid_part: Optional[CADPart] = None
        self.screws: List[CADPart] = []
        self._print_report: Optional[Any] = None

        self.construct_model()

    def get_model(self) -> Optional[MeshObject]:
        if self.model is None:
            self.construct_model()
        return self.model

    def _create_cap_screw(self, size: str = "M3", length: float = 12.0, name: str = "Screw") -> CADPart:
        """Create a standard socket head cap screw."""
        spec = METRIC_FASTENERS.get(size.upper(), METRIC_FASTENERS["M3"])
        head_dia = float(spec.get("cbore_dia", 5.5) * 0.95)
        head_height = float(spec.get("cbore_depth", 3.0) * 0.95)
        shank_dia = float(spec.get("nominal_dia", 3.0))

        # Shank cylinder
        tm_shank = trimesh.creation.cylinder(radius=shank_dia / 2.0, height=length, sections=24)
        tm_shank.apply_translation([0.0, 0.0, -length / 2.0])

        # Head cylinder
        tm_head = trimesh.creation.cylinder(radius=head_dia / 2.0, height=head_height, sections=24)
        tm_head.apply_translation([0.0, 0.0, head_height / 2.0])

        screw_tm = trimesh.util.concatenate([tm_head, tm_shank])
        part = CADPart(
            name=name,
            vertices=screw_tm.vertices,
            faces=screw_tm.faces,
            color=(180, 185, 195, 255),
        )
        return part

    def construct_model(self) -> MeshObject:
        """Construct all enclosure components, apply mates, and create the assembly."""
        dx, dy, dz = self.enclosure_len, self.enclosure_width, self.enclosure_height
        t = self.wall_thickness
        inset = self.standoff_inset

        # 1. Base Enclosure: Solid box shelled inward with open top face
        tm_box = trimesh.creation.box(extents=[dx, dy, dz])
        tm_box.apply_translation([0.0, 0.0, dz / 2.0])  # z: [0, dz]
        raw_box = CADPart("BoxRaw", vertices=tm_box.vertices, faces=tm_box.faces)
        base = create_shell(raw_box, thickness=t, open_face_dir=[0.0, 0.0, 1.0], name="Enclosure_Base")
        base.color = (52, 101, 164, 255)  # Steel blue

        # Corner standoff coordinates
        x_coords = [-(dx / 2.0 - inset), dx / 2.0 - inset]
        y_coords = [-(dy / 2.0 - inset), dy / 2.0 - inset]
        standoff_positions = [(x, y) for x in x_coords for y in y_coords]

        # Add 4 corner standoffs with hole cutters inside base
        boss_meshes = []
        boss_radius = 4.0
        boss_height = dz - t
        for pos in standoff_positions:
            c = trimesh.creation.cylinder(radius=boss_radius, height=boss_height, sections=20)
            c.apply_translation([pos[0], pos[1], t + boss_height / 2.0])
            boss_meshes.append(c)

        if boss_meshes:
            merged_bosses = trimesh.util.concatenate(boss_meshes)
            bosses_part = CADPart("Standoffs", vertices=merged_bosses.vertices, faces=merged_bosses.faces)
            from core.modeling.features import mesh_boolean
            base = mesh_boolean("union", base, bosses_part, name="Enclosure_Base")
            base.color = (52, 101, 164, 255)

        # Drill 4 M3 holes into the standoffs
        for i, pos in enumerate(standoff_positions):
            cutter = create_hole_tool(
                size=self.fastener_size,
                hole_type=HoleType.CLEARANCE,
                depth=12.0,
                position=[pos[0], pos[1], dz],
                direction=[0.0, 0.0, -1.0],
                name=f"BaseHoleCutter_{i+1}",
            )
            from core.modeling.features import mesh_boolean
            base = mesh_boolean("cut", base, cutter, name="Enclosure_Base")
            base.color = (52, 101, 164, 255)

        self.base_part = base

        # 2. Lid Cover: Flat plate with 4 counterbore holes
        lid_thickness = 3.5
        tm_lid = trimesh.creation.box(extents=[dx, dy, lid_thickness])
        tm_lid.apply_translation([0.0, 0.0, lid_thickness / 2.0])  # z: [0, lid_thickness]
        lid = CADPart("Enclosure_Lid", vertices=tm_lid.vertices, faces=tm_lid.faces, color=(75, 125, 190, 255))

        for i, pos in enumerate(standoff_positions):
            cb_cutter = create_hole_tool(
                size=self.fastener_size,
                hole_type=HoleType.COUNTERBORE,
                depth=lid_thickness + 2.0,
                position=[pos[0], pos[1], lid_thickness],
                direction=[0.0, 0.0, -1.0],
                name=f"LidHoleCutter_{i+1}",
            )
            from core.modeling.features import mesh_boolean
            lid = mesh_boolean("cut", lid, cb_cutter, name="Enclosure_Lid")
            lid.color = (75, 125, 190, 255)

        self.lid_part = lid

        # 3. Fasteners: 4x Socket Head Cap Screws
        self.screws = []
        for i in range(4):
            screw = self._create_cap_screw(
                size=self.fastener_size,
                length=12.0,
                name=f"Screw_{self.fastener_size}_{i+1}",
            )
            self.screws.append(screw)

        # 4. Assembly & Kinematic Mates
        asm = Assembly("Enclosure_Assembly")
        asm.add_part(base, grounded=True)
        asm.add_part(lid, explode_dir=[0.0, 0.0, 1.0], explode_distance=35.0)

        for s in self.screws:
            asm.add_part(s, explode_dir=[0.0, 0.0, 1.0], explode_distance=60.0)

        # Mates:
        # Lid bottom rests on Base top
        mate_lid_base = CoincidentMate(
            name="LidOnBase",
            part_a=base,
            part_b=lid,
            point_a=[0.0, 0.0, dz],
            normal_a=[0.0, 0.0, 1.0],
            point_b=[0.0, 0.0, 0.0],
            normal_b=[0.0, 0.0, -1.0],
            flipped=True,
        )
        asm.add_mate(mate_lid_base)

        # Mates for screws
        spec = METRIC_FASTENERS.get(self.fastener_size.upper(), METRIC_FASTENERS["M3"])
        cb_depth = float(spec.get("cbore_depth", 3.0) * 0.95)
        for i, pos in enumerate(standoff_positions):
            screw_i = self.screws[i]
            # Position screw head at counterbore seat
            screw_pos = np.array([pos[0], pos[1], dz + lid_thickness - cb_depth])
            screw_i.position = screw_pos

        asm.solve_constraints()
        asm.set_exploded_ratio(self.exploded_ratio)

        self.assembly = asm
        self.model = asm
        return self.model

    def set_exploded_ratio(self, ratio: float) -> None:
        """Update exploded view slider ratio."""
        self.exploded_ratio = float(ratio)
        if self.assembly is not None:
            self.assembly.set_exploded_ratio(self.exploded_ratio)

    def analyze_print(self) -> str:
        """Run printability analysis on the base enclosure."""
        if self.base_part is not None:
            self._print_report = analyze_printability(self.base_part, bed_spec="bambu")
            return self._print_report.summary_text()
        return "No base part loaded."

    def setup_ui(self, parent_tag: Union[int, str], on_change_callback: Optional[Callable[[], None]] = None) -> None:
        """Construct interactive DearPyGui controls for the assembly demo scene."""
        if dpg is None:
            return

        for tag in (
            "header_assembly_ui",
            "slider_exploded_ratio",
            "asm_len",
            "asm_width",
            "asm_height",
            "asm_wall",
            "asm_print_status",
        ):
            if dpg.does_item_exist(tag):
                try:
                    dpg.delete_item(tag)
                except Exception:
                    pass

        def on_explode_change(sender, val):
            self.set_exploded_ratio(val)
            if on_change_callback:
                on_change_callback()

        def on_param_change(sender, val):
            self.enclosure_len = dpg.get_value("asm_len")
            self.enclosure_width = dpg.get_value("asm_width")
            self.enclosure_height = dpg.get_value("asm_height")
            self.wall_thickness = dpg.get_value("asm_wall")
            self.construct_model()
            if on_change_callback:
                on_change_callback()

        def on_print_check(sender, val):
            res = self.analyze_print()
            print("\n" + res + "\n")
            if dpg.does_item_exist("asm_print_status"):
                dpg.set_value("asm_print_status", f"Overhang Area: {self._print_report.overhang_area_mm2:.1f} mm² | Bed Fit: {self._print_report.fits_bed}")

        with dpg.collapsing_header(
            label="📦  Multi-Part Assembly & Exploded View",
            tag="header_assembly_ui",
            default_open=True,
            parent=parent_tag,
        ):
            dpg.add_text("Exploded View Slider:", color=(180, 210, 255, 255))
            dpg.add_slider_float(
                tag="slider_exploded_ratio",
                default_value=self.exploded_ratio,
                min_value=0.0,
                max_value=1.0,
                format="Explosion: %.2f",
                width=355,
                callback=on_explode_change,
            )
            dpg.add_separator()

            dpg.add_text("Enclosure Parameters", color=(200, 200, 200))
            dpg.add_slider_float(label="Length (mm)", tag="asm_len", default_value=self.enclosure_len, min_value=40.0, max_value=150.0, callback=on_param_change)
            dpg.add_slider_float(label="Width (mm)", tag="asm_width", default_value=self.enclosure_width, min_value=30.0, max_value=120.0, callback=on_param_change)
            dpg.add_slider_float(label="Height (mm)", tag="asm_height", default_value=self.enclosure_height, min_value=15.0, max_value=60.0, callback=on_param_change)
            dpg.add_slider_float(label="Wall (mm)", tag="asm_wall", default_value=self.wall_thickness, min_value=1.0, max_value=5.0, callback=on_param_change)

            dpg.add_separator()
            dpg.add_text("3D Printability Diagnostics", color=(120, 220, 140))
            dpg.add_button(label="Run Printability Check", callback=on_print_check)
            dpg.add_text("Ready", tag="asm_print_status", color=(180, 180, 180))

    def construct_ui(self, parent_tag: Union[int, str], request_render: Optional[Callable[[], None]] = None) -> None:
        """Construct interactive DearPyGui controls (alias for setup_ui)."""
        self.setup_ui(parent_tag, request_render)


# Standard export
Scene = AssemblyDemoScene


def create_scene() -> BaseScene:
    return AssemblyDemoScene()


__all__ = [
    "AssemblyDemoScene",
    "Scene",
    "create_scene",
]

