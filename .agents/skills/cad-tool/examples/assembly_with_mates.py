#!/usr/bin/env python3
"""
Multi-Part Assembly with Mates Example (`ai-toolkit`)

Demonstrates:
1. Creating multiple distinct CADPart components
2. Defining kinematic mate constraints (ConcentricMate, CoincidentMate)
3. Solving the assembly into rigid world coordinates
4. Exporting the completed assembly
"""

from pathlib import Path
import sys

CAD_DIR = Path(__file__).resolve().parent.parent.parent.parent / "cad"
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

try:
    from cad.scene import BoxModel, CylinderModel, OriginMode, CADPart, CADExporter
    from cad.core.modeling.assembly import Assembly, ConcentricMate, CoincidentMate
except ImportError:
    from scene import BoxModel, CylinderModel, OriginMode, CADPart
    from core.modeling.assembly import Assembly, ConcentricMate, CoincidentMate
    from core.io.exporter import CADExporter


def build_pin_in_hole_assembly():
    """Create a base plate with a center hole, and a mating pin inserted into it."""
    # 1. Base Plate: 60x60x10 mm block with 12mm diameter center hole
    plate_body = BoxModel(length=60.0, width=60.0, height=10.0, origin_mode=OriginMode.GROUND)
    plate_hole = CylinderModel(radius=6.0, height=14.0, origin_mode=OriginMode.CENTER)
    plate_hole.translate([0.0, 0.0, 5.0])
    base_mesh = plate_body.difference(plate_hole)
    base_mesh.name = "BasePlate"

    base_part = CADPart(name="BasePlate", base_object=base_mesh)

    # 2. Pin: Stepped pin with collar
    pin_shaft = CylinderModel(radius=5.8, height=20.0, origin_mode=OriginMode.GROUND)
    pin_head = CylinderModel(radius=10.0, height=5.0, origin_mode=OriginMode.GROUND)
    pin_head.translate([0.0, 0.0, 20.0])
    pin_mesh = pin_shaft.union(pin_head)
    pin_mesh.name = "AlignmentPin"

    pin_part = CADPart(name="AlignmentPin", base_object=pin_mesh)

    # 3. Create Assembly and define kinematic mates
    assembly = Assembly(name="PinPlateAssembly")
    assembly.add_part(base_part, grounded=True)
    assembly.add_part(pin_part)

    # Coaxial alignment (centers aligned along Z)
    assembly.add_mate(ConcentricMate(
        part_a=base_part,
        axis_point_a=(0.0, 0.0, 5.0),
        axis_dir_a=(0.0, 0.0, 1.0),
        part_b=pin_part,
        axis_point_b=(0.0, 0.0, 10.0),
        axis_dir_b=(0.0, 0.0, 1.0),
    ))

    # Collar seated flush against top surface of the base plate (Z=10.0)
    assembly.add_mate(CoincidentMate(
        part_a=base_part,
        point_a=(0.0, 0.0, 10.0),
        normal_a=(0.0, 0.0, 1.0),
        part_b=pin_part,
        point_b=(0.0, 0.0, 20.0),
        normal_b=(0.0, 0.0, -1.0),
    ))

    # 4. Solve assembly
    assembly.solve()
    return assembly


if __name__ == "__main__":
    output_path = Path("assembly_example.obj")
    print("Solving pin-in-hole assembly...")
    asm = build_pin_in_hole_assembly()

    print(f"Assembly solved with {len(asm.parts)} constituent parts.")

    CADExporter.export(asm, output_path)
    print(f"Exported solved assembly to: {output_path.resolve()}")
    if output_path.exists():
        output_path.unlink()
