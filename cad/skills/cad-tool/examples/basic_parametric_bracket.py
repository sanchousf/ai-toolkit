#!/usr/bin/env python3
"""
Basic Parametric Bracket Example (`ai-toolkit`)

Demonstrates:
1. 2D sketching with rounded corners (fillets)
2. Subtraction of bolt hole patterns in 2D
3. 3D extrusion to form a solid body
4. Direct export to STL via CADExporter
"""

from pathlib import Path
import sys

# Support direct execution from any directory
CAD_DIR = Path(__file__).resolve().parent.parent.parent.parent / "cad"
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

try:
    from cad.scene import Sketch2D, ExtrusionModel, CADExporter
except ImportError:
    from scene import Sketch2D, ExtrusionModel
    from core.io.exporter import CADExporter


def build_parametric_bracket(
    length: float = 80.0,
    width: float = 40.0,
    thickness: float = 6.0,
    corner_radius: float = 5.0,
    hole_diameter: float = 5.0,
    hole_inset: float = 10.0,
):
    """Generate a solid mounting plate with 4 corner bolt holes."""
    # 1. Base rectangle with rounded corners
    base = Sketch2D.rounded_rectangle(width=length, height=width, corner_radius=corner_radius)

    # 2. Corner mounting holes
    half_x = length / 2.0 - hole_inset
    half_y = width / 2.0 - hole_inset
    hole_radius = hole_diameter / 2.0

    h1 = Sketch2D.circle(radius=hole_radius, center=(-half_x, -half_y))
    h2 = Sketch2D.circle(radius=hole_radius, center=(half_x, -half_y))
    h3 = Sketch2D.circle(radius=hole_radius, center=(-half_x, half_y))
    h4 = Sketch2D.circle(radius=hole_radius, center=(half_x, half_y))

    # Subtract holes from profile
    sketch = base.difference(h1).difference(h2).difference(h3).difference(h4)

    # 3. Extrude to solid 3D mesh
    mesh = ExtrusionModel(sketch=sketch, height=thickness)
    return mesh


if __name__ == "__main__":
    output_path = Path("bracket_example.stl")
    print(f"Building parametric bracket...")
    model = build_parametric_bracket(length=90.0, width=45.0, thickness=8.0)
    print(f"Mesh constructed: {len(model.vertices)} vertices, {len(model.faces)} faces")
    print(f"Is watertight: {model.is_watertight}")

    CADExporter.export(model, output_path)
    print(f"Successfully exported to: {output_path.resolve()}")
    if output_path.exists():
        output_path.unlink() # Cleanup after verification run
