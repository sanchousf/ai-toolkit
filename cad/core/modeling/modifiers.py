"""
Parametric Transform Modifiers & Patterns Module.
Provides linear_pattern, circular_pattern, mirror_object, and align_objects.
"""

from __future__ import annotations
import copy
import math
from typing import Sequence, Optional, Union, Tuple, List, Any
import numpy as np

try:
    from ..geometry.object import MeshObject
    from ..geometry.part import CADPart, CADAssembly
    from ..geometry.enums import OriginMode
except ImportError:
    from core.geometry.object import MeshObject
    from core.geometry.part import CADPart, CADAssembly
    from core.geometry.enums import OriginMode


def linear_pattern(
    source: MeshObject,
    count_x: int = 1,
    spacing_x: float = 0.0,
    count_y: int = 1,
    spacing_y: float = 0.0,
    direction_x: Sequence[float] = (1.0, 0.0, 0.0),
    direction_y: Sequence[float] = (0.0, 1.0, 0.0),
    count: Optional[int] = None,
    spacing: Optional[float] = None,
    direction: Optional[Sequence[float]] = None,
    center_pattern: bool = False,
    name: Optional[str] = None,
) -> CADAssembly:
    """
    Generate a 1D or 2D rectangular array of copies of the source object.
    """
    if count is not None:
        count_x = count
    if spacing is not None:
        spacing_x = spacing
    if direction is not None:
        direction_x = direction

    nx = int(max(1, count_x))
    ny = int(max(1, count_y))

    dx_dir = np.asarray(direction_x, dtype=np.float32)
    dx_len = float(np.linalg.norm(dx_dir))
    dx_dir = dx_dir / dx_len if dx_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

    dy_dir = np.asarray(direction_y, dtype=np.float32)
    dy_len = float(np.linalg.norm(dy_dir))
    dy_dir = dy_dir / dy_len if dy_len > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    offset_x = -((nx - 1) * spacing_x) / 2.0 if center_pattern else 0.0
    offset_y = -((ny - 1) * spacing_y) / 2.0 if center_pattern else 0.0

    children = []
    base_pos = np.asarray(source.position, dtype=np.float32)

    for j in range(ny):
        for i in range(nx):
            inst = copy.deepcopy(source)
            inst.name = f"{source.name}_{i}_{j}"
            shift = (offset_x + i * spacing_x) * dx_dir + (offset_y + j * spacing_y) * dy_dir
            inst.position = base_pos + shift
            children.append(inst)

    assembly_name = name or f"LinearPattern_{source.name}_{nx}x{ny}"
    return CADAssembly(name=assembly_name, objects=children)


def circular_pattern(
    source: MeshObject,
    count: int = 4,
    radius: Optional[float] = None,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    axis: Union[str, Sequence[float]] = "z",
    total_angle: float = 360.0,
    start_angle_deg: float = 0.0,
    rotate_children: bool = True,
    name: Optional[str] = None,
) -> CADAssembly:
    """
    Generate a radial/circular array of copies distributed around a rotation axis.
    """
    n = int(max(2, count))
    c = np.asarray(center, dtype=np.float32).reshape(3)

    if isinstance(axis, (list, tuple, np.ndarray)):
        ax_arr = np.asarray(axis, dtype=np.float32)
        max_idx = int(np.argmax(np.abs(ax_arr)))
        ax = ["x", "y", "z"][max_idx]
    else:
        ax = str(axis).lower()

    # Determine angular step
    step_deg = total_angle / n if abs(total_angle - 360.0) < 1e-3 else total_angle / (n - 1)

    # Determine radius if not given
    base_pos = np.asarray(source.position, dtype=np.float32)
    rel_pos = base_pos - c

    if ax == "x":
        current_rad = math.hypot(rel_pos[1], rel_pos[2])
        base_theta = math.atan2(rel_pos[2], rel_pos[1]) + math.radians(start_angle_deg)
    elif ax == "y":
        current_rad = math.hypot(rel_pos[0], rel_pos[2])
        base_theta = math.atan2(rel_pos[2], rel_pos[0]) + math.radians(start_angle_deg)
    else:  # "z"
        current_rad = math.hypot(rel_pos[0], rel_pos[1])
        base_theta = math.atan2(rel_pos[1], rel_pos[0]) + math.radians(start_angle_deg)

    rad = float(radius) if radius is not None else max(1e-3, current_rad)

    children = []
    for i in range(n):
        inst = copy.deepcopy(source)
        inst.name = f"{source.name}_radial_{i}"
        theta_deg = math.degrees(base_theta) + i * step_deg
        theta_rad = math.radians(theta_deg)

        if ax == "x":
            new_pos = np.array([base_pos[0], c[1] + rad * math.cos(theta_rad), c[2] + rad * math.sin(theta_rad)], dtype=np.float32)
            if rotate_children:
                inst.rotate_x(i * step_deg)
        elif ax == "y":
            new_pos = np.array([c[0] + rad * math.cos(theta_rad), base_pos[1], c[2] + rad * math.sin(theta_rad)], dtype=np.float32)
            if rotate_children:
                inst.rotate_y(i * step_deg)
        else:  # "z"
            new_pos = np.array([c[0] + rad * math.cos(theta_rad), c[1] + rad * math.sin(theta_rad), base_pos[2]], dtype=np.float32)
            if rotate_children:
                inst.rotate_z(i * step_deg)

        inst.position = new_pos
        children.append(inst)

    assembly_name = name or f"CircularPattern_{source.name}_{n}"
    return CADAssembly(name=assembly_name, objects=children)


def mirror_object(
    source: MeshObject,
    plane: str = "yz",
    point: Sequence[float] = (0.0, 0.0, 0.0),
    copy_object: bool = True,
) -> MeshObject:
    """
    Mirror an object across a coordinate plane ("xy", "xz", "yz") and reverse face winding
    so normal vectors remain outward-pointing.

    Args:
        source: Object to mirror.
        plane: Reflection plane ("xy", "xz", or "yz").
        point: 3D point on reflection plane.
        copy_object: If True, returns a new reflected object. If False, mirrors in-place.

    Returns:
        Reflected MeshObject with correct outward normals.
    """
    target = copy.deepcopy(source) if copy_object else source
    pt = np.asarray(point, dtype=np.float32).reshape(3)
    p_str = str(plane).lower()

    # Get local vertices
    verts = target.vertices.copy()
    faces = target.faces.copy()

    # Reflection vector
    if "xy" in p_str:
        # Reflect Z across pt[2]
        verts[:, 2] = 2.0 * pt[2] - verts[:, 2]
    elif "xz" in p_str:
        # Reflect Y across pt[1]
        verts[:, 1] = 2.0 * pt[1] - verts[:, 1]
    else:  # "yz"
        # Reflect X across pt[0]
        verts[:, 0] = 2.0 * pt[0] - verts[:, 0]

    # Reversing face winding order [0, 1, 2] -> [0, 2, 1] corrects the outward normals
    if len(faces) > 0:
        faces = faces[:, [0, 2, 1]]

    target.vertices = verts
    target.faces = faces
    target.position = [0.0, 0.0, 0.0]
    target.recompute_normals()
    target.name = f"{source.name}_mirrored"

    return target


def align_objects(
    source: MeshObject,
    target: Union[MeshObject, Tuple[np.ndarray, np.ndarray]],
    align_x: str = "none",
    align_y: str = "none",
    align_z: str = "none",
    apply: bool = True,
) -> np.ndarray:
    """
    Calculate and optionally apply spatial translation to align source with target.

    Options for align_x, align_y, align_z:
        - "none": Keep current coordinate
        - "min": Align minimum bounds (flush on negative side)
        - "center": Center-align bounds along axis
        - "max": Align maximum bounds (flush on positive side)
        - "flush_min": Place source outside target's min bound (touching outside)
        - "flush_max": Place source outside target's max bound (touching outside)

    Returns:
        (3,) delta translation vector applied to source.
    """
    s_min, s_max, s_size = source.bounding_box

    if isinstance(target, MeshObject):
        t_min, t_max, _ = target.bounding_box
    elif isinstance(target, (tuple, list)) and len(target) == 2:
        t_min = np.asarray(target[0], dtype=np.float32)
        t_max = np.asarray(target[1], dtype=np.float32)
    else:
        raise TypeError("Target must be a MeshObject or (min_xyz, max_xyz) bounding box.")

    dx, dy, dz = 0.0, 0.0, 0.0

    def compute_axis_shift(mode: str, s0: float, s1: float, t0: float, t1: float) -> float:
        m = mode.lower().strip()
        if m == "min":
            return t0 - s0
        elif m == "center":
            return ((t0 + t1) / 2.0) - ((s0 + s1) / 2.0)
        elif m == "max":
            return t1 - s1
        elif m == "flush_min":
            return t0 - s1
        elif m == "flush_max":
            return t1 - s0
        return 0.0

    if align_x != "none":
        dx = compute_axis_shift(align_x, s_min[0], s_max[0], t_min[0], t_max[0])
    if align_y != "none":
        dy = compute_axis_shift(align_y, s_min[1], s_max[1], t_min[1], t_max[1])
    if align_z != "none":
        dz = compute_axis_shift(align_z, s_min[2], s_max[2], t_min[2], t_max[2])

    delta = np.array([dx, dy, dz], dtype=np.float32)
    if apply and np.any(delta != 0.0):
        source.translate(float(dx), float(dy), float(dz))

    return delta


__all__ = [
    "linear_pattern",
    "circular_pattern",
    "mirror_object",
    "align_objects",
]
