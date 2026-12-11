"""
Parametric Transform Modifiers & Patterns Module.
Provides linear_pattern, circular_pattern, mirror_object, and align_objects.
"""

from __future__ import annotations
import copy
import math
from typing import Sequence, Optional, Union, Tuple, List, Any
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.part import CADPart, CADAssembly
from ..geometry.enums import OriginMode
from ..geometry.transform import matrix_to_quat, quat_multiply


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


def radial_frame_matrix(
    angle_deg: float,
    tilt_out_deg: float = 0.0,
    roll_deg: float = 0.0,
    yaw_offset_deg: float = 0.0,
) -> np.ndarray:
    """
    Build a right-handed 3x3 rotation matrix for a local (radial, tangent, up) frame
    at azimuth `angle_deg` around +Z.

    Frame convention at tilt_out_deg=0, roll_deg=0, yaw_offset_deg=0:
        - Local +X -> radial outward:  (cos(a), sin(a), 0)
        - Local +Y -> CCW tangent:     (-sin(a), cos(a), 0)
        - Local +Z -> world up:        (0, 0, 1)

    Args:
        angle_deg: Azimuth angle around +Z in degrees (0 = +X, 90 = +Y).
        tilt_out_deg: Outward flare angle in degrees (positive tilts local +Z outward along +radial).
        roll_deg: Sideways lean around local +radial axis in degrees.
        yaw_offset_deg: Local spin around the object's own +Z axis before tilting, in degrees.

    Returns:
        (3, 3) float32 orthonormal rotation matrix (R = Rz(angle) @ Ry(tilt_out) @ Rx(roll) @ Rz(yaw_offset)).
    """
    a = math.radians(float(angle_deg))
    t = math.radians(float(tilt_out_deg))
    r = math.radians(float(roll_deg))
    y = math.radians(float(yaw_offset_deg))

    ca, sa = math.cos(a), math.sin(a)
    ct, st = math.cos(t), math.sin(t)
    cr, sr = math.cos(r), math.sin(r)
    cy, sy = math.cos(y), math.sin(y)

    Rz_a = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry_t = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], dtype=np.float64)
    Rx_r = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Rz_y = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    R = Rz_a @ Ry_t @ Rx_r @ Rz_y
    return R.astype(np.float32)


def radial_tilt(
    source: MeshObject,
    angle_deg: float,
    radius: float = 0.0,
    z: float = 0.0,
    tilt_out_deg: float = 0.0,
    roll_deg: float = 0.0,
    yaw_offset_deg: float = 0.0,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    copy_object: bool = True,
    name: Optional[str] = None,
) -> MeshObject:
    """
    Place and orient an object in a radial/impact local (radial, tangent, up) frame around `center`.

    Eliminates manual Rz @ Ry @ Rx rotation matrices when flaring rocks, ribs, fins,
    or impact shards outward around a circular base or crater.

    Args:
        source: MeshObject to place and orient.
        angle_deg: Azimuth angle around +Z in degrees.
        radius: Radial distance from `center` in XY (mm).
        z: Z elevation offset from `center[2]` (mm).
        tilt_out_deg: Outward flare tilt in degrees (positive leans top away from center).
        roll_deg: Sideways lean around radial axis in degrees.
        yaw_offset_deg: Local spin around the object's own +Z axis before tilting.
        center: 3D center point (cx, cy, cz).
        copy_object: If True (default), returns a deep copy; if False, mutates `source` in-place.
        name: Optional name for the placed object.

    Returns:
        Positioned and oriented MeshObject.
    """
    target = copy.deepcopy(source) if copy_object else source
    if name is not None:
        target.name = name

    c = np.asarray(center, dtype=np.float32).reshape(3)
    a_rad = math.radians(float(angle_deg))
    R = radial_frame_matrix(
        angle_deg=angle_deg,
        tilt_out_deg=tilt_out_deg,
        roll_deg=roll_deg,
        yaw_offset_deg=yaw_offset_deg,
    )
    q_frame = matrix_to_quat(R)
    target.quaternion = quat_multiply(q_frame, target.quaternion)
    target.position = np.array(
        [
            float(c[0]) + float(radius) * math.cos(a_rad),
            float(c[1]) + float(radius) * math.sin(a_rad),
            float(c[2]) + float(z),
        ],
        dtype=np.float32,
    )
    return target


def radial_pattern(
    sources: Union[MeshObject, Sequence[MeshObject]],
    count: Optional[int] = None,
    radius: Union[float, Sequence[float]] = 40.0,
    z: Union[float, Sequence[float]] = 0.0,
    tilt_out_deg: Union[float, Sequence[float]] = 0.0,
    roll_deg: Union[float, Sequence[float]] = 0.0,
    yaw_offset_deg: Union[float, Sequence[float]] = 0.0,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    total_angle: float = 360.0,
    start_angle_deg: float = 0.0,
    angles_deg: Optional[Sequence[float]] = None,
    name: Optional[str] = None,
) -> CADAssembly:
    """
    Distribute one or more objects radially around `center` using local (radial, tangent, up)
    frames with per-item or uniform outward flare (`tilt_out_deg`), `roll_deg`, `radius`, and `z`.

    Args:
        sources: Single MeshObject (replicated `count` times) or sequence of distinct MeshObjects.
        count: Number of instances (inferred from `angles_deg` or `len(sources)` if omitted).
        radius: Uniform radial distance or per-instance sequence (mm).
        z: Uniform Z elevation or per-instance sequence (mm).
        tilt_out_deg: Uniform outward flare tilt or per-instance sequence (degrees).
        roll_deg: Uniform sideways roll or per-instance sequence (degrees).
        yaw_offset_deg: Uniform local Z spin or per-instance sequence (degrees).
        center: 3D origin of the radial pattern.
        total_angle: Total angular span in degrees (default: 360.0) when `angles_deg` is None.
        start_angle_deg: Starting azimuth in degrees when `angles_deg` is None.
        angles_deg: Optional explicit azimuth angles in degrees for each instance.
        name: Optional name for the returned CADAssembly.

    Returns:
        CADAssembly containing all radially placed and tilted instances.
    """
    is_single = isinstance(sources, MeshObject)
    src_list = [sources] if is_single else list(sources)
    if len(src_list) == 0:
        raise ValueError("radial_pattern requires at least one source MeshObject.")

    if angles_deg is not None:
        angle_list = [float(a) for a in angles_deg]
        n = len(angle_list)
    else:
        n = int(count) if count is not None else (len(src_list) if not is_single else 6)
        n = max(1, n)
        if n == 1:
            angle_list = [float(start_angle_deg)]
        else:
            step = total_angle / n if abs(total_angle - 360.0) < 1e-3 else total_angle / (n - 1)
            angle_list = [float(start_angle_deg) + i * step for i in range(n)]

    def _pick(val: Union[float, Sequence[float]], idx: int) -> float:
        if isinstance(val, (int, float, np.number)):
            return float(val)
        seq = list(val)
        return float(seq[idx % len(seq)])

    children: List[MeshObject] = []
    for i in range(n):
        proto = src_list[i % len(src_list)]
        inst = radial_tilt(
            source=proto,
            angle_deg=angle_list[i],
            radius=_pick(radius, i),
            z=_pick(z, i),
            tilt_out_deg=_pick(tilt_out_deg, i),
            roll_deg=_pick(roll_deg, i),
            yaw_offset_deg=_pick(yaw_offset_deg, i),
            center=center,
            copy_object=True,
            name=f"{proto.name}_radial_{i}",
        )
        children.append(inst)

    base_name = src_list[0].name if is_single else "Objects"
    return CADAssembly(name=name or f"RadialPattern_{base_name}_{n}", objects=children)


def _sync_proxy_transforms(objects: Sequence[MeshObject], proxies: Optional[Sequence[MeshObject]]) -> List[MeshObject]:
    if proxies is None:
        return list(objects)
    synced = list(proxies)
    for p, obj in zip(synced, objects):
        p.position = np.asarray(obj.position, dtype=np.float32).copy()
        p.quaternion = np.asarray(obj.quaternion, dtype=np.float32).copy()
    return synced


def _commit_proxy_positions(objects: Sequence[MeshObject], work: Sequence[MeshObject], proxies: Optional[Sequence[MeshObject]]) -> None:
    if proxies is not None:
        for obj, p in zip(objects, work):
            obj.position = np.asarray(p.position, dtype=np.float32).copy()


_MIN_VECTOR_NORM = 1e-4
_DEFAULT_RELAX_DAMPING = 0.35


def relax_sdf_tangential(
    objects: Sequence[MeshObject],
    center: Sequence[float] = (0.0, 0.0, 0.0),
    target_overlap: float = -0.5,
    iterations: int = 4,
    max_step: float = 2.0,
    damping: float = _DEFAULT_RELAX_DAMPING,
    bbox_pad: float = 32.0,
    proxies: Optional[Sequence[MeshObject]] = None,
) -> None:
    """
    Relax objects tangentially around `center` using pairwise SDF contact checks,
    preserving radial distance and Z elevation. Negative `target_overlap` enforces clearance.
    """
    cx, cy = float(center[0]), float(center[1])
    work = _sync_proxy_transforms(objects, proxies)
    n = len(work)
    damp = float(np.clip(damping, 0.0, 1.0))
    for _ in range(max(1, int(iterations))):
        for i in range(n):
            for j in range(i + 1, n):
                a, b = work[i], work[j]
                pa = np.asarray(a.position, dtype=np.float64)
                pb = np.asarray(b.position, dtype=np.float64)
                if abs(pa[0] - pb[0]) > bbox_pad or abs(pa[1] - pb[1]) > bbox_pad:
                    continue
                pts_b = np.asarray(b.get_vertices(), dtype=np.float64)
                if len(pts_b) == 0:
                    continue
                min_d = float(np.min(a.signed_distance(pts_b)))
                if min_d >= -target_overlap:
                    continue
                va = np.array([pa[0] - cx, pa[1] - cy], dtype=np.float64)
                vb = np.array([pb[0] - cx, pb[1] - cy], dtype=np.float64)
                ra = float(np.hypot(va[0], va[1]))
                rb = float(np.hypot(vb[0], vb[1]))
                if ra < _MIN_VECTOR_NORM or rb < _MIN_VECTOR_NORM:
                    continue
                ta = np.array([-va[1] / ra, va[0] / ra], dtype=np.float64)
                tb = np.array([-vb[1] / rb, vb[0] / rb], dtype=np.float64)
                sign = 1.0 if float(np.dot(pb[:2] - pa[:2], ta)) >= 0.0 else -1.0
                shift = min(float(max_step), (-min_d - target_overlap) * damp)
                va_new = va - ta * (sign * shift)
                vb_new = vb + tb * (sign * shift)
                va_new = va_new * (ra / max(_MIN_VECTOR_NORM, float(np.hypot(va_new[0], va_new[1]))))
                vb_new = vb_new * (rb / max(_MIN_VECTOR_NORM, float(np.hypot(vb_new[0], vb_new[1]))))
                a.position = np.array([cx + va_new[0], cy + va_new[1], pa[2]], dtype=np.float32)
                b.position = np.array([cx + vb_new[0], cy + vb_new[1], pb[2]], dtype=np.float32)
    _commit_proxy_positions(objects, work, proxies)


def snuggle_radial_layer(
    inner_objects: Sequence[MeshObject],
    outer_objects: Sequence[MeshObject],
    center: Sequence[float] = (0.0, 0.0, 0.0),
    min_radius: float = 60.0,
    max_radius: float = 80.0,
    min_overlap: float = 0.3,
    max_overlap: float = 1.1,
    iterations: int = 5,
    max_step: float = 2.0,
    bbox_pad: float = 32.0,
    proxies_inner: Optional[Sequence[MeshObject]] = None,
    proxies_outer: Optional[Sequence[MeshObject]] = None,
) -> None:
    """
    Slide `inner_objects` radially toward `outer_objects` within `[min_radius, max_radius]`
    until each inner object achieves `[min_overlap, max_overlap]` mm SDF contact.
    """
    cx, cy = float(center[0]), float(center[1])
    work_in = _sync_proxy_transforms(inner_objects, proxies_inner)
    work_out = _sync_proxy_transforms(outer_objects, proxies_outer)
    mid_overlap = 0.5 * (min_overlap + max_overlap)

    for fh in work_in:
        for _ in range(max(1, int(iterations))):
            pf = np.asarray(fh.position, dtype=np.float64)
            rad_vec = np.array([pf[0] - cx, pf[1] - cy], dtype=np.float64)
            r_len = float(np.hypot(rad_vec[0], rad_vec[1]))
            if r_len < _MIN_VECTOR_NORM:
                break
            rad_dir = rad_vec / r_len
            pts_fh = np.asarray(fh.get_vertices(), dtype=np.float64)
            if len(pts_fh) == 0:
                break
            min_outer = float(np.inf)
            for o in work_out:
                po = o.position
                if abs(po[0] - pf[0]) > bbox_pad or abs(po[1] - pf[1]) > bbox_pad:
                    continue
                d_o = float(np.min(o.signed_distance(pts_fh)))
                if d_o < min_outer:
                    min_outer = d_o
            if min_outer > -min_overlap and r_len < max_radius:
                step = min(float(max_step), min_outer + mid_overlap, max_radius - r_len)
                fh.position = np.array([pf[0] + rad_dir[0] * step, pf[1] + rad_dir[1] * step, pf[2]], dtype=np.float32)
            elif min_outer < -max_overlap and r_len > min_radius:
                step = min(float(max_step), -min_outer - mid_overlap, r_len - min_radius)
                fh.position = np.array([pf[0] - rad_dir[0] * step, pf[1] - rad_dir[1] * step, pf[2]], dtype=np.float32)
            else:
                break
    _commit_proxy_positions(inner_objects, work_in, proxies_inner)


from .displacement import displace_mesh
from .subdivide import subdivide_mesh, tessellate_mesh


__all__ = [
    "linear_pattern",
    "circular_pattern",
    "mirror_object",
    "align_objects",
    "radial_frame_matrix",
    "radial_tilt",
    "radial_pattern",
    "relax_sdf_tangential",
    "snuggle_radial_layer",
    "subdivide_mesh",
    "tessellate_mesh",
    "displace_mesh",
]
