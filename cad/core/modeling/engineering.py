"""
Engineering Modeling Module: Standard Fastener Holes, Shelling, and Helical Threads.
Provides ISO/DIN metric fastener specifications, counterbore/countersink hole cutters,
watertight inward shelling for enclosures, and 3D printable parametric threads.
"""

from __future__ import annotations
import math
from enum import Enum
from typing import Dict, Any, Optional, Sequence, Tuple, Union
import numpy as np
import manifold3d
import trimesh
from scipy.spatial.transform import Rotation

try:
    from ..geometry.object import MeshObject
    from ..geometry.part import CADPart
    from ..common.constants import GEOMETRIC_TOLERANCE, MIN_FEATURE_SIZE
    from .features import Feature, to_manifold
except ImportError:
    from core.geometry.object import MeshObject
    from core.geometry.part import CADPart
    from core.common.constants import GEOMETRIC_TOLERANCE, MIN_FEATURE_SIZE
    from core.modeling.features import Feature, to_manifold


class HoleType(str, Enum):
    CLEARANCE = "clearance"
    BLIND = "blind"
    COUNTERBORE = "counterbore"
    COUNTERSINK = "countersink"
    TAPPED = "tapped"


class FastenerFit(str, Enum):
    CLOSE = "close"
    NORMAL = "normal"
    LOOSE = "loose"


# Standard ISO/DIN metric fastener specifications (in millimeters)
# ISO 4762 / DIN 912 (socket head cap screws), ISO 10642 / DIN 7991 (countersunk screws)
METRIC_FASTENERS: Dict[str, Dict[str, Any]] = {
    "M2": {
        "nominal_dia": 2.0,
        "pitch": 0.4,
        "tap_drill_dia": 1.6,
        "clearance_dia": {"close": 2.2, "normal": 2.4, "loose": 2.6},
        "cbore_dia": 4.4,
        "cbore_depth": 2.2,
        "csink_dia": 4.4,
        "csink_angle_deg": 90.0,
    },
    "M2.5": {
        "nominal_dia": 2.5,
        "pitch": 0.45,
        "tap_drill_dia": 2.05,
        "clearance_dia": {"close": 2.7, "normal": 2.9, "loose": 3.1},
        "cbore_dia": 5.0,
        "cbore_depth": 2.7,
        "csink_dia": 5.5,
        "csink_angle_deg": 90.0,
    },
    "M3": {
        "nominal_dia": 3.0,
        "pitch": 0.5,
        "tap_drill_dia": 2.5,
        "clearance_dia": {"close": 3.2, "normal": 3.4, "loose": 3.6},
        "cbore_dia": 6.0,
        "cbore_depth": 3.4,
        "csink_dia": 6.5,
        "csink_angle_deg": 90.0,
    },
    "M4": {
        "nominal_dia": 4.0,
        "pitch": 0.7,
        "tap_drill_dia": 3.3,
        "clearance_dia": {"close": 4.3, "normal": 4.5, "loose": 4.8},
        "cbore_dia": 8.0,
        "cbore_depth": 4.4,
        "csink_dia": 8.6,
        "csink_angle_deg": 90.0,
    },
    "M5": {
        "nominal_dia": 5.0,
        "pitch": 0.8,
        "tap_drill_dia": 4.2,
        "clearance_dia": {"close": 5.3, "normal": 5.5, "loose": 5.8},
        "cbore_dia": 10.0,
        "cbore_depth": 5.4,
        "csink_dia": 10.4,
        "csink_angle_deg": 90.0,
    },
    "M6": {
        "nominal_dia": 6.0,
        "pitch": 1.0,
        "tap_drill_dia": 5.0,
        "clearance_dia": {"close": 6.4, "normal": 6.6, "loose": 7.0},
        "cbore_dia": 11.5,
        "cbore_depth": 6.5,
        "csink_dia": 12.6,
        "csink_angle_deg": 90.0,
    },
    "M8": {
        "nominal_dia": 8.0,
        "pitch": 1.25,
        "tap_drill_dia": 6.8,
        "clearance_dia": {"close": 8.4, "normal": 9.0, "loose": 10.0},
        "cbore_dia": 15.0,
        "cbore_depth": 8.6,
        "csink_dia": 17.3,
        "csink_angle_deg": 90.0,
    },
    "M10": {
        "nominal_dia": 10.0,
        "pitch": 1.5,
        "tap_drill_dia": 8.5,
        "clearance_dia": {"close": 10.5, "normal": 11.0, "loose": 12.0},
        "cbore_dia": 18.0,
        "cbore_depth": 10.6,
        "csink_dia": 20.0,
        "csink_angle_deg": 90.0,
    },
}


def _align_vector_transform(
    source_dir: Sequence[float], target_dir: Sequence[float], position: Sequence[float]
) -> np.ndarray:
    """Compute 3x4 affine transformation matrix aligning source_dir to target_dir at position."""
    src = np.array(source_dir, dtype=np.float64)
    src_norm = np.linalg.norm(src)
    if src_norm < 1e-8:
        src = np.array([0.0, 0.0, -1.0])
    else:
        src = src / src_norm

    tgt = np.array(target_dir, dtype=np.float64)
    tgt_norm = np.linalg.norm(tgt)
    if tgt_norm < 1e-8:
        tgt = np.array([0.0, 0.0, -1.0])
    else:
        tgt = tgt / tgt_norm

    dot = float(np.clip(np.dot(src, tgt), -1.0, 1.0))
    if dot < -0.999999:
        # 180 degree flip
        ortho = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(src, ortho)
        axis = axis / np.linalg.norm(axis)
        rot_mat = Rotation.from_rotvec(axis * np.pi).as_matrix()
    elif dot > 0.999999:
        rot_mat = np.eye(3)
    else:
        axis = np.cross(src, tgt)
        axis = axis / np.linalg.norm(axis)
        angle = math.acos(dot)
        rot_mat = Rotation.from_rotvec(axis * angle).as_matrix()

    mat = np.zeros((3, 4), dtype=np.float64)
    mat[:3, :3] = rot_mat
    mat[:3, 3] = np.array(position, dtype=np.float64)
    return mat


def create_hole_tool(
    size: str = "M3",
    hole_type: Union[str, HoleType] = HoleType.CLEARANCE,
    depth: float = 10.0,
    position: Sequence[float] = (0.0, 0.0, 0.0),
    direction: Sequence[float] = (0.0, 0.0, -1.0),
    fit: Union[str, FastenerFit] = FastenerFit.NORMAL,
    diameter: Optional[float] = None,
    cbore_dia: Optional[float] = None,
    cbore_depth: Optional[float] = None,
    csink_dia: Optional[float] = None,
    csink_angle_deg: Optional[float] = None,
    circular_segments: int = 32,
    name: str = "HoleCutter",
) -> CADPart:
    """
    Generate an exact 3D boolean cutting solid for standard fastener holes.
    
    Args:
        size: Standard metric size ('M2', 'M2.5', 'M3', 'M4', 'M5', 'M6', 'M8', 'M10') or custom.
        hole_type: 'clearance', 'blind', 'counterbore', 'countersink', or 'tapped'.
        depth: Total depth of hole penetration along direction vector.
        position: Starting 3D center point of the hole opening on the part surface.
        direction: Direction vector pointing into the body (default (0, 0, -1)).
        fit: Fit tolerance ('normal', 'close', 'loose').
        diameter: Direct drill diameter override (if custom size).
        cbore_dia: Direct counterbore diameter override.
        cbore_depth: Direct counterbore depth override.
        csink_dia: Direct countersink diameter override.
        csink_angle_deg: Direct countersink angle override (default 90.0).
        circular_segments: Angular resolution of the cylindrical tool.
        name: Name of resulting cutter entity.
        
    Returns:
        Watertight CADPart representing the cutting body ready for boolean subtraction.
    """
    hole_type_str = str(hole_type).lower().replace("holetype.", "").strip()
    fit_str = str(fit).lower().replace("fastenerfit.", "").strip()
    depth = max(float(depth), MIN_FEATURE_SIZE)

    spec = METRIC_FASTENERS.get(size.upper(), METRIC_FASTENERS["M3"])
    
    # Resolve drill diameter
    if diameter is not None:
        drill_dia = float(diameter)
    elif hole_type_str in ("tapped", "tap"):
        drill_dia = float(spec["tap_drill_dia"])
    else:
        clearance_map = spec.get("clearance_dia", {"normal": 3.4})
        drill_dia = float(clearance_map.get(fit_str, clearance_map.get("normal", 3.4)))

    drill_r = max(drill_dia / 2.0, MIN_FEATURE_SIZE / 2.0)

    # In local tool space: origin (0, 0, 0) is entry, cutting penetrates along -Z.
    # Manifold cylinder(height, r_low, r_high) spans [0, height] along +Z.
    if hole_type_str in ("counterbore", "cbore"):
        cb_d = float(cbore_dia) if cbore_dia is not None else float(spec.get("cbore_dia", drill_dia * 1.8))
        cb_h = float(cbore_depth) if cbore_depth is not None else float(spec.get("cbore_depth", drill_dia * 1.0))
        cb_r = max(cb_d / 2.0, drill_r)
        cb_h = min(cb_h, depth * 0.9)

        # Counterbore head cylinder at [ -cb_h, 0 ] + small extension above surface to ensure clean cut
        margin = 0.05
        m_head = manifold3d.Manifold.cylinder(
            height=cb_h + margin,
            radius_low=cb_r,
            radius_high=cb_r,
            circular_segments=circular_segments,
        ).translate([0.0, 0.0, -cb_h])

        # Shaft cylinder at [ -depth, -cb_h ]
        shaft_h = depth - cb_h
        m_shaft = manifold3d.Manifold.cylinder(
            height=shaft_h,
            radius_low=drill_r,
            radius_high=drill_r,
            circular_segments=circular_segments,
        ).translate([0.0, 0.0, -depth])

        m_tool = m_head + m_shaft

    elif hole_type_str in ("countersink", "csink"):
        cs_d = float(csink_dia) if csink_dia is not None else float(spec.get("csink_dia", drill_dia * 2.0))
        cs_ang = float(csink_angle_deg) if csink_angle_deg is not None else float(spec.get("csink_angle_deg", 90.0))
        cs_r = max(cs_d / 2.0, drill_r)
        
        # Height of conical countersink: h = (r_cs - r_drill) / tan(angle / 2)
        half_ang_rad = math.radians(cs_ang / 2.0)
        cs_h = (cs_r - drill_r) / math.tan(half_ang_rad) if half_ang_rad > 0.01 else (cs_r - drill_r)
        cs_h = min(cs_h, depth * 0.9)

        # Cone segment at [ -cs_h, 0 ]: bottom radius at -cs_h is drill_r, top radius at 0 is cs_r
        m_cone = manifold3d.Manifold.cylinder(
            height=cs_h,
            radius_low=drill_r,
            radius_high=cs_r,
            circular_segments=circular_segments,
        ).translate([0.0, 0.0, -cs_h])

        # Shaft segment at [ -depth, -cs_h ]
        shaft_h = depth - cs_h
        m_shaft = manifold3d.Manifold.cylinder(
            height=shaft_h,
            radius_low=drill_r,
            radius_high=drill_r,
            circular_segments=circular_segments,
        ).translate([0.0, 0.0, -depth])

        # Small extra cylindrical cap above surface for clean cut
        margin = 0.05
        m_cap = manifold3d.Manifold.cylinder(
            height=margin,
            radius_low=cs_r,
            radius_high=cs_r,
            circular_segments=circular_segments,
        )

        m_tool = m_cone + m_shaft + m_cap

    else:
        # Standard clearance or blind cylindrical hole
        margin = 0.05
        m_tool = manifold3d.Manifold.cylinder(
            height=depth + margin,
            radius_low=drill_r,
            radius_high=drill_r,
            circular_segments=circular_segments,
        ).translate([0.0, 0.0, -depth])

    # Transform cutter to requested 3D position and direction
    aff_mat = _align_vector_transform(
        source_dir=[0.0, 0.0, -1.0], target_dir=direction, position=position
    )
    m_tool = m_tool.transform(aff_mat)
    
    mesh = m_tool.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    faces = np.asarray(mesh.tri_verts, dtype=np.int32)
    
    part = CADPart(name=name, vertices=verts, faces=faces)
    part.user_data = {
        "type": "HoleCutter",
        "size": size,
        "hole_type": hole_type_str,
        "depth": depth,
        "drill_diameter": drill_dia,
        "position": list(position),
        "direction": list(direction),
    }
    return part


class HoleFeature(Feature):
    """Parametric Fastener Hole Feature."""

    def __init__(
        self,
        name: str = "FastenerHole",
        size: str = "M3",
        hole_type: Union[str, HoleType] = HoleType.CLEARANCE,
        depth: float = 10.0,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        direction: Sequence[float] = (0.0, 0.0, -1.0),
        fit: Union[str, FastenerFit] = FastenerFit.NORMAL,
        **kwargs: Any,
    ):
        params = {
            "size": str(size),
            "hole_type": str(hole_type),
            "depth": float(depth),
            "position": [float(p) for p in position],
            "direction": [float(d) for d in direction],
            "fit": str(fit),
        }
        params.update(kwargs)
        super().__init__(name=name, feature_type="Hole", parameters=params)

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if current_body is None or len(current_body.faces) == 0:
            return CADPart(name=self.name)

        cutter = create_hole_tool(
            size=self.parameters["size"],
            hole_type=self.parameters["hole_type"],
            depth=self.parameters["depth"],
            position=self.parameters["position"],
            direction=self.parameters["direction"],
            fit=self.parameters.get("fit", "normal"),
            diameter=self.parameters.get("diameter"),
            cbore_dia=self.parameters.get("cbore_dia"),
            cbore_depth=self.parameters.get("cbore_depth"),
            csink_dia=self.parameters.get("csink_dia"),
            csink_angle_deg=self.parameters.get("csink_angle_deg"),
            name=f"{self.name}_Cutter",
        )

        from .features import mesh_boolean
        return mesh_boolean("cut", current_body, cutter, name=current_body.name)


def create_shell(
    body: MeshObject,
    thickness: float = 2.0,
    open_face_dir: Optional[Sequence[float]] = None,
    name: Optional[str] = None,
) -> CADPart:
    """
    Hollow out a solid mesh inward by a specified wall thickness.
    
    Args:
        body: The input solid CADPart or MeshObject to shell.
        thickness: Desired shell wall thickness in mm (must be positive).
        open_face_dir: Optional 3D direction vector pointing out through the open face
                       (e.g. (0, 0, 1) for an open-top electronics enclosure).
                       If None, creates a completely hollow enclosed body.
        name: Name of resulting shelled CADPart.
        
    Returns:
        Watertight, 2-manifold shelled CADPart.
    """
    thickness = max(float(thickness), MIN_FEATURE_SIZE)
    part_name = name or f"{body.name}_Shelled"
    
    verts = np.asarray(body.vertices, dtype=np.float64)
    faces = np.asarray(body.faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        empty_res = CADPart(name=part_name)
        empty_res._vertices = np.empty((0, 3), dtype=np.float32)
        empty_res._faces = np.empty((0, 3), dtype=np.int32)
        empty_res._mesh_cached = True
        return empty_res

    tm_outer = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    v = tm_outer.vertices.copy()
    f = tm_outer.faces.copy()
    vn = tm_outer.vertex_normals.copy()

    in_v = v.copy()
    if open_face_dir is not None:
        open_d = np.array(open_face_dir, dtype=np.float64)
        norm_d = np.linalg.norm(open_d)
        if norm_d > 1e-6:
            open_d = open_d / norm_d
            dots = np.dot(vn, open_d)
            # Faces/vertices aligned with open direction are projected outward to cut the opening cleanly
            mask_open = dots > 0.4
            in_v[~mask_open] -= vn[~mask_open] * thickness
            in_v[mask_open] += open_d * (thickness * 2.0)
        else:
            in_v -= vn * thickness
    else:
        in_v -= vn * thickness

    m_out = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(v, dtype=np.float32),
        tri_verts=np.ascontiguousarray(f, dtype=np.uint32)
    ))
    m_in = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(in_v, dtype=np.float32),
        tri_verts=np.ascontiguousarray(f, dtype=np.uint32)
    ))

    m_shelled = m_out - m_in
    res = m_shelled.to_mesh()
    
    out_verts = np.asarray(res.vert_properties[:, :3], dtype=np.float32)
    out_faces = np.asarray(res.tri_verts, dtype=np.int32)
    
    part = CADPart(name=part_name, vertices=out_verts, faces=out_faces, base_object=body)
    part.user_data = {
        "type": "ShelledBody",
        "thickness": thickness,
        "open_face_dir": list(open_face_dir) if open_face_dir is not None else None,
    }
    return part


class ShellFeature(Feature):
    """Parametric Inward Shelling Feature."""

    def __init__(
        self,
        name: str = "Shell",
        thickness: float = 2.0,
        open_face_dir: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ):
        params = {
            "thickness": float(thickness),
            "open_face_dir": [float(d) for d in open_face_dir] if open_face_dir is not None else None,
        }
        params.update(kwargs)
        super().__init__(name=name, feature_type="Shell", parameters=params)

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if current_body is None or len(current_body.faces) == 0:
            return CADPart(name=self.name)
        return create_shell(
            body=current_body,
            thickness=self.parameters["thickness"],
            open_face_dir=self.parameters.get("open_face_dir"),
            name=current_body.name,
        )


def create_metric_thread(
    nominal_dia: float = 6.0,
    pitch: float = 1.0,
    length: float = 10.0,
    internal: bool = False,
    clearance: float = 0.15,
    sections_per_turn: int = 32,
    name: str = "MetricThread",
) -> CADPart:
    """
    Generate an exact, 3D printable parametric metric thread (ISO 60° triangular profile).
    
    Args:
        nominal_dia: Major diameter of the bolt/screw in mm (e.g. 6.0 for M6).
        pitch: Thread pitch in mm (distance traveled per turn, e.g. 1.0 for M6).
        length: Total threaded length in mm along the Z axis.
        internal: If True, models a female/internal thread cutter dilated by clearance.
        clearance: Radial tolerance offset for 3D printed fit (default 0.15 mm).
        sections_per_turn: Angular mesh resolution per 360-degree turn.
        name: Name of resulting entity.
        
    Returns:
        Watertight CADPart ready for printing or boolean operations.
    """
    pitch = max(float(pitch), MIN_FEATURE_SIZE)
    length = max(float(length), pitch)
    nominal_dia = max(float(nominal_dia), pitch * 1.5)
    
    h_depth = 0.54127 * pitch  # standard 5/8 * H thread engagement depth
    
    if internal:
        r_maj = (nominal_dia / 2.0) + clearance
        r_min = r_maj - h_depth
    else:
        r_maj = nominal_dia / 2.0
        r_min = r_maj - h_depth

    turns = length / pitch
    n_pts = max(int(turns * sections_per_turn), 16)

    thetas = np.linspace(0.0, 2.0 * np.pi * turns, n_pts, endpoint=True)
    zs = (thetas / (2.0 * np.pi)) * pitch

    verts = []
    # Build strip of quads / triangles
    for i in range(n_pts):
        th = thetas[i]
        z0 = zs[i]
        cos_t, sin_t = np.cos(th), np.sin(th)
        # 3 points defining triangular thread tooth: lower root, crest, upper root
        p_bot = np.array([r_min * cos_t, r_min * sin_t, z0 - 0.45 * pitch], dtype=np.float32)
        p_mid = np.array([r_maj * cos_t, r_maj * sin_t, z0], dtype=np.float32)
        p_top = np.array([r_min * cos_t, r_min * sin_t, z0 + 0.45 * pitch], dtype=np.float32)
        p_core = np.array([0.0, 0.0, z0], dtype=np.float32)
        verts.extend([p_bot, p_mid, p_top, p_core])

    verts_arr = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(n_pts - 1):
        i0 = i * 4
        i1 = (i + 1) * 4
        # Flank 1: lower root to crest
        faces.append([i0 + 0, i1 + 0, i1 + 1])
        faces.append([i0 + 0, i1 + 1, i0 + 1])
        # Flank 2: crest to upper root
        faces.append([i0 + 1, i1 + 1, i1 + 2])
        faces.append([i0 + 1, i1 + 2, i0 + 2])
        # Inner closure to core axis
        faces.append([i0 + 2, i1 + 2, i1 + 3])
        faces.append([i0 + 2, i1 + 3, i0 + 3])
        faces.append([i0 + 3, i1 + 3, i1 + 0])
        faces.append([i0 + 3, i1 + 0, i0 + 0])

    # End caps
    faces.append([0, 1, 2])
    faces.append([0, 2, 3])
    e = (n_pts - 1) * 4
    faces.append([e + 0, e + 2, e + 1])
    faces.append([e + 0, e + 3, e + 2])

    faces_arr = np.array(faces, dtype=np.uint32)

    m_ribbon = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(verts_arr, dtype=np.float32),
        tri_verts=np.ascontiguousarray(faces_arr, dtype=np.uint32)
    ))

    # Cylindrical core body
    core_cylinder = manifold3d.Manifold.cylinder(
        height=length,
        radius_low=r_min,
        radius_high=r_min,
        circular_segments=max(sections_per_turn, 32),
    )

    m_thread = core_cylinder + m_ribbon
    mesh = m_thread.to_mesh()

    out_verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    out_faces = np.asarray(mesh.tri_verts, dtype=np.int32)

    part = CADPart(name=name, vertices=out_verts, faces=out_faces)
    part.user_data = {
        "type": "MetricThread",
        "nominal_dia": nominal_dia,
        "pitch": pitch,
        "length": length,
        "internal": internal,
    }
    return part


__all__ = [
    "HoleType",
    "FastenerFit",
    "METRIC_FASTENERS",
    "create_hole_tool",
    "HoleFeature",
    "create_shell",
    "ShellFeature",
    "create_metric_thread",
]

