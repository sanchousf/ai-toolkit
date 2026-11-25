"""
FBX (Filmbox) 3D Model Exporter and Loader Engine.
Provides pure-Python, zero-external-dependency export and import for Autodesk FBX files
(both Binary FBX 7.1-7.7 and ASCII FBX).
Supports single meshes, multi-body parts, hierarchical assemblies, unit scaling,
component transforms, and RGBA materials/colors.
"""

from __future__ import annotations
import io
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Union, Optional, List, Dict, Tuple, Any, Sequence
import numpy as np

from ..geometry.object import MeshObject, ObjectGroup
from ..geometry.part import CADPart
from ..geometry.transform import (
    combine_transforms,
    compose_transform_matrix,
    matrix_to_euler,
)
from ..common.errors import CADDomainError
from ..common.color import normalize_color


FBX_BINARY_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
FBX_DEFAULT_VERSION = 7400

# Unit conversion factors to millimeters (standard CAD internal unit).
# Note: FBX native UnitScaleFactor=1.0 corresponds to 1 centimeter (10 mm).
UNIT_TO_MM: Dict[str, float] = {
    "millimeter": 1.0,
    "millimeters": 1.0,
    "mm": 1.0,
    "micron": 0.001,
    "microns": 0.001,
    "micrometer": 0.001,
    "micrometers": 0.001,
    "centimeter": 10.0,
    "centimeters": 10.0,
    "cm": 10.0,
    "meter": 1000.0,
    "meters": 1000.0,
    "m": 1000.0,
    "inch": 25.4,
    "inches": 25.4,
    "in": 25.4,
    "foot": 304.8,
    "feet": 304.8,
    "ft": 304.8,
}


def _unit_scale_factor_for_unit(unit: str) -> float:
    """Return FBX UnitScaleFactor (where 1.0 == 1 cm == 10 mm) for a unit name."""
    u = unit.lower().strip()
    mm_per_unit = UNIT_TO_MM.get(u, 1.0)
    return mm_per_unit / 10.0


def _decompose_matrix(M: np.ndarray) -> Tuple[List[float], List[float], List[float]]:
    """Decompose a 4x4 affine matrix into (translation, euler_xyz_deg, scale)."""
    mat = np.asarray(M, dtype=np.float64)
    if mat.shape != (4, 4):
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    tx, ty, tz = float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])
    sx = float(np.linalg.norm(mat[:3, 0]))
    sy = float(np.linalg.norm(mat[:3, 1]))
    sz = float(np.linalg.norm(mat[:3, 2]))
    if sx < 1e-12:
        sx = 1.0
    if sy < 1e-12:
        sy = 1.0
    if sz < 1e-12:
        sz = 1.0

    rot_mat = np.eye(3, dtype=np.float64)
    rot_mat[:, 0] = mat[:3, 0] / sx
    rot_mat[:, 1] = mat[:3, 1] / sy
    rot_mat[:, 2] = mat[:3, 2] / sz
    if np.linalg.det(rot_mat) < 0:
        sx = -sx
        rot_mat[:, 0] = -rot_mat[:, 0]

    rx, ry, rz = matrix_to_euler(rot_mat, order="XYZ", degrees=True)
    return [tx, ty, tz], [float(rx), float(ry), float(rz)], [sx, sy, sz]


def _color_to_rgba_float(color: Any) -> Tuple[float, float, float, float]:
    """Convert any color representation to normalized (r, g, b, a) floats in [0, 1]."""
    if color is None:
        return (64.0 / 255.0, 150.0 / 255.0, 240.0 / 255.0, 1.0)
    norm = normalize_color(color, default=(64, 150, 240, 255))
    return (
        float(norm[0]) / 255.0,
        float(norm[1]) / 255.0,
        float(norm[2]) / 255.0,
        float(norm[3]) / 255.0,
    )


def _rgba_float_to_int(r: float, g: float, b: float, a: float = 1.0) -> Tuple[int, int, int, int]:
    """Convert normalized RGBA floats in [0, 1] to 0-255 integer tuple."""
    return (
        int(max(0, min(255, round(float(r) * 255.0)))),
        int(max(0, min(255, round(float(g) * 255.0)))),
        int(max(0, min(255, round(float(b) * 255.0)))),
        int(max(0, min(255, round(float(a) * 255.0)))),
    )


# ==============================================================================
# Internal Node Tree Representation for FBX
# ==============================================================================

class _FBXNode:
    """Lightweight representation of an FBX document node."""

    __slots__ = ("name", "properties", "children", "force_block")

    def __init__(
        self,
        name: str,
        properties: Optional[List[Tuple[str, Any]]] = None,
        children: Optional[List["_FBXNode"]] = None,
        force_block: bool = False,
    ) -> None:
        self.name = name
        self.properties: List[Tuple[str, Any]] = properties if properties is not None else []
        self.children: List[_FBXNode] = children if children is not None else []
        self.force_block = force_block

    def add(
        self,
        name: str,
        *props: Tuple[str, Any],
        force_block: bool = False,
    ) -> "_FBXNode":
        node = _FBXNode(name, list(props), force_block=force_block)
        self.children.append(node)
        return node

    def find_all(self, name: str) -> List["_FBXNode"]:
        return [c for c in self.children if c.name == name]

    def find_first(self, name: str) -> Optional["_FBXNode"]:
        for c in self.children:
            if c.name == name:
                return c
        return None


# ==============================================================================
# Scene Flattening / Collection
# ==============================================================================

def _collect_fbx_meshes(
    model: Any,
    parent_transform: Optional[np.ndarray] = None,
    name_prefix: str = "",
) -> List[Dict[str, Any]]:
    """
    Collect leaf mesh items from a MeshObject, CADPart, ObjectGroup, or trimesh object.
    Each item is a dict with: name, vertices (Nx3), faces (Mx3), transform (4x4), color.
    """
    items: List[Dict[str, Any]] = []

    if model is None:
        return items

    # Handle trimesh.Scene
    if hasattr(model, "geometry") and hasattr(model, "graph") and isinstance(getattr(model, "geometry", None), dict):
        for geom_name, geom in model.geometry.items():
            if len(getattr(geom, "faces", [])) == 0:
                continue
            tf = np.eye(4, dtype=np.float64)
            try:
                m, _ = model.graph.get(geom_name)
                if m is not None:
                    tf = np.asarray(m, dtype=np.float64)
            except Exception:
                pass
            if parent_transform is not None:
                tf = combine_transforms(parent_transform, tf)
            color = None
            if hasattr(geom, "visual") and hasattr(geom.visual, "main_color") and geom.visual.main_color is not None:
                color = normalize_color(geom.visual.main_color, default=None)
            items.append({
                "name": str(geom_name),
                "vertices": np.asarray(geom.vertices, dtype=np.float64),
                "faces": np.asarray(geom.faces, dtype=np.int32),
                "transform": tf,
                "color": color,
            })
        return items

    # Handle trimesh.Trimesh
    if hasattr(model, "vertices") and hasattr(model, "faces") and not hasattr(model, "get_vertices"):
        verts = np.asarray(model.vertices, dtype=np.float64)
        faces = np.asarray(model.faces, dtype=np.int32)
        if len(verts) > 0 and len(faces) > 0:
            color = None
            if hasattr(model, "visual") and hasattr(model.visual, "main_color") and model.visual.main_color is not None:
                color = normalize_color(model.visual.main_color, default=None)
            items.append({
                "name": name_prefix or "Mesh",
                "vertices": verts,
                "faces": faces,
                "transform": parent_transform if parent_transform is not None else np.eye(4, dtype=np.float64),
                "color": color,
            })
        return items

    # Handle SDFGroup or cached merged group
    if hasattr(model, "_op") or (
        hasattr(model, "_mesh_cached")
        and getattr(model, "_vertices", None) is not None
        and len(getattr(model, "_vertices", [])) > 0
    ):
        verts = np.asarray(model.get_vertices(None), dtype=np.float64)
        faces = np.asarray(model.get_faces(), dtype=np.int32)
        if len(verts) > 0 and len(faces) > 0:
            local_tf = model.get_transform_matrix() if hasattr(model, "get_transform_matrix") else np.eye(4, dtype=np.float64)
            tf = combine_transforms(parent_transform, local_tf) if parent_transform is not None else local_tf
            items.append({
                "name": getattr(model, "name", None) or name_prefix or "Mesh",
                "vertices": verts,
                "faces": faces,
                "transform": np.asarray(tf, dtype=np.float64),
                "color": getattr(model, "color", None),
            })
        return items

    # Handle ObjectGroup / CADAssembly / hierarchical containers
    if isinstance(model, ObjectGroup) or (hasattr(model, "children") and len(getattr(model, "children", [])) > 0):
        child_M = model.get_child_transform(parent_transform) if hasattr(model, "get_child_transform") else parent_transform
        grp_name = getattr(model, "name", None) or name_prefix
        for idx, child in enumerate(getattr(model, "children", [])):
            if child is None:
                continue
            c_name = getattr(child, "name", None) or f"{grp_name}_{idx + 1}"
            items.extend(_collect_fbx_meshes(child, parent_transform=child_M, name_prefix=c_name))
        return items

    # Handle single MeshObject / CADPart
    verts = np.asarray(model.get_vertices(None), dtype=np.float64)
    faces = np.asarray(model.get_faces(), dtype=np.int32)
    if len(verts) > 0 and len(faces) > 0:
        local_tf = model.get_transform_matrix() if hasattr(model, "get_transform_matrix") else np.eye(4, dtype=np.float64)
        tf = combine_transforms(parent_transform, local_tf) if parent_transform is not None else local_tf
        items.append({
            "name": getattr(model, "name", None) or name_prefix or "Mesh",
            "vertices": verts,
            "faces": faces,
            "transform": np.asarray(tf, dtype=np.float64),
            "color": getattr(model, "color", None),
        })
    return items


# ==============================================================================
# FBX Document Builder
# ==============================================================================

def _build_fbx_document(
    model: Any,
    unit: str = "mm",
    compress: bool = True,
) -> List[_FBXNode]:
    """Build top-level FBX node tree for a CAD model or assembly."""
    mesh_items = _collect_fbx_meshes(model)
    unit_scale = _unit_scale_factor_for_unit(unit)

    # 1. FBXHeaderExtension
    header = _FBXNode("FBXHeaderExtension", force_block=True)
    header.add("FBXHeaderVersion", ("I", 1003))
    header.add("FBXVersion", ("I", FBX_DEFAULT_VERSION))
    header.add("EncryptionType", ("I", 0))
    ts = header.add("CreationTimeStamp", force_block=True)
    ts.add("Version", ("I", 1000))
    ts.add("Year", ("I", 2026))
    ts.add("Month", ("I", 1))
    ts.add("Day", ("I", 1))
    ts.add("Hour", ("I", 0))
    ts.add("Minute", ("I", 0))
    ts.add("Second", ("I", 0))
    ts.add("Millisecond", ("I", 0))
    header.add("Creator", ("S", "AI-Toolkit CAD Engine"))

    # 2. GlobalSettings
    gs = _FBXNode("GlobalSettings", force_block=True)
    gs.add("Version", ("I", 1000))
    gs_props = gs.add("Properties70", force_block=True)
    gs_props.add("P", ("S", "UpAxis"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 2))
    gs_props.add("P", ("S", "UpAxisSign"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 1))
    gs_props.add("P", ("S", "FrontAxis"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 1))
    gs_props.add("P", ("S", "FrontAxisSign"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 1))
    gs_props.add("P", ("S", "CoordAxis"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 0))
    gs_props.add("P", ("S", "CoordAxisSign"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 1))
    gs_props.add("P", ("S", "OriginalUpAxis"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 2))
    gs_props.add("P", ("S", "OriginalUpAxisSign"), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", 1))
    gs_props.add("P", ("S", "UnitScaleFactor"), ("S", "double"), ("S", "Number"), ("S", ""), ("D", float(unit_scale)))
    gs_props.add("P", ("S", "OriginalUnitScaleFactor"), ("S", "double"), ("S", "Number"), ("S", ""), ("D", float(unit_scale)))

    # 3. Documents & References
    docs = _FBXNode("Documents", force_block=True)
    docs.add("Count", ("I", 1))
    doc = docs.add("Document", ("L", 1000001), ("S", ""), ("S", "Scene"), force_block=True)
    doc_props = doc.add("Properties70", force_block=True)
    doc_props.add("P", ("S", "SourceObject"), ("S", "object"), ("S", ""), ("S", ""))
    doc_props.add("P", ("S", "ActiveAnimStackName"), ("S", "KString"), ("S", ""), ("S", ""))
    doc.add("RootNode", ("L", 0))

    refs = _FBXNode("References", force_block=True)

    # 4. Definitions
    n_items = len(mesh_items)
    defs = _FBXNode("Definitions", force_block=True)
    defs.add("Version", ("I", 100))
    defs.add("Count", ("I", 1 + 3 * n_items))

    ot_gs = defs.add("ObjectType", ("S", "GlobalSettings"), force_block=True)
    ot_gs.add("Count", ("I", 1))

    if n_items > 0:
        ot_geom = defs.add("ObjectType", ("S", "Geometry"), force_block=True)
        ot_geom.add("Count", ("I", n_items))

        ot_model = defs.add("ObjectType", ("S", "Model"), force_block=True)
        ot_model.add("Count", ("I", n_items))

        ot_mat = defs.add("ObjectType", ("S", "Material"), force_block=True)
        ot_mat.add("Count", ("I", n_items))

    # 5. Objects & Connections
    objs = _FBXNode("Objects", force_block=True)
    conns = _FBXNode("Connections", force_block=True)

    next_id = 2000000
    for idx, item in enumerate(mesh_items):
        geom_id = next_id
        model_id = next_id + 1
        mat_id = next_id + 2
        next_id += 10

        obj_name = str(item.get("name") or f"Mesh_{idx + 1}")
        verts = np.asarray(item["vertices"], dtype=np.float64)
        faces = np.asarray(item["faces"], dtype=np.int32)
        tf = np.asarray(item["transform"], dtype=np.float64)
        r, g, b, a = _color_to_rgba_float(item.get("color"))

        # Geometry node
        geom_node = objs.add(
            "Geometry",
            ("L", geom_id),
            ("S", f"{obj_name}\x00\x01Geometry"),
            ("S", "Mesh"),
            force_block=True,
        )
        geom_node.add("Vertices", ("d", (verts.reshape(-1), compress)))

        # PolygonVertexIndex: last vertex index of each triangle is bitwise-negated (~idx)
        poly_idx = faces.copy().astype(np.int32)
        if len(poly_idx) > 0:
            poly_idx[:, -1] = ~poly_idx[:, -1]
        geom_node.add("PolygonVertexIndex", ("i", (poly_idx.reshape(-1), compress)))
        geom_node.add("GeometryVersion", ("I", 124))

        # Compute vertex normals for clean shading in external tools
        if len(verts) > 0 and len(faces) > 0:
            v0 = verts[faces[:, 0]]
            v1 = verts[faces[:, 1]]
            v2 = verts[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            vn = np.zeros_like(verts)
            np.add.at(vn, faces[:, 0], fn)
            np.add.at(vn, faces[:, 1], fn)
            np.add.at(vn, faces[:, 2], fn)
            norms = np.linalg.norm(vn, axis=1, keepdims=True)
            norms = np.where(norms < 1e-12, 1.0, norms)
            vn = vn / norms

            le_norm = geom_node.add("LayerElementNormal", ("I", 0), force_block=True)
            le_norm.add("Version", ("I", 101))
            le_norm.add("Name", ("S", ""))
            le_norm.add("MappingInformationType", ("S", "ByVertice"))
            le_norm.add("ReferenceInformationType", ("S", "Direct"))
            le_norm.add("Normals", ("d", (vn.reshape(-1), compress)))

        # LayerElementMaterial
        le_mat = geom_node.add("LayerElementMaterial", ("I", 0), force_block=True)
        le_mat.add("Version", ("I", 101))
        le_mat.add("Name", ("S", ""))
        le_mat.add("MappingInformationType", ("S", "AllSame"))
        le_mat.add("ReferenceInformationType", ("S", "IndexToDirect"))
        le_mat.add("Materials", ("i", (np.array([0], dtype=np.int32), compress)))

        layer = geom_node.add("Layer", ("I", 0), force_block=True)
        layer.add("Version", ("I", 100))
        if len(verts) > 0 and len(faces) > 0:
            le1 = layer.add("LayerElement", force_block=True)
            le1.add("Type", ("S", "LayerElementNormal"))
            le1.add("TypedIndex", ("I", 0))
        le2 = layer.add("LayerElement", force_block=True)
        le2.add("Type", ("S", "LayerElementMaterial"))
        le2.add("TypedIndex", ("I", 0))

        # Model node
        trans, rot_deg, scl = _decompose_matrix(tf)
        model_node = objs.add(
            "Model",
            ("L", model_id),
            ("S", f"{obj_name}\x00\x01Model"),
            ("S", "Mesh"),
            force_block=True,
        )
        model_node.add("Version", ("I", 232))
        m_props = model_node.add("Properties70", force_block=True)
        m_props.add("P", ("S", "RotationActive"), ("S", "bool"), ("S", ""), ("S", ""), ("I", 1))
        m_props.add("P", ("S", "RotationOrder"), ("S", "enum"), ("S", ""), ("S", ""), ("I", 0))
        m_props.add("P", ("S", "Lcl Translation"), ("S", "Lcl Translation"), ("S", ""), ("S", "A"), ("D", trans[0]), ("D", trans[1]), ("D", trans[2]))
        m_props.add("P", ("S", "Lcl Rotation"), ("S", "Lcl Rotation"), ("S", ""), ("S", "A"), ("D", rot_deg[0]), ("D", rot_deg[1]), ("D", rot_deg[2]))
        m_props.add("P", ("S", "Lcl Scaling"), ("S", "Lcl Scaling"), ("S", ""), ("S", "A"), ("D", scl[0]), ("D", scl[1]), ("D", scl[2]))
        model_node.add("Shading", ("C", 1))
        model_node.add("Culling", ("S", "CullingOff"))

        # Material node
        mat_node = objs.add(
            "Material",
            ("L", mat_id),
            ("S", f"{obj_name}_Mat\x00\x01Material"),
            ("S", ""),
            force_block=True,
        )
        mat_node.add("Version", ("I", 102))
        mat_node.add("ShadingModel", ("S", "phong"))
        mat_node.add("MultiLayer", ("I", 0))
        mat_props = mat_node.add("Properties70", force_block=True)
        mat_props.add("P", ("S", "DiffuseColor"), ("S", "Color"), ("S", ""), ("S", "A"), ("D", r), ("D", g), ("D", b))
        mat_props.add("P", ("S", "DiffuseFactor"), ("S", "Number"), ("S", ""), ("S", "A"), ("D", 1.0))
        mat_props.add("P", ("S", "Opacity"), ("S", "Number"), ("S", ""), ("S", "A"), ("D", a))
        mat_props.add("P", ("S", "TransparencyFactor"), ("S", "Number"), ("S", ""), ("S", "A"), ("D", 1.0 - a))

        # Connections
        conns.add("C", ("S", "OO"), ("L", model_id), ("L", 0))
        conns.add("C", ("S", "OO"), ("L", geom_id), ("L", model_id))
        conns.add("C", ("S", "OO"), ("L", mat_id), ("L", model_id))

    return [header, gs, docs, refs, defs, objs, conns]


# ==============================================================================
# Binary FBX Serializer & Parser
# ==============================================================================

def _encode_binary_property(ptype: str, val: Any) -> bytes:
    """Encode a single FBX binary property."""
    code = ptype.encode("ascii")
    if ptype == "Y":
        return code + struct.pack("<h", int(val))
    elif ptype == "C":
        return code + struct.pack("<B", 1 if val else 0)
    elif ptype == "I":
        return code + struct.pack("<i", int(val))
    elif ptype == "F":
        return code + struct.pack("<f", float(val))
    elif ptype == "D":
        return code + struct.pack("<d", float(val))
    elif ptype == "L":
        return code + struct.pack("<q", int(val))
    elif ptype == "S":
        raw = str(val).encode("utf-8")
        return code + struct.pack("<I", len(raw)) + raw
    elif ptype == "R":
        raw = bytes(val)
        return code + struct.pack("<I", len(raw)) + raw
    elif ptype in ("f", "d", "l", "i", "b"):
        arr_data, use_compress = val
        dtype_map = {
            "f": "<f4",
            "d": "<f8",
            "l": "<i8",
            "i": "<i4",
            "b": "<u1",
        }
        np_arr = np.asarray(arr_data, dtype=dtype_map[ptype])
        raw = np_arr.tobytes()
        arr_len = int(np_arr.size)
        if use_compress and len(raw) > 0:
            payload = zlib.compress(raw)
            encoding = 1
        else:
            payload = raw
            encoding = 0
        return code + struct.pack("<III", arr_len, encoding, len(payload)) + payload
    raise ValueError(f"Unsupported FBX property type: {ptype}")


def _write_binary_node(buf: io.BytesIO, node: _FBXNode) -> None:
    """Recursively serialize an _FBXNode in FBX 7.4 binary format."""
    start_pos = buf.tell()
    name_bytes = node.name.encode("utf-8")
    prop_bytes = b"".join(_encode_binary_property(pt, pv) for pt, pv in node.properties)

    # Placeholder 13-byte node header (EndOffset, NumProps, PropListLen, NameLen)
    buf.write(b"\x00" * 13)
    buf.write(name_bytes)
    buf.write(prop_bytes)

    if node.children or node.force_block:
        for child in node.children:
            _write_binary_node(buf, child)
        # 13-byte null sentinel terminating child list
        buf.write(b"\x00" * 13)

    end_pos = buf.tell()
    buf.seek(start_pos)
    buf.write(struct.pack("<IIIB", end_pos, len(node.properties), len(prop_bytes), len(name_bytes)))
    buf.seek(end_pos)


def _serialize_fbx_binary(nodes: List[_FBXNode]) -> bytes:
    """Serialize top-level FBX nodes into a complete Binary FBX 7.4 byte buffer."""
    buf = io.BytesIO()
    buf.write(FBX_BINARY_MAGIC)
    buf.write(struct.pack("<I", FBX_DEFAULT_VERSION))

    for node in nodes:
        _write_binary_node(buf, node)

    # Top-level null sentinel
    buf.write(b"\x00" * 13)
    return buf.getvalue()


def _decode_binary_property(data: bytes, offset: int) -> Tuple[Tuple[str, Any], int]:
    """Decode one property from binary FBX buffer starting at offset."""
    ptype = chr(data[offset])
    offset += 1

    if ptype == "Y":
        val, = struct.unpack_from("<h", data, offset)
        return (ptype, val), offset + 2
    elif ptype == "C":
        val, = struct.unpack_from("<B", data, offset)
        return (ptype, bool(val)), offset + 1
    elif ptype == "I":
        val, = struct.unpack_from("<i", data, offset)
        return (ptype, val), offset + 4
    elif ptype == "F":
        val, = struct.unpack_from("<f", data, offset)
        return (ptype, val), offset + 4
    elif ptype == "D":
        val, = struct.unpack_from("<d", data, offset)
        return (ptype, val), offset + 8
    elif ptype == "L":
        val, = struct.unpack_from("<q", data, offset)
        return (ptype, val), offset + 8
    elif ptype == "S":
        length, = struct.unpack_from("<I", data, offset)
        offset += 4
        s = data[offset : offset + length].decode("utf-8", errors="replace")
        return (ptype, s), offset + length
    elif ptype == "R":
        length, = struct.unpack_from("<I", data, offset)
        offset += 4
        r = data[offset : offset + length]
        return (ptype, r), offset + length
    elif ptype in ("f", "d", "l", "i", "b"):
        arr_len, encoding, comp_len = struct.unpack_from("<III", data, offset)
        offset += 12
        payload = data[offset : offset + comp_len]
        offset += comp_len
        if encoding == 1:
            payload = zlib.decompress(payload)
        dtype_map = {
            "f": "<f4",
            "d": "<f8",
            "l": "<i8",
            "i": "<i4",
            "b": "<u1",
        }
        arr = np.frombuffer(payload, dtype=dtype_map[ptype], count=arr_len).copy()
        return (ptype, arr), offset

    raise ValueError(f"Unknown FBX binary property type '{ptype}' at offset {offset - 1}")


def _parse_binary_nodes(
    data: bytes,
    offset: int,
    end_limit: int,
    is_64bit: bool,
) -> Tuple[List[_FBXNode], int]:
    """Parse sibling binary FBX nodes until null sentinel or end_limit."""
    nodes: List[_FBXNode] = []
    null_size = 25 if is_64bit else 13
    hdr_fmt = "<QQQB" if is_64bit else "<IIIB"

    while offset + null_size <= end_limit:
        end_offset, num_props, prop_list_len, name_len = struct.unpack_from(hdr_fmt, data, offset)
        offset += null_size

        # Null record signals end of current block
        if end_offset == 0 and num_props == 0 and prop_list_len == 0 and name_len == 0:
            break

        name = data[offset : offset + name_len].decode("utf-8", errors="replace")
        offset += name_len

        props: List[Tuple[str, Any]] = []
        prop_end = offset + prop_list_len
        for _ in range(num_props):
            p, offset = _decode_binary_property(data, offset)
            props.append(p)
        offset = prop_end

        children: List[_FBXNode] = []
        if offset < end_offset:
            children, offset = _parse_binary_nodes(data, offset, end_offset, is_64bit)

        offset = end_offset
        nodes.append(_FBXNode(name, props, children))

    return nodes, offset


def _parse_fbx_binary(data: bytes) -> List[_FBXNode]:
    """Parse a Binary FBX buffer into top-level _FBXNode list."""
    if not data.startswith(FBX_BINARY_MAGIC):
        raise ValueError("Not a valid Binary FBX file (missing Kaydara magic header).")
    if len(data) < 27:
        raise ValueError("Truncated Binary FBX file.")
    version, = struct.unpack_from("<I", data, 23)
    if version < 7100:
        raise ValueError(f"Unsupported legacy Binary FBX version {version} (< 7100).")
    is_64bit = version >= 7500
    nodes, _ = _parse_binary_nodes(data, 27, len(data), is_64bit)
    return nodes


# ==============================================================================
# ASCII FBX Serializer & Parser
# ==============================================================================

def _format_ascii_prop(ptype: str, val: Any) -> str:
    if ptype == "S":
        s = str(val)
        if "\x00\x01" in s:
            obj_name, cls_name = s.split("\x00\x01", 1)
            s = f"{cls_name}::{obj_name}"
        clean = s.replace('"', '\\"')
        return f'"{clean}"'
    elif ptype in ("I", "L", "Y"):
        return str(int(val))
    elif ptype == "C":
        return "1" if val else "0"
    elif ptype in ("F", "D"):
        return f"{float(val):.8g}"
    return str(val)


def _write_ascii_node(lines: List[str], node: _FBXNode, indent: int = 0) -> None:
    pad = "\t" * indent
    # Special handling for array properties in ASCII FBX
    if len(node.properties) == 1 and node.properties[0][0] in ("f", "d", "l", "i", "b"):
        arr_data, _ = node.properties[0][1]
        np_arr = np.asarray(arr_data).reshape(-1)
        if node.properties[0][0] in ("f", "d"):
            vals_str = ",".join(f"{float(v):.8g}" for v in np_arr)
        else:
            vals_str = ",".join(str(int(v)) for v in np_arr)
        lines.append(f"{pad}{node.name}: *{len(np_arr)} {{")
        lines.append(f"{pad}\ta: {vals_str}")
        lines.append(f"{pad}}}")
        return

    prop_str = ", ".join(_format_ascii_prop(pt, pv) for pt, pv in node.properties)
    if node.children or node.force_block:
        header = f"{pad}{node.name}: {prop_str} {{" if prop_str else f"{pad}{node.name}:  {{"
        lines.append(header)
        for child in node.children:
            _write_ascii_node(lines, child, indent + 1)
        lines.append(f"{pad}}}")
    else:
        lines.append(f"{pad}{node.name}: {prop_str}")


def _serialize_fbx_ascii(nodes: List[_FBXNode]) -> bytes:
    """Serialize top-level FBX nodes into ASCII FBX 7.4 text bytes."""
    lines: List[str] = [
        "; FBX 7.4.0 project file",
        "; Created by AI-Toolkit CAD Engine",
        "; ----------------------------------------------------",
        "",
    ]
    for node in nodes:
        _write_ascii_node(lines, node, indent=0)
        lines.append("")
    return "\n".join(lines).encode("utf-8")


_ASCII_TOKEN_RE = re.compile(
    r';[^\r\n]*'
    r'|"(?:\\.|[^"])*"'
    r'|\{|\}|:|,'
    r'|\*[0-9]+'
    r'|[^\s\{\}:,"]+',
    re.MULTILINE,
)


def _tokenize_ascii_fbx(text: str) -> List[str]:
    """Tokenize ASCII FBX text, stripping semicolon comments."""
    tokens: List[str] = []
    for m in _ASCII_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if not tok.startswith(";"):
            tokens.append(tok)
    return tokens


def _parse_ascii_scalar(tok: str) -> Tuple[str, Any]:
    if tok.startswith('"') and tok.endswith('"'):
        return ("S", tok[1:-1].replace('\\"', '"'))
    if tok.startswith("*"):
        return ("*", int(tok[1:]))
    try:
        if "." in tok or "e" in tok.lower():
            return ("D", float(tok))
        return ("L", int(tok))
    except ValueError:
        return ("S", tok)


def _parse_ascii_block(tokens: List[str], pos: int, end: int) -> Tuple[List[_FBXNode], int]:
    """Parse a list of sibling ASCII FBX nodes until '}' or end."""
    nodes: List[_FBXNode] = []
    while pos < end:
        tok = tokens[pos]
        if tok == "}":
            return nodes, pos + 1

        # Expect: <Name> : <props...> [ { <children...> } ]
        if pos + 1 >= end or tokens[pos + 1] != ":":
            pos += 1
            continue

        name = tok
        pos += 2  # skip name and ':'

        props: List[Tuple[str, Any]] = []
        children: List[_FBXNode] = []
        is_array_block = False

        while pos < end:
            cur = tokens[pos]
            if cur == "{":
                pos += 1
                children, pos = _parse_ascii_block(tokens, pos, end)
                break
            elif cur == "}":
                break
            elif cur == ",":
                pos += 1
                continue
            elif pos + 1 < end and tokens[pos + 1] == ":":
                # Next sibling node started without a block
                break
            else:
                pt, pv = _parse_ascii_scalar(cur)
                if pt == "*":
                    is_array_block = True
                props.append((pt, pv))
                pos += 1

        # Convert ASCII array block `Name: *N { a: v1,v2,... }` into numpy array property
        if is_array_block and children:
            a_node = next((c for c in children if c.name == "a"), None)
            if a_node is not None:
                vals = [pv for _, pv in a_node.properties]
                is_float = any(isinstance(v, float) for v in vals)
                arr = np.array(vals, dtype=np.float64 if is_float else np.int64)
                props = [("d" if is_float else "i", arr)]
                children = []

        nodes.append(_FBXNode(name, props, children))

    return nodes, pos


def _parse_fbx_ascii(text: str) -> List[_FBXNode]:
    """Parse ASCII FBX text into top-level _FBXNode list."""
    tokens = _tokenize_ascii_fbx(text)
    nodes, _ = _parse_ascii_block(tokens, 0, len(tokens))
    return nodes


# ==============================================================================
# FBX Scene Extraction (Nodes -> CAD MeshObject / ObjectGroup)
# ==============================================================================

def _clean_fbx_name(raw_name: str, fallback: str = "Mesh") -> str:
    """Clean FBX object name (strip `\x00\x01Type` and `Type::` prefix)."""
    s = str(raw_name or "")
    if "\x00\x01" in s:
        s = s.split("\x00\x01", 1)[0]
    if "::" in s:
        s = s.split("::", 1)[1]
    s = s.strip()
    return s if s else fallback


def _triangulate_polygon_vertex_index(poly_indices: np.ndarray) -> np.ndarray:
    """
    Convert FBX PolygonVertexIndex array (where each polygon ends with a negative
    bitwise-NOT index ~idx == -(idx + 1)) into (N, 3) triangle indices via fan triangulation.
    """
    if len(poly_indices) == 0:
        return np.empty((0, 3), dtype=np.int32)

    tris: List[Tuple[int, int, int]] = []
    poly: List[int] = []
    for raw_idx in poly_indices:
        idx = int(raw_idx)
        if idx < 0:
            poly.append(~idx)
            if len(poly) >= 3:
                v0 = poly[0]
                for k in range(1, len(poly) - 1):
                    tris.append((v0, poly[k], poly[k + 1]))
            poly.clear()
        else:
            poly.append(idx)

    if not tris:
        return np.empty((0, 3), dtype=np.int32)
    return np.array(tris, dtype=np.int32)


def _extract_properties70(node: _FBXNode) -> Dict[str, Tuple[Any, ...]]:
    """Extract Properties70 P entries into a dict keyed by property name."""
    res: Dict[str, Tuple[Any, ...]] = {}
    p70 = node.find_first("Properties70") or node.find_first("Properties60")
    if p70 is None:
        return res
    for p in p70.find_all("P"):
        if len(p.properties) >= 5:
            pname = str(p.properties[0][1])
            vals = tuple(v for _, v in p.properties[4:])
            res[pname] = vals
    return res


def _nodes_to_cad(
    nodes: List[_FBXNode],
    name: str = "imported_fbx",
) -> Union[MeshObject, ObjectGroup]:
    """Convert parsed FBX node tree into CAD MeshObject or ObjectGroup."""
    # 1. Read GlobalSettings UnitScaleFactor (FBX base unit is cm = 10 mm)
    unit_to_mm_scale = 1.0
    for n in nodes:
        if n.name == "GlobalSettings":
            gprops = _extract_properties70(n)
            if "UnitScaleFactor" in gprops:
                try:
                    usf = float(gprops["UnitScaleFactor"][0])
                    if usf > 0:
                        # 1 FBX unit = usf cm = usf * 10 mm
                        # Only rescale if it differs from 0.1 (already mm)
                        if abs(usf - 0.1) > 1e-6:
                            unit_to_mm_scale = usf * 10.0
                except Exception:
                    pass

    # 2. Index Objects (Geometry, Model, Material)
    geometries: Dict[Any, Dict[str, Any]] = {}
    models: Dict[Any, Dict[str, Any]] = {}
    materials: Dict[Any, Tuple[int, int, int, int]] = {}

    objects_node = next((n for n in nodes if n.name == "Objects"), None)
    if objects_node is not None:
        for obj in objects_node.children:
            if obj.name == "Geometry":
                gid = obj.properties[0][1] if obj.properties else None
                v_node = obj.find_first("Vertices")
                i_node = obj.find_first("PolygonVertexIndex")
                if v_node is not None and i_node is not None and v_node.properties and i_node.properties:
                    verts = np.asarray(v_node.properties[0][1], dtype=np.float32).reshape(-1, 3)
                    if abs(unit_to_mm_scale - 1.0) > 1e-6:
                        verts = verts * np.float32(unit_to_mm_scale)
                    poly_idx = np.asarray(i_node.properties[0][1], dtype=np.int32).reshape(-1)
                    faces = _triangulate_polygon_vertex_index(poly_idx)
                    gname = _clean_fbx_name(obj.properties[1][1] if len(obj.properties) > 1 else "", "Geometry")
                    geometries[gid] = {"name": gname, "vertices": verts, "faces": faces}

            elif obj.name == "Model":
                mid = obj.properties[0][1] if obj.properties else None
                mname = _clean_fbx_name(obj.properties[1][1] if len(obj.properties) > 1 else "", "Model")
                mprops = _extract_properties70(obj)
                pos = [0.0, 0.0, 0.0]
                rot = [0.0, 0.0, 0.0]
                scl = [1.0, 1.0, 1.0]
                if "Lcl Translation" in mprops and len(mprops["Lcl Translation"]) >= 3:
                    pos = [float(mprops["Lcl Translation"][i]) * unit_to_mm_scale for i in range(3)]
                if "Lcl Rotation" in mprops and len(mprops["Lcl Rotation"]) >= 3:
                    rot = [float(mprops["Lcl Rotation"][i]) for i in range(3)]
                if "Lcl Scaling" in mprops and len(mprops["Lcl Scaling"]) >= 3:
                    scl = [float(mprops["Lcl Scaling"][i]) for i in range(3)]
                tf = compose_transform_matrix(position=pos, rotation=rot, scale=scl)
                models[mid] = {"name": mname, "transform": tf}

            elif obj.name == "Material":
                mat_id = obj.properties[0][1] if obj.properties else None
                mprops = _extract_properties70(obj)
                r, g, b = 64.0 / 255.0, 150.0 / 255.0, 240.0 / 255.0
                a = 1.0
                if "DiffuseColor" in mprops and len(mprops["DiffuseColor"]) >= 3:
                    r = float(mprops["DiffuseColor"][0])
                    g = float(mprops["DiffuseColor"][1])
                    b = float(mprops["DiffuseColor"][2])
                if "Opacity" in mprops and len(mprops["Opacity"]) >= 1:
                    a = float(mprops["Opacity"][0])
                elif "TransparencyFactor" in mprops and len(mprops["TransparencyFactor"]) >= 1:
                    a = max(0.0, min(1.0, 1.0 - float(mprops["TransparencyFactor"][0])))
                materials[mat_id] = _rgba_float_to_int(r, g, b, a)

    # 3. Parse Connections
    model_to_geom: Dict[Any, Any] = {}
    model_to_mat: Dict[Any, Any] = {}
    model_parent: Dict[Any, Any] = {}

    conns_node = next((n for n in nodes if n.name == "Connections"), None)
    if conns_node is not None:
        for c in conns_node.find_all("C"):
            if len(c.properties) >= 3:
                child_id = c.properties[1][1]
                parent_id = c.properties[2][1]
                if child_id in geometries and parent_id in models:
                    model_to_geom[parent_id] = child_id
                elif child_id in materials and parent_id in models:
                    model_to_mat.setdefault(parent_id, child_id)
                elif child_id in models and (parent_id in models or parent_id == 0):
                    model_parent[child_id] = parent_id

    def _world_transform(mid: Any, visited: Optional[set] = None) -> np.ndarray:
        if visited is None:
            visited = set()
        if mid in visited or mid not in models:
            return np.eye(4, dtype=np.float64)
        visited.add(mid)
        local_tf = models[mid]["transform"]
        pid = model_parent.get(mid, 0)
        if pid in models:
            return combine_transforms(_world_transform(pid, visited), local_tf)
        return local_tf

    # 4. Build MeshObjects
    built_objects: List[MeshObject] = []
    used_geoms: set = set()

    for mid, mdata in models.items():
        gid = model_to_geom.get(mid)
        if gid is None or gid not in geometries:
            continue
        used_geoms.add(gid)
        gdata = geometries[gid]
        verts = gdata["vertices"]
        faces = gdata["faces"]
        if len(verts) == 0 or len(faces) == 0:
            continue

        tf = _world_transform(mid)
        if not np.allclose(tf, np.eye(4), atol=1e-7):
            ones = np.ones((len(verts), 1), dtype=np.float64)
            v_hom = np.hstack([verts.astype(np.float64), ones])
            verts = (v_hom @ tf.T)[:, :3].astype(np.float32)

        mat_id = model_to_mat.get(mid)
        color = materials.get(mat_id) if mat_id is not None else None
        obj_name = mdata["name"] or gdata["name"] or f"Mesh_{len(built_objects) + 1}"
        built_objects.append(MeshObject(name=obj_name, vertices=verts, faces=faces, color=color))

    # Fallback: any orphan Geometry not linked to a Model
    for gid, gdata in geometries.items():
        if gid in used_geoms:
            continue
        if len(gdata["vertices"]) > 0 and len(gdata["faces"]) > 0:
            built_objects.append(
                MeshObject(
                    name=gdata["name"] or f"Geometry_{len(built_objects) + 1}",
                    vertices=gdata["vertices"],
                    faces=gdata["faces"],
                )
            )

    if not built_objects:
        return MeshObject(
            name=name,
            vertices=np.empty((0, 3), dtype=np.float32),
            faces=np.empty((0, 3), dtype=np.int32),
        )
    if len(built_objects) == 1:
        single = built_objects[0]
        if not single.name or single.name in ("Model", "Geometry", "Mesh"):
            single.name = name
        return single
    return ObjectGroup(name=name, objects=built_objects)


# ==============================================================================
# Public API: Export, Load, Detection, and Trimesh Integration
# ==============================================================================

def export_fbx_to_bytes(
    model: Union[MeshObject, CADPart, ObjectGroup, Any],
    unit: str = "mm",
    ascii: bool = False,
    compress: bool = True,
    **kwargs: Any,
) -> bytes:
    """
    Export a 3D CAD model, assembly, or trimesh object to FBX bytes in memory.

    Args:
        model: MeshObject, CADPart, ObjectGroup, CADAssembly, trimesh.Trimesh, or trimesh.Scene.
        unit: Coordinate unit ('mm', 'cm', 'm', 'inch', 'ft'). Default is 'mm'.
        ascii: If True, emit ASCII FBX instead of Binary FBX 7.4.
        compress: If True (default), zlib-compress vertex/index arrays in Binary FBX.

    Returns:
        Raw bytes of the FBX file.
    """
    nodes = _build_fbx_document(model, unit=unit, compress=compress)
    if ascii:
        return _serialize_fbx_ascii(nodes)
    return _serialize_fbx_binary(nodes)


def export_fbx(
    model: Union[MeshObject, CADPart, ObjectGroup, Any],
    file_path: Union[str, Path],
    unit: str = "mm",
    ascii: bool = False,
    compress: bool = True,
    **kwargs: Any,
) -> Path:
    """
    Export a 3D CAD model, assembly, or trimesh object to an Autodesk FBX (.fbx) file on disk.

    Args:
        model: MeshObject, CADPart, ObjectGroup, CADAssembly, trimesh.Trimesh, or trimesh.Scene.
        file_path: Target .fbx file path.
        unit: Coordinate unit ('mm', 'cm', 'm', 'inch', 'ft'). Default is 'mm'.
        ascii: If True, emit ASCII FBX instead of Binary FBX 7.4.
        compress: If True (default), zlib-compress vertex/index arrays in Binary FBX.

    Returns:
        Resolved Path to the saved .fbx file.
    """
    p = Path(file_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = export_fbx_to_bytes(model, unit=unit, ascii=ascii, compress=compress, **kwargs)
    p.write_bytes(data)
    return p


def load_fbx_from_bytes(
    data: bytes,
    name: str = "imported_fbx",
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load an FBX model (Binary or ASCII) from raw bytes in memory.

    Args:
        data: Raw bytes of the .fbx file.
        name: Fallback name for the imported model or group.

    Returns:
        MeshObject (single mesh) or ObjectGroup (multi-mesh scene/assembly).
    """
    if not data:
        raise CADDomainError(
            code=401,
            title="FBX Import Failed",
            message="FBX byte buffer is empty.",
        )

    try:
        if data.startswith(FBX_BINARY_MAGIC):
            nodes = _parse_fbx_binary(data)
        else:
            text = data.decode("utf-8", errors="replace")
            if "FBXHeaderExtension" not in text and "Objects:" not in text:
                raise ValueError("Input does not appear to be a valid Binary or ASCII FBX file.")
            nodes = _parse_fbx_ascii(text)
        return _nodes_to_cad(nodes, name=name)
    except Exception as e:
        raise CADDomainError(
            code=401,
            title="FBX Import Failed",
            message=f"Failed to parse FBX data: {e}",
        ) from e


def load_fbx(
    file_path: Union[str, Path],
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load an Autodesk FBX (.fbx) file from disk into a CAD MeshObject or ObjectGroup.

    Args:
        file_path: Path to the .fbx file.

    Returns:
        MeshObject or ObjectGroup representation of the 3D model.
    """
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"FBX file not found: {p}")
    data = p.read_bytes()
    return load_fbx_from_bytes(data, name=p.stem, **kwargs)


def is_fbx_file(source: Union[str, Path, bytes, io.BytesIO]) -> bool:
    """Detect whether a file path, byte buffer, or stream is a Binary or ASCII FBX file."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.suffix.lower() == ".fbx":
            return True
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    head = f.read(512)
                return is_fbx_file(head)
            except Exception:
                return False
        return False
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source[:512])
        if raw.startswith(FBX_BINARY_MAGIC):
            return True
        text = raw.decode("utf-8", errors="ignore")
        return "; FBX" in text or "FBXHeaderExtension:" in text
    elif hasattr(source, "read") and hasattr(source, "seek"):
        try:
            pos = source.tell()
            head = source.read(512)
            source.seek(pos)
            if isinstance(head, str):
                head = head.encode("utf-8", errors="ignore")
            return is_fbx_file(bytes(head))
        except Exception:
            return False
    return False


def register_trimesh_fbx_handlers() -> None:
    """
    Hook native FBX exporter and loader into trimesh so trimesh.load('part.fbx')
    and mesh.export(file_type='fbx') work seamlessly.
    """
    try:
        import trimesh
        from trimesh.exchange import load as tm_load, export as tm_export

        def _trimesh_fbx_export(mesh: Any, **kwargs: Any) -> bytes:
            return export_fbx_to_bytes(mesh, **kwargs)

        def _trimesh_fbx_loader(file_obj: Any, file_type: str = "fbx", **kwargs: Any) -> Any:
            try:
                if hasattr(file_obj, "read"):
                    raw = file_obj.read()
                elif isinstance(file_obj, (bytes, bytearray)):
                    raw = bytes(file_obj)
                elif isinstance(file_obj, (str, Path)):
                    raw = Path(file_obj).read_bytes()
                else:
                    return {}
                cad_obj = load_fbx_from_bytes(raw, **kwargs)
                if isinstance(cad_obj, ObjectGroup):
                    scene = trimesh.Scene()
                    for child in cad_obj.children:
                        if child is not None and len(child.faces) > 0:
                            tm_part = trimesh.Trimesh(vertices=child.vertices, faces=child.faces, process=False)
                            scene.add_geometry(tm_part, geom_name=child.name)
                    return scene
                elif isinstance(cad_obj, MeshObject):
                    return {
                        "vertices": cad_obj.vertices,
                        "faces": cad_obj.faces,
                        "metadata": {"name": cad_obj.name},
                    }
            except Exception:
                pass
            return {}

        tm_export._mesh_exporters["fbx"] = _trimesh_fbx_export
        tm_load.mesh_loaders["fbx"] = _trimesh_fbx_loader
    except Exception:
        pass


register_trimesh_fbx_handlers()


__all__ = [
    "export_fbx",
    "export_fbx_to_bytes",
    "load_fbx",
    "load_fbx_from_bytes",
    "is_fbx_file",
    "register_trimesh_fbx_handlers",
]
