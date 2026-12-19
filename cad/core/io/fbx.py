"""
FBX (Filmbox) 3D Model Exporter and Loader Engine.
Provides pure-Python, zero-external-dependency export and import for Autodesk FBX files
(both Binary FBX 7.1-7.7 and ASCII FBX).
Supports single meshes, multi-body parts, hierarchical assemblies, unit scaling,
component transforms, and RGBA materials/colors.
"""

from __future__ import annotations
from datetime import datetime
import io
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Union, Optional, List, Dict, Tuple, Any, Sequence
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.part import CADPart
from ..geometry.bone import Bone
from ..geometry.skinning import SkinBinding, SkinMethod
from ..geometry.transform import (
    combine_transforms,
    compose_transform_matrix,
    matrix_to_euler,
)
from ..common.errors import CADDomainError
from ..common.color import normalize_color
from ..common.constants import DEFAULT_CAD_COLOR


FBX_BINARY_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
FBX_DEFAULT_VERSION = 7400
FBX_MIN_BINARY_VERSION = 7100
FBX_64BIT_VERSION = 7500
FBX_VERSION_OFFSET = len(FBX_BINARY_MAGIC)
FBX_BINARY_HEADER_SIZE = FBX_VERSION_OFFSET + 4

FBX_NODE_HEADER_32 = struct.Struct("<IIIB")
FBX_NODE_HEADER_64 = struct.Struct("<QQQB")
FBX_ARRAY_HEADER = struct.Struct("<III")
FBX_UINT32_STRUCT = struct.Struct("<I")
FBX_ARRAY_ENCODING_RAW = 0
FBX_ARRAY_ENCODING_ZLIB = 1

FBX_HEADER_VERSION = 1003
FBX_TIMESTAMP_VERSION = 1000
FBX_GLOBAL_SETTINGS_VERSION = 1000
FBX_DEFINITIONS_VERSION = 100
FBX_GEOMETRY_VERSION = 124
FBX_LAYER_ELEMENT_VERSION = 101
FBX_LAYER_VERSION = 100
FBX_MODEL_VERSION = 232
FBX_MATERIAL_VERSION = 102

FBX_ROOT_NODE_ID = 0
FBX_DOCUMENT_ID = 1000001
FBX_OBJECT_ID_BASE = 2000000
FBX_OBJECT_ID_STRIDE = 10

FBX_BINARY_NAME_SEP = "\x00\x01"
FBX_ASCII_NAME_SEP = "::"
FBX_NODE_PROPERTY = "P"
FBX_NODE_CONNECTION = "C"
FBX_CONNECTION_OBJECT_TO_OBJECT = "OO"
FBX_MODEL_SUBCLASS_MESH = "Mesh"
FBX_MODEL_SUBCLASS_NULL = "Null"
FBX_MODEL_SUBCLASS_LIMB = "LimbNode"
FBX_DEFORMER_SKIN = "Skin"
FBX_DEFORMER_CLUSTER = "Cluster"
FBX_DEFORMER_SKIN_VERSION = 101
FBX_DEFORMER_CLUSTER_VERSION = 100
FBX_POSE_VERSION = 100
FBX_SKIN_DEFORM_ACCURACY = 50.0
FBX_DEFAULT_BONE_LENGTH = 10.0
FBX_SKIN_WEIGHT_EPSILON = 1e-6

FBX_NATIVE_UNIT_MM = 10.0  # 1 FBX unit = 1 cm = 10 mm
FBX_MM_UNIT_SCALE = 1.0 / FBX_NATIVE_UNIT_MM  # 0.1
NORM_EPSILON = 1e-12
UNIT_SCALE_TOLERANCE = 1e-6
IDENTITY_ATOL = 1e-7
FBX_SNIFF_BYTES = 512
FBX_IMPORT_ERROR_CODE = 401
FBX_GENERIC_NAMES = frozenset({"Model", "Geometry", "Mesh"})


class FBXPropType:
    """FBX binary and internal property type codes."""

    INT16 = "Y"
    BOOL = "C"
    INT32 = "I"
    FLOAT32 = "F"
    FLOAT64 = "D"
    INT64 = "L"
    STRING = "S"
    RAW_BYTES = "R"
    ARRAY_FLOAT32 = "f"
    ARRAY_FLOAT64 = "d"
    ARRAY_INT64 = "l"
    ARRAY_INT32 = "i"
    ARRAY_BOOL = "b"
    ARRAY_LENGTH_PREFIX = "*"


class FBXScalarStruct:
    """Little-endian struct codecs for FBX binary scalar properties."""

    INT16 = struct.Struct("<h")
    BOOL = struct.Struct("<B")
    INT32 = struct.Struct("<i")
    FLOAT32 = struct.Struct("<f")
    FLOAT64 = struct.Struct("<d")
    INT64 = struct.Struct("<q")


class FBXArrayDType:
    """Little-endian NumPy dtypes for FBX binary array properties."""

    FLOAT32 = np.dtype("<f4")
    FLOAT64 = np.dtype("<f8")
    INT64 = np.dtype("<i8")
    INT32 = np.dtype("<i4")
    BOOL = np.dtype("<u1")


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
    return mm_per_unit / FBX_NATIVE_UNIT_MM


def _decompose_matrix(M: np.ndarray) -> Tuple[List[float], List[float], List[float]]:
    """Decompose a 4x4 affine matrix into (translation, euler_xyz_deg, scale)."""
    mat = np.asarray(M, dtype=np.float64)
    if mat.shape != (4, 4):
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]

    tx, ty, tz = float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])
    sx = float(np.linalg.norm(mat[:3, 0]))
    sy = float(np.linalg.norm(mat[:3, 1]))
    sz = float(np.linalg.norm(mat[:3, 2]))
    if sx < NORM_EPSILON:
        sx = 1.0
    if sy < NORM_EPSILON:
        sy = 1.0
    if sz < NORM_EPSILON:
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
    norm = normalize_color(color, default=DEFAULT_CAD_COLOR)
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

def _extract_trimesh_color(obj: Any) -> Optional[Tuple[int, int, int, int]]:
    """Extract normalized RGBA color from a trimesh visual if available."""
    visual = getattr(obj, "visual", None)
    main_color = getattr(visual, "main_color", None)
    return normalize_color(main_color, default=None) if main_color is not None else None


def _append_scene_item(
    items: List[Dict[str, Any]],
    item_id: int,
    parent_id: int,
    name: str,
    transform: Optional[np.ndarray] = None,
    vertices: Any = None,
    faces: Any = None,
    color: Any = None,
    item_type: str = "mesh",
    bone_length: float = FBX_DEFAULT_BONE_LENGTH,
    skin_binding: Optional[Any] = None,
) -> None:
    """Append a mesh, group (Null), or bone (LimbNode) entry to items."""
    if item_type == "mesh":
        verts = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(faces, dtype=np.int32)
        if len(verts) == 0 or len(tris) == 0:
            return
    else:
        verts = None
        tris = None
    tf = np.asarray(transform, dtype=np.float64) if transform is not None else np.eye(4, dtype=np.float64)
    items.append({
        "id": item_id,
        "parent_id": parent_id,
        "name": str(name or "Mesh"),
        "item_type": item_type,
        "is_group": item_type != "mesh",
        "vertices": verts,
        "faces": tris,
        "transform": tf,
        "color": color,
        "bone_length": float(bone_length),
        "skin_binding": skin_binding,
    })


# CAD bones point along +Z while FBX/Blender LimbNodes point along +Y (+90 deg around X)
_BONE_CAD_TO_FBX = compose_transform_matrix(rotation=(90.0, 0.0, 0.0))
_BONE_FBX_TO_CAD = compose_transform_matrix(rotation=(-90.0, 0.0, 0.0))


def _collect_fbx_hierarchy(
    model: Any,
    parent_id: int = FBX_ROOT_NODE_ID,
    name_prefix: str = "",
    next_id_state: Optional[List[int]] = None,
    obj_to_model_id: Optional[Dict[int, int]] = None,
    parent_is_bone: bool = False,
) -> List[Dict[str, Any]]:
    """
    Collect hierarchical mesh, group (Null), and bone (LimbNode) items from a
    MeshObject, CADPart, ObjectGroup, Bone, or trimesh object.
    """
    if next_id_state is None:
        next_id_state = [FBX_OBJECT_ID_BASE]
    if obj_to_model_id is None:
        obj_to_model_id = {}
    items: List[Dict[str, Any]] = []
    if model is None:
        return items

    def _alloc_id() -> int:
        val = next_id_state[0]
        next_id_state[0] += FBX_OBJECT_ID_STRIDE
        return val

    def _to_fbx_local(mat: np.ndarray, is_bone: bool) -> np.ndarray:
        res = combine_transforms(_BONE_FBX_TO_CAD, mat) if parent_is_bone else np.asarray(mat, dtype=np.float64)
        if is_bone:
            res = combine_transforms(res, _BONE_CAD_TO_FBX)
        return res

    # Handle trimesh.Scene
    if hasattr(model, "geometry") and hasattr(model, "graph") and isinstance(getattr(model, "geometry", None), dict):
        for geom_name, geom in model.geometry.items():
            tf = np.eye(4, dtype=np.float64)
            try:
                m, _ = model.graph.get(geom_name)
                if m is not None:
                    tf = np.asarray(m, dtype=np.float64)
            except Exception:
                pass
            _append_scene_item(
                items,
                item_id=_alloc_id(),
                parent_id=parent_id,
                name=str(geom_name),
                transform=_to_fbx_local(tf, is_bone=False),
                vertices=getattr(geom, "vertices", ()),
                faces=getattr(geom, "faces", ()),
                color=_extract_trimesh_color(geom),
            )
        return items

    # Handle trimesh.Trimesh
    if hasattr(model, "vertices") and hasattr(model, "faces") and not hasattr(model, "get_vertices"):
        _append_scene_item(
            items,
            item_id=_alloc_id(),
            parent_id=parent_id,
            name=name_prefix or "Mesh",
            transform=_to_fbx_local(np.eye(4, dtype=np.float64), is_bone=False),
            vertices=model.vertices,
            faces=model.faces,
            color=_extract_trimesh_color(model),
        )
        return items

    # Handle Bone (LimbNode)
    if isinstance(model, Bone):
        bone_id = _alloc_id()
        obj_to_model_id[id(model)] = bone_id
        bone_name = getattr(model, "name", None) or name_prefix or "Bone"
        bone_tf = getattr(model, "transform_matrix", None)
        if bone_tf is None:
            bone_tf = np.eye(4, dtype=np.float64)
        _append_scene_item(
            items,
            item_id=bone_id,
            parent_id=parent_id,
            name=bone_name,
            transform=_to_fbx_local(bone_tf, is_bone=True),
            item_type="bone",
            bone_length=float(getattr(model, "length", FBX_DEFAULT_BONE_LENGTH)),
        )
        for idx, child in enumerate(getattr(model, "children", [])):
            if child is None:
                continue
            c_name = getattr(child, "name", None) or f"{bone_name}_{idx + 1}"
            items.extend(
                _collect_fbx_hierarchy(
                    child,
                    parent_id=bone_id,
                    name_prefix=c_name,
                    next_id_state=next_id_state,
                    obj_to_model_id=obj_to_model_id,
                    parent_is_bone=True,
                )
            )
        return items

    # Handle ObjectGroup / CADAssembly (unless it is an SDFGroup with a CSG _op)
    is_sdf_group = hasattr(model, "_op")
    if not is_sdf_group and (
        isinstance(model, ObjectGroup) or (hasattr(model, "children") and len(getattr(model, "children", [])) > 0)
    ):
        grp_id = _alloc_id()
        obj_to_model_id[id(model)] = grp_id
        grp_name = getattr(model, "name", None) or name_prefix or "ObjectGroup"
        grp_tf = getattr(model, "transform_matrix", None)
        if grp_tf is None:
            grp_tf = np.eye(4, dtype=np.float64)
        _append_scene_item(
            items,
            item_id=grp_id,
            parent_id=parent_id,
            name=grp_name,
            transform=_to_fbx_local(grp_tf, is_bone=False),
            item_type="group",
        )
        for idx, child in enumerate(getattr(model, "children", [])):
            if child is None:
                continue
            c_name = getattr(child, "name", None) or f"{grp_name}_{idx + 1}"
            items.extend(
                _collect_fbx_hierarchy(
                    child,
                    parent_id=grp_id,
                    name_prefix=c_name,
                    next_id_state=next_id_state,
                    obj_to_model_id=obj_to_model_id,
                    parent_is_bone=False,
                )
            )
        return items

    # Handle single MeshObject / CADPart / SkinnedMesh / SDFGroup
    mesh_id = _alloc_id()
    obj_to_model_id[id(model)] = mesh_id
    skin_binding = getattr(model, "skin_binding", None)
    if getattr(model, "_vertices", None) is None and hasattr(model, "construct_mesh"):
        model.construct_mesh()
    raw_verts = getattr(model, "_vertices", None)
    raw_faces = getattr(model, "_faces", None)
    if skin_binding is not None and getattr(skin_binding, "rest_vertices", None) is not None and len(skin_binding.rest_vertices) > 0:
        local_tf = getattr(model, "transform_matrix", None)
        if local_tf is None:
            local_tf = np.eye(4, dtype=np.float64)
        verts_out = skin_binding.rest_vertices
        faces_out = raw_faces if raw_faces is not None else model.get_faces()
    elif not is_sdf_group and raw_verts is not None and raw_faces is not None and len(raw_verts) > 0 and len(raw_faces) > 0:
        local_tf = getattr(model, "transform_matrix", None)
        if local_tf is None:
            local_tf = np.eye(4, dtype=np.float64)
        verts_out = raw_verts
        faces_out = raw_faces
    else:
        local_tf = np.eye(4, dtype=np.float64)
        verts_out = model.get_vertices(None)
        faces_out = model.get_faces()
    _append_scene_item(
        items,
        item_id=mesh_id,
        parent_id=parent_id,
        name=getattr(model, "name", None) or name_prefix or "Mesh",
        transform=_to_fbx_local(local_tf, is_bone=False),
        vertices=verts_out,
        faces=faces_out,
        color=getattr(model, "color", None),
        item_type="mesh",
        skin_binding=skin_binding,
    )
    return items


# ==============================================================================
# FBX Document Builder
# ==============================================================================

def _add_p70(
    props_node: _FBXNode,
    name: str,
    type_name: str,
    sub_type: str,
    flags: str,
    *values: Tuple[str, Any],
) -> _FBXNode:
    """Append a Properties70 `P` child node."""
    T = FBXPropType
    return props_node.add(
        FBX_NODE_PROPERTY,
        (T.STRING, name),
        (T.STRING, type_name),
        (T.STRING, sub_type),
        (T.STRING, flags),
        *values,
    )


def _matrix_to_fbx_array(M: np.ndarray) -> np.ndarray:
    """Flatten a 4x4 affine matrix to a 16-element FBX float64 array (row-vector convention)."""
    mat = np.asarray(M, dtype=np.float64)
    if mat.shape != (4, 4):
        mat = np.eye(4, dtype=np.float64)
    return mat.T.reshape(-1)


def _fbx_array_to_matrix(arr: Any) -> np.ndarray:
    """Convert a 16-element FBX float64 array back to a 4x4 affine matrix."""
    vals = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(vals) != 16:
        return np.eye(4, dtype=np.float64)
    return vals.reshape(4, 4).T


def _build_fbx_document(
    model: Any,
    unit: str = "mm",
    compress: bool = True,
    timestamp: Optional[datetime] = None,
) -> List[_FBXNode]:
    """Build top-level FBX node tree for a CAD model or assembly."""
    T = FBXPropType
    now = timestamp if timestamp is not None else datetime.now()
    next_id_state = [FBX_OBJECT_ID_BASE]
    obj_to_model_id: Dict[int, int] = {}
    scene_items = _collect_fbx_hierarchy(
        model,
        next_id_state=next_id_state,
        obj_to_model_id=obj_to_model_id,
    )
    # Ensure any bones referenced by a SkinBinding outside the exported subtree are also emitted
    for item in list(scene_items):
        sb = item.get("skin_binding")
        if sb is None:
            continue
        for b in getattr(sb, "bones", []):
            if id(b) not in obj_to_model_id:
                scene_items.extend(
                    _collect_fbx_hierarchy(
                        b,
                        next_id_state=next_id_state,
                        obj_to_model_id=obj_to_model_id,
                    )
                )

    mesh_items = [it for it in scene_items if it["item_type"] == "mesh"]
    bone_items = [it for it in scene_items if it["item_type"] == "bone"]
    unit_scale = _unit_scale_factor_for_unit(unit)

    # 1. FBXHeaderExtension
    header = _FBXNode("FBXHeaderExtension", force_block=True)
    header.add("FBXHeaderVersion", (T.INT32, FBX_HEADER_VERSION))
    header.add("FBXVersion", (T.INT32, FBX_DEFAULT_VERSION))
    header.add("EncryptionType", (T.INT32, 0))
    ts = header.add("CreationTimeStamp", force_block=True)
    ts.add("Version", (T.INT32, FBX_TIMESTAMP_VERSION))
    for field_name, field_val in (
        ("Year", now.year),
        ("Month", now.month),
        ("Day", now.day),
        ("Hour", now.hour),
        ("Minute", now.minute),
        ("Second", now.second),
        ("Millisecond", now.microsecond // 1000),
    ):
        ts.add(field_name, (T.INT32, field_val))
    header.add("Creator", (T.STRING, "AI-Toolkit CAD Engine"))

    # 2. GlobalSettings
    gs = _FBXNode("GlobalSettings", force_block=True)
    gs.add("Version", (T.INT32, FBX_GLOBAL_SETTINGS_VERSION))
    gs_props = gs.add("Properties70", force_block=True)
    for axis_name, axis_val in (
        ("UpAxis", 2), ("UpAxisSign", 1),
        ("FrontAxis", 1), ("FrontAxisSign", 1),
        ("CoordAxis", 0), ("CoordAxisSign", 1),
        ("OriginalUpAxis", 2), ("OriginalUpAxisSign", 1),
    ):
        _add_p70(gs_props, axis_name, "int", "Integer", "", (T.INT32, axis_val))
    _add_p70(gs_props, "UnitScaleFactor", "double", "Number", "", (T.FLOAT64, float(unit_scale)))
    _add_p70(gs_props, "OriginalUnitScaleFactor", "double", "Number", "", (T.FLOAT64, float(unit_scale)))

    # 3. Documents & References
    docs = _FBXNode("Documents", force_block=True)
    docs.add("Count", (T.INT32, 1))
    doc = docs.add("Document", (T.INT64, FBX_DOCUMENT_ID), (T.STRING, ""), (T.STRING, "Scene"), force_block=True)
    doc_props = doc.add("Properties70", force_block=True)
    _add_p70(doc_props, "SourceObject", "object", "", "")
    _add_p70(doc_props, "ActiveAnimStackName", "KString", "", "")
    doc.add("RootNode", (T.INT64, FBX_ROOT_NODE_ID))

    refs = _FBXNode("References", force_block=True)

    # 4. Objects & Connections (built before Definitions so deformer/pose counts are exact)
    objs = _FBXNode("Objects", force_block=True)
    conns = _FBXNode("Connections", force_block=True)

    subclass_map = {
        "mesh": FBX_MODEL_SUBCLASS_MESH,
        "group": FBX_MODEL_SUBCLASS_NULL,
        "bone": FBX_MODEL_SUBCLASS_LIMB,
    }

    n_node_attrs = 0
    n_deformers = 0
    n_poses = 0
    bind_pose_entries: List[Tuple[int, np.ndarray]] = []

    def _alloc_extra_id() -> int:
        val = next_id_state[0]
        next_id_state[0] += FBX_OBJECT_ID_STRIDE
        return val

    for idx, item in enumerate(scene_items):
        base_id = int(item["id"])
        model_id = base_id
        geom_id = base_id + 1
        mat_id = base_id + 2
        attr_id = base_id + 3
        parent_id = int(item["parent_id"])
        item_type = item["item_type"]

        obj_name = str(item.get("name") or f"Mesh_{idx + 1}")
        tf = np.asarray(item["transform"], dtype=np.float64)
        subclass = subclass_map[item_type]

        # Model node (Null for ObjectGroup, LimbNode for Bone, Mesh for Geometry leaf)
        trans, rot_deg, scl = _decompose_matrix(tf)
        model_node = objs.add(
            "Model",
            (T.INT64, model_id),
            (T.STRING, f"{obj_name}{FBX_BINARY_NAME_SEP}Model"),
            (T.STRING, subclass),
            force_block=True,
        )
        model_node.add("Version", (T.INT32, FBX_MODEL_VERSION))
        m_props = model_node.add("Properties70", force_block=True)
        _add_p70(m_props, "RotationActive", "bool", "", "", (T.INT32, 1))
        _add_p70(m_props, "RotationOrder", "enum", "", "", (T.INT32, 0))
        for prop_name, vec in (
            ("Lcl Translation", trans),
            ("Lcl Rotation", rot_deg),
            ("Lcl Scaling", scl),
        ):
            _add_p70(
                m_props,
                prop_name,
                prop_name,
                "",
                "A",
                (T.FLOAT64, vec[0]),
                (T.FLOAT64, vec[1]),
                (T.FLOAT64, vec[2]),
            )
        model_node.add("Shading", (T.BOOL, 1))
        model_node.add("Culling", (T.STRING, "CullingOff"))

        conns.add(
            FBX_NODE_CONNECTION,
            (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
            (T.INT64, model_id),
            (T.INT64, parent_id),
        )

        if item_type == "group":
            n_node_attrs += 1
            na_node = objs.add(
                "NodeAttribute",
                (T.INT64, attr_id),
                (T.STRING, f"{obj_name}{FBX_BINARY_NAME_SEP}NodeAttribute"),
                (T.STRING, FBX_MODEL_SUBCLASS_NULL),
                force_block=True,
            )
            na_node.add("TypeFlags", (T.STRING, FBX_MODEL_SUBCLASS_NULL))
            conns.add(
                FBX_NODE_CONNECTION,
                (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
                (T.INT64, attr_id),
                (T.INT64, model_id),
            )
            continue

        if item_type == "bone":
            n_node_attrs += 1
            na_node = objs.add(
                "NodeAttribute",
                (T.INT64, attr_id),
                (T.STRING, f"{obj_name}{FBX_BINARY_NAME_SEP}NodeAttribute"),
                (T.STRING, FBX_MODEL_SUBCLASS_LIMB),
                force_block=True,
            )
            na_props = na_node.add("Properties70", force_block=True)
            _add_p70(na_props, "Size", "double", "Number", "", (T.FLOAT64, item["bone_length"]))
            na_node.add("TypeFlags", (T.STRING, "Skeleton"))
            conns.add(
                FBX_NODE_CONNECTION,
                (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
                (T.INT64, attr_id),
                (T.INT64, model_id),
            )
            continue

        if item_type != "mesh":
            continue

        verts = np.asarray(item["vertices"], dtype=np.float64)
        faces = np.asarray(item["faces"], dtype=np.int32)
        r, g, b, a = _color_to_rgba_float(item.get("color"))

        # Geometry node
        geom_node = objs.add(
            "Geometry",
            (T.INT64, geom_id),
            (T.STRING, f"{obj_name}{FBX_BINARY_NAME_SEP}Geometry"),
            (T.STRING, FBX_MODEL_SUBCLASS_MESH),
            force_block=True,
        )
        geom_node.add("Vertices", (T.ARRAY_FLOAT64, (verts.reshape(-1), compress)))

        # PolygonVertexIndex: last vertex index of each triangle is bitwise-negated (~idx)
        poly_idx = faces.copy().astype(np.int32)
        if len(poly_idx) > 0:
            poly_idx[:, -1] = ~poly_idx[:, -1]
        geom_node.add("PolygonVertexIndex", (T.ARRAY_INT32, (poly_idx.reshape(-1), compress)))
        geom_node.add("GeometryVersion", (T.INT32, FBX_GEOMETRY_VERSION))

        # Compute vertex normals for clean shading in external tools
        has_mesh = len(verts) > 0 and len(faces) > 0
        if has_mesh:
            v0 = verts[faces[:, 0]]
            v1 = verts[faces[:, 1]]
            v2 = verts[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            vn = np.zeros_like(verts)
            np.add.at(vn, faces[:, 0], fn)
            np.add.at(vn, faces[:, 1], fn)
            np.add.at(vn, faces[:, 2], fn)
            norms = np.linalg.norm(vn, axis=1, keepdims=True)
            norms = np.where(norms < NORM_EPSILON, 1.0, norms)
            vn = vn / norms

            le_norm = geom_node.add("LayerElementNormal", (T.INT32, 0), force_block=True)
            le_norm.add("Version", (T.INT32, FBX_LAYER_ELEMENT_VERSION))
            le_norm.add("Name", (T.STRING, ""))
            le_norm.add("MappingInformationType", (T.STRING, "ByVertice"))
            le_norm.add("ReferenceInformationType", (T.STRING, "Direct"))
            le_norm.add("Normals", (T.ARRAY_FLOAT64, (vn.reshape(-1), compress)))

        # LayerElementMaterial
        le_mat = geom_node.add("LayerElementMaterial", (T.INT32, 0), force_block=True)
        le_mat.add("Version", (T.INT32, FBX_LAYER_ELEMENT_VERSION))
        le_mat.add("Name", (T.STRING, ""))
        le_mat.add("MappingInformationType", (T.STRING, "AllSame"))
        le_mat.add("ReferenceInformationType", (T.STRING, "IndexToDirect"))
        le_mat.add("Materials", (T.ARRAY_INT32, (np.array([0], dtype=np.int32), compress)))

        layer = geom_node.add("Layer", (T.INT32, 0), force_block=True)
        layer.add("Version", (T.INT32, FBX_LAYER_VERSION))
        if has_mesh:
            le1 = layer.add("LayerElement", force_block=True)
            le1.add("Type", (T.STRING, "LayerElementNormal"))
            le1.add("TypedIndex", (T.INT32, 0))
        le2 = layer.add("LayerElement", force_block=True)
        le2.add("Type", (T.STRING, "LayerElementMaterial"))
        le2.add("TypedIndex", (T.INT32, 0))

        # Material node
        mat_node = objs.add(
            "Material",
            (T.INT64, mat_id),
            (T.STRING, f"{obj_name}_Mat{FBX_BINARY_NAME_SEP}Material"),
            (T.STRING, ""),
            force_block=True,
        )
        mat_node.add("Version", (T.INT32, FBX_MATERIAL_VERSION))
        mat_node.add("ShadingModel", (T.STRING, "phong"))
        mat_node.add("MultiLayer", (T.INT32, 0))
        mat_props = mat_node.add("Properties70", force_block=True)
        _add_p70(mat_props, "DiffuseColor", "Color", "", "A", (T.FLOAT64, r), (T.FLOAT64, g), (T.FLOAT64, b))
        _add_p70(mat_props, "DiffuseFactor", "Number", "", "A", (T.FLOAT64, 1.0))
        _add_p70(mat_props, "Opacity", "Number", "", "A", (T.FLOAT64, a))
        _add_p70(mat_props, "TransparencyFactor", "Number", "", "A", (T.FLOAT64, 1.0 - a))

        for child_id, target_id in ((geom_id, model_id), (mat_id, model_id)):
            conns.add(
                FBX_NODE_CONNECTION,
                (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
                (T.INT64, child_id),
                (T.INT64, target_id),
            )

        # Skinning Deformer + Clusters
        sb = item.get("skin_binding")
        if sb is not None and getattr(sb, "num_bones", 0) > 0:
            skin_id = _alloc_extra_id()
            n_deformers += 1
            skin_type_str = (
                "DualQuaternion"
                if getattr(sb, "skin_method", SkinMethod.DUAL_QUATERNION) == SkinMethod.DUAL_QUATERNION
                else "Linear"
            )
            skin_node = objs.add(
                "Deformer",
                (T.INT64, skin_id),
                (T.STRING, f"{obj_name}_Skin{FBX_BINARY_NAME_SEP}Deformer"),
                (T.STRING, FBX_DEFORMER_SKIN),
                force_block=True,
            )
            skin_node.add("Version", (T.INT32, FBX_DEFORMER_SKIN_VERSION))
            skin_node.add("Link_DeformAcuracy", (T.FLOAT64, FBX_SKIN_DEFORM_ACCURACY))
            skin_node.add("SkinningType", (T.STRING, skin_type_str))
            conns.add(
                FBX_NODE_CONNECTION,
                (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
                (T.INT64, skin_id),
                (T.INT64, geom_id),
            )

            mesh_bind_mat = sb.mesh_bind_transform.matrix
            bind_pose_entries.append((model_id, mesh_bind_mat))
            raw_weights = getattr(sb, "weights", None)
            weights = np.asarray(raw_weights, dtype=np.float64) if raw_weights is not None else np.empty((0, 0), dtype=np.float64)
            raw_tw = getattr(sb, "transform_weights", None)
            transform_weights = np.asarray(raw_tw, dtype=np.float64).reshape(-1) if raw_tw is not None else np.empty(0, dtype=np.float64)
            n_verts = len(verts)

            for b_idx, bone in enumerate(sb.bones):
                bone_model_id = obj_to_model_id.get(id(bone))
                if bone_model_id is None:
                    continue
                cluster_id = _alloc_extra_id()
                n_deformers += 1
                bone_name = getattr(bone, "name", f"Bone_{b_idx}")
                bone_bind_mat = combine_transforms(sb.bind_transforms[b_idx].matrix, _BONE_CAD_TO_FBX)
                bind_pose_entries.append((bone_model_id, bone_bind_mat))

                cluster_node = objs.add(
                    "Deformer",
                    (T.INT64, cluster_id),
                    (T.STRING, f"{bone_name}_Cluster{FBX_BINARY_NAME_SEP}Deformer"),
                    (T.STRING, FBX_DEFORMER_CLUSTER),
                    force_block=True,
                )
                cluster_node.add("Version", (T.INT32, FBX_DEFORMER_CLUSTER_VERSION))
                cluster_node.add("UserData", (T.STRING, ""), (T.STRING, ""))

                if weights.ndim == 2 and weights.shape[0] == n_verts and b_idx < weights.shape[1]:
                    w_col = weights[:, b_idx]
                    nz = np.nonzero(w_col > FBX_SKIN_WEIGHT_EPSILON)[0].astype(np.int32)
                    if len(nz) > 0:
                        cluster_node.add("Indexes", (T.ARRAY_INT32, (nz, compress)))
                        cluster_node.add("Weights", (T.ARRAY_FLOAT64, (w_col[nz], compress)))
                elif b_idx < len(transform_weights) and transform_weights[b_idx] > FBX_SKIN_WEIGHT_EPSILON and n_verts > 0:
                    w_val = float(transform_weights[b_idx])
                    all_idx = np.arange(n_verts, dtype=np.int32)
                    all_w = np.full(n_verts, w_val, dtype=np.float64)
                    cluster_node.add("Indexes", (T.ARRAY_INT32, (all_idx, compress)))
                    cluster_node.add("Weights", (T.ARRAY_FLOAT64, (all_w, compress)))

                cluster_node.add("Transform", (T.ARRAY_FLOAT64, (_matrix_to_fbx_array(mesh_bind_mat), compress)))
                cluster_node.add("TransformLink", (T.ARRAY_FLOAT64, (_matrix_to_fbx_array(bone_bind_mat), compress)))

                conns.add(
                    FBX_NODE_CONNECTION,
                    (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
                    (T.INT64, cluster_id),
                    (T.INT64, skin_id),
                )
                conns.add(
                    FBX_NODE_CONNECTION,
                    (T.STRING, FBX_CONNECTION_OBJECT_TO_OBJECT),
                    (T.INT64, bone_model_id),
                    (T.INT64, cluster_id),
                )

    if bind_pose_entries:
        # Deduplicate pose entries preserving order
        seen_pose_ids: set = set()
        unique_pose_entries: List[Tuple[int, np.ndarray]] = []
        for pid, pmat in bind_pose_entries:
            if pid not in seen_pose_ids:
                seen_pose_ids.add(pid)
                unique_pose_entries.append((pid, pmat))

        n_poses = 1
        pose_node = objs.add(
            "Pose",
            (T.INT64, _alloc_extra_id()),
            (T.STRING, f"BindPose{FBX_BINARY_NAME_SEP}Pose"),
            (T.STRING, "BindPose"),
            force_block=True,
        )
        pose_node.add("Type", (T.STRING, "BindPose"))
        pose_node.add("Version", (T.INT32, FBX_POSE_VERSION))
        pose_node.add("NbPoseNodes", (T.INT32, len(unique_pose_entries)))
        for pid, pmat in unique_pose_entries:
            pn = pose_node.add("PoseNode", force_block=True)
            pn.add("Node", (T.INT64, pid))
            pn.add("Matrix", (T.ARRAY_FLOAT64, (_matrix_to_fbx_array(pmat), compress)))

    # 5. Definitions
    n_models = len(scene_items)
    n_meshes = len(mesh_items)
    defs = _FBXNode("Definitions", force_block=True)
    defs.add("Version", (T.INT32, FBX_DEFINITIONS_VERSION))
    defs.add("Count", (T.INT32, 1 + n_models + 2 * n_meshes + n_node_attrs + n_deformers + n_poses))

    ot_gs = defs.add("ObjectType", (T.STRING, "GlobalSettings"), force_block=True)
    ot_gs.add("Count", (T.INT32, 1))

    for obj_type, count in (
        ("Model", n_models),
        ("Geometry", n_meshes),
        ("Material", n_meshes),
        ("NodeAttribute", n_node_attrs),
        ("Deformer", n_deformers),
        ("Pose", n_poses),
    ):
        if count > 0:
            ot = defs.add("ObjectType", (T.STRING, obj_type), force_block=True)
            ot.add("Count", (T.INT32, count))

    return [header, gs, docs, refs, defs, objs, conns]


# ==============================================================================
# Binary FBX Serializer & Parser
# ==============================================================================

# Scalar property specs: code -> (compiled Struct, encode caster, decode caster)
_FBX_SCALAR_SPECS: Dict[str, Tuple[struct.Struct, Any, Any]] = {
    FBXPropType.INT16: (FBXScalarStruct.INT16, int, int),
    FBXPropType.BOOL: (FBXScalarStruct.BOOL, lambda v: 1 if v else 0, bool),
    FBXPropType.INT32: (FBXScalarStruct.INT32, int, int),
    FBXPropType.FLOAT32: (FBXScalarStruct.FLOAT32, float, float),
    FBXPropType.FLOAT64: (FBXScalarStruct.FLOAT64, float, float),
    FBXPropType.INT64: (FBXScalarStruct.INT64, int, int),
}

_FBX_ARRAY_DTYPES: Dict[str, np.dtype] = {
    FBXPropType.ARRAY_FLOAT32: FBXArrayDType.FLOAT32,
    FBXPropType.ARRAY_FLOAT64: FBXArrayDType.FLOAT64,
    FBXPropType.ARRAY_INT64: FBXArrayDType.INT64,
    FBXPropType.ARRAY_INT32: FBXArrayDType.INT32,
    FBXPropType.ARRAY_BOOL: FBXArrayDType.BOOL,
}


def _encode_binary_property(ptype: str, val: Any) -> bytes:
    """Encode a single FBX binary property."""
    code = ptype.encode("ascii")

    scalar_spec = _FBX_SCALAR_SPECS.get(ptype)
    if scalar_spec is not None:
        st, cast_fn, _ = scalar_spec
        return code + st.pack(cast_fn(val))

    if ptype in (FBXPropType.STRING, FBXPropType.RAW_BYTES):
        raw = str(val).encode("utf-8") if ptype == FBXPropType.STRING else bytes(val)
        return code + FBX_UINT32_STRUCT.pack(len(raw)) + raw

    arr_dtype = _FBX_ARRAY_DTYPES.get(ptype)
    if arr_dtype is not None:
        arr_data, use_compress = val
        np_arr = np.asarray(arr_data, dtype=arr_dtype)
        raw = np_arr.tobytes()
        arr_len = int(np_arr.size)
        if use_compress and len(raw) > 0:
            payload = zlib.compress(raw)
            encoding = FBX_ARRAY_ENCODING_ZLIB
        else:
            payload = raw
            encoding = FBX_ARRAY_ENCODING_RAW
        return code + FBX_ARRAY_HEADER.pack(arr_len, encoding, len(payload)) + payload

    raise ValueError(f"Unsupported FBX property type: {ptype}")


def _write_binary_node(buf: io.BytesIO, node: _FBXNode) -> None:
    """Recursively serialize an _FBXNode in FBX 7.4 binary format."""
    start_pos = buf.tell()
    name_bytes = node.name.encode("utf-8")
    prop_bytes = b"".join(_encode_binary_property(pt, pv) for pt, pv in node.properties)

    # Placeholder node header (EndOffset, NumProps, PropListLen, NameLen)
    buf.write(b"\x00" * FBX_NODE_HEADER_32.size)
    buf.write(name_bytes)
    buf.write(prop_bytes)

    if node.children or node.force_block:
        for child in node.children:
            _write_binary_node(buf, child)
        # Null sentinel terminating child list
        buf.write(b"\x00" * FBX_NODE_HEADER_32.size)

    end_pos = buf.tell()
    buf.seek(start_pos)
    buf.write(FBX_NODE_HEADER_32.pack(end_pos, len(node.properties), len(prop_bytes), len(name_bytes)))
    buf.seek(end_pos)


def _serialize_fbx_binary(nodes: List[_FBXNode]) -> bytes:
    """Serialize top-level FBX nodes into a complete Binary FBX 7.4 byte buffer."""
    buf = io.BytesIO()
    buf.write(FBX_BINARY_MAGIC)
    buf.write(FBX_UINT32_STRUCT.pack(FBX_DEFAULT_VERSION))

    for node in nodes:
        _write_binary_node(buf, node)

    # Top-level null sentinel
    buf.write(b"\x00" * FBX_NODE_HEADER_32.size)
    return buf.getvalue()


def _decode_binary_property(data: bytes, offset: int) -> Tuple[Tuple[str, Any], int]:
    """Decode one property from binary FBX buffer starting at offset."""
    ptype = chr(data[offset])
    offset += 1

    scalar_spec = _FBX_SCALAR_SPECS.get(ptype)
    if scalar_spec is not None:
        st, _, decode_fn = scalar_spec
        val, = st.unpack_from(data, offset)
        return (ptype, decode_fn(val)), offset + st.size

    if ptype in (FBXPropType.STRING, FBXPropType.RAW_BYTES):
        length, = FBX_UINT32_STRUCT.unpack_from(data, offset)
        offset += FBX_UINT32_STRUCT.size
        raw = data[offset : offset + length]
        val = raw.decode("utf-8", errors="replace") if ptype == FBXPropType.STRING else raw
        return (ptype, val), offset + length

    arr_dtype = _FBX_ARRAY_DTYPES.get(ptype)
    if arr_dtype is not None:
        arr_len, encoding, comp_len = FBX_ARRAY_HEADER.unpack_from(data, offset)
        offset += FBX_ARRAY_HEADER.size
        payload = data[offset : offset + comp_len]
        offset += comp_len
        if encoding == FBX_ARRAY_ENCODING_ZLIB:
            payload = zlib.decompress(payload)
        arr = np.frombuffer(payload, dtype=arr_dtype, count=arr_len).copy()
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
    hdr = FBX_NODE_HEADER_64 if is_64bit else FBX_NODE_HEADER_32
    null_size = hdr.size

    while offset + null_size <= end_limit:
        end_offset, num_props, prop_list_len, name_len = hdr.unpack_from(data, offset)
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
    if len(data) < FBX_BINARY_HEADER_SIZE:
        raise ValueError("Truncated Binary FBX file.")
    version, = FBX_UINT32_STRUCT.unpack_from(data, FBX_VERSION_OFFSET)
    if version < FBX_MIN_BINARY_VERSION:
        raise ValueError(f"Unsupported legacy Binary FBX version {version} (< {FBX_MIN_BINARY_VERSION}).")
    is_64bit = version >= FBX_64BIT_VERSION
    nodes, _ = _parse_binary_nodes(data, FBX_BINARY_HEADER_SIZE, len(data), is_64bit)
    return nodes


# ==============================================================================
# ASCII FBX Serializer & Parser
# ==============================================================================

def _format_ascii_string(val: Any) -> str:
    s = str(val)
    if FBX_BINARY_NAME_SEP in s:
        obj_name, cls_name = s.split(FBX_BINARY_NAME_SEP, 1)
        s = f"{cls_name}{FBX_ASCII_NAME_SEP}{obj_name}"
    return f'"{s.replace(chr(34), chr(92) + chr(34))}"'


_ASCII_PROP_FORMATTERS: Dict[str, Any] = {
    FBXPropType.STRING: _format_ascii_string,
    FBXPropType.INT32: lambda v: str(int(v)),
    FBXPropType.INT64: lambda v: str(int(v)),
    FBXPropType.INT16: lambda v: str(int(v)),
    FBXPropType.BOOL: lambda v: "1" if v else "0",
    FBXPropType.FLOAT32: lambda v: f"{float(v):.8g}",
    FBXPropType.FLOAT64: lambda v: f"{float(v):.8g}",
}


def _format_ascii_prop(ptype: str, val: Any) -> str:
    formatter = _ASCII_PROP_FORMATTERS.get(ptype)
    return formatter(val) if formatter is not None else str(val)


def _write_ascii_node(lines: List[str], node: _FBXNode, indent: int = 0) -> None:
    pad = "\t" * indent
    # Special handling for array properties in ASCII FBX
    if len(node.properties) == 1 and node.properties[0][0] in _FBX_ARRAY_DTYPES:
        arr_data, _ = node.properties[0][1]
        np_arr = np.asarray(arr_data).reshape(-1)
        if node.properties[0][0] in (FBXPropType.ARRAY_FLOAT32, FBXPropType.ARRAY_FLOAT64):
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
        return (FBXPropType.STRING, tok[1:-1].replace('\\"', '"'))
    if tok.startswith(FBXPropType.ARRAY_LENGTH_PREFIX):
        return (FBXPropType.ARRAY_LENGTH_PREFIX, int(tok[1:]))
    try:
        if "." in tok or "e" in tok.lower():
            return (FBXPropType.FLOAT64, float(tok))
        return (FBXPropType.INT64, int(tok))
    except ValueError:
        return (FBXPropType.STRING, tok)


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
                if pt == FBXPropType.ARRAY_LENGTH_PREFIX:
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
                props = [(FBXPropType.ARRAY_FLOAT64 if is_float else FBXPropType.ARRAY_INT32, arr)]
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
    """Clean FBX object name (strip binary/ASCII type-name separators)."""
    s = str(raw_name or "")
    if FBX_BINARY_NAME_SEP in s:
        s = s.split(FBX_BINARY_NAME_SEP, 1)[0]
    if FBX_ASCII_NAME_SEP in s:
        s = s.split(FBX_ASCII_NAME_SEP, 1)[1]
    s = s.strip()
    return s if s else fallback


def _triangulate_polygon_vertex_index_with_poly_ids(
    poly_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert FBX PolygonVertexIndex array (where each polygon ends with a negative
    bitwise-NOT index ~idx == -(idx + 1)) into ((N, 3) triangle indices, (N,) source polygon indices)
    via fan triangulation.
    """
    if len(poly_indices) == 0:
        return np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.int32)

    tris: List[Tuple[int, int, int]] = []
    tri_poly_ids: List[int] = []
    poly: List[int] = []
    poly_idx = 0
    for raw_idx in poly_indices:
        idx = int(raw_idx)
        if idx < 0:
            poly.append(~idx)
            if len(poly) >= 3:
                v0 = poly[0]
                for k in range(1, len(poly) - 1):
                    tris.append((v0, poly[k], poly[k + 1]))
                    tri_poly_ids.append(poly_idx)
            poly.clear()
            poly_idx += 1
        else:
            poly.append(idx)

    if not tris:
        return np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.array(tris, dtype=np.int32), np.array(tri_poly_ids, dtype=np.int32)


def _triangulate_polygon_vertex_index(poly_indices: np.ndarray) -> np.ndarray:
    """
    Convert FBX PolygonVertexIndex array (where each polygon ends with a negative
    bitwise-NOT index ~idx == -(idx + 1)) into (N, 3) triangle indices via fan triangulation.
    """
    faces, _ = _triangulate_polygon_vertex_index_with_poly_ids(poly_indices)
    return faces


def _parse_layer_element_material(
    geom_node: _FBXNode,
    tri_poly_ids: np.ndarray,
    n_faces: int,
) -> Optional[np.ndarray]:
    """Parse FBX LayerElementMaterial into per-triangle material slot indices of shape (n_faces,)."""
    if n_faces <= 0:
        return None
    lem = geom_node.find_first("LayerElementMaterial")
    if lem is None:
        return None
    mats_node = lem.find_first("Materials")
    if mats_node is None or not mats_node.properties:
        return None

    raw_mats = np.asarray(mats_node.properties[0][1], dtype=np.int32).reshape(-1)
    if len(raw_mats) == 0:
        return None

    map_node = lem.find_first("MappingInformationType")
    mapping_type = str(map_node.properties[0][1]).strip() if (map_node is not None and map_node.properties) else "ByPolygon"

    if mapping_type.lower() == "allsame":
        return np.full(n_faces, int(raw_mats[0]), dtype=np.int32)

    if len(tri_poly_ids) == n_faces and len(raw_mats) > 0:
        clipped = np.clip(tri_poly_ids, 0, len(raw_mats) - 1)
        return raw_mats[clipped].astype(np.int32)

    return None


def _extract_properties70(node: _FBXNode) -> Dict[str, Tuple[Any, ...]]:
    """Extract Properties70 P entries into a dict keyed by property name."""
    res: Dict[str, Tuple[Any, ...]] = {}
    p70 = node.find_first("Properties70") or node.find_first("Properties60")
    if p70 is None:
        return res
    for p in p70.find_all(FBX_NODE_PROPERTY):
        if len(p.properties) >= 5:
            pname = str(p.properties[0][1])
            vals = tuple(v for _, v in p.properties[4:])
            res[pname] = vals
    return res


def _extract_unit_to_mm_scale(nodes: List[_FBXNode]) -> float:
    """Read GlobalSettings UnitScaleFactor and return multiplier to CAD millimeters."""
    for n in nodes:
        if n.name != "GlobalSettings":
            continue
        gprops = _extract_properties70(n)
        if "UnitScaleFactor" not in gprops:
            continue
        try:
            usf = float(gprops["UnitScaleFactor"][0])
            # 1 FBX unit = usf cm = usf * FBX_NATIVE_UNIT_MM mm; skip rescale when already mm
            if usf > 0 and abs(usf - FBX_MM_UNIT_SCALE) > UNIT_SCALE_TOLERANCE:
                return usf * FBX_NATIVE_UNIT_MM
        except Exception:
            pass
    return 1.0


def _parse_geometry_node(obj: _FBXNode, unit_to_mm_scale: float) -> Optional[Tuple[Any, Dict[str, Any]]]:
    v_node = obj.find_first("Vertices")
    i_node = obj.find_first("PolygonVertexIndex")
    if v_node is None or i_node is None or not v_node.properties or not i_node.properties:
        return None
    gid = obj.properties[0][1] if obj.properties else None
    verts = np.asarray(v_node.properties[0][1], dtype=np.float32).reshape(-1, 3)
    if abs(unit_to_mm_scale - 1.0) > UNIT_SCALE_TOLERANCE:
        verts = verts * np.float32(unit_to_mm_scale)
    poly_idx = np.asarray(i_node.properties[0][1], dtype=np.int32).reshape(-1)
    faces, tri_poly_ids = _triangulate_polygon_vertex_index_with_poly_ids(poly_idx)
    face_mat_idx = _parse_layer_element_material(obj, tri_poly_ids, len(faces))
    gname = _clean_fbx_name(obj.properties[1][1] if len(obj.properties) > 1 else "", "Geometry")
    return gid, {
        "name": gname,
        "vertices": verts,
        "faces": faces,
        "face_material_indices": face_mat_idx,
    }


def _parse_model_node(obj: _FBXNode, unit_to_mm_scale: float) -> Tuple[Any, Dict[str, Any]]:
    mid = obj.properties[0][1] if obj.properties else None
    mname = _clean_fbx_name(obj.properties[1][1] if len(obj.properties) > 1 else "", "Model")
    subclass = str(obj.properties[2][1]) if len(obj.properties) > 2 else FBX_MODEL_SUBCLASS_MESH
    mprops = _extract_properties70(obj)
    pos = (
        [float(mprops["Lcl Translation"][i]) * unit_to_mm_scale for i in range(3)]
        if len(mprops.get("Lcl Translation", ())) >= 3
        else [0.0, 0.0, 0.0]
    )
    rot = (
        [float(mprops["Lcl Rotation"][i]) for i in range(3)]
        if len(mprops.get("Lcl Rotation", ())) >= 3
        else [0.0, 0.0, 0.0]
    )
    scl = (
        [float(mprops["Lcl Scaling"][i]) for i in range(3)]
        if len(mprops.get("Lcl Scaling", ())) >= 3
        else [1.0, 1.0, 1.0]
    )
    return mid, {
        "name": mname,
        "subclass": subclass,
        "position": pos,
        "rotation": rot,
        "scale": scl,
    }


def _parse_node_attribute(obj: _FBXNode, unit_to_mm_scale: float) -> Tuple[Any, Dict[str, Any]]:
    attr_id = obj.properties[0][1] if obj.properties else None
    subclass = str(obj.properties[2][1]) if len(obj.properties) > 2 else ""
    props = _extract_properties70(obj)
    length = FBX_DEFAULT_BONE_LENGTH
    if len(props.get("Size", ())) >= 1:
        length = float(props["Size"][0]) * unit_to_mm_scale
    return attr_id, {"subclass": subclass, "length": max(1e-4, length)}


def _parse_deformer_node(obj: _FBXNode, unit_to_mm_scale: float) -> Tuple[Any, Dict[str, Any]]:
    did = obj.properties[0][1] if obj.properties else None
    subclass = str(obj.properties[2][1]) if len(obj.properties) > 2 else ""
    if subclass == FBX_DEFORMER_SKIN:
        st_node = obj.find_first("SkinningType")
        skin_type = str(st_node.properties[0][1]) if st_node is not None and st_node.properties else "DualQuaternion"
        return did, {"subclass": FBX_DEFORMER_SKIN, "skin_type": skin_type}

    idx_node = obj.find_first("Indexes")
    w_node = obj.find_first("Weights")
    tf_node = obj.find_first("Transform")
    tfl_node = obj.find_first("TransformLink")
    indexes = np.asarray(idx_node.properties[0][1], dtype=np.int32).reshape(-1) if idx_node is not None and idx_node.properties else np.empty(0, dtype=np.int32)
    weights = np.asarray(w_node.properties[0][1], dtype=np.float64).reshape(-1) if w_node is not None and w_node.properties else np.empty(0, dtype=np.float64)
    tf_mat = _fbx_array_to_matrix(tf_node.properties[0][1]) if tf_node is not None and tf_node.properties else np.eye(4, dtype=np.float64)
    tfl_mat = _fbx_array_to_matrix(tfl_node.properties[0][1]) if tfl_node is not None and tfl_node.properties else np.eye(4, dtype=np.float64)
    if abs(unit_to_mm_scale - 1.0) > UNIT_SCALE_TOLERANCE:
        tf_mat[:3, 3] *= unit_to_mm_scale
        tfl_mat[:3, 3] *= unit_to_mm_scale
    return did, {
        "subclass": FBX_DEFORMER_CLUSTER,
        "indexes": indexes,
        "weights": weights,
        "transform": tf_mat,
        "transform_link": tfl_mat,
    }


def _parse_material_node(obj: _FBXNode, _unit_to_mm_scale: float) -> Tuple[Any, Dict[str, Any]]:
    mat_id = obj.properties[0][1] if obj.properties else None
    mat_name = _clean_fbx_name(obj.properties[1][1] if len(obj.properties) > 1 else "", "Material")
    mprops = _extract_properties70(obj)
    r, g, b, a = _color_to_rgba_float(DEFAULT_CAD_COLOR)
    if len(mprops.get("DiffuseColor", ())) >= 3:
        r, g, b = (float(mprops["DiffuseColor"][i]) for i in range(3))
    if len(mprops.get("Opacity", ())) >= 1:
        a = float(mprops["Opacity"][0])
    elif len(mprops.get("TransparencyFactor", ())) >= 1:
        a = max(0.0, min(1.0, 1.0 - float(mprops["TransparencyFactor"][0])))
    return mat_id, {"name": mat_name, "color": _rgba_float_to_int(r, g, b, a)}


def _build_material_groups(
    faces: np.ndarray,
    face_mat_idx: Optional[np.ndarray],
    model_mat_ids: List[Any],
    materials: Dict[Any, Dict[str, Any]],
) -> Tuple[Optional[Tuple[int, int, int, int]], Dict[str, Dict[str, Any]], Optional[np.ndarray]]:
    """Build per-material face/vertex partitions for a loaded FBX mesh."""
    n_faces = len(faces)
    if n_faces == 0 or not model_mat_ids:
        return None, {}, face_mat_idx

    mat_entries = [materials[mid] for mid in model_mat_ids if mid in materials]
    if not mat_entries:
        return None, {}, face_mat_idx

    primary_color = mat_entries[0]["color"]

    if face_mat_idx is None or len(face_mat_idx) != n_faces:
        resolved_fmi = np.zeros(n_faces, dtype=np.int32)
    else:
        resolved_fmi = np.asarray(face_mat_idx, dtype=np.int32)

    groups: Dict[str, Dict[str, Any]] = {}
    unique_slots = np.unique(resolved_fmi)
    for slot in unique_slots:
        slot_int = int(slot)
        f_idx = np.where(resolved_fmi == slot_int)[0].astype(np.int32)
        if len(f_idx) == 0:
            continue
        if 0 <= slot_int < len(mat_entries):
            m_info = mat_entries[slot_int]
            base_name = m_info["name"]
            m_color = m_info["color"]
        else:
            base_name = f"Material_{slot_int}"
            m_color = primary_color

        key = base_name
        if key in groups:
            key = f"{base_name}_{slot_int}"
        v_idx = np.unique(faces[f_idx].reshape(-1)).astype(np.int32)
        groups[key] = {
            "name": key,
            "material_index": slot_int,
            "color": list(m_color),
            "face_indices": f_idx,
            "vertex_indices": v_idx,
            "face_count": int(len(f_idx)),
            "vertex_count": int(len(v_idx)),
        }

    return primary_color, groups, resolved_fmi


def _nodes_to_cad(
    nodes: List[_FBXNode],
    name: str = "imported_fbx",
    split_by_material: bool = False,
) -> Union[MeshObject, ObjectGroup]:
    """Convert parsed FBX node tree into CAD MeshObject or ObjectGroup."""
    unit_to_mm_scale = _extract_unit_to_mm_scale(nodes)

    geometries: Dict[Any, Dict[str, Any]] = {}
    models: Dict[Any, Dict[str, Any]] = {}
    materials: Dict[Any, Dict[str, Any]] = {}
    node_attrs: Dict[Any, Dict[str, Any]] = {}
    deformers: Dict[Any, Dict[str, Any]] = {}
    object_parsers = {
        "Geometry": (geometries, _parse_geometry_node),
        "Model": (models, _parse_model_node),
        "Material": (materials, _parse_material_node),
        "NodeAttribute": (node_attrs, _parse_node_attribute),
        "Deformer": (deformers, _parse_deformer_node),
    }

    objects_node = next((n for n in nodes if n.name == "Objects"), None)
    if objects_node is not None:
        for obj in objects_node.children:
            entry = object_parsers.get(obj.name)
            if entry is None:
                continue
            target_dict, parser_fn = entry
            parsed = parser_fn(obj, unit_to_mm_scale)
            if parsed is not None:
                obj_id, obj_val = parsed
                target_dict[obj_id] = obj_val

    # Parse Connections
    model_to_geom: Dict[Any, Any] = {}
    model_to_mats: Dict[Any, List[Any]] = {}
    model_to_attr: Dict[Any, Any] = {}
    model_parent: Dict[Any, Any] = {}
    geom_to_skin: Dict[Any, Any] = {}
    skin_to_clusters: Dict[Any, List[Any]] = {}
    cluster_to_bone: Dict[Any, Any] = {}

    conns_node = next((n for n in nodes if n.name == "Connections"), None)
    if conns_node is not None:
        for c in conns_node.find_all(FBX_NODE_CONNECTION):
            if len(c.properties) < 3:
                continue
            child_id = c.properties[1][1]
            parent_id = c.properties[2][1]
            if child_id in geometries and parent_id in models:
                model_to_geom[parent_id] = child_id
            elif child_id in materials and parent_id in models:
                mat_list = model_to_mats.setdefault(parent_id, [])
                if child_id not in mat_list:
                    mat_list.append(child_id)
            elif child_id in node_attrs and parent_id in models:
                model_to_attr[parent_id] = child_id
            elif child_id in models and (parent_id in models or parent_id == FBX_ROOT_NODE_ID):
                model_parent[child_id] = parent_id
            elif child_id in deformers and parent_id in geometries:
                if deformers[child_id]["subclass"] == FBX_DEFORMER_SKIN:
                    geom_to_skin[parent_id] = child_id
            elif child_id in deformers and parent_id in deformers:
                if deformers[child_id]["subclass"] == FBX_DEFORMER_CLUSTER:
                    skin_to_clusters.setdefault(parent_id, []).append(child_id)
            elif child_id in models and parent_id in deformers:
                if deformers[parent_id]["subclass"] == FBX_DEFORMER_CLUSTER:
                    cluster_to_bone[parent_id] = child_id

    children_by_parent: Dict[Any, List[Any]] = {}
    for mid in models:
        pid = model_parent.get(mid, FBX_ROOT_NODE_ID)
        if pid not in models:
            pid = FBX_ROOT_NODE_ID
        children_by_parent.setdefault(pid, []).append(mid)

    used_geoms: set = set()
    visited_models: set = set()
    created_bones: Dict[Any, Bone] = {}
    pending_skins: List[Tuple[MeshObject, Any]] = []

    def _is_bone_model(mid: Any) -> bool:
        if mid not in models:
            return False
        mdata = models[mid]
        attr_id = model_to_attr.get(mid)
        return mdata.get("subclass") == FBX_MODEL_SUBCLASS_LIMB or (
            attr_id is not None and node_attrs.get(attr_id, {}).get("subclass") == FBX_MODEL_SUBCLASS_LIMB
        )

    def _apply_local_transform(
        cad_obj: MeshObject,
        mdata: Dict[str, Any],
        is_bone: bool = False,
        parent_is_bone: bool = False,
    ) -> None:
        pos = mdata["position"]
        rot = mdata["rotation"]
        scl = mdata["scale"]
        if is_bone or parent_is_bone:
            fbx_mat = compose_transform_matrix(position=pos, rotation=rot, scale=scl)
            cad_mat = combine_transforms(_BONE_CAD_TO_FBX, fbx_mat) if parent_is_bone else fbx_mat
            if is_bone:
                cad_mat = combine_transforms(cad_mat, _BONE_FBX_TO_CAD)
            pos, rot, scl = _decompose_matrix(cad_mat)
        if any(abs(v) > IDENTITY_ATOL for v in pos):
            cad_obj.position = pos
        if any(abs(v) > IDENTITY_ATOL for v in rot):
            cad_obj.rotation = rot
        if any(abs(v - 1.0) > IDENTITY_ATOL for v in scl):
            cad_obj.scale = scl

    def _build_cad_subtree(mid: Any, parent_is_bone: bool = False) -> Optional[Union[MeshObject, ObjectGroup]]:
        if mid in visited_models or mid not in models:
            return None
        visited_models.add(mid)
        mdata = models[mid]
        is_bone = _is_bone_model(mid)

        leaf_mesh: Optional[MeshObject] = None
        gid = model_to_geom.get(mid)
        if gid is not None and gid in geometries:
            used_geoms.add(gid)
            gdata = geometries[gid]
            verts = gdata["vertices"]
            faces = gdata["faces"]
            if len(verts) > 0 and len(faces) > 0:
                model_mat_ids = model_to_mats.get(mid, [])
                color, mat_groups, face_mat_idx = _build_material_groups(
                    faces,
                    gdata.get("face_material_indices"),
                    model_mat_ids,
                    materials,
                )
                obj_name = mdata["name"] or gdata["name"] or "Mesh"
                if split_by_material and len(mat_groups) > 1:
                    mat_parts: List[MeshObject] = []
                    for mat_name, minfo in mat_groups.items():
                        v_idx = minfo["vertex_indices"]
                        f_idx = minfo["face_indices"]
                        sub_verts = verts[v_idx].copy()
                        remap = np.full(len(verts), -1, dtype=np.int32)
                        remap[v_idx] = np.arange(len(v_idx), dtype=np.int32)
                        sub_faces = remap[faces[f_idx]]
                        part = MeshObject(
                            name=f"{obj_name}_{mat_name}",
                            vertices=sub_verts,
                            faces=sub_faces,
                            color=tuple(minfo["color"]),
                            user_data={
                                "material_name": mat_name,
                                "material_index": minfo["material_index"],
                                "source_vertex_indices": v_idx,
                                "source_face_indices": f_idx,
                            },
                        )
                        mat_parts.append(part)
                    leaf_mesh = ObjectGroup(name=obj_name, objects=mat_parts)
                else:
                    leaf_mesh = MeshObject(name=obj_name, vertices=verts, faces=faces, color=color)
                    if mat_groups:
                        leaf_mesh.material_groups = mat_groups
                    if face_mat_idx is not None:
                        leaf_mesh.face_material_indices = face_mat_idx
                    if gid in geom_to_skin:
                        pending_skins.append((leaf_mesh, geom_to_skin[gid]))

        child_objs: List[MeshObject] = []
        for child_mid in children_by_parent.get(mid, []):
            child_cad = _build_cad_subtree(child_mid, parent_is_bone=is_bone)
            if child_cad is not None:
                child_objs.append(child_cad)

        attr_id = model_to_attr.get(mid)
        if is_bone:
            bone_len = node_attrs[attr_id]["length"] if attr_id is not None and attr_id in node_attrs else FBX_DEFAULT_BONE_LENGTH
            bone_obj = Bone(name=mdata["name"] or "Bone", length=bone_len, objects=child_objs or None)
            _apply_local_transform(bone_obj, mdata, is_bone=True, parent_is_bone=parent_is_bone)
            created_bones[mid] = bone_obj
            return bone_obj

        if child_objs:
            if leaf_mesh is not None:
                child_objs.insert(0, leaf_mesh)
            grp = ObjectGroup(name=mdata["name"] or "ObjectGroup", objects=child_objs)
            _apply_local_transform(grp, mdata, is_bone=False, parent_is_bone=parent_is_bone)
            return grp

        if leaf_mesh is not None:
            _apply_local_transform(leaf_mesh, mdata, is_bone=False, parent_is_bone=parent_is_bone)
            return leaf_mesh
        return None

    # 4. Build hierarchical CAD tree from root models
    built_objects: List[MeshObject] = []
    for root_mid in children_by_parent.get(FBX_ROOT_NODE_ID, []):
        cad_item = _build_cad_subtree(root_mid)
        if cad_item is not None:
            built_objects.append(cad_item)

    # 5. Reconstruct SkinBindings after all Bones and Meshes are instantiated
    for target_mesh, skin_id in pending_skins:
        cluster_ids = skin_to_clusters.get(skin_id, [])
        bones_list: List[Bone] = []
        bind_mats: List[np.ndarray] = []
        mesh_bind_mat: Optional[np.ndarray] = None
        n_verts = len(target_mesh.vertices)
        weight_cols: List[np.ndarray] = []

        for cid in cluster_ids:
            bone_mid = cluster_to_bone.get(cid)
            bone_obj = created_bones.get(bone_mid) if bone_mid is not None else None
            if bone_obj is None:
                continue
            cdata = deformers[cid]
            col = np.zeros(n_verts, dtype=np.float32)
            idx_arr = cdata["indexes"]
            w_arr = cdata["weights"]
            if len(idx_arr) > 0 and len(idx_arr) == len(w_arr):
                valid = (idx_arr >= 0) & (idx_arr < n_verts)
                col[idx_arr[valid]] = w_arr[valid].astype(np.float32)
            bones_list.append(bone_obj)
            bind_mats.append(combine_transforms(cdata["transform_link"], _BONE_FBX_TO_CAD))
            weight_cols.append(col)
            if mesh_bind_mat is None:
                mesh_bind_mat = cdata["transform"]

        if bones_list:
            weights_mat = np.column_stack(weight_cols)
            skin_type = deformers[skin_id].get("skin_type", "DualQuaternion")
            skin_method = SkinMethod.CLASSIC_LINEAR if skin_type == "Linear" else SkinMethod.DUAL_QUATERNION
            binding = SkinBinding(
                bones=bones_list,
                rest_vertices=target_mesh.vertices,
                target_mesh=target_mesh,
                weights=weights_mat,
                bind_matrices=bind_mats,
                mesh_bind_matrix=mesh_bind_mat,
                skin_method=skin_method,
            )
            target_mesh.skin_binding = binding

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
        if not single.name or single.name in FBX_GENERIC_NAMES:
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
    timestamp: Optional[datetime] = None,
    **kwargs: Any,
) -> bytes:
    """
    Export a 3D CAD model, assembly, or trimesh object to FBX bytes in memory.

    Args:
        model: MeshObject, CADPart, ObjectGroup, CADAssembly, trimesh.Trimesh, or trimesh.Scene.
        unit: Coordinate unit ('mm', 'cm', 'm', 'inch', 'ft'). Default is 'mm'.
        ascii: If True, emit ASCII FBX instead of Binary FBX 7.4.
        compress: If True (default), zlib-compress vertex/index arrays in Binary FBX.
        timestamp: Optional creation timestamp for FBXHeaderExtension (defaults to now).

    Returns:
        Raw bytes of the FBX file.
    """
    nodes = _build_fbx_document(model, unit=unit, compress=compress, timestamp=timestamp)
    if ascii:
        return _serialize_fbx_ascii(nodes)
    return _serialize_fbx_binary(nodes)


def export_fbx(
    model: Union[MeshObject, CADPart, ObjectGroup, Any],
    file_path: Union[str, Path],
    unit: str = "mm",
    ascii: bool = False,
    compress: bool = True,
    timestamp: Optional[datetime] = None,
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
        timestamp: Optional creation timestamp for FBXHeaderExtension (defaults to now).

    Returns:
        Resolved Path to the saved .fbx file.
    """
    p = Path(file_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = export_fbx_to_bytes(model, unit=unit, ascii=ascii, compress=compress, timestamp=timestamp, **kwargs)
    p.write_bytes(data)
    return p


def load_fbx_from_bytes(
    data: bytes,
    name: str = "imported_fbx",
    split_by_material: bool = False,
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load an FBX model (Binary or ASCII) from raw bytes in memory.

    Args:
        data: Raw bytes of the .fbx file.
        name: Fallback name for the imported model or group.
        split_by_material: If True, split multi-material meshes into an ObjectGroup
            with one child MeshObject per FBX material group.

    Returns:
        MeshObject (single mesh) or ObjectGroup (multi-mesh scene/assembly).
    """
    if not data:
        raise CADDomainError(
            code=FBX_IMPORT_ERROR_CODE,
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
        return _nodes_to_cad(nodes, name=name, split_by_material=split_by_material)
    except Exception as e:
        raise CADDomainError(
            code=FBX_IMPORT_ERROR_CODE,
            title="FBX Import Failed",
            message=f"Failed to parse FBX data: {e}",
        ) from e


def load_fbx(
    file_path: Union[str, Path],
    split_by_material: bool = False,
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load an Autodesk FBX (.fbx) file from disk into a CAD MeshObject or ObjectGroup.

    Args:
        file_path: Path to the .fbx file.
        split_by_material: If True, split multi-material meshes into per-material MeshObjects.

    Returns:
        MeshObject or ObjectGroup representation of the 3D model.
    """
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"FBX file not found: {p}")
    data = p.read_bytes()
    return load_fbx_from_bytes(data, name=p.stem, split_by_material=split_by_material, **kwargs)


def is_fbx_file(source: Union[str, Path, bytes, io.BytesIO]) -> bool:
    """Detect whether a file path, byte buffer, or stream is a Binary or ASCII FBX file."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.suffix.lower() == ".fbx":
            return True
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    head = f.read(FBX_SNIFF_BYTES)
                return is_fbx_file(head)
            except Exception:
                return False
        return False
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source[:FBX_SNIFF_BYTES])
        if raw.startswith(FBX_BINARY_MAGIC):
            return True
        text = raw.decode("utf-8", errors="ignore")
        return "; FBX" in text or "FBXHeaderExtension:" in text
    elif hasattr(source, "read") and hasattr(source, "seek"):
        try:
            pos = source.tell()
            head = source.read(FBX_SNIFF_BYTES)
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
                    verts = cad_obj.get_vertices()
                    faces = cad_obj.get_faces()
                    return {
                        "vertices": verts,
                        "faces": faces,
                        "metadata": {"name": cad_obj.name},
                    }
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
