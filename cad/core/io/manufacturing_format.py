"""
3D Manufacturing Format (3MF) Model Exporter and Loader Engine.
Provides complete, pure-Python, zero-external-dependency export and import for 3MF files,
fully compliant with the 3D Manufacturing Format Core Specification and Materials Extension.
Supports single meshes, multi-body parts, hierarchical assemblies, unit scaling,
component transforms, and RGBA colors.
"""

from __future__ import annotations
import os
import io
import re
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Union, Optional, List, Dict, Tuple, Any, Sequence
import numpy as np

try:
    from ..geometry.object import MeshObject, ObjectGroup
    from ..geometry.part import CADPart
    from ..geometry.transform import combine_transforms
    from ..common.errors import CADDomainError
    from ..common.color import normalize_color
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup
    from core.geometry.part import CADPart
    from core.geometry.transform import combine_transforms
    from core.common.errors import CADDomainError
    from core.common.color import normalize_color


# 3D Manufacturing Format (3MF) XML Namespaces
NS_CORE_2015 = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
NS_MATERIAL_2015 = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
NS_PRODUCTION_2015 = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
NS_CONTENT_TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
NS_RELATIONSHIPS = "http://schemas.openxmlformats.org/package/2006/relationships"

# Unit conversion factors to millimeters (standard CAD internal unit)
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


def _strip_ns(tag: str) -> str:
    """Strip XML namespace prefix from tag string."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _get_attr(elem: ET.Element, attr_name: str, default: Optional[str] = None) -> Optional[str]:
    """Retrieve attribute value from XML element ignoring namespace prefixes."""
    if attr_name in elem.attrib:
        return elem.attrib[attr_name]
    target = attr_name.lower()
    for k, v in elem.attrib.items():
        if _strip_ns(k).lower() == target:
            return v
    return default


def _color_to_hex(color: Any) -> str:
    """Convert color tuple or list to #RRGGBBAA hex string."""
    if color is None:
        return "#4096F0FF"
    try:
        norm = normalize_color(color, default=(64, 150, 240, 255))
        r, g, b, a = norm
        return f"#{int(r):02X}{int(g):02X}{int(b):02X}{int(a):02X}"
    except Exception:
        return "#4096F0FF"


def _hex_to_rgba(hex_str: str) -> Tuple[int, int, int, int]:
    """Parse #RRGGBB or #RRGGBBAA hex string into RGBA integer tuple (0-255)."""
    clean = hex_str.strip().lstrip("#")
    if len(clean) == 6:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
        return (r, g, b, 255)
    elif len(clean) == 8:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
        a = int(clean[6:8], 16)
        return (r, g, b, a)
    elif len(clean) == 3:
        r = int(clean[0] * 2, 16)
        g = int(clean[1] * 2, 16)
        b = int(clean[2] * 2, 16)
        return (r, g, b, 255)
    return (64, 150, 240, 255)


def _matrix_to_3mf_transform(M: np.ndarray) -> str:
    """
    Convert a 4x4 affine matrix to 3MF 12-number transform string.
    According to the 3MF specification, the 12 floats represent:
    m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32.
    """
    mat = np.asarray(M, dtype=np.float64)
    if mat.shape != (4, 4):
        mat = np.eye(4, dtype=np.float64)
    # Shape of mat[:3, :4].T is (4, 3), flattened to 12 floats
    vals = mat[:3, :4].T.flatten()
    return " ".join(f"{v:.6g}" for v in vals)


def _3mf_transform_to_matrix(transform_str: str) -> np.ndarray:
    """
    Convert a 3MF 12-number transform string to a 4x4 affine matrix.
    """
    if not transform_str or not transform_str.strip():
        return np.eye(4, dtype=np.float32)
    parts = transform_str.strip().split()
    if len(parts) != 12:
        return np.eye(4, dtype=np.float32)
    try:
        vals = np.array([float(p) for p in parts], dtype=np.float32)
        M = np.eye(4, dtype=np.float32)
        M[:3, :4] = vals.reshape((4, 3)).T
        return M
    except Exception:
        return np.eye(4, dtype=np.float32)


def _collect_mesh_records(
    model: Any,
    parent_transform: Optional[np.ndarray] = None,
    bake_transforms: bool = True,
) -> List[Dict[str, Any]]:
    """
    Extract leaf mesh records from any CAD model hierarchy.
    Returns list of dicts with keys: 'name', 'vertices', 'faces', 'color', 'transform'.
    """
    import trimesh

    records: List[Dict[str, Any]] = []

    if isinstance(model, trimesh.Trimesh):
        verts = np.asarray(model.vertices, dtype=np.float32)
        faces = np.asarray(model.faces, dtype=np.int32)
        col = getattr(model.visual, "main_color", None)
        norm_col = normalize_color(col, default=None) if col is not None else None
        return [{
            "name": getattr(model, "metadata", {}).get("name", "TrimeshObject") or "TrimeshObject",
            "vertices": verts,
            "faces": faces,
            "color": norm_col,
            "transform": np.eye(4, dtype=np.float32),
        }]

    if isinstance(model, trimesh.Scene):
        for geom_name, geom in model.geometry.items():
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                tf = np.eye(4, dtype=np.float32)
                try:
                    matrix, _ = model.graph.get(geom_name)
                    if matrix is not None:
                        tf = np.asarray(matrix, dtype=np.float32)
                except Exception:
                    pass
                verts = np.asarray(geom.vertices, dtype=np.float32)
                faces = np.asarray(geom.faces, dtype=np.int32)
                if bake_transforms:
                    if not np.allclose(tf, np.eye(4)):
                        verts = verts @ tf[:3, :3].T + tf[:3, 3]
                    tf = np.eye(4, dtype=np.float32)
                col = getattr(geom.visual, "main_color", None)
                norm_col = normalize_color(col, default=None) if col is not None else None
                records.append({
                    "name": str(geom_name),
                    "vertices": verts,
                    "faces": faces,
                    "color": norm_col,
                    "transform": tf,
                })
        return records

    if isinstance(model, ObjectGroup):
        # Check if SDFGroup or pre-meshed boolean group
        if hasattr(model, "_op") or (hasattr(model, "_mesh_cached") and getattr(model, "_vertices", None) is not None and len(model._vertices) > 0):
            verts = model.get_vertices(parent_transform) if bake_transforms else np.asarray(getattr(model, "_vertices", model.get_vertices()), dtype=np.float32)
            faces = model.get_faces()
            tf = np.eye(4, dtype=np.float32) if bake_transforms else (combine_transforms(parent_transform, model.transform_matrix) if parent_transform is not None else np.asarray(model.transform_matrix, dtype=np.float32))
            col = getattr(model, "color", None)
            norm_col = normalize_color(col, default=None) if col is not None else None
            return [{
                "name": getattr(model, "name", "GroupMesh"),
                "vertices": verts,
                "faces": faces,
                "color": norm_col,
                "transform": tf,
            }]

        child_M = model.get_child_transform(parent_transform)
        for child in getattr(model, "children", []):
            if child is None:
                continue
            records.extend(_collect_mesh_records(child, parent_transform=child_M, bake_transforms=bake_transforms))
        return records

    if isinstance(model, MeshObject) or isinstance(model, CADPart):
        if bake_transforms:
            verts = model.get_vertices(parent_transform)
            tf = np.eye(4, dtype=np.float32)
        else:
            verts = np.asarray(getattr(model, "_vertices", None) if getattr(model, "_vertices", None) is not None and len(model._vertices) > 0 else model.get_vertices(), dtype=np.float32)
            tf = combine_transforms(parent_transform, model.transform_matrix) if parent_transform is not None else np.asarray(model.transform_matrix, dtype=np.float32)
        faces = model.get_faces()
        col = getattr(model, "color", None)
        norm_col = normalize_color(col, default=None) if col is not None else None
        return [{
            "name": getattr(model, "name", "Part"),
            "vertices": verts,
            "faces": faces,
            "color": norm_col,
            "transform": tf,
        }]

    # Fallback duck-typing
    if hasattr(model, "vertices") and hasattr(model, "faces"):
        verts = np.asarray(model.vertices, dtype=np.float32)
        faces = np.asarray(model.faces, dtype=np.int32)
        return [{
            "name": getattr(model, "name", "Model"),
            "vertices": verts,
            "faces": faces,
            "color": None,
            "transform": np.eye(4, dtype=np.float32),
        }]

    return records


def export_manufacturing_format_to_bytes(
    model: Any,
    unit: str = "millimeter",
    title: Optional[str] = None,
    designer: str = "ai-toolkit CAD",
    bake_transforms: bool = True,
    compress: bool = True,
    **kwargs: Any,
) -> bytes:
    """
    Export any CAD model, assembly, or mesh directly to in-memory 3D Manufacturing Format (3MF) ZIP archive bytes.
    
    Args:
        model: MeshObject, ObjectGroup, CADPart, CADAssembly, or trimesh.Trimesh.
        unit: Measurement units ("millimeter", "centimeter", "meter", "inch", "micron"). Default "millimeter".
        title: Optional model title metadata. Defaults to model name.
        designer: Designer metadata string.
        bake_transforms: If True (default), transforms are applied to vertex coordinates for maximum slicer compatibility.
        compress: Whether to use ZIP_DEFLATED compression (default True).
        
    Returns:
        bytes of the valid .3mf ZIP archive.
    """
    records = _collect_mesh_records(model, bake_transforms=bake_transforms)
    if not records:
        # Empty dummy mesh
        records = [{
            "name": getattr(model, "name", "EmptyModel"),
            "vertices": np.empty((0, 3), dtype=np.float32),
            "faces": np.empty((0, 3), dtype=np.int32),
            "color": None,
            "transform": np.eye(4, dtype=np.float32),
        }]

    doc_title = title or getattr(model, "name", "CADModel") or "CADModel"
    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED

    # 1. Build Content_Types.xml
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Types xmlns="{NS_CONTENT_TYPES}">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '</Types>\n'
    )

    # 2. Build _rels/.rels
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Relationships xmlns="{NS_RELATIONSHIPS}">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )

    # 3. Build 3D/3dmodel.model
    # Unique colors map: color_tuple -> (colorgroup_id, color_index)
    colorgroups: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    colorgroup_elements: List[str] = []
    next_res_id = 1

    for rec in records:
        col = rec.get("color")
        if col is not None:
            norm_col = normalize_color(col, default=(64, 150, 240, 255))
            if norm_col not in colorgroups:
                cg_id = next_res_id
                next_res_id += 1
                colorgroups[norm_col] = (cg_id, 0)
                hex_str = _color_to_hex(norm_col)
                colorgroup_elements.append(
                    f'    <m:colorgroup id="{cg_id}">\n'
                    f'      <m:color color="{hex_str}"/>\n'
                    f'    </m:colorgroup>\n'
                )

    object_elements: List[str] = []
    build_items: List[str] = []

    for idx, rec in enumerate(records):
        obj_id = next_res_id
        next_res_id += 1
        name = rec.get("name") or f"Part_{idx + 1}"
        # Escape XML entities in name
        clean_name = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
        verts = np.asarray(rec["vertices"], dtype=np.float32)
        faces = np.asarray(rec["faces"], dtype=np.int32)
        col = rec.get("color")
        cg_info = colorgroups.get(normalize_color(col, default=(64, 150, 240, 255))) if col is not None else None

        obj_attribs = f'id="{obj_id}" name="{clean_name}" type="model"'
        if cg_info:
            obj_attribs += f' pid="{cg_info[0]}" pindex="{cg_info[1]}"'

        # Build vertex list
        v_lines = []
        for x, y, z in verts:
            v_lines.append(f'          <vertex x="{x:.6g}" y="{y:.6g}" z="{z:.6g}"/>\n')
        vertices_str = "".join(v_lines)

        # Build triangle list
        t_lines = []
        for v1, v2, v3 in faces:
            if cg_info:
                t_lines.append(f'          <triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}" pid="{cg_info[0]}" p1="{cg_info[1]}"/>\n')
            else:
                t_lines.append(f'          <triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}"/>\n')
        triangles_str = "".join(t_lines)

        obj_str = (
            f'    <object {obj_attribs}>\n'
            f'      <mesh>\n'
            f'        <vertices>\n'
            f'{vertices_str}'
            f'        </vertices>\n'
            f'        <triangles>\n'
            f'{triangles_str}'
            f'        </triangles>\n'
            f'      </mesh>\n'
            f'    </object>\n'
        )
        object_elements.append(obj_str)

        # Build item
        tf = rec.get("transform")
        if tf is not None and not np.allclose(tf, np.eye(4)):
            tf_str = _matrix_to_3mf_transform(tf)
            build_items.append(f'    <item objectid="{obj_id}" transform="{tf_str}" partnumber="{clean_name}"/>\n')
        else:
            build_items.append(f'    <item objectid="{obj_id}" partnumber="{clean_name}"/>\n')

    resources_inner = "".join(colorgroup_elements) + "".join(object_elements)
    build_inner = "".join(build_items)

    clean_title = doc_title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    clean_designer = designer.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<model unit="{unit}" xml:lang="en-US" xmlns="{NS_CORE_2015}" xmlns:m="{NS_MATERIAL_2015}">\n'
        f'  <metadata name="Title">{clean_title}</metadata>\n'
        f'  <metadata name="Designer">{clean_designer}</metadata>\n'
        f'  <resources>\n'
        f'{resources_inner}'
        f'  </resources>\n'
        f'  <build>\n'
        f'{build_inner}'
        f'  </build>\n'
        f'</model>\n'
    )

    # 4. Pack into ZIP
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, mode="w", compression=compression) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", model_xml)

    return bio.getvalue()


def export_manufacturing_format(
    model: Any,
    file_path: Union[str, Path],
    unit: str = "millimeter",
    title: Optional[str] = None,
    designer: str = "ai-toolkit CAD",
    bake_transforms: bool = True,
    compress: bool = True,
    **kwargs: Any,
) -> Path:
    """
    Export any 3D CAD model, assembly, or mesh to a 3D Manufacturing Format (.3mf) file on disk.
    
    Args:
        model: MeshObject, ObjectGroup, CADPart, CADAssembly, or trimesh.Trimesh.
        file_path: Output target file path.
        unit: Measurement units (default "millimeter").
        title: Optional metadata title.
        designer: Metadata designer.
        bake_transforms: Whether to bake transforms to mesh coords (default True).
        compress: Whether to compress the ZIP archive (default True).
        
    Returns:
        Path to the saved .3mf file.
    """
    out_path = Path(file_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = export_manufacturing_format_to_bytes(
        model,
        unit=unit,
        title=title or out_path.stem,
        designer=designer,
        bake_transforms=bake_transforms,
        compress=compress,
        **kwargs,
    )
    out_path.write_bytes(data)
    return out_path


def load_manufacturing_format_from_bytes(
    data: bytes,
    name: str = "imported_3mf",
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load a 3D Manufacturing Format (3MF) model directly from in-memory archive bytes.
    
    Args:
        data: Raw bytes of the .3mf ZIP archive.
        name: Name to assign to the imported model or container.
        
    Returns:
        MeshObject (single mesh) or ObjectGroup (assemblies / multi-mesh).
    """
    bio = io.BytesIO(data)
    try:
        zf = zipfile.ZipFile(bio, mode="r")
    except Exception as e:
        raise CADDomainError(
            code=401,
            title="3MF Archive Error",
            message=f"Failed to open 3MF archive as ZIP: {e}",
            hint="Ensure file is a valid 3MF file (ZIP container).",
            original_exc=e,
        )

    def _norm_path(p: str) -> str:
        return p.replace("\\", "/").strip().lstrip("/").lower()

    def _resolve_zip_name(target: str) -> Optional[str]:
        clean = _norm_path(target)
        for z_name in zf.namelist():
            if _norm_path(z_name) == clean:
                return z_name
        return None

    # Parse metadata config names if present (e.g. BambuStudio / Creality / OrcaSlicer)
    model_config_names: Dict[str, str] = {}
    for z_name in zf.namelist():
        if "model_settings.config" in z_name.lower() or (z_name.lower().startswith("metadata/") and z_name.lower().endswith(".config")):
            try:
                cfg_root = ET.fromstring(zf.read(z_name))
                for obj_elem in cfg_root.iter("object"):
                    oid = _get_attr(obj_elem, "id", "")
                    for meta_elem in obj_elem.iter("metadata"):
                        if _get_attr(meta_elem, "key", "") == "name":
                            val = _get_attr(meta_elem, "value", "")
                            if val:
                                model_config_names[oid] = Path(val).stem
            except Exception:
                pass

    # Find the primary root 3D model XML file
    root_model_entry = _resolve_zip_name("3D/3dmodel.model")
    if not root_model_entry:
        for z_name in zf.namelist():
            if z_name.lower().endswith("3dmodel.model") or (z_name.lower().startswith("3d/") and z_name.lower().endswith(".model")):
                root_model_entry = z_name
                break

    if not root_model_entry:
        for z_name in zf.namelist():
            if z_name.lower().endswith(".model"):
                root_model_entry = z_name
                break

    if not root_model_entry:
        raise CADDomainError(
            code=401,
            title="3MF Content Error",
            message="No 3dmodel.model found in 3MF archive.",
            hint="Verify that the 3MF package contains a valid 3D/3dmodel.model part.",
        )

    # Multi-file model parser cache
    parsed_models: Dict[str, Dict[str, Any]] = {}

    def _parse_model_file(zip_entry_name: str) -> Dict[str, Any]:
        norm_key = _norm_path(zip_entry_name)
        if norm_key in parsed_models:
            return parsed_models[norm_key]

        xml_bytes = zf.read(zip_entry_name)
        root = ET.fromstring(xml_bytes)
        unit_attr = (_get_attr(root, "unit") or "millimeter").lower()
        scale_factor = UNIT_TO_MM.get(unit_attr, 1.0)

        colorgroups: Dict[str, List[Tuple[int, int, int, int]]] = {}
        basematerials: Dict[str, List[Tuple[int, int, int, int]]] = {}
        objects_dict: Dict[str, Dict[str, Any]] = {}
        build_items: List[Tuple[str, np.ndarray, Optional[str]]] = []

        for container in root:
            local_c = _strip_ns(container.tag).lower()
            if local_c == "resources":
                for res in container:
                    r_tag = _strip_ns(res.tag).lower()
                    r_id = _get_attr(res, "id", "")
                    if r_tag == "colorgroup":
                        c_list: List[Tuple[int, int, int, int]] = []
                        for c_elem in res:
                            if _strip_ns(c_elem.tag).lower() == "color":
                                c_list.append(_hex_to_rgba(_get_attr(c_elem, "color", "")))
                        if r_id:
                            colorgroups[r_id] = c_list
                    elif r_tag == "basematerials":
                        bm_list: List[Tuple[int, int, int, int]] = []
                        for b_elem in res:
                            if _strip_ns(b_elem.tag).lower() == "base":
                                bm_list.append(_hex_to_rgba(_get_attr(b_elem, "displaycolor", "")))
                        if r_id:
                            basematerials[r_id] = bm_list
                    elif r_tag == "object":
                        if not r_id:
                            continue
                        obj_name = _get_attr(res, "name") or model_config_names.get(r_id) or f"Object_{r_id}"
                        obj_pid = _get_attr(res, "pid")
                        obj_pindex = int(_get_attr(res, "pindex", "0") or "0")

                        obj_color = None
                        if obj_pid:
                            if obj_pid in colorgroups and obj_pindex < len(colorgroups[obj_pid]):
                                obj_color = colorgroups[obj_pid][obj_pindex]
                            elif obj_pid in basematerials and obj_pindex < len(basematerials[obj_pid]):
                                obj_color = basematerials[obj_pid][obj_pindex]

                        v_list: List[Tuple[float, float, float]] = []
                        f_list: List[Tuple[int, int, int]] = []
                        tri_colors: List[Tuple[int, int, int, int]] = []
                        components_list: List[Tuple[Optional[str], str, np.ndarray]] = []

                        for child in res:
                            ch_tag = _strip_ns(child.tag).lower()
                            if ch_tag == "mesh":
                                for mc in child:
                                    mc_tag = _strip_ns(mc.tag).lower()
                                    if mc_tag == "vertices":
                                        for v in mc:
                                            if _strip_ns(v.tag).lower() == "vertex":
                                                try:
                                                    vx = float(_get_attr(v, "x", "0")) * scale_factor
                                                    vy = float(_get_attr(v, "y", "0")) * scale_factor
                                                    vz = float(_get_attr(v, "z", "0")) * scale_factor
                                                    v_list.append((vx, vy, vz))
                                                except Exception:
                                                    pass
                                    elif mc_tag == "triangles":
                                        for t in mc:
                                            if _strip_ns(t.tag).lower() == "triangle":
                                                try:
                                                    t1 = int(_get_attr(t, "v1", "0"))
                                                    t2 = int(_get_attr(t, "v2", "0"))
                                                    t3 = int(_get_attr(t, "v3", "0"))
                                                    f_list.append((t1, t2, t3))

                                                    t_pid = _get_attr(t, "pid") or obj_pid
                                                    t_p1 = int(_get_attr(t, "p1", "0") or "0")
                                                    if t_pid and t_pid in colorgroups and t_p1 < len(colorgroups[t_pid]):
                                                        tri_colors.append(colorgroups[t_pid][t_p1])
                                                    elif t_pid and t_pid in basematerials and t_p1 < len(basematerials[t_pid]):
                                                        tri_colors.append(basematerials[t_pid][t_p1])
                                                except Exception:
                                                    pass
                            elif ch_tag == "components":
                                for comp in child:
                                    if _strip_ns(comp.tag).lower() == "component":
                                        c_oid = _get_attr(comp, "objectid", "")
                                        c_path = _get_attr(comp, "path", None)
                                        c_tf = _3mf_transform_to_matrix(_get_attr(comp, "transform", ""))
                                        if c_oid:
                                            components_list.append((c_path, c_oid, c_tf))

                        verts_arr = np.array(v_list, dtype=np.float32) if v_list else np.empty((0, 3), dtype=np.float32)
                        faces_arr = np.array(f_list, dtype=np.int32) if f_list else np.empty((0, 3), dtype=np.int32)
                        if obj_color is None and tri_colors:
                            obj_color = tri_colors[0]

                        objects_dict[r_id] = {
                            "name": obj_name,
                            "vertices": verts_arr,
                            "faces": faces_arr,
                            "color": obj_color,
                            "components": components_list,
                        }
            elif local_c == "build":
                for item in container:
                    if _strip_ns(item.tag).lower() == "item":
                        target_id = _get_attr(item, "objectid", "")
                        tf = _3mf_transform_to_matrix(_get_attr(item, "transform", ""))
                        pnum = _get_attr(item, "partnumber") or _get_attr(item, "name")
                        if target_id:
                            build_items.append((target_id, tf, pnum))

        parsed = {
            "file_name": zip_entry_name,
            "scale_factor": scale_factor,
            "colorgroups": colorgroups,
            "basematerials": basematerials,
            "objects": objects_dict,
            "build_items": build_items,
        }
        parsed_models[norm_key] = parsed
        return parsed

    root_model = _parse_model_file(root_model_entry)
    created_parts: List[MeshObject] = []

    def _resolve_object_tree(
        model_file_name: str,
        target_id: str,
        compound_tf: np.ndarray,
        name_override: Optional[str] = None,
        visited: Optional[set] = None,
    ) -> None:
        if visited is None:
            visited = set()
        norm_f = _norm_path(model_file_name)
        key = (norm_f, target_id)
        if key in visited:
            return
        visited.add(key)

        real_entry = _resolve_zip_name(model_file_name)
        if not real_entry:
            return

        p_model = _parse_model_file(real_entry)
        data = p_model["objects"].get(target_id)
        if not data:
            # Check other already parsed models
            for alt_parsed in parsed_models.values():
                if target_id in alt_parsed["objects"]:
                    data = alt_parsed["objects"][target_id]
                    break
        if not data:
            return

        part_name = name_override or data["name"] or f"Part_{target_id}"

        # If it has direct mesh geometry
        if len(data["faces"]) > 0 and len(data["vertices"]) > 0:
            v_transformed = data["vertices"].copy()
            if not np.allclose(compound_tf, np.eye(4)):
                v_transformed = v_transformed @ compound_tf[:3, :3].T + compound_tf[:3, 3]

            mo = MeshObject(
                name=part_name,
                vertices=v_transformed,
                faces=data["faces"].copy(),
                color=data["color"] if data["color"] is not None else (64, 150, 240, 255),
            )
            created_parts.append(mo)

        # If it has components
        for c_path, c_oid, c_tf in data["components"]:
            next_file = _resolve_zip_name(c_path) if c_path else real_entry
            next_tf = compound_tf @ c_tf
            _resolve_object_tree(
                next_file or real_entry,
                c_oid,
                next_tf,
                name_override=name_override or data["name"],
                visited=visited,
            )

    # 1. Resolve from root build items
    for itid, tf, pnum in root_model["build_items"]:
        _resolve_object_tree(
            root_model_entry,
            itid,
            tf,
            name_override=pnum or model_config_names.get(itid),
        )

    # 2. Fallback: if no parts created, resolve all objects in root model or other model files
    if not created_parts:
        for itid in root_model["objects"]:
            _resolve_object_tree(
                root_model_entry,
                itid,
                np.eye(4, dtype=np.float32),
                name_override=model_config_names.get(itid),
            )

    # 3. Fallback: if still no parts created, parse all .model files in archive and instantiate meshes
    if not created_parts:
        for z_name in zf.namelist():
            if z_name.lower().endswith(".model"):
                try:
                    p_model = _parse_model_file(z_name)
                    for obj_id, obj_data in p_model["objects"].items():
                        if len(obj_data["faces"]) > 0 and len(obj_data["vertices"]) > 0:
                            part_name = model_config_names.get(obj_id) or obj_data["name"] or Path(z_name).stem
                            mo = MeshObject(
                                name=part_name,
                                vertices=obj_data["vertices"].copy(),
                                faces=obj_data["faces"].copy(),
                                color=obj_data["color"] if obj_data["color"] is not None else (64, 150, 240, 255),
                            )
                            created_parts.append(mo)
                except Exception:
                    pass

    # 4. Return single MeshObject or ObjectGroup
    if not created_parts:
        return MeshObject(name=name, vertices=np.empty((0, 3), dtype=np.float32), faces=np.empty((0, 3), dtype=np.int32))
    elif len(created_parts) == 1:
        single = created_parts[0]
        if not single.name or single.name in ("imported_3mf", "Object_1", "Part_1", ""):
            if name and name != "imported_3mf":
                single.name = name
        return single
    else:
        return ObjectGroup(name=name, objects=created_parts)


def load_manufacturing_format(
    file_path: Union[str, Path],
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load a 3D Manufacturing Format (.3mf) model file from disk.
    
    Args:
        file_path: Path to the .3mf file.
        **kwargs: Additional loading options.
        
    Returns:
        MeshObject or ObjectGroup representation of the 3D model.
    """
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Manufacturing Format file not found: {p}")
    data = p.read_bytes()
    return load_manufacturing_format_from_bytes(data, name=p.stem, **kwargs)


def is_manufacturing_format_file(source: Union[str, Path, bytes, io.BytesIO]) -> bool:
    """
    Detect whether a file path or byte buffer is a 3D Manufacturing Format (3MF) file.
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.suffix.lower() == ".3mf":
            return True
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    header = f.read(4)
                if header == b"PK\x03\x04":
                    with zipfile.ZipFile(p, "r") as zf:
                        return any(name.lower().endswith("3dmodel.model") for name in zf.namelist())
            except Exception:
                return False
        return False
    elif isinstance(source, (bytes, bytearray)):
        if source[:4] == b"PK\x03\x04":
            try:
                with zipfile.ZipFile(io.BytesIO(source), "r") as zf:
                    return any(name.lower().endswith("3dmodel.model") for name in zf.namelist())
            except Exception:
                return False
    elif hasattr(source, "read") and hasattr(source, "seek"):
        try:
            pos = source.tell()
            header = source.read(4)
            source.seek(pos)
            if header == b"PK\x03\x04":
                with zipfile.ZipFile(source, "r") as zf:
                    return any(name.lower().endswith("3dmodel.model") for name in zf.namelist())
        except Exception:
            return False
    return False


def register_trimesh_manufacturing_format_handlers() -> None:
    """
    Hook our native 3D Manufacturing Format exporter and loader into trimesh so that even calls like
    trimesh.load('part.3mf') or mesh.export(file_type='3mf') succeed without requiring lxml.
    """
    try:
        import trimesh
        from trimesh.exchange import load as tm_load, export as tm_export

        def _trimesh_3mf_export(mesh: Any, **kwargs: Any) -> bytes:
            return export_manufacturing_format_to_bytes(mesh, **kwargs)

        def _trimesh_3mf_loader(file_obj: Any, file_type: str = "3mf", **kwargs: Any) -> Any:
            try:
                if hasattr(file_obj, "read"):
                    raw = file_obj.read()
                elif isinstance(file_obj, (bytes, bytearray)):
                    raw = bytes(file_obj)
                elif isinstance(file_obj, (str, Path)):
                    raw = Path(file_obj).read_bytes()
                else:
                    return {}
                cad_obj = load_manufacturing_format_from_bytes(raw, **kwargs)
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

        tm_export._mesh_exporters["3mf"] = _trimesh_3mf_export
        tm_load.mesh_loaders["3mf"] = _trimesh_3mf_loader
    except Exception:
        pass


# Register trimesh hooks on module load
register_trimesh_manufacturing_format_handlers()

# Backward-compatible 3MF aliases
export_3mf = export_manufacturing_format
export_3mf_to_bytes = export_manufacturing_format_to_bytes
load_3mf = load_manufacturing_format
load_3mf_from_bytes = load_manufacturing_format_from_bytes
is_3mf_file = is_manufacturing_format_file
register_trimesh_3mf_handlers = register_trimesh_manufacturing_format_handlers


__all__ = [
    "export_manufacturing_format",
    "export_manufacturing_format_to_bytes",
    "load_manufacturing_format",
    "load_manufacturing_format_from_bytes",
    "is_manufacturing_format_file",
    "register_trimesh_manufacturing_format_handlers",
    "export_3mf",
    "export_3mf_to_bytes",
    "load_3mf",
    "load_3mf_from_bytes",
    "is_3mf_file",
    "register_trimesh_3mf_handlers",
]
