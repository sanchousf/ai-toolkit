"""
Pickle-free binary-framed IPC protocol for sandboxed CAD scene workers.

Frame wire format:

```text
[4 bytes big-endian uint32 header_len]
[header_len bytes UTF-8 JSON dict]
[concatenated raw C-contiguous binary buffers described in header["_buffers"]]
```

All arrays are validated against an explicit dtype allowlist and size caps.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO, Dict, List, Optional, Tuple
import numpy as np

from cad.core.common.sandbox_config import (
    DEFAULT_IPC_MAX_HEADER_BYTES as MAX_HEADER_BYTES,
    DEFAULT_IPC_MAX_PAYLOAD_BYTES as MAX_PAYLOAD_BYTES,
)
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart

ALLOWED_DTYPES = frozenset({
    "float32",
    "float64",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "bool",
})


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``stream`` or raise ``EOFError``."""
    if n == 0:
        return b""
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("IPC stream closed unexpectedly.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_frame(
    stream: BinaryIO,
    message: Dict[str, Any],
    buffers: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """Write a length-prefixed JSON header + raw contiguous numpy buffers to ``stream``."""
    payload = dict(message)
    raw_chunks: List[bytes] = []
    buf_meta: List[Dict[str, Any]] = []
    total_bytes = 0

    if buffers:
        for name, arr in buffers.items():
            np_arr = np.ascontiguousarray(arr)
            dtype_str = str(np_arr.dtype)
            if dtype_str not in ALLOWED_DTYPES:
                raise ValueError(f"Unsupported IPC array dtype: {dtype_str!r}")
            raw = np_arr.tobytes()
            total_bytes += len(raw)
            if total_bytes > MAX_PAYLOAD_BYTES:
                raise ValueError(f"IPC payload exceeds {MAX_PAYLOAD_BYTES} bytes limit.")
            buf_meta.append({
                "name": str(name),
                "dtype": dtype_str,
                "shape": [int(s) for s in np_arr.shape],
                "nbytes": len(raw),
            })
            raw_chunks.append(raw)

    if buf_meta:
        payload["_buffers"] = buf_meta

    header_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ValueError(f"IPC header exceeds {MAX_HEADER_BYTES} bytes limit.")

    stream.write(struct.pack(">I", len(header_bytes)))
    stream.write(header_bytes)
    for chunk in raw_chunks:
        stream.write(chunk)
    stream.flush()


def recv_frame(stream: BinaryIO) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Read and validate one IPC frame from ``stream``."""
    len_bytes = _read_exact(stream, 4)
    (header_len,) = struct.unpack(">I", len_bytes)
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise ValueError(f"Invalid IPC header length: {header_len}")

    header_raw = _read_exact(stream, header_len)
    message = json.loads(header_raw.decode("utf-8"))
    if not isinstance(message, dict):
        raise ValueError("IPC header must decode to a JSON object.")

    buffers: Dict[str, np.ndarray] = {}
    buf_meta = message.pop("_buffers", [])
    if not isinstance(buf_meta, list):
        raise ValueError("IPC '_buffers' metadata must be a list.")

    total_bytes = 0
    for entry in buf_meta:
        name = str(entry["name"])
        dtype_str = str(entry["dtype"])
        if dtype_str not in ALLOWED_DTYPES:
            raise ValueError(f"Disallowed IPC buffer dtype: {dtype_str!r}")
        shape = tuple(int(s) for s in entry["shape"])
        nbytes = int(entry["nbytes"])
        if nbytes < 0 or total_bytes + nbytes > MAX_PAYLOAD_BYTES:
            raise ValueError(f"IPC buffer size exceeds limit: {nbytes}")
        total_bytes += nbytes
        raw = _read_exact(stream, nbytes)
        arr = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()
        buffers[name] = arr

    return message, buffers


# ----------------------------------------------------------------------
# Pickle-free MeshObject / ObjectGroup / Bone / Skinning Serialization
# ----------------------------------------------------------------------


def _color_to_rgba_list(color: Any) -> List[int]:
    if color is None:
        return [64, 150, 240, 255]
    vals = list(color)
    if len(vals) == 3:
        vals.append(255)
    if len(vals) < 4:
        return [64, 150, 240, 255]
    vals = vals[:4]
    if any(isinstance(v, float) for v in vals) and all(0.0 <= float(v) <= 1.0 for v in vals):
        return [int(max(0, min(255, round(float(v) * 255.0)))) for v in vals]
    return [int(max(0, min(255, round(float(v))))) for v in vals]


def _serialize_transform(obj: Any) -> Dict[str, List[float]]:
    tf = getattr(obj, "_transform", None) or getattr(obj, "transform", None)
    if tf is None:
        return {
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "scale": [1.0, 1.0, 1.0],
        }
    pos = np.asarray(getattr(tf, "position", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    quat = np.asarray(getattr(tf, "quaternion", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64).reshape(4)
    scale = np.asarray(getattr(tf, "scale", [1.0, 1.0, 1.0]), dtype=np.float64).reshape(3)
    return {
        "position": [float(x) for x in pos],
        "quaternion": [float(x) for x in quat],
        "scale": [float(x) for x in scale],
    }


def _apply_transform(obj: Any, tf_dict: Optional[Dict[str, Any]]) -> None:
    if not tf_dict:
        return
    tf = getattr(obj, "_transform", None) or getattr(obj, "transform", None)
    if tf is None:
        return
    if "position" in tf_dict:
        tf.position = np.asarray(tf_dict["position"], dtype=np.float32)
    if "quaternion" in tf_dict:
        tf.quaternion = np.asarray(tf_dict["quaternion"], dtype=np.float32)
    if "scale" in tf_dict:
        tf.scale = np.asarray(tf_dict["scale"], dtype=np.float32)
    if hasattr(obj, "invalidate_transform_cache"):
        obj.invalidate_transform_cache()


def _json_safe_prop_value(val: Any) -> Any:
    """Convert a property value to a JSON-safe scalar/list/dict, or None if unsupported."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if hasattr(val, "value") and isinstance(getattr(val, "value"), (str, int, float)):
        return getattr(val, "value")
    if isinstance(val, np.ndarray):
        if val.size <= 16:
            return [round(float(x), 4) for x in val.ravel()]
        return None
    if isinstance(val, (list, tuple)):
        if len(val) > 64:
            return None
        out = []
        for item in val:
            s = _json_safe_prop_value(item)
            if s is None and item is not None:
                return None
            out.append(s)
        return out
    if isinstance(val, dict):
        if len(val) > 64:
            return None
        out_d: Dict[str, Any] = {}
        for k, v in val.items():
            s = _json_safe_prop_value(v)
            if s is not None or v is None:
                out_d[str(k)] = s
        return out_d
    return None


_INSPECTABLE_PROP_ATTRS: Tuple[str, ...] = (
    "dx",
    "dy",
    "dz",
    "length",
    "width",
    "height",
    "radius",
    "inner_radius",
    "outer_radius",
    "top_radius",
    "bottom_radius",
    "thickness",
    "corner_radius",
    "segments",
    "mesh_resolution",
    "resolution",
    "sides",
    "origin_mode",
    "path",
    "simplify",
    "mode",
    "text",
    "font_size",
    "depth",
)


def _extract_orig_props(node: Any, is_sdf_group: bool) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    if is_sdf_group:
        op_obj = getattr(node, "op", None)
        if op_obj is not None:
            props["op"] = getattr(op_obj, "name", None) or type(op_obj).__name__
        raw_children = getattr(node, "children", None) or []
        props["operand_count"] = len(raw_children)
        props["operands"] = [str(getattr(c, "name", type(c).__name__)) for c in raw_children[:32]]
    for attr in _INSPECTABLE_PROP_ATTRS:
        if hasattr(node, attr):
            try:
                val = getattr(node, attr)
                if callable(val):
                    continue
                safe = _json_safe_prop_value(val)
                if safe is not None:
                    props[attr] = safe
            except Exception:
                continue
    return props


def serialize_model(model: Optional[MeshObject]) -> Tuple[Optional[Dict[str, Any]], Dict[str, np.ndarray]]:
    """
    Serialize a ``MeshObject`` / ``ObjectGroup`` / ``CADPart`` / ``Bone`` tree
    into a JSON-safe tree dict plus raw NumPy buffers (zero pickle).
    """
    if model is None:
        return None, {}

    from cad.core.geometry.bone import Bone
    from cad.core.sdf.sdf_group import SDFGroup

    buffers: Dict[str, np.ndarray] = {}
    counter = [0]

    def _add_buf(prefix: str, arr: np.ndarray, dtype: Any) -> str:
        idx = counter[0]
        counter[0] += 1
        key = f"{prefix}_{idx}"
        buffers[key] = np.ascontiguousarray(arr, dtype=dtype)
        return key

    def _walk(node: Any) -> Dict[str, Any]:
        is_bone = isinstance(node, Bone)
        is_sdf_group = isinstance(node, SDFGroup)
        children = getattr(node, "children", None)
        is_group = isinstance(node, ObjectGroup) and not is_bone and not is_sdf_group

        if is_bone:
            kind = "bone"
        elif is_sdf_group:
            kind = "sdf_group"
        elif is_group:
            kind = "group"
        elif isinstance(node, CADPart):
            kind = "part"
        else:
            kind = "mesh"

        entry: Dict[str, Any] = {
            "kind": kind,
            "orig_class": type(node).__name__,
            "name": str(getattr(node, "name", "Object")),
            "visible": bool(getattr(node, "visible", getattr(node, "_visible", True))),
            "color": _color_to_rgba_list(getattr(node, "color", getattr(node, "_color", None))),
            "transform": _serialize_transform(node),
        }

        if not is_bone:
            orig_props = _extract_orig_props(node, is_sdf_group)
            if orig_props:
                entry["orig_props"] = orig_props
            ud = getattr(node, "user_data", None)
            if ud is not None:
                safe_ud = _json_safe_prop_value(ud)
                if safe_ud is not None:
                    entry["user_data"] = safe_ud

        if is_bone:
            entry["bone_length"] = float(getattr(node, "length", 10.0))
            entry["show_gizmo"] = bool(getattr(node, "show_gizmo", True))

        # Extract local mesh geometry for leaf meshes/parts (or groups that carry baked mesh without children)
        if not is_bone and (not is_group or not children):
            try:
                if hasattr(node, "ensure_mesh"):
                    node.ensure_mesh()
            except Exception:
                pass
            verts = getattr(node, "_vertices", None)
            faces = getattr(node, "_faces", None)
            if (verts is None or len(verts) == 0) and hasattr(node, "get_vertices"):
                try:
                    # Fallback for procedural objects that override get_vertices/get_faces
                    verts = node.get_vertices()
                    faces = node.get_faces()
                    # If world transform was baked by get_vertices, reset transform on wire to identity
                    if verts is not None and len(verts) > 0:
                        entry["transform"] = {
                            "position": [0.0, 0.0, 0.0],
                            "quaternion": [0.0, 0.0, 0.0, 1.0],
                            "scale": [1.0, 1.0, 1.0],
                        }
                except Exception:
                    verts, faces = None, None

            if verts is not None and faces is not None and len(verts) > 0 and len(faces) > 0:
                entry["verts_buf"] = _add_buf("v", verts, np.float32)
                entry["faces_buf"] = _add_buf("f", faces, np.int32)

                # Preserve per-face colors (e.g. merged multi-color SDFGroup or painted meshes)
                if is_sdf_group or getattr(node, "_face_colors", None) is not None:
                    try:
                        fcols = getattr(node, "_face_colors", None)
                        if fcols is None or len(fcols) != len(faces):
                            fcols = getattr(node, "face_colors", None)
                        if fcols is not None and len(fcols) == len(faces):
                            entry["face_colors_buf"] = _add_buf("fc", fcols, np.uint8)
                    except Exception:
                        pass

                # Optional skin binding (supports both per-vertex skinning and rigid accessory transform_weights)
                binding = getattr(node, "_skin_binding", None)
                if binding is not None and getattr(binding, "bones", None):
                    skin_info: Dict[str, Any] = {
                        "bone_names": [str(getattr(b, "name", "")) for b in binding.bones],
                        "method": str(getattr(getattr(binding, "skin_method", None), "value", getattr(binding, "skin_method", "dual_quaternion"))),
                    }
                    weights = getattr(binding, "weights", None)
                    if weights is not None:
                        skin_info["weights_buf"] = _add_buf("w", weights, np.float32)
                    tf_weights = getattr(binding, "transform_weights", None)
                    if tf_weights is not None:
                        skin_info["tf_weights_buf"] = _add_buf("tw", np.asarray(tf_weights, dtype=np.float32), np.float32)
                    rest_v = getattr(binding, "rest_vertices", None)
                    if rest_v is None or len(rest_v) == 0:
                        rest_v = getattr(node, "_rest_vertices", None)
                    if rest_v is not None and len(rest_v) > 0:
                        skin_info["rest_verts_buf"] = _add_buf("rv", rest_v, np.float32)
                    bind_tfs = getattr(binding, "bind_transforms", None)
                    if bind_tfs is not None and len(bind_tfs) > 0:
                        bind_mats = np.stack([
                            tf.to_matrix() if hasattr(tf, "to_matrix") else np.asarray(tf, dtype=np.float32)
                            for tf in bind_tfs
                        ], axis=0)
                        skin_info["bind_mats_buf"] = _add_buf("bm", bind_mats, np.float32)
                    mesh_bind_tf = getattr(binding, "mesh_bind_transform", None)
                    if mesh_bind_tf is not None:
                        mb_mat = mesh_bind_tf.to_matrix() if hasattr(mesh_bind_tf, "to_matrix") else np.asarray(mesh_bind_tf, dtype=np.float32)
                        skin_info["mesh_bind_buf"] = _add_buf("mb", mb_mat, np.float32)
                    entry["skin"] = skin_info

        if children:
            entry["children"] = [_walk(c) for c in children]

        return entry

    return _walk(model), buffers


def deserialize_model(
    tree: Optional[Dict[str, Any]],
    buffers: Dict[str, np.ndarray],
) -> Optional[MeshObject]:
    """Reconstruct a ``MeshObject`` / ``ObjectGroup`` / ``CADPart`` / ``Bone`` tree from IPC data."""
    if tree is None:
        return None

    from cad.core.geometry.bone import Bone
    from cad.core.sdf.sdf_group import SDFGroup

    bones_by_name: Dict[str, Bone] = {}
    pending_skins: List[Tuple[MeshObject, Dict[str, Any]]] = []

    def _build(node_dict: Dict[str, Any]) -> MeshObject:
        kind = node_dict.get("kind", "part")
        name = str(node_dict.get("name", "Object"))
        visible = bool(node_dict.get("visible", True))
        color = tuple(int(c) for c in node_dict.get("color", [64, 150, 240, 255])[:4])

        verts = buffers.get(node_dict["verts_buf"]) if "verts_buf" in node_dict else None
        faces = buffers.get(node_dict["faces_buf"]) if "faces_buf" in node_dict else None

        if kind == "bone":
            obj: MeshObject = Bone(
                name=name,
                length=float(node_dict.get("bone_length", 10.0)),
                color=color,
                visible=visible,
            )
            if "show_gizmo" in node_dict:
                obj.show_gizmo = bool(node_dict["show_gizmo"])
            bones_by_name[name] = obj
        elif kind == "sdf_group":
            orig_p = node_dict.get("orig_props") or {}
            op_name = orig_p.get("op", "union")
            res_val = orig_p.get("resolution", 32)
            simp_val = bool(orig_p.get("simplify", True))
            om_val = orig_p.get("origin_mode", "center")
            path_val = orig_p.get("path", "auto")
            try:
                obj = SDFGroup(
                    name=name,
                    objects=[],
                    op=op_name,
                    resolution=res_val,
                    color=color,
                    simplify=simp_val,
                    origin_mode=om_val,
                    path=path_val,
                )
            except Exception:
                obj = SDFGroup(name=name, objects=[], color=color)
            obj.visible = visible
        elif kind == "group":
            obj = ObjectGroup(name=name, objects=[], color=color, visible=visible)
        else:
            obj = CADPart(
                name=name,
                vertices=verts,
                faces=faces,
                color=color,
                visible=visible,
            )
            if "face_colors_buf" in node_dict:
                fc_arr = buffers.get(node_dict["face_colors_buf"])
                if fc_arr is not None:
                    obj._face_colors = np.asarray(fc_arr, dtype=np.uint8).copy()

        _apply_transform(obj, node_dict.get("transform"))

        if "orig_class" in node_dict and node_dict["orig_class"]:
            obj._sandbox_orig_class = str(node_dict["orig_class"])
        if "orig_props" in node_dict and isinstance(node_dict["orig_props"], dict):
            obj._sandbox_orig_props = dict(node_dict["orig_props"])
        if "user_data" in node_dict:
            obj.user_data = node_dict["user_data"]

        if "skin" in node_dict:
            pending_skins.append((obj, node_dict["skin"]))

        for child_dict in node_dict.get("children", []):
            child_obj = _build(child_dict)
            if isinstance(obj, ObjectGroup):
                obj.add(child_obj)

        # Restore pre-baked SDFGroup mesh AFTER adding operand children (since .add() invalidates _mesh_cached)
        if kind == "sdf_group" and verts is not None and faces is not None and len(verts) > 0 and len(faces) > 0:
            obj._vertices = np.asarray(verts, dtype=np.float32).copy()
            obj._faces = np.asarray(faces, dtype=np.int32).copy()
            obj._mesh_cached = True
            if "face_colors_buf" in node_dict:
                fc_arr = buffers.get(node_dict["face_colors_buf"])
                if fc_arr is not None:
                    fc_copy = np.asarray(fc_arr, dtype=np.uint8).copy()
                    obj._cached_face_colors = fc_copy
                    obj._face_colors = fc_copy

        return obj

    root = _build(tree)

    # Re-attach skin bindings once all Bones are constructed
    if pending_skins and bones_by_name:
        try:
            from cad.core.geometry.skinning import SkinBinding, SkinMethod

            for mesh_obj, skin_info in pending_skins:
                matched_bones = [bones_by_name[bn] for bn in skin_info.get("bone_names", []) if bn in bones_by_name]
                weights = buffers.get(skin_info["weights_buf"]) if "weights_buf" in skin_info else None
                tf_weights = buffers.get(skin_info["tf_weights_buf"]) if "tf_weights_buf" in skin_info else None
                if not matched_bones or (weights is None and tf_weights is None):
                    continue
                if weights is not None and weights.shape[1] != len(matched_bones):
                    continue
                method_str = str(skin_info.get("method", "dual_quaternion")).lower()
                method = SkinMethod.CLASSIC_LINEAR if ("linear" in method_str or "lbs" in method_str) else SkinMethod.DUAL_QUATERNION
                bind_mats = None
                if "bind_mats_buf" in skin_info:
                    bm_arr = buffers[skin_info["bind_mats_buf"]]
                    if len(bm_arr) == len(matched_bones):
                        bind_mats = [bm_arr[i] for i in range(len(bm_arr))]
                mesh_bind_mat = buffers.get(skin_info["mesh_bind_buf"]) if "mesh_bind_buf" in skin_info else None
                rest_v = buffers.get(skin_info["rest_verts_buf"]) if "rest_verts_buf" in skin_info else None
                binding = SkinBinding(
                    bones=matched_bones,
                    target_mesh=mesh_obj,
                    rest_vertices=rest_v,
                    weights=weights,
                    transform_weights=tf_weights.tolist() if tf_weights is not None else None,
                    bind_matrices=bind_mats,
                    mesh_bind_matrix=mesh_bind_mat,
                    skin_method=method,
                )
                mesh_obj._skin_binding = binding
                for b in matched_bones:
                    if hasattr(b, "_register_skinned_target"):
                        b._register_skinned_target(mesh_obj)
                if rest_v is not None:
                    mesh_obj._rest_vertices = rest_v.copy()
        except Exception:
            pass

    return root


def _transforms_close(a: Dict[str, Any], b: Dict[str, Any], atol: float = 1e-6) -> bool:
    for key in ("position", "quaternion", "scale"):
        va = a.get(key)
        vb = b.get(key)
        if va is None or vb is None or len(va) != len(vb):
            return False
        for x, y in zip(va, vb):
            if abs(float(x) - float(y)) > atol:
                return False
    return True


def _geometry_fingerprint(node: Any, is_bone: bool, is_group: bool, has_children: bool) -> Optional[Tuple[Any, ...]]:
    """Return a cheap fingerprint of a node's immutable geometry/skin binding."""
    if is_bone or (is_group and has_children):
        return None
    binding = getattr(node, "_skin_binding", None)
    if binding is not None and getattr(binding, "bones", None):
        rest_v = getattr(binding, "rest_vertices", None)
        weights = getattr(binding, "weights", None)
        tf_weights = getattr(binding, "transform_weights", None)
        bone_names = tuple(str(getattr(b, "name", "")) for b in binding.bones)
        return (
            "skinned",
            bone_names,
            id(rest_v),
            rest_v.shape if rest_v is not None else None,
            id(weights),
            weights.shape if weights is not None else None,
            tuple(float(x) for x in tf_weights) if tf_weights is not None else None,
        )
    verts = getattr(node, "_vertices", None)
    faces = getattr(node, "_faces", None)
    if verts is None or faces is None:
        return ("procedural", id(node))
    v_sum = float(np.sum(verts)) if len(verts) > 0 else 0.0
    f_sum = int(np.sum(faces)) if len(faces) > 0 else 0
    return (
        "static",
        id(node),
        id(verts),
        verts.shape,
        v_sum,
        id(faces),
        faces.shape,
        f_sum,
    )


def capture_model_snapshot(model: Optional[MeshObject]) -> Optional[Dict[str, Dict[str, Any]]]:
    """Capture a lightweight per-node snapshot of the model tree for incremental delta diffing."""
    if model is None:
        return None

    from cad.core.geometry.bone import Bone
    from cad.core.sdf.sdf_group import SDFGroup

    snap: Dict[str, Dict[str, Any]] = {}

    def _walk(node: Any, path_id: str) -> None:
        is_bone = isinstance(node, Bone)
        is_sdf_group = isinstance(node, SDFGroup)
        children = getattr(node, "children", None) or []
        is_group = isinstance(node, ObjectGroup) and not is_bone and not is_sdf_group
        kind = (
            "bone"
            if is_bone
            else ("sdf_group" if is_sdf_group else ("group" if is_group else ("part" if isinstance(node, CADPart) else "mesh")))
        )
        entry: Dict[str, Any] = {
            "kind": kind,
            "name": str(getattr(node, "name", "Object")),
            "child_count": len(children),
            "visible": bool(getattr(node, "visible", getattr(node, "_visible", True))),
            "color": _color_to_rgba_list(getattr(node, "color", getattr(node, "_color", None))),
            "transform": _serialize_transform(node),
            "geom_fp": _geometry_fingerprint(node, is_bone, is_group, bool(children)),
        }
        if is_bone:
            entry["bone_length"] = float(getattr(node, "length", 10.0))
            entry["show_gizmo"] = bool(getattr(node, "show_gizmo", True))
        snap[path_id] = entry
        for idx, child in enumerate(children):
            _walk(child, f"{path_id}/{idx}")

    _walk(model, "0")
    return snap


def compute_model_delta(
    model: Optional[MeshObject],
    prev_snapshot: Optional[Dict[str, Dict[str, Any]]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Dict[str, Any]]]]:
    """
    Compare ``model`` against ``prev_snapshot``.

    Returns ``(delta, new_snapshot)``. If structure or unskinned geometry changed
    (requiring a full ``serialize_model``), ``delta`` is ``None``. Otherwise ``delta``
    contains only the nodes whose transforms or visual properties changed.
    """
    new_snapshot = capture_model_snapshot(model)
    if prev_snapshot is None or new_snapshot is None:
        return None, new_snapshot
    if prev_snapshot.keys() != new_snapshot.keys():
        return None, new_snapshot

    changed_nodes: Dict[str, Dict[str, Any]] = {}
    has_bone_changes = False

    for path_id, cur in new_snapshot.items():
        prev = prev_snapshot[path_id]
        if (
            cur["kind"] != prev["kind"]
            or cur["name"] != prev["name"]
            or cur["child_count"] != prev["child_count"]
            or cur["geom_fp"] != prev["geom_fp"]
        ):
            return None, new_snapshot

        patch: Dict[str, Any] = {}
        if not _transforms_close(cur["transform"], prev["transform"]):
            patch["transform"] = cur["transform"]
            if cur["kind"] == "bone":
                has_bone_changes = True
        if cur["visible"] != prev["visible"]:
            patch["visible"] = cur["visible"]
        if cur["color"] != prev["color"]:
            patch["color"] = cur["color"]
        if cur["kind"] == "bone":
            if abs(cur["bone_length"] - prev["bone_length"]) > 1e-6:
                patch["bone_length"] = cur["bone_length"]
                has_bone_changes = True
            if cur["show_gizmo"] != prev["show_gizmo"]:
                patch["show_gizmo"] = cur["show_gizmo"]

        if patch:
            changed_nodes[path_id] = patch

    return {"nodes": changed_nodes, "has_bone_changes": has_bone_changes}, new_snapshot


def apply_model_delta(model: Optional[MeshObject], delta: Optional[Dict[str, Any]]) -> bool:
    """
    Apply an incremental transform/property delta in-place to an existing host ``model``.

    When bone transforms change, triggers host-side ``update_skin()`` so skinned meshes
    deform locally without transferring any vertex or weight buffers over IPC.
    """
    if model is None or delta is None:
        return False

    nodes_by_path: Dict[str, Any] = {}

    def _index(node: Any, path_id: str) -> None:
        nodes_by_path[path_id] = node
        children = getattr(node, "children", None) or []
        for idx, child in enumerate(children):
            _index(child, f"{path_id}/{idx}")

    _index(model, "0")

    patches = delta.get("nodes") or {}
    for path_id, patch in patches.items():
        node = nodes_by_path.get(path_id)
        if node is None:
            return False
        if "transform" in patch:
            _apply_transform(node, patch["transform"])
        if "visible" in patch:
            node.visible = bool(patch["visible"])
        if "color" in patch:
            node.color = tuple(int(c) for c in patch["color"][:4])
        if "bone_length" in patch and hasattr(node, "length"):
            node.length = float(patch["bone_length"])
        if "show_gizmo" in patch and hasattr(node, "show_gizmo"):
            node.show_gizmo = bool(patch["show_gizmo"])

    if delta.get("has_bone_changes"):
        # _apply_transform on each changed Bone already called invalidate_transform_cache()
        # -> _notify_skinned_targets(), marking ONLY affected SkinBindings dirty so
        # lazy ensure_updated() recomputes only the meshes bound to moved bones.
        pass

    return True


__all__ = [
    "MAX_HEADER_BYTES",
    "MAX_PAYLOAD_BYTES",
    "ALLOWED_DTYPES",
    "send_frame",
    "recv_frame",
    "serialize_model",
    "deserialize_model",
    "capture_model_snapshot",
    "compute_model_delta",
    "apply_model_delta",
]
