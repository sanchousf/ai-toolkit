"""
Blender I/O Bridge: Native .blend file export and import engine.
Supports in-process Blender Python API (bpy) and headless Blender CLI (blender -b).
"""

from __future__ import annotations
import os
import sys
import shutil
import tempfile
import pickle
import subprocess
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Tuple
import numpy as np

try:
    from ..geometry.object import MeshObject, ObjectGroup
    from ..geometry.part import CADPart
    from ..geometry.transform import combine_transforms, local_to_world as local_to_world_fn
    from ..common.errors import CADExportError, CADDomainError
    from ..common.constants import DEFAULT_CAD_COLOR
    from ..common.color import normalize_color
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup
    from core.geometry.part import CADPart
    from core.geometry.transform import combine_transforms, local_to_world as local_to_world_fn
    from core.common.errors import CADDomainError, CADDomainError as CADExportError
    from core.common.constants import DEFAULT_CAD_COLOR
    from core.common.color import normalize_color


def has_bpy() -> bool:
    """Check if in-process Blender Python (bpy) is installed and available."""
    try:
        import bpy
        return hasattr(bpy, "data") and hasattr(bpy, "ops")
    except (ImportError, Exception):
        return False


def find_blender_executable() -> Optional[Path]:
    """
    Search for Blender executable on the system.
    Checks:
      1. BLENDER_PATH or BLENDER_BIN environment variables.
      2. System PATH (shutil.which('blender')).
      3. Standard installation paths on Windows, macOS, and Linux.
    """
    def _is_exec_candidate(cand: Path) -> bool:
        if not cand.is_file():
            return False
        return sys.platform == "win32" or os.access(cand, os.X_OK) or cand.name in ("blender", "blender.exe")

    # 1. Environment variables
    for env_var in ("BLENDER_PATH", "BLENDER_BIN"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val).expanduser().resolve()
            if _is_exec_candidate(p):
                return p
            elif p.is_dir():
                for candidate in (p / "blender.exe", p / "blender"):
                    if _is_exec_candidate(candidate):
                        return candidate

    # 2. System PATH
    found_in_path = shutil.which("blender") or shutil.which("blender.exe")
    if found_in_path:
        return Path(found_in_path).resolve()

    # 3. Standard platform directories
    if sys.platform == "win32":
        search_roots = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Blender Foundation",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Blender Foundation",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam" / "steamapps" / "common" / "Blender",
            Path.home() / "scoop" / "apps" / "blender" / "current",
        ]
        for root in search_roots:
            if root.is_dir():
                # Direct check
                direct = root / "blender.exe"
                if direct.is_file():
                    return direct
                # Subdirectories like Blender 4.3, Blender 4.2, Blender 5.0
                try:
                    for sub in root.glob("**/blender.exe"):
                        if sub.is_file():
                            return sub.resolve()
                except Exception:
                    pass
    elif sys.platform == "darwin":
        mac_paths = [
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
        ]
        for p in mac_paths:
            if p.is_file() and os.access(p, os.X_OK):
                return p
    else:  # Linux / Unix
        linux_paths = [
            Path("/usr/bin/blender"),
            Path("/usr/local/bin/blender"),
            Path("/snap/bin/blender"),
            Path("/var/lib/flatpak/exports/bin/org.blender.Blender"),
        ]
        for p in linux_paths:
            if p.is_file() and os.access(p, os.X_OK):
                return p

    return None


def is_blender_available() -> bool:
    """Return True if either bpy module or blender CLI executable is available."""
    return has_bpy() or (find_blender_executable() is not None)


def get_blender_version() -> Optional[str]:
    """Retrieve version string of available Blender backend."""
    if has_bpy():
        import bpy
        return getattr(bpy.app, "version_string", "bpy (unknown version)")
    
    exe = find_blender_executable()
    if exe:
        try:
            res = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=5)
            first_line = res.stdout.strip().splitlines()[0] if res.stdout else ""
            return first_line or "blender (unknown version)"
        except Exception:
            return "blender"
    return None


# =============================================================================
# Export to .blend
# =============================================================================

def _export_blend_via_bpy(
    model: Union[MeshObject, ObjectGroup, CADPart, Any],
    file_path: Path,
) -> Path:
    """Export CAD model or assembly to .blend using in-process bpy.

    Preserves the ObjectGroup hierarchy:
    - Top-level ObjectGroups become Blender collections.
    - Nested ObjectGroups within a collection become Empty objects with
      parent-child relationships.
    - MeshObject leaf nodes become mesh objects linked to their parent
      collection.
    Visibility flags (``visible``) are mapped to Blender viewport
    visibility (``hide_viewport``/``collection.hide_viewport``/
    ``layer_collection.hide_viewport``).
    """
    import bpy

    # Initialize empty Blender file
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def _apply_material(mesh_data: Any, item: Any, name: str) -> None:
        """Attach a diffuse-color material to *mesh_data* if *item* has a color."""
        color = getattr(item, "color", None)
        if color is None:
            return
        try:
            # Normalize 0-255 int color to 0.0-1.0 float for Blender
            r, g, b = float(color[0]), float(color[1]), float(color[2])
            a = float(color[3]) if len(color) >= 4 else 1.0
            if r > 1.0 or g > 1.0 or b > 1.0 or a > 1.0:
                r, g, b, a = r / 255.0, g / 255.0, b / 255.0, a / 255.0
            mat = bpy.data.materials.new(name=f"Mat_{name}")
            mat.diffuse_color = (r, g, b, a)
            mesh_data.materials.append(mat)
        except Exception:
            pass

    def _create_mesh_object(
        item: Any,
        collection: Any,
        parent_obj: Any = None,
        parent_transform: Optional[np.ndarray] = None,
    ) -> None:
        """Create a Blender mesh object for a leaf *MeshObject*."""
        # Access internal arrays directly to bypass visibility filtering.
        verts = getattr(item, "_vertices", None)
        faces = getattr(item, "_faces", None)
        if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
            return

        # If the object has a local transform, bake it into world-space verts
        # the same way get_vertices() does, but without the visibility gate.
        M = combine_transforms(parent_transform, item.transform_matrix)
        world_verts = local_to_world_fn(verts, M)
        if world_verts is None or len(world_verts) == 0:
            return

        name = getattr(item, "name", "Part") or "Part"
        mesh_data = bpy.data.meshes.new(name=name)
        mesh_data.from_pydata(world_verts.tolist(), [], faces.tolist())
        mesh_data.update()

        obj = bpy.data.objects.new(name=name, object_data=mesh_data)
        _apply_material(mesh_data, item, name)
        collection.objects.link(obj)

        if parent_obj is not None:
            obj.parent = parent_obj

        # Visibility
        if not getattr(item, "visible", True):
            obj.hide_viewport = True
            obj.hide_render = True

    def _add_group_to_collection(
        group: Any,
        parent_collection: Any,
        parent_obj: Any = None,
        parent_transform: Optional[np.ndarray] = None,
        as_collection: bool = True,
    ) -> None:
        """Recursively export an ObjectGroup.

        *as_collection* = True  → create a Blender Collection for this group.
        *as_collection* = False → create a Blender Empty and parent children
                                  under it within *parent_collection*.
        """
        name = getattr(group, "name", "Group") or "Group"
        child_M = combine_transforms(parent_transform, group.transform_matrix)

        if as_collection:
            col = bpy.data.collections.new(name)
            parent_collection.children.link(col)
            target_collection = col
            empty_parent = None
        else:
            empty = bpy.data.objects.new(name, None)
            parent_collection.objects.link(empty)
            if parent_obj is not None:
                empty.parent = parent_obj
            # Visibility on the empty itself
            if not getattr(group, "visible", True):
                empty.hide_viewport = True
                empty.hide_render = True
            target_collection = parent_collection
            empty_parent = empty

        for child in getattr(group, "children", []):
            if child is None:
                continue
            if isinstance(child, ObjectGroup):
                # Nested ObjectGroups within a collection become empties
                _add_group_to_collection(
                    child,
                    target_collection,
                    parent_obj=empty_parent,
                    parent_transform=child_M,
                    as_collection=False,
                )
            else:
                _create_mesh_object(
                    child,
                    target_collection,
                    parent_obj=empty_parent,
                    parent_transform=child_M,
                )

        # Set collection-level visibility after children are added
        if as_collection and not getattr(group, "visible", True):
            col.hide_viewport = True
            # Also set the view layer's layer_collection hide flag
            try:
                _set_layer_collection_hidden(col.name)
            except Exception:
                pass

    def _set_layer_collection_hidden(col_name: str) -> None:
        """Find the LayerCollection for *col_name* and hide it."""
        root_lc = bpy.context.view_layer.layer_collection

        def _search(lc: Any) -> bool:
            for child_lc in lc.children:
                if child_lc.name == col_name:
                    child_lc.hide_viewport = True
                    return True
                if _search(child_lc):
                    return True
            return False

        _search(root_lc)

    # --- Main export logic ---
    scene_col = bpy.context.scene.collection

    if isinstance(model, ObjectGroup):
        children = getattr(model, "children", [])
        if not children:
            pass  # empty group, nothing to export
        else:
            # Each top-level child that is an ObjectGroup becomes a collection;
            # leaf MeshObjects go directly into the scene collection.
            has_group_children = any(isinstance(c, ObjectGroup) for c in children)
            if has_group_children:
                parent_M = model.transform_matrix
                root_M = combine_transforms(None, parent_M)
                for child in children:
                    if child is None:
                        continue
                    if isinstance(child, ObjectGroup):
                        _add_group_to_collection(
                            child, scene_col,
                            parent_transform=root_M,
                            as_collection=True,
                        )
                    else:
                        _create_mesh_object(child, scene_col, parent_transform=root_M)
            else:
                # Single-level group: just export leaf meshes
                root_M = combine_transforms(None, model.transform_matrix)
                for child in children:
                    if child is not None:
                        _create_mesh_object(child, scene_col, parent_transform=root_M)
    else:
        # Single MeshObject or CADPart
        _create_mesh_object(model, scene_col)

    file_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_mainfile(filepath=str(file_path))
    return file_path


def _export_blend_via_cli(
    model: Union[MeshObject, ObjectGroup, CADPart, Any],
    file_path: Path,
    blender_exe: Path,
) -> Path:
    """Export CAD model or assembly to .blend using headless Blender CLI."""
    from .exporter import CADExporter

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp_glb:
        tmp_glb_path = Path(tmp_glb.name)

    try:
        CADExporter.export(model, tmp_glb_path, file_format="glb")

        py_script = (
            "import bpy, sys\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.gltf(filepath=r'{tmp_glb_path}')\n"
            f"bpy.ops.wm.save_mainfile(filepath=r'{file_path}')\n"
        )

        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", encoding="utf-8", delete=False) as tmp_py:
            tmp_py.write(py_script)
            tmp_py_path = Path(tmp_py.name)

        try:
            cmd = [str(blender_exe), "-b", "-P", str(tmp_py_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0 or not file_path.is_file() or file_path.stat().st_size == 0:
                err_msg = proc.stderr.strip() or proc.stdout.strip() or "Blender CLI failed"
                raise RuntimeError(f"Blender CLI export failed: {err_msg}")
        finally:
            tmp_py_path.unlink(missing_ok=True)
    finally:
        tmp_glb_path.unlink(missing_ok=True)

    return file_path


def _is_bpy_mocked() -> bool:
    """Check if sys.modules contains a mock bpy rather than real C-extension bpy."""
    mod = sys.modules.get("bpy")
    if mod is None:
        return False
    return (
        getattr(type(mod), "__name__", "") in ("MagicMock", "Mock")
        or "mock" in getattr(type(mod), "__module__", "")
    )


def _export_blend_via_subproc(
    model: Union[MeshObject, ObjectGroup, CADPart, Any],
    file_path: Path,
) -> Path:
    """Export model to .blend by invoking _export_blend_via_bpy in an isolated worker subprocess."""
    file_path = file_path.resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cad_root = Path(__file__).resolve().parent.parent.parent
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as in_tmp:
        in_pkl_path = Path(in_tmp.name)
        pickle.dump(model, in_tmp)

    worker_code = (
        "import sys, pickle\n"
        "from pathlib import Path\n"
        f"cad_root = r'{cad_root}'\n"
        "if cad_root not in sys.path:\n"
        "    sys.path.insert(0, cad_root)\n"
        "from core.io.blender import _export_blend_via_bpy\n"
        f"with open(r'{in_pkl_path}', 'rb') as f:\n"
        "    m = pickle.load(f)\n"
        f"_export_blend_via_bpy(m, Path(r'{file_path}'))\n"
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0 or not file_path.is_file():
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"Process exited with code {proc.returncode}"
            raise RuntimeError(f"Subprocess Blender export failed: {err_msg}")
        return file_path
    finally:
        in_pkl_path.unlink(missing_ok=True)


def export_blend(
    model: Union[MeshObject, ObjectGroup, CADPart, Any],
    file_path: Union[str, Path],
    use_subprocess: Optional[bool] = None,
    **kwargs: Any,
) -> Path:
    """
    Export a 3D CAD model or assembly to a native Blender (.blend) file.
    Prefers isolated subprocess bpy execution to avoid graphics context corruption in GUI runners.
    
    Args:
        model: MeshObject, ObjectGroup, CADPart, or trimesh.Trimesh.
        file_path: Target .blend file path on disk.
        use_subprocess: Force isolated subprocess execution (default: True when real bpy is present).
        
    Returns:
        Path to the exported .blend file.
    """
    p = Path(file_path).resolve()

    if _is_bpy_mocked():
        return _export_blend_via_bpy(model, p)

    if has_bpy():
        if use_subprocess is False:
            return _export_blend_via_bpy(model, p)
        try:
            return _export_blend_via_subproc(model, p)
        except Exception:
            return _export_blend_via_bpy(model, p)

    exe = find_blender_executable()
    if exe is not None:
        return _export_blend_via_cli(model, p, exe)

    raise CADExportError(
        code=505,
        title="Blender Runtime Not Available",
        message=(
            "Exporting to Blender (.blend) files requires either the 'bpy' Python package "
            "('pip install bpy') or Blender installed on your system with 'blender' in PATH "
            "or the BLENDER_PATH environment variable set."
        ),
        hint="Install bpy into your virtual environment: pip install bpy",
    )


def export_blend_to_bytes(
    model: Union[MeshObject, ObjectGroup, CADPart, Any],
    **kwargs: Any,
) -> bytes:
    """Export a CAD model or assembly directly to .blend file bytes in memory."""
    with tempfile.NamedTemporaryFile(suffix=".blend", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        export_blend(model, tmp_path, **kwargs)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


# =============================================================================
# Load from .blend
# =============================================================================

# Default color palette for loaded Blender meshes lacking custom materials
DEFAULT_BLEND_PALETTE = [
    DEFAULT_CAD_COLOR,      # Slate / Steel
    (80, 140, 220, 255),   # Cerulean Blue
    (230, 140, 60, 255),   # Warm Orange
    (70, 190, 140, 255),   # Emerald / Mint
    (210, 80, 90, 255),    # Coral Red
    (160, 110, 210, 255),  # Violet
    (220, 190, 70, 255),   # Gold / Amber
    (120, 170, 190, 255),  # Teal
]


def _load_blend_via_bpy(file_path: Path) -> Union[MeshObject, ObjectGroup]:
    """Load mesh objects and scene hierarchy from .blend using in-process bpy."""
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(file_path))
    bpy.context.view_layer.update()

    palette_counter = [0]
    visited_objects: set[str] = set()

    def _is_mock(val: Any) -> bool:
        return getattr(type(val), "__name__", "") in ("MagicMock", "Mock") or "mock" in getattr(type(val), "__module__", "")

    view_layer = getattr(bpy.context, "view_layer", None)
    col_vis_map: Dict[str, bool] = {}

    def _traverse_lc(lc: Any, parent_vis: bool = True) -> None:
        if lc is None or _is_mock(lc):
            return
        exclude = bool(getattr(lc, "exclude", False))
        hide_vp = bool(getattr(lc, "hide_viewport", False))
        col = getattr(lc, "collection", None)
        col_hide_vp = bool(getattr(col, "hide_viewport", False)) if col and not _is_mock(col) else False

        is_vis = parent_vis and (not exclude) and (not hide_vp) and (not col_hide_vp)
        col_name = getattr(col, "name", getattr(lc, "name", ""))
        if col_name:
            col_vis_map[col_name] = is_vis

        for child in getattr(lc, "children", []):
            _traverse_lc(child, is_vis)

    if view_layer and not _is_mock(view_layer):
        root_lc = getattr(view_layer, "layer_collection", None)
        if root_lc and not _is_mock(root_lc):
            _traverse_lc(root_lc, True)

    def _is_collection_visible(col: Any) -> bool:
        if col is None or _is_mock(col):
            return True
        if col.name in col_vis_map:
            return col_vis_map[col.name]
        return not bool(getattr(col, "hide_viewport", False))

    def _is_object_visible(obj: Any) -> bool:
        if obj is None or _is_mock(obj):
            return True
        try:
            if hasattr(obj, "hide_get") and callable(obj.hide_get):
                if obj.hide_get():
                    return False
        except Exception:
            pass
        if bool(getattr(obj, "hide_viewport", False)):
            return False
        return True

    def _extract_mesh_object(obj: Any) -> Optional[MeshObject]:
        m = obj.data
        if not m.vertices:
            return None

        m.calc_loop_triangles()

        # Transform vertices to world coordinates using matrix_world
        mw = np.array(obj.matrix_world, dtype=np.float32)
        local_v = np.array([v.co for v in m.vertices], dtype=np.float32)
        v_h = np.hstack([local_v, np.ones((len(local_v), 1), dtype=np.float32)])
        world_v = (mw @ v_h.T).T[:, :3].astype(np.float32)

        # Extract triangulated faces
        if len(m.loop_triangles) > 0:
            tri_faces = np.array([list(tri.vertices) for tri in m.loop_triangles], dtype=np.int32)
        elif len(m.polygons) > 0:
            fan_faces = []
            for p in m.polygons:
                v_ids = list(p.vertices)
                for i in range(1, len(v_ids) - 1):
                    fan_faces.append([v_ids[0], v_ids[i], v_ids[i + 1]])
            tri_faces = np.array(fan_faces, dtype=np.int32) if fan_faces else np.empty((0, 3), dtype=np.int32)
        else:
            tri_faces = np.empty((0, 3), dtype=np.int32)

        # Material diffuse color
        col = None
        if m.materials and m.materials[0]:
            try:
                mat = m.materials[0]
                if mat.node_tree:
                    for node in mat.node_tree.nodes:
                        if node.type == "BSDF_PRINCIPLED" and "Base Color" in node.inputs:
                            col = list(node.inputs["Base Color"].default_value)
                            break
                if col is None and hasattr(mat, "diffuse_color"):
                    col = list(mat.diffuse_color)
            except Exception:
                pass

        if col is not None:
            col = normalize_color(col, default=None)

        if col is None:
            idx = palette_counter[0]
            palette_counter[0] += 1
            col = DEFAULT_BLEND_PALETTE[idx % len(DEFAULT_BLEND_PALETTE)]

        return MeshObject(
            name=obj.name,
            vertices=world_v,
            faces=tri_faces,
            color=col,
            visible=_is_object_visible(obj),
        )

    def _convert_bpy_object(obj: Any, col_objects: Optional[set]) -> Optional[Union[MeshObject, ObjectGroup]]:
        if obj.name in visited_objects:
            return None
        visited_objects.add(obj.name)

        children_raw = getattr(obj, "children", None)
        if children_raw is not None and not _is_mock(children_raw):
            valid_children = [
                c for c in children_raw
                if (col_objects is None or c in col_objects) and c.name not in visited_objects
            ]
        else:
            valid_children = []

        converted_children: List[MeshObject] = []
        for c in valid_children:
            res = _convert_bpy_object(c, col_objects)
            if res is not None:
                converted_children.append(res)

        obj_vis = _is_object_visible(obj)
        if obj.type == "MESH":
            mo = _extract_mesh_object(obj)
            if mo is None:
                return ObjectGroup(name=obj.name, objects=converted_children, visible=obj_vis) if converted_children else None
            if converted_children:
                return ObjectGroup(name=obj.name, objects=[mo, *converted_children], visible=obj_vis)
            return mo
        elif obj.type == "EMPTY":
            if converted_children:
                return ObjectGroup(name=obj.name, objects=converted_children, visible=obj_vis)
            return None
        else:
            if converted_children:
                return ObjectGroup(name=obj.name, objects=converted_children, visible=obj_vis)
            return None

    def _convert_bpy_collection(col: Any) -> Optional[ObjectGroup]:
        if _is_mock(col):
            return None
        col_objs = set(getattr(col, "objects", []))
        root_objs = [
            o for o in getattr(col, "objects", [])
            if (o.parent is None or _is_mock(o.parent) or o.parent not in col_objs) and o.name not in visited_objects
        ]
        items: List[MeshObject] = []
        for o in root_objs:
            res = _convert_bpy_object(o, col_objs)
            if res is not None:
                items.append(res)
        for child_col in getattr(col, "children", []):
            res_col = _convert_bpy_collection(child_col)
            if res_col is not None:
                items.append(res_col)
        if not items:
            return None
        col_vis = _is_collection_visible(col)
        return ObjectGroup(name=col.name, objects=items, visible=col_vis)

    scene = bpy.context.scene if hasattr(bpy.context, "scene") and bpy.context.scene and not _is_mock(bpy.context.scene) else (bpy.data.scenes[0] if bpy.data.scenes and not _is_mock(bpy.data.scenes[0]) else None)
    root_items: List[MeshObject] = []
    if scene and hasattr(scene, "collection") and scene.collection and not _is_mock(scene.collection):
        root_col = scene.collection
        root_col_objs = set(getattr(root_col, "objects", []))
        scene_roots = [
            o for o in getattr(root_col, "objects", [])
            if (o.parent is None or _is_mock(o.parent) or o.parent not in root_col_objs) and o.name not in visited_objects
        ]
        for o in scene_roots:
            res = _convert_bpy_object(o, root_col_objs)
            if res is not None:
                root_items.append(res)
        for child_col in getattr(root_col, "children", []):
            res_col = _convert_bpy_collection(child_col)
            if res_col is not None:
                root_items.append(res_col)

    # Fallback if any unlinked objects were missed (or in mock/simple scenes)
    for obj in bpy.data.objects:
        p = getattr(obj, "parent", None)
        if obj.name not in visited_objects and (p is None or _is_mock(p)):
            res = _convert_bpy_object(obj, None)
            if res is not None:
                root_items.append(res)

    stem = file_path.stem
    if not root_items:
        return MeshObject(name=stem, vertices=np.empty((0, 3), dtype=np.float32), faces=np.empty((0, 3), dtype=np.int32))
    elif len(root_items) == 1:
        single = root_items[0]
        if isinstance(single, ObjectGroup) and single.name in ("Collection", "Scene Collection"):
            single.name = stem
        return single
    else:
        return ObjectGroup(name=stem, objects=root_items)



def _load_blend_via_cli(file_path: Path, blender_exe: Path) -> Union[MeshObject, ObjectGroup]:
    """Load mesh objects from .blend using headless Blender CLI."""
    import trimesh
    from .loader import _trimesh_to_cad

    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp_glb:
        tmp_glb_path = Path(tmp_glb.name)

    try:
        py_script = (
            "import bpy, sys\n"
            f"bpy.ops.wm.open_mainfile(filepath=r'{file_path}')\n"
            f"bpy.ops.export_scene.gltf(filepath=r'{tmp_glb_path}', export_format='GLB')\n"
        )

        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", encoding="utf-8", delete=False) as tmp_py:
            tmp_py.write(py_script)
            tmp_py_path = Path(tmp_py.name)

        try:
            cmd = [str(blender_exe), "-b", "-P", str(tmp_py_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0 or not tmp_glb_path.is_file() or tmp_glb_path.stat().st_size == 0:
                err_msg = proc.stderr.strip() or proc.stdout.strip() or "Blender CLI load failed"
                raise RuntimeError(f"Blender CLI load failed: {err_msg}")

            loaded = trimesh.load(str(tmp_glb_path))
            return _trimesh_to_cad(loaded, name=file_path.stem)
        finally:
            tmp_py_path.unlink(missing_ok=True)
    finally:
        tmp_glb_path.unlink(missing_ok=True)


def _load_blend_via_subproc(file_path: Path) -> Union[MeshObject, ObjectGroup]:
    """Load model from .blend by invoking _load_blend_via_bpy in an isolated worker subprocess."""
    file_path = file_path.resolve()
    cad_root = Path(__file__).resolve().parent.parent.parent
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as out_tmp:
        out_pkl_path = Path(out_tmp.name)

    worker_code = (
        "import sys, pickle\n"
        "from pathlib import Path\n"
        f"cad_root = r'{cad_root}'\n"
        "if cad_root not in sys.path:\n"
        "    sys.path.insert(0, cad_root)\n"
        "from core.io.blender import _load_blend_via_bpy\n"
        f"res = _load_blend_via_bpy(Path(r'{file_path}'))\n"
        f"with open(r'{out_pkl_path}', 'wb') as f:\n"
        "    pickle.dump(res, f)\n"
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0 or not out_pkl_path.is_file() or out_pkl_path.stat().st_size == 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"Process exited with code {proc.returncode}"
            raise RuntimeError(f"Subprocess Blender load failed: {err_msg}")

        with open(out_pkl_path, "rb") as f:
            return pickle.load(f)
    finally:
        out_pkl_path.unlink(missing_ok=True)


def load_blend(
    file_path: Union[str, Path],
    use_subprocess: Optional[bool] = None,
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]:
    """
    Load a Blender (.blend) file from disk into a MeshObject or ObjectGroup.
    Prefers isolated subprocess bpy execution to avoid graphics context corruption in GUI runners.
    
    Args:
        file_path: Path to the .blend file on disk.
        use_subprocess: Force isolated subprocess execution (default: True when real bpy is present).
        
    Returns:
        MeshObject (if single mesh) or ObjectGroup (if multiple meshes).
    """
    p = Path(file_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Blender file not found: {p}")

    if _is_bpy_mocked():
        return _load_blend_via_bpy(p)

    if has_bpy():
        if use_subprocess is False:
            return _load_blend_via_bpy(p)
        try:
            return _load_blend_via_subproc(p)
        except Exception:
            return _load_blend_via_bpy(p)

    exe = find_blender_executable()
    if exe is not None:
        return _load_blend_via_cli(p, exe)

    raise CADDomainError(
        code=405,
        title="Blender Runtime Not Available",
        message=(
            f"Loading Blender (.blend) file '{p.name}' requires either the 'bpy' Python package "
            "('pip install bpy') or Blender installed on your system with 'blender' in PATH "
            "or the BLENDER_PATH environment variable set."
        ),
        hint="Install bpy into your virtual environment: pip install bpy",
    )


def load_blend_from_bytes(data: bytes, name: str = "imported_blend", **kwargs: Any) -> Union[MeshObject, ObjectGroup]:
    """Load a Blender model directly from .blend bytes in memory."""
    with tempfile.NamedTemporaryFile(suffix=".blend", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp_path.write_bytes(data)
    try:
        model = load_blend(tmp_path, **kwargs)
        if hasattr(model, "name"):
            model.name = name
        return model
    finally:
        tmp_path.unlink(missing_ok=True)


__all__ = [
    "has_bpy",
    "find_blender_executable",
    "is_blender_available",
    "get_blender_version",
    "export_blend",
    "export_blend_to_bytes",
    "load_blend",
    "load_blend_from_bytes",
]
