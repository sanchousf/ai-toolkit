"""
Blender I/O Bridge: Native .blend file export and import engine.
Supports in-process Blender Python API (bpy) and headless Blender CLI (blender -b).
"""

from __future__ import annotations
import os
import sys
import shutil
import tempfile
import subprocess
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Tuple
import numpy as np

try:
    from ..geometry.object import MeshObject, ObjectGroup, CADPart
    from ..common.errors import CADExportError, CADDomainError
    from ..common.constants import DEFAULT_CAD_COLOR
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup, CADPart
    from core.common.errors import CADDomainError, CADDomainError as CADExportError
    from core.common.constants import DEFAULT_CAD_COLOR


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
    # 1. Environment variables
    for env_var in ("BLENDER_PATH", "BLENDER_BIN"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val).expanduser().resolve()
            if p.is_file() and os.access(p, os.X_OK):
                return p
            elif p.is_dir():
                for candidate in (p / "blender.exe", p / "blender"):
                    if candidate.is_file() and os.access(candidate, os.X_OK):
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
    """Export CAD model or assembly to .blend using in-process bpy."""
    import bpy

    # Initialize empty Blender file
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def add_item_to_blender(item: Any, parent_transform: Optional[np.ndarray] = None) -> None:
        if isinstance(item, ObjectGroup):
            # Compound transformation for children
            child_M = item.get_child_transform(parent_transform)
            for child in item.children:
                if child is not None:
                    add_item_to_blender(child, child_M)
            return

        verts = item.get_vertices(parent_transform)
        faces = item.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            return

        name = getattr(item, "name", "Part") or "Part"
        mesh_data = bpy.data.meshes.new(name=name)
        mesh_data.from_pydata(verts.tolist(), [], faces.tolist())
        mesh_data.update()

        obj = bpy.data.objects.new(name=name, object_data=mesh_data)

        # Apply diffuse color as material if present
        color = getattr(item, "color", None)
        if color is not None:
            try:
                mat = bpy.data.materials.new(name=f"Mat_{name}")
                if len(color) == 3:
                    mat.diffuse_color = (float(color[0]), float(color[1]), float(color[2]), 1.0)
                elif len(color) >= 4:
                    mat.diffuse_color = (float(color[0]), float(color[1]), float(color[2]), float(color[3]))
                mesh_data.materials.append(mat)
            except Exception:
                pass

        bpy.context.collection.objects.link(obj)

    add_item_to_blender(model)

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


def export_blend(
    model: Union[MeshObject, ObjectGroup, CADPart, Any],
    file_path: Union[str, Path],
    **kwargs: Any,
) -> Path:
    """
    Export a 3D CAD model or assembly to a native Blender (.blend) file.
    Prefers in-process bpy module, falls back to headless Blender executable.
    
    Args:
        model: MeshObject, ObjectGroup, CADPart, or trimesh.Trimesh.
        file_path: Target .blend file path on disk.
        
    Returns:
        Path to the exported .blend file.
    """
    p = Path(file_path).resolve()

    if has_bpy():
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
    """Load mesh objects from .blend using in-process bpy."""
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(file_path))
    bpy.context.view_layer.update()

    loaded_meshes: List[MeshObject] = []

    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue

        m = obj.data
        if not m.vertices:
            continue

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
            # Fallback fan-triangulation of polygons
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
                col = list(m.materials[0].diffuse_color)
            except Exception:
                pass

        if col is not None:
            try:
                if all(0.0 <= float(c) <= 1.0 for c in col):
                    col = tuple(int(float(c) * 255) for c in col)
                if len(col) == 3:
                    col = (col[0], col[1], col[2], 255)
            except Exception:
                col = DEFAULT_BLEND_PALETTE[len(loaded_meshes) % len(DEFAULT_BLEND_PALETTE)]
        else:
            col = DEFAULT_BLEND_PALETTE[len(loaded_meshes) % len(DEFAULT_BLEND_PALETTE)]

        mo = MeshObject(
            name=obj.name,
            vertices=world_v,
            faces=tri_faces,
            color=col,
        )
        loaded_meshes.append(mo)

    stem = file_path.stem
    if not loaded_meshes:
        return MeshObject(name=stem, vertices=np.empty((0, 3), dtype=np.float32), faces=np.empty((0, 3), dtype=np.int32))
    elif len(loaded_meshes) == 1:
        return loaded_meshes[0]
    else:
        return ObjectGroup(name=stem, objects=loaded_meshes)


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


def load_blend(file_path: Union[str, Path], **kwargs: Any) -> Union[MeshObject, ObjectGroup]:
    """
    Load a Blender (.blend) file from disk into a MeshObject or ObjectGroup.
    Prefers in-process bpy module, falls back to headless Blender executable.
    
    Args:
        file_path: Path to the .blend file on disk.
        
    Returns:
        MeshObject (if single mesh) or ObjectGroup (if multiple meshes).
    """
    p = Path(file_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Blender file not found: {p}")

    if has_bpy():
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
