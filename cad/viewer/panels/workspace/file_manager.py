"""CAD File Management section (import/export dialog, format selector, save/load callbacks)."""

from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.io import CADExporter, CADLoader
from cad.core.common import get_available_formats, is_blender_installed
from cad.scene import ModelWrapperScene, SceneEntry
from cad.viewer._compat import dpg, load_scene_from_file
from ..base import PanelSection


class FileManagerPanelMixin(PanelSection):
    """CAD File Management section (import/export dialog, format selector, save/load callbacks)."""
    section_order = 20
    section_headers = {"header_file_manager": True}

    def build_section_ui(self) -> None:
        self._setup_ui_file_manager()

    def _setup_ui_file_manager(self) -> None:
        """Build the Universal CAD File Manager (Save / Load Any Format)."""
        with dpg.collapsing_header(label="CAD File Manager", tag="header_file_manager", default_open=True):
            hint_path = "Path (e.g. model.glb, part.stl, scene.blend)" if is_blender_installed() else "Path (e.g. model.glb, part.stl)"
            with dpg.group(horizontal=True):
                dpg.add_input_text(
                    tag="input_file_path",
                    default_value=self.default_file_path,
                    hint=hint_path,
                    width=275
                )
                dpg.add_button(
                    label="Browse...",
                    width=75,
                    callback=self._show_cad_file_dialog
                )
            with dpg.group(horizontal=True):
                dpg.add_combo(
                    items=get_available_formats(include_auto=True),
                    default_value="AUTO",
                    width=95,
                    tag="combo_file_format",
                    callback=self._on_file_format_changed,
                )
                dpg.add_button(
                    label="Save / Export",
                    width=118,
                    height=28,
                    callback=self.save_file_callback
                )
                dpg.add_button(
                    label="Load / Import",
                    width=118,
                    height=28,
                    callback=self.load_file_callback
                )
            dpg.add_text("", tag="text_file_status", wrap=360, color=(120, 230, 150, 255), show=False)

    def _setup_file_dialog(self) -> None:
        """Register the native multi-format CAD file import/export dialog."""
        current_folder_str = str(Path.cwd().resolve())
        with dpg.file_dialog(
            tag="cad_file_dialog",
            label="Import / Export CAD File",
            directory_selector=False,
            show=False,
            callback=self._file_selected,
            width=700,
            height=450,
            default_path=current_folder_str,
        ):
            # All Supported Files filter (shows all supported 3D models, 2D drawings, and scene scripts)
            all_supported_exts = [".3mf", ".fbx", ".stl", ".obj", ".glb", ".gltf", ".ply", ".dxf", ".svg", ".py"]
            if is_blender_installed():
                all_supported_exts.insert(0, ".blend")
            filter_exts = ",".join(all_supported_exts)
            filter_wildcards = " ".join(f"*{e}" for e in all_supported_exts)
            dpg.add_file_extension(
                f"All Supported Files ({filter_wildcards}){{{filter_exts}}}",
                color=(120, 255, 180, 255),
            )

            # 3D Mesh & Manufacturing Models filter
            mesh_exts = [".3mf", ".fbx", ".stl", ".obj", ".glb", ".gltf", ".ply"]
            if is_blender_installed():
                mesh_exts.insert(0, ".blend")
            dpg.add_file_extension(
                f"3D Models ({' '.join(f'*{e}' for e in mesh_exts)}){{{','.join(mesh_exts)}}}",
                color=(80, 220, 255, 255),
            )

            # Individual formats with human-readable labels
            dpg.add_file_extension(".3mf", color=(255, 140, 80, 255), custom_text="[3MF] 3D Manufacturing Format (.3mf)")
            dpg.add_file_extension(".fbx", color=(180, 140, 255, 255), custom_text="[FBX] Autodesk Filmbox (.fbx)")
            dpg.add_file_extension(".stl", color=(0, 255, 120, 255), custom_text="[STL] Stereolithography (.stl)")
            dpg.add_file_extension(".obj", color=(200, 120, 255, 255), custom_text="[OBJ] Wavefront OBJ (.obj)")
            dpg.add_file_extension(".glb", color=(80, 180, 255, 255), custom_text="[GLB] GL Transmission Format Binary (.glb)")
            dpg.add_file_extension(".gltf", color=(100, 200, 255, 255), custom_text="[GLTF] GL Transmission Format JSON (.gltf)")
            dpg.add_file_extension(".ply", color=(80, 230, 220, 255), custom_text="[PLY] Polygon File Format (.ply)")
            if is_blender_installed():
                dpg.add_file_extension(".blend", color=(255, 160, 40, 255), custom_text="[BLEND] Blender Scene (.blend)")
            dpg.add_file_extension(".dxf", color=(255, 220, 80, 255), custom_text="[DXF] AutoCAD Drawing Exchange (.dxf)")
            dpg.add_file_extension(".svg", color=(255, 120, 180, 255), custom_text="[SVG] Scalable Vector Graphics (.svg)")
            dpg.add_file_extension(".py", color=(120, 255, 120, 255), custom_text="[PY] Parametric Python Scene (.py)")
            dpg.add_file_extension(".*", custom_text="All Files (*.*)")

    def _set_file_status(self, msg: str, color: Tuple[int, int, int, int] = (120, 230, 150, 255)) -> None:
        """Update file status label and global status label."""
        self.status_message = msg
        for tag in ("text_file_status", "text_stl_status"):
            if dpg.does_item_exist(tag):
                try:
                    dpg.set_value(tag, msg)
                    dpg.configure_item(tag, color=color, show=bool(msg and msg.strip()))
                except Exception:
                    pass
        if dpg.does_item_exist("text_status"):
            try:
                dpg.set_value("text_status", msg)
            except Exception:
                pass

    def _file_selected(self, sender: str, app_data: Dict[str, Any]) -> None:
        """Handle selection from native file dialog."""
        selected = app_data.get("file_path_name", "")
        if not selected and "selections" in app_data and app_data["selections"]:
            selected = list(app_data["selections"].values())[0]
        if selected:
            clean_path = str(Path(selected).resolve())
            self._last_browsed_dir = str(Path(selected).parent.resolve())
            for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, clean_path)
            ext = Path(selected).suffix.lower().lstrip(".")
            if ext in ("glb", "stl", "obj", "ply", "blend", "gltf", "3mf", "fbx", "dxf", "svg"):
                for combo_tag in ("combo_file_format", "combo_export_format"):
                    if dpg.does_item_exist(combo_tag):
                        dpg.set_value(combo_tag, ext.upper())
            self._set_file_status(f"Selected: {Path(selected).name}", color=(180, 220, 255, 255))

    def _show_cad_file_dialog(self, *args: Any, **kwargs: Any) -> None:
        """Show native file dialog starting from current directory or last browsed folder."""
        cur_dir = getattr(self, "_last_browsed_dir", None) or str(Path.cwd().resolve())
        if dpg.does_item_exist("input_file_path"):
            val = dpg.get_value("input_file_path")
            if val and str(val).strip():
                try:
                    p = Path(str(val).strip(' \t\r\n"\'')).expanduser()
                    if p.is_dir():
                        cur_dir = str(p.resolve())
                    elif p.parent.is_dir():
                        cur_dir = str(p.parent.resolve())
                except Exception:
                    pass
        if dpg.does_item_exist("cad_file_dialog"):
            try:
                dpg.configure_item("cad_file_dialog", default_path=cur_dir)
            except Exception:
                pass
            dpg.show_item("cad_file_dialog")

    def _show_import_file_dialog(self, *args: Any, **kwargs: Any) -> None:
        """Open the file selector window to choose a 3D model or scene to import."""
        self._show_cad_file_dialog(*args, **kwargs)

    def _show_export_file_dialog(self, *args: Any, **kwargs: Any) -> None:
        """Open the file selector window to choose a target destination to export."""
        self._show_cad_file_dialog(*args, **kwargs)

    def _on_file_format_changed(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Update file extension in input field when format dropdown changes."""
        fmt = (app_data or (dpg.get_value("combo_file_format") if dpg.does_item_exist("combo_file_format") else "")).strip().lower()
        if not fmt or fmt == "auto":
            return
        for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
            if dpg.does_item_exist(tag):
                cur = dpg.get_value(tag)
                if cur:
                    p = Path(cur)
                    new_val = str(p.with_suffix(f".{fmt}"))
                    dpg.set_value(tag, new_val)

    def save_file_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Save the active scene model to any supported CAD format (.stl, .obj, .ply, .glb, .gltf, .3mf, .fbx, .blend, .dxf, .svg)."""
        try:
            raw_path = ""
            for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    if val and str(val).strip():
                        raw_path = str(val).strip(' \t\r\n"\'')
                        break
            if not raw_path:
                raw_path = self.default_file_path

            combo_fmt = ""
            for tag in ("combo_file_format", "combo_export_format"):
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    if val:
                        combo_fmt = str(val).strip().lower()
                        break

            dest = Path(raw_path)
            if combo_fmt and combo_fmt != "auto":
                fmt_clean = combo_fmt
                if not dest.suffix or dest.suffix.lower().lstrip(".") != fmt_clean:
                    dest = dest.with_suffix(f".{fmt_clean}")
            else:
                ext = dest.suffix.lower().lstrip(".")
                if ext in CADExporter.supported_formats():
                    fmt_clean = ext
                else:
                    fmt_clean = "glb"
                    dest = dest.with_suffix(".glb")

            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self._set_file_status(f"Invalid directory path: {e}", color=(255, 90, 90, 255))
                return

            model = self.get_model_safe()
            if model is None:
                self._set_file_status("Error: No 3D model geometry to export!", color=(255, 90, 90, 255))
                return
            face_cnt = getattr(model, "face_count", 0)
            if face_cnt == 0 and not hasattr(model, "segments") and not hasattr(model, "vertices"):
                self._set_file_status("Error: No 3D model geometry to export!", color=(255, 90, 90, 255))
                return

            saved_path = dest
            try:
                out_path = CADExporter.export(model, dest, file_format=fmt_clean)
                saved_path = Path(out_path)
            except PermissionError:
                # Destination locked by external application, fallback to alternate timestamped filename
                timestamp = time.strftime("%H%M%S")
                alt_path = dest.with_stem(f"{dest.stem}_{timestamp}")
                try:
                    out_path = CADExporter.export(model, alt_path, file_format=fmt_clean)
                    saved_path = Path(out_path)
                    try:
                        file_size_kb = os.path.getsize(saved_path) / 1024.0
                    except Exception:
                        file_size_kb = 0.0
                    msg = (
                        f"Notice: '{dest.name}' was locked by external app.\n"
                        f"Saved to: {saved_path.name} ({face_cnt} tris, {file_size_kb:.1f} KB)"
                    )
                    self._set_file_status(msg, color=(255, 210, 80, 255))
                    for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                        if dpg.does_item_exist(tag):
                            dpg.set_value(tag, str(saved_path.resolve()))
                    return
                except Exception as e2:
                    self._set_file_status(f"Permission error saving {fmt_clean.upper()}: {e2}", color=(255, 90, 90, 255))
                    return
            except Exception as e:
                self._set_file_status(f"Error saving {fmt_clean.upper()}: {e}", color=(255, 90, 90, 255))
                return

            try:
                file_size_kb = os.path.getsize(saved_path) / 1024.0
            except Exception:
                file_size_kb = 0.0
            face_info = f"{face_cnt} tris, " if face_cnt > 0 else ""
            msg = f"Saved {fmt_clean.upper()}: {saved_path.name} ({face_info}{file_size_kb:.1f} KB)\n{saved_path.resolve()}"
            self._set_file_status(msg, color=(120, 230, 150, 255))
            for tag in ("input_file_path", "input_stl_path", "input_cad_export_path"):
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, str(saved_path.resolve()))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._set_file_status(f"Unexpected error during save: {e}", color=(255, 90, 90, 255))

    @property
    def default_stl_path(self) -> str:
        """Backward-compatibility property returning an STL path alongside default_file_path."""
        base = getattr(self, "default_file_path", None)
        if base:
            return str(Path(base).with_suffix(".stl"))
        return str((Path.cwd().resolve() / "export.stl").resolve())

    @default_stl_path.setter
    def default_stl_path(self, val: str) -> None:
        self.default_file_path = val

    def load_file_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Load an existing CAD model or scene file into the 3D viewport (supports .blend, .stl, .obj, .ply, .glb, .gltf, .3mf, .fbx, .py)."""
        try:
            raw_path = ""
            for tag in ("input_file_path", "input_stl_path"):
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    if val and str(val).strip():
                        raw_path = str(val).strip(' \t\r\n"\'')
                        break
            if not raw_path:
                raw_path = self.default_file_path

            p = Path(raw_path).expanduser().resolve()
            if not p.is_file():
                self._set_file_status(f"Error: File not found: {raw_path}", color=(255, 90, 90, 255))
                return

            ext = p.suffix.lower()
            if ext == ".py" or ext in (".blend", ".stl", ".obj", ".ply", ".glb", ".gltf", ".3mf", ".fbx"):
                entry = load_scene_from_file(p)
            else:
                loaded_cad = CADLoader.load(p)
                display_name = getattr(loaded_cad, "name", p.stem) or p.stem
                key = f"{display_name} ({p.name})"
                entry = SceneEntry(
                    key=key,
                    display_name=display_name,
                    stem=p.stem,
                    module_name=f"mesh_{p.stem}_{abs(hash(str(p))) % 100000}",
                    file_path=p,
                    factory=lambda p=p, dn=display_name: ModelWrapperScene(CADLoader.load(p), name=dn),
                )
            self.register_in_memory_scene(entry)
            model = self.get_model_safe()
            tri_count = getattr(model, "face_count", 0) if model is not None else 0
            fmt_label = ext.upper().lstrip(".") if ext else "FILE"
            msg = f"Loaded {fmt_label}: {p.name} ({tri_count} tris)"
            self._set_file_status(msg, color=(120, 230, 150, 255))
            self.update_stats_ui(force=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._set_file_status(f"Error loading file: {e}", color=(255, 90, 90, 255))

    # Backwards-compatible legacy aliases
    _set_stl_status = _set_file_status
    _stl_file_selected = _file_selected
    save_stl_callback = save_file_callback
    export_cad_callback = save_file_callback
    load_stl_callback = load_file_callback


__all__ = ["FileManagerPanelMixin"]
