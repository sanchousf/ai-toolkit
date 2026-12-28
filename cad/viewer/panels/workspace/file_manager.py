"""CAD File Management section (import/export dialog, format selector, save/load callbacks)."""

from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.io import (
    CADExporter,
    CADLoader,
    get_supported_formats,
    get_supported_extensions,
    get_format_by_extension,
)
from cad.core.common import get_available_formats, is_blender_installed, is_brep_installed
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
            hint_parts = ["model.glb", "part.stl"]
            if is_brep_installed():
                hint_parts.append("part.step")
            if is_blender_installed():
                hint_parts.append("scene.blend")
            hint_path = f"Path (e.g. {', '.join(hint_parts)})"
            with dpg.group(horizontal=True):
                dpg.add_input_text(
                    tag="input_file_path",
                    default_value=self.default_file_path,
                    hint=hint_path,
                    width=269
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
                    width=96,
                    tag="combo_file_format",
                    callback=self._on_file_format_changed,
                )
                dpg.add_button(
                    label="Save / Export",
                    width=120,
                    height=28,
                    callback=self.save_file_callback
                )
                dpg.add_button(
                    label="Load / Import",
                    width=120,
                    height=28,
                    callback=self.load_file_callback
                )
            dpg.add_text(
                "",
                tag="text_file_status",
                wrap=self._register_responsive_wrap("text_file_status"),
                color=(120, 230, 150, 255),
                show=False,
            )

    def _setup_file_dialog(self) -> None:
        """Register the native multi-format CAD file import/export dialog."""
        current_folder_str = str(Path.cwd().resolve())
        with dpg.file_dialog(
            tag="cad_file_dialog",
            label="Import / Export CAD File",
            directory_selector=False,
            show=False,
            modal=True,
            callback=self._file_selected,
            width=700,
            height=450,
            default_path=current_folder_str,
        ):
            # All Supported Files filter (derived from central format registry)
            all_specs = get_supported_formats(available_only=True)
            all_supported_exts = get_supported_extensions(available_only=True)
            filter_exts = ",".join(all_supported_exts)
            filter_wildcards = " ".join(f"*{e}" for e in all_supported_exts)
            dpg.add_file_extension(
                f"All Supported Files ({filter_wildcards}){{{filter_exts}}}",
                color=(120, 255, 180, 255),
            )

            # 3D & B-rep Models filter
            model_exts = get_supported_extensions(available_only=True, categories=("3d", "brep"))
            if model_exts:
                dpg.add_file_extension(
                    f"3D & B-rep Models ({' '.join(f'*{e}' for e in model_exts)}){{{','.join(model_exts)}}}",
                    color=(80, 220, 255, 255),
                )

            # 3D Mesh / Triangle Files filter
            mesh_exts = get_supported_extensions(available_only=True, categories=("3d",))
            if mesh_exts:
                dpg.add_file_extension(
                    f"3D Mesh Files ({' '.join(f'*{e}' for e in mesh_exts)}){{{','.join(mesh_exts)}}}",
                    color=(0, 255, 160, 255),
                )

            # B-rep CAD Solids filter (when OCP is installed)
            brep_exts = get_supported_extensions(available_only=True, categories=("brep",))
            if brep_exts:
                dpg.add_file_extension(
                    f"B-rep CAD Files ({' '.join(f'*{e}' for e in brep_exts)}){{{','.join(brep_exts)}}}",
                    color=(100, 240, 200, 255),
                )

            # Individual formats in "Description (*ext1 *ext2){ext1,ext2}" format
            for spec in all_specs:
                ext_wildcards = " ".join(f"*{e}" for e in spec.extensions)
                ext_list = ",".join(spec.extensions)
                dpg.add_file_extension(
                    f"{spec.description} ({ext_wildcards}){{{ext_list}}}",
                    color=spec.color,
                    custom_text=f"[{spec.label}]",
                )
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
            ext = Path(selected).suffix.lower()
            spec = get_format_by_extension(ext)
            if spec is not None and spec.can_export:
                for combo_tag in ("combo_file_format", "combo_export_format"):
                    if dpg.does_item_exist(combo_tag):
                        dpg.set_value(combo_tag, spec.label)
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

            from cad.scene.inspect import (
                check_target_isolation_mode,
                compute_target_fingerprint,
                inspect_scene_target,
                is_target_approved,
            )
            if getattr(self, "_viewport_ready", False):
                try:
                    report = inspect_scene_target(p)
                except Exception:
                    report = None
                if report is not None and report.is_risky:
                    iso_mode, iso_warn = check_target_isolation_mode(p)
                    fingerprint = compute_target_fingerprint(p)
                    if not is_target_approved(p, fingerprint, iso_mode):
                        self._show_package_inspect_modal(
                            p,
                            report,
                            isolation_mode=iso_mode,
                            isolation_warning=iso_warn,
                            fingerprint=fingerprint,
                        )
                        return

            self._load_resolved_file(p)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._set_file_status(f"Error loading file: {e}", color=(255, 90, 90, 255))

    def _show_package_inspect_modal(
        self,
        target_path: Path,
        report: Any = None,
        *,
        isolation_mode: str = "full",
        isolation_warning: Optional[str] = None,
        fingerprint: str = "",
    ) -> None:
        """Show a zero-execution pre-flight warning modal before opening a risky scene or .cadpkg."""
        from cad.scene.inspect import approve_target, inspect_scene_target

        if report is None:
            report = inspect_scene_target(target_path)
        if report is None:
            self._load_resolved_file(target_path)
            return
        tag = "modal_package_inspect"
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)

        risk = report.risk_level
        risk_colors = {
            "clean": (110, 230, 140, 255),
            "low": (180, 220, 255, 255),
            "medium": (255, 200, 90, 255),
            "high": (255, 105, 95, 255),
        }
        risk_color = risk_colors.get(risk, (220, 220, 220, 255))

        def _confirm_open(remember: bool = False) -> None:
            if dpg.does_item_exist(tag):
                dpg.delete_item(tag)
            if remember and fingerprint:
                try:
                    approve_target(target_path, fingerprint, isolation_mode)
                except Exception:
                    pass
            try:
                self._load_resolved_file(target_path)
            except Exception as exc:
                self._set_file_status(f"Error loading file: {exc}", color=(255, 90, 90, 255))

        def _cancel() -> None:
            if dpg.does_item_exist(tag):
                dpg.delete_item(tag)

        open_label = (
            "Open Anyway (Sandbox OFF)"
            if isolation_mode == "disabled"
            else ("Open in Reduced Safety" if isolation_mode == "reduced" else "Open in Sandbox")
        )

        with dpg.window(
            tag=tag,
            label=f"Security Warning: {target_path.name}",
            modal=True,
            width=580,
            height=460 if isolation_warning else 420,
            no_collapse=True,
        ):
            dpg.add_text(
                f"Risk Assessment: {risk.upper()}"
                + (" (Downloaded from Internet)" if report.has_mark_of_the_web else ""),
                color=risk_color,
            )
            if isolation_warning:
                dpg.add_text(isolation_warning, color=(255, 125, 75, 255), wrap=550)
            dpg.add_text(
                f"Target: {report.name} | Entry: {report.entry_scene} | "
                f"Scenes: {report.scene_count}, Assets: {report.asset_count}, Cache: {report.cache_count}",
                wrap=550,
            )
            dpg.add_separator()
            with dpg.child_window(width=-1, height=275, border=True):
                dpg.add_text(report.format_text(show_files=True), wrap=535)
            dpg.add_spacer(height=6)
            with dpg.group(horizontal=True):
                dpg.add_button(label=open_label, width=180, callback=lambda: _confirm_open(remember=False))
                dpg.add_button(
                    label="Always Open (Until Changed)",
                    width=210,
                    callback=lambda: _confirm_open(remember=True),
                )
                dpg.add_button(label="Cancel", width=95, callback=_cancel)

    def _load_resolved_file(self, p: Path) -> None:
        """Load a resolved CAD file or scene path directly into the viewer."""
        ext = p.suffix.lower()
        importable_exts = set(get_supported_extensions(available_only=True, can_import=True))
        if ext in importable_exts:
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

    # Backwards-compatible legacy aliases
    _set_stl_status = _set_file_status
    _stl_file_selected = _file_selected
    save_stl_callback = save_file_callback
    export_cad_callback = save_file_callback
    load_stl_callback = load_file_callback


__all__ = ["FileManagerPanelMixin"]
