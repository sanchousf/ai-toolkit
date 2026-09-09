"""
3D CAD & Scene Viewer - Creality Ready.
Main application providing 3D viewport, camera controls, STL export/import,
and dynamic scene loading from 'scripts/scenes/'.
"""

from __future__ import annotations
import os
import sys
import time
import argparse
import importlib
import importlib.util
from pathlib import Path
from typing import Dict, Any, Optional, Type, Callable, List, Tuple
import numpy as np

# Ensure scripts directory is in sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dearpygui.dearpygui as dpg
from utils.scene import BaseScene
from utils.object import MeshObject
from utils.stl_helper import STLHelper
from utils.preview import PreviewRenderer


def discover_scenes(scenes_dir: Path) -> Dict[str, Callable[[], BaseScene]]:
    """
    Dynamically discover all available scenes in the scenes directory.
    Returns a dictionary of {DisplayName: SceneFactory}.
    """
    scenes: Dict[str, Callable[[], BaseScene]] = {}

    if not scenes_dir.is_dir():
        return scenes

    for py_file in sorted(scenes_dir.glob("*.py")):
        if py_file.stem == "__init__":
            continue

        module_name = f"scenes.{py_file.stem}"
        try:
            mod = importlib.import_module(module_name)
            # Find BaseScene subclass in module without instantiating it
            scene_cls: Optional[Type[BaseScene]] = None
            if hasattr(mod, "Scene") and isinstance(mod.Scene, type) and issubclass(mod.Scene, BaseScene):
                scene_cls = mod.Scene
            else:
                for attr_name in dir(mod):
                    attr = getattr(mod, attr_name)
                    if isinstance(attr, type) and issubclass(attr, BaseScene) and attr is not BaseScene:
                        scene_cls = attr
                        break

            if scene_cls is not None:
                display_name = getattr(scene_cls, "name", py_file.stem)
                factory = getattr(mod, "create_scene", lambda cls=scene_cls: cls())
                scenes[f"{display_name} ({py_file.stem})"] = factory
            elif hasattr(mod, "create_scene") and callable(mod.create_scene):
                display_name = getattr(mod.create_scene, "name", py_file.stem)
                scenes[f"{display_name} ({py_file.stem})"] = mod.create_scene
        except Exception as e:
            print(f"[WARN] Failed to load scene module {py_file.name}: {e}")

    return scenes


class SceneViewerApp:
    """
    Modular 3D CAD & Scene Viewer Application.
    Supports dynamic scene selection from 'scripts/scenes/', real-time 3D rendering,
    flying camera, STL export/import, and statistical analysis.
    """

    def __init__(self, window_width: int = 1200, window_height: int = 750, initial_scene: Optional[str] = None):
        self.window_width: int = window_width
        self.window_height: int = window_height
        self.scenes_dir: Path = SCRIPTS_DIR / "scenes"

        # Discovered scenes mapping
        self.scene_factories: Dict[str, Callable[[], BaseScene]] = discover_scenes(self.scenes_dir)
        self.scene_names: List[str] = list(self.scene_factories.keys())

        # Fallback scene if no scenes found
        if not self.scene_names:
            class EmptyScene(BaseScene):
                name = "Empty Scene"
                def __init__(self):
                    super().__init__()
                    from utils.primitives import BoxModel
                    self.box = BoxModel(length=20.0, width=20.0, height=20.0)
                def get_model(self):
                    return self.box

            self.scene_factories["Empty Scene (default)"] = lambda: EmptyScene()
            self.scene_names = ["Empty Scene (default)"]

        # Determine initial scene (default to gsp03s if available, otherwise first scene)
        self.active_scene_name: str = self.scene_names[0]
        if initial_scene:
            init_lower = initial_scene.strip().lower()
            for sname in self.scene_names:
                if (
                    init_lower == sname.lower()
                    or f"({init_lower})" in sname.lower()
                    or init_lower in sname.lower()
                ):
                    self.active_scene_name = sname
                    break
        else:
            for sname in self.scene_names:
                if "gsp03s" in sname.lower():
                    self.active_scene_name = sname
                    break

        self.active_scene: BaseScene = self.scene_factories[self.active_scene_name]()

        self.renderer: PreviewRenderer = PreviewRenderer(width=780, height=680)
        self.default_stl_path: str = str((WORKSPACE_ROOT / "export.stl").resolve())
        self.status_message: str = f"Loaded scene: {self.active_scene_name}"

    def on_scene_changed(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch active scene when a new item is selected in the dropdown."""
        if not app_data or app_data not in self.scene_factories:
            return

        # Cleanup old scene
        if hasattr(self.active_scene, "cleanup_ui"):
            self.active_scene.cleanup_ui()

        # Instantiate new scene
        self.active_scene_name = app_data
        self.active_scene = self.scene_factories[self.active_scene_name]()

        # Re-populate scene UI container
        if dpg.does_item_exist("group_scene_controls"):
            dpg.delete_item("group_scene_controls", children_only=True)
            self.active_scene.setup_ui("group_scene_controls", self.on_model_modified)

        # Reset camera to frame new model
        model = self.active_scene.get_model()
        if model is not None:
            _, _, size = model.bounding_box
            extent = float(max(size)) if not np.all(size == 0) else 50.0
            self.renderer.camera.reset_view(model.centroid, extent=extent)

        self.status_message = f"Active Scene: {self.active_scene_name}"
        self.renderer.mark_dirty(reload_geometry=True)
        self.update_stats_ui()

    def on_model_modified(self) -> None:
        """Callback invoked by scenes whenever their 3D model geometry updates."""
        self.renderer.mark_dirty(reload_geometry=True)
        self.update_stats_ui()

    def update_stats_ui(self) -> None:
        """Update statistics displayed in the ImGui control panel."""
        model = self.active_scene.get_model()
        if model is None:
            return

        min_xyz, max_xyz, size_xyz = model.bounding_box
        if dpg.does_item_exist("text_dim"):
            dpg.set_value("text_dim", f"{size_xyz[0]:.1f} x {size_xyz[1]:.1f} x {size_xyz[2]:.1f} mm")
        if dpg.does_item_exist("text_vol"):
            vol_cm3 = model.volume / 1000.0
            dpg.set_value("text_vol", f"{model.volume:,.1f} mm³ ({vol_cm3:.2f} cm³)")
        if dpg.does_item_exist("text_area"):
            dpg.set_value("text_area", f"{model.surface_area:,.1f} mm²")
        if dpg.does_item_exist("text_tris"):
            dpg.set_value("text_tris", f"{model.face_count} faces ({model.vertex_count} vertices)")
        if dpg.does_item_exist("text_status"):
            scene_msg = getattr(self.active_scene, "status_message", self.status_message)
            dpg.set_value("text_status", scene_msg)

    def _set_stl_status(self, msg: str, color: Tuple[int, int, int, int] = (120, 230, 150, 255)) -> None:
        """Update STL status label and global status label."""
        self.status_message = msg
        if dpg.does_item_exist("text_stl_status"):
            dpg.set_value("text_stl_status", msg)
            dpg.configure_item("text_stl_status", color=color)
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)

    def _stl_file_selected(self, sender: str, app_data: Dict[str, Any]) -> None:
        """Handle selection from native file dialog."""
        selected = app_data.get("file_path_name", "")
        if not selected and "selections" in app_data and app_data["selections"]:
            selected = list(app_data["selections"].values())[0]
        if selected:
            clean_path = str(Path(selected).resolve())
            if dpg.does_item_exist("input_stl_path"):
                dpg.set_value("input_stl_path", clean_path)
            self._set_stl_status(f"Selected: {Path(selected).name}", color=(180, 220, 255, 255))

    def save_stl_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Save the active scene model to an STL file with path sanitization and locked-file fallback."""
        raw_path = dpg.get_value("input_stl_path") if dpg.does_item_exist("input_stl_path") else ""
        raw_path = raw_path.strip(' \t\r\n"\'') if raw_path else ""
        if not raw_path:
            raw_path = self.default_stl_path

        dest = Path(raw_path)
        if not dest.suffix or dest.suffix.lower() != ".stl":
            dest = dest.with_suffix(".stl")

        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._set_stl_status(f"Invalid directory path: {e}", color=(255, 90, 90, 255))
            return

        model = self.active_scene.get_model()
        if model is None or model.face_count == 0:
            self._set_stl_status("Error: No 3D model geometry to export!", color=(255, 90, 90, 255))
            return

        saved_path = dest
        try:
            STLHelper.save_model(str(dest), model, binary=True)
        except PermissionError:
            # Slicer or external viewer has locked dest file, fallback to alternate name
            timestamp = time.strftime("%H%M%S")
            alt_path = dest.with_stem(f"{dest.stem}_{timestamp}")
            try:
                STLHelper.save_model(str(alt_path), model, binary=True)
                saved_path = alt_path
                file_size_kb = os.path.getsize(saved_path) / 1024.0
                msg = (
                    f"Notice: '{dest.name}' was locked by external app (slicer).\n"
                    f"Saved to: {saved_path.name} ({model.face_count} tris, {file_size_kb:.1f} KB)"
                )
                self._set_stl_status(msg, color=(255, 210, 80, 255))
                if dpg.does_item_exist("input_stl_path"):
                    dpg.set_value("input_stl_path", str(saved_path.resolve()))
                return
            except Exception as e2:
                self._set_stl_status(f"Permission error saving STL: {e2}", color=(255, 90, 90, 255))
                return
        except Exception as e:
            self._set_stl_status(f"Error saving STL: {e}", color=(255, 90, 90, 255))
            return

        file_size_kb = os.path.getsize(saved_path) / 1024.0
        msg = f"Saved STL: {saved_path.name} ({model.face_count} tris, {file_size_kb:.1f} KB)\n{saved_path.resolve()}"
        self._set_stl_status(msg, color=(120, 230, 150, 255))

    def load_stl_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Load an existing STL file into the 3D viewport."""
        raw_path = dpg.get_value("input_stl_path") if dpg.does_item_exist("input_stl_path") else ""
        raw_path = raw_path.strip(' \t\r\n"\'') if raw_path else ""
        if not raw_path:
            raw_path = self.default_stl_path

        p = Path(raw_path)
        if not p.is_file():
            self._set_stl_status(f"Error: File not found: {raw_path}", color=(255, 90, 90, 255))
            return

        model = self.active_scene.get_model()
        try:
            verts, faces = STLHelper.load_stl(str(p))
            model.set_mesh(verts, faces, name=p.stem)
            _, _, size = model.bounding_box
            extent = float(max(size)) if not np.all(size == 0) else 50.0
            self.renderer.camera.reset_view(model.centroid, extent=extent)
            self.renderer.mark_dirty(reload_geometry=True)
            msg = f"Loaded STL: {len(faces)} tris from {p.name}"
            self._set_stl_status(msg, color=(120, 230, 150, 255))
            self.update_stats_ui()
        except Exception as e:
            self._set_stl_status(f"Error loading STL: {e}", color=(255, 90, 90, 255))

    def reset_camera_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Reset camera view to frame the model nicely."""
        model = self.active_scene.get_model()
        if model is not None:
            _, _, size = model.bounding_box
            extent = float(max(size)) if not np.all(size == 0) else 50.0
            self.renderer.camera.reset_view(model.centroid, extent=extent)
            self.renderer.mark_dirty(reload_geometry=False)
            self.status_message = "Camera reset to default view."
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def render_mode_callback(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch shading mode."""
        if app_data:
            self.renderer.render_mode = app_data
            self.renderer.mark_dirty(reload_geometry=False)

    def setup_ui(self) -> None:
        """Construct Dear ImGui interface layout and widgets."""
        dpg.create_context()
        dpg.create_viewport(
            title="3D CAD & Scene Viewer - Creality Ready",
            width=self.window_width,
            height=self.window_height,
            min_width=900,
            min_height=600
        )

        with dpg.window(tag="main_window", label="CAD Workspace", no_title_bar=True):
            with dpg.group(horizontal=True):
                # ---------------- LEFT CONTROL PANEL ----------------
                with dpg.child_window(width=380, height=-1, border=True):
                    dpg.add_text("3D CAD & Scene Viewer", color=(80, 190, 255, 255))
                    dpg.add_separator()

                    # 1. Scene Selection Dropdown
                    dpg.add_text("Select Active Scene:", color=(255, 200, 80, 255))
                    dpg.add_combo(
                        tag="combo_scene_select",
                        items=self.scene_names,
                        default_value=self.active_scene_name,
                        callback=self.on_scene_changed,
                        width=-1
                    )
                    dpg.add_spacer(height=6)
                    dpg.add_separator()

                    # 2. Dynamic Scene Parameters Container
                    with dpg.group(tag="group_scene_controls"):
                        self.active_scene.setup_ui("group_scene_controls", self.on_model_modified)

                    dpg.add_spacer(height=6)
                    dpg.add_separator()

                    # 3. STL File Management
                    dpg.add_text("STL File Management:", color=(220, 220, 220, 255))
                    with dpg.group(horizontal=True):
                        dpg.add_input_text(
                            tag="input_stl_path",
                            default_value=self.default_stl_path,
                            hint="Path to .stl file",
                            width=280
                        )
                        dpg.add_button(
                            label="Browse...",
                            width=75,
                            callback=lambda: dpg.show_item("stl_file_dialog")
                        )
                    with dpg.group(horizontal=True):
                        dpg.add_button(
                            label="Save to STL",
                            width=175,
                            height=28,
                            callback=self.save_stl_callback
                        )
                        dpg.add_button(
                            label="Load from STL",
                            width=175,
                            height=28,
                            callback=self.load_stl_callback
                        )
                    dpg.add_text("", tag="text_stl_status", wrap=360, color=(120, 230, 150, 255))
                    dpg.add_separator()

                    # 4. Camera & Viewport Display Options
                    dpg.add_text("Flying Camera & Display:", color=(220, 220, 220, 255))
                    with dpg.group(horizontal=True):
                        dpg.add_button(
                            label="Reset Camera",
                            width=175,
                            callback=self.reset_camera_callback
                        )
                        dpg.add_combo(
                            items=["Shaded + Wireframe", "Shaded", "Wireframe"],
                            default_value="Shaded + Wireframe",
                            width=175,
                            callback=self.render_mode_callback
                        )

                    with dpg.group(horizontal=True):
                        dpg.add_checkbox(
                            label="Grid",
                            default_value=True,
                            callback=lambda s, v: (setattr(self.renderer, "show_grid", v), self.renderer.mark_dirty(False))
                        )
                        dpg.add_checkbox(
                            label="Axes",
                            default_value=True,
                            callback=lambda s, v: (setattr(self.renderer, "show_axes", v), self.renderer.mark_dirty(False))
                        )
                        dpg.add_checkbox(
                            label="Bounding Box",
                            default_value=True,
                            callback=lambda s, v: (setattr(self.renderer, "show_bbox", v), self.renderer.mark_dirty(False))
                        )
                        dpg.add_checkbox(
                            label="HUD",
                            default_value=True,
                            callback=lambda s, v: (setattr(self.renderer, "show_hud", v), self.renderer.mark_dirty(False))
                        )

                    with dpg.group(horizontal=True):
                        dpg.add_checkbox(
                            label="Invert Mouse X",
                            default_value=True,
                            callback=lambda s, v: setattr(self.renderer, "invert_x", v)
                        )
                        dpg.add_checkbox(
                            label="Invert Mouse Y",
                            default_value=True,
                            callback=lambda s, v: setattr(self.renderer, "invert_y", v)
                        )
                        dpg.add_checkbox(
                            label="Cull Backfaces",
                            default_value=True,
                            callback=lambda s, v: (setattr(self.renderer, "backface_culling", v), self.renderer.mark_dirty(False))
                        )
                    dpg.add_separator()

                    # 5. Model Statistics
                    dpg.add_text("Model Statistics:", color=(100, 200, 255, 255))
                    with dpg.group(horizontal=True):
                        dpg.add_text("Dimensions: ")
                        dpg.add_text("", tag="text_dim", color=(255, 220, 100, 255))
                    with dpg.group(horizontal=True):
                        dpg.add_text("Volume: ")
                        dpg.add_text("", tag="text_vol", color=(180, 255, 180, 255))
                    with dpg.group(horizontal=True):
                        dpg.add_text("Surface Area: ")
                        dpg.add_text("", tag="text_area", color=(180, 255, 180, 255))
                    with dpg.group(horizontal=True):
                        dpg.add_text("Triangles: ")
                        dpg.add_text("", tag="text_tris", color=(220, 220, 220, 255))

                    dpg.add_separator()
                    dpg.add_text("Status:", color=(150, 160, 180, 255))
                    dpg.add_text(self.status_message, tag="text_status", wrap=360, color=(120, 230, 150, 255))

                # ---------------- RIGHT 3D VIEWPORT PANEL ----------------
                with dpg.child_window(
                    tag="viewport_container",
                    width=-1,
                    height=-1,
                    border=True,
                    no_scrollbar=True,
                    no_scroll_with_mouse=True
                ):
                    self.renderer.setup_drawlist("viewport_container")

        # Zero-padding theme for viewport container to ensure flush canvas
        with dpg.theme() as viewport_theme:
            with dpg.theme_component(dpg.mvChildWindow):
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0)
        dpg.bind_item_theme("viewport_container", viewport_theme)

        # Mouse wheel handler for zoom
        with dpg.handler_registry():
            dpg.add_mouse_wheel_handler(callback=lambda s, a: self.renderer.on_mouse_wheel(a))

        # Real-time smooth live window resizing callback
        dpg.set_viewport_resize_callback(self.on_viewport_resize)

        # Native file dialog for STL file selection
        with dpg.file_dialog(
            tag="stl_file_dialog",
            directory_selector=False,
            show=False,
            callback=self._stl_file_selected,
            width=700,
            height=450,
            default_path=str(WORKSPACE_ROOT.resolve())
        ):
            dpg.add_file_extension(".stl", color=(0, 255, 120, 255))
            dpg.add_file_extension(".*")

        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)

        # Initial camera framing
        model = self.active_scene.get_model()
        if model is not None:
            _, _, size = model.bounding_box
            extent = float(max(size)) if not np.all(size == 0) else 50.0
            self.renderer.camera.reset_view(model.centroid, extent=extent)
        self.update_stats_ui()

    def on_viewport_resize(self) -> None:
        """Instant responsive callback triggered continuously as the window border is dragged."""
        if dpg.does_item_exist("viewport_container"):
            rect_size = dpg.get_item_rect_size("viewport_container")
            if rect_size[0] > 50 and rect_size[1] > 50:
                w = int(rect_size[0])
                h = int(rect_size[1])
                self.renderer.resize(w, h)
                model = self.active_scene.get_model()
                if model is not None:
                    self.renderer.update_and_render(model)

    def run(self) -> None:
        """Main application render and event loop."""
        self.setup_ui()
        while dpg.is_dearpygui_running():
            model = self.active_scene.get_model()
            if model is not None:
                self.renderer.update_and_render(model)
            dpg.render_dearpygui_frame()
        dpg.destroy_context()


def main():
    parser = argparse.ArgumentParser(description="3D CAD & Scene Viewer - Creality Ready")
    parser.add_argument("-s", "--scene", type=str, default=None, help="Initial scene to activate (e.g. 'gsp03s', 'test')")
    args = parser.parse_args()

    app = SceneViewerApp(initial_scene=args.scene)
    app.run()


if __name__ == "__main__":
    main()

