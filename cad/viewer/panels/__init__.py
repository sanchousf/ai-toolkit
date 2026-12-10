"""Properties panel container and all modular section panels."""

from __future__ import annotations

from cad.viewer._compat import dpg

from .cad_tools import CadToolsPanelMixin
from .camera_display import CameraDisplayPanelMixin
from .editor_settings import EditorSettingsPanelMixin
from .file_manager import FileManagerPanelMixin
from .header_scene import HeaderScenePanelMixin
from .live_slicing import LiveSlicingPanelMixin
from .printability import PrintabilityPanelMixin
from .remesh import RemeshPanelMixin
from .rigging import RiggingPanelMixin
from .scene_objects import SceneObjectsPanelMixin
from .scratchpad import ScratchpadPanelMixin
from .selected_properties import SelectedPropertiesPanelMixin
from .stats_status import StatsStatusPanelMixin


class PropertiesPanelMixin(
    HeaderScenePanelMixin,
    FileManagerPanelMixin,
    SceneObjectsPanelMixin,
    SelectedPropertiesPanelMixin,
    CadToolsPanelMixin,
    RemeshPanelMixin,
    RiggingPanelMixin,
    CameraDisplayPanelMixin,
    EditorSettingsPanelMixin,
    ScratchpadPanelMixin,
    PrintabilityPanelMixin,
    LiveSlicingPanelMixin,
    StatsStatusPanelMixin,
):
    """Composite mixin assembling the properties panel from its section modules."""

    def _setup_properties_panel(self) -> None:
        """Build the resizable, vertically & horizontally scrollable CAD properties panel."""
        with dpg.child_window(
            tag="properties_panel",
            width=self.properties_panel_width,
            height=-1,
            border=True,
            horizontal_scrollbar=True,
        ):
            self._setup_ui_header_and_scene_selector()
            self._setup_ui_file_manager()
            self._setup_ui_scene_objects()
            self._setup_ui_selected_object_properties()
            self._setup_ui_cad_tools()

            # Dynamic Scene Parameters Container
            with dpg.group(tag="group_scene_controls"):
                self._safe_setup_ui(self.active_scene, "group_scene_controls")
            dpg.add_spacer(height=6)
            dpg.add_separator()

            self._setup_ui_remesh_panel()
            self._setup_ui_rigging_panel()
            self._setup_ui_camera_and_display()
            self._setup_ui_editor_settings()
            self._setup_ui_scratchpad()
            self._setup_ui_printability()
            self._setup_ui_live_slicing()
            self._setup_ui_stats_and_status()


__all__ = [
    "PropertiesPanelMixin",
    "HeaderScenePanelMixin",
    "FileManagerPanelMixin",
    "SceneObjectsPanelMixin",
    "SelectedPropertiesPanelMixin",
    "CadToolsPanelMixin",
    "RemeshPanelMixin",
    "RiggingPanelMixin",
    "CameraDisplayPanelMixin",
    "EditorSettingsPanelMixin",
    "ScratchpadPanelMixin",
    "PrintabilityPanelMixin",
    "LiveSlicingPanelMixin",
    "StatsStatusPanelMixin",
]
