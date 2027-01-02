"""Selected Object Properties inspector, dynamic parameter widgets, and SDF operator pipeline."""

from __future__ import annotations
import inspect
import math
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
import numpy as np
from cad.core.geometry import MeshObject, ObjectGroup
from cad.core.geometry.enums import CavityAlgorithm, CSGOperation, OriginMode
from cad.core.geometry.vector import Axis
from cad.core.sdf import (
    SDFGroup,
    SDFOperation,
    CompositeOp,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    SolidifyOp,
    CavitiesOp,
    PlugOp,
    SmoothUnionOp,
    SmoothIntersectionOp,
    SmoothDifferenceOp,
    BlendOp,
)
from cad.core.primitives import get_system_fonts_map, resolve_font_path, get_available_fonts
from cad.viewer._compat import dpg
from cad.viewer.icons import get_object_icon
from ..base import PanelSection


class SelectedPropertiesPanelMixin(PanelSection):
    """Selected Object Properties inspector, dynamic parameter widgets, and SDF operator pipeline."""
    section_order = 20
    section_headers = {"header_object_properties": True}

    def build_section_ui(self) -> None:
        self._setup_ui_selected_object_properties()

    def _setup_ui_selected_object_properties(self) -> None:
        """Build the Selected Object Properties inspector and dynamic operator panel."""
        with dpg.collapsing_header(label="Selected Object Properties", default_open=True, tag="header_object_properties"):
            with dpg.group(horizontal=True):
                dpg.add_text("Selected:", color=(180, 200, 220, 255))
                dpg.add_text(
                    "(None - Click object in 3D view)",
                    tag="prop_obj_name",
                    color=(140, 150, 170, 255),
                    wrap=self._register_responsive_wrap("prop_obj_name", margin=96),
                )

            with dpg.group(tag="group_selected_details", show=False):
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    dpg.add_text("Type:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_type", color=(255, 200, 80, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Parent:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_parent", color=(200, 200, 200, 255))
                    dpg.add_button(label="Select", tag="btn_select_parent", show=False, callback=self._on_select_parent_clicked)
                with dpg.group(horizontal=True):
                    dpg.add_text("Dimensions:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_dim", color=(120, 255, 180, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Center Pos:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_pos", color=(255, 220, 140, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Bounding Box:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_bbox", color=(180, 220, 255, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Color (RGBA):", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_color", color=(220, 220, 220, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Mesh:", color=(150, 160, 180, 255))
                    dpg.add_text("", tag="prop_obj_tris", color=(200, 200, 200, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Visibility:", color=(150, 160, 180, 255))
                    dpg.add_checkbox(label="Visible", tag="prop_obj_visible", default_value=True, callback=self._on_prop_visible_changed)

                dpg.add_text("User Data / Metadata:", color=(150, 160, 180, 255))
                dpg.add_text(
                    "",
                    tag="prop_obj_userdata",
                    wrap=self._register_responsive_wrap("prop_obj_userdata"),
                    color=(240, 240, 160, 255),
                )

                with dpg.collapsing_header(label="Quick Tweak Zone", tag="group_zone_quick_edit", default_open=True, show=False):
                    dpg.add_slider_float(label="U", tag="prop_slider_u", min_value=0.0, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=0)
                    dpg.add_slider_float(label="V", tag="prop_slider_v", min_value=0.0, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=1)
                    dpg.add_slider_float(label="Width", tag="prop_slider_w", min_value=0.01, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=2)
                    dpg.add_slider_float(label="Height", tag="prop_slider_h", min_value=0.01, max_value=1.0, format="%.3f", callback=self._on_prop_zone_slider_changed, user_data=3)

                with dpg.collapsing_header(label="Properties & Operators", tag="header_dynamic_properties", default_open=True):
                    with dpg.group(tag="group_dynamic_properties"):
                        dpg.add_text("(No object selected)", color=(140, 150, 170, 255))

                dpg.add_spacer(height=4)
                deselect_w = self._register_responsive_width("btn_deselect_object", margin=36)
                dpg.add_button(
                    label="Deselect Object",
                    tag="btn_deselect_object",
                    width=deselect_w,
                    callback=self.deselect_object,
                )

    def on_object_selected(
        self,
        obj: Optional[MeshObject],
        name: str,
        info: Dict[str, Any],
        rebuild_props: bool = True
    ) -> None:
        """Callback triggered when an object is selected or deselected in the 3D viewport."""
        if not dpg.does_item_exist("prop_obj_name"):
            return

        if obj is not None:
            dpg.set_value("prop_obj_name", name)
            dpg.configure_item("prop_obj_name", color=(80, 220, 255, 255))
            if dpg.does_item_exist("group_selected_details"):
                dpg.show_item("group_selected_details")

            if dpg.does_item_exist("prop_obj_type"):
                display_cls = getattr(obj, "_sandbox_orig_class", None) or info.get("class", "MeshObject")
                dpg.set_value("prop_obj_type", display_cls)
            if dpg.does_item_exist("prop_obj_parent"):
                dpg.set_value("prop_obj_parent", info.get("parent", "None"))
            parent_obj = info.get("parent_obj")
            if dpg.does_item_exist("btn_select_parent"):
                if parent_obj is not None:
                    p_name = info.get("parent", "Parent")
                    dpg.configure_item("btn_select_parent", show=True, label=f"Select {p_name}", user_data=parent_obj)
                else:
                    dpg.hide_item("btn_select_parent")
            if dpg.does_item_exist("prop_obj_dim"):
                size = info.get("size", [0.0, 0.0, 0.0])
                dpg.set_value("prop_obj_dim", f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm")
            if dpg.does_item_exist("prop_obj_pos"):
                pos = info.get("position", [0.0, 0.0, 0.0])
                dpg.set_value("prop_obj_pos", f"[{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm")
            if dpg.does_item_exist("prop_obj_bbox"):
                min_p = info.get("min_xyz", [0.0, 0.0, 0.0])
                max_p = info.get("max_xyz", [0.0, 0.0, 0.0])
                dpg.set_value("prop_obj_bbox", f"[{min_p[0]:.1f}, {min_p[1]:.1f}, {min_p[2]:.1f}] to [{max_p[0]:.1f}, {max_p[1]:.1f}, {max_p[2]:.1f}]")
            if dpg.does_item_exist("prop_obj_color"):
                dpg.set_value("prop_obj_color", str(info.get("color", "")))
            if dpg.does_item_exist("prop_obj_tris"):
                dpg.set_value("prop_obj_tris", f"{info.get('face_count', 0)} faces ({info.get('vertex_count', 0)} verts)")
            if dpg.does_item_exist("prop_obj_visible"):
                dpg.set_value("prop_obj_visible", bool(getattr(obj, "visible", True)))
            if dpg.does_item_exist("prop_obj_userdata"):
                ud = info.get("user_data", None)
                if isinstance(ud, dict):
                    ud_str = ", ".join(f"{k}: {v}" for k, v in ud.items())
                elif ud is not None:
                    ud_str = str(ud)
                else:
                    ud_str = "(None)"
                dpg.set_value("prop_obj_userdata", ud_str)

            if hasattr(self.active_scene, "on_object_selected"):
                try:
                    self.active_scene.on_object_selected(obj, name, info)
                except Exception as e:
                    print(f"[WARN] Error in active_scene.on_object_selected: {e}")

            # Check if this object is a floor zone in active scene for direct tweaking
            if hasattr(self.active_scene, "floor_zones") and name in self.active_scene.floor_zones:
                if dpg.does_item_exist("group_zone_quick_edit"):
                    dpg.show_item("group_zone_quick_edit")
                    props = self.active_scene.floor_zones[name]
                    if dpg.does_item_exist("prop_slider_u"):
                        dpg.set_value("prop_slider_u", props[0])
                    if dpg.does_item_exist("prop_slider_v"):
                        dpg.set_value("prop_slider_v", props[1])
                    if dpg.does_item_exist("prop_slider_w"):
                        dpg.set_value("prop_slider_w", props[2])
                    if dpg.does_item_exist("prop_slider_h"):
                        dpg.set_value("prop_slider_h", props[3])
            else:
                if dpg.does_item_exist("group_zone_quick_edit"):
                    dpg.hide_item("group_zone_quick_edit")

            # Build dynamic editable properties UI only when required
            if rebuild_props:
                if dpg.does_item_exist("header_dynamic_properties"):
                    try:
                        dpg.set_value("header_dynamic_properties", True)
                    except Exception:
                        pass
                self._build_dynamic_properties_ui(obj)
                self._sync_scene_tree_selection(obj)

            self.status_message = f"Selected: {name}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
            self._update_rig_status_label(obj)
            if getattr(self, "bridge", None) is not None:
                self.bridge.update_selection(obj, name, info)
        else:
            dpg.set_value("prop_obj_name", "(None - Click object in 3D view)")
            dpg.configure_item("prop_obj_name", color=(140, 150, 170, 255))
            if dpg.does_item_exist("group_selected_details"):
                dpg.hide_item("group_selected_details")
            if dpg.does_item_exist("group_zone_quick_edit"):
                dpg.hide_item("group_zone_quick_edit")
            if dpg.does_item_exist("btn_select_parent"):
                dpg.hide_item("btn_select_parent")
            self._build_dynamic_properties_ui(None)
            self._sync_scene_tree_selection(None)
            self._update_rig_status_label(None)
            if getattr(self, "bridge", None) is not None:
                self.bridge.update_selection(None, "", {})

        # Refresh live slicing bounds and plane for the new target (selected object or whole scene)
        axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        half_size = self._get_slice_half_size(axis_val)
        if dpg.does_item_exist("slider_slice_pos"):
            dpg.configure_item("slider_slice_pos", min_value=-half_size, max_value=half_size)
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)
            if hasattr(self, "renderer"):
                self.renderer.mark_dirty()

    def deselect_object(self, sender: Optional[Any] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Deselect the currently selected object."""
        self.renderer.deselect()
        self._sync_scene_tree_selection(None)
        if getattr(self, "bridge", None) is not None:
            self.bridge.update_selection(None, "", {})
        if dpg.does_item_exist("btn_select_parent"):
            dpg.hide_item("btn_select_parent")

        axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        half_size = self._get_slice_half_size(axis_val)
        if dpg.does_item_exist("slider_slice_pos"):
            dpg.configure_item("slider_slice_pos", min_value=-half_size, max_value=half_size)
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)
            if hasattr(self, "renderer"):
                self.renderer.mark_dirty()

    def _on_select_parent_clicked(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Select the parent group of the currently selected object."""
        if user_data is not None and hasattr(self.renderer, "select_by_object"):
            self.renderer.select_by_object(user_data)

    def _select_object_from_ui(self, target_obj: Any) -> None:
        """Select an object directly from a UI button click."""
        if target_obj is not None and hasattr(self.renderer, "select_by_object"):
            self.renderer.select_by_object(target_obj)

    def _on_prop_visible_changed(self, sender: Any, app_data: bool, user_data: Any = None) -> None:
        """Checkbox callback from Selected Object Property Panel."""
        obj = self.renderer.selected_object
        if obj is None:
            return
        self._toggle_object_visibility(obj, bool(app_data))

    def _on_decimate_selected_mesh_clicked(self, *args) -> None:
        """Decimate polygon count of selected object or active model using MeshSimplifier."""
        target = getattr(self.renderer, "selected_object", None) or (self.active_scene.get_model() if self.active_scene else None)
        if target is None:
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", "⚠ Select a mesh to decimate")
            return

        from cad.core.modeling import MeshSimplifier
        from cad.core.geometry import SimplifierBackend, DecimateMethod

        raw_val = (
            dpg.get_value("slider_remesh_reduction")
            if dpg.does_item_exist("slider_remesh_reduction")
            else 50.0
        )
        raw_reduction = 50.0 if raw_val is None else float(raw_val)
        reduction = max(0.0, min(0.999, raw_reduction / 100.0))
        if reduction <= 0.0:
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", "0.0% reduction — mesh unchanged")
            return
        method_str = dpg.get_value("combo_remesh_method") if dpg.does_item_exist("combo_remesh_method") else "Decimate Pro"
        method = DecimateMethod.DECIMATE_PRO if "Pro" in method_str else DecimateMethod.QUADRIC

        try:
            simplifier = MeshSimplifier(
                backend=SimplifierBackend.PYVISTA,
                method=method,
                target_reduction=reduction,
            )
            old_faces = getattr(target, "face_count", 0)
            simplified = simplifier.simplify(target)
            if hasattr(target, "_vertices") and hasattr(simplified, "get_vertices"):
                target._vertices = simplified.get_vertices()
                target._faces = simplified.get_faces()
                target.invalidate_cache()
            new_faces = getattr(target, "face_count", 0)
            if hasattr(self.renderer, "mark_dirty"):
                self.renderer.mark_dirty(reload_geometry=True)
            self.on_model_modified()
            model = self.get_model_safe()
            self.rebuild_scene_objects_tree(model)
            self.update_stats_ui()
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", f"✔ Decimated: {old_faces:,} → {new_faces:,} triangles (-{reduction*100:.0f}%)")
        except Exception as e:
            if dpg.does_item_exist("text_remesh_status"):
                dpg.set_value("text_remesh_status", f"❌ Decimation failed: {e}")

    @staticmethod
    def _is_composite_op(op: Any) -> bool:
        return op is not None and (hasattr(op, "operations") or "Composite" in op.__class__.__name__ or "Pipeline" in op.__class__.__name__ or "Chain" in op.__class__.__name__)

    @staticmethod
    def _get_op_stages(op: Any) -> List[Any]:
        if op is None:
            return []
        if SelectedPropertiesPanelMixin._is_composite_op(op) and hasattr(op, "operations"):
            return list(op.operations)
        return [op]

    def _clean_prop_label(self, name: str) -> str:
        """Format property identifier into a clean UI label."""
        return name.replace("_", " ").strip().title()

    def _update_selected_info_labels(self, obj: MeshObject) -> None:
        """Refresh read-only summary labels for the currently selected object."""
        if obj is None:
            return
        from cad.core.geometry.bone import Bone
        if isinstance(obj, Bone) or hasattr(obj, "get_gizmo_mesh"):
            min_p, max_p, size_p = obj.bounding_box
            pos = getattr(obj, "head_world_position", getattr(obj, "world_position", obj.position))
        else:
            self.renderer.refresh_selected_object_transform()
            verts = obj.get_vertices(self.renderer.selected_object_transform)
            if len(verts) > 0:
                min_p = np.min(verts, axis=0)
                max_p = np.max(verts, axis=0)
                size_p = max_p - min_p
            else:
                min_p = np.zeros(3, dtype=np.float32)
                max_p = np.zeros(3, dtype=np.float32)
                size_p = np.zeros(3, dtype=np.float32)
            pos = getattr(obj, "world_position", obj.position)

        if dpg.does_item_exist("prop_obj_dim"):
            dpg.set_value("prop_obj_dim", f"{size_p[0]:.1f} x {size_p[1]:.1f} x {size_p[2]:.1f} mm")
        if dpg.does_item_exist("prop_obj_pos"):
            dpg.set_value("prop_obj_pos", f"[{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm")
        if dpg.does_item_exist("prop_obj_bbox"):
            dpg.set_value("prop_obj_bbox", f"[{min_p[0]:.1f}, {min_p[1]:.1f}, {min_p[2]:.1f}] to [{max_p[0]:.1f}, {max_p[1]:.1f}, {max_p[2]:.1f}]")
        if dpg.does_item_exist("prop_obj_color"):
            dpg.set_value("prop_obj_color", str(getattr(obj, "color", "")))
        if dpg.does_item_exist("prop_obj_tris"):
            dpg.set_value("prop_obj_tris", f"{getattr(obj, 'face_count', 0)} faces ({getattr(obj, 'vertex_count', 0)} verts)")
        if dpg.does_item_exist("prop_obj_visible"):
            dpg.set_value("prop_obj_visible", bool(getattr(obj, "visible", True)))

    def _build_dynamic_properties_ui(self, obj: Optional[MeshObject]) -> None:
        """Dynamically inspect and construct editable widgets for all properties of the selected object."""
        if not dpg.does_item_exist("group_dynamic_properties"):
            return

        dpg.delete_item("group_dynamic_properties", children_only=True)

        if obj is None:
            dpg.add_text("(No object selected)", color=(140, 150, 170, 255), parent="group_dynamic_properties")
            return

        # 1. Transform & Spatial Identity
        dpg.add_text("Transform & Identity:", color=(100, 200, 255, 255), parent="group_dynamic_properties")
        dpg.add_input_text(label="Name", default_value=str(obj.name), width=180, on_enter=True, callback=self._on_dynamic_prop_changed, user_data=("name", str), parent="group_dynamic_properties")
        dpg.add_color_edit(default_value=list(obj.color), label="Color", alpha_bar=True, callback=self._on_dynamic_prop_changed, user_data=("color", "color"), parent="group_dynamic_properties")
        dpg.add_drag_floatx(label="Position [X,Y,Z]", default_value=list(obj.position), size=3, speed=0.5, format="%.2f", min_value=-100000.0, max_value=100000.0, callback=self._on_dynamic_prop_changed, user_data=("position", "float3"), parent="group_dynamic_properties")
        dpg.add_drag_floatx(label="Rotation [R,P,Y]", default_value=list(obj.euler_angles), size=3, speed=1.0, format="%.1f°", min_value=-360.0, max_value=360.0, callback=self._on_dynamic_prop_changed, user_data=("euler_angles", "float3"), parent="group_dynamic_properties")
        dpg.add_drag_floatx(label="Scale [X,Y,Z]", default_value=list(obj.scale), size=3, speed=0.05, format="%.3f", min_value=0.001, max_value=1000.0, callback=self._on_dynamic_prop_changed, user_data=("scale", "float3"), parent="group_dynamic_properties")

        if getattr(obj, "_parent", None) is not None:
            wpos = getattr(obj, "world_position", None)
            if wpos is not None:
                dpg.add_text(f"World Pos: [{wpos[0]:.2f}, {wpos[1]:.2f}, {wpos[2]:.2f}] mm", color=(160, 200, 240, 255), parent="group_dynamic_properties")

        # Original Sandbox Properties (for evaluated SDFGroup / primitive objects across OS sandbox IPC)
        orig_props = getattr(obj, "_sandbox_orig_props", None)
        if isinstance(orig_props, dict) and orig_props:
            orig_cls = getattr(obj, "_sandbox_orig_class", None) or obj.__class__.__name__
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text(f"{orig_cls} Properties:", color=(120, 220, 160, 255), parent="group_dynamic_properties")
            for pk, pv in orig_props.items():
                if pk == "operands" and isinstance(pv, list):
                    preview = ", ".join(str(x) for x in pv[:8])
                    if len(pv) > 8:
                        preview += f", ... (+{len(pv) - 8} more)"
                    val_str = preview or "(none)"
                elif isinstance(pv, float):
                    val_str = f"{pv:.3f}"
                else:
                    val_str = str(pv)
                dpg.add_text(
                    f"  {pk}: {val_str}",
                    color=(200, 230, 255, 255),
                    wrap=280,
                    parent="group_dynamic_properties",
                )

        # Bone & Skeleton Inspector
        from cad.core.geometry.bone import Bone
        if isinstance(obj, Bone):
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("Bone Hierarchy & Dimensions:", color=(120, 220, 160, 255), parent="group_dynamic_properties")
            dpg.add_text(f"Length: {obj.length:.2f} mm | Radius: {obj.radius:.2f} mm", color=(200, 230, 255, 255), parent="group_dynamic_properties")
            head_p = obj.world_head
            tail_p = obj.world_tail
            dpg.add_text(f"Head: [{head_p[0]:.1f}, {head_p[1]:.1f}, {head_p[2]:.1f}]", color=(170, 210, 230, 255), parent="group_dynamic_properties")
            dpg.add_text(f"Tail: [{tail_p[0]:.1f}, {tail_p[1]:.1f}, {tail_p[2]:.1f}]", color=(170, 210, 230, 255), parent="group_dynamic_properties")
            child_bone_names = [cb.name for cb in obj.child_bones]
            dpg.add_text(f"Child Bones: {', '.join(child_bone_names) if child_bone_names else '(leaf)'}", color=(180, 180, 200, 255), parent="group_dynamic_properties")
            with dpg.group(horizontal=True, parent="group_dynamic_properties"):
                dpg.add_button(label="Rotate (E)", width=82, callback=lambda: self.renderer.set_tool_mode("rotate"))
                dpg.add_button(label="Move (W)", width=82, callback=lambda: self.renderer.set_tool_mode("translate"))
                def _reset_bone_pose(bone_ref=obj):
                    before_tf = bone_ref.transform.copy()
                    bone_ref.reset_pose(recursive=False)
                    after_tf = bone_ref.transform.copy()
                    if after_tf != before_tf and hasattr(self, "undo_manager") and self.undo_manager is not None:
                        self.undo_manager.record(
                            f"Reset Bone {bone_ref.name}",
                            lambda b=bone_ref, tf=before_tf: self.renderer._restore_object_transform(b, tf),
                            lambda b=bone_ref, tf=after_tf: self.renderer._restore_object_transform(b, tf),
                        )
                    self.renderer.update_selected_object_info(rebuild_props=True)
                    self.renderer.mark_dirty(reload_geometry=True)
                def _reset_skel_pose(bone_ref=obj):
                    all_bones = list(bone_ref.root_bone.skeleton_bones)
                    before_tfs = [(b, b.transform.copy()) for b in all_bones]
                    bone_ref.root_bone.reset_pose(recursive=True)
                    after_tfs = [(b, b.transform.copy()) for b in all_bones]
                    if any(a != b for (_, b), (_, a) in zip(before_tfs, after_tfs)) and hasattr(self, "undo_manager") and self.undo_manager is not None:
                        def _apply_rig_tfs(pairs):
                            for bn, tf in pairs:
                                bn.transform = tf.copy()
                                bn.invalidate_transform_cache()
                            self.renderer.update_selected_object_info(rebuild_props=True)
                            self.renderer.mark_dirty(reload_geometry=True)
                        self.undo_manager.record(
                            f"Reset Rig {bone_ref.root_bone.name}",
                            lambda p=before_tfs: _apply_rig_tfs(p),
                            lambda p=after_tfs: _apply_rig_tfs(p),
                        )
                    self.renderer.update_selected_object_info(rebuild_props=True)
                    self.renderer.mark_dirty(reload_geometry=True)
                dpg.add_button(label="Reset Bone", width=82, callback=_reset_bone_pose)
                dpg.add_button(label="Reset Rig", width=82, callback=_reset_skel_pose)

            # Rig Edit Mode & Bilateral Mirroring controls
            with dpg.group(horizontal=True, parent="group_dynamic_properties"):
                def _on_mirror_bone(bone_ref=obj):
                    res = self.renderer.mirror_bone(bone_ref, recursive=False)
                    self.status_message = f"Mirrored {bone_ref.name} -> {res[0].name}" if res else f"No opposite L/R bone found for {bone_ref.name}."
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                def _on_mirror_limb(bone_ref=obj):
                    res = self.renderer.mirror_bone(bone_ref, recursive=True)
                    self.status_message = f"Mirrored {len(res)} bones from {bone_ref.name} branch." if res else f"No opposite L/R bones found under {bone_ref.name}."
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                def _on_rebind_reweight(bone_ref=obj):
                    cnt = bone_ref.rebind_skinned_targets(recompute_weights=True)
                    self.renderer.mark_dirty(reload_geometry=True)
                    self.status_message = f"Rebound & recomputed weights on {cnt} skinned mesh(es)."
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                dpg.add_button(label="Mirror Bone L<>R", width=124, callback=_on_mirror_bone)
                dpg.add_button(label="Mirror Branch L<>R", width=124, callback=_on_mirror_limb)
                dpg.add_button(label="Rebind", width=88, callback=_on_rebind_reweight)

        # Skin Binding & Weight Visualization Inspector
        if getattr(obj, "skin_binding", None) is not None:
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("Skin Binding & Weights:", color=(255, 180, 80, 255), parent="group_dynamic_properties")
            sb = obj.skin_binding
            dpg.add_text(f"Bones Influencing: {sb.num_bones} | Vertices: {sb.num_vertices}", color=(220, 220, 220, 255), parent="group_dynamic_properties")
            def _toggle_weights(s, v):
                obj.show_weights = bool(v)
                if hasattr(self, "on_model_modified"):
                    self.on_model_modified()
            dpg.add_checkbox(label="Show Weight Heatmap", default_value=bool(getattr(obj, "show_weights", False)), callback=_toggle_weights, parent="group_dynamic_properties")

        # 2. SDF Container Properties & Operator Pipeline
        if hasattr(obj, "_op") or hasattr(obj, "operation"):
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("SDF Container Settings:", color=(120, 220, 255, 255), parent="group_dynamic_properties")

            # Mesh resolution
            curr_res = getattr(obj, "mesh_resolution", getattr(obj, "_mesh_resolution", 32))
            res_val = int(curr_res if isinstance(curr_res, (int, np.integer)) else curr_res[0])
            dpg.add_drag_int(
                label="Resolution",
                default_value=res_val,
                speed=2,
                min_value=8,
                max_value=512,
                callback=self._on_dynamic_prop_changed,
                user_data=("mesh_resolution", int),
                parent="group_dynamic_properties"
            )

            # Origin mode
            orig_m = getattr(obj, "origin_mode", getattr(obj, "_origin_mode", "center"))
            orig_str = str(orig_m.value if hasattr(orig_m, "value") else orig_m).lower()
            if orig_str not in ("center", "ground"):
                orig_str = "center"
            dpg.add_combo(
                items=["center", "ground"],
                default_value=orig_str,
                label="Origin Mode",
                callback=self._on_dynamic_prop_changed,
                user_data=("origin_mode", "origin_mode"),
                parent="group_dynamic_properties"
            )

            # Simplify
            simp_val = bool(getattr(obj, "simplify_enabled", True))
            dpg.add_checkbox(
                label="Simplify Mesh",
                default_value=simp_val,
                callback=self._on_dynamic_prop_changed,
                user_data=("simplify_enabled", bool),
                parent="group_dynamic_properties"
            )

            # Operators Pipeline
            curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
            stages = self._get_op_stages(curr_op)

            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text(f"SDF Operators Pipeline ({len(stages)} stage{'s' if len(stages) != 1 else ''}):", color=(255, 190, 80, 255), parent="group_dynamic_properties")

            type_options = ["Union", "Intersection", "Difference", "Solidify", "Cavities/Plug", "Smooth Union", "Smooth Intersection", "Smooth Difference", "Blend"]

            for stage_idx, stage_op in enumerate(stages):
                stage_cls = stage_op.__class__.__name__
                stage_name = getattr(stage_op, "name", stage_cls)

                with dpg.collapsing_header(
                    label=f"[{stage_idx + 1}] {stage_name} ({stage_cls})",
                    default_open=True,
                    parent="group_dynamic_properties"
                ):
                    # Determine current type
                    if "Solidify" in stage_cls:
                        cur_type = "Solidify"
                    elif "Cavities" in stage_cls or "Plug" in stage_cls:
                        cur_type = "Cavities/Plug"
                    elif "SmoothUnion" in stage_cls:
                        cur_type = "Smooth Union"
                    elif "SmoothIntersection" in stage_cls:
                        cur_type = "Smooth Intersection"
                    elif "SmoothDifference" in stage_cls:
                        cur_type = "Smooth Difference"
                    elif "Blend" in stage_cls:
                        cur_type = "Blend"
                    elif "Intersection" in stage_cls:
                        cur_type = "Intersection"
                    elif "Difference" in stage_cls:
                        cur_type = "Difference"
                    else:
                        cur_type = "Union"

                    dpg.add_combo(
                        items=type_options,
                        default_value=cur_type,
                        label="Operator",
                        callback=self._on_operator_type_changed,
                        user_data=(obj, stage_idx),
                    )

                    # Properties for SolidifyOp / CavitiesOp
                    if cur_type in ("Solidify", "Cavities/Plug"):
                        # Algorithm
                        algo_val = getattr(stage_op, "algorithm", "manifold")
                        algo_str = algo_val.value if hasattr(algo_val, "value") else str(algo_val)
                        if algo_str not in ("manifold", "linear_slice", "step_slice"):
                            algo_str = "manifold"
                        dpg.add_combo(
                            items=["manifold", "linear_slice", "step_slice"],
                            default_value=algo_str,
                            label="Algorithm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "algorithm", "algo"),
                        )

                        # Max Z / Coord
                        max_z = getattr(stage_op, "max_coord", getattr(stage_op, "max_z", float("inf")))
                        mz_disp = float(max_z) if math.isfinite(max_z) else 16.0
                        dpg.add_drag_float(
                            label="Max Z (Ceiling)",
                            default_value=mz_disp,
                            speed=0.2,
                            min_value=-500.0,
                            max_value=500.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "max_coord", float),
                        )

                        # Min Z / Coord
                        min_z = getattr(stage_op, "min_coord", getattr(stage_op, "min_z", float("-inf")))
                        mnz_disp = float(min_z) if math.isfinite(min_z) else -10.0
                        dpg.add_drag_float(
                            label="Min Z (Floor)",
                            default_value=mnz_disp,
                            speed=0.2,
                            min_value=-500.0,
                            max_value=500.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "min_coord", float),
                        )

                        # Slice step
                        s_step = float(getattr(stage_op, "step", 0.4))
                        dpg.add_drag_float(
                            label="Slice Step",
                            default_value=s_step,
                            speed=0.05,
                            min_value=0.05,
                            max_value=10.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "step", float),
                        )

                        # Min volume
                        s_vol = float(getattr(stage_op, "min_volume", 500.0))
                        dpg.add_drag_float(
                            label="Min Volume",
                            default_value=s_vol,
                            speed=10.0,
                            min_value=1.0,
                            max_value=100000.0,
                            format="%.1f mm³",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "min_volume", float),
                        )

                        # Auto Cap
                        s_cap = bool(getattr(stage_op, "auto_cap", False))
                        dpg.add_checkbox(
                            label="Auto Cap",
                            default_value=s_cap,
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "auto_cap", bool),
                        )

                        # Axis
                        s_axis = str(getattr(stage_op, "axis", "Z"))
                        axis_choice = "Z" if "Z" in s_axis or "[0. 0. 1.]" in s_axis else ("Y" if "Y" in s_axis else "X")
                        dpg.add_combo(
                            items=["Z", "Y", "X"],
                            default_value=axis_choice,
                            label="Axis",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "axis", "axis"),
                        )

                    elif cur_type in ("Smooth Union", "Smooth Intersection", "Smooth Difference"):
                        k_val = float(getattr(stage_op, "k", 2.0))
                        dpg.add_drag_float(
                            label="Blend Radius (k)",
                            default_value=k_val,
                            speed=0.1,
                            min_value=0.0,
                            max_value=100.0,
                            format="%.2f mm",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "k", float),
                        )

                    elif cur_type == "Blend":
                        f_val = float(getattr(stage_op, "factor", 0.5))
                        dpg.add_slider_float(
                            label="Factor",
                            default_value=f_val,
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                            callback=self._on_operator_prop_changed,
                            user_data=(obj, stage_idx, "factor", float),
                        )

                    # Stage controls: Up, Down, Remove
                    with dpg.group(horizontal=True):
                        if stage_idx > 0:
                            dpg.add_button(
                                label="↑ Up",
                                callback=self._on_operator_move_stage,
                                user_data=(obj, stage_idx, -1),
                            )
                        if stage_idx < len(stages) - 1:
                            dpg.add_button(
                                label="↓ Down",
                                callback=self._on_operator_move_stage,
                                user_data=(obj, stage_idx, 1),
                            )
                        if len(stages) > 1:
                            dpg.add_button(
                                label="✕ Remove",
                                callback=self._on_operator_remove_stage,
                                user_data=(obj, stage_idx),
                            )

            # Add stage button & combo
            with dpg.group(horizontal=True, parent="group_dynamic_properties"):
                dpg.add_combo(
                    items=["Union", "Intersection", "Difference", "Solidify", "Cavities/Plug", "Smooth Union"],
                    default_value="Solidify",
                    tag="combo_new_stage_type",
                    width=130,
                )
                dpg.add_button(
                    label="+ Add Stage",
                    callback=self._on_add_operator_stage,
                    user_data=obj,
                )

        # 3. Group Container / Children Navigation
        if hasattr(obj, "children") and len(obj.children) > 0:
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text(f"Child Objects ({len(obj.children)}):", color=(180, 220, 255, 255), parent="group_dynamic_properties")
            for child in obj.children:
                if child is None:
                    continue
                c_name = getattr(child, "name", str(child))
                dpg.add_button(
                    label=f"Select: {c_name}",
                    user_data=child,
                    callback=lambda s, a, u: self._select_object_from_ui(u),
                    parent="group_dynamic_properties"
                )
            if not hasattr(obj, "construct_mesh") and not hasattr(obj, "update_parameters"):
                # Pure container without own mesh parameters
                return

        # 4. Object-Specific Parameters Discovery
        blacklist = {
            "vertices", "faces", "normals", "vertex_normals", "face_colors",
            "transform_matrix", "inverse_transform_matrix", "quaternion",
            "rotation_quaternion", "rotation", "rotation_euler", "euler_angles",
            "position", "scale", "name", "color", "parent", "_parent",
            "children", "user_data", "_user_data", "bounding_box", "centroid",
            "surface_area", "volume", "face_count", "vertex_count",
            "effective_resolution", "segment_count", "total_length",
            "local_points", "_local_points", "points", "_raw_points",
            "mesh_cached", "_mesh_cached", "is_dirty", "normals_valid",
            "drawlist_tag", "_origin_x_mm", "_origin_y_mm", "_pad_px",
            "_mm_per_px", "_sdf_2d_grid", "_effective_resolution",
            "_segments", "_segment_starts", "_segment_ends", "_segment_vecs",
            "_segment_lens_sq", "_offset",
            "_op", "op", "operation", "operations", "_cavities_op",
            "simplify_enabled", "_origin_mode", "origin_mode",
            "_mesh_resolution", "mesh_resolution", "_init_done",
            "simplifier", "_z_ground_offset",
        }

        props: Dict[str, Any] = {}
        cls = type(obj)

        if hasattr(obj, "update_parameters"):
            try:
                sig = inspect.signature(obj.update_parameters)
                for p_name in sig.parameters.keys():
                    if p_name in ("self", "args", "kwargs") or p_name in blacklist:
                        continue
                    val = getattr(obj, p_name, getattr(obj, f"_{p_name}", None))
                    if val is not None:
                        props[p_name] = val
            except Exception:
                pass

        for name, member in inspect.getmembers(cls):
            if name in props or name in blacklist or name.startswith("_"):
                continue
            if isinstance(member, property) and member.fset is not None:
                try:
                    val = getattr(obj, name, None)
                    if val is not None and not callable(val):
                        props[name] = val
                except Exception:
                    pass

        for name, val in vars(obj).items():
            clean_name = name.lstrip("_")
            if clean_name in props or name in props or clean_name in blacklist or name in blacklist:
                continue
            if callable(val) or name.startswith("_cached"):
                continue
            if not name.startswith("_"):
                props[name] = val
            elif not hasattr(cls, clean_name):
                props[clean_name] = val

        if "resolution" in props and "mesh_resolution" in props:
            del props["resolution"]
        if "simplify" in props and "simplify_enabled" in props:
            del props["simplify"]

        if props:
            dpg.add_separator(parent="group_dynamic_properties")
            dpg.add_text("Object Parameters:", color=(255, 200, 100, 255), parent="group_dynamic_properties")

            for p_name, val in props.items():
                lbl = self._clean_prop_label(p_name)
                if isinstance(val, Enum):
                    enum_cls = type(val)
                    enum_items = [str(m.value) for m in enum_cls]
                    curr_str = str(val.value)
                    dpg.add_combo(items=enum_items, default_value=curr_str, label=lbl, callback=self._on_dynamic_prop_changed, user_data=(p_name, ("enum", enum_cls)), parent="group_dynamic_properties")
                elif p_name == "origin_mode":
                    curr_str = str(val.value if hasattr(val, "value") else val).lower()
                    dpg.add_combo(items=["ground", "center"], default_value=curr_str, label=lbl, callback=self._on_dynamic_prop_changed, user_data=(p_name, "origin_mode"), parent="group_dynamic_properties")
                elif p_name == "mesh_mode":
                    dpg.add_combo(items=["sdf", "sweep"], default_value=str(val).lower(), label=lbl, callback=self._on_dynamic_prop_changed, user_data=(p_name, "mesh_mode"), parent="group_dynamic_properties")
                elif p_name == "font_name":
                    fonts = get_available_fonts()
                    dpg.add_combo(items=fonts, default_value=str(val) if val else "Arial", label=lbl, width=180, callback=self._on_dynamic_prop_changed, user_data=(p_name, "font_name"), parent="group_dynamic_properties")
                elif isinstance(val, bool):
                    dpg.add_checkbox(label=lbl, default_value=bool(val), callback=self._on_dynamic_prop_changed, user_data=(p_name, bool), parent="group_dynamic_properties")
                elif isinstance(val, (int, np.integer)):
                    min_v = 3 if any(s in p_name for s in ("segment", "ring", "sector")) else 0
                    dpg.add_drag_int(label=lbl, default_value=int(val), speed=1, min_value=min_v, max_value=2000, callback=self._on_dynamic_prop_changed, user_data=(p_name, int), parent="group_dynamic_properties")
                elif isinstance(val, (float, np.floating)):
                    speed = 0.5 if abs(float(val)) >= 10.0 else 0.1
                    min_v = 0.0 if "bevel" in p_name else (0.01 if any(s in p_name for s in ("radius", "thick", "len", "wid", "hei", "size", "depth")) else -10000.0)
                    dpg.add_drag_float(label=lbl, default_value=float(val), speed=speed, min_value=min_v, max_value=10000.0, format="%.2f", callback=self._on_dynamic_prop_changed, user_data=(p_name, float), parent="group_dynamic_properties")
                elif isinstance(val, str):
                    dpg.add_input_text(label=lbl, default_value=str(val), width=180, callback=self._on_dynamic_prop_changed, user_data=(p_name, str), parent="group_dynamic_properties")
                elif isinstance(val, (list, tuple, np.ndarray)) and len(val) == 3:
                    if all(isinstance(x, (int, np.integer)) for x in val):
                        dpg.add_drag_intx(label=lbl, default_value=[int(x) for x in val], size=3, speed=1, min_value=1, max_value=1024, callback=self._on_dynamic_prop_changed, user_data=(p_name, "int3"), parent="group_dynamic_properties")
                    elif all(isinstance(x, (float, int, np.number)) for x in val):
                        dpg.add_drag_floatx(label=lbl, default_value=[float(x) for x in val], size=3, speed=0.1, format="%.2f", callback=self._on_dynamic_prop_changed, user_data=(p_name, "float3"), parent="group_dynamic_properties")

    def _on_dynamic_prop_changed(self, sender: Any, app_data: Any, user_data: Tuple[str, Any]) -> None:
        """Callback when an editable property widget in the Properties section is changed."""
        obj = self.renderer.selected_object
        if obj is None:
            return

        prop_name, prop_type = user_data

        # Convert app_data to target type
        try:
            if prop_type is bool:
                val = bool(app_data)
            elif prop_type is int:
                val = int(app_data)
            elif prop_type is float:
                val = float(app_data)
            elif isinstance(prop_type, tuple) and len(prop_type) == 2 and prop_type[0] == "enum":
                enum_cls = prop_type[1]
                if hasattr(enum_cls, "from_value"):
                    val = enum_cls.from_value(app_data)
                else:
                    try:
                        val = enum_cls(app_data)
                    except ValueError:
                        target_s = str(app_data).strip().lower()
                        matched = next(
                            (m for m in enum_cls if str(m.value).lower() == target_s or m.name.lower() == target_s),
                            None,
                        )
                        val = matched if matched is not None else app_data
            elif prop_type is str or prop_type in ("origin_mode", "mesh_mode", "font_name"):
                val = str(app_data)
            elif prop_type == "float3":
                arr_slice = app_data[:3] if hasattr(app_data, "__getitem__") else app_data
                val = np.array([float(x) for x in arr_slice], dtype=np.float32)
            elif prop_type == "int3":
                arr_slice = app_data[:3] if hasattr(app_data, "__getitem__") else app_data
                val = tuple(int(x) for x in arr_slice)
            elif prop_type == "color":
                if all(isinstance(c, (int, np.integer)) or (isinstance(c, float) and c > 1.0) for c in app_data):
                    val = tuple(int(max(0, min(255, round(c)))) for c in app_data[:4])
                else:
                    val = tuple(int(max(0, min(255, round(c * 255)))) for c in app_data[:4])
                if len(val) == 3:
                    val = (*val, 255)
            else:
                val = app_data
        except Exception:
            return

        # Special handling for spatial transform and identity properties
        if prop_name == "name":
            old_name = str(obj.name)
            new_name = str(val)
            def _apply_name(target_obj, target_name):
                target_obj.name = target_name
                if getattr(self.renderer, "selected_object", None) is target_obj:
                    self.renderer.selected_object_name = target_name
                    if dpg.does_item_exist("prop_obj_name"):
                        dpg.set_value("prop_obj_name", target_name)
                self.status_message = f"Selected: {target_name}"
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            _apply_name(obj, new_name)
            if old_name != new_name and hasattr(self, "undo_manager") and self.undo_manager is not None:
                self.undo_manager.record(
                    f"Rename {old_name}",
                    lambda o=obj, v=old_name: _apply_name(o, v),
                    lambda o=obj, v=new_name: _apply_name(o, v),
                )
            return

        if prop_type == "csg_op":
            if hasattr(obj, "set_operation"):
                old_op = getattr(obj, "operation", getattr(obj, "_op", None))
                def _apply_csg(target_obj, target_op):
                    target_obj.set_operation(target_op)
                    if hasattr(target_obj, "construct_mesh"):
                        target_obj.construct_mesh()
                    if hasattr(self.renderer, "refresh_selected_object_transform"):
                        self.renderer.refresh_selected_object_transform()
                    self.on_model_modified()
                    self._update_selected_info_labels(target_obj)
                _apply_csg(obj, str(val))
                new_op = getattr(obj, "operation", getattr(obj, "_op", None))
                if old_op is not new_op and hasattr(self, "undo_manager") and self.undo_manager is not None:
                    self.undo_manager.record(
                        f"Change Op on {obj.name}",
                        lambda o=obj, op=old_op: _apply_csg(o, op),
                        lambda o=obj, op=new_op: _apply_csg(o, op),
                    )
                return

        if prop_name == "color":
            old_col = tuple(obj.color) if hasattr(obj, "color") and obj.color is not None else None
            def _apply_color(target_obj, target_col):
                target_obj.color = target_col
                target_obj.invalidate_cache()
                p = getattr(target_obj, "_parent", None)
                while p is not None:
                    p.invalidate_cache()
                    p = getattr(p, "_parent", None)
                self.on_model_modified()
                if getattr(self.renderer, "selected_object", None) is target_obj and dpg.does_item_exist("prop_obj_color"):
                    dpg.set_value("prop_obj_color", str(target_col))
            _apply_color(obj, val)
            if old_col != tuple(val) and hasattr(self, "undo_manager") and self.undo_manager is not None:
                self.undo_manager.record(
                    f"Recolor {obj.name}",
                    lambda o=obj, c=old_col: _apply_color(o, c),
                    lambda o=obj, c=tuple(val): _apply_color(o, c),
                    merge_key=f"prop:{id(obj)}:color",
                )
            return

        if prop_name in ("position", "euler_angles", "scale"):
            before_tf = obj.transform.copy() if hasattr(obj, "transform") else None
            if prop_name == "position":
                obj.position = val[:3] if hasattr(val, "__getitem__") else val
            elif prop_name == "euler_angles":
                obj.euler_angles = val[:3] if hasattr(val, "__getitem__") else val
            elif prop_name == "scale":
                obj.scale = val[:3] if hasattr(val, "__getitem__") else val

            after_tf = obj.transform.copy() if hasattr(obj, "transform") else None
            if getattr(self.renderer, "rig_mirror_x", False):
                from cad.core.geometry.bone import Bone
                if isinstance(obj, Bone):
                    obj.mirror_to_opposite(axis=0, center=float(getattr(self.renderer, "rig_symmetry_x", 0.0)), recursive=False)
            if before_tf is not None and after_tf is not None and after_tf != before_tf and hasattr(self, "undo_manager") and self.undo_manager is not None:
                lbl_map = {"position": "Move", "euler_angles": "Rotate", "scale": "Scale"}
                self.undo_manager.record(
                    f"{lbl_map[prop_name]} {obj.name}",
                    lambda o=obj, tf=before_tf: self.renderer._restore_object_transform(o, tf),
                    lambda o=obj, tf=after_tf: self.renderer._restore_object_transform(o, tf),
                    merge_key=f"prop:{id(obj)}:{prop_name}",
                )

            obj.invalidate_cache()
            p = getattr(obj, "_parent", None)
            while p is not None:
                p.invalidate_cache()
                if hasattr(p, "construct_mesh"):
                    try:
                        p.construct_mesh()
                    except Exception:
                        pass
                p = getattr(p, "_parent", None)

            if hasattr(self.renderer, "refresh_selected_object_transform"):
                self.renderer.refresh_selected_object_transform()

            self.on_model_modified()
            self._update_selected_info_labels(obj)
            return

        # Capture previous value for global undo before mutating object parameter
        prev_val = getattr(obj, prop_name, getattr(obj, f"_{prop_name}", None))
        if isinstance(prev_val, np.ndarray):
            prev_val = prev_val.copy()

        def _apply_generic_prop(target_obj, target_prop, target_val):
            updated_via = False
            if hasattr(target_obj, "update_parameters"):
                try:
                    sig = inspect.signature(target_obj.update_parameters)
                    if target_prop in sig.parameters:
                        target_obj.update_parameters(**{target_prop: target_val})
                        updated_via = True
                except Exception:
                    pass
            if not updated_via:
                if hasattr(target_obj, target_prop):
                    try:
                        setattr(target_obj, target_prop, target_val)
                    except Exception:
                        setattr(target_obj, f"_{target_prop}", target_val)
                elif hasattr(target_obj, f"_{target_prop}"):
                    setattr(target_obj, f"_{target_prop}", target_val)
                else:
                    setattr(target_obj, target_prop, target_val)
            target_obj.invalidate_cache()
            if hasattr(target_obj, "construct_mesh"):
                try:
                    target_obj.construct_mesh()
                except Exception:
                    pass
            p_node = getattr(target_obj, "_parent", None)
            while p_node is not None:
                p_node.invalidate_cache()
                if hasattr(p_node, "construct_mesh"):
                    try:
                        p_node.construct_mesh()
                    except Exception:
                        pass
                p_node = getattr(p_node, "_parent", None)
            if hasattr(self.renderer, "refresh_selected_object_transform"):
                self.renderer.refresh_selected_object_transform()
            if hasattr(self.active_scene, "_cached_model"):
                self.active_scene._cached_model = None
            self.on_model_modified()
            self._update_selected_info_labels(target_obj)
            if target_prop == "euler_order" and getattr(self.renderer, "selected_object", None) is target_obj:
                self._build_dynamic_properties_ui(target_obj)

        _apply_generic_prop(obj, prop_name, val)

        new_val_copy = val.copy() if isinstance(val, np.ndarray) else val
        if hasattr(self, "undo_manager") and self.undo_manager is not None:
            self.undo_manager.record(
                f"Edit {self._clean_prop_label(prop_name)} on {obj.name}",
                lambda o=obj, p=prop_name, v=prev_val: _apply_generic_prop(o, p, v),
                lambda o=obj, p=prop_name, v=new_val_copy: _apply_generic_prop(o, p, v),
                merge_key=f"prop:{id(obj)}:{prop_name}",
            )
        if getattr(self, "bridge", None) is not None:
            self.bridge.record_tweak(str(obj.name), prop_name, val)

    def _create_op_by_name(self, name: str) -> SDFOperation:
        name_clean = name.lower()
        if "solidify" in name_clean:
            return SolidifyOp(axis=Axis.Z, max_z=16.0, step=0.4, min_volume=500.0, algorithm=CavityAlgorithm.MANIFOLD, auto_cap=True)
        elif "cavities" in name_clean or "plug" in name_clean:
            return CavitiesOp(axis=Axis.Z, max_z=16.0, step=0.4, min_volume=500.0, algorithm=CavityAlgorithm.MANIFOLD, auto_cap=True)
        elif "smooth_union" in name_clean or "smooth union" in name_clean:
            return SmoothUnionOp(k=3.0)
        elif "smooth_intersection" in name_clean or "smooth intersection" in name_clean:
            return SmoothIntersectionOp(k=3.0)
        elif "smooth_difference" in name_clean or "smooth difference" in name_clean:
            return SmoothDifferenceOp(k=3.0)
        elif "blend" in name_clean:
            return BlendOp(factor=0.5)
        elif "intersection" in name_clean:
            return IntersectionOp()
        elif "difference" in name_clean:
            return DifferenceOp()
        return UnionOp()

    def _set_obj_stages(self, obj: Any, stages: List[SDFOperation]) -> None:
        old_op = getattr(obj, "operation", getattr(obj, "_op", None))
        if not stages:
            new_op = UnionOp()
        elif len(stages) == 1:
            new_op = stages[0]
        else:
            new_op = CompositeOp(stages)

        def _apply_op(target_obj, op_val):
            if hasattr(target_obj, "set_operation"):
                target_obj.set_operation(op_val)
            else:
                target_obj._op = op_val

            target_obj.invalidate_cache()
            if hasattr(target_obj, "construct_mesh"):
                target_obj.construct_mesh()

            p = getattr(target_obj, "_parent", None)
            while p is not None:
                p.invalidate_cache()
                if hasattr(p, "construct_mesh"):
                    try:
                        p.construct_mesh()
                    except Exception:
                        pass
                p = getattr(p, "_parent", None)

            self.on_model_modified()
            self.renderer.mark_dirty(reload_geometry=True)
            self._update_selected_info_labels(target_obj)
            if getattr(self.renderer, "selected_object", None) is target_obj:
                self._build_dynamic_properties_ui(target_obj)

        _apply_op(obj, new_op)
        if old_op is not new_op and hasattr(self, "undo_manager") and self.undo_manager is not None:
            self.undo_manager.record(
                f"Edit Operators on {getattr(obj, 'name', 'Object')}",
                lambda o=obj, op=old_op: _apply_op(o, op),
                lambda o=obj, op=new_op: _apply_op(o, op),
            )

    def _on_operator_prop_changed(self, sender: Any, app_data: Any, user_data: Tuple[Any, int, str, Any]) -> None:
        obj, stage_idx, prop_name, prop_type = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if stage_idx < 0 or stage_idx >= len(stages):
            return

        target_op = stages[stage_idx]

        if prop_type is bool:
            val = bool(app_data)
        elif prop_type is int:
            val = int(app_data)
        elif prop_type is float:
            val = float(app_data)
        elif prop_type == "algo":
            val = CavityAlgorithm.from_value(app_data)
        elif prop_type == "axis":
            val = Axis.to_vector(app_data)
        else:
            val = app_data

        setattr(target_op, prop_name, val)
        if prop_name == "max_coord":
            setattr(target_op, "max_z", val)
        elif prop_name == "min_coord":
            setattr(target_op, "min_z", val)
        elif prop_name == "algorithm":
            target_op.algorithm = val
            if hasattr(target_op, "interpolation"):
                target_op.interpolation = str(val.value if hasattr(val, "value") else val)

        if hasattr(target_op, "_cavities_op") and target_op._cavities_op is not None:
            cop = target_op._cavities_op
            if hasattr(cop, prop_name):
                setattr(cop, prop_name, val)
            if prop_name == "max_coord":
                setattr(cop, "max_z", val)
            elif prop_name == "min_coord":
                setattr(cop, "min_z", val)
            elif prop_name == "algorithm":
                cop.algorithm = val
                if hasattr(cop, "interpolation"):
                    cop.interpolation = str(val.value if hasattr(val, "value") else val)

        obj.invalidate_cache()
        if hasattr(obj, "construct_mesh"):
            obj.construct_mesh()

        p = getattr(obj, "_parent", None)
        while p is not None:
            p.invalidate_cache()
            if hasattr(p, "construct_mesh"):
                try:
                    p.construct_mesh()
                except Exception:
                    pass
            p = getattr(p, "_parent", None)

        self.on_model_modified()
        self.renderer.mark_dirty(reload_geometry=True)
        self._update_selected_info_labels(obj)

    def _on_operator_type_changed(self, sender: Any, app_data: Any, user_data: Tuple[Any, int]) -> None:
        obj, stage_idx = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if stage_idx < 0 or stage_idx >= len(stages):
            return

        new_op = self._create_op_by_name(str(app_data))
        stages[stage_idx] = new_op
        self._set_obj_stages(obj, stages)

    def _on_operator_move_stage(self, sender: Any, app_data: Any, user_data: Tuple[Any, int, int]) -> None:
        obj, stage_idx, direction = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if len(stages) <= 1:
            return
        new_idx = stage_idx + direction
        if 0 <= new_idx < len(stages):
            stages[stage_idx], stages[new_idx] = stages[new_idx], stages[stage_idx]
            self._set_obj_stages(obj, stages)

    def _on_operator_remove_stage(self, sender: Any, app_data: Any, user_data: Tuple[Any, int]) -> None:
        obj, stage_idx = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)
        if 0 <= stage_idx < len(stages) and len(stages) > 1:
            stages.pop(stage_idx)
            self._set_obj_stages(obj, stages)

    def _on_add_operator_stage(self, sender: Any, app_data: Any, user_data: Any) -> None:
        obj = user_data
        curr_op = getattr(obj, "operation", getattr(obj, "_op", None))
        stages = self._get_op_stages(curr_op)

        chosen_type = "Solidify"
        if dpg.does_item_exist("combo_new_stage_type"):
            chosen_type = str(dpg.get_value("combo_new_stage_type") or "Solidify")

        new_op = self._create_op_by_name(chosen_type)
        stages.append(new_op)
        self._set_obj_stages(obj, stages)

    def _on_prop_zone_slider_changed(self, sender: Any, app_data: float, user_data: int) -> None:
        """Live slider tweak callback from the Selected Object Property Panel."""
        sel_name = self.renderer.selected_object_name
        if hasattr(self.active_scene, "floor_zones") and sel_name in self.active_scene.floor_zones:
            self.active_scene.floor_zones[sel_name][user_data] = float(app_data)
            if hasattr(self.active_scene, "update_zone_geometry"):
                self.active_scene.update_zone_geometry(sel_name)
            else:
                self.active_scene.construct_model()
            self.on_model_modified()
            if getattr(self, "bridge", None) is not None:
                param_names = ["zone_u", "zone_v", "zone_width_du", "zone_height_dv"]
                p_name = param_names[user_data] if 0 <= user_data < len(param_names) else f"param_{user_data}"
                self.bridge.record_tweak(sel_name, p_name, float(app_data))

            # Update dimensions and coordinates without re-setting active slider widgets
            obj = self.renderer.selected_object
            if obj is not None:
                self._update_selected_info_labels(obj)


__all__ = ["SelectedPropertiesPanelMixin"]
