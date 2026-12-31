"""Live Slicing & Cavity Solidify Inspector section and slicing/plug callbacks."""

from __future__ import annotations
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
import numpy as np
from cad.core.geometry import MeshObject, ObjectGroup
from cad.core.geometry.enums import CSGOperation
from cad.core.sdf import SDFGroup
from cad.core.modeling import fill_cavity
from cad.viewer._compat import dpg
from ..base import PanelSection


class LiveSlicingPanelMixin(PanelSection):
    """Live Slicing & Cavity Solidify Inspector section and slicing/plug callbacks."""
    section_order = 20
    section_headers = {"header_live_slicing_ui": True}

    def build_section_ui(self) -> None:
        self._setup_ui_live_slicing()

    def _setup_ui_live_slicing(self) -> None:
        """Build Live Slicing & Cavity Inspector panel."""
        with dpg.collapsing_header(label="🔪  Live Slicing & Cavity Inspector", tag="header_live_slicing_ui", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(label="Enable Cross-Section", tag="chk_slice_enable", default_value=False, callback=self._on_live_slicing_toggled)
                dpg.add_checkbox(label="Flip Direction", tag="chk_slice_flip", default_value=False, callback=self._on_slice_flip_toggled)
                dpg.add_checkbox(label="Cap Cut", tag="chk_slice_cap", default_value=True, callback=self._on_slice_cap_toggled)
            with dpg.group(horizontal=True):
                dpg.add_text("Slice Axis:")
                dpg.add_combo(
                    items=[
                        "Z (Horizontal / Layers)",
                        "X (Side / Sagittal)",
                        "Y (Front / Coronal)",
                        "Camera Forward (Live)",
                        "Camera Forward (Fixed)",
                    ],
                    default_value="Z (Horizontal / Layers)",
                    width=278,
                    tag="combo_slice_axis",
                    callback=self._on_slice_axis_changed
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Position:  ")
                dpg.add_slider_float(
                    label="",
                    tag="slider_slice_pos",
                    default_value=0.0,
                    min_value=-100.0,
                    max_value=100.0,
                    format="%.2f mm",
                    width=278,
                    callback=self._on_slice_pos_changed
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="◀ Prev", width=75, callback=lambda: self._on_slice_step_clicked(-1))
                dpg.add_input_float(tag="input_slice_step", default_value=0.2, step=0.04, width=186, format="Step: %.2f mm")
                dpg.add_button(label="Next ▶", width=75, callback=lambda: self._on_slice_step_clicked(1))
            with dpg.group(horizontal=True):
                dpg.add_button(label="🔍 Analyze Layer", width=172, callback=self._on_analyze_layer_clicked)
                dpg.add_button(label="Solidify", width=172, callback=self._on_slice_fill_cavity_clicked)
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset Plane", width=172, callback=self._on_slice_reset_clicked)
                dpg.add_button(label="Export Slice SVG", width=172, callback=self._on_slice_export_svg_clicked)
            with dpg.group(horizontal=True):
                dpg.add_text("Contour Status: ")
                dpg.add_text("Ready", tag="text_slice_status", color=(180, 255, 180, 255))
            with dpg.group(horizontal=True):
                dpg.add_text("Layer Voids: ")
                dpg.add_text("-", tag="text_slice_details", color=(255, 220, 100, 255))

    def _get_slice_target_info(self) -> Tuple[Any, np.ndarray, np.ndarray]:
        """Get the target object for slicing (selected object or full scene model), its center, and extents."""
        selected_obj = getattr(self.renderer, "selected_object", None)
        target = selected_obj if selected_obj is not None else self.get_model_safe()
        if target is None:
            return None, np.zeros(3, dtype=np.float32), np.array([100.0, 100.0, 100.0], dtype=np.float32)

        try:
            transform = getattr(self.renderer, "selected_object_transform", None) if selected_obj is not None else None
            if hasattr(target, "get_world_bounds"):
                min_xyz, max_xyz, ext = target.get_world_bounds()
            elif hasattr(target, "bounding_box") and target.bounding_box is not None:
                min_xyz, max_xyz, ext = target.bounding_box
                if transform is not None and not np.allclose(transform, np.eye(4)):
                    corners = np.array([
                        [min_xyz[0], min_xyz[1], min_xyz[2], 1.0],
                        [max_xyz[0], min_xyz[1], min_xyz[2], 1.0],
                        [min_xyz[0], max_xyz[1], min_xyz[2], 1.0],
                        [max_xyz[0], max_xyz[1], min_xyz[2], 1.0],
                        [min_xyz[0], min_xyz[1], max_xyz[2], 1.0],
                        [max_xyz[0], min_xyz[1], max_xyz[2], 1.0],
                        [min_xyz[0], max_xyz[1], max_xyz[2], 1.0],
                        [max_xyz[0], max_xyz[1], max_xyz[2], 1.0],
                    ], dtype=np.float32)
                    world_corners = (corners @ transform.T)[:, :3]
                    min_xyz = world_corners.min(axis=0)
                    max_xyz = world_corners.max(axis=0)
                    ext = max_xyz - min_xyz
            else:
                min_xyz, max_xyz, ext = np.array([-50.0, -50.0, 0.0]), np.array([50.0, 50.0, 50.0]), np.array([100.0, 100.0, 50.0])
        except Exception:
            min_xyz, max_xyz, ext = np.array([-50.0, -50.0, 0.0]), np.array([50.0, 50.0, 50.0]), np.array([100.0, 100.0, 50.0])

        min_arr = np.asarray(min_xyz, dtype=np.float32)
        max_arr = np.asarray(max_xyz, dtype=np.float32)
        center = (min_arr + max_arr) * 0.5
        ext_arr = np.maximum(max_arr - min_arr, 1.0)
        return target, center, ext_arr

    def _parse_slice_axis_mode(self, axis_str: Optional[str] = None) -> str:
        """Parse UI or CLI slice axis string into canonical mode ('X', 'Y', 'Z', 'CAMERA_LIVE', 'CAMERA_FIXED')."""
        if axis_str is None:
            axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        s = str(axis_str).strip().upper()
        if "CAMERA" in s or "FORWARD" in s or "CAM" in s:
            if any(k in s for k in ("FIXED", "STATIC", "FREEZE", "FROZEN", "LOCK")):
                return "CAMERA_FIXED"
            return "CAMERA_LIVE"
        if s.startswith("X") or s.startswith("-X") or s.startswith("+X"):
            return "X"
        if s.startswith("Y") or s.startswith("-Y") or s.startswith("+Y"):
            return "Y"
        return "Z"

    def _get_slice_half_size(self, axis_str: Optional[str] = None, ext: Optional[np.ndarray] = None) -> float:
        """Compute half-range for the slice position slider along the active slice axis."""
        if ext is None:
            _, _, ext = self._get_slice_target_info()
        mode = self._parse_slice_axis_mode(axis_str)
        if mode == "X":
            return float(max(1.0, ext[0] * 0.6))
        if mode == "Y":
            return float(max(1.0, ext[1] * 0.6))
        if mode == "Z":
            return float(max(1.0, ext[2] * 0.6))
        diag = float(np.linalg.norm(ext))
        return float(max(1.0, diag * 0.6))

    def _get_slice_normal_and_origin(
        self,
        axis_str: Optional[str] = None,
        offset: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, str]:
        """Return (normal, origin, plane_d, axis_label) in world coordinates for the active slice configuration."""
        _, center, _ = self._get_slice_target_info()
        if offset is None:
            offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
        mode = self._parse_slice_axis_mode(axis_str)
        if mode in ("X", "Y", "Z"):
            ax_idx = 0 if mode == "X" else (1 if mode == "Y" else 2)
            normal = np.zeros(3, dtype=np.float32)
            normal[ax_idx] = 1.0
            world_pos = float(center[ax_idx] + offset)
            origin = center.copy()
            origin[ax_idx] = world_pos
            return normal, origin, world_pos, mode
        elif mode == "CAMERA_LIVE":
            normal = self.renderer._get_camera_forward_normal()
            origin = center + normal * float(offset)
            plane_d = float(np.dot(normal, center) + offset)
            return normal, origin, plane_d, "CamFwd(Live)"
        else:
            locked = getattr(self.renderer, "_locked_camera_normal", None)
            if locked is None:
                locked = self.renderer._get_camera_forward_normal()
                self.renderer._locked_camera_normal = locked.copy()
            normal = np.asarray(locked, dtype=np.float32)
            origin = center + normal * float(offset)
            plane_d = float(np.dot(normal, center) + offset)
            return normal, origin, plane_d, "CamFwd(Fixed)"

    def _apply_slicing_plane(self, enabled: Optional[bool] = None) -> None:
        """Apply dynamic clipping cross-section to viewport renderer based on current UI state."""
        try:
            if enabled is None:
                enabled = bool(dpg.get_value("chk_slice_enable")) if dpg.does_item_exist("chk_slice_enable") else False

            target, center, ext = self._get_slice_target_info()
            if target is None:
                self.renderer.sdf_slice_plane = None
                self.renderer.clear_clip_plane()
                return

            self.renderer._current_model = self.get_model_safe()
            self.renderer._slice_center = center.copy()

            axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
            offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
            flip = bool(dpg.get_value("chk_slice_flip")) if dpg.does_item_exist("chk_slice_flip") else False
            cap = bool(dpg.get_value("chk_slice_cap")) if dpg.does_item_exist("chk_slice_cap") else True

            # Always track the live slicer plane on `renderer.sdf_slice_plane` so 2D SDF
            # Slice Heatmap follows position/orientation even when Cross-Section is unchecked.
            n_vec, _, plane_d, _ = self._get_slice_normal_and_origin(axis_str=axis_str, offset=offset)
            if flip:
                n_vec = -n_vec
                plane_d = -plane_d
            self.renderer.sdf_slice_plane = (np.asarray(n_vec, dtype=np.float32), float(plane_d))

            if not enabled:
                self.renderer.clear_clip_plane()
                sdf_cfg = getattr(self.renderer, "sdf_inspection_config", None)
                if sdf_cfg is not None and getattr(sdf_cfg, "enabled", False):
                    self.renderer.mark_dirty(reload_geometry=False)
                return

            mode = self._parse_slice_axis_mode(axis_str)
            if mode in ("X", "Y", "Z"):
                ax_idx = 0 if mode == "X" else (1 if mode == "Y" else 2)
                world_pos = float(center[ax_idx] + offset)
                self.renderer.set_clip_plane(axis=mode, offset=world_pos, flip=flip, enabled=True, cap=cap)
            else:
                self.renderer.set_clip_plane(axis=axis_str, offset=offset, flip=flip, enabled=True, cap=cap)
        except Exception as e:
            print(f"[WARN] Failed to apply slicing plane: {e}")

    def _on_live_slicing_toggled(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when the live cross-section checkbox is toggled."""
        enabled = bool(app_data) if app_data is not None else bool(dpg.get_value("chk_slice_enable"))
        if enabled:
            axis_val = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
            if self._parse_slice_axis_mode(axis_val) == "CAMERA_FIXED" and getattr(self.renderer, "_locked_camera_normal", None) is None:
                self.renderer._locked_camera_normal = self.renderer._get_camera_forward_normal()
        self._apply_slicing_plane(enabled=enabled)

    def _on_slice_axis_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when cross-section axis changes (X, Y, Z, Camera Forward Live, or Camera Forward Fixed)."""
        target, center, ext = self._get_slice_target_info()
        axis_val = str(app_data) if app_data is not None else (dpg.get_value("combo_slice_axis") or "Z")
        mode = self._parse_slice_axis_mode(axis_val)
        if mode == "CAMERA_FIXED":
            self.renderer._locked_camera_normal = self.renderer._get_camera_forward_normal()
        else:
            self.renderer._locked_camera_normal = None

        if target is not None and dpg.does_item_exist("slider_slice_pos"):
            half_size = self._get_slice_half_size(axis_val, ext=ext)
            curr_val = dpg.get_value("slider_slice_pos")
            curr_pos = float(curr_val) if curr_val is not None else 0.0
            clamped_pos = float(max(-half_size, min(half_size, curr_pos)))
            dpg.configure_item("slider_slice_pos", min_value=-half_size, max_value=half_size)
            dpg.set_value("slider_slice_pos", clamped_pos)

        self._apply_slicing_plane()

    def _on_slice_pos_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when slicing slider position changes."""
        self._apply_slicing_plane()

    def _on_slice_flip_toggled(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when normal flip is toggled."""
        self._apply_slicing_plane()

    def _on_slice_cap_toggled(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Callback when cap cut surface checkbox is toggled."""
        if dpg.does_item_exist("chk_slice_enable") and dpg.get_value("chk_slice_enable"):
            self._apply_slicing_plane(enabled=True)

    def _on_slice_reset_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Reset slicing plane to center (offset 0.0 mm) and clear clipping."""
        if dpg.does_item_exist("slider_slice_pos"):
            dpg.set_value("slider_slice_pos", 0.0)
        if dpg.does_item_exist("chk_slice_flip"):
            dpg.set_value("chk_slice_flip", False)
        if dpg.does_item_exist("chk_slice_enable"):
            dpg.set_value("chk_slice_enable", False)
        self.renderer.clear_clip_plane()

    def _on_slice_step_clicked(self, sign: int = 1) -> None:
        """Step slice position forwards or backwards by layer height relative to center."""
        step = 0.2
        if dpg.does_item_exist("input_slice_step"):
            step = float(dpg.get_value("input_slice_step") or 0.2)
        curr = 0.0
        if dpg.does_item_exist("slider_slice_pos"):
            curr = float(dpg.get_value("slider_slice_pos") or 0.0)
            new_pos = curr + float(sign) * step
            dpg.set_value("slider_slice_pos", new_pos)
        if dpg.does_item_exist("chk_slice_enable") and not dpg.get_value("chk_slice_enable"):
            dpg.set_value("chk_slice_enable", True)
        self._apply_slicing_plane(enabled=True)

    def _on_analyze_layer_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Slice the 2D cross-section at current plane position, detecting perimeters, holes, and internal cavities."""
        target, center, ext = self._get_slice_target_info()
        if target is None:
            if dpg.does_item_exist("text_slice_status"):
                dpg.set_value("text_slice_status", "No model loaded")
            return

        axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
        normal_arr, origin_arr, _, ax_name = self._get_slice_normal_and_origin(axis_str, offset)
        origin = origin_arr.tolist()
        normal = normal_arr.tolist()

        try:
            from cad.core.io.exporter import CADExporter

            leaf_meshes = CADExporter._to_trimesh_leaves(target) if hasattr(CADExporter, "_to_trimesh_leaves") else [CADExporter._to_trimesh(target)]
            all_polygons = []
            for sub_tm in leaf_meshes:
                try:
                    section = sub_tm.section(plane_origin=origin, plane_normal=normal)
                    if section is None:
                        continue
                    if hasattr(section, "to_2D"):
                        res = section.to_2D()
                        slice_2d = res[0] if isinstance(res, tuple) else res
                    elif hasattr(section, "to_planar"):
                        slice_2d, _ = section.to_planar()
                    else:
                        slice_2d = section
                    all_polygons.extend(list(getattr(slice_2d, "polygons_closed", [])))
                except Exception:
                    continue

            if not all_polygons:
                if dpg.does_item_exist("text_slice_status"):
                    dpg.set_value("text_slice_status", f"Empty slice at {ax_name} {offset:+.2f} mm")
                    dpg.configure_item("text_slice_status", color=(180, 180, 180, 255))
                if dpg.does_item_exist("text_slice_details"):
                    dpg.set_value("text_slice_details", "0 contours | 0 mm²")
                return

            from cad.core.analysis.topology import resolve_planar_solid_polygons

            solid_polys = resolve_planar_solid_polygons(all_polygons)
            num_contours = len(solid_polys)
            interior_holes = sum(len(p.interiors) for p in solid_polys)
            num_holes = interior_holes
            total_area = sum(p.area for p in solid_polys)

            if num_holes > 0:
                msg = f"⚠️ CAVITY DETECTED: {num_holes} Void(s)"
                color = (255, 100, 100, 255)
            else:
                msg = "✅ PASS: Solid Layer"
                color = (120, 230, 150, 255)

            if dpg.does_item_exist("text_slice_status"):
                dpg.set_value("text_slice_status", msg)
                dpg.configure_item("text_slice_status", color=color)
            if dpg.does_item_exist("text_slice_details"):
                target_name = getattr(target, "name", "Scene")
                dpg.set_value("text_slice_details", f"[{target_name}] {num_contours} perim | {num_holes} void(s) | {total_area:,.1f} mm²")
        except Exception as e:
            if dpg.does_item_exist("text_slice_status"):
                dpg.set_value("text_slice_status", f"Error: {e}")
                dpg.configure_item("text_slice_status", color=(255, 100, 100, 255))

    def _on_slice_export_svg_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Export current 2D cross-section to an SVG vector file."""
        target, center, ext = self._get_slice_target_info()
        if target is None:
            return

        axis_str = str(dpg.get_value("combo_slice_axis") or "Z") if dpg.does_item_exist("combo_slice_axis") else "Z"
        offset = float(dpg.get_value("slider_slice_pos") or 0.0) if dpg.does_item_exist("slider_slice_pos") else 0.0
        normal_arr, origin_arr, _, ax_name = self._get_slice_normal_and_origin(axis_str, offset)
        origin = origin_arr.tolist()
        normal = normal_arr.tolist()

        try:
            from cad.core.io.exporter import CADExporter

            import trimesh
            leaf_meshes = CADExporter._to_trimesh_leaves(target) if hasattr(CADExporter, "_to_trimesh_leaves") else [CADExporter._to_trimesh(target)]
            sections_2d = []
            for sub_tm in leaf_meshes:
                try:
                    section = sub_tm.section(plane_origin=origin, plane_normal=normal)
                    if section is None:
                        continue
                    if hasattr(section, "to_2D"):
                        res = section.to_2D()
                        slice_2d = res[0] if isinstance(res, tuple) else res
                    elif hasattr(section, "to_planar"):
                        slice_2d, _ = section.to_planar()
                    else:
                        slice_2d = section
                    sections_2d.append(slice_2d)
                except Exception:
                    continue

            if not sections_2d:
                self.status_message = "Cannot export SVG: no cross-section at this position."
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
                return

            combined_2d = trimesh.path.util.concatenate(sections_2d) if len(sections_2d) > 1 else sections_2d[0]
            svg_data = combined_2d.export(file_type="svg")
            target_name = getattr(target, "name", "Scene")
            safe_ax_name = ax_name.replace("(", "_").replace(")", "")
            out_filename = f"slice_{target_name}_{safe_ax_name}_{offset:+.2f}mm.svg"
            out_path = Path.cwd() / out_filename
            if isinstance(svg_data, str):
                out_path.write_text(svg_data, encoding="utf-8")
            else:
                out_path.write_bytes(svg_data)

            self.status_message = f"Exported slice SVG to {out_filename}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)
        except Exception as e:
            self.status_message = f"SVG export error: {e}"
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", self.status_message)

    def _on_slice_fill_cavity_clicked(self, sender: Optional[str] = None, app_data: Optional[Any] = None) -> None:
        """Detect and plug hollow spaces inside target object or group, adding each plug to an SDFGroup boolean union."""
        model = self.get_model_safe()
        if model is None:
            return

        try:
            from cad.core.analysis.topology import detect_hollow_spaces
            from cad.core.sdf import SDFGroup
            from cad.core.geometry.enums import CSGOperation

            selected_obj = getattr(self.renderer, "selected_object", None)
            target = selected_obj if selected_obj is not None else model
            target_name = getattr(target, "name", "Model")

            axis = "Z"
            if hasattr(self, "renderer") and getattr(self.renderer, "clip_plane_axis", None) in ("X", "Y", "Z"):
                axis = getattr(self.renderer, "clip_plane_axis", "Z")
            else:
                try:
                    if dpg.does_item_exist("combo_slice_axis"):
                        val = dpg.get_value("combo_slice_axis")
                        if val:
                            mode = self._parse_slice_axis_mode(str(val))
                            if mode in ("X", "Y", "Z"):
                                axis = mode
                            else:
                                normal_arr, _, _, _ = self._get_slice_normal_and_origin(str(val), 0.0)
                                dom_idx = int(np.argmax(np.abs(normal_arr)))
                                axis = ("X", "Y", "Z")[dom_idx]
                except Exception:
                    pass

            cavities = detect_hollow_spaces(target, axis=axis, min_volume=50.0)

            if not cavities:
                self.status_message = f"Solidify: No enclosed hollow spaces found in '{target_name}'. (Mesh is solid or open)."
                try:
                    if dpg.does_item_exist("text_status"):
                        dpg.set_value("text_status", self.status_message)
                except Exception:
                    pass
                return

            plugs = [c.mesh for c in cavities]
            for idx, p in enumerate(plugs):
                p.name = f"{target_name}_Plug_{idx+1}"

            # Record original parent and position before target is reparented
            target_parent = getattr(target, "_parent", None)
            parent_idx = None
            if target_parent is not None and hasattr(target_parent, "children") and target in target_parent.children:
                parent_idx = target_parent.children.index(target)
            elif hasattr(model, "children") and target in model.children:
                target_parent = model
                parent_idx = model.children.index(target)

            # Create SDFGroup with boolean union containing original target and all extracted plugs
            plugged_group = SDFGroup(
                name=f"{target_name}_Solidified",
                objects=[target, *plugs],
                op=CSGOperation.UNION,
            )

            # Insert plugged_group into the scene hierarchy replacing target, preserving all unselected objects
            if target_parent is not None and parent_idx is not None:
                target_parent.children.insert(parent_idx, plugged_group)
                plugged_group._parent = target_parent

                if hasattr(target_parent, "_solved_poses"):
                    target_parent._solved_poses[plugged_group.name] = (plugged_group.position.copy(), plugged_group.rotation.copy())
                if hasattr(target_parent, "grounded_part") and target_parent.grounded_part is target:
                    target_parent.grounded_part = plugged_group
                if hasattr(target_parent, "mates"):
                    for m in target_parent.mates:
                        if getattr(m, "part_a", None) is target:
                            m.part_a = plugged_group
                        if getattr(m, "part_b", None) is target:
                            m.part_b = plugged_group

                if hasattr(target_parent, "invalidate_cache"):
                    target_parent.invalidate_cache()
                if hasattr(model, "invalidate_cache"):
                    model.invalidate_cache()
                if hasattr(target_parent, "solve_constraints"):
                    target_parent.solve_constraints()
                if hasattr(target_parent, "set_exploded_ratio"):
                    target_parent.set_exploded_ratio(getattr(target_parent, "exploded_ratio", 0.0))
            else:
                # Target was the root model
                if self.active_scene:
                    self.active_scene.model = plugged_group
                model = plugged_group

            self.renderer.selected_object = plugged_group
            self.rebuild_scene_objects_tree(self.get_model_safe())
            self.renderer.mark_dirty(reload_geometry=True)
            self.update_stats_ui(force=True)
            self._on_analyze_layer_clicked()
            self.status_message = f"Filled interior cavity: added SDFGroup '{plugged_group.name}' with {len(plugs)} plug(s); preserved other scene objects."
            try:
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            except Exception:
                pass
        except Exception as e:
            self.status_message = f"Solidify error: {e}"
            try:
                if dpg.does_item_exist("text_status"):
                    dpg.set_value("text_status", self.status_message)
            except Exception:
                pass


__all__ = ["LiveSlicingPanelMixin"]
