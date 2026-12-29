"""Skeletal Rigging & Auto-Rig section and callbacks."""

from __future__ import annotations
import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.viewer._compat import dpg
from ..base import PanelSection


class RiggingPanelMixin(PanelSection):
    """Skeletal Rigging & Auto-Rig section and callbacks."""
    section_order = 40
    section_headers = {
        "header_rigging_skeleton": True,
        "header_autorig": True,
    }

    def build_section_ui(self) -> None:
        self._setup_ui_rigging_panel()

    def _setup_ui_rigging_panel(self) -> None:
        """Build Rigging & Skeleton controls and Auto-Rig Guide Pin pipeline."""
        with dpg.collapsing_header(label="🦴  Rigging & Skeleton", tag="header_rigging_skeleton", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Show Skeleton Gizmos",
                    tag="chk_show_skeleton_gizmos",
                    default_value=bool(getattr(self.renderer, "show_skeleton_gizmos", True)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_skeleton_gizmos", bool(v)),
                        self._save_editor_setting("show_skeleton_gizmos", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_checkbox(
                    label="Show Bone Axes (RGB)",
                    tag="chk_show_bone_axes",
                    default_value=bool(getattr(self.renderer, "show_bone_axes", False)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "show_bone_axes", bool(v)),
                        self._save_editor_setting("show_bone_axes", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
            with dpg.tooltip("chk_show_bone_axes"):
                dpg.add_text("Show local Red (+X hinge), Green (+Y dorsal), Blue (+Z shaft) axes on all visible bones.\nSelected bone always displays its local RGB axes.")

            with dpg.group(horizontal=True):
                dpg.add_text("Nearby Bones:", color=(200, 200, 200, 255))
                dpg.add_slider_float(
                    tag="sld_bone_max_distance",
                    default_value=float(getattr(self.renderer, "bone_max_distance", 0.0)),
                    min_value=0.0,
                    max_value=500.0,
                    clamped=False,
                    format="%.0f mm",
                    width=195,
                    callback=lambda s, v: (
                        self.renderer.set_bone_max_distance(float(v)),
                        self._save_editor_setting("bone_max_distance", round(max(0.0, float(v)), 4)),
                    ),
                )
                with dpg.tooltip("sld_bone_max_distance"):
                    dpg.add_text("Hide bone gizmos farther than this distance from the camera.\n0 = show all bones. Ctrl+Click slider to enter a custom value.")
                dpg.add_button(
                    label="All",
                    width=34,
                    callback=lambda: (
                        dpg.set_value("sld_bone_max_distance", 0.0) if dpg.does_item_exist("sld_bone_max_distance") else None,
                        self.renderer.set_bone_max_distance(0.0),
                        self._save_editor_setting("bone_max_distance", 0.0),
                    )
                )

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Rig Edit Mode (Freeze Mesh)",
                    tag="chk_rig_edit_mode",
                    default_value=bool(getattr(self.renderer, "rig_edit_mode", False)),
                    callback=self._on_rig_edit_mode_toggled,
                )
            with dpg.tooltip("chk_rig_edit_mode"):
                dpg.add_text("Move/rotate/resize bones without deforming the mesh.\nWhen turned off, rebinds the skeleton to the current mesh shape.")

            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Live Mirror L<>R",
                    tag="chk_rig_mirror_x",
                    default_value=bool(getattr(self.renderer, "rig_mirror_x", False)),
                    callback=lambda s, v: (
                        setattr(self.renderer, "rig_mirror_x", bool(v)),
                        self._save_editor_setting("rig_mirror_x", bool(v)),
                        self.renderer.mark_dirty(False),
                    ),
                )
                dpg.add_text("Axis:", color=(200, 200, 200, 255))
                _saved_sym = str(self._editor_settings.get("rig_symmetry_axis", "X")).upper()
                if _saved_sym not in ("X", "Y", "Z"):
                    _saved_sym = "X"
                self.renderer.set_rig_symmetry_axis(_saved_sym)
                dpg.add_combo(
                    items=["X", "Y", "Z"],
                    default_value=_saved_sym,
                    tag="combo_rig_symmetry_axis",
                    width=54,
                    callback=lambda s, v: (
                        self.renderer.set_rig_symmetry_axis(str(v)),
                        self._save_editor_setting("rig_symmetry_axis", str(v).upper()),
                    ),
                )
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Recompute Weights on Exit",
                    tag="chk_rig_recompute_weights",
                    default_value=bool(self._editor_settings.get("rig_recompute_weights_on_exit", False)),
                    callback=lambda s, v: self._save_editor_setting("rig_recompute_weights_on_exit", bool(v)),
                )
            with dpg.tooltip("chk_rig_recompute_weights"):
                dpg.add_text("Also recompute geodesic vertex weights when exiting Rig Edit Mode.\nLeave off to keep existing/FBX weights while updating the bind pose.")

            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Mirror Bone L<>R",
                    width=172,
                    callback=lambda: self._on_rig_mirror_clicked(recursive=False),
                )
                dpg.add_button(
                    label="Mirror Branch L<>R",
                    width=172,
                    callback=lambda: self._on_rig_mirror_clicked(recursive=True),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Align Branch Hinges",
                    width=172,
                    callback=lambda: self._on_rig_align_hinges_clicked(),
                )
                dpg.add_button(
                    label="Recompute Weights",
                    width=172,
                    callback=lambda: self._on_rig_recompute_weights_clicked(),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Copy Branch",
                    width=112,
                    callback=lambda: self._on_rig_copy_branch_clicked(),
                )
                dpg.add_button(
                    label="Paste Branch",
                    width=112,
                    callback=lambda: self._on_rig_paste_branch_clicked(mirror=False),
                )
                dpg.add_button(
                    label="Paste Mirrored",
                    width=112,
                    callback=lambda: self._on_rig_paste_branch_clicked(mirror=True),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Reset Rig Pose",
                    width=352,
                    callback=lambda: self._on_rig_reset_pose_clicked(),
                )
            dpg.add_text(
                "Select a bone to mirror a single bone or whole branch.",
                tag="text_rig_status",
                color=(170, 200, 225, 255),
                wrap=self._register_responsive_wrap("text_rig_status"),
            )

        with dpg.collapsing_header(label="✨  Auto-Rig (Guide Pins)", tag="header_autorig", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_text("Template:", color=(200, 200, 200, 255))
                dpg.add_combo(
                    items=[
                        "Humanoid (Biped)",
                        "Humanoid + 5 Fingers",
                        "Humanoid + Fingers & Toes",
                        "Quadruped / Horse",
                        "Arachnid / Spider",
                        "Scorpion",
                        "Wyvern / Dragon",
                        "Chimera",
                        "Centaur",
                        "Four-Armed Biped",
                    ],
                    default_value="Humanoid + 5 Fingers",
                    tag="combo_autorig_template",
                    width=255,
                )
            with dpg.group(horizontal=True):
                dpg.add_text("Weights:", color=(200, 200, 200, 255))
                dpg.add_combo(
                    items=["Geodesic Voxel", "Bone Heat", "Geodesic Surface", "Distance"],
                    default_value="Geodesic Voxel",
                    tag="combo_autorig_weight_method",
                    width=260,
                )
            with dpg.group(horizontal=True):
                dpg.add_checkbox(
                    label="Add Missing Guides (from mesh)",
                    tag="chk_autorig_fill_missing",
                    default_value=False,
                )
            with dpg.tooltip("chk_autorig_fill_missing"):
                dpg.add_text("When checked, fills in missing standard humanoid guides (eyes, mouth, 5 fingers)\nfrom the mesh on top of an existing skeleton. Off = match existing skeleton 1:1.")
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="1. Auto Guides",
                    width=172,
                    callback=lambda: self._on_autorig_detect_guides_clicked(),
                )
                self.add_async_button(
                    label="2. Build & Skin",
                    tag="btn_autorig_build",
                    width=172,
                    busy_label="Building {percent}%",
                    progress_bar_tag="progress_autorig_build",
                    on_start=self._prepare_autorig_build,
                    worker=self._run_autorig_build_worker,
                    on_progress=self._on_autorig_build_progress,
                    on_complete=self._on_autorig_build_complete,
                    on_error=self._on_autorig_build_error,
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Move",
                    tag="btn_autorig_aim_pin",
                    width=112,
                    callback=lambda: self._on_autorig_aim_place_toggled(),
                )
                dpg.add_button(
                    label="+ Child",
                    tag="btn_autorig_add_child_pin",
                    width=112,
                    callback=lambda: self._on_autorig_add_pin_mode_toggled("child"),
                )
                dpg.add_button(
                    label="+ Parent",
                    tag="btn_autorig_add_parent_pin",
                    width=112,
                    callback=lambda: self._on_autorig_add_pin_mode_toggled("parent"),
                )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Remove",
                    tag="btn_autorig_remove_pin",
                    width=172,
                    callback=lambda: self._on_autorig_remove_pin_clicked(),
                )
                dpg.add_button(
                    label="Clear",
                    width=172,
                    callback=lambda: self._on_autorig_clear_guides_clicked(),
                )
            dpg.add_progress_bar(
                tag="progress_autorig_build",
                default_value=0.0,
                overlay="0%",
                width=-1,
                show=False,
            )
            dpg.add_text(
                "Tip: Shift+Click move | Ctrl+Shift +Child | Alt+Shift +Parent | Del remove (Shift+Del branch).",
                tag="text_autorig_status",
                color=(205, 175, 225, 255),
                wrap=self._register_responsive_wrap("text_autorig_status"),
            )

    def _update_rig_status_label(self, obj: Optional[Any] = None, custom_msg: Optional[str] = None) -> None:
        """Update the Rigging & Skeleton panel status hint for the active bone selection."""
        if not dpg.does_item_exist("text_rig_status"):
            return
        if custom_msg is not None:
            dpg.set_value("text_rig_status", custom_msg)
            return
        from cad.core.geometry.bone import Bone
        target = obj if obj is not None else getattr(self.renderer, "selected_object", None)
        if isinstance(target, Bone):
            opp = target.find_mirror_bone()
            branch_cnt = len(target.get_all_bones())
            opp_str = f"-> {opp.name}" if opp is not None else "(no L/R pair)"
            dpg.set_value("text_rig_status", f"Bone: {target.name} {opp_str} | Branch: {branch_cnt} bone(s)")
        else:
            dpg.set_value("text_rig_status", "Select a bone to mirror a single bone or whole branch.")

    def _on_rig_edit_mode_toggled(self, sender: Any, app_data: Any) -> None:
        """Toggle Rig Edit Mode (freeze mesh while editing bones, rebind current mesh on exit)."""
        enabled = bool(app_data)
        recompute = bool(dpg.get_value("chk_rig_recompute_weights")) if dpg.does_item_exist("chk_rig_recompute_weights") else False
        self.renderer.set_rig_edit_mode(
            enabled,
            apply_bind_pose=True,
            recompute_weights=recompute,
            capture_current_mesh=True,
        )
        if enabled:
            msg = "Rig Edit Mode ON: mesh frozen — edit bones freely."
        elif recompute:
            msg = "Rig Edit Mode OFF: rebound to current mesh & recomputed weights."
        else:
            msg = "Rig Edit Mode OFF: rebound skeleton to current mesh pose."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_mirror_clicked(self, recursive: bool = False) -> None:
        """Mirror the currently selected bone or Guide Pin (or its entire branch) onto the opposite L/R side."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        if getattr(sel, "object_type", "") == "GuidePin":
            pin_name = getattr(sel, "pin_name", "")
            mirrored = self.renderer.mirror_guide_pin(pin_name, recursive=recursive)
            if mirrored:
                if recursive:
                    msg = f"Mirrored pin branch '{pin_name}' ({len(mirrored)} pin(s)) to opposite side."
                else:
                    msg = f"Mirrored pin {pin_name} -> {mirrored[0]}."
            else:
                msg = f"No opposite L/R pin found for '{pin_name}'."
            self.status_message = msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", msg)
            self._update_rig_status_label(custom_msg=msg)
            return
        if not isinstance(sel, Bone):
            msg = "Select a bone or Guide Pin first (e.g. UpperArm_L / shoulder_l) to mirror."
            self.status_message = msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", msg)
            self._update_rig_status_label(custom_msg=msg)
            return
        res = self.renderer.mirror_bone(sel, recursive=recursive)
        if res:
            if recursive:
                msg = f"Mirrored branch '{sel.name}' ({len(res)} bone(s)) to opposite side."
            else:
                msg = f"Mirrored {sel.name} -> {res[0].name}."
        else:
            msg = f"No opposite L/R bone found for '{sel.name}'."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_copy_branch_clicked(self) -> None:
        """Copy the selected Guide Pin or Bone hierarchy into the rig clipboard."""
        clip = self.renderer.copy_selected_rig_hierarchy()
        if clip is None:
            msg = "Select a Bone or Guide Pin first to copy its hierarchy."
        else:
            kind_lbl = "Guide Pin" if clip.get("kind") == "guide_subtree" else "Bone"
            msg = f"Copied {kind_lbl} branch '{clip['root']}' ({clip['count']} node(s)). Select a target and Paste."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)
        self._set_autorig_status(msg)

    def _on_rig_paste_branch_clicked(self, mirror: bool = False) -> None:
        """Attach the copied hierarchy as a child branch of the selected Guide Pin or Bone."""
        res = self.renderer.paste_rig_hierarchy(mirror=mirror)
        if res is None:
            if getattr(self.renderer, "_rig_clipboard", None) is None:
                msg = "Rig clipboard is empty — select a Bone or Guide Pin and click 'Copy Branch' first."
            else:
                msg = "Select a target Bone or Guide Pin to attach the copied branch to."
        else:
            if res.get("target_type") == "Bone" and self.active_scene is not None:
                model = self.active_scene.get_model()
                if model is not None:
                    self.check_scene_hierarchy_changes(model=model, force=True)
            mir_txt = "mirrored " if mirror else ""
            msg = f"Pasted {mir_txt}branch ({len(res['created'])} node(s)) under '{res['target']}'."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)
        self._set_autorig_status(msg)

    def _on_rig_recompute_weights_clicked(self) -> None:
        """Rebind and recompute geodesic skinning weights for the active skeleton(s)."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        roots = [sel.root_bone] if isinstance(sel, Bone) else self.renderer._collect_skeleton_roots()
        total = 0
        for root in roots:
            total += root.rebind_skinned_targets(recompute_weights=True, capture_current_mesh=True)
        self.renderer.mark_dirty(reload_geometry=True)
        msg = f"Rebound & recomputed weights on {total} skinned mesh(es)." if total > 0 else "No skinned meshes found to rebind."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_reset_pose_clicked(self) -> None:
        """Reset all bones in the active skeleton(s) to rest pose with Undo/Redo support."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        roots = [sel.root_bone] if isinstance(sel, Bone) else self.renderer._collect_skeleton_roots()
        if not roots:
            msg = "No skeleton found in scene."
            self._update_rig_status_label(custom_msg=msg)
            return
        all_bones = []
        for r in roots:
            all_bones.extend(r.skeleton_bones)
        before_tfs = [(b, b.transform.copy()) for b in all_bones]
        for r in roots:
            r.reset_pose(recursive=True)
        after_tfs = [(b, b.transform.copy()) for b in all_bones]
        if any(a != b for (_, b), (_, a) in zip(before_tfs, after_tfs)) and hasattr(self, "undo_manager") and self.undo_manager is not None:
            def _apply_rig_tfs(pairs):
                for bn, tf in pairs:
                    bn.transform = tf.copy()
                    bn.invalidate_transform_cache()
                self.renderer.update_selected_object_info(rebuild_props=True)
                self.renderer.mark_dirty(reload_geometry=True)
            self.undo_manager.record(
                "Reset Rig Pose",
                lambda p=before_tfs: _apply_rig_tfs(p),
                lambda p=after_tfs: _apply_rig_tfs(p),
            )
        self.renderer.update_selected_object_info(rebuild_props=True)
        self.renderer.mark_dirty(reload_geometry=True)
        msg = f"Reset pose on {len(all_bones)} bone(s)."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _on_rig_align_hinges_clicked(self) -> None:
        """Auto-align local +X hinge axes on the selected hand (all digits) or limb chain."""
        from cad.core.geometry.bone import Bone
        sel = getattr(self.renderer, "selected_object", None)
        if not isinstance(sel, Bone):
            msg = "Select a hand or limb root bone first to align hinges."
            self.status_message = msg
            if dpg.does_item_exist("text_status"):
                dpg.set_value("text_status", msg)
            self._update_rig_status_label(custom_msg=msg)
            return
        deltas = self.renderer.align_bone_hinges(sel)
        moved = sum(1 for v in deltas.values() if abs(v) > 0.1)
        msg = f"Aligned hinges under '{sel.name}' ({moved}/{len(deltas)} bone(s) rolled cleanly)."
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        self._update_rig_status_label(custom_msg=msg)

    def _set_autorig_status(self, msg: str) -> None:
        self.status_message = msg
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", msg)
        if dpg.does_item_exist("text_autorig_status"):
            dpg.set_value("text_autorig_status", msg)

    def _on_autorig_detect_guides_clicked(self) -> None:
        """Auto-detect editable 3D Auto-Rig Guide Pins on the active scene model."""
        model = self.active_scene.get_model() if self.active_scene else None
        if model is None:
            self._set_autorig_status("Load a 3D model first to auto-detect rig guides.")
            return
        fill_missing = bool(dpg.get_value("chk_autorig_fill_missing")) if dpg.does_item_exist("chk_autorig_fill_missing") else False
        label_to_template = {
            "Humanoid (Biped)": "humanoid",
            "Humanoid + 5 Fingers": "humanoid_fingers",
            "Humanoid + Fingers & Toes": "humanoid_full",
            "Quadruped / Horse": "quadruped",
            "Arachnid / Spider": "arachnid",
            "Scorpion": "scorpion",
            "Wyvern / Dragon": "wyvern",
            "Chimera": "chimera",
            "Centaur": "centaur",
            "Four-Armed Biped": "four_armed_biped",
        }
        tpl_label = dpg.get_value("combo_autorig_template") if dpg.does_item_exist("combo_autorig_template") else "Humanoid + 5 Fingers"
        tpl_key = label_to_template.get(str(tpl_label), "humanoid_fingers")
        try:
            guides = self.renderer.auto_detect_rig_guides(
                model,
                detect_fingers=None,
                fill_missing_guides=fill_missing,
                template=tpl_key,
                scene=self.active_scene,
            )
            src = guides.metadata.get("source", "mesh")
            f_cnt = sum(1 for k in guides.pins if k.startswith("finger_") and k.endswith("_0_l"))
            if src == "existing_skeleton":
                msg = (
                    f"Seeded {len(guides.pins)} pins ({f_cnt} fingers/hand) from existing skeleton! "
                    "Drag (W) or Shift+Click to refine, then '2. Build & Skin'."
                )
            else:
                msg = (
                    f"Placed {len(guides.pins)} pins ({f_cnt} fingers/hand) from template '{tpl_key}'. "
                    "Drag (W) or Shift+Click to refine, then '2. Build & Skin'."
                )
        except Exception as e:
            msg = f"Guide detection failed: {e}"
        self._set_autorig_status(msg)

    def _prepare_autorig_build(self) -> Optional[Dict[str, Any]]:
        """Validate model & guides on the main thread and return a snapshot payload for the worker."""
        model = self.active_scene.get_model() if self.active_scene else None
        if model is None:
            self._set_autorig_status("Load a 3D model first to build a rig.")
            return None
        label_to_method = {
            "Geodesic Voxel": "voxel",
            "Bone Heat": "heat",
            "Geodesic Surface": "geodesic",
            "Distance": "distance",
        }
        sel_label = dpg.get_value("combo_autorig_weight_method") if dpg.does_item_exist("combo_autorig_weight_method") else "Geodesic Voxel"
        method = label_to_method.get(str(sel_label), "voxel")

        if getattr(self.renderer, "rig_guides", None) is None:
            try:
                self.renderer.auto_detect_rig_guides(model)
            except Exception as e:
                self._set_autorig_status(f"Guide detection failed: {e}")
                return None

        active_guides = getattr(self.renderer, "rig_guides", None)
        if active_guides is None:
            self._set_autorig_status("No active guide pins. Run '1. Auto Guides' first.")
            return None

        guides_snapshot = copy.deepcopy(active_guides)
        include_fingers = bool(any(k.startswith("finger_") for k in guides_snapshot.pins))
        self._set_autorig_status("Starting Auto-Rig build... (0%)")
        return {
            "model": model,
            "guides": guides_snapshot,
            "method": method,
            "include_fingers": include_fingers,
        }

    @staticmethod
    def _run_autorig_build_worker(
        payload: Dict[str, Any],
        progress_cb: Callable[[float, str], None],
    ) -> Any:
        """Background worker that builds the skeleton and computes skinning weights."""
        from cad.core.rigging.auto_rig import build_rig_from_guides

        return build_rig_from_guides(
            payload["model"],
            payload["guides"],
            weight_method=payload["method"],
            include_fingers=payload["include_fingers"],
            voxel_res=56,
            verify=True,
            progress_cb=progress_cb,
        )

    def _on_autorig_build_progress(self, progress: float, _elapsed_s: float, stage: str) -> None:
        if stage:
            pct = int(round(max(0.0, min(1.0, progress)) * 100.0))
            self._set_autorig_status(f"{stage} ({pct}%)")

    def _on_autorig_build_complete(self, payload: Dict[str, Any], res: Any) -> None:
        target_model = payload["model"]
        method = str(payload["method"])
        self.renderer.apply_built_rig_result(target_model, res, clear_guides=True)
        self.check_scene_hierarchy_changes(model=target_model, force=True)
        out_cnt = len(res.verification.outside_bones) if res.verification is not None else 0
        self._set_autorig_status(
            f"Finished rig: {res.bone_count} bones ({method}, {res.elapsed_seconds:.2f}s) "
            f"— {out_cnt} outside."
        )

    def _on_autorig_build_error(self, _payload: Dict[str, Any], exc: Exception) -> None:
        self._set_autorig_status(f"Auto-Rig build failed: {exc}")

    def _on_autorig_clear_guides_clicked(self) -> None:
        """Clear active Auto-Rig Guide Pins from the viewport."""
        if getattr(self.renderer, "tool_mode", "") in ("place_pin", "add_child_pin", "add_parent_pin"):
            self.renderer.set_tool_mode("translate")
        self.renderer.clear_rig_guides()
        self._set_autorig_status("Cleared Auto-Rig Guide Pins.")

    def _on_autorig_aim_place_toggled(self) -> None:
        """Toggle Aim & Place Pin mode (click any joint on mesh to snap selected pin to entry/exit midpoint)."""
        if getattr(self.renderer, "tool_mode", "") == "place_pin":
            self.renderer.set_tool_mode("translate")
            self._set_autorig_status("Aim & Place mode OFF (Shift+Click still snaps selected pin).")
        else:
            if getattr(self.renderer, "rig_guides", None) is None:
                self._on_autorig_detect_guides_clicked()
            self.renderer.set_tool_mode("place_pin")
            self._set_autorig_status("Aim & Place ON: select a pin, then click any joint on mesh to center it inside.")

    def _on_autorig_add_pin_mode_toggled(self, relation: str = "child") -> None:
        """Toggle Add Child / Add Parent Guide Pin click mode."""
        target_mode = "add_parent_pin" if relation == "parent" else "add_child_pin"
        label = "Add Parent Pin" if relation == "parent" else "Add Child Pin"
        if getattr(self.renderer, "tool_mode", "") == target_mode:
            self.renderer.set_tool_mode("translate")
            self._set_autorig_status(f"{label} mode OFF.")
        else:
            if getattr(self.renderer, "rig_guides", None) is None:
                self._on_autorig_detect_guides_clicked()
            self.renderer.set_tool_mode(target_mode)
            verb = "insert a parent above" if relation == "parent" else "add a child under"
            self._set_autorig_status(f"{label} ON: select a pin, then click on mesh to {verb} it (Esc to exit).")

    def _on_autorig_remove_pin_clicked(self, recursive: bool = False) -> None:
        """Remove the currently selected Auto-Rig Guide Pin (or branch if recursive=True)."""
        removed = self.renderer.remove_selected_guide_pin(recursive=recursive)
        if not removed:
            self._set_autorig_status("Select a Guide Pin first to remove it (Del = pin, Shift+Del = branch).")
            return
        msg = f"Removed {len(removed)} guide pin(s): {', '.join(removed[:3])}{'...' if len(removed) > 3 else ''}."
        self._set_autorig_status(msg)


__all__ = ["RiggingPanelMixin"]
