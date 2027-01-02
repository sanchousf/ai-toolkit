"""Scene Explorer hierarchy tree, search filter, visibility toggles, and selection sync."""

from __future__ import annotations
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.core.geometry import ObjectGroup
from cad.viewer._compat import dpg
from cad.viewer.icons import get_object_icon
from ..base import PanelSection


class SceneObjectsPanelMixin(PanelSection):
    """Scene Explorer hierarchy tree, search filter, visibility toggles, and selection sync."""
    section_order = 10
    section_headers = {"header_scene_objects": True}

    def build_section_ui(self) -> None:
        self._setup_ui_scene_objects()

    def _setup_ui_scene_objects(self) -> None:
        """Build the Scene Objects hierarchy tree and search filter."""
        with dpg.collapsing_header(label="Scene Objects", default_open=True, tag="header_scene_objects"):
            with dpg.group(horizontal=True):
                dpg.add_input_text(
                    hint="Search objects...",
                    tag="input_filter_scene_objects",
                    callback=self._on_filter_scene_objects_changed,
                    width=284
                )
                dpg.add_button(
                    label="Clear",
                    tag="btn_clear_filter_scene_objects",
                    width=60,
                    callback=self._clear_filter_scene_objects
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Expand All", tag="btn_expand_all_tree", width=112, callback=self._expand_all_tree_nodes)
                dpg.add_button(label="Collapse All", tag="btn_collapse_all_tree", width=112, callback=self._collapse_all_tree_nodes)
                dpg.add_button(label="Deselect", tag="btn_tree_deselect", width=112, callback=self.deselect_object)
            with dpg.child_window(tag="container_scene_objects_tree", height=220, border=True):
                pass

    def compute_scene_hierarchy_fingerprint(self, root: Any) -> Tuple:
        """
        Fast hierarchical fingerprint of the scene graph.
        Captures object identity, name, parent identity, child count, and class type.
        """
        items = []
        visited = set()

        def _walk(node):
            if node is None or id(node) in visited:
                return
            visited.add(id(node))
            pid = id(getattr(node, "_parent", None))
            name = getattr(node, "name", "")
            cls_name = getattr(node, "_sandbox_orig_class", None) or getattr(node, "__class__", type(node)).__name__
            children = getattr(node, "children", [])
            items.append((id(node), name, pid, len(children), cls_name))
            for child in children:
                _walk(child)

        _walk(root)
        return tuple(items)

    def check_scene_hierarchy_changes(self, model: Optional[Any] = None, force: bool = False) -> bool:
        """
        Check if scene graph hierarchy has changed (objects added/removed/reparented/renamed).
        Automatically rebuilds the scene tree UI when changes occur.
        """
        if getattr(self, "_is_rebuilding_tree", False):
            return False

        if model is None:
            if self.active_scene:
                try:
                    model = self.active_scene.get_model()
                except Exception:
                    model = None
            if model is None:
                return False

        curr_model_id = id(model)
        curr_version = getattr(model, "structure_version", 0)

        needs_rebuild = force or (curr_model_id != self._last_model_id) or (curr_version != self._last_structure_version)

        now = time.perf_counter()
        if not needs_rebuild:
            if (now - getattr(self, "_last_tree_check_time", 0.0)) > 0.2:
                self._last_tree_check_time = now
                curr_fp = self.compute_scene_hierarchy_fingerprint(model)
                if curr_fp != self._last_hierarchy_fingerprint:
                    needs_rebuild = True

        if needs_rebuild:
            if not force and (now - getattr(self, "_last_tree_rebuild_time", 0.0)) < 0.15:
                return False
            self._last_tree_rebuild_time = now
            self.rebuild_scene_objects_tree(model)
            return True
        return False

    def rebuild_scene_objects_tree(self, model: Optional[Any] = None) -> None:
        """
        Reconstruct the DearPyGui Scene Objects tree view from the active scene graph model.
        Preserves expanded/collapsed states and current selection.
        """
        if getattr(self, "_is_rebuilding_tree", False):
            return
        if not dpg.does_item_exist("container_scene_objects_tree"):
            return

        self._is_rebuilding_tree = True
        try:
            self._do_rebuild_scene_objects_tree(model)
        finally:
            self._is_rebuilding_tree = False

    def _do_rebuild_scene_objects_tree(self, model: Optional[Any] = None) -> None:
        """Internal worker for constructing the DearPyGui scene objects tree."""
        # 1. Preserve open/collapsed states of existing tree nodes
        for node_id, item_list in list(self._scene_tree_nodes.items()):
            items = item_list if isinstance(item_list, list) else [item_list]
            for item_id in items:
                if dpg.does_item_exist(item_id):
                    try:
                        self._tree_node_open_states[node_id] = bool(dpg.get_value(item_id))
                        break
                    except Exception:
                        pass

        self._scene_tree_items.clear()
        self._scene_tree_nodes.clear()
        self._last_selected_tree_node_id = None
        try:
            dpg.delete_item("container_scene_objects_tree", children_only=True)
        except Exception:
            pass

        if model is None:
            try:
                dpg.add_text("(No active model)", parent="container_scene_objects_tree", color=(150, 150, 150, 255))
                if dpg.does_item_exist("header_scene_objects"):
                    dpg.configure_item("header_scene_objects", label="Scene Objects (0)")
            except Exception:
                pass
            self._last_hierarchy_fingerprint = ()
            self._last_structure_version = 0
            self._last_model_id = -1
            return

        filter_q = self._filter_scene_query.lower().strip()

        def matches_filter(node: Any, path_visited: Optional[Set[int]] = None) -> bool:
            if not filter_q:
                return True
            if path_visited is None:
                path_visited = set()
            if id(node) in path_visited:
                return False
            current_path = path_visited | {id(node)}
            n_name = (getattr(node, "name", "") or "").lower()
            c_name = (getattr(node, "_sandbox_orig_class", None) or getattr(node, "__class__", type(node)).__name__).lower()
            u_data = str(getattr(node, "user_data", "") or "").lower()
            if filter_q in n_name or filter_q in c_name or filter_q in u_data:
                return True
            for ch in getattr(node, "children", []):
                if matches_filter(ch, current_path):
                    return True
            return False

        total_count = [0]

        def _render_node(node: Any, parent_ui_tag: Any, path_visited: Optional[Set[int]] = None) -> None:
            if not dpg.does_item_exist(parent_ui_tag):
                return
            if path_visited is None:
                path_visited = set()
            if id(node) in path_visited:
                return  # Prevent cycle recursion
            current_path = path_visited | {id(node)}

            total_count[0] += 1
            node_id = id(node)
            raw_name = getattr(node, "name", None) or f"Object_{node_id & 0xFFFF}"
            cls_name = getattr(node, "_sandbox_orig_class", None) or getattr(node, "__class__", type(node)).__name__
            icon = get_object_icon(node)
            children = getattr(node, "children", None)
            has_children = bool(children and len(children) > 0)

            if has_children:
                # If searching, auto-expand matching branches; otherwise respect user open states
                if filter_q:
                    default_open = True
                else:
                    default_open = self._tree_node_open_states.get(node_id, True)

                vis_indicator = "" if getattr(node, "visible", True) else " [Hidden]"
                try:
                    tree_node = dpg.add_tree_node(
                        label=f"{icon} {raw_name} [{len(children)}]{vis_indicator}",
                        parent=parent_ui_tag,
                        default_open=default_open
                    )
                except Exception:
                    tree_node = None

                if tree_node is not None and dpg.does_item_exist(tree_node):
                    self._scene_tree_nodes.setdefault(node_id, []).append(tree_node)
                    self._tree_node_open_states[node_id] = default_open

                    # Selectable and visibility toggle for the group itself
                    try:
                        with dpg.group(horizontal=True, parent=tree_node):
                            is_vis = getattr(node, "visible", True)
                            vis_lbl = "👁" if is_vis else "🚫"
                            dpg.add_button(
                                label=vis_lbl,
                                user_data=node,
                                callback=self._on_toggle_node_visibility,
                                width=24,
                            )
                            sel_item = dpg.add_selectable(
                                label=f"↳ Select Group ({raw_name})",
                                user_data=node,
                                callback=self._on_scene_tree_item_clicked
                            )
                        self._scene_tree_items.setdefault(node_id, []).append(sel_item)
                    except Exception:
                        pass

                    for child in children:
                        if filter_q and not matches_filter(child, current_path):
                            continue
                        _render_node(child, tree_node, current_path)
                else:
                    for child in children:
                        if filter_q and not matches_filter(child, current_path):
                            continue
                        _render_node(child, parent_ui_tag, current_path)
            else:
                try:
                    with dpg.group(horizontal=True, parent=parent_ui_tag):
                        is_vis = getattr(node, "visible", True)
                        vis_lbl = "👁" if is_vis else "🚫"
                        dpg.add_button(
                            label=vis_lbl,
                            user_data=node,
                            callback=self._on_toggle_node_visibility,
                            width=24,
                        )
                        sel_item = dpg.add_selectable(
                            label=f"{icon} {raw_name} ({cls_name})",
                            user_data=node,
                            callback=self._on_scene_tree_item_clicked
                        )
                    self._scene_tree_items.setdefault(node_id, []).append(sel_item)
                except Exception:
                    pass

        if filter_q and not matches_filter(model):
            try:
                dpg.add_text(f"No objects match '{self._filter_scene_query}'", parent="container_scene_objects_tree", color=(255, 180, 100, 255))
            except Exception:
                pass
        else:
            _render_node(model, "container_scene_objects_tree")

        self._total_scene_objects = total_count[0]
        header_label = f"Scene Objects ({total_count[0]})"
        if filter_q:
            header_label += f" [Filter: {filter_q}]"
        if dpg.does_item_exist("header_scene_objects"):
            try:
                dpg.configure_item("header_scene_objects", label=header_label)
            except Exception:
                pass

        self._last_hierarchy_fingerprint = self.compute_scene_hierarchy_fingerprint(model)
        self._last_structure_version = getattr(model, "structure_version", 0)
        self._last_model_id = id(model)

        # Sync active selection highlight with current renderer selection
        sel_obj = getattr(self.renderer, "selected_object", None)
        self._sync_scene_tree_selection(sel_obj)

    def _sync_scene_tree_selection(self, selected_obj: Optional[Any] = None) -> None:
        """Highlight the currently selected object in the scene hierarchy tree and un-highlight others."""
        target_id = id(selected_obj) if selected_obj is not None else None

        # O(1) update: un-highlight previous item(s) if different
        if self._last_selected_tree_node_id is not None and self._last_selected_tree_node_id != target_id:
            old_items = self._scene_tree_items.get(self._last_selected_tree_node_id, [])
            if not isinstance(old_items, list):
                old_items = [old_items]
            for old_item in old_items:
                if old_item is not None and dpg.does_item_exist(old_item):
                    try:
                        dpg.set_value(old_item, False)
                    except Exception:
                        pass

        # Highlight newly selected item(s)
        if target_id is not None:
            new_items = self._scene_tree_items.get(target_id, [])
            if not isinstance(new_items, list):
                new_items = [new_items]
            for new_item in new_items:
                if new_item is not None and dpg.does_item_exist(new_item):
                    try:
                        dpg.set_value(new_item, True)
                    except Exception:
                        pass

        self._last_selected_tree_node_id = target_id

        # If an object is selected, ensure all ancestor tree nodes are expanded in the UI
        if selected_obj is not None:
            curr = getattr(selected_obj, "_parent", None)
            while curr is not None:
                p_items = self._scene_tree_nodes.get(id(curr), [])
                if not isinstance(p_items, list):
                    p_items = [p_items]
                for p_item in p_items:
                    if p_item is not None and dpg.does_item_exist(p_item):
                        try:
                            dpg.set_value(p_item, True)
                        except Exception:
                            pass
                self._tree_node_open_states[id(curr)] = True
                curr = getattr(curr, "_parent", None)

    def _on_scene_tree_item_clicked(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Callback when an object or group is clicked in the scene hierarchy tree."""
        if user_data is not None:
            if hasattr(self.renderer, "select_by_object"):
                try:
                    self.renderer.select_by_object(user_data)
                except Exception as e:
                    print(f"[WARN] Failed to select object from scene tree: {e}")
            self._sync_scene_tree_selection(user_data)

    def _on_toggle_node_visibility(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Callback when the visibility toggle button (👁/🚫) is clicked in the Scene Objects tree."""
        if user_data is None:
            return
        self._toggle_object_visibility(user_data)

    def _toggle_object_visibility(self, obj: Any, visible: Optional[bool] = None) -> None:
        """Toggle or set visibility of a scene graph object or group and update renderer and UI."""
        if obj is None:
            return
        old_vis = bool(getattr(obj, "visible", True))
        new_vis = (not old_vis) if visible is None else bool(visible)
        if old_vis == new_vis:
            return
        obj.visible = new_vis

        if hasattr(self, "undo_manager") and self.undo_manager is not None and not self.undo_manager.is_suspended:
            obj_name_rec = getattr(obj, "name", "Object")
            self.undo_manager.record(
                f"{'Show' if new_vis else 'Hide'} {obj_name_rec}",
                lambda o=obj, v=old_vis: self._toggle_object_visibility(o, v),
                lambda o=obj, v=new_vis: self._toggle_object_visibility(o, v),
            )

        if hasattr(self.renderer, "mark_dirty"):
            self.renderer.mark_dirty(reload_geometry=True)

        if hasattr(self.active_scene, "_cached_model"):
            self.active_scene._cached_model = None

        self.on_model_modified()

        if dpg.does_item_exist("prop_obj_visible") and getattr(self.renderer, "selected_object", None) is obj:
            dpg.set_value("prop_obj_visible", new_vis)

        model = self.get_model_safe()
        self.rebuild_scene_objects_tree(model)
        self.update_stats_ui()

        obj_name = getattr(obj, "name", "Object")
        status_txt = "visible" if new_vis else "hidden"
        self.status_message = f"Set '{obj_name}' to {status_txt}."
        if dpg.does_item_exist("text_status"):
            dpg.set_value("text_status", self.status_message)

    def _on_filter_scene_objects_changed(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Filter the scene hierarchy tree when the user types in the search box."""
        self._filter_scene_query = app_data if app_data is not None else ""
        model = self.get_model_safe()
        self.rebuild_scene_objects_tree(model)

    def _clear_filter_scene_objects(self) -> None:
        """Clear the filter search box and restore full hierarchy tree."""
        self._filter_scene_query = ""
        if dpg.does_item_exist("input_filter_scene_objects"):
            try:
                dpg.set_value("input_filter_scene_objects", "")
            except Exception:
                pass
        model = self.get_model_safe()
        self.rebuild_scene_objects_tree(model)

    def _expand_all_tree_nodes(self) -> None:
        """Expand all tree nodes in the hierarchy tree."""
        for node_id, item_id in list(self._scene_tree_nodes.items()):
            if dpg.does_item_exist(item_id):
                try:
                    dpg.set_value(item_id, True)
                except Exception:
                    pass
            self._tree_node_open_states[node_id] = True

    def _collapse_all_tree_nodes(self) -> None:
        """Collapse all tree nodes in the hierarchy tree."""
        for node_id, item_id in list(self._scene_tree_nodes.items()):
            if dpg.does_item_exist(item_id):
                try:
                    dpg.set_value(item_id, False)
                except Exception:
                    pass
            self._tree_node_open_states[node_id] = False


__all__ = ["SceneObjectsPanelMixin"]
