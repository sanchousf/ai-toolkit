"""Scene parameter snapshotting, UI tweak instrumentation, and safe UI setup."""

from __future__ import annotations
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
from cad.scene import BaseScene
from cad.viewer._compat import dpg


class SceneParamsMixin:
    """Scene parameter snapshotting, UI tweak instrumentation, and safe UI setup."""

    @staticmethod
    def _snapshot_scene_params(scene: Any) -> Dict[str, Any]:
        """Capture a baseline copy of scalar/serializable scene parameters."""
        if scene is None or not hasattr(scene, "get_params"):
            return {}
        try:
            params = scene.get_params()
            return dict(params) if isinstance(params, dict) else {}
        except Exception:
            return {}

    def _record_modified_scene_params(self) -> None:
        """Record any scene parameters that differ from their post-setup baseline."""
        bridge = getattr(self, "bridge", None)
        scene = getattr(self, "active_scene", None)
        if bridge is None or scene is None:
            return
        baseline = getattr(self, "_scene_initial_params", {})
        current = self._snapshot_scene_params(scene)
        scene_key = str(getattr(scene, "name", None) or getattr(self, "active_scene_name", None) or "scene")
        for k, v in current.items():
            if k not in baseline or baseline[k] != v:
                try:
                    bridge.record_tweak(scene_key, str(k), v)
                except Exception:
                    pass

    def _instrument_scene_ui_tweaks(self, scene: Any, parent_tag: str) -> None:
        """Wrap DearPyGui value-widget callbacks under parent_tag so custom UI tweaks are recorded."""
        if getattr(self, "bridge", None) is None or not dpg.does_item_exist(parent_tag):
            return
        scene_key = str(getattr(scene, "name", None) or getattr(self, "active_scene_name", None) or "scene")
        queue = [parent_tag]
        visited = set()
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            try:
                children = dpg.get_item_children(node, 1)
            except Exception:
                continue
            if not isinstance(children, (list, tuple)):
                continue
            for item in children:
                queue.append(item)
                try:
                    info = dpg.get_item_info(item)
                    if isinstance(info, dict) and "mvButton" in str(info.get("type", "")):
                        continue
                    val = dpg.get_value(item)
                    if val is None:
                        continue
                    cfg = dpg.get_item_configuration(item)
                    if not isinstance(cfg, dict):
                        continue
                except Exception:
                    continue

                ud = cfg.get("user_data")
                lbl = cfg.get("label")
                if isinstance(ud, str) and ud.strip():
                    param_name = ud.strip()
                elif isinstance(lbl, str) and lbl.strip():
                    param_name = lbl.strip()
                else:
                    param_name = str(item)

                orig_cb = cfg.get("callback")

                def _make_tweak_cb(cb, p_name):
                    def _wrapped(sender, app_data, user_data=None):
                        if cb is not None:
                            try:
                                cb(sender, app_data, user_data)
                            except TypeError:
                                try:
                                    cb(sender, app_data)
                                except TypeError:
                                    cb()
                        b = getattr(self, "bridge", None)
                        if b is not None:
                            rec_val = app_data
                            if rec_val is None:
                                try:
                                    rec_val = dpg.get_value(sender)
                                except Exception:
                                    rec_val = None
                            if rec_val is not None:
                                b.record_tweak(scene_key, p_name, rec_val)
                    return _wrapped

                try:
                    dpg.set_item_callback(item, _make_tweak_cb(orig_cb, param_name))
                except Exception:
                    pass

    def _safe_setup_ui(self, scene: BaseScene, parent_tag: str) -> None:
        """Safely execute scene setup_ui (declarative SceneUI or legacy DPG) without crashing CAD."""
        try:
            use_declarative = (
                hasattr(scene, "get_ui_spec")
                or (hasattr(scene, "_uses_declarative_ui") and scene._uses_declarative_ui())
            )
            if use_declarative:
                from cad.viewer.scene.ui_renderer import SceneUIHandle, render_scene_ui
                spec = scene.get_ui_spec() if hasattr(scene, "get_ui_spec") else scene.build_ui_spec()
                scene_key = str(getattr(scene, "name", None) or getattr(self, "active_scene_name", None) or "scene")

                ui_handle_box: List[Optional[SceneUIHandle]] = [None]

                def _sync_widgets_from_scene() -> None:
                    hud_mgr = getattr(self, "_scene_hud_manager", None)
                    if hasattr(scene, "consume_ui_dirty") and scene.consume_ui_dirty():
                        if dpg.does_item_exist(parent_tag):
                            dpg.delete_item(parent_tag, children_only=True)
                            self._safe_setup_ui(scene, parent_tag)
                        return
                    handle = ui_handle_box[0]
                    if handle is None:
                        return
                    cur = self._snapshot_scene_params(scene)
                    handle.sync_param_values(cur)
                    ui_updates = scene.get_ui_updates() if hasattr(scene, "get_ui_updates") else {}
                    handle.sync(cur, ui_updates)
                    if hud_mgr is not None:
                        hud_mgr.sync(cur, ui_updates)
                        if hasattr(self, "renderer"):
                            self.renderer.mark_dirty(reload_geometry=False)

                def _on_params_batch(updates_dict: Dict[str, Any], rebuild: bool) -> None:
                    if not updates_dict:
                        return
                    was_anim = bool(getattr(scene, "is_animated", False))
                    scene.apply_params(updates_dict, rebuild=rebuild)
                    _sync_widgets_from_scene()
                    b = getattr(self, "bridge", None)
                    if b is not None:
                        for k_i, v_i in updates_dict.items():
                            try:
                                b.record_tweak(scene_key, str(k_i), v_i)
                            except Exception:
                                pass
                    if rebuild or bool(getattr(scene, "is_animated", False)) != was_anim:
                        delta_only = bool(getattr(scene, "last_update_was_delta", False))
                        self.on_model_modified(delta_only=delta_only)

                def _on_param(key: str, val: Any, rebuild: bool) -> None:
                    _on_params_batch({key: val}, rebuild)

                def _on_action(key: str) -> None:
                    handle = ui_handle_box[0]
                    hud_mgr = getattr(self, "_scene_hud_manager", None)
                    hud_reb = hud_mgr.action_rebuilds(key) if hud_mgr is not None else None
                    if hud_reb is not None:
                        should_rebuild = hud_reb
                    else:
                        should_rebuild = handle.action_rebuilds(key) if handle is not None else True
                    try:
                        res = scene.invoke_action(key, rebuild=should_rebuild)  # type: ignore[call-arg]
                    except TypeError:
                        res = scene.invoke_action(key)
                    _sync_widgets_from_scene()
                    if should_rebuild or res is not None:
                        delta_only = bool(getattr(scene, "last_update_was_delta", False))
                        self.on_model_modified(delta_only=delta_only)

                def _on_async_action(key: str, progress_cb: Callable[[Optional[float], Optional[str]], None]) -> None:
                    from cad.scene.base import bind_scene_progress_callback
                    with bind_scene_progress_callback(progress_cb):
                        scene.invoke_action(key)

                def _on_async_complete() -> None:
                    _sync_widgets_from_scene()
                    self.on_model_modified()

                def _on_file_pick(key: str, chosen_path: str, allowed_exts: List[str], rebuild: bool) -> Optional[str]:
                    from pathlib import Path as _Path
                    import tempfile as _tempfile
                    from cad.scene.ui import stage_file_for_scene

                    staging_dir = (
                        scene.get_file_picker_staging_dir()
                        if hasattr(scene, "get_file_picker_staging_dir")
                        else None
                    )
                    if staging_dir is None:
                        staging_dir = _Path(_tempfile.mkdtemp(prefix="cad_picked_"))
                    try:
                        staged = stage_file_for_scene(
                            chosen_path,
                            key,
                            dest_dir=staging_dir,
                            allowed_extensions=allowed_exts,
                        )
                    except Exception as exc:
                        self.status_message = f"File picker rejected '{_Path(chosen_path).name}': {exc}"
                        if dpg.does_item_exist("text_status"):
                            dpg.set_value("text_status", self.status_message)
                            dpg.configure_item("text_status", color=(255, 110, 90, 255))
                        return None
                    _on_param(key, str(staged), rebuild)
                    return str(staged)

                init_params = self._snapshot_scene_params(scene)
                init_updates = scene.get_ui_updates() if hasattr(scene, "get_ui_updates") else {}
                ui_handle_box[0] = render_scene_ui(
                    spec,
                    parent_tag,
                    on_param_change=_on_param,
                    on_action=_on_action,
                    on_async_action=_on_async_action,
                    on_async_complete=_on_async_complete,
                    on_file_pick=_on_file_pick,
                    initial_params=init_params,
                    initial_ui_updates=init_updates,
                )
                hud_mgr = getattr(self, "_scene_hud_manager", None)
                if hud_mgr is not None:
                    hud_mgr.build(
                        spec.get("hud") or [],
                        viewport_tag="viewport_container",
                        on_param_change=_on_param,
                        on_params_change=_on_params_batch,
                        on_action=_on_action,
                        on_async_action=_on_async_action,
                        on_async_complete=_on_async_complete,
                        on_file_pick=_on_file_pick,
                        initial_params=init_params,
                        initial_ui_updates=init_updates,
                    )
                    if hasattr(self, "renderer"):
                        self.renderer.mark_dirty(reload_geometry=False)
                self._scene_initial_params = self._snapshot_scene_params(scene)
            else:
                hud_mgr = getattr(self, "_scene_hud_manager", None)
                if hud_mgr is not None:
                    hud_mgr.clear()
                scene.setup_ui(parent_tag, self.on_model_modified)
                self._scene_initial_params = self._snapshot_scene_params(scene)
                self._instrument_scene_ui_tweaks(scene, parent_tag)

            # Prevent Dear ImGui empty-group horizontal scrollbar feedback loop when a scene defines no controls
            if dpg.does_item_exist(parent_tag):
                children = dpg.get_item_children(parent_tag, 1) or []
                if not children:
                    dpg.add_text("(No scene controls)", parent=parent_tag, color=(140, 150, 170, 255))
        except Exception as e:
            from cad.core.common.errors import CADUIError, extract_location_from_exc
            loc = extract_location_from_exc(e)
            ui_err = CADUIError(
                code=302,
                title=f"Scene '{getattr(self, 'active_scene_name', 'current')}' setup_ui() failed",
                message=str(e),
                location=loc,
                hint="Check DearPyGui widget parameters and ensure callbacks do not raise unhandled exceptions.",
                original_exc=e,
            )
            self._last_error = ui_err.to_dict()
            if getattr(self, "bridge", None) is not None:
                self.bridge.set_last_error(self._last_error)

            import traceback
            tb = traceback.format_exc()
            if getattr(self, "debug", False):
                print(ui_err.format_diagnostic(show_traceback=True), file=sys.stderr)
            else:
                print(f"[ERROR] Scene '{getattr(self, 'active_scene_name', 'current')}' setup_ui() crashed: {e}\n{tb}")

            if dpg.does_item_exist(parent_tag):
                dpg.add_text("⚠️ Scene UI Setup Failed", parent=parent_tag, color=(255, 90, 90, 255))
                dpg.add_text(f"Error: {e}", parent=parent_tag, color=(255, 180, 180, 255), wrap=340)
                with dpg.collapsing_header(label="Show Traceback", parent=parent_tag, default_open=False):
                    dpg.add_text(tb, color=(200, 200, 200, 255), wrap=340)


__all__ = ["SceneParamsMixin"]
