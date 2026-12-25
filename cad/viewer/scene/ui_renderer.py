"""
Trusted host-side renderer for declarative ``SceneUI`` specifications.

Takes a validated JSON-serializable ``SceneUI`` dictionary (produced either in-process
or by a sandboxed scene worker) and materializes native DearPyGui widgets inside the
viewer's Scene Controls panel.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from cad.scene.ui import SceneUI
from cad.viewer._compat import dpg


ParamChangeHandler = Callable[[str, Any, bool], None]
ActionHandler = Callable[[str], None]
AsyncActionHandler = Callable[[str, Callable[[Optional[float], Optional[str]], None]], None]


def _format_busy_label(template: str, progress: float, elapsed: float, stage: str) -> str:
    clamped = float(max(0.0, min(1.0, progress)))
    percent = int(round(clamped * 100.0))
    try:
        return str(template).format(
            percent=percent,
            pct=percent,
            progress=clamped,
            elapsed=elapsed,
            time=elapsed,
            stage=stage,
        )
    except Exception:
        return f"Applying... {percent}%"


def _attach_tooltip(item_id: Any, tooltip: Optional[str]) -> None:
    if not tooltip:
        return
    try:
        with dpg.tooltip(item_id):
            dpg.add_text(str(tooltip), wrap=320)
    except Exception:
        pass


class SceneUIHandle(dict):
    """
    Backwards-compatible ``dict`` mapping control keys to DearPyGui item IDs,
    augmented with ``sync(params, ui_updates)`` for reactive visibility/enabling
    and live text/progress_bar/combo updates.
    """

    def __init__(self) -> None:
        super().__init__()
        self._reactive_bindings: List[Dict[str, Any]] = []
        self._display_items: Dict[str, Tuple[str, Any]] = {}

    def register_binding(
        self,
        item_id: Any,
        *,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
    ) -> None:
        if visible_when is not None or enabled_when is not None or disabled:
            self._reactive_bindings.append({
                "item_id": item_id,
                "visible_when": visible_when,
                "enabled_when": enabled_when,
                "disabled": bool(disabled),
            })

    def register_display(self, key: str, wtype: str, item_id: Any) -> None:
        self._display_items[str(key)] = (wtype, item_id)
        self[str(key)] = item_id

    def sync(
        self,
        params: Optional[Dict[str, Any]] = None,
        ui_updates: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Apply ``visible_when``, ``enabled_when``, and live display updates in-place."""
        p = params or {}
        for binding in self._reactive_bindings:
            item_id = binding["item_id"]
            try:
                if not dpg.does_item_exist(item_id):
                    continue
                if binding["visible_when"] is not None:
                    show_val = SceneUI.evaluate_condition(binding["visible_when"], p)
                    dpg.configure_item(item_id, show=show_val)
                if binding["enabled_when"] is not None:
                    en_val = (not binding["disabled"]) and SceneUI.evaluate_condition(binding["enabled_when"], p)
                    dpg.configure_item(item_id, enabled=en_val)
                elif binding["disabled"]:
                    dpg.configure_item(item_id, enabled=False)
            except Exception:
                pass

        if not ui_updates:
            return
        for key, upd in ui_updates.items():
            if not isinstance(upd, dict):
                continue
            utype = upd.get("type")
            item_id = self.get(key)
            if item_id is None and key in self._display_items:
                item_id = self._display_items[key][1]
            if item_id is None:
                continue
            try:
                if not dpg.does_item_exist(item_id):
                    continue
                if utype == "text":
                    if "content" in upd:
                        dpg.set_value(item_id, str(upd["content"]))
                    if upd.get("color") is not None:
                        dpg.configure_item(item_id, color=tuple(upd["color"]))
                elif utype == "progress_bar":
                    if "value" in upd:
                        dpg.set_value(item_id, float(max(0.0, min(1.0, float(upd["value"])))))
                    if "overlay" in upd:
                        dpg.configure_item(item_id, overlay=str(upd["overlay"]))
                elif utype == "combo":
                    if isinstance(upd.get("items"), list):
                        dpg.configure_item(item_id, items=[str(it) for it in upd["items"]])
                    if "value" in upd:
                        dpg.set_value(item_id, str(upd["value"]))
            except Exception:
                pass


def render_scene_ui(
    spec: Dict[str, Any],
    parent_tag: str,
    *,
    on_param_change: Optional[ParamChangeHandler] = None,
    on_action: Optional[ActionHandler] = None,
    on_async_action: Optional[AsyncActionHandler] = None,
    on_async_complete: Optional[Callable[[], None]] = None,
    initial_params: Optional[Dict[str, Any]] = None,
    initial_ui_updates: Optional[Dict[str, Dict[str, Any]]] = None,
) -> SceneUIHandle:
    """
    Validate and render a ``SceneUI`` spec dictionary into ``parent_tag``.

    Returns:
        :class:`SceneUIHandle` (``dict`` subclass mapping keys to DearPyGui item IDs)
        with ``.sync(params, ui_updates)`` for reactive visibility/enabling & live updates.
    """
    validated = SceneUI.validate_spec(spec)
    controls = validated.get("controls", [])
    created_items = SceneUIHandle()
    busy_flags: Dict[str, bool] = {}

    def _make_param_cb(key: str, param_spec: Dict[str, Any], rebuild: bool):
        def _cb(sender: Any, app_data: Any, user_data: Any = None) -> None:
            val = app_data
            try:
                val = SceneUI.coerce_param_value(param_spec, val)
            except Exception:
                pass
            if on_param_change is not None:
                on_param_change(key, val, rebuild)
        return _cb

    def _make_button_cb(key: str):
        def _cb(sender: Any, app_data: Any = None, user_data: Any = None) -> None:
            if on_action is not None:
                on_action(key)
        return _cb

    def _make_async_button_cb(key: str, item_id: Any, idle_label: str, busy_tpl: str):
        def _configure_btn(lbl: str, enabled: bool) -> None:
            try:
                if dpg.does_item_exist(item_id):
                    dpg.configure_item(item_id, label=lbl, enabled=enabled)
            except Exception:
                pass

        def _cb(sender: Any, app_data: Any = None, user_data: Any = None) -> None:
            if busy_flags.get(key, False):
                return
            busy_flags[key] = True
            t0 = time.perf_counter()
            state: Dict[str, Any] = {"pct": 0.0, "stage": ""}
            stop_event = threading.Event()
            _configure_btn(_format_busy_label(busy_tpl, 0.0, 0.0, ""), False)

            def _progress_cb(progress: Optional[float] = None, stage: Optional[str] = None) -> None:
                if progress is not None:
                    state["pct"] = float(max(0.0, min(1.0, progress)))
                if stage is not None:
                    state["stage"] = str(stage)
                _configure_btn(
                    _format_busy_label(busy_tpl, state["pct"], time.perf_counter() - t0, state["stage"]),
                    False,
                )

            def _ticker() -> None:
                while not stop_event.wait(0.25):
                    _configure_btn(
                        _format_busy_label(busy_tpl, state["pct"], time.perf_counter() - t0, state["stage"]),
                        False,
                    )

            def _worker() -> None:
                ticker = threading.Thread(target=_ticker, daemon=True)
                ticker.start()
                try:
                    if on_async_action is not None:
                        on_async_action(key, _progress_cb)
                    elif on_action is not None:
                        on_action(key)
                finally:
                    stop_event.set()

                def _finish(_s: Any = None, _a: Any = None, _u: Any = None) -> None:
                    try:
                        if on_async_complete is not None:
                            on_async_complete()
                    finally:
                        busy_flags[key] = False
                        _configure_btn(idle_label, True)

                try:
                    if hasattr(dpg, "set_frame_callback") and hasattr(dpg, "get_frame_count"):
                        dpg.set_frame_callback(dpg.get_frame_count() + 1, _finish)
                    else:
                        _finish()
                except Exception:
                    _finish()

            threading.Thread(target=_worker, daemon=True).start()

        return _cb

    def _bind_reactive(item_id: Any, node: Dict[str, Any]) -> None:
        created_items.register_binding(
            item_id,
            visible_when=node.get("visible_when"),
            enabled_when=node.get("enabled_when"),
            disabled=bool(node.get("disabled", False)),
        )

    def _render_nodes(nodes: List[Dict[str, Any]], container: Any) -> None:
        for node in nodes:
            wtype = node["type"]
            if wtype == "section":
                sec_id = dpg.add_collapsing_header(
                    label=str(node.get("label", "")),
                    default_open=bool(node.get("default_open", True)),
                    parent=container,
                )
                _bind_reactive(sec_id, node)
                _render_nodes(node.get("children", []), sec_id)

            elif wtype == "group":
                grp_id = dpg.add_group(
                    horizontal=bool(node.get("horizontal", False)),
                    parent=container,
                )
                _bind_reactive(grp_id, node)
                grp_children = node.get("children", [])
                if grp_children:
                    _render_nodes(grp_children, grp_id)
                else:
                    # Avoid Dear ImGui empty-group horizontal scrollbar runaway
                    dpg.add_spacer(height=1, parent=grp_id)

            elif wtype == "slider_float":
                key = node["key"]
                item_id = dpg.add_slider_float(
                    label=str(node.get("label", key)),
                    default_value=float(node.get("default", 0.0)),
                    min_value=float(node.get("min", 0.0)),
                    max_value=float(node.get("max", 100.0)),
                    format=str(node.get("format", "%.2f")),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "slider_int":
                key = node["key"]
                item_id = dpg.add_slider_int(
                    label=str(node.get("label", key)),
                    default_value=int(node.get("default", 0)),
                    min_value=int(node.get("min", 0)),
                    max_value=int(node.get("max", 100)),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "drag_float":
                key = node["key"]
                kwargs: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "default_value": float(node.get("default", 0.0)),
                    "speed": float(node.get("speed", 0.5)),
                    "format": str(node.get("format", "%.2f")),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                }
                if node.get("min") is not None:
                    kwargs["min_value"] = float(node["min"])
                if node.get("max") is not None:
                    kwargs["max_value"] = float(node["max"])
                item_id = dpg.add_drag_float(**kwargs)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "drag_int":
                key = node["key"]
                kwargs_i: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "default_value": int(node.get("default", 0)),
                    "speed": float(node.get("speed", 1.0)),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                }
                if node.get("min") is not None:
                    kwargs_i["min_value"] = int(node["min"])
                if node.get("max") is not None:
                    kwargs_i["max_value"] = int(node["max"])
                item_id = dpg.add_drag_int(**kwargs_i)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "checkbox":
                key = node["key"]
                item_id = dpg.add_checkbox(
                    label=str(node.get("label", key)),
                    default_value=bool(node.get("default", False)),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "combo":
                key = node["key"]
                items = [str(it) for it in node.get("items", [])]
                default_val = str(node.get("default", items[0] if items else ""))
                item_id = dpg.add_combo(
                    label=str(node.get("label", key)),
                    items=items,
                    default_value=default_val,
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "input_text":
                key = node["key"]
                item_id = dpg.add_input_text(
                    label=str(node.get("label", key)),
                    default_value=str(node.get("default", "")),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", False))),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "color_edit":
                key = node["key"]
                col = node.get("default", [200, 200, 200, 255])
                item_id = dpg.add_color_edit(
                    label=str(node.get("label", key)),
                    default_value=list(col),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "button":
                key = node["key"]
                item_id = dpg.add_button(
                    label=str(node.get("label", key)),
                    callback=_make_button_cb(key),
                    user_data=key,
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "async_button":
                key = node["key"]
                idle_lbl = str(node.get("label", "Apply Changes"))
                busy_tpl = str(node.get("busy_label", "Applying... {percent}%"))
                item_id = dpg.add_button(
                    label=idle_lbl,
                    user_data=key,
                    parent=container,
                )
                dpg.set_item_callback(item_id, _make_async_button_cb(key, item_id, idle_lbl, busy_tpl))
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items[key] = item_id

            elif wtype == "text":
                kwargs_t: Dict[str, Any] = {
                    "parent": container,
                    "wrap": int(node.get("wrap", 340)),
                }
                if node.get("color") is not None:
                    kwargs_t["color"] = tuple(node["color"])
                item_id = dpg.add_text(str(node.get("content", "")), **kwargs_t)
                _bind_reactive(item_id, node)
                if node.get("key"):
                    created_items.register_display(str(node["key"]), "text", item_id)

            elif wtype == "progress_bar":
                key = node["key"]
                item_id = dpg.add_progress_bar(
                    default_value=float(max(0.0, min(1.0, float(node.get("default", 0.0))))),
                    overlay=str(node.get("overlay", "")),
                    parent=container,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_display(key, "progress_bar", item_id)

            elif wtype == "separator":
                item_id = dpg.add_separator(parent=container)
                _bind_reactive(item_id, node)

            elif wtype == "spacer":
                item_id = dpg.add_spacer(height=int(node.get("height", 4)), parent=container)
                _bind_reactive(item_id, node)

    _render_nodes(controls, parent_tag)
    # Apply initial reactive conditions & live updates immediately
    eff_params: Dict[str, Any] = {
        k: p_spec.get("default")
        for k, p_spec in (validated.get("params") or {}).items()
    }
    if initial_params:
        eff_params.update(initial_params)
    created_items.sync(eff_params, initial_ui_updates)
    return created_items


__all__ = ["SceneUIHandle", "render_scene_ui"]
