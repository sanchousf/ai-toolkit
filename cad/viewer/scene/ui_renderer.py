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
FilePickHandler = Callable[[str, str, List[str], bool], Optional[str]]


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


_CALLOUT_STYLES: Dict[str, Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]] = {
    # level -> (bg_rgba, border_rgba, title_rgba, text_rgba)
    "info": ((24, 42, 66, 235), (75, 160, 245, 255), (140, 210, 255, 255), (210, 230, 250, 255)),
    "success": ((20, 54, 36, 235), (65, 210, 125, 255), (120, 250, 165, 255), (200, 245, 215, 255)),
    "warning": ((62, 40, 18, 235), (235, 160, 45, 255), (255, 210, 95, 255), (245, 225, 185, 255)),
    "error": ((68, 22, 26, 235), (240, 75, 80, 255), (255, 120, 120, 255), (255, 200, 200, 255)),
}


def _apply_callout_theme(box_id: Any, level: str) -> None:
    bg_col, border_col, _, _ = _CALLOUT_STYLES.get(level, _CALLOUT_STYLES["info"])
    try:
        with dpg.theme() as theme_id:
            with dpg.theme_component(dpg.mvChildWindow):
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, bg_col)
                dpg.add_theme_color(dpg.mvThemeCol_Border, border_col)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 6)
        dpg.bind_item_theme(box_id, theme_id)
    except Exception:
        pass


def _estimate_callout_height(content: str, title: Optional[str], wrap: int) -> int:
    chars_per_line = max(16, int(max(120, wrap) / 7.2))
    lines = 1 if title else 0
    for para in (content.splitlines() or [""]):
        lines += max(1, (len(para) + chars_per_line - 1) // chars_per_line)
    return int(max(36, lines * 18 + 16))


def _layout_kwargs(node: Dict[str, Any], *, allow_width: bool = True) -> Dict[str, Any]:
    kw: Dict[str, Any] = {}
    if allow_width and node.get("width") is not None:
        kw["width"] = int(node["width"])
    if node.get("indent") is not None and int(node["indent"]) > 0:
        kw["indent"] = int(node["indent"])
    return kw


class SceneUIHandle(dict):
    """
    Backwards-compatible ``dict`` mapping control keys to DearPyGui item IDs,
    augmented with ``sync(params, ui_updates)`` for reactive visibility/enabling
    and live text/progress_bar/combo/callout updates.
    """

    def __init__(self) -> None:
        super().__init__()
        self._reactive_bindings: List[Dict[str, Any]] = []
        self._display_items: Dict[str, Tuple[str, Any]] = {}
        self._callout_items: Dict[str, Dict[str, Any]] = {}
        self._item_types: Dict[str, str] = {}
        self._container_items: Dict[str, Any] = {}
        self._action_rebuilds: Dict[str, bool] = {}
        self._key_items: Dict[str, List[Tuple[str, Any, Optional[Any]]]] = {}

    def register_widget(
        self,
        key: str,
        wtype: str,
        item_id: Any,
        *,
        container_id: Optional[Any] = None,
        rebuild: Optional[bool] = None,
    ) -> None:
        """Register a rendered DearPyGui widget under ``key`` for sync and live updates."""
        k = str(key)
        self[k] = item_id
        self._item_types[k] = str(wtype)
        if container_id is not None:
            self._container_items[k] = container_id
        if rebuild is not None:
            self._action_rebuilds[k] = bool(rebuild)
        self._key_items.setdefault(k, []).append((str(wtype), item_id, container_id))

    def sync_param_values(self, params: Optional[Dict[str, Any]]) -> None:
        """Synchronize all widget instances (including duplicate same-key controls) to ``params``."""
        if not params:
            return
        for p_key, entries in self._key_items.items():
            if p_key not in params:
                continue
            target_val = params[p_key]
            for _wtype, item_id, _cid in entries:
                try:
                    if dpg.does_item_exist(item_id) and dpg.get_value(item_id) != target_val:
                        dpg.set_value(item_id, target_val)
                except Exception:
                    pass

    def action_rebuilds(self, key: str) -> bool:
        """Return whether a button action requests a 3D model rebuild (default True)."""
        return self._action_rebuilds.get(str(key), True)

    def register_callout(
        self,
        key: str,
        box_id: Any,
        text_id: Any,
        title_id: Optional[Any],
        wrap: int,
    ) -> None:
        """Register a rendered callout card so ``set_ui_callout()`` can update it live."""
        self._callout_items[str(key)] = {
            "box_id": box_id,
            "text_id": text_id,
            "title_id": title_id,
            "wrap": int(wrap),
        }
        self[str(key)] = box_id
        self._item_types[str(key)] = "callout"

    def register_binding(
        self,
        item_id: Any,
        *,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
    ) -> None:
        """Register a declarative ``visible_when`` / ``enabled_when`` binding for an item."""
        if visible_when is not None or enabled_when is not None or disabled:
            self._reactive_bindings.append({
                "item_id": item_id,
                "visible_when": visible_when,
                "enabled_when": enabled_when,
                "disabled": bool(disabled),
            })

    def register_display(self, key: str, wtype: str, item_id: Any) -> None:
        """Register a read-only display widget (text or progress bar) for live updates."""
        self._display_items[str(key)] = (wtype, item_id)
        self[str(key)] = item_id
        self._item_types[str(key)] = str(wtype)

    def sync(
        self,
        params: Optional[Dict[str, Any]] = None,
        ui_updates: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Apply ``visible_when``, ``enabled_when``, and imperative code-driven UI updates in-place."""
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
            item_id = self.get(key)
            if item_id is None and key in self._display_items:
                item_id = self._display_items[key][1]
            if item_id is None:
                continue
            vis_id = self._container_items.get(key, item_id)
            wtype = self._item_types.get(key) or upd.get("type")
            try:
                if not dpg.does_item_exist(item_id):
                    continue

                # Generic imperative properties supported across widgets & containers
                if "visible" in upd and dpg.does_item_exist(vis_id):
                    dpg.configure_item(vis_id, show=bool(upd["visible"]))
                if "enabled" in upd:
                    dpg.configure_item(item_id, enabled=bool(upd["enabled"]))
                if "label" in upd:
                    dpg.configure_item(item_id, label=str(upd["label"]))
                if "open" in upd and wtype in ("section", "tree_node"):
                    dpg.set_value(item_id, bool(upd["open"]))

                # Dynamic numeric min/max bounds
                if "min" in upd or "max" in upd:
                    is_int_widget = wtype in ("slider_int", "drag_int", "drag_intx", "input_int")
                    range_kw: Dict[str, Any] = {}
                    if upd.get("min") is not None:
                        range_kw["min_value"] = int(round(float(upd["min"]))) if is_int_widget else float(upd["min"])
                    if upd.get("max") is not None:
                        range_kw["max_value"] = int(round(float(upd["max"]))) if is_int_widget else float(upd["max"])
                    if range_kw:
                        dpg.configure_item(item_id, **range_kw)

                # Dynamic choice lists (combo, listbox, radio_buttons)
                if isinstance(upd.get("items"), list):
                    dpg.configure_item(item_id, items=[str(it) for it in upd["items"]])

                # Widget-specific live content / value updates
                if key in self._callout_items and (
                    "content" in upd or "level" in upd or "title" in upd
                ):
                    cinfo = self._callout_items[key]
                    lvl = str(upd.get("level") or "info").lower()
                    _, _, title_col, text_col = _CALLOUT_STYLES.get(lvl, _CALLOUT_STYLES["info"])
                    new_content = str(upd.get("content", ""))
                    if "content" in upd and dpg.does_item_exist(cinfo["text_id"]):
                        dpg.set_value(cinfo["text_id"], new_content)
                        dpg.configure_item(cinfo["text_id"], color=text_col)
                    new_title = upd.get("title")
                    if cinfo.get("title_id") is not None and dpg.does_item_exist(cinfo["title_id"]):
                        if new_title is not None:
                            dpg.set_value(cinfo["title_id"], str(new_title))
                        dpg.configure_item(cinfo["title_id"], color=title_col)
                    if "level" in upd:
                        _apply_callout_theme(cinfo["box_id"], lvl)
                    if "content" in upd or "title" in upd:
                        dpg.configure_item(
                            cinfo["box_id"],
                            height=_estimate_callout_height(new_content, new_title, cinfo["wrap"]),
                        )
                elif wtype == "text":
                    if "content" in upd:
                        dpg.set_value(item_id, str(upd["content"]))
                    if upd.get("color") is not None:
                        dpg.configure_item(item_id, color=tuple(upd["color"]))
                elif wtype == "progress_bar":
                    if "value" in upd:
                        dpg.set_value(item_id, float(max(0.0, min(1.0, float(upd["value"])))))
                    if "overlay" in upd:
                        dpg.configure_item(item_id, overlay=str(upd["overlay"]))
                elif "value" in upd:
                    dpg.set_value(item_id, upd["value"])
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
    on_file_pick: Optional[FilePickHandler] = None,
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
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "section", sec_id)
                _render_nodes(node.get("children", []), sec_id)

            elif wtype == "group":
                grp_id = dpg.add_group(
                    horizontal=bool(node.get("horizontal", False)),
                    parent=container,
                    **_layout_kwargs(node, allow_width=True),
                )
                _bind_reactive(grp_id, node)
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "group", grp_id)
                grp_children = node.get("children", [])
                if grp_children:
                    _render_nodes(grp_children, grp_id)
                else:
                    # Avoid Dear ImGui empty-group horizontal scrollbar runaway
                    dpg.add_spacer(height=1, parent=grp_id)

            elif wtype == "tree_node":
                tn_id = dpg.add_tree_node(
                    label=str(node.get("label", "")),
                    default_open=bool(node.get("default_open", False)),
                    parent=container,
                    **_layout_kwargs(node, allow_width=False),
                )
                _bind_reactive(tn_id, node)
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "tree_node", tn_id)
                _render_nodes(node.get("children", []), tn_id)

            elif wtype == "tabs":
                tb_id = dpg.add_tab_bar(
                    parent=container,
                    **_layout_kwargs(node, allow_width=False),
                )
                _bind_reactive(tb_id, node)
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "tabs", tb_id)
                _render_nodes(node.get("children", []), tb_id)

            elif wtype == "tab":
                tab_id = dpg.add_tab(
                    label=str(node.get("label", "")),
                    parent=container,
                )
                _bind_reactive(tab_id, node)
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "tab", tab_id)
                _render_nodes(node.get("children", []), tab_id)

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
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, "slider_float", item_id)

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
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, "slider_int", item_id)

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
                    **_layout_kwargs(node),
                }
                if node.get("min") is not None:
                    kwargs["min_value"] = float(node["min"])
                if node.get("max") is not None:
                    kwargs["max_value"] = float(node["max"])
                item_id = dpg.add_drag_float(**kwargs)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "drag_int":
                key = node["key"]
                kwargs_i: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "default_value": int(node.get("default", 0)),
                    "speed": float(node.get("speed", 1.0)),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                    **_layout_kwargs(node),
                }
                if node.get("min") is not None:
                    kwargs_i["min_value"] = int(node["min"])
                if node.get("max") is not None:
                    kwargs_i["max_value"] = int(node["max"])
                item_id = dpg.add_drag_int(**kwargs_i)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "drag_floatx":
                key = node["key"]
                sz = max(2, min(4, int(node.get("size", 3))))
                kw_fx: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "size": sz,
                    "default_value": [float(v) for v in (node.get("default") or [0.0] * sz)][:sz],
                    "speed": float(node.get("speed", 0.5)),
                    "format": str(node.get("format", "%.2f")),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                    **_layout_kwargs(node),
                }
                if node.get("min") is not None:
                    kw_fx["min_value"] = float(node["min"])
                if node.get("max") is not None:
                    kw_fx["max_value"] = float(node["max"])
                item_id = dpg.add_drag_floatx(**kw_fx)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "drag_intx":
                key = node["key"]
                sz = max(2, min(4, int(node.get("size", 3))))
                kw_ix: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "size": sz,
                    "default_value": [int(v) for v in (node.get("default") or [0] * sz)][:sz],
                    "speed": float(node.get("speed", 1.0)),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                    **_layout_kwargs(node),
                }
                if node.get("min") is not None:
                    kw_ix["min_value"] = int(node["min"])
                if node.get("max") is not None:
                    kw_ix["max_value"] = int(node["max"])
                item_id = dpg.add_drag_intx(**kw_ix)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "input_float":
                key = node["key"]
                kw_if: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "default_value": float(node.get("default", 0.0)),
                    "step": float(node.get("step", 1.0)),
                    "format": str(node.get("format", "%.3f")),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                    **_layout_kwargs(node),
                }
                if node.get("min") is not None:
                    kw_if["min_value"] = float(node["min"])
                    kw_if["min_clamped"] = True
                if node.get("max") is not None:
                    kw_if["max_value"] = float(node["max"])
                    kw_if["max_clamped"] = True
                item_id = dpg.add_input_float(**kw_if)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "input_int":
                key = node["key"]
                kw_ii: Dict[str, Any] = {
                    "label": str(node.get("label", key)),
                    "default_value": int(node.get("default", 0)),
                    "step": int(node.get("step", 1)),
                    "callback": _make_param_cb(key, node, bool(node.get("rebuild", True))),
                    "user_data": key,
                    "parent": container,
                    **_layout_kwargs(node),
                }
                if node.get("min") is not None:
                    kw_ii["min_value"] = int(node["min"])
                    kw_ii["min_clamped"] = True
                if node.get("max") is not None:
                    kw_ii["max_value"] = int(node["max"])
                    kw_ii["max_clamped"] = True
                item_id = dpg.add_input_int(**kw_ii)
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "checkbox":
                key = node["key"]
                item_id = dpg.add_checkbox(
                    label=str(node.get("label", key)),
                    default_value=bool(node.get("default", False)),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node, allow_width=False),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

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
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "radio_buttons":
                key = node["key"]
                items = [str(it) for it in node.get("items", [])]
                default_val = str(node.get("default", items[0] if items else ""))
                item_id = dpg.add_radio_button(
                    items=items,
                    label=str(node.get("label", key)),
                    default_value=default_val,
                    horizontal=bool(node.get("horizontal", False)),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node, allow_width=False),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "listbox":
                key = node["key"]
                items = [str(it) for it in node.get("items", [])]
                default_val = str(node.get("default", items[0] if items else ""))
                item_id = dpg.add_listbox(
                    items=items,
                    label=str(node.get("label", key)),
                    default_value=default_val,
                    num_items=max(1, int(node.get("num_items", 5))),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "selectable":
                key = node["key"]
                lbl = str(node.get("label", key))
                sel_kw = _layout_kwargs(node)
                if "width" not in sel_kw:
                    # Dear ImGui Selectable with width=0 uses ContentMax.x, causing an infinite
                    # horizontal scrollbar expansion loop inside indented tree_node / tab containers.
                    sel_kw["width"] = max(140, int(len(lbl) * 7.5) + 24)
                item_id = dpg.add_selectable(
                    label=lbl,
                    default_value=bool(node.get("default", False)),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                    **sel_kw,
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "input_text":
                key = node["key"]
                item_id = dpg.add_input_text(
                    label=str(node.get("label", key)),
                    default_value=str(node.get("default", "")),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", False))),
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, wtype, item_id)

            elif wtype == "file_picker":
                key = node["key"]
                exts = [str(e) for e in (node.get("extensions") or [])]
                rebuild_flag = bool(node.get("rebuild", True))
                lbl = str(node.get("label", key))
                btn_lbl = str(node.get("button_label", "Browse..."))
                default_raw = str(node.get("default", "") or "")
                from pathlib import Path as _Path
                disp_name = _Path(default_raw).name if default_raw else "<No file selected>"

                row_id = dpg.add_group(horizontal=True, parent=container, **_layout_kwargs(node, allow_width=False))
                btn_id = dpg.add_button(label=btn_lbl, user_data=key, parent=row_id)
                name_id = dpg.add_text(f"{lbl}: {disp_name}", color=(185, 210, 235, 255), parent=row_id)

                def _make_picker_cb(
                    _k: str = key,
                    _exts: List[str] = exts,
                    _reb: bool = rebuild_flag,
                    _lbl: str = lbl,
                    _nid: Any = name_id,
                ):
                    def _open_dialog(_s: Any = None, _a: Any = None, _u: Any = None) -> None:
                        dlg_tag = f"scene_file_picker_dlg_{_k}"
                        try:
                            if dpg.does_item_exist(dlg_tag):
                                dpg.delete_item(dlg_tag)

                            def _on_chosen(_ds: Any, app_data: Any) -> None:
                                chosen = ""
                                if isinstance(app_data, dict):
                                    chosen = str(app_data.get("file_path_name") or "")
                                if not chosen:
                                    return
                                if on_file_pick is not None:
                                    staged = on_file_pick(_k, chosen, _exts, _reb)
                                    if staged is not None and dpg.does_item_exist(_nid):
                                        dpg.set_value(_nid, f"{_lbl}: {_Path(chosen).name}")
                                elif on_param_change is not None:
                                    on_param_change(_k, chosen, _reb)
                                    if dpg.does_item_exist(_nid):
                                        dpg.set_value(_nid, f"{_lbl}: {_Path(chosen).name}")

                            with dpg.file_dialog(
                                tag=dlg_tag,
                                label=f"Select {_lbl}",
                                directory_selector=False,
                                show=True,
                                modal=True,
                                callback=_on_chosen,
                                width=640,
                                height=400,
                            ):
                                if _exts:
                                    filt = ",".join(_exts)
                                    wild = " ".join(f"*{e}" for e in _exts)
                                    dpg.add_file_extension(f"Allowed ({wild}){{{filt}}}", color=(120, 240, 175, 255))
                                    for e in _exts:
                                        dpg.add_file_extension(e)
                        except Exception:
                            pass
                    return _open_dialog

                dpg.set_item_callback(btn_id, _make_picker_cb())
                _attach_tooltip(btn_id, node.get("tooltip"))
                _bind_reactive(row_id, node)
                created_items.register_widget(key, "file_picker", btn_id, container_id=row_id)

            elif wtype == "color_edit":
                key = node["key"]
                col = node.get("default", [200, 200, 200, 255])
                item_id = dpg.add_color_edit(
                    label=str(node.get("label", key)),
                    default_value=list(col),
                    callback=_make_param_cb(key, node, bool(node.get("rebuild", True))),
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, "color_edit", item_id)

            elif wtype == "button":
                key = node["key"]
                item_id = dpg.add_button(
                    label=str(node.get("label", key)),
                    callback=_make_button_cb(key),
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, "button", item_id, rebuild=bool(node.get("rebuild", True)))

            elif wtype == "async_button":
                key = node["key"]
                idle_lbl = str(node.get("label", "Apply Changes"))
                busy_tpl = str(node.get("busy_label", "Applying... {percent}%"))
                item_id = dpg.add_button(
                    label=idle_lbl,
                    user_data=key,
                    parent=container,
                    **_layout_kwargs(node),
                )
                dpg.set_item_callback(item_id, _make_async_button_cb(key, item_id, idle_lbl, busy_tpl))
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_widget(key, "async_button", item_id, rebuild=True)

            elif wtype == "text":
                kwargs_t: Dict[str, Any] = {
                    "parent": container,
                    "wrap": int(node.get("wrap", 340)),
                    **_layout_kwargs(node, allow_width=False),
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
                    **_layout_kwargs(node),
                )
                _attach_tooltip(item_id, node.get("tooltip"))
                _bind_reactive(item_id, node)
                created_items.register_display(key, "progress_bar", item_id)

            elif wtype == "callout":
                lvl = str(node.get("level", "info")).lower()
                _, _, title_col, text_col = _CALLOUT_STYLES.get(lvl, _CALLOUT_STYLES["info"])
                content_str = str(node.get("content", ""))
                title_str = node.get("title")
                wrap_w = int(node.get("wrap", 320))
                box_kw: Dict[str, Any] = {
                    "width": int(node["width"]) if node.get("width") is not None else -1,
                    "height": _estimate_callout_height(content_str, title_str, wrap_w),
                    "border": True,
                    "no_scrollbar": True,
                    "no_scroll_with_mouse": True,
                    "parent": container,
                }
                if node.get("indent") is not None and int(node["indent"]) > 0:
                    box_kw["indent"] = int(node["indent"])
                box_id = dpg.add_child_window(**box_kw)
                _apply_callout_theme(box_id, lvl)
                title_id = None
                if title_str:
                    title_id = dpg.add_text(str(title_str), color=title_col, wrap=wrap_w, parent=box_id)
                text_id = dpg.add_text(content_str, color=text_col, wrap=wrap_w, parent=box_id)
                _bind_reactive(box_id, node)
                if node.get("key"):
                    created_items.register_callout(str(node["key"]), box_id, text_id, title_id, wrap_w)

            elif wtype == "separator":
                item_id = dpg.add_separator(parent=container)
                _bind_reactive(item_id, node)
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "separator", item_id)

            elif wtype == "spacer":
                item_id = dpg.add_spacer(height=int(node.get("height", 4)), parent=container)
                _bind_reactive(item_id, node)
                if node.get("key"):
                    created_items.register_widget(str(node["key"]), "spacer", item_id)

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
