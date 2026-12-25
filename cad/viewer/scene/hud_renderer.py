"""
Trusted host-side renderer for custom Scene HUD overlays.

Supports three categories of declarative, sandbox-safe HUD elements declared via
``SceneUI``:
1. Screen-space interactive/read-only floating panels (``ui.hud_panel``)
2. 3D world-space interactive/read-only cards pinned to ``(x, y, z)`` (``ui.world_hud``)
3. Lightweight 60 FPS drawlist overlays (``ui.hud_badge``, ``ui.hud_line``, ``ui.hud_marker``)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from cad.scene.ui import SceneUI
from cad.viewer._compat import dpg
from cad.viewer.scene.ui_renderer import (
    ActionHandler,
    AsyncActionHandler,
    FilePickHandler,
    ParamChangeHandler,
    SceneUIHandle,
    render_scene_ui,
)


def _estimate_hud_panel_height(children: List[Dict[str, Any]], has_title: bool) -> int:
    """Estimate compact default height for an auto-sized floating HUD panel."""
    rows = 1 if has_title else 0

    def _count(nodes: List[Dict[str, Any]]) -> int:
        total = 0
        for n in nodes:
            wt = n.get("type", "")
            if wt in ("group",):
                if n.get("horizontal"):
                    total += 1
                else:
                    total += max(1, _count(n.get("children", [])))
            elif wt in ("section", "tree_node", "tabs", "tab"):
                total += 1 + _count(n.get("children", []))
            elif wt == "listbox":
                total += max(2, int(n.get("num_items", 4)))
            elif wt == "callout":
                total += 3
            elif wt in ("separator", "spacer"):
                total += 0
            else:
                total += 1
        return total

    rows += max(1, _count(children))
    return int(max(46, min(420, rows * 28 + 22)))


def _apply_hud_panel_theme(panel_id: Any, bg_alpha: int = 210, accent_color: Optional[List[int]] = None) -> None:
    """Style a floating HUD overlay child_window with translucent dark glass + rounded border."""
    border_col = tuple(accent_color[:3]) + (210,) if accent_color and len(accent_color) >= 3 else (70, 115, 165, 210)
    try:
        with dpg.theme() as theme_id:
            with dpg.theme_component(dpg.mvChildWindow):
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (18, 22, 30, int(max(40, min(255, bg_alpha)))))
                dpg.add_theme_color(dpg.mvThemeCol_Border, border_col)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 7)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 8)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 5)
        dpg.bind_item_theme(panel_id, theme_id)
    except Exception:
        pass


def _estimate_text_width(text: str, size: float = 12.0) -> float:
    return max(12.0, float(len(text)) * (size * 0.56))


class SceneHUDManager:
    """
    Manages all custom screen-space and 3D world-space HUD overlays for the active scene.
    """

    def __init__(self) -> None:
        self._panels: List[Dict[str, Any]] = []
        self._draw_items: List[Dict[str, Any]] = []
        self._last_params: Dict[str, Any] = {}
        self._last_ui_updates: Dict[str, Dict[str, Any]] = {}
        self._viewport_tag: str = "viewport_container"
        self._panel_rects: List[Tuple[float, float, float, float]] = []

    @property
    def has_elements(self) -> bool:
        return bool(self._panels or self._draw_items)

    def clear(self) -> None:
        """Destroy all floating HUD overlay widgets and reset state."""
        for p in self._panels:
            pid = p.get("panel_id")
            if pid is not None:
                try:
                    if dpg.does_item_exist(pid):
                        dpg.delete_item(pid)
                except Exception:
                    pass
        self._panels.clear()
        self._draw_items.clear()
        self._panel_rects.clear()

    def iter_handles(self) -> List[SceneUIHandle]:
        """Return all child ``SceneUIHandle`` instances inside floating interactive HUD panels."""
        out: List[SceneUIHandle] = []
        for p in self._panels:
            h = p.get("handle")
            if h is not None:
                out.append(h)
        return out

    def action_rebuilds(self, key: str) -> Optional[bool]:
        """Look up ``rebuild`` flag for a button declared inside a floating HUD panel."""
        for p in self._panels:
            h: Optional[SceneUIHandle] = p.get("handle")
            if h is not None and key in h._action_rebuilds:
                return h.action_rebuilds(key)
        return None

    def build(
        self,
        hud_spec: List[Dict[str, Any]],
        viewport_tag: str = "viewport_container",
        *,
        on_param_change: Optional[ParamChangeHandler] = None,
        on_action: Optional[ActionHandler] = None,
        on_async_action: Optional[AsyncActionHandler] = None,
        on_async_complete: Optional[Callable[[], None]] = None,
        on_file_pick: Optional[FilePickHandler] = None,
        initial_params: Optional[Dict[str, Any]] = None,
        initial_ui_updates: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Materialize floating interactive HUD panels and register 60 FPS drawlist HUD primitives."""
        self.clear()
        self._viewport_tag = viewport_tag
        self._last_params = dict(initial_params or {})
        self._last_ui_updates = dict(initial_ui_updates or {})

        if not hud_spec:
            return

        has_vp = False
        try:
            has_vp = bool(dpg.does_item_exist(viewport_tag))
        except Exception:
            has_vp = False

        for node in hud_spec:
            if not isinstance(node, dict):
                continue
            wtype = node.get("type")
            if wtype in ("hud_panel", "world_hud"):
                if not has_vp:
                    # Headless / non-viewport render: still keep metadata for unit tests
                    self._panels.append({
                        "type": wtype,
                        "spec": dict(node),
                        "key": node.get("key"),
                        "panel_id": None,
                        "title_id": None,
                        "handle": None,
                        "width": int(node.get("width", 220)),
                        "height": int(node.get("height") or _estimate_hud_panel_height(node.get("children", []), bool(node.get("title")))),
                        "visible": True,
                        "position": list(node["position"]) if wtype == "world_hud" else None,
                        "color": list(node["color"]) if node.get("color") else None,
                    })
                    continue

                w = int(node.get("width", 240 if wtype == "hud_panel" else 210))
                children = list(node.get("children") or [])
                title_str = node.get("title")
                expanded_h = int(node["height"]) if node.get("height") is not None else _estimate_hud_panel_height(children, bool(title_str))
                is_collapsible = bool(title_str and node.get("collapsible", True))
                default_open = bool(node.get("default_open", True))
                collapsed_h = 36
                init_h = expanded_h if (not is_collapsible or default_open) else collapsed_h
                bg_alpha = int(node.get("bg_alpha", 210))
                accent_col = node.get("color")

                panel_id = dpg.add_child_window(
                    parent=viewport_tag,
                    width=w,
                    height=init_h,
                    pos=[12, 12],
                    border=True,
                    no_scrollbar=True,
                    no_scroll_with_mouse=True,
                )
                _apply_hud_panel_theme(panel_id, bg_alpha=bg_alpha, accent_color=accent_col)

                content_parent = panel_id
                title_id = None
                if title_str:
                    if is_collapsible:
                        content_parent = dpg.add_collapsing_header(
                            label=str(title_str),
                            default_open=default_open,
                            parent=panel_id,
                        )
                        title_id = content_parent
                    else:
                        title_id = dpg.add_text(
                            str(title_str),
                            color=(140, 210, 255, 255),
                            parent=panel_id,
                        )
                        dpg.add_separator(parent=panel_id)

                child_spec = {
                    "version": 1,
                    "controls": children,
                    "params": {},
                    "actions": [],
                }
                handle = render_scene_ui(
                    child_spec,
                    content_parent,
                    on_param_change=on_param_change,
                    on_action=on_action,
                    on_async_action=on_async_action,
                    on_async_complete=on_async_complete,
                    on_file_pick=on_file_pick,
                    initial_params=self._last_params,
                    initial_ui_updates=self._last_ui_updates,
                )

                self._panels.append({
                    "type": wtype,
                    "spec": dict(node),
                    "key": node.get("key"),
                    "panel_id": panel_id,
                    "title_id": title_id,
                    "collapsible": is_collapsible,
                    "handle": handle,
                    "width": w,
                    "height": init_h,
                    "expanded_height": expanded_h,
                    "collapsed_height": collapsed_h,
                    "current_height": init_h,
                    "visible": True,
                    "position": list(node["position"]) if wtype == "world_hud" else None,
                    "color": list(accent_col) if accent_col else [90, 210, 255, 255],
                })

            elif wtype in ("hud_badge", "hud_line", "hud_marker"):
                item: Dict[str, Any] = {
                    "type": wtype,
                    "spec": dict(node),
                    "key": node.get("key"),
                    "visible": True,
                    "content": node.get("content"),
                    "label": node.get("label"),
                    "color": list(node["color"]) if node.get("color") else None,
                    "bg_color": list(node["bg_color"]) if node.get("bg_color") else None,
                    "position": list(node["position"]) if node.get("position") is not None else None,
                    "start": list(node["start"]) if node.get("start") is not None else None,
                    "end": list(node["end"]) if node.get("end") is not None else None,
                }
                self._draw_items.append(item)

        self.sync(self._last_params, self._last_ui_updates)

    def sync(
        self,
        params: Optional[Dict[str, Any]] = None,
        ui_updates: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Apply reactive conditions and imperative ``set_ui_*`` / ``set_hud_position`` updates."""
        if params is not None:
            self._last_params = dict(params)
        if ui_updates is not None:
            self._last_ui_updates = dict(ui_updates)

        p = self._last_params
        u = self._last_ui_updates

        for panel in self._panels:
            spec = panel["spec"]
            vis = SceneUI.evaluate_condition(spec.get("visible_when"), p) if spec.get("visible_when") else True
            en = SceneUI.evaluate_condition(spec.get("enabled_when"), p) if spec.get("enabled_when") else True
            key = panel.get("key")
            if key and key in u and isinstance(u[key], dict):
                upd = u[key]
                if "visible" in upd:
                    vis = bool(upd["visible"])
                if "enabled" in upd:
                    en = bool(upd["enabled"])
                if "position" in upd and isinstance(upd["position"], list) and len(upd["position"]) == 3:
                    panel["position"] = [float(v) for v in upd["position"]]
                if "color" in upd and isinstance(upd["color"], list):
                    panel["color"] = list(upd["color"])
                new_title = upd.get("title") or upd.get("label")
                if new_title is not None and panel.get("title_id") is not None:
                    try:
                        tid = panel["title_id"]
                        if dpg.does_item_exist(tid):
                            if panel.get("collapsible"):
                                dpg.configure_item(tid, label=str(new_title))
                            else:
                                dpg.set_value(tid, str(new_title))
                    except Exception:
                        pass
                if "open" in upd and panel.get("collapsible") and panel.get("title_id") is not None:
                    try:
                        if dpg.does_item_exist(panel["title_id"]):
                            dpg.set_value(panel["title_id"], bool(upd["open"]))
                    except Exception:
                        pass

            panel["visible"] = vis
            pid = panel.get("panel_id")
            if pid is not None:
                try:
                    if dpg.does_item_exist(pid):
                        if panel["type"] == "hud_panel":
                            dpg.configure_item(pid, show=vis, enabled=en)
                        else:
                            dpg.configure_item(pid, enabled=en)
                            if not vis:
                                dpg.configure_item(pid, show=False)
                except Exception:
                    pass

            handle: Optional[SceneUIHandle] = panel.get("handle")
            if handle is not None:
                handle.sync_param_values(p)
                handle.sync(p, u)

        for item in self._draw_items:
            spec = item["spec"]
            vis = SceneUI.evaluate_condition(spec.get("visible_when"), p) if spec.get("visible_when") else True
            key = item.get("key")
            if key and key in u and isinstance(u[key], dict):
                upd = u[key]
                if "visible" in upd:
                    vis = bool(upd["visible"])
                if "content" in upd:
                    item["content"] = str(upd["content"])
                if "label" in upd:
                    item["label"] = str(upd["label"])
                if "color" in upd and isinstance(upd["color"], list):
                    item["color"] = list(upd["color"])
                if "position" in upd and isinstance(upd["position"], list) and len(upd["position"]) == 3:
                    item["position"] = [float(v) for v in upd["position"]]
                if "start" in upd and isinstance(upd["start"], list) and len(upd["start"]) == 3:
                    item["start"] = [float(v) for v in upd["start"]]
                if "end" in upd and isinstance(upd["end"], list) and len(upd["end"]) == 3:
                    item["end"] = [float(v) for v in upd["end"]]
            item["visible"] = vis

    def is_point_over_interactive_hud(self, screen_x: float, screen_y: float, vx: float, vy: float) -> bool:
        """Return True if global cursor ``(screen_x, screen_y)`` lies inside any visible interactive HUD panel."""
        lx = float(screen_x) - float(vx)
        ly = float(screen_y) - float(vy)
        for x0, y0, x1, y1 in self._panel_rects:
            if x0 <= lx <= x1 and y0 <= ly <= y1:
                return True
        return False

    def poll_collapsible_states(self) -> bool:
        """
        Check whether any collapsible HUD panel header was toggled by the user and
        immediately resize its container height. Returns True if any panel changed size.
        """
        changed = False
        for panel in self._panels:
            pid = panel.get("panel_id")
            tid = panel.get("title_id")
            if not (panel.get("collapsible") and pid is not None and tid is not None):
                continue
            try:
                if dpg.does_item_exist(tid) and dpg.does_item_exist(pid):
                    is_open = bool(dpg.get_value(tid))
                    target_h = int(panel["expanded_height"] if is_open else panel["collapsed_height"])
                    if panel.get("current_height") != target_h:
                        dpg.configure_item(pid, height=target_h)
                        panel["current_height"] = target_h
                        panel["height"] = target_h
                        changed = True
            except Exception:
                pass
        return changed

    def update_and_draw(
        self,
        camera: Any,
        width: float,
        height: float,
        drawlist_tag: str,
        origin_x: float,
        origin_y: float,
    ) -> None:
        """
        Update floating panel positions (screen-anchored & 3D-projected) and render
        all lightweight drawlist HUD overlays at 60 FPS.
        """
        self._panel_rects = []
        if not self.has_elements:
            return

        vw = max(120.0, float(width))
        vh = max(120.0, float(height))

        # Track vertical stacking offsets per screen anchor
        anchor_cursors: Dict[str, float] = {}

        def _place_anchored(anchor: str, offset: List[float], box_w: float, box_h: float) -> Tuple[float, float]:
            ox, oy = float(offset[0]), float(offset[1])
            stack_y = anchor_cursors.get(anchor, 0.0)
            if anchor == "top-left":
                x = ox
                y = oy + stack_y
                anchor_cursors[anchor] = stack_y + box_h + 8.0
            elif anchor == "top-right":
                x = vw - box_w - ox
                y = oy + stack_y
                anchor_cursors[anchor] = stack_y + box_h + 8.0
            elif anchor == "bottom-left":
                x = ox
                y = vh - box_h - oy - stack_y
                anchor_cursors[anchor] = stack_y + box_h + 8.0
            elif anchor == "bottom-right":
                x = vw - box_w - ox
                y = vh - box_h - oy - stack_y
                anchor_cursors[anchor] = stack_y + box_h + 8.0
            elif anchor == "top-center":
                x = (vw - box_w) * 0.5 + ox
                y = oy + stack_y
                anchor_cursors[anchor] = stack_y + box_h + 8.0
            else:  # bottom-center
                x = (vw - box_w) * 0.5 + ox
                y = vh - box_h - oy - stack_y
                anchor_cursors[anchor] = stack_y + box_h + 8.0
            x = max(6.0, min(vw - box_w - 6.0, x))
            y = max(6.0, min(vh - box_h - 6.0, y))
            return x, y

        # 1. Position floating screen-space & 3D world-space interactive panels
        for panel in self._panels:
            pid = panel.get("panel_id")
            if not panel.get("visible", True):
                if pid is not None:
                    try:
                        if dpg.does_item_exist(pid):
                            dpg.configure_item(pid, show=False)
                    except Exception:
                        pass
                continue

            spec = panel["spec"]
            pw = float(panel["width"])
            ph = float(panel["height"])

            # Collapse/expand the panel container itself together with its collapsing_header
            if panel.get("collapsible") and panel.get("title_id") is not None and pid is not None:
                try:
                    tid = panel["title_id"]
                    if dpg.does_item_exist(tid) and dpg.does_item_exist(pid):
                        is_open = bool(dpg.get_value(tid))
                        target_h = int(panel["expanded_height"] if is_open else panel["collapsed_height"])
                        if panel.get("current_height") != target_h:
                            dpg.configure_item(pid, height=target_h)
                            panel["current_height"] = target_h
                            panel["height"] = target_h
                        ph = float(target_h)
                except Exception:
                    pass
            elif pid is not None:
                try:
                    if dpg.does_item_exist(pid):
                        rsize = dpg.get_item_rect_size(pid)
                        if rsize and len(rsize) >= 2 and rsize[0] > 20 and rsize[1] > 20:
                            pw, ph = float(rsize[0]), float(rsize[1])
                except Exception:
                    pass

            if panel["type"] == "hud_panel":
                lx, ly = _place_anchored(spec.get("anchor", "top-right"), spec.get("offset", [14.0, 14.0]), pw, ph)
                if pid is not None:
                    try:
                        if dpg.does_item_exist(pid):
                            dpg.configure_item(pid, show=True, pos=[int(round(lx)), int(round(ly))])
                    except Exception:
                        pass
                self._panel_rects.append((lx, ly, lx + pw, ly + ph))

            elif panel["type"] == "world_hud":
                pos3 = panel.get("position")
                if not pos3 or len(pos3) != 3:
                    continue
                pts_2d, _, valid = camera.project_points(
                    np.array([pos3], dtype=np.float64),
                    vw,
                    vh,
                    origin_x,
                    origin_y,
                )
                in_view = bool(valid[0]) and (origin_x <= pts_2d[0][0] <= origin_x + vw) and (origin_y <= pts_2d[0][1] <= origin_y + vh)
                if not in_view:
                    if pid is not None:
                        try:
                            if dpg.does_item_exist(pid):
                                dpg.configure_item(pid, show=False)
                        except Exception:
                            pass
                    continue

                sx, sy = float(pts_2d[0][0]), float(pts_2d[0][1])
                off = spec.get("offset", [18.0, -18.0])
                lx = (sx - origin_x) + float(off[0])
                ly = (sy - origin_y) + float(off[1])
                lx = max(6.0, min(vw - pw - 6.0, lx))
                ly = max(6.0, min(vh - ph - 6.0, ly))

                if pid is not None:
                    try:
                        if dpg.does_item_exist(pid):
                            dpg.configure_item(pid, show=True, pos=[int(round(lx)), int(round(ly))])
                    except Exception:
                        pass
                self._panel_rects.append((lx, ly, lx + pw, ly + ph))

                accent = tuple(panel.get("color") or [90, 210, 255, 255])
                if spec.get("leader_line", True):
                    card_cx = origin_x + lx + (0.0 if (origin_x + lx) >= sx else pw)
                    card_cy = origin_y + ly + min(ph * 0.5, 22.0)
                    dpg.draw_line((sx, sy), (card_cx, card_cy), color=accent, thickness=1.5, parent=drawlist_tag)
                dpg.draw_circle((sx, sy), 4.5, color=accent, fill=accent, parent=drawlist_tag)

        # 2. Render lightweight 60 FPS drawlist HUD primitives
        for item in self._draw_items:
            if not item.get("visible", True):
                continue
            wtype = item["type"]
            spec = item["spec"]

            if wtype == "hud_badge":
                txt = str(item.get("content") or "")
                if not txt:
                    continue
                fg = tuple(item.get("color") or [220, 238, 255, 255])
                bg = tuple(item.get("bg_color") or [18, 24, 34, 215])
                border = (fg[0], fg[1], fg[2], 210)
                tw = _estimate_text_width(txt, 12.0)
                bw = tw + 18.0
                bh = 24.0

                pos3 = item.get("position")
                if pos3 is not None and len(pos3) == 3:
                    pts_2d, _, valid = camera.project_points(
                        np.array([pos3], dtype=np.float64),
                        vw,
                        vh,
                        origin_x,
                        origin_y,
                    )
                    if not valid[0]:
                        continue
                    sx, sy = float(pts_2d[0][0]), float(pts_2d[0][1])
                    off = spec.get("offset", [14.0, -14.0])
                    bx = sx + float(off[0])
                    by = sy + float(off[1]) - bh * 0.5
                    if spec.get("leader_line", True):
                        dpg.draw_line((sx, sy), (bx, by + bh * 0.5), color=border, thickness=1.4, parent=drawlist_tag)
                    if spec.get("dot", True):
                        dpg.draw_circle((sx, sy), 3.8, color=border, fill=fg, parent=drawlist_tag)
                else:
                    lx, ly = _place_anchored(spec.get("anchor", "top-right"), spec.get("offset", [14.0, 14.0]), bw, bh)
                    bx = origin_x + lx
                    by = origin_y + ly

                dpg.draw_rectangle(
                    (bx, by),
                    (bx + bw, by + bh),
                    color=border,
                    fill=bg,
                    rounding=5,
                    parent=drawlist_tag,
                )
                dpg.draw_text((bx + 9.0, by + 5.0), txt, color=fg, size=12, parent=drawlist_tag)

            elif wtype == "hud_line":
                p0 = item.get("start")
                p1 = item.get("end")
                if not p0 or not p1 or len(p0) != 3 or len(p1) != 3:
                    continue
                pts_2d, _, valid = camera.project_points(
                    np.array([p0, p1], dtype=np.float64),
                    vw,
                    vh,
                    origin_x,
                    origin_y,
                )
                if not (valid[0] and valid[1]):
                    continue
                a = (float(pts_2d[0][0]), float(pts_2d[0][1]))
                b = (float(pts_2d[1][0]), float(pts_2d[1][1]))
                col = tuple(item.get("color") or [255, 210, 75, 255])
                thick = float(spec.get("thickness", 2.0))
                dpg.draw_line(a, b, color=col, thickness=thick, parent=drawlist_tag)

                # Optional arrowheads
                dx, dy = b[0] - a[0], b[1] - a[1]
                seg_len = math.hypot(dx, dy)
                if seg_len > 6.0:
                    ux, uy = dx / seg_len, dy / seg_len
                    px, py = -uy, ux
                    alen = 8.0
                    awid = 4.0
                    if spec.get("arrow_end"):
                        p_tip = b
                        p_l = (b[0] - ux * alen + px * awid, b[1] - uy * alen + py * awid)
                        p_r = (b[0] - ux * alen - px * awid, b[1] - uy * alen - py * awid)
                        dpg.draw_triangle(p_tip, p_l, p_r, color=col, fill=col, parent=drawlist_tag)
                    if spec.get("arrow_start"):
                        p_tip = a
                        p_l = (a[0] + ux * alen + px * awid, a[1] + uy * alen + py * awid)
                        p_r = (a[0] + ux * alen - px * awid, a[1] + uy * alen - py * awid)
                        dpg.draw_triangle(p_tip, p_l, p_r, color=col, fill=col, parent=drawlist_tag)

                lbl = item.get("label")
                if lbl:
                    lbl_s = str(lbl)
                    mx = (a[0] + b[0]) * 0.5
                    my = (a[1] + b[1]) * 0.5 - 10.0
                    tw = _estimate_text_width(lbl_s, 12.0)
                    dpg.draw_rectangle(
                        (mx - tw * 0.5 - 6.0, my - 3.0),
                        (mx + tw * 0.5 + 6.0, my + 17.0),
                        color=(col[0], col[1], col[2], 200),
                        fill=(18, 22, 30, 215),
                        rounding=4,
                        parent=drawlist_tag,
                    )
                    dpg.draw_text((mx - tw * 0.5, my), lbl_s, color=col, size=12, parent=drawlist_tag)

            elif wtype == "hud_marker":
                pos3 = item.get("position")
                if not pos3 or len(pos3) != 3:
                    continue
                pts_2d, _, valid = camera.project_points(
                    np.array([pos3], dtype=np.float64),
                    vw,
                    vh,
                    origin_x,
                    origin_y,
                )
                if not valid[0]:
                    continue
                sx, sy = float(pts_2d[0][0]), float(pts_2d[0][1])
                col = tuple(item.get("color") or [110, 245, 175, 255])
                rad = float(spec.get("radius", 5.0))
                dpg.draw_circle((sx, sy), rad, color=col, thickness=1.8, parent=drawlist_tag)
                dpg.draw_line((sx - rad - 3.0, sy), (sx + rad + 3.0, sy), color=col, thickness=1.2, parent=drawlist_tag)
                dpg.draw_line((sx, sy - rad - 3.0), (sx, sy + rad + 3.0), color=col, thickness=1.2, parent=drawlist_tag)
                lbl = item.get("label")
                if lbl:
                    dpg.draw_text((sx + rad + 6.0, sy - 7.0), str(lbl), color=col, size=12, parent=drawlist_tag)


__all__ = ["SceneHUDManager"]
