"""
Base Scene Module for CAD & 3D Printing Viewers.
Defines the standard BaseScene interface for modular 3D scenes.
"""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Any, Union
import inspect
import numpy as np
from cad.core.geometry.object import MeshObject
from .ui import SceneUI


SceneProgressCallback = Callable[[Optional[float], Optional[str]], None]
_PROGRESS_TLS = threading.local()


def get_scene_progress_callback() -> Optional[SceneProgressCallback]:
    """Return the active thread-local scene progress callback, or ``None`` if unbound."""
    return getattr(_PROGRESS_TLS, "callback", None)


@contextmanager
def bind_scene_progress_callback(callback: Optional[SceneProgressCallback]) -> Iterator[None]:
    """
    Bind a thread-local progress callback while a scene is being instantiated or rebuilt.

    Args:
        callback: Progress callback accepting ``(progress: float | None, stage: str | None)``.
    """
    prev = getattr(_PROGRESS_TLS, "callback", None)
    _PROGRESS_TLS.callback = callback
    try:
        yield
    finally:
        _PROGRESS_TLS.callback = prev


def report_scene_progress(
    progress: Optional[float] = None,
    stage: Optional[str] = None,
) -> None:
    """
    Push a real loading progress update (0.0..1.0) and/or custom stage text
    from anywhere inside scene construction code.

    Args:
        progress: Optional completion fraction in [0.0, 1.0]. Pass None to update
            only the stage text while keeping the bar in indeterminate activity mode.
        stage: Optional human-readable status/stage label (e.g. "Carving Voronoi cracks...").
    """
    cb: Optional[SceneProgressCallback] = getattr(_PROGRESS_TLS, "callback", None)
    if cb is None:
        return
    p_val: Optional[float] = None
    if progress is not None:
        p_val = float(max(0.0, min(1.0, progress)))
    try:
        cb(p_val, str(stage) if stage is not None else None)
    except Exception:
        pass



class BaseScene:
    """
    Abstract Base Class for modular 3D scenes.
    Each scene manages its 3D mesh models and provides its own DearPyGui parameter controls.
    """

    name: str = "Base Scene"

    def __init__(self):
        self.status_message: str = "Ready"
        self._ui_controls: Dict[str, Any] = {}
        self._progress_callback: Optional[SceneProgressCallback] = None
        self._landmark_detectors: Dict[str, Any] = {}

    def register_landmark_detector(self, profile: str, detector: Callable[..., Any]) -> None:
        """
        Register a custom Auto-Rig mesh landmark detector for ``profile`` on this scene.

        Works both in-process and when the scene executes inside the OS sandbox (the
        host invokes ``detect_rig_landmarks`` over sandbox IPC and receives JSON pin positions).
        """
        key = str(profile).strip().lower()
        if not key:
            raise ValueError("Landmark detector profile name cannot be empty.")
        if not hasattr(self, "_landmark_detectors") or self._landmark_detectors is None:
            self._landmark_detectors = {}
        self._landmark_detectors[key] = detector

    def detect_rig_landmarks(
        self,
        profile: str,
        context_dict: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, List[float]]]:
        """Run a scene-registered (or module-registered) landmark detector for ``profile``."""
        import numpy as np
        from cad.core.rigging.auto_rig import _combine_mesh_geometry
        from cad.core.rigging.landmarks import BUILTIN_LANDMARK_PROFILES, LANDMARK_DETECTORS, LandmarkContext
        from cad.core.rigging.templates import resolve_template

        key = str(profile).strip().lower()
        detectors = getattr(self, "_landmark_detectors", None) or {}
        fn = detectors.get(key)
        if fn is None and key not in BUILTIN_LANDMARK_PROFILES:
            # Also pick up custom detectors registered via cad.scene.register_landmark_detector() inside this scene
            fn = LANDMARK_DETECTORS.get(key)
        if fn is None:
            return None

        cd = dict(context_dict or {})
        model = self.get_model() if hasattr(self, "get_model") else getattr(self, "model", None)
        meshes, all_v, all_f = _combine_mesh_geometry(model) if model is not None else ([], np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32))
        primary_mesh = max(meshes, key=lambda m: getattr(m, "vertex_count", 0)) if meshes else model
        bmin = np.asarray(cd.get("bbox_min") if cd.get("bbox_min") is not None else (all_v.min(axis=0) if len(all_v) else [0, 0, 0]), dtype=np.float64)
        bmax = np.asarray(cd.get("bbox_max") if cd.get("bbox_max") is not None else (all_v.max(axis=0) if len(all_v) else [1, 1, 1]), dtype=np.float64)
        h_mm = float(cd.get("height_mm", max(float(bmax[2] - bmin[2]), 1.0)))
        sym_ax = int(cd.get("symmetry_axis", 0))
        sym_c = float(cd.get("symmetry_center", 0.5 * (bmin[sym_ax] + bmax[sym_ax])))
        tpl = resolve_template(cd.get("template"))
        target_nodes = {str(x).strip().lower() for x in (cd.get("target_nodes") or ())}
        existing_landmarks = {
            str(k).strip().lower(): np.asarray(v, dtype=np.float64).reshape(3)
            for k, v in (cd.get("existing_landmarks") or {}).items()
            if v is not None
        }

        ctx = LandmarkContext(
            mesh_or_group=model,
            meshes=meshes,
            primary_mesh=primary_mesh,
            all_v=all_v,
            all_f=all_f,
            bbox_min=bmin,
            bbox_max=bmax,
            height_mm=h_mm,
            symmetry_axis=sym_ax,
            symmetry_center=sym_c,
            detect_eyes=bool(cd.get("detect_eyes", True)),
            detect_fingers=bool(cd.get("detect_fingers", False)),
            template=tpl,
            target_nodes=target_nodes,
            existing_landmarks=existing_landmarks,
        )
        raw = fn(ctx)
        if not isinstance(raw, dict):
            return None
        out: Dict[str, List[float]] = {}
        for k, v in raw.items():
            if v is None:
                continue
            arr = np.asarray(v, dtype=np.float64).reshape(3)
            out[str(k).strip().lower()] = [round(float(x), 4) for x in arr]
        return out

    def report_progress(
        self,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
    ) -> None:
        """
        Report real scene-loading progress to the viewer progress bar & overlay.

        Safe to call inside `__init__()` or `construct_model()` (even before the viewer
        receives the scene instance) as well as during headless execution (no-op when no
        viewer is attached).

        Args:
            progress: Completion fraction in [0.0, 1.0], or None for indeterminate stage-only update.
            stage: Optional custom stage/status text shown on the progress bar.
        """
        if stage is not None:
            self.status_message = str(stage)
        p_val: Optional[float] = None
        if progress is not None:
            p_val = float(max(0.0, min(1.0, progress)))
        cb = getattr(self, "_progress_callback", None)
        if cb is not None:
            try:
                cb(p_val, str(stage) if stage is not None else None)
                return
            except Exception:
                pass
        report_scene_progress(p_val, stage)

    @property
    def structure_version(self) -> int:
        """Current structure version of the active scene root model."""
        return getattr(self.model, "structure_version", 0)

    @property
    def transform_version(self) -> int:
        """Current transform version of the active scene root model."""
        return getattr(self.model, "transform_version", 0)

    def set_progress(self, progress: Optional[float] = None, stage: Optional[str] = None) -> None:
        """
        Alias for `report_progress(progress, stage)`.

        Args:
            progress: Optional completion fraction in ``[0.0, 1.0]`` (or ``None`` for indeterminate).
            stage: Optional human-readable status or stage label.
        """
        self.report_progress(progress=progress, stage=stage)

    def set_loading_stage(self, stage: str) -> None:
        """
        Update only the custom loading stage/status text without changing percentage mode.

        Args:
            stage: Optional human-readable status or stage label.
        """
        self.report_progress(progress=None, stage=stage)

    def setup_ui(self, ui: Any, on_change_callback: Optional[Callable[[], None]] = None) -> None:
        """
        Declare scene-specific interactive controls using ``SceneUI``.

        Preferred signature for sandbox-safe scenes::

            def setup_ui(self, ui: SceneUI) -> None:
                ui.slider_float("width", label="Width (mm)", min=10.0, max=200.0)

        Args:
            ui: Declarative ``SceneUI`` builder (or legacy DearPyGui parent tag).
            on_change_callback: Legacy callback invoked when a DearPyGui control changes.
        """
        pass

    def _uses_declarative_ui(self) -> bool:
        """Return True if this scene's ``setup_ui`` accepts a single ``SceneUI`` argument."""
        fn = getattr(type(self), "setup_ui", None)
        if fn is None or fn is BaseScene.setup_ui:
            return True
        try:
            sig = inspect.signature(fn)
            params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            # Bound method has 'self' + 1 arg (ui)
            non_self = params[1:] if params and params[0].name == "self" else params
            if len(non_self) == 1:
                return True
            if len(non_self) >= 2 and non_self[0].name == "ui":
                return True
        except Exception:
            pass
        return False

    def build_ui_spec(self) -> Dict[str, Any]:
        """Build and return the JSON-serializable ``SceneUI`` specification for this scene."""
        ui = SceneUI(scene=self)
        if self._uses_declarative_ui():
            self.setup_ui(ui)
        self._scene_ui = ui
        return ui.to_dict()

    def _merge_ui_update(self, key: str, patch: Dict[str, Any]) -> None:
        """Merge a partial widget/container update patch into ``self._ui_updates[key]``."""
        k = str(key).strip()
        if not k:
            return
        updates: Dict[str, Dict[str, Any]] = getattr(self, "_ui_updates", {})
        existing = dict(updates.get(k) or {})
        existing.update(patch)
        updates[k] = existing
        self._ui_updates = updates

    def set_ui(
        self,
        key: str,
        *,
        visible: Optional[bool] = None,
        enabled: Optional[bool] = None,
        label: Optional[str] = None,
        value: Any = None,
        min: Optional[Union[int, float]] = None,
        max: Optional[Union[int, float]] = None,
        items: Optional[Sequence[str]] = None,
        open: Optional[bool] = None,
        content: Optional[str] = None,
        color: Optional[Sequence[Union[int, float]]] = None,
        overlay: Optional[str] = None,
        level: Optional[str] = None,
        title: Optional[str] = None,
        position: Optional[Sequence[Union[int, float]]] = None,
        center: Optional[Sequence[Union[int, float]]] = None,
        start: Optional[Sequence[Union[int, float]]] = None,
        end: Optional[Sequence[Union[int, float]]] = None,
    ) -> None:
        """
        Imperatively update any keyed widget, container, or HUD element from Python code or callbacks.

        Works seamlessly both in-process and across the OS sandbox IPC boundary without
        rebuilding the entire UI panel. Multiple calls on the same ``key`` merge cleanly.

        Args:
            key: Target widget or container key to mutate.
            visible: Whether the target widget or container should be shown.
            enabled: Whether the target widget or container should be interactive.
            label: Display label text.
            value: New parameter or control value.
            min: Optional lower numeric bound.
            max: Optional upper numeric bound.
            items: Sequence of selectable string choices.
            open: Optional expanded/collapsed state for collapsible sections or tree nodes.
            content: Text message to display.
            color: Optional RGB or RGBA color tuple (``0–255``).
            overlay: Optional overlay text displayed on top of a progress bar.
            level: Callout severity level (``"info"``, ``"success"``, ``"warning"``, or ``"error"``).
            title: Optional heading title.
            position: 3D world-space coordinates ``(x, y, z)`` in mm.
            center: 3D rotation pivot coordinates ``(x, y, z)`` in mm for ``rotate`` HUD handles.
            start: 3D start coordinates ``(x, y, z)`` in mm for ``hud_line``.
            end: 3D end coordinates ``(x, y, z)`` in mm for ``hud_line``.
        """
        from .ui import _normalize_vec3, _sanitize_color
        patch: Dict[str, Any] = {}
        if visible is not None:
            patch["visible"] = bool(visible)
        if enabled is not None:
            patch["enabled"] = bool(enabled)
        if label is not None:
            patch["label"] = str(label)
        if open is not None:
            patch["open"] = bool(open)
        if min is not None:
            patch["min"] = min
        if max is not None:
            patch["max"] = max
        if items is not None:
            patch["items"] = [str(it) for it in items]
        if content is not None:
            patch["content"] = str(content)
        if color is not None:
            patch["color"] = _sanitize_color(color)
        if overlay is not None:
            patch["overlay"] = str(overlay)
        if level is not None:
            patch["level"] = str(level).strip().lower()
        if title is not None:
            patch["title"] = str(title)
        if position is not None:
            patch["position"] = _normalize_vec3(position, "position")
        if center is not None:
            patch["center"] = _normalize_vec3(center, "center")
        if start is not None:
            patch["start"] = _normalize_vec3(start, "start")
        if end is not None:
            patch["end"] = _normalize_vec3(end, "end")

        # Keep local SceneUI parameter spec in sync when range/items change
        ui: Optional[SceneUI] = getattr(self, "_scene_ui", None)
        if ui is not None and str(key) in ui._params:
            pspec = ui._params[str(key)]
            if min is not None:
                pspec["min"] = min
            if max is not None:
                pspec["max"] = max
            if items is not None:
                pspec["items"] = [str(it) for it in items]

        if value is not None:
            val = value
            if ui is not None and str(key) in ui._params:
                val = SceneUI.coerce_param_value(ui._params[str(key)], value)
            if hasattr(self, str(key)) or (ui is not None and str(key) in ui._params):
                setattr(self, str(key), val)
            patch["value"] = list(val) if isinstance(val, tuple) else val

        if patch:
            self._merge_ui_update(key, patch)

    def set_ui_visible(self, key: str, visible: bool) -> None:
        """
        Show or hide any keyed widget or container from Python code or callbacks.

        Args:
            key: Target widget or container key.
            visible: Whether the target widget or container should be shown.
        """
        self.set_ui(key, visible=bool(visible))

    def set_ui_enabled(self, key: str, enabled: bool) -> None:
        """
        Enable or disable any keyed widget or container from Python code or callbacks.

        Args:
            key: Target widget or container key.
            enabled: Whether the target widget or container should be interactive.
        """
        self.set_ui(key, enabled=bool(enabled))

    def set_ui_label(self, key: str, label: str) -> None:
        """
        Update the label of any keyed widget or container (button, slider, section, tab, etc.).

        Args:
            key: Target widget, section, tab, or HUD marker key.
            label: Display label text.
        """
        self.set_ui(key, label=str(label))

    def set_ui_range(
        self,
        key: str,
        min: Optional[Union[int, float]] = None,
        max: Optional[Union[int, float]] = None,
    ) -> None:
        """
        Dynamically change the ``min`` / ``max`` bounds of a numeric slider, drag, or input widget.

        Args:
            key: Target numeric slider/drag/input key.
            min: Optional lower numeric bound.
            max: Optional upper numeric bound.
        """
        self.set_ui(key, min=min, max=max)

    def set_ui_options(
        self,
        key: str,
        items: Sequence[str],
        value: Optional[str] = None,
    ) -> None:
        """
        Dynamically replace the choices of a ``combo``, ``listbox``, or ``radio_buttons`` widget.

        Args:
            key: Target ``combo``, ``listbox``, or ``radio_buttons`` key.
            items: Sequence of selectable string choices.
            value: Optional new selected value to set alongside updating options.
        """
        self.set_ui(key, items=items, value=value)

    def set_ui_open(self, key: str, is_open: bool) -> None:
        """
        Programmatically expand or collapse a keyed ``section`` or ``tree_node``.

        Args:
            key: Target ``section``, ``tree_node``, or HUD panel key.
            is_open: Whether the collapsible section or tree node should be expanded.
        """
        self.set_ui(key, open=bool(is_open))

    def set_ui_value(self, key: str, value: Any) -> None:
        """
        Set a parameter attribute and push the updated value to its widget live.

        Args:
            key: Target parameter/widget key (also updates ``self.<key>``).
            value: New parameter or control value.
        """
        self.set_ui(key, value=value)

    def set_hud_position(self, key: str, position: Sequence[Union[int, float]]) -> None:
        """
        Move a keyed 3D world-space HUD card, badge, or marker to a new ``(x, y, z)`` position live.

        Args:
            key: Target ``world_hud``, ``hud_badge``, ``hud_marker``, or ``hud_handle`` key.
            position: 3D world-space coordinates ``(x, y, z)`` in mm.
        """
        self.set_ui(key, position=position)

    def set_ui_text(
        self,
        key: str,
        content: str,
        color: Optional[Sequence[Union[int, float]]] = None,
    ) -> None:
        """
        Update a keyed ``ui.text(..., key=...)`` widget live (works across the sandbox boundary).

        Args:
            key: Target ``ui.text`` or ``ui.hud_badge`` key.
            content: Text message to display.
            color: Optional RGB or RGBA color tuple (``0–255``).
        """
        from .ui import _sanitize_color
        patch: Dict[str, Any] = {"type": "text", "content": str(content)}
        if color is not None:
            patch["color"] = _sanitize_color(color)
        self._merge_ui_update(key, patch)

    def set_ui_progress(
        self,
        key: str,
        value: float,
        overlay: Optional[str] = None,
    ) -> None:
        """
        Update a keyed ``ui.progress_bar(key, ...)`` widget live (0.0..1.0 + optional overlay).

        Args:
            key: Target ``ui.progress_bar`` key.
            value: Progress fraction in ``[0.0, 1.0]``.
            overlay: Optional overlay text displayed on top of a progress bar.
        """
        patch: Dict[str, Any] = {"type": "progress_bar", "value": float(max(0.0, min(1.0, float(value))))}
        if overlay is not None:
            patch["overlay"] = str(overlay)
        self._merge_ui_update(key, patch)

    def set_ui_combo_items(
        self,
        key: str,
        items: Sequence[str],
        value: Optional[str] = None,
    ) -> None:
        """
        Dynamically replace the choices of a ``ui.combo(key, ...)`` widget.

        Args:
            key: Target ``combo`` / ``listbox`` / ``radio_buttons`` key.
            items: Sequence of selectable string choices.
            value: Optional new selected choice.
        """
        self.set_ui_options(key, items, value=value)

    def set_ui_callout(
        self,
        key: str,
        content: str,
        level: Optional[str] = None,
        title: Optional[str] = None,
    ) -> None:
        """
        Update a keyed ``ui.callout(..., key=...)`` widget live.

        Args:
            key: Target ``ui.callout`` key.
            content: Text message to display.
            level: Callout severity level (``"info"``, ``"success"``, ``"warning"``, or ``"error"``).
            title: Optional heading title.
        """
        patch: Dict[str, Any] = {"type": "callout", "content": str(content)}
        if level is not None:
            patch["level"] = str(level).strip().lower()
        if title is not None:
            patch["title"] = str(title)
        self._merge_ui_update(key, patch)

    def request_ui_rebuild(self) -> None:
        """Signal the host viewer to re-run ``setup_ui(ui)`` and re-render Scene Controls."""
        self._ui_dirty = True

    def get_ui_updates(self) -> Dict[str, Dict[str, Any]]:
        """Return live widget updates (text, progress_bar, combo items) accumulated by the scene."""
        return dict(getattr(self, "_ui_updates", {}))

    def consume_ui_dirty(self) -> bool:
        """Return True (and clear flag) if the scene requested a full ``SceneUI`` rebuild."""
        dirty = bool(getattr(self, "_ui_dirty", False))
        self._ui_dirty = False
        return dirty

    def on_param_change(self, key: str, value: Any) -> None:
        """
        Optional hook called whenever any ``SceneUI`` parameter changes.

        Override this to implement centralized, Python-driven UI updates (calling
        ``set_ui_*()`` or ``request_ui_rebuild()``) without attaching individual
        ``on_change`` callbacks to every widget.

        Args:
            key: Name of the parameter that changed.
            value: New value assigned to ``self.<key>``.
        """
        pass

    def apply_params(self, params: Dict[str, Any], rebuild: bool = True) -> Optional[MeshObject]:
        """
        Apply a dictionary of validated parameter values to this scene.

        Args:
            params: Dictionary mapping parameter keys to values.
            rebuild: Whether to call ``construct_model()`` after applying the change.
        """
        ui: Optional[SceneUI] = getattr(self, "_scene_ui", None)
        param_specs = ui.params if ui is not None else {}
        param_cbs = ui.param_callbacks if ui is not None else {}

        for key, raw_val in params.items():
            val = raw_val
            if key in param_specs:
                val = SceneUI.coerce_param_value(param_specs[key], raw_val)
            elif hasattr(self, key):
                orig = getattr(self, key)
                if isinstance(orig, bool):
                    val = bool(raw_val)
                elif isinstance(orig, int):
                    val = int(raw_val)
                elif isinstance(orig, float):
                    val = float(raw_val)
            setattr(self, key, val)
            cb = param_cbs.get(key)
            if cb is not None:
                cb(val)
            self.on_param_change(key, val)

        if rebuild:
            res = self.construct_model()
            if res is not None:
                self.model = res
            return res
        return getattr(self, "model", None)

    def on_action(self, action_key: str) -> Optional[MeshObject]:
        """
        Override to handle ``ui.button(...)`` or ``ui.async_button(...)`` clicks by key.

        Args:
            action_key: Action/button key registered in ``SceneUI``.
        """
        return None

    def invoke_action(self, action_key: str) -> Optional[MeshObject]:
        """
        Invoke a registered ``SceneUI`` button/async_button action.

        Calls the button's explicit ``action`` callback if provided, otherwise
        delegates to :meth:`on_action`. If neither handles the action, nothing
        happens and ``None`` is returned.

        Args:
            action_key: Action/button key registered in ``SceneUI``.
        """
        ui: Optional[SceneUI] = getattr(self, "_scene_ui", None)
        action_cbs = ui.action_callbacks if ui is not None else {}
        cb = action_cbs.get(action_key)
        if cb is not None:
            res = cb()
            if res is not None and (hasattr(res, "vertices") or hasattr(res, "objects")):
                self.model = res
            return res
        res = self.on_action(action_key)
        if res is not None and (hasattr(res, "vertices") or hasattr(res, "objects")):
            self.model = res
            return res
        return None

    def add_async_button(
        self,
        parent_tag: str,
        on_change_callback: Optional[Callable[[], None]] = None,
        label: str = "Apply Changes",
        busy_label: Union[str, Callable[[float, float, str], str]] = "Applying... {percent}%",
        tag: Optional[str] = None,
        action: Optional[Callable[[], Any]] = None,
        tick_interval: float = 0.25,
    ) -> str:
        """
        Add a non-blocking DearPyGui button that runs a heavy rebuild in a background thread
        while displaying live progress/elapsed time on the button itself.

        Args:
            parent_tag: DearPyGui container tag to attach the button to.
            on_change_callback: Viewport refresh callback invoked on the main UI frame when done.
            label: Idle button label.
            busy_label: Format string (supports `{percent}`, `{pct}`, `{progress}`, `{elapsed}`,
                `{time}`, `{stage}`) or callable `(progress, elapsed_s, stage) -> str`.
            tag: Optional DearPyGui item tag.
            action: Optional callable to run in background; defaults to `self.model = self.construct_model()`.
            tick_interval: Background label refresh interval in seconds for elapsed-time updates.

        Returns:
            The DearPyGui item tag of the created button.
        """
        import threading
        import time
        import dearpygui.dearpygui as dpg

        btn_tag = tag or f"async_btn_{id(self)}_{len(getattr(self, '_ui_controls', {}))}"
        busy_attr = f"_async_busy_{btn_tag}"

        def _configure_btn(btn_label: str, enabled: bool) -> None:
            try:
                if hasattr(dpg, "does_item_exist") and not dpg.does_item_exist(btn_tag):
                    return
                if hasattr(dpg, "configure_item"):
                    dpg.configure_item(btn_tag, label=btn_label, enabled=enabled)
            except Exception:
                pass

        def _format_busy(pct: float, elapsed: float, stage: str) -> str:
            clamped = float(max(0.0, min(1.0, pct)))
            percent = int(round(clamped * 100.0))
            if callable(busy_label):
                try:
                    return str(busy_label(clamped, elapsed, stage))
                except Exception:
                    return f"Applying... {percent}%"
            try:
                return str(busy_label).format(
                    percent=percent,
                    pct=percent,
                    progress=clamped,
                    elapsed=elapsed,
                    time=elapsed,
                    stage=stage,
                )
            except Exception:
                return str(busy_label)

        def _on_click(sender=None, app_data=None, user_data=None) -> None:
            if getattr(self, busy_attr, False):
                return
            setattr(self, busy_attr, True)
            t0 = time.perf_counter()
            state: Dict[str, Any] = {"pct": 0.0, "stage": ""}
            stop_event = threading.Event()
            _configure_btn(_format_busy(0.0, 0.0, ""), False)

            orig_report = getattr(self, "report_progress", None)

            def _progress_hook(progress: Optional[float] = None, stage: Optional[str] = None) -> None:
                if progress is not None:
                    state["pct"] = float(max(0.0, min(1.0, progress)))
                if stage is not None:
                    state["stage"] = str(stage)
                _configure_btn(_format_busy(state["pct"], time.perf_counter() - t0, state["stage"]), False)
                if callable(orig_report):
                    orig_report(progress, stage)

            def _ticker() -> None:
                interval = max(0.05, float(tick_interval))
                while not stop_event.wait(interval):
                    _configure_btn(_format_busy(state["pct"], time.perf_counter() - t0, state["stage"]), False)

            def _worker() -> None:
                result_model = None
                err: Optional[Exception] = None
                ticker_thread = threading.Thread(target=_ticker, daemon=True)
                ticker_thread.start()
                try:
                    self.report_progress = _progress_hook
                    if action is not None:
                        result_model = action()
                    else:
                        result_model = self.construct_model()
                except Exception as exc:
                    err = exc
                finally:
                    stop_event.set()
                    if orig_report is not None:
                        self.report_progress = orig_report

                def _finish(_s=None, _a=None, _u=None) -> None:
                    try:
                        if err is None:
                            if action is None and result_model is not None:
                                self.model = result_model
                            if on_change_callback is not None:
                                on_change_callback()
                    finally:
                        setattr(self, busy_attr, False)
                        _configure_btn(label, True)

                try:
                    if hasattr(dpg, "set_frame_callback") and hasattr(dpg, "get_frame_count"):
                        dpg.set_frame_callback(dpg.get_frame_count() + 1, _finish)
                    else:
                        _finish()
                except Exception:
                    _finish()

            threading.Thread(target=_worker, daemon=True).start()

        dpg.add_button(
            label=label,
            tag=btn_tag,
            callback=_on_click,
            parent=parent_tag,
        )
        return btn_tag

    def set_param(self, param_name: str, value: Any, trigger_callback: bool = True) -> MeshObject:
        """
        Headlessly update a scene parameter, trigger its associated callback,
        and re-evaluate the 3D model without needing DearPyGui.

        Args:
            param_name: Parameter attribute or control name to update.
            value: New parameter or control value.
            trigger_callback: Whether to invoke any legacy widget callback after setting the value.
        """
        matched = False
        candidates = [param_name, param_name.lower(), param_name.replace(" ", "_").lower()]
        for cand in candidates:
            if hasattr(self, cand):
                orig_val = getattr(self, cand)
                if isinstance(orig_val, int) and not isinstance(orig_val, bool):
                    setattr(self, cand, int(value))
                elif isinstance(orig_val, float):
                    setattr(self, cand, float(value))
                elif isinstance(orig_val, bool):
                    setattr(self, cand, bool(value))
                else:
                    setattr(self, cand, value)
                matched = True
                break

        if hasattr(self, "_ui_controls") and self._ui_controls:
            for tag, ctrl in self._ui_controls.items():
                ctrl_label = getattr(ctrl, "label", "")
                ctrl_ud = getattr(ctrl, "user_data", None)
                ctrl_label_clean = ctrl_label.split("(")[0].strip().lower() if "(" in ctrl_label else ctrl_label.lower()
                matches = (
                    tag == param_name
                    or tag.lower() in candidates
                    or ctrl_label == param_name
                    or ctrl_label.lower() in candidates
                    or ctrl_label_clean in candidates
                    or (isinstance(ctrl_ud, str) and (ctrl_ud == param_name or ctrl_ud.lower() in candidates))
                )
                if matches:
                    setattr(ctrl, "value", value)
                    if trigger_callback and getattr(ctrl, "callback", None):
                        user_data = ctrl_ud
                        try:
                            ctrl.callback(tag, value, user_data)
                        except TypeError:
                            try:
                                ctrl.callback(tag, value)
                            except TypeError:
                                ctrl.callback()
                    matched = True
                    break

        if not matched:
            setattr(self, param_name, value)

        return self.construct_model()

    def get_params(self) -> Dict[str, Any]:
        """Return dictionary of all active scene parameters and UI control values."""
        params: Dict[str, Any] = {}
        if hasattr(self, "_ui_controls") and self._ui_controls:
            for tag, ctrl in self._ui_controls.items():
                lbl = getattr(ctrl, "label", tag)
                params[lbl or tag] = getattr(ctrl, "value", getattr(ctrl, "default_value", None))

        for k, v in self.__dict__.items():
            if not k.startswith("_") and k not in ("status_message", "name", "model") and isinstance(v, (int, float, str, bool)):
                if k not in params:
                    params[k] = v
        return params

    def memoize(
        self,
        key: str,
        compute_fn: Callable[[], Any],
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> MeshObject:
        """
        Memoize an expensive procedural geometry calculation (e.g. CSG booleans).
        Loads precomputed geometry in O(1) time (<15 ms) from memory/disk cache if present.

        Args:
            key: Unique widget, parameter, or cache identifier.
            compute_fn: Zero-argument callable that computes and returns the geometry on cache miss.
            cache_dir: Optional override directory for disk-backed geometry caching.
        """
        from .cache import GeometryCache
        cache = GeometryCache(cache_dir=cache_dir) if cache_dir is not None else GeometryCache.get_default()
        cls_name = type(self).__name__
        composite_key = f"scene:{cls_name}:{key}"
        return cache.get_or_compute(composite_key, compute_fn)

    def get_model(self) -> MeshObject:
        """
        Return the active 3D model (or ObjectGroup / SDFGroup) to render in the viewport.
        """
        if hasattr(self, "model") and getattr(self, "model") is not None:
            return self.model
        construct_func = getattr(type(self), "construct_model", None)
        base_construct_func = getattr(BaseScene, "construct_model", None)
        if construct_func is not None and construct_func is not base_construct_func:
            res = self.construct_model()
            if res is not None:
                return res
        raise NotImplementedError("Scenes must implement get_model() or construct_model()")

    def construct_model(self) -> MeshObject:
        """
        Construct or re-evaluate the 3D model based on current UI state.
        """
        if hasattr(self, "model") and getattr(self, "model") is not None:
            return self.model
        get_func = getattr(type(self), "get_model", None)
        base_get_func = getattr(BaseScene, "get_model", None)
        if get_func is not None and get_func is not base_get_func:
            res = self.get_model()
            if res is not None:
                return res
        raise NotImplementedError("Scenes must implement construct_model() or get_model()")

    def cleanup_ui(self) -> None:
        """
        Optional hook called when switching away from this scene.
        """
        pass


class EmptyScene(BaseScene):
    """Fallback scene when launching the viewer in a folder with no existing scene files."""

    name: str = "Empty Scene"

    def __init__(self):
        super().__init__()
        self.model = MeshObject("Empty")

    def setup_ui(self, ui: SceneUI) -> None:
        """
        Display an informational message explaining that no scene files were found.

        Args:
            ui: Declarative ``SceneUI`` builder (or legacy DearPyGui parent tag).
        """
        ui.text("No scene files found in current directory.", color=(200, 200, 200, 255))
        ui.text("Create a .py scene file or use CollabBridge REST API.", color=(140, 180, 220, 255))

    def get_model(self) -> MeshObject:
        """Return the empty placeholder ``MeshObject``."""
        return self.model


class ErrorScene(BaseScene):
    """
    Fallback scene displayed when a scene script crashes or fails to load/evaluate.
    Guards CAD application against crashes, displays detailed diagnostics,
    and supports live re-evaluation once fixed.
    """

    name: str = "⚠️ Script Error"

    def __init__(
        self,
        scene_name: str = "Unknown Scene",
        error: Optional[Union[str, Exception]] = None,
        traceback_str: Optional[str] = None,
        file_path: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.target_scene_name: str = scene_name
        self.error_message: str = str(error) if error else "Unknown error occurred"
        self.traceback_str: str = traceback_str or ""
        self.target_file_path: Optional[Path] = Path(file_path).resolve() if file_path else None
        self.status_message: str = f"Script error: {self.error_message}"

        # Lightweight wireframe or subtle red/orange box to indicate error location in 3D viewport
        self.model = MeshObject(f"ErrorIndicator_{scene_name}")
        try:
            from ..core.primitives import BoxModel
            from ..core.geometry.enums import OriginMode
            box = BoxModel(length=30.0, width=30.0, height=30.0, origin_mode=OriginMode.CENTER)
            self.model.vertices = box.vertices
            self.model.faces = box.faces
            self.model.recompute_normals()
            self.model.color = (0.9, 0.25, 0.2, 0.5)
        except Exception:
            pass

    def setup_ui(self, ui: SceneUI) -> None:
        """
        Render the exception message and expandable traceback in the Scene Controls panel.

        Args:
            ui: Declarative ``SceneUI`` builder (or legacy DearPyGui parent tag).
        """
        ui.text("⚠️ Scene Script Error", color=(255, 90, 90, 255))
        ui.separator()
        ui.text(f"Scene: {self.target_scene_name}", color=(240, 240, 240, 255))
        if self.target_file_path:
            ui.text(f"File: {self.target_file_path.name}", color=(160, 200, 255, 255))
        ui.spacer(height=4)
        ui.text("Exception:", color=(255, 150, 150, 255))
        ui.text(self.error_message, color=(255, 200, 200, 255), wrap=340)

        if self.traceback_str:
            ui.spacer(height=4)
            with ui.section("Show Traceback", default_open=True):
                ui.text(self.traceback_str, color=(210, 210, 210, 255), wrap=340)

        ui.spacer(height=6)
        ui.text(
            "Fix the script in your editor and save — CAD will hot-reload automatically.",
            color=(160, 220, 160, 255),
            wrap=340,
        )

    def get_model(self) -> MeshObject:
        """Return the red error-indicator placeholder mesh."""
        return self.model


class ModelWrapperScene(BaseScene):
    """
    Wrapper scene adapter that turns any MeshObject, ObjectGroup, or geometry factory
    into a fully compliant BaseScene for the viewer, exporters, and validators.
    """

    def __init__(self, model_or_factory: Union[Any, Callable[[], Any]], name: str = "In-Memory Model"):
        super().__init__()
        self.name = name
        self._model_or_factory = model_or_factory
        if callable(model_or_factory) and not hasattr(model_or_factory, "vertices"):
            self.model = model_or_factory()
        else:
            self.model = model_or_factory

    def get_model(self) -> MeshObject:
        """Return the wrapped model (invoking the factory callable if one was supplied)."""
        if callable(self._model_or_factory) and not hasattr(self._model_or_factory, "vertices"):
            return self._model_or_factory()
        return self.model

    def construct_model(self) -> MeshObject:
        """Rebuild or return the wrapped 3D model."""
        return self.get_model()


CadScene = BaseScene

__all__ = ["BaseScene", "CadScene", "EmptyScene", "ErrorScene", "ModelWrapperScene"]

