"""Base classes for auto-discovered foldable panels and their inner sections."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, ClassVar, Dict, List, Optional, Union

from cad.viewer._compat import dpg


def _format_async_busy_label(
    busy_label: Union[str, Callable[[float, float, str], str]],
    progress: float,
    elapsed_s: float,
    stage: str,
) -> str:
    """Format an async button's busy label from a template string or callable."""
    clamped = float(max(0.0, min(1.0, progress)))
    pct = int(round(clamped * 100.0))
    if callable(busy_label):
        try:
            return str(busy_label(clamped, elapsed_s, stage))
        except Exception:
            return f"Working... {pct}%"
    try:
        return str(busy_label).format(
            percent=pct,
            pct=pct,
            progress=clamped,
            elapsed=f"{elapsed_s:.1f}s",
            time=f"{elapsed_s:.1f}s",
            stage=stage,
        )
    except Exception:
        return f"Working... {pct}%"


class PanelGroup:
    """Base class for a top-level foldable panel folder under ``cad/viewer/panels/``.

    Each panel subpackage (e.g. ``workspace/``, ``scene/``, ``tools/``,
    ``inspection/``, ``settings/``) defines one :class:`PanelGroup` subclass in
    its ``__init__.py``. All :class:`PanelSection` subclasses in modules inside
    that folder are automatically discovered, ordered by ``section_order``, and
    rendered inside this panel's collapsible header.
    """

    panel_tag: ClassVar[str] = ""
    panel_title: ClassVar[str] = ""
    panel_order: ClassVar[int] = 100
    default_open: ClassVar[bool] = True


class PanelSection:
    """Base class for a foldable section inside a :class:`PanelGroup` folder.

    Subclasses placed inside a panel subpackage are automatically discovered,
    ordered by ``section_order`` within their parent panel, and have their
    ``section_headers`` open/folded defaults persisted in editor settings.
    """

    section_order: ClassVar[int] = 100
    section_headers: ClassVar[Dict[str, bool]] = {}

    def build_section_ui(self) -> None:
        """Build this section's DearPyGui widgets inside its parent panel."""
        raise NotImplementedError

    def add_async_button(
        self,
        *,
        label: str,
        worker: Callable[[Any, Callable[[float, str], None]], Any],
        on_start: Optional[Callable[[], Any]] = None,
        on_progress: Optional[Callable[[float, float, str], None]] = None,
        on_complete: Optional[Callable[[Any, Any], None]] = None,
        on_error: Optional[Callable[[Any, Exception], None]] = None,
        busy_label: Union[str, Callable[[float, float, str], str]] = "Working... {percent}%",
        tag: Optional[str] = None,
        progress_bar_tag: Optional[str] = None,
        width: int = 0,
        parent: Optional[Union[int, str]] = None,
    ) -> str:
        """
        Add a non-blocking DearPyGui button that executes ``worker`` on a background thread
        while updating the button label (and optional progress bar) safely on the main UI loop.

        Args:
            label: Idle button label.
            worker: Background callable ``(payload, progress_cb) -> result``, where
                ``progress_cb(fraction, stage_text)`` reports progress in ``[0.0, 1.0]``.
            on_start: Optional main-thread pre-flight hook returning a ``payload`` passed to
                ``worker``, ``on_complete``, and ``on_error``. Return ``None`` to cancel launch.
            on_progress: Optional main-thread hook ``(progress, elapsed_s, stage) -> None``.
            on_complete: Optional main-thread hook ``(payload, result) -> None``.
            on_error: Optional main-thread hook ``(payload, exc) -> None``.
            busy_label: Format string (supports ``{percent}``, ``{pct}``, ``{progress}``,
                ``{elapsed}``, ``{time}``, ``{stage}``) or callable ``(progress, elapsed_s, stage) -> str``.
            tag: Optional DearPyGui item tag for the button.
            progress_bar_tag: Optional DearPyGui progress bar tag shown & updated while running.
            width: DearPyGui button width.
            parent: Optional DearPyGui parent container.

        Returns:
            The DearPyGui item tag of the created button.
        """
        registry: Dict[str, Dict[str, Any]] = getattr(self, "_async_panel_tasks", None) or {}
        if not hasattr(self, "_async_panel_tasks") or self._async_panel_tasks is None:
            self._async_panel_tasks = registry

        btn_tag = tag or f"panel_async_btn_{id(self)}_{len(registry)}"
        task_state: Dict[str, Any] = {
            "tag": btn_tag,
            "idle_label": label,
            "busy_label": busy_label,
            "progress_bar_tag": progress_bar_tag,
            "on_progress": on_progress,
            "on_complete": on_complete,
            "on_error": on_error,
            "lock": threading.Lock(),
            "running": False,
            "progress": 0.0,
            "stage": "",
            "start_time": 0.0,
            "payload": None,
            "done": False,
            "result": None,
            "error": None,
        }
        registry[btn_tag] = task_state

        def _on_click() -> None:
            with task_state["lock"]:
                if task_state["running"]:
                    return

            payload: Any = True
            if on_start is not None:
                payload = on_start()
                if payload is None:
                    return

            t0 = time.perf_counter()
            with task_state["lock"]:
                task_state["running"] = True
                task_state["progress"] = 0.0
                task_state["stage"] = ""
                task_state["start_time"] = t0
                task_state["payload"] = payload
                task_state["done"] = False
                task_state["result"] = None
                task_state["error"] = None

            self._apply_async_button_ui(task_state, running=True, progress=0.0, elapsed_s=0.0, stage="")

            def _progress_cb(frac: float, stage_text: str = "") -> None:
                with task_state["lock"]:
                    task_state["progress"] = float(max(0.0, min(1.0, frac)))
                    if stage_text:
                        task_state["stage"] = str(stage_text)

            def _run_worker() -> None:
                res: Any = None
                err: Optional[Exception] = None
                try:
                    res = worker(payload, _progress_cb)
                except Exception as exc:
                    err = exc
                with task_state["lock"]:
                    task_state["progress"] = 1.0
                    task_state["result"] = res
                    task_state["error"] = err
                    task_state["done"] = True

            threading.Thread(target=_run_worker, name=f"panel-async-{btn_tag}", daemon=True).start()

        btn_kwargs: Dict[str, Any] = {
            "label": label,
            "tag": btn_tag,
            "width": width,
            "callback": _on_click,
        }
        if parent is not None:
            btn_kwargs["parent"] = parent
        dpg.add_button(**btn_kwargs)
        return btn_tag

    def _apply_async_button_ui(
        self,
        task_state: Dict[str, Any],
        *,
        running: bool,
        progress: float,
        elapsed_s: float,
        stage: str,
    ) -> None:
        """Apply async button and optional progress bar visual state on the main thread."""
        btn_tag = str(task_state["tag"])
        pbar_tag = task_state.get("progress_bar_tag")
        clamped = float(max(0.0, min(1.0, progress)))
        pct = int(round(clamped * 100.0))

        if dpg.does_item_exist(btn_tag):
            lbl = (
                _format_async_busy_label(task_state["busy_label"], clamped, elapsed_s, stage)
                if running
                else str(task_state["idle_label"])
            )
            dpg.configure_item(btn_tag, label=lbl, enabled=not running)

        if pbar_tag and dpg.does_item_exist(pbar_tag):
            dpg.configure_item(pbar_tag, show=running, overlay=f"{pct}%")
            dpg.set_value(pbar_tag, clamped)

    def _poll_async_panel_tasks(self) -> None:
        """Poll all active ``add_async_button`` tasks and apply UI/completion callbacks on the main thread."""
        registry: Optional[Dict[str, Dict[str, Any]]] = getattr(self, "_async_panel_tasks", None)
        if not registry:
            return
        now = time.perf_counter()
        tasks: List[Dict[str, Any]] = list(registry.values())
        for task_state in tasks:
            with task_state["lock"]:
                if not task_state["running"]:
                    continue
                done = bool(task_state["done"])
                prog = float(task_state["progress"])
                stage = str(task_state["stage"])
                elapsed_s = max(0.0, now - float(task_state["start_time"]))
                payload = task_state["payload"]
                res = task_state["result"]
                err = task_state["error"]
                if done:
                    task_state["running"] = False
                    task_state["done"] = False
                    task_state["result"] = None
                    task_state["error"] = None
                    task_state["payload"] = None

            if done:
                self._apply_async_button_ui(task_state, running=False, progress=1.0, elapsed_s=elapsed_s, stage=stage)
                if err is not None:
                    on_error = task_state.get("on_error")
                    if on_error is not None:
                        on_error(payload, err)
                else:
                    on_complete = task_state.get("on_complete")
                    if on_complete is not None:
                        try:
                            on_complete(payload, res)
                        except Exception as complete_exc:
                            on_error = task_state.get("on_error")
                            if on_error is not None:
                                on_error(payload, complete_exc)
            else:
                self._apply_async_button_ui(task_state, running=True, progress=prog, elapsed_s=elapsed_s, stage=stage)
                on_progress = task_state.get("on_progress")
                if on_progress is not None:
                    on_progress(prog, elapsed_s, stage)


__all__ = ["PanelGroup", "PanelSection"]
