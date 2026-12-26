"""
Declarative, sandbox-safe Scene UI specification builder.

Scenes use ``SceneUI`` inside ``setup_ui(self, ui: SceneUI)`` instead of importing
DearPyGui directly. The resulting control tree is pure JSON-serializable data that
can safely cross the sandbox IPC boundary and be rendered by the trusted host viewer.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

SCENE_UI_SCHEMA_VERSION = 1
MAX_UI_CONTROLS = 512
MAX_NESTING_DEPTH = 16

VALID_WIDGET_TYPES = frozenset({
    "section",
    "group",
    "tree_node",
    "tabs",
    "tab",
    "hud_panel",
    "world_hud",
    "slider_float",
    "slider_int",
    "drag_float",
    "drag_int",
    "drag_floatx",
    "drag_intx",
    "input_float",
    "input_int",
    "checkbox",
    "combo",
    "radio_buttons",
    "listbox",
    "selectable",
    "input_text",
    "file_picker",
    "color_edit",
    "button",
    "async_button",
    "text",
    "progress_bar",
    "callout",
    "hud_badge",
    "hud_line",
    "hud_marker",
    "hud_handle",
    "separator",
    "spacer",
})

CONTAINER_WIDGET_TYPES = frozenset({
    "section",
    "group",
    "tree_node",
    "tabs",
    "tab",
    "hud_panel",
    "world_hud",
})

VALID_HUD_ANCHORS = frozenset({
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "top-center",
    "bottom-center",
})

VALID_HUD_HANDLE_MODES = frozenset({"axis", "plane", "rotate"})
VALID_HUD_HANDLE_SHAPES = frozenset({"diamond", "circle", "arrow", "ring"})

VALUE_WIDGET_TYPES = frozenset({
    "slider_float",
    "slider_int",
    "drag_float",
    "drag_int",
    "drag_floatx",
    "drag_intx",
    "input_float",
    "input_int",
    "checkbox",
    "combo",
    "radio_buttons",
    "listbox",
    "selectable",
    "input_text",
    "file_picker",
    "color_edit",
})

ACTION_WIDGET_TYPES = frozenset({
    "button",
    "async_button",
})

VALID_CALLOUT_LEVELS = frozenset({"info", "success", "warning", "error"})

VALID_CONDITION_OPS = frozenset({"$eq", "$ne", "$in", "$not_in", "$gt", "$gte", "$lt", "$lte"})

DEFAULT_FILE_PICKER_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB

# Safe non-executable CAD, image, and data extensions permitted by `ui.file_picker`.
# Explicitly excludes scripts, executables, keys, and secrets (.py, .exe, .dll, .env, .cadkey.json, .pem, .key, ...).
SAFE_FILE_PICKER_EXTENSIONS = frozenset({
    ".stl", ".obj", ".glb", ".gltf", ".3mf", ".ply", ".fbx",
    ".step", ".stp", ".iges", ".igs", ".brep", ".dxf", ".svg", ".blend",
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff",
    ".csv", ".json", ".txt",
})

_EXECUTABLE_MAGIC_PREFIXES: Tuple[bytes, ...] = (
    b"MZ",                  # Windows PE (.exe / .dll)
    b"\x7fELF",             # Linux ELF binary / .so
    b"\xfe\xed\xfa\xce",    # macOS Mach-O 32-bit BE
    b"\xce\xfa\xed\xfe",    # macOS Mach-O 32-bit LE
    b"\xfe\xed\xfa\xcf",    # macOS Mach-O 64-bit BE
    b"\xcf\xfa\xed\xfe",    # macOS Mach-O 64-bit LE
    b"\xca\xfe\xba\xbe",    # macOS Universal / Java class
    b"#!",                  # POSIX shebang script
)


def _normalize_picker_extensions(extensions: Optional[Sequence[str]]) -> List[str]:
    """Validate and normalize ``ui.file_picker`` extensions against ``SAFE_FILE_PICKER_EXTENSIONS``."""
    if not extensions:
        return sorted(SAFE_FILE_PICKER_EXTENSIONS)
    out: List[str] = []
    for raw in extensions:
        ext = str(raw).strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        if ext not in SAFE_FILE_PICKER_EXTENSIONS:
            raise ValueError(
                f"Extension {ext!r} is not allowed in ui.file_picker "
                "(only safe 3D/CAD, image, and data formats are permitted)."
            )
        if ext not in out:
            out.append(ext)
    if not out:
        raise ValueError("ui.file_picker requires at least one valid extension.")
    return out


def validate_staged_file_header(path: Path) -> None:
    """
    Reject files whose leading magic bytes indicate a native executable or script.

    Args:
        path: Filesystem path to the staged file to inspect.
    """
    with open(path, "rb") as f:
        head = f.read(8)
    for magic in _EXECUTABLE_MAGIC_PREFIXES:
        if head.startswith(magic):
            raise ValueError(
                f"Refusing to stage '{path.name}': file header matches an executable/binary format."
            )


def stage_file_for_scene(
    src_path: Union[str, Path],
    key: str,
    *,
    dest_dir: Path,
    allowed_extensions: Optional[Sequence[str]] = None,
    max_bytes: int = DEFAULT_FILE_PICKER_MAX_BYTES,
) -> Path:
    """
    Host-side safe staging for ``ui.file_picker``: validates extension, file size, and
    non-executable header, then copies only the single chosen file into ``dest_dir``
    with non-executable permissions so the sandbox never sees the original host path.

    Args:
        src_path: Host path to the file chosen by the user.
        key: Parameter key associated with the file picker (used in the staged filename).
        dest_dir: Private sandbox-accessible directory where the validated copy will be written.
        allowed_extensions: Optional subset of safe extensions permitted for this picker.
        max_bytes: Maximum permitted file size in bytes.
    """
    src = Path(src_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Selected file does not exist: {src}")

    allowed = set(_normalize_picker_extensions(allowed_extensions))
    ext = src.suffix.lower()
    if ext not in allowed:
        raise ValueError(f"File extension {ext!r} is not allowed for picker '{key}' (allowed: {sorted(allowed)}).")

    size_b = int(src.stat().st_size)
    if max_bytes > 0 and size_b > max_bytes:
        raise ValueError(f"Selected file '{src.name}' ({size_b} bytes) exceeds {max_bytes} bytes limit.")

    validate_staged_file_header(src)

    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key).strip()) or "file"
    target_dir = Path(dest_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob(f"{safe_key}.*"):
        try:
            if old.is_file():
                old.unlink()
        except OSError:
            pass

    staged = target_dir / f"{safe_key}{ext}"
    shutil.copyfile(src, staged)
    try:
        os.chmod(staged, 0o600)
    except OSError:
        pass
    return staged


def _normalize_condition(cond: Optional[Dict[str, Any]], field_name: str) -> Optional[Dict[str, Any]]:
    """Validate and normalize a JSON-safe ``visible_when`` / ``enabled_when`` condition dict."""
    if cond is None:
        return None
    if not isinstance(cond, dict):
        raise ValueError(f"{field_name} must be a dict mapping parameter keys to expected values.")
    out: Dict[str, Any] = {}
    for k, v in cond.items():
        ks = str(k).strip()
        if not ks:
            raise ValueError(f"{field_name} keys must be non-empty strings.")
        if isinstance(v, tuple):
            v = list(v)
        elif isinstance(v, dict):
            for op in v:
                if op not in VALID_CONDITION_OPS:
                    raise ValueError(f"Unsupported condition operator {op!r} in {field_name}[{ks!r}].")
        out[ks] = v
    return out


def _attach_reactive_fields(
    spec: Dict[str, Any],
    *,
    visible_when: Optional[Dict[str, Any]] = None,
    enabled_when: Optional[Dict[str, Any]] = None,
    disabled: bool = False,
    width: Optional[int] = None,
    indent: int = 0,
) -> None:
    vw = _normalize_condition(visible_when, "visible_when")
    ew = _normalize_condition(enabled_when, "enabled_when")
    if vw is not None:
        spec["visible_when"] = vw
    if ew is not None:
        spec["enabled_when"] = ew
    if disabled:
        spec["disabled"] = True
    if width is not None:
        spec["width"] = int(width)
    if int(indent) > 0:
        spec["indent"] = int(indent)


def _normalize_vector_default(
    raw: Any,
    size: int,
    *,
    as_int: bool = False,
) -> List[Union[int, float]]:
    n = max(2, min(4, int(size)))
    if isinstance(raw, (list, tuple)):
        vals = list(raw)[:n]
    else:
        vals = [raw] if raw is not None else []
    while len(vals) < n:
        vals.append(0 if as_int else 0.0)
    return [int(round(float(v))) if as_int else float(v) for v in vals]


def _sanitize_color(color: Optional[Sequence[Union[int, float]]]) -> Optional[List[int]]:
    """Normalize an RGBA color sequence to 4 ints in [0, 255]."""
    if color is None:
        return None
    vals = list(color)
    if len(vals) == 3:
        vals.append(255)
    if len(vals) != 4:
        raise ValueError(f"Color must have 3 or 4 components, got {len(vals)}")
    # Support normalized 0..1 float colors if all values <= 1.0 and at least one is float
    if any(isinstance(v, float) for v in vals) and all(0.0 <= float(v) <= 1.0 for v in vals):
        return [int(max(0, min(255, round(float(v) * 255.0)))) for v in vals]
    return [int(max(0, min(255, round(float(v))))) for v in vals]


_WIDGET_TO_VALUE_TYPE: Dict[str, str] = {
    "slider_float": "float",
    "drag_float": "float",
    "input_float": "float",
    "slider_int": "int",
    "drag_int": "int",
    "input_int": "int",
    "checkbox": "bool",
    "selectable": "bool",
    "combo": "str",
    "radio_buttons": "str",
    "listbox": "str",
    "input_text": "str",
    "file_picker": "str",
    "drag_floatx": "vec_float",
    "drag_intx": "vec_int",
    "color_edit": "color",
}


def _normalize_vec3(value: Sequence[Union[int, float]], field_name: str) -> List[float]:
    vals = list(value)
    if len(vals) != 3:
        raise ValueError(f"HUD '{field_name}' must have 3 coordinates [x, y, z], got {len(vals)}.")
    return [float(vals[0]), float(vals[1]), float(vals[2])]


def _normalize_offset2(value: Optional[Sequence[Union[int, float]]], default: Tuple[float, float]) -> List[float]:
    if value is None:
        return [float(default[0]), float(default[1])]
    vals = list(value)
    if len(vals) != 2:
        raise ValueError(f"HUD 'offset' must have 2 coordinates [dx, dy], got {len(vals)}.")
    return [float(vals[0]), float(vals[1])]


class SceneUI:
    """
    Pure-Python declarative UI builder for CAD scenes.

    Usage inside a ``BaseScene`` subclass::

        def setup_ui(self, ui: SceneUI) -> None:
            with ui.section("Dimensions", default_open=True):
                ui.slider_float("width", label="Width (mm)", min=10.0, max=200.0)
                ui.checkbox("hollow", label="Hollow")
            ui.async_button("rebuild", label="Rebuild Mesh", action=self.construct_model)
    """

    def __init__(self, scene: Optional[Any] = None) -> None:
        self._scene = scene
        self._root_controls: List[Dict[str, Any]] = []
        self._hud_elements: List[Dict[str, Any]] = []
        self._container_stack: List[List[Dict[str, Any]]] = [self._root_controls]
        self._params: Dict[str, Dict[str, Any]] = {}
        self._param_callbacks: Dict[str, Callable[[Any], Any]] = {}
        self._action_callbacks: Dict[str, Optional[Callable[[], Any]]] = {}
        self._control_count: int = 0

    def _current_list(self) -> List[Dict[str, Any]]:
        return self._container_stack[-1]

    def _register_control(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        if self._control_count >= MAX_UI_CONTROLS:
            raise ValueError(f"SceneUI exceeded maximum of {MAX_UI_CONTROLS} controls.")
        self._control_count += 1
        self._current_list().append(spec)
        return spec

    def _register_hud(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        if self._control_count >= MAX_UI_CONTROLS:
            raise ValueError(f"SceneUI exceeded maximum of {MAX_UI_CONTROLS} controls.")
        self._control_count += 1
        self._hud_elements.append(spec)
        return spec

    def _resolve_default(self, key: str, default: Any, fallback: Any) -> Any:
        if default is not None:
            return default
        if self._scene is not None and hasattr(self._scene, key):
            return getattr(self._scene, key)
        return fallback

    def _register_param(
        self,
        key: str,
        widget_type: str,
        spec: Dict[str, Any],
        on_change: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        key_s = str(key).strip()
        if not key_s:
            raise ValueError("Parameter key must be a non-empty string.")
        new_vtype = _WIDGET_TO_VALUE_TYPE.get(widget_type)
        existing = self._params.get(key_s)
        if existing is not None:
            old_vtype = existing.get("value_type")
            if old_vtype and new_vtype and old_vtype != new_vtype:
                raise ValueError(
                    f"Parameter key {key_s!r} cannot be shared between incompatible value types "
                    f"{old_vtype!r} and {new_vtype!r}."
                )
        self._params[key_s] = {
            "key": key_s,
            "type": widget_type,
            "value_type": new_vtype,
            "label": str(spec.get("label", key_s)).strip(),
            "default": spec.get("default"),
            "min": spec.get("min"),
            "max": spec.get("max"),
            "size": spec.get("size"),
            "items": spec.get("items"),
            "rebuild": bool(spec.get("rebuild", True)),
        }
        if on_change is not None:
            self._param_callbacks[key_s] = on_change

    # ------------------------------------------------------------------
    # Containers
    # ------------------------------------------------------------------

    @contextmanager
    def section(
        self,
        label: str,
        default_open: bool = True,
        *,
        key: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
    ) -> Iterator[None]:
        """
        Create a collapsible section container.

        Args:
            label: Section header title.
            default_open: Whether the collapsible section, tree node, or HUD panel starts expanded.
            key: Optional container key for live ``set_ui_visible()`` / ``set_ui_open()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
        """
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "section",
            "label": str(label),
            "default_open": bool(default_open),
            "children": children,
        }
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when)
        self._register_control(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    @contextmanager
    def group(
        self,
        horizontal: bool = False,
        *,
        key: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        indent: int = 0,
    ) -> Iterator[None]:
        """
        Create a vertical or horizontal layout group.

        Args:
            horizontal: Lay out child controls or radio options horizontally in a single row.
            key: Optional container key for live ``set_ui_visible()`` / ``set_ui_enabled()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            indent: Left indentation offset in pixels.
        """
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "group",
            "horizontal": bool(horizontal),
            "children": children,
        }
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, indent=indent)
        self._register_control(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    @contextmanager
    def tree_node(
        self,
        label: str,
        default_open: bool = False,
        *,
        key: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        indent: int = 0,
    ) -> Iterator[None]:
        """
        Create an expandable hierarchical tree node container.

        Args:
            label: Tree node header title.
            default_open: Whether the collapsible section, tree node, or HUD panel starts expanded.
            key: Optional container key for live ``set_ui_visible()`` / ``set_ui_open()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            indent: Left indentation offset in pixels.
        """
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "tree_node",
            "label": str(label),
            "default_open": bool(default_open),
            "children": children,
        }
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, indent=indent)
        self._register_control(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    @contextmanager
    def tabs(
        self,
        *,
        key: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        indent: int = 0,
    ) -> Iterator[None]:
        """
        Create a horizontal tab bar container (use ``with ui.tab("Label"):`` inside).

        Args:
            key: Optional tab-bar key for live ``set_ui_visible()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            indent: Left indentation offset in pixels.
        """
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "tabs",
            "children": children,
        }
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when, indent=indent)
        self._register_control(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    @contextmanager
    def tab(
        self,
        label: str,
        *,
        key: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
    ) -> Iterator[None]:
        """
        Create a single tab page inside a ``with ui.tabs():`` container.

        Args:
            label: Tab title displayed in the tab bar.
            key: Optional tab key for live ``set_ui_visible()`` / ``set_ui_label()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "tab",
            "label": str(label),
            "children": children,
        }
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_control(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    # ------------------------------------------------------------------
    # Value Controls
    # ------------------------------------------------------------------

    def slider_float(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[float] = None,
        min: float = 0.0,
        max: float = 100.0,
        format: str = "%.2f",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[float], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a bounded horizontal floating-point slider bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Minimum slider value (default ``0.0``).
            max: Maximum slider value (default ``100.0``).
            format: Printf-style numeric display format string (e.g. ``"%.2f"``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = float(self._resolve_default(key, default, min))
        spec: Dict[str, Any] = {
            "type": "slider_float",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "min": float(min),
            "max": float(max),
            "format": str(format),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "slider_float", spec, on_change=on_change)
        return str(key)

    def slider_int(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[int] = None,
        min: int = 0,
        max: int = 100,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[int], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a bounded horizontal integer slider bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Minimum integer slider value (default ``0``).
            max: Maximum integer slider value (default ``100``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = int(self._resolve_default(key, default, min))
        spec: Dict[str, Any] = {
            "type": "slider_int",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "min": int(min),
            "max": int(max),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "slider_int", spec, on_change=on_change)
        return str(key)

    def drag_float(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[float] = None,
        min: Optional[float] = None,
        max: Optional[float] = None,
        speed: float = 0.5,
        format: str = "%.2f",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[float], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a click-and-drag floating-point input bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            speed: Drag sensitivity per pixel of mouse movement.
            format: Printf-style numeric display format string (e.g. ``"%.2f"``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = float(self._resolve_default(key, default, 0.0))
        spec: Dict[str, Any] = {
            "type": "drag_float",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "min": float(min) if min is not None else None,
            "max": float(max) if max is not None else None,
            "speed": float(speed),
            "format": str(format),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "drag_float", spec, on_change=on_change)
        return str(key)

    def drag_int(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[int] = None,
        min: Optional[int] = None,
        max: Optional[int] = None,
        speed: float = 1.0,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[int], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a click-and-drag integer input bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            speed: Drag sensitivity per pixel of mouse movement.
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = int(self._resolve_default(key, default, 0))
        spec: Dict[str, Any] = {
            "type": "drag_int",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "min": int(min) if min is not None else None,
            "max": int(max) if max is not None else None,
            "speed": float(speed),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "drag_int", spec, on_change=on_change)
        return str(key)

    def drag_floatx(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[Sequence[float]] = None,
        size: int = 3,
        min: Optional[float] = None,
        max: Optional[float] = None,
        speed: float = 0.5,
        format: str = "%.2f",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[Tuple[float, ...]], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Multi-component float drag input (2–4 components, e.g. XYZ position/rotation/scale).

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            size: Number of vector components (clamped to ``2``–``4``).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            speed: Drag sensitivity per pixel of mouse movement.
            format: Printf-style numeric display format string (e.g. ``"%.2f"``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        n = 2 if int(size) < 2 else (4 if int(size) > 4 else int(size))
        raw_val = self._resolve_default(key, default, [0.0] * n)
        val = _normalize_vector_default(raw_val, n, as_int=False)
        spec: Dict[str, Any] = {
            "type": "drag_floatx",
            "key": str(key),
            "label": str(label if label is not None else key),
            "size": n,
            "default": val,
            "min": float(min) if min is not None else None,
            "max": float(max) if max is not None else None,
            "speed": float(speed),
            "format": str(format),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "drag_floatx", spec, on_change=on_change)
        return str(key)

    def vec2(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[Sequence[float]] = None,
        min: Optional[float] = None,
        max: Optional[float] = None,
        speed: float = 0.5,
        format: str = "%.2f",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[Tuple[float, ...]], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        2-component float vector input (alias for ``drag_floatx(..., size=2)``).

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            speed: Drag sensitivity per pixel of mouse movement.
            format: Printf-style numeric display format string (e.g. ``"%.2f"``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        return self.drag_floatx(
            key, label=label, default=default, size=2, min=min, max=max,
            speed=speed, format=format, tooltip=tooltip, rebuild=rebuild,
            on_change=on_change, visible_when=visible_when, enabled_when=enabled_when,
            disabled=disabled, width=width, indent=indent,
        )

    def vec3(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[Sequence[float]] = None,
        min: Optional[float] = None,
        max: Optional[float] = None,
        speed: float = 0.5,
        format: str = "%.2f",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[Tuple[float, ...]], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        3-component XYZ float vector input (alias for ``drag_floatx(..., size=3)``).

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            speed: Drag sensitivity per pixel of mouse movement.
            format: Printf-style numeric display format string (e.g. ``"%.2f"``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        return self.drag_floatx(
            key, label=label, default=default, size=3, min=min, max=max,
            speed=speed, format=format, tooltip=tooltip, rebuild=rebuild,
            on_change=on_change, visible_when=visible_when, enabled_when=enabled_when,
            disabled=disabled, width=width, indent=indent,
        )

    def drag_intx(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[Sequence[int]] = None,
        size: int = 3,
        min: Optional[int] = None,
        max: Optional[int] = None,
        speed: float = 1.0,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[Tuple[int, ...]], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Multi-component integer drag input (2–4 components, e.g. grid resolution).

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            size: Number of vector components (clamped to ``2``–``4``).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            speed: Drag sensitivity per pixel of mouse movement.
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        n = 2 if int(size) < 2 else (4 if int(size) > 4 else int(size))
        raw_val = self._resolve_default(key, default, [0] * n)
        val = _normalize_vector_default(raw_val, n, as_int=True)
        spec: Dict[str, Any] = {
            "type": "drag_intx",
            "key": str(key),
            "label": str(label if label is not None else key),
            "size": n,
            "default": val,
            "min": int(min) if min is not None else None,
            "max": int(max) if max is not None else None,
            "speed": float(speed),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "drag_intx", spec, on_change=on_change)
        return str(key)

    def input_float(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[float] = None,
        min: Optional[float] = None,
        max: Optional[float] = None,
        step: float = 1.0,
        format: str = "%.3f",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[float], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Exact numeric float input box with +/- step buttons.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            step: Increment/decrement step size for the ``+/-`` buttons.
            format: Printf-style numeric display format string (e.g. ``"%.2f"``).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = float(self._resolve_default(key, default, 0.0))
        spec: Dict[str, Any] = {
            "type": "input_float",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "min": float(min) if min is not None else None,
            "max": float(max) if max is not None else None,
            "step": float(step),
            "format": str(format),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "input_float", spec, on_change=on_change)
        return str(key)

    def input_int(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[int] = None,
        min: Optional[int] = None,
        max: Optional[int] = None,
        step: int = 1,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[int], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Exact numeric integer input box with +/- step buttons.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            min: Optional lower bound for the numeric value.
            max: Optional upper bound for the numeric value.
            step: Increment/decrement step size for the ``+/-`` buttons.
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = int(self._resolve_default(key, default, 0))
        spec: Dict[str, Any] = {
            "type": "input_int",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "min": int(min) if min is not None else None,
            "max": int(max) if max is not None else None,
            "step": int(step),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "input_int", spec, on_change=on_change)
        return str(key)

    def checkbox(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[bool] = None,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[bool], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
    ) -> str:
        """
        Add a boolean on/off checkbox toggle bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
        """
        val = bool(self._resolve_default(key, default, False))
        spec: Dict[str, Any] = {
            "type": "checkbox",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled)
        self._register_control(spec)
        self._register_param(key, "checkbox", spec, on_change=on_change)
        return str(key)

    def combo(
        self,
        key: str,
        items: Sequence[str],
        label: Optional[str] = None,
        default: Optional[str] = None,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[str], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a dropdown combo box selector bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            items: Sequence of selectable string choices.
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        item_list = [str(it) for it in items]
        fallback = item_list[0] if item_list else ""
        val = str(self._resolve_default(key, default, fallback))
        spec: Dict[str, Any] = {
            "type": "combo",
            "key": str(key),
            "label": str(label if label is not None else key),
            "items": item_list,
            "default": val,
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "combo", spec, on_change=on_change)
        return str(key)

    def radio_buttons(
        self,
        key: str,
        items: Sequence[str],
        label: Optional[str] = None,
        default: Optional[str] = None,
        horizontal: bool = False,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[str], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        indent: int = 0,
    ) -> str:
        """
        Mutually-exclusive radio button group.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            items: Sequence of selectable string choices.
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            horizontal: Lay out child controls or radio options horizontally in a single row.
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            indent: Left indentation offset in pixels.
        """
        item_list = [str(it) for it in items]
        fallback = item_list[0] if item_list else ""
        val = str(self._resolve_default(key, default, fallback))
        spec: Dict[str, Any] = {
            "type": "radio_buttons",
            "key": str(key),
            "label": str(label if label is not None else key),
            "items": item_list,
            "default": val,
            "horizontal": bool(horizontal),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, indent=indent)
        self._register_control(spec)
        self._register_param(key, "radio_buttons", spec, on_change=on_change)
        return str(key)

    def listbox(
        self,
        key: str,
        items: Sequence[str],
        label: Optional[str] = None,
        default: Optional[str] = None,
        num_items: int = 5,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[str], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Scrollable single-select list box.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            items: Sequence of selectable string choices.
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            num_items: Number of visible rows in the scrollable list box.
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        item_list = [str(it) for it in items]
        fallback = item_list[0] if item_list else ""
        val = str(self._resolve_default(key, default, fallback))
        spec: Dict[str, Any] = {
            "type": "listbox",
            "key": str(key),
            "label": str(label if label is not None else key),
            "items": item_list,
            "default": val,
            "num_items": max(1, int(num_items)),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "listbox", spec, on_change=on_change)
        return str(key)

    def selectable(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[bool] = None,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[bool], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Clickable/toggleable row item (great inside ``ui.tree_node`` or lists).

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = bool(self._resolve_default(key, default, False))
        spec: Dict[str, Any] = {
            "type": "selectable",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "selectable", spec, on_change=on_change)
        return str(key)

    def input_text(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[str] = None,
        tooltip: Optional[str] = None,
        rebuild: bool = False,
        on_change: Optional[Callable[[str], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a single-line text input box bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        val = str(self._resolve_default(key, default, ""))
        spec: Dict[str, Any] = {
            "type": "input_text",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "input_text", spec, on_change=on_change)
        return str(key)

    def file_picker(
        self,
        key: str,
        label: Optional[str] = None,
        extensions: Optional[Sequence[str]] = None,
        default: Optional[str] = None,
        button_label: str = "Browse...",
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[str], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Host-mediated safe file picker.

        Only opens on an explicit user click in the host viewer; the host validates the
        extension, size, and non-executable header and stages a copy of that single file
        inside the worker's isolated temp folder without exposing host paths.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            extensions: Allowed file extensions (e.g. ``[".stl", ".obj"]``); restricted to the safe non-executable allowlist.
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            button_label: Caption displayed on the browse button.
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        exts = _normalize_picker_extensions(extensions)
        val = str(self._resolve_default(key, default, ""))
        spec: Dict[str, Any] = {
            "type": "file_picker",
            "key": str(key),
            "label": str(label if label is not None else key),
            "extensions": exts,
            "button_label": str(button_label),
            "default": val,
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._register_param(key, "file_picker", spec, on_change=on_change)
        return str(key)

    def color_edit(
        self,
        key: str,
        label: Optional[str] = None,
        default: Optional[Sequence[Union[int, float]]] = None,
        tooltip: Optional[str] = None,
        rebuild: bool = True,
        on_change: Optional[Callable[[Tuple[int, int, int, int]], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
    ) -> str:
        """
        Add an RGBA color picker (0–255) bound to ``self.<key>``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            default: Initial value (defaults to ``getattr(self, key)`` if present on the scene).
            tooltip: Optional hover tooltip text.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            on_change: Optional callback invoked with the new value whenever the control changes.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
        """
        raw_val = self._resolve_default(key, default, (200, 200, 200, 255))
        val = _sanitize_color(raw_val) or [200, 200, 200, 255]
        spec: Dict[str, Any] = {
            "type": "color_edit",
            "key": str(key),
            "label": str(label if label is not None else key),
            "default": val,
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled)
        self._register_control(spec)
        self._register_param(key, "color_edit", spec, on_change=on_change)
        return str(key)

    # ------------------------------------------------------------------
    # Actions & Live/Static Display
    # ------------------------------------------------------------------

    def button(
        self,
        key: str,
        label: Optional[str] = None,
        tooltip: Optional[str] = None,
        action: Optional[Callable[[], Any]] = None,
        rebuild: bool = True,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Add a synchronous action button (pass ``rebuild=False`` for UI-only actions).

        Args:
            key: Unique action identifier (also passed to ``on_action(key)`` if ``action`` is omitted).
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            tooltip: Optional hover tooltip text.
            action: Optional zero-argument callback executed when the button is clicked.
            rebuild: Whether changing this control or clicking this button triggers ``construct_model()``.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        key_s = str(key).strip()
        if not key_s:
            raise ValueError("Button key must be a non-empty string.")
        spec: Dict[str, Any] = {
            "type": "button",
            "key": key_s,
            "label": str(label if label is not None else key_s),
            "rebuild": bool(rebuild),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._action_callbacks[key_s] = action
        return key_s

    def async_button(
        self,
        key: str,
        label: str = "Apply Changes",
        busy_label: str = "Applying... {percent}%",
        tooltip: Optional[str] = None,
        action: Optional[Callable[[], Any]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
        disabled: bool = False,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Declarative non-blocking button for heavy rebuilds with live progress.

        Args:
            key: Unique action identifier for the background task.
            label: Display label shown next to or on the control (defaults to ``key`` when omitted).
            busy_label: Label template shown while an async action runs (supports ``{percent}``, ``{pct}``, ``{progress}``, ``{elapsed}``, ``{time}``, ``{stage}``).
            tooltip: Optional hover tooltip text.
            action: Optional zero-argument callback executed when the button is clicked.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
            disabled: If ``True``, render the control initially disabled (read-only).
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        key_s = str(key).strip()
        if not key_s:
            raise ValueError("Async button key must be a non-empty string.")
        spec: Dict[str, Any] = {
            "type": "async_button",
            "key": key_s,
            "label": str(label),
            "busy_label": str(busy_label),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when, disabled=disabled, width=width, indent=indent)
        self._register_control(spec)
        self._action_callbacks[key_s] = action
        return key_s

    def text(
        self,
        content: str,
        color: Optional[Sequence[Union[int, float]]] = None,
        wrap: int = 340,
        *,
        key: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        indent: int = 0,
    ) -> Optional[str]:
        """
        Add a static or live-updatable text line (updatable via ``self.set_ui_text()``).

        Args:
            content: Text message to display.
            color: Optional RGB or RGBA color tuple (``0–255``).
            wrap: Text wrap width in pixels.
            key: Optional widget key required for live updates via ``self.set_ui_text()``.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            indent: Left indentation offset in pixels.
        """
        spec: Dict[str, Any] = {
            "type": "text",
            "content": str(content),
            "wrap": int(wrap),
        }
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        if color is not None:
            spec["color"] = _sanitize_color(color)
        _attach_reactive_fields(spec, visible_when=visible_when, indent=indent)
        self._register_control(spec)
        return spec.get("key")

    def progress_bar(
        self,
        key: str,
        default: float = 0.0,
        overlay: str = "",
        tooltip: Optional[str] = None,
        visible_when: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> str:
        """
        Read-only progress/meter bar (0.0..1.0) updatable live via ``self.set_ui_progress()``.

        Args:
            key: Parameter/widget identifier bound to ``self.<key>`` (or optional key for ``set_ui_*`` mutations).
            default: Initial progress fraction in ``[0.0, 1.0]``.
            overlay: Optional text overlaid on top of the progress bar.
            tooltip: Optional hover tooltip text.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        key_s = str(key).strip()
        if not key_s:
            raise ValueError("Progress bar key must be a non-empty string.")
        spec: Dict[str, Any] = {
            "type": "progress_bar",
            "key": key_s,
            "default": float(max(0.0, min(1.0, float(default)))),
            "overlay": str(overlay),
        }
        if tooltip:
            spec["tooltip"] = str(tooltip)
        _attach_reactive_fields(spec, visible_when=visible_when, width=width, indent=indent)
        self._register_control(spec)
        return key_s

    def callout(
        self,
        content: str,
        level: str = "info",
        title: Optional[str] = None,
        *,
        key: Optional[str] = None,
        wrap: int = 320,
        visible_when: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        indent: int = 0,
    ) -> Optional[str]:
        """
        Styled bordered info/success/warning/error box (updatable live via ``self.set_ui_callout()``).

        Args:
            content: Text message to display.
            level: Visual severity style: ``"info"``, ``"success"``, ``"warning"``, or ``"error"``.
            title: Optional heading title displayed at the top of the card or HUD panel.
            key: Optional widget key required for live updates via ``self.set_ui_callout()``.
            wrap: Text wrap width in pixels.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            width: Optional fixed widget width in pixels.
            indent: Left indentation offset in pixels.
        """
        lvl = str(level).strip().lower()
        if lvl not in VALID_CALLOUT_LEVELS:
            raise ValueError(f"Unsupported callout level {level!r}; expected one of {sorted(VALID_CALLOUT_LEVELS)}.")
        spec: Dict[str, Any] = {
            "type": "callout",
            "level": lvl,
            "content": str(content),
            "wrap": int(wrap),
        }
        if title:
            spec["title"] = str(title)
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when, width=width, indent=indent)
        self._register_control(spec)
        return spec.get("key")

    def separator(self, *, key: Optional[str] = None, visible_when: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Add a horizontal visual divider line.

        Args:
            key: Optional widget key for live ``set_ui_visible()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        spec: Dict[str, Any] = {"type": "separator"}
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_control(spec)
        return spec.get("key")

    def spacer(self, height: int = 4, *, key: Optional[str] = None, visible_when: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Add vertical spacing of ``height`` pixels.

        Args:
            height: Height in pixels (or optional fixed height for HUD panels).
            key: Optional widget key for live ``set_ui_visible()`` mutations.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        spec: Dict[str, Any] = {"type": "spacer", "height": int(max(0, height))}
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_control(spec)
        return spec.get("key")

    # ------------------------------------------------------------------
    # Viewport HUD Overlays (Screen-Space & 3D World-Space, Read-Only & Interactive)
    # ------------------------------------------------------------------

    @contextmanager
    def hud_panel(
        self,
        title: Optional[str] = None,
        *,
        key: Optional[str] = None,
        anchor: str = "top-right",
        offset: Sequence[Union[int, float]] = (14.0, 14.0),
        width: int = 240,
        height: Optional[int] = None,
        collapsible: bool = True,
        default_open: bool = True,
        bg_alpha: int = 210,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
    ) -> Iterator[None]:
        """
        Create a floating screen-space HUD panel over the 3D viewport.

        Any ``SceneUI`` widgets placed inside ``with ui.hud_panel(...):`` (sliders, drags,
        buttons, checkboxes, combos, text, progress bars, callouts) become live interactive
        tweak controls floating over the viewport.

        Args:
            title: Optional heading title displayed at the top of the card or HUD panel.
            key: Optional HUD panel key for live ``set_ui_visible()`` / ``set_ui_open()`` mutations.
            anchor: Screen-space corner/edge anchor (``"top-left"``, ``"top-right"``, ``"bottom-left"``, ``"bottom-right"``, ``"top-center"``, ``"bottom-center"``).
            offset: Screen-space ``(dx, dy)`` pixel offset from the anchor or projected 3D point.
            width: Optional fixed widget width in pixels.
            height: Height in pixels (or optional fixed height for HUD panels).
            collapsible: If ``True``, render a fold toggle on the HUD title bar that collapses the panel cleanly.
            default_open: Whether the collapsible section, tree node, or HUD panel starts expanded.
            bg_alpha: Background opacity (``40–255``).
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
        """
        anc = str(anchor).strip().lower()
        if anc not in VALID_HUD_ANCHORS:
            raise ValueError(f"Unsupported HUD anchor {anchor!r}; expected one of {sorted(VALID_HUD_ANCHORS)}.")
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "hud_panel",
            "anchor": anc,
            "offset": _normalize_offset2(offset, (14.0, 14.0)),
            "width": int(max(120, width)),
            "height": int(max(40, height)) if height is not None else None,
            "collapsible": bool(collapsible),
            "default_open": bool(default_open),
            "bg_alpha": int(max(40, min(255, int(bg_alpha)))),
            "children": children,
        }
        if title:
            spec["title"] = str(title)
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when)
        self._register_hud(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    @contextmanager
    def world_hud(
        self,
        position: Sequence[Union[int, float]],
        title: Optional[str] = None,
        *,
        key: Optional[str] = None,
        offset: Sequence[Union[int, float]] = (18.0, -18.0),
        width: int = 210,
        height: Optional[int] = None,
        collapsible: bool = True,
        default_open: bool = True,
        leader_line: bool = True,
        color: Optional[Sequence[Union[int, float]]] = None,
        bg_alpha: int = 215,
        visible_when: Optional[Dict[str, Any]] = None,
        enabled_when: Optional[Dict[str, Any]] = None,
    ) -> Iterator[None]:
        """
        Create a 3D world-space HUD card pinned to ``position=(x, y, z)`` in mm.

        Follows the 3D point as the camera orbits/pans/zooms and supports any interactive
        ``SceneUI`` controls (sliders, buttons, checkboxes, readouts) directly on the model.

        Args:
            position: 3D world-space anchor point ``(x, y, z)`` in mm.
            title: Optional heading title displayed at the top of the card or HUD panel.
            key: Optional HUD card key for live ``set_hud_position()`` / ``set_ui_visible()`` mutations.
            offset: Screen-space ``(dx, dy)`` pixel offset from the anchor or projected 3D point.
            width: Optional fixed widget width in pixels.
            height: Height in pixels (or optional fixed height for HUD panels).
            collapsible: If ``True``, render a fold toggle on the HUD title bar that collapses the panel cleanly.
            default_open: Whether the collapsible section, tree node, or HUD panel starts expanded.
            leader_line: If ``True``, draw a leader line connecting the 3D anchor point to the card or badge.
            color: Optional RGB or RGBA color tuple (``0–255``).
            bg_alpha: Background opacity (``40–255``).
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
            enabled_when: Declarative enabled-state condition dict evaluated against current scene parameters.
        """
        if len(self._container_stack) >= MAX_NESTING_DEPTH:
            raise ValueError(f"SceneUI exceeded maximum nesting depth of {MAX_NESTING_DEPTH}.")
        children: List[Dict[str, Any]] = []
        spec: Dict[str, Any] = {
            "type": "world_hud",
            "position": _normalize_vec3(position, "position"),
            "offset": _normalize_offset2(offset, (18.0, -18.0)),
            "width": int(max(120, width)),
            "height": int(max(40, height)) if height is not None else None,
            "collapsible": bool(collapsible),
            "default_open": bool(default_open),
            "leader_line": bool(leader_line),
            "bg_alpha": int(max(40, min(255, int(bg_alpha)))),
            "children": children,
        }
        if title:
            spec["title"] = str(title)
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        if color is not None:
            spec["color"] = _sanitize_color(color)
        _attach_reactive_fields(spec, visible_when=visible_when, enabled_when=enabled_when)
        self._register_hud(spec)
        self._container_stack.append(children)
        try:
            yield
        finally:
            self._container_stack.pop()

    def hud_badge(
        self,
        content: str,
        *,
        key: Optional[str] = None,
        position: Optional[Sequence[Union[int, float]]] = None,
        anchor: str = "top-right",
        offset: Sequence[Union[int, float]] = (14.0, 14.0),
        color: Optional[Sequence[Union[int, float]]] = None,
        bg_color: Optional[Sequence[Union[int, float]]] = None,
        dot: bool = True,
        leader_line: bool = True,
        visible_when: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Draw a compact HUD text pill in screen space (``position=None``) or 3D world space (``position=(x,y,z)``).

        Args:
            content: Text message to display.
            key: Optional badge key for live ``set_ui_text()`` / ``set_hud_position()`` mutations.
            position: 3D world-space anchor coordinates ``(x, y, z)`` in mm (or ``None`` for screen-space).
            anchor: Screen-space corner/edge anchor (``"top-left"``, ``"top-right"``, ``"bottom-left"``, ``"bottom-right"``, ``"top-center"``, ``"bottom-center"``).
            offset: Screen-space ``(dx, dy)`` pixel offset from the anchor or projected 3D point.
            color: Optional RGB or RGBA color tuple (``0–255``).
            bg_color: Optional RGBA background color tuple (``0–255``).
            dot: If ``True``, draw a colored indicator dot at the 3D anchor point.
            leader_line: If ``True``, draw a leader line connecting the 3D anchor point to the card or badge.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        anc = str(anchor).strip().lower()
        if position is None and anc not in VALID_HUD_ANCHORS:
            raise ValueError(f"Unsupported HUD anchor {anchor!r}; expected one of {sorted(VALID_HUD_ANCHORS)}.")
        spec: Dict[str, Any] = {
            "type": "hud_badge",
            "content": str(content),
            "anchor": anc,
            "offset": _normalize_offset2(offset, (14.0, 14.0)),
            "dot": bool(dot),
            "leader_line": bool(leader_line),
        }
        if position is not None:
            spec["position"] = _normalize_vec3(position, "position")
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        if color is not None:
            spec["color"] = _sanitize_color(color)
        if bg_color is not None:
            spec["bg_color"] = _sanitize_color(bg_color)
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_hud(spec)
        return spec.get("key")

    def hud_line(
        self,
        start: Sequence[Union[int, float]],
        end: Sequence[Union[int, float]],
        *,
        key: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[Sequence[Union[int, float]]] = None,
        thickness: float = 2.0,
        arrow_start: bool = False,
        arrow_end: bool = False,
        visible_when: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Draw a 3D world-space callout/dimension line between ``start`` and ``end`` with optional midpoint label.

        Args:
            start: 3D start point ``(x, y, z)`` in mm.
            end: 3D end point ``(x, y, z)`` in mm.
            key: Optional line key for live ``set_ui(key, start=..., end=..., label=...)`` mutations.
            label: Optional text label rendered at the midpoint of the line.
            color: Optional RGB or RGBA color tuple (``0–255``).
            thickness: Line stroke thickness in pixels.
            arrow_start: If ``True``, draw an arrowhead at ``start``.
            arrow_end: If ``True``, draw an arrowhead at ``end``.
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        spec: Dict[str, Any] = {
            "type": "hud_line",
            "start": _normalize_vec3(start, "start"),
            "end": _normalize_vec3(end, "end"),
            "thickness": float(max(0.5, min(12.0, float(thickness)))),
            "arrow_start": bool(arrow_start),
            "arrow_end": bool(arrow_end),
        }
        if label:
            spec["label"] = str(label)
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        if color is not None:
            spec["color"] = _sanitize_color(color)
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_hud(spec)
        return spec.get("key")

    def hud_marker(
        self,
        position: Sequence[Union[int, float]],
        *,
        key: Optional[str] = None,
        label: Optional[str] = None,
        radius: float = 5.0,
        color: Optional[Sequence[Union[int, float]]] = None,
        visible_when: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Draw a 3D world-space point marker/crosshair with optional label at ``position=(x, y, z)``.

        Args:
            position: 3D world-space marker coordinates ``(x, y, z)`` in mm.
            key: Optional marker key for live ``set_hud_position()`` / ``set_ui_label()`` mutations.
            label: Optional text label rendered beside the marker.
            radius: Screen-space marker radius in pixels.
            color: Optional RGB or RGBA color tuple (``0–255``).
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        spec: Dict[str, Any] = {
            "type": "hud_marker",
            "position": _normalize_vec3(position, "position"),
            "radius": float(max(2.0, min(24.0, float(radius)))),
        }
        if label:
            spec["label"] = str(label)
        if key is not None and str(key).strip():
            spec["key"] = str(key).strip()
        if color is not None:
            spec["color"] = _sanitize_color(color)
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_hud(spec)
        return spec.get("key")

    def hud_handle(
        self,
        key: str,
        position: Sequence[Union[int, float]],
        *,
        params: Dict[str, Dict[str, Any]],
        mode: str = "plane",
        axis: Sequence[Union[int, float]] = (0.0, 0.0, 1.0),
        u_axis: Optional[Sequence[Union[int, float]]] = None,
        v_axis: Optional[Sequence[Union[int, float]]] = None,
        center: Optional[Sequence[Union[int, float]]] = None,
        label: Optional[str] = None,
        color: Optional[Sequence[Union[int, float]]] = None,
        radius: float = 9.0,
        shape: str = "diamond",
        rebuild: bool = True,
        visible_when: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Add a directly draggable 3D viewport handle that updates one or more scene parameters live.

        Args:
            key: Unique handle identifier (updatable via ``set_hud_position(key, pos)`` / ``set_ui(key, center=...)``).
            position: 3D world-space handle position ``(x, y, z)`` in mm.
            params: Mapping of ``param_key -> {"axis": "u"|"v"|"angle", "scale": 1.0, "min": ..., "max": ...}``.
                Multiple entries let a single 2D ``"plane"`` drag update several parameters simultaneously!
            mode: ``"axis"`` (1D linear drag along ``axis``), ``"plane"`` (2D drag in plane perpendicular to ``axis``),
                or ``"rotate"`` (angular drag around ``axis`` pivoted at ``center``).
            axis: Drag direction (for ``"axis"``) or plane/rotation normal (for ``"plane"``/``"rotate"``).
            u_axis: Optional explicit first tangent axis for ``"plane"`` mode.
            v_axis: Optional explicit second tangent axis for ``"plane"`` mode.
            center: Optional 3D rotation pivot ``(x, y, z)`` for ``"rotate"`` mode.
            label: Optional hover/drag tooltip label.
            color: Optional RGBA accent color.
            radius: Screen-space handle radius in pixels.
            shape: ``"diamond"``, ``"circle"``, ``"arrow"``, or ``"ring"``.
            rebuild: Whether dragging triggers ``construct_model()`` live (default ``True``).
            visible_when: Declarative visibility condition dict evaluated against current scene parameters.
        """
        key_s = str(key).strip()
        if not key_s:
            raise ValueError("HUD handle 'key' must be a non-empty string.")
        mode_s = str(mode).strip().lower()
        if mode_s not in VALID_HUD_HANDLE_MODES:
            raise ValueError(f"Unsupported HUD handle mode {mode!r}; expected one of {sorted(VALID_HUD_HANDLE_MODES)}.")
        shape_s = str(shape).strip().lower()
        if shape_s not in VALID_HUD_HANDLE_SHAPES:
            raise ValueError(f"Unsupported HUD handle shape {shape!r}; expected one of {sorted(VALID_HUD_HANDLE_SHAPES)}.")
        if not isinstance(params, dict) or not params:
            raise ValueError("HUD handle 'params' must be a non-empty dict mapping param keys to drag configs.")

        norm_params: Dict[str, Dict[str, Any]] = {}
        for pk, cfg in params.items():
            pk_s = str(pk).strip()
            if not pk_s or not isinstance(cfg, dict):
                raise ValueError(f"Invalid HUD handle param mapping for {pk!r}.")
            entry: Dict[str, Any] = {
                "axis": str(cfg.get("axis", "angle" if mode_s == "rotate" else "u")).strip().lower(),
                "scale": float(cfg.get("scale", 1.0)),
            }
            if cfg.get("min") is not None:
                entry["min"] = float(cfg["min"])
            if cfg.get("max") is not None:
                entry["max"] = float(cfg["max"])
            norm_params[pk_s] = entry

        spec: Dict[str, Any] = {
            "type": "hud_handle",
            "key": key_s,
            "position": _normalize_vec3(position, "position"),
            "mode": mode_s,
            "axis": _normalize_vec3(axis, "axis"),
            "params": norm_params,
            "radius": float(max(4.0, min(28.0, float(radius)))),
            "shape": shape_s,
            "rebuild": bool(rebuild),
        }
        if u_axis is not None:
            spec["u_axis"] = _normalize_vec3(u_axis, "u_axis")
        if v_axis is not None:
            spec["v_axis"] = _normalize_vec3(v_axis, "v_axis")
        if center is not None:
            spec["center"] = _normalize_vec3(center, "center")
        if label:
            spec["label"] = str(label)
        if color is not None:
            spec["color"] = _sanitize_color(color)
        _attach_reactive_fields(spec, visible_when=visible_when)
        self._register_hud(spec)
        return key_s

    # ------------------------------------------------------------------
    # Serialization & Validation
    # ------------------------------------------------------------------

    @property
    def params(self) -> Dict[str, Dict[str, Any]]:
        """Shallow copy of registered parameter specs keyed by parameter name."""
        return dict(self._params)

    @property
    def param_callbacks(self) -> Dict[str, Callable[[Any], Any]]:
        """Shallow copy of registered per-parameter ``on_change`` callbacks."""
        return dict(self._param_callbacks)

    @property
    def action_callbacks(self) -> Dict[str, Optional[Callable[[], Any]]]:
        """Shallow copy of registered button/action callbacks."""
        return dict(self._action_callbacks)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the declarative UI tree to a JSON-safe dictionary."""
        return {
            "version": SCENE_UI_SCHEMA_VERSION,
            "controls": self._root_controls,
            "hud": self._hud_elements,
            "params": self._params,
            "actions": list(self._action_callbacks.keys()),
        }

    @classmethod
    def validate_spec(cls, spec: Any) -> Dict[str, Any]:
        """
        Validate an untrusted ``SceneUI`` dictionary (e.g. received from a sandboxed worker).
        Returns the validated spec or raises ``ValueError``.

        Args:
            spec: Raw declarative ``SceneUI`` dictionary to validate and normalize.
        """
        if not isinstance(spec, dict):
            raise ValueError("SceneUI spec must be a dict.")
        version = spec.get("version")
        if version != SCENE_UI_SCHEMA_VERSION:
            raise ValueError(f"Unsupported SceneUI schema version: {version!r}")
        controls = spec.get("controls")
        if not isinstance(controls, list):
            raise ValueError("SceneUI spec 'controls' must be a list.")
        hud_nodes = spec.get("hud", [])
        if not isinstance(hud_nodes, list):
            raise ValueError("SceneUI spec 'hud' must be a list.")

        count = [0]

        def _walk(nodes: List[Any], depth: int) -> None:
            if depth > MAX_NESTING_DEPTH:
                raise ValueError(f"SceneUI nesting depth exceeds {MAX_NESTING_DEPTH}.")
            for node in nodes:
                if not isinstance(node, dict):
                    raise ValueError("SceneUI control entry must be a dict.")
                count[0] += 1
                if count[0] > MAX_UI_CONTROLS:
                    raise ValueError(f"SceneUI control count exceeds {MAX_UI_CONTROLS}.")
                wtype = node.get("type")
                if wtype not in VALID_WIDGET_TYPES:
                    raise ValueError(f"Unknown SceneUI widget type: {wtype!r}")
                if "visible_when" in node:
                    _normalize_condition(node["visible_when"], "visible_when")
                if "enabled_when" in node:
                    _normalize_condition(node["enabled_when"], "enabled_when")
                if wtype == "hud_panel":
                    anc = str(node.get("anchor", "top-right")).lower()
                    if anc not in VALID_HUD_ANCHORS:
                        raise ValueError(f"Unsupported HUD anchor: {anc!r}")
                elif wtype == "world_hud":
                    _normalize_vec3(node.get("position", []), "position")
                elif wtype == "hud_badge":
                    if node.get("position") is not None:
                        _normalize_vec3(node["position"], "position")
                    else:
                        anc = str(node.get("anchor", "top-right")).lower()
                        if anc not in VALID_HUD_ANCHORS:
                            raise ValueError(f"Unsupported HUD anchor: {anc!r}")
                elif wtype == "hud_line":
                    _normalize_vec3(node.get("start", []), "start")
                    _normalize_vec3(node.get("end", []), "end")
                elif wtype == "hud_marker":
                    _normalize_vec3(node.get("position", []), "position")
                elif wtype == "hud_handle":
                    hk = node.get("key")
                    if not isinstance(hk, str) or not hk.strip():
                        raise ValueError("HUD handle requires a non-empty string 'key'.")
                    _normalize_vec3(node.get("position", []), "position")
                    _normalize_vec3(node.get("axis", [0.0, 0.0, 1.0]), "axis")
                    if node.get("mode", "plane") not in VALID_HUD_HANDLE_MODES:
                        raise ValueError(f"Unsupported HUD handle mode: {node.get('mode')!r}")
                    if not isinstance(node.get("params"), dict) or not node["params"]:
                        raise ValueError("HUD handle requires a non-empty 'params' dict.")
                if wtype in CONTAINER_WIDGET_TYPES:
                    children = node.get("children", [])
                    if not isinstance(children, list):
                        raise ValueError(f"Container '{wtype}' children must be a list.")
                    _walk(children, depth + 1)
                elif wtype == "callout":
                    lvl = str(node.get("level", "info")).lower()
                    if lvl not in VALID_CALLOUT_LEVELS:
                        raise ValueError(f"Unsupported callout level: {lvl!r}")
                elif wtype in VALUE_WIDGET_TYPES or wtype in ACTION_WIDGET_TYPES or wtype == "progress_bar":
                    key = node.get("key")
                    if not isinstance(key, str) or not key.strip():
                        raise ValueError(f"Widget '{wtype}' requires a non-empty string 'key'.")
                    if wtype == "file_picker":
                        _normalize_picker_extensions(node.get("extensions"))

        _walk(controls, 0)
        _walk(hud_nodes, 0)
        return spec

    @classmethod
    def evaluate_condition(cls, condition: Optional[Dict[str, Any]], params: Dict[str, Any]) -> bool:
        """
        Evaluate a declarative ``visible_when`` or ``enabled_when`` dict against ``params``.

        Supports exact matches (``{"shape": "Sphere"}``), list/set membership
        (``{"shape": ["Sphere", "Box"]}``), and operator dicts
        (``{"radius": {"$gt": 5.0}}``, ``{"mode": {"$ne": "Off"}}``, ``$in``, ``$not_in``, ``$gte``, ``$lt``, ``$lte``).

        Args:
            condition: Declarative condition dict (exact match, list membership, or operator dict).
            params: Current scene parameter dictionary to evaluate against.
        """
        if not condition:
            return True
        for key, expected in condition.items():
            actual = params.get(key)
            if isinstance(expected, dict):
                for op, target in expected.items():
                    if op == "$eq" and actual != target:
                        return False
                    elif op == "$ne" and actual == target:
                        return False
                    elif op == "$in" and actual not in target:
                        return False
                    elif op == "$not_in" and actual in target:
                        return False
                    elif op in ("$gt", "$gte", "$lt", "$lte"):
                        try:
                            a_f, t_f = float(actual), float(target)  # type: ignore[arg-type]
                        except (TypeError, ValueError):
                            return False
                        if op == "$gt" and not (a_f > t_f):
                            return False
                        if op == "$gte" and not (a_f >= t_f):
                            return False
                        if op == "$lt" and not (a_f < t_f):
                            return False
                        if op == "$lte" and not (a_f <= t_f):
                            return False
            elif isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            else:
                if actual != expected:
                    return False
        return True

    @classmethod
    def coerce_param_value(cls, param_spec: Dict[str, Any], value: Any) -> Any:
        """
        Validate, coerce, and clamp a parameter value against its ``SceneUI`` parameter spec.

        Args:
            param_spec: Normalized parameter metadata dict from ``SceneUI.params``.
            value: Incoming raw parameter value to coerce and clamp.
        """
        ptype = param_spec.get("type")
        if ptype in ("slider_float", "drag_float", "input_float"):
            v = float(value)
            lo = param_spec.get("min")
            hi = param_spec.get("max")
            if lo is not None:
                v = max(float(lo), v)
            if hi is not None:
                v = min(float(hi), v)
            return v
        if ptype in ("slider_int", "drag_int", "input_int"):
            v_i = int(round(float(value)))
            lo = param_spec.get("min")
            hi = param_spec.get("max")
            if lo is not None:
                v_i = max(int(lo), v_i)
            if hi is not None:
                v_i = min(int(hi), v_i)
            return v_i
        if ptype == "drag_floatx":
            n = max(2, min(4, int(param_spec.get("size") or 3)))
            lo = param_spec.get("min")
            hi = param_spec.get("max")
            vals = _normalize_vector_default(value, n, as_int=False)
            out_f: List[float] = []
            for x in vals:
                xf = float(x)
                if lo is not None:
                    xf = max(float(lo), xf)
                if hi is not None:
                    xf = min(float(hi), xf)
                out_f.append(xf)
            return tuple(out_f)
        if ptype == "drag_intx":
            n = max(2, min(4, int(param_spec.get("size") or 3)))
            lo = param_spec.get("min")
            hi = param_spec.get("max")
            vals = _normalize_vector_default(value, n, as_int=True)
            out_i: List[int] = []
            for x in vals:
                xi = int(x)
                if lo is not None:
                    xi = max(int(lo), xi)
                if hi is not None:
                    xi = min(int(hi), xi)
                out_i.append(xi)
            return tuple(out_i)
        if ptype in ("checkbox", "selectable"):
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if ptype in ("combo", "radio_buttons", "listbox"):
            v_s = str(value)
            items = param_spec.get("items") or []
            if items and v_s not in items:
                raise ValueError(f"Value {v_s!r} not in allowed {ptype} items {items!r}")
            return v_s
        if ptype in ("input_text", "file_picker"):
            return str(value)
        if ptype == "color_edit":
            col = _sanitize_color(value)
            if col is None:
                raise ValueError("Color value cannot be None.")
            return tuple(col)
        return value


__all__ = [
    "SCENE_UI_SCHEMA_VERSION",
    "MAX_UI_CONTROLS",
    "MAX_NESTING_DEPTH",
    "VALID_WIDGET_TYPES",
    "CONTAINER_WIDGET_TYPES",
    "VALUE_WIDGET_TYPES",
    "ACTION_WIDGET_TYPES",
    "VALID_CALLOUT_LEVELS",
    "VALID_CONDITION_OPS",
    "DEFAULT_FILE_PICKER_MAX_BYTES",
    "SAFE_FILE_PICKER_EXTENSIONS",
    "validate_staged_file_header",
    "stage_file_for_scene",
    "SceneUI",
]
