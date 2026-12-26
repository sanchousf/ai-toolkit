# UI Elements Reference

`SceneUI` provides a complete set of sandbox-safe sidebar containers, value inputs, action buttons, and live feedback widgets.

![SceneUI Widgets — Callout, Progress Bar, Tabs, Radio Buttons, Sliders, Input Float, and Vec3](../../../images/ui/ui_showcase_overview.png)

---

## Containers (Context Managers)

All containers accept an optional `key="..."` so Python code and callbacks can toggle visibility, enabling, labels, or open/closed state dynamically.

| Method | Purpose | Key Options |
| :--- | :--- | :--- |
| [`ui.section(label, default_open=True, key=...)`][cad.scene.ui.SceneUI.section] | Collapsible header section | `default_open`, `key`, `visible_when`, `enabled_when` |
| [`ui.group(horizontal=False, key=...)`][cad.scene.ui.SceneUI.group] | Vertical or horizontal layout row | `horizontal`, `indent`, `key`, `visible_when`, `enabled_when` |
| [`ui.tree_node(label, default_open=False, key=...)`][cad.scene.ui.SceneUI.tree_node] | Expandable hierarchy node | `default_open`, `indent`, `key`, `visible_when`, `enabled_when` |
| [`ui.tabs(key=...)`][cad.scene.ui.SceneUI.tabs] + [`ui.tab(label, key=...)`][cad.scene.ui.SceneUI.tab] | Tabbed control pages | `key`, `indent`, `visible_when` |

---

## Numeric & Vector Inputs

| Method | Bound Type | Description |
| :--- | :--- | :--- |
| [`ui.slider_float(key, label=..., min=0.0, max=100.0, format="%.2f")`][cad.scene.ui.SceneUI.slider_float] | `float` | Bounded horizontal float slider |
| [`ui.slider_int(key, label=..., min=0, max=100)`][cad.scene.ui.SceneUI.slider_int] | `int` | Bounded integer slider |
| [`ui.drag_float(key, label=..., min=..., max=..., speed=0.5)`][cad.scene.ui.SceneUI.drag_float] | `float` | Click-and-drag float field (optional bounds) |
| [`ui.drag_int(key, label=..., min=..., max=..., speed=1.0)`][cad.scene.ui.SceneUI.drag_int] | `int` | Click-and-drag integer field |
| [`ui.drag_floatx(key, size=3, ...)`][cad.scene.ui.SceneUI.drag_floatx] / [`ui.vec2`][cad.scene.ui.SceneUI.vec2] / [`ui.vec3`][cad.scene.ui.SceneUI.vec3] | `tuple[float, ...]` | 2–4 component float vector (position, rotation, scale) |
| [`ui.drag_intx(key, size=3, ...)`][cad.scene.ui.SceneUI.drag_intx] | `tuple[int, ...]` | 2–4 component integer vector (grid resolution, counts) |
| [`ui.input_float(key, label=..., step=1.0, format="%.3f")`][cad.scene.ui.SceneUI.input_float] | `float` | Exact numeric float input with `+/-` step buttons |
| [`ui.input_int(key, label=..., step=1)`][cad.scene.ui.SceneUI.input_int] | `int` | Exact integer input with `+/-` step buttons |

---

## Choices, Toggles, Text & Color

| Method | Bound Type | Description |
| :--- | :--- | :--- |
| [`ui.checkbox(key, label=...)`][cad.scene.ui.SceneUI.checkbox] | `bool` | On/off checkbox toggle |
| [`ui.combo(key, items=[...], label=...)`][cad.scene.ui.SceneUI.combo] | `str` | Dropdown selector |
| [`ui.radio_buttons(key, items=[...], horizontal=False)`][cad.scene.ui.SceneUI.radio_buttons] | `str` | Mutually-exclusive radio buttons |
| [`ui.listbox(key, items=[...], num_items=5)`][cad.scene.ui.SceneUI.listbox] | `str` | Scrollable visible list selector |
| [`ui.selectable(key, label=...)`][cad.scene.ui.SceneUI.selectable] | `bool` | Clickable selectable row (ideal inside `ui.tree_node`) |
| [`ui.input_text(key, label=..., rebuild=False)`][cad.scene.ui.SceneUI.input_text] | `str` | Text input box |
| [`ui.color_edit(key, label=...)`][cad.scene.ui.SceneUI.color_edit] | `tuple[int, int, int, int]` | RGBA color picker (`0–255`) |

---

## Host-Mediated Safe File Picker ([`ui.file_picker`][cad.scene.ui.SceneUI.file_picker])

```python
ui.file_picker(
    "reference_mesh",
    label="Overlay Mesh",
    extensions=[".stl", ".obj"],
    tooltip="Safely stage a single STL/OBJ file into the sandbox.",
)
```

Because sandboxed scenes cannot browse your filesystem directly, `ui.file_picker` is mediated by the trusted host viewer:

1. **Explicit user click only:** The OS dialog only opens when you click **Browse...**.
2. **Safe extension allowlist:** Only non-executable CAD, mesh, image, and data formats (`.stl`, `.obj`, `.glb`, `.gltf`, `.3mf`, `.ply`, `.fbx`, `.step`, `.stp`, `.iges`, `.igs`, `.brep`, `.dxf`, `.svg`, `.blend`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.csv`, `.json`, `.txt`) are permitted. Scripts, binaries, and keys (`.py`, `.exe`, `.dll`, `.ps1`, `.env`, `.pem`, `.key`) are rejected.
3. **Executable header inspection:** Rejects Windows PE (`MZ`), Linux ELF (`\x7fELF`), Mach-O binaries, and `#!` scripts even if renamed to `.stl`.
4. **Isolated single-file staging:** Copies only the chosen file (capped at 256 MiB by default) into the scene's private scratch folder (`0o600`), never exposing your original folder or sibling files.

---

## Actions & Live Feedback Widgets

| Method | Description |
| :--- | :--- |
| [`ui.button(key, label=..., action=..., rebuild=True)`][cad.scene.ui.SceneUI.button] | Synchronous action button (`rebuild=False` skips 3D model rebuild for UI-only actions) |
| [`ui.async_button(key, label=..., busy_label=..., action=...)`][cad.scene.ui.SceneUI.async_button] | Non-blocking background rebuild button with live progress ([details](async-buttons.md)) |
| [`ui.text(content, color=..., wrap=340, key=...)`][cad.scene.ui.SceneUI.text] | Static or live-updatable text ([`self.set_ui_text()`][cad.scene.base.BaseScene.set_ui_text]) |
| [`ui.progress_bar(key, default=0.0, overlay="")`][cad.scene.ui.SceneUI.progress_bar] | Read-only meter/progress bar ([`self.set_ui_progress()`][cad.scene.base.BaseScene.set_ui_progress]) |
| [`ui.callout(content, level=..., title=..., key=...)`][cad.scene.ui.SceneUI.callout] | Styled bordered alert card ([`self.set_ui_callout()`][cad.scene.base.BaseScene.set_ui_callout]) |
| [`ui.separator(key=...)`][cad.scene.ui.SceneUI.separator] / [`ui.spacer(height=4, key=...)`][cad.scene.ui.SceneUI.spacer] | Visual dividers and vertical spacing |

---

## Common Layout & Behavior Options

Every value and action widget accepts:

- `label="..."` — Display label (kept separate from the bound attribute `key`).
- `default=...` — Optional explicit default (defaults to `getattr(self, key)`).
- `rebuild=True` — Set `rebuild=False` on sliders/inputs when using an `async_button` or UI-only toggle.
- `on_change=callable` — Per-widget Python callback invoked with the coerced value.
- `tooltip="..."` — Hover tooltip text.
- `width=...`, `indent=...`, `disabled=False` — Fine-grained layout & state styling.
- `visible_when={...}`, `enabled_when={...}` — Optional declarative condition shorthand.

Try the full widget gallery live:

```bash
cad -f cad/scenes/ui_showcase_demo.py
```
