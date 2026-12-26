# 3D Viewport, HUD & Controls

The right-hand **3D Viewport** renders the active scene in real time using hardware-accelerated OpenGL (with per-pixel Z-buffering and polygon-offset shaded wireframe) or automatic CPU software fallback (`--cpu`).

![Interactive 3D Viewport with HUD overlay, selection highlights, and assembly parts](../../images/cad_viewer_assembly.png)

## HUD Overlay (Top-Left of Viewport)

The translucent status box in the top-left corner dynamically resizes to fit its content and shows:

- **Line 1**: Camera coordinates (`Cam: [x, y, z]`), distance (`Dist`), live `FPS`, and active backend (`[OpenGL Z-Buffer (HW)]` or `[CPU Painter]`).
- **Line 2**: Active navigation mode (`Turntable Orbit` / `Fly Mode`), active **Gizmo** tool & snap state (`Gizmo: Move [Snap]`), and custom **Pivot** coordinates when pinned.
- **Lines 3–4**: Quick mouse & keyboard cheat-sheet.
- **Line 5** *(when an object or bone is selected)*: Selected object name and world position.

Toggle visibility anytime via **HUD** in [Flying Camera & Display](properties-panel/settings/camera-display.md).

## Mouse & Keyboard Navigation

| Input | Action |
| :--- | :--- |
| **Left Drag** | Orbit camera around the active 3D pivot (or selected object center). |
| **Left Click** | Select mesh object or skeleton bone (repeat-click cycles through overlapping bones/meshes). |
| **Right Drag** | First-person look in place; hold **W / A / S / D / Q / E** while right-dragging to fly. |
| **Middle Drag** | Pan camera laterally in the view plane. |
| **Scroll Wheel** | Zoom smoothly toward/away from the active orbit pivot. |
| **Middle Click / `Alt + Left Click` / `P`** | Pick exact 3D surface point or bone joint as the **Orbit Pivot** (crosshair reticle). |
| **`Esc`** | Clear custom orbit pivot / exit Eraser Mode / return to Select tool. |
| **`Q` / `W` / `E` / `R` / `M` / `P`** | Switch active tool: **Select**, **Move**, **Rotate**, **Scale**, **Measure**, **Pick Pivot**. |
| **`Ctrl + Left Drag`** | Draw 3D polyline annotations onto surfaces or in 3D space (`C` / `1`–`8` for stroke color). |
| **`Ctrl + Right Click/Drag`** | Erase individual 3D scratchpad strokes with live hover highlight. |
| **`Ctrl + Z` / `Ctrl + Y` (or `Ctrl + Shift + Z`)** | Global **Undo / Redo** across transforms, bone poses, properties, visibility, SDF ops, scratchpad, measurements, and pivots. |
| **`F5`** | Hot-reload the active scene script from disk. |

## 3D Transform Gizmos & Selection Highlights

- **Translate (`W`)**, **Rotate (`E`)**, and **Scale (`R`)** gizmos operate in **WORLD** or **LOCAL** space on meshes, `Bone` joints (with live skinning deformation), and Auto-Rig Guide Pins.
- **Translate (`W`) center handle**: grab the middle circle at the object's origin for free movement parallel to the camera's screen plane.
- **Rotate (`E`) center handle**: alongside the X/Y/Z rotation rings, grab the middle circle at the object's origin for free **screen-relative trackball rotation** (horizontal drag rotates around camera Up, vertical drag pitches around camera Right; respects angle snapping).
- Five selectable highlight modes (**AABB Box**, **Silhouette**, **Corner Brackets**, **Origin Halo**, **None**) plus an optional floating **Name Tag** badge.

## Custom Scene HUDs & Draggable 3D Handles

Scenes can also render their own foldable screen-space panels (`ui.hud_panel`), 3D-pinned interactive cards (`ui.world_hud`), 3D dimension lines/badges/markers (`ui.hud_line`, `ui.hud_badge`, `ui.hud_marker`), and directly draggable 3D parameter handles (`ui.hud_handle`) directly on the viewport — see [Custom Scene UI & HUDs](../projects-and-scenes/custom-ui/index.md) and try `cad -f cad/scenes/hud_interactive_demo.py`.
