# 3D Scratchpad & AI Agent Annotations

The **3D Scratchpad** lets you draw freehand 3D polylines directly onto models, cross-section slices, or open 3D space inside the viewport. Unlike 2D screen markup, every stroke is **raycasted into true 3D millimeter coordinates** and exposed to AI agents over **CollabBridge** — turning visual feedback into exact, machine-readable geometry.

![3D Scratchpad — Draw directly on a 3D model and let AI reshape it live](../../images/scratchpad_demo.webp)

![3D Scratchpad annotations drawn directly on an electronics enclosure with color-coded strokes](../../images/viewer/scratchpad_annotations.png)

---

## Why Scratchpad Is Essential for Working With AI Agents

Describing 3D edits in plain text is notoriously ambiguous (*"add a cutout a bit to the left of the upper corner, and route a handle along the right side"*). With Scratchpad, you simply **draw what you mean on the 3D model** and tell the agent to inspect your drawings:

```mermaid
flowchart LR
    U["1. Draw 3D strokes<br/>(Ctrl + Left Drag)"] --> B["2. Agent runs<br/>cad-bridge drawings --json<br/>& cad-bridge screenshot"]
    B --> G["3. Exact 3D mm coords,<br/>centroids, bounds & colors"]
    G --> E["4. Agent edits scene code<br/>& pushes live update"]
```

Every stroke automatically gives the AI agent:

- **Exact 3D coordinates (`points_3d`, `start_point`, `end_point`, `centroid_3d`)** in millimeters.
- **3D bounding box & arc length (`bounds_3d`, `length_mm`)** and **closed-loop detection (`closed`)** for cutout or pocket regions.
- **Semantic color (`color_name`, `color_hex`)** so you can distinguish cuts, additions, guides, and warnings in a single pass.
- **Visual context** when the agent captures a viewport screenshot (`cad-bridge screenshot`), which renders your strokes right on top of the model.

---

## How to Use Scratchpad

### Drawing & Erasing Controls

| Input / Control | Action |
| :--- | :--- |
| **`Ctrl + Left Drag`** | Draw a 3D polyline directly onto any mesh surface (or onto the active cross-section cap when Live Slicing is enabled; falls back to the camera plane in empty space). |
| **`Ctrl + Right Click / Drag`** | Instantly erase individual strokes under the cursor with live hover highlight (no need to toggle Eraser Mode). |
| **Eraser Mode + Radius Slider** | Toggle persistent click/drag erasing (`6 px` – `36 px` brush radius, saved in editor settings). Press **`Esc`** to exit Eraser Mode. |
| **`C`** / **`1`–`8`** | Cycle or directly pick one of the 8 semantic palette colors. |
| **Color Picker & Recolor Last Stroke** | Pick any custom RGBA color or retroactively recolor the most recent stroke. |
| **`Ctrl + Z` / `Ctrl + Y`** | Undo or redo individual strokes and stroke-to-solid conversions via global Undo/Redo. |
| **Clear All / Show Drawings** | Delete all strokes or temporarily hide/show annotations without deleting them. |

### Recommended Semantic Color Palette

The 8 built-in palette chips (`cad.core.scratchpad.DEFAULT_STROKE_PALETTE`) follow a semantic convention that makes multi-part AI prompts effortless:

| Key | Chip | Color | Recommended Meaning for AI Agents |
| :---: | :--- | :--- | :--- |
| `1` | **Yel** | Yellow (`#FFD700`) | Default highlight / area of interest |
| `2` | **Red** | Red (`#FF453A`) | Cuts, holes, deletions, errors, areas to remove |
| `3` | **Grn** | Green (`#32D74B`) | Additions, new positive features, ribs, handles |
| `4` | **Blu** | Blue (`#0A84FF`) | Guides, reference axes, alignment dimensions |
| `5` | **Cyn** | Cyan (`#00DCFF`) | Annotations, edges to chamfer/inspect, notes |
| `6` | **Pur** | Purple (`#BF5AF2`) | Secondary components, sub-assemblies |
| `7` | **Org** | Orange (`#FF9F0A`) | Warnings, clearances, keep-out zones |
| `8` | **Wht** | White (`#FFFFFF`) | Neutral outlines & silhouettes |

---

## Example 1 — Guiding an AI Agent With Color-Coded 3D Markup

In the screenshot at the top of this page, three strokes were sketched onto an electronics enclosure:

1. **Red closed loop** on the left side of the lid → *"Cut a recessed vent or cable hole here."*
2. **Cyan line** along the front lip → *"Add a chamfer or status LED slot along this edge."*
3. **Green 3D arch** rising above the right side → *"Add a carrying handle following this arch."*

You can then prompt your AI agent:

> *"Check my scratchpad drawings in the CAD viewer: cut a pocket inside the red loop, add a front chamfer along the cyan line, and create a smooth handle following the green arch."*

The agent queries the live viewer with **`cad-bridge drawings`** (or **`cad-bridge drawings --json`** for exact vertex arrays):

```bash
cad-bridge drawings
```

```text
=== Scratchpad Annotations (3 strokes) ===
Stroke #1 [red #FF453A] (closed loop):
  Points: 32 | Length: 71.4 mm
  Size (dx, dy): 24.0 x 18.7 mm
  Centroid (3D): X=-17.6, Y=3.0, Z=30.8 mm
  Start -> End (3D): [-5.6, 3.0, 30.8] -> [-5.6, 3.0, 30.8] mm

Stroke #2 [cyan #00DCFF]:
  Points: 20 | Length: 40.9 mm
  Size (dx, dy): 40.0 x 3.0 mm
  Centroid (3D): X=0.0, Y=-27.1, Z=30.8 mm
  Start -> End (3D): [-20.0, -25.2, 30.8] -> [20.0, -25.2, 30.8] mm

Stroke #3 [green #32D74B]:
  Points: 24 | Length: 52.8 mm
  Size (dx, dy): 0.0 x 33.6 mm
  Centroid (3D): X=14.4, Y=0.0, Z=42.1 mm
  Start -> End (3D): [14.4, -16.8, 30.8] -> [14.4, 16.8, 30.8] mm
```

With exact millimeter centroids, dimensions, and 3D trajectories in hand, the agent can immediately write parametric CAD code (`CylinderModel`, `BoxModel`, `PolylineModel`, or `SweepModel`) that lands in the **exact** location you drew — on the first try.

---

## Example 2 — Turning Freehand Strokes Directly Into 3D Solids

Scratchpad is not only for annotations — you can also convert any drawn 3D stroke directly into live scene geometry from the **Scratchpad / Annotations** panel (or via `cad-bridge`):

- **Sweep to Solid** (`cad-bridge sweep [radius]`): Sweeps a circular cross-section (default radius `2.5 mm`) along the last drawn 3D stroke and inserts the resulting watertight `CADPart` into the active scene.
- **Stroke to Polyline** (`cad-bridge polyline [thickness]`): Converts the last drawn 3D stroke into a `PolylineModel` tube added directly to the scene.

![Green 3D Scratchpad arch swept directly into a watertight 3D solid handle on the enclosure](../../images/viewer/scratchpad_sweep_result.png)

In the screenshot above, clicking **Sweep to Solid** turned the green arched stroke directly into a solid 3D handle mounted on the enclosure — complete with full `Ctrl+Z` Undo support.

---

## CollabBridge Commands for Scratchpad

AI agents and automation scripts can inspect, convert, and clear Scratchpad annotations over `cad-bridge`:

| Command | Description |
| :--- | :--- |
| `cad-bridge drawings` | Human-readable summary of all strokes (ID, semantic color, point count, arc length, 3D bounds, centroid, start/end points, and closed-loop status). |
| `cad-bridge drawings --json` | Full machine-readable JSON payload including complete 3D vertex lists (`points_3d`) for exact parametric reconstruction. |
| `cad-bridge clear-drawings` *(or `cad-bridge drawings clear`)* | Clears all scratchpad strokes after the AI agent finishes applying your edits. |
| `cad-bridge sweep [radius]` | Sweeps the latest 3D stroke into a watertight solid `CADPart` tube (default `radius=2.5` mm). |
| `cad-bridge polyline [thickness]` | Converts the latest 3D stroke into a `PolylineModel` (default `thickness=1.5` mm). |
| `cad-bridge screenshot` | Captures the current 3D viewport **including all visible Scratchpad strokes**, giving vision-enabled AI agents both the image and 3D coordinates. |

---

## Tips for Effective Human + AI Scratchpad Workflows

- **Combine with Live Slicing**: Turn on [Live Slicing](properties-panel/inspection/live-slicing.md) to cut open an enclosure or hollow part, then draw directly onto the orange cross-section cap to mark internal wall thicknesses, ribs, or cavities for the agent.
- **Use Closed Loops for Regions**: Draw a closed circle or rectangle around the area you want modified; the bridge flags `closed: true` and computes the exact bounding box and centroid.
- **Use Distinct Colors per Instruction**: Using Red for cuts, Green for additions, and Cyan for edges lets you batch multiple 3D edits into a single message without confusion.
- **Clear After Applying**: Ask the agent to run `cad-bridge clear-drawings` once it pushes the updated geometry so your canvas stays clean for the next iteration.
