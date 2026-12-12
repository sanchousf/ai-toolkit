# Interactive 3D Viewer

The interactive viewer (`cad` / `cad-view`) is a Dear PyGui + OpenGL desktop workspace split into two main areas separated by a draggable vertical splitter:

![Interactive 3D CAD & Scene Viewer](../../images/cad_viewer_assembly.png)

## Main Window Layout

| UI Element | Location | Purpose |
| :--- | :--- | :--- |
| **Pinned Top Toolbar** | Top of Properties Panel | Displays the application title, global **Undo (`Ctrl+Z`)** / **Redo (`Ctrl+Y`)** buttons, and the **Scene Loading Progress Bar** (shown automatically whenever a scene is building). |
| **[Properties Panel](properties-panel/index.md)** | Left sidebar | Resizable, vertically & horizontally scrollable panel organized into 5 foldable top-level panels and 14 inner sections. |
| **Draggable Splitter** | Between Properties Panel and Viewport | Drag left/right to resize the Properties Panel (`220 px` up to `65%` of window width); responsive widgets (such as the loading progress bar) automatically track the visible width. |
| **[3D Viewport & HUD](viewport.md)** | Right main canvas | Hardware-accelerated OpenGL Z-buffer 3D canvas (with automatic CPU fallback), live HUD overlay, 3D gizmos, grid, axes, orbit pivot reticle, and 3D scratchpad. |
| **Bridge Loading Popup** | Floating centered over Viewport | Automatically appears with a spinner, progress bar, and elapsed timer whenever `cad-bridge` pushes code, switches scenes, reloads, or loads a project. |
| **Native File Dialog** | Modal window | Triggered by **Browse...** in CAD File Manager for importing/exporting `.3mf`, `.fbx`, `.stl`, `.obj`, `.ply`, `.glb`, `.gltf`, `.blend`, `.dxf`, `.svg`, and `.py` files. |

## In This Section

- **[3D Viewport, HUD & Controls](viewport.md)** — Camera navigation, mouse/keyboard shortcuts, 3D gizmos, selection highlights, and HUD overlay.
- **[3D Scratchpad & AI Annotations](scratchpad.md)** — Freehand 3D surface sketching, semantic color-coding for AI agents, `cad-bridge drawings`, and stroke-to-solid sweeping.
- **[Properties Panel](properties-panel/index.md)** — Detailed breakdown of all 5 foldable panels and their 14 inner sections.
