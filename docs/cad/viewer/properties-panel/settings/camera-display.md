# Flying Camera & Display

Controls viewport shading, visual overlays, mouse behavior, orbit pivot, and navigation speed (`header_camera_display`). All toggles auto-save to editor settings.

## UI Controls

| Control | Description |
| :--- | :--- |
| **Reset Camera** | Resets the camera to frame the full model cleanly and clears any custom orbit pivot. |
| **Render Mode** (`combo_render_mode`) | Switch between `Shaded + Wireframe`, `Shaded`, `Wireframe`, and `Skinning Heatmap`. |
| **Grid / Axes / Bounding Box / HUD** | Toggle the reference ground grid, RGB coordinate axes, model bounding box, and top-left HUD overlay. |
| **Selection Highlight** (`combo_selection_highlight`) & **Name Tag** | Choose `AABB Box`, `Silhouette`, `Corner Brackets`, `Origin Halo`, or `None`, and toggle the floating object name badge. |
| **OpenGL Z-Buffer / Cull Backfaces** | Toggle hardware OpenGL offscreen rendering vs. CPU Painter's fallback, and enable/disable backface culling. |
| **Invert Mouse X / Invert Mouse Y** | Invert horizontal or vertical camera drag directions. |
| **Orbit Selected Object Center** | Automatically orbits around the currently selected object's center when no manual pivot is pinned. |
| **Pick Pivot (`P`) / Reset Pivot** | Pin any 3D surface point or bone joint as the orbit/zoom center, or clear it back to automatic. |
| **Nav Speed** (`slider_camera_speed_coef`) | Multiplier (`0.10x`–`5.00x`) for fly and pan camera speed. |
