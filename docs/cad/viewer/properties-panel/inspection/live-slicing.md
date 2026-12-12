# Live Slicing & Cavity Inspector

Interactive cross-section clipping plane and cavity solidification tool (`header_live_slicing_ui`).

![Live Cross-Section Slicing in the CAD viewer](../../../../images/cad_viewer_slicing.png)

## UI Controls

| Control | Description |
| :--- | :--- |
| **Enable Cross-Section** (`chk_slice_enable`) | Toggles the live clipping plane on/off. |
| **Flip Direction** (`chk_slice_flip`) | Inverts which side of the clipping plane is cut away. |
| **Cap Cut** (`chk_slice_cap`) | Renders bright orange hollow-aware polygon caps over solid cut faces while leaving interior hollow voids visibly open. |
| **Slice Axis** (`combo_slice_axis`) | Choose `Z (Horizontal / Layers)`, `X (Side / Sagittal)`, `Y (Front / Coronal)`, `Camera Forward (Live)`, or `Camera Forward (Fixed)`. |
| **Position (mm)** (`slider_slice_pos`) | Scrubs the clipping plane relative to the selected object's (or full scene's) bounding-box center. |
| **◀ Prev / Step (mm) / Next ▶** | Step forward/backward by a precise layer increment (default `0.20 mm`). |
| **🔍 Analyze Layer** | Evaluates the current cross-section slice and reports exterior contours and trapped interior void loops (`text_slice_status` / `text_slice_details`). |
| **Solidify** | Detects enclosed interior cavities and unions solid plugs into the selected object/group (or active model). |
| **Reset Plane / Export Slice SVG** | Resets the slice offset to `0.0 mm` or exports the active 2D cross-section as a vector `.svg`. |
