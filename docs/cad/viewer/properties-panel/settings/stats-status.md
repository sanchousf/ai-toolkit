# Model Statistics, Active Capabilities & Status

Bottom diagnostic sections inside the **VIEWPORT, SETTINGS & DIAGNOSTICS** panel.

## Model Statistics (`header_model_statistics`)

Live geometry metrics updated whenever the active model changes:
- **Dimensions** (`X × Y × Z mm`)
- **Volume** (`cm³`)
- **Surface Area** (`cm²`)
- **Triangles** (total face count)

## Active Capabilities (`header_active_capabilities`)

Shown when optional extras are installed (defaults to folded):
- `✔ OpenCascade B-rep (OCP)` (when `cadquery-ocp` is installed, enabling `BRepObject`, exact fillets/chamfers, and STEP/IGES/BREP I/O)
- `✔ Blender (.blend)` (when `bpy` / Blender CLI is detected)
- `✔ Remesher - PyVista` (with detected version)

## Status (`header_status`)

Displays the latest viewer status, scene load timing (e.g., `Active Scene: Parametric Plate (0.42s)`), selection summary, or script error message (`text_status`).
