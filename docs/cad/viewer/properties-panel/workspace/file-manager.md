# CAD File Manager

Universal multi-format file import and export bar (`header_file_manager`).

## UI Controls

| Control | Description |
| :--- | :--- |
| **File Path Input** (`input_file_path`) | Target file path for saving or loading (e.g., `output/model.stl`, `part.step`, `part.3mf`, `character.fbx`, `scene.blend`). |
| **Browse...** | Opens the native multi-format file dialog with grouped and per-format filters (`All Supported Files`, `3D & B-rep Models`, `3D Mesh Files`, `B-rep CAD Files`, and individual `Description (*.ext)` entries). |
| **Format Dropdown** (`combo_file_format`) | Choose `AUTO` (detects format from file extension) or force an explicit format (`GLB`, `STL`, `3MF`, `OBJ`, `PLY`, `FBX`, `BLEND`, `STEP`, `IGES`, `BREP`, `GLTF`, `DXF`, `SVG` — filtered to installed capabilities). Switching formats automatically updates the extension in the path input. |
| **Save / Export** | Exports the active model to the specified path with automatic locked-file fallback protection (e.g. if the file is open in a slicer). STEP preserves full assembly hierarchy, names, transforms, and sRGB colors via XCAF; IGES preserves flat part names and colors; BREP writes raw OpenCascade topology. |
| **Load / Import** | Imports any supported 3D mesh, exact B-rep CAD file (`.step`, `.stp`, `.iges`, `.igs`, `.brep`), or `.py` scene file directly into the viewport, frames the camera, and registers it in the Scene Selector dropdown. |
| **File Status Line** (`text_file_status`) | Shows export/import confirmation, triangle count, or error messages. |
