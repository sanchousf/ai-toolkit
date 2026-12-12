# CAD File Manager

Universal multi-format file import and export bar (`header_file_manager`).

## UI Controls

| Control | Description |
| :--- | :--- |
| **File Path Input** (`input_file_path`) | Target file path for saving or loading (e.g., `output/model.stl`, `part.3mf`, `character.fbx`, `scene.blend`). |
| **Browse...** | Opens the native multi-format file dialog with color-coded extension filters. |
| **Format Dropdown** (`combo_file_format`) | Choose `AUTO` (detects format from file extension) or force an explicit format (`3MF`, `FBX`, `GLB`, `STL`, `OBJ`, `PLY`, `BLEND`, `GLTF`, `DXF`, `SVG`). Switching formats automatically updates the extension in the path input. |
| **Save / Export** | Exports the active model to the specified path with automatic locked-file fallback protection (e.g. if the file is open in a slicer). |
| **Load / Import** | Imports any supported 3D mesh or `.py` scene file directly into the viewport, frames the camera, and registers it in the Scene Selector dropdown. |
| **File Status Line** (`text_file_status`) | Shows export/import confirmation, triangle count, or error messages. |
