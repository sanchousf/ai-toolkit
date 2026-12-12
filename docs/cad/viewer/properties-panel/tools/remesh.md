# Mesh Decimation & Remesh

Optional polygon-reduction tool (`header_remesh_tool`) shown when `pyvista` (`sanchousf-ai-toolkit-cad[remesh]`) is installed.

## UI Controls

| Control | Description |
| :--- | :--- |
| **Reduction Slider** (`slider_remesh_reduction`) | Target triangle reduction percentage (`5%`–`95%`, default `50%`). |
| **Decimate Selected Mesh** | Runs quadric mesh decimation on the currently selected `MeshObject`, updating its geometry and reporting the before/after triangle count in `text_remesh_status`. |
