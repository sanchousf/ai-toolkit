# Scene Selector

Controls which scene is currently loaded in the 3D viewport (`header_scene_selector`).

## UI Controls

| Control | Description |
| :--- | :--- |
| **Scene Dropdown** (`combo_scene_select`) | Lists all discovered on-disk `.py` scenes (from all configured `scenes_dir` / `scenes_dirs` folders) alongside in-memory scenes tagged `[Memory] ...`. Selecting an item loads it asynchronously with the progress bar. |
| **Reload (`F5`)** (`btn_reload_scene`) | Forces a fresh reload of the active `.py` scene script from disk (reloading modified local helper modules as well) while preserving your current camera angle. |
| **+ New In-Memory Scene** (`btn_new_memory_scene`) | Creates and activates a new blank in-memory scene tab without writing any files to disk. |
| **Auto-reload** (`chk_auto_reload`) | Watches the active `.py` scene file and configured `scenes_dir` folders; automatically reloads the scene when saved on disk and discovers newly created scene files. |
