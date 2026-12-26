# Scene Controls

Hosts the custom Dear PyGui interface defined by the active scene's `setup_ui(parent_tag, on_change_callback)` method (`header_scene_controls` / `group_scene_controls`).

- Automatically cleared and populated whenever you switch scenes or reload a script.
- Supports any Dear PyGui widget (sliders, checkboxes, combos, presets) as well as non-blocking **`self.add_async_button(...)`** controls for heavy rebuilds.
- For authoring custom controls and viewport HUDs in your own scenes, see [Custom Scene UI & HUDs](../../../projects-and-scenes/custom-ui/index.md).
