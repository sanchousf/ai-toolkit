# Editor Settings (Workspace / Global)

Manages layered viewer preferences persistence (`header_editor_settings`).

## UI Controls

| Control | Description |
| :--- | :--- |
| **Save Scope** (`combo_settings_scope`) | Choose whether UI changes auto-save to **Workspace (`.cad/settings.json`)** (current project only) or **Global (All Workspaces)** (user-wide default). |
| **Save All as Global** | Copies all current viewer settings (including render mode, camera/gizmo options, and folded `panel_sections` states) to the global settings file and prunes redundant workspace overrides. |
| **Reset Workspace** | Clears `.cad/settings.json` for the current workspace and reloads from Global / Built-in defaults. |
| **Reset Global** | Clears the user-wide global `settings.json` back to Built-in defaults. |
| **Settings Paths & Status** | Displays the exact on-disk paths of the active Workspace and Global settings files and confirms each auto-saved key. |
