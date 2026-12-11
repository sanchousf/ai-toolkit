# 3D Printability & Auto-Orientation

Analyzes watertightness, manifold health, build-plate fit, overhangs, and support volume (`header_printability_ui`).

## UI Controls

| Control | Description |
| :--- | :--- |
| **Printer Bed Dropdown** (`combo_printer_bed`) | Choose from 30+ built-in printer presets (Bambu Lab, Creality K/Ender/CR, Prusa, Voron, Elegoo, Anycubic, Qidi, Sovol, Flashforge, RatRig) or custom bed dimensions from `cad.config.json`. Saved automatically to editor settings. |
| **Print Check** (`btn_print_check`) | Runs printability diagnostics **asynchronously on a background thread** while showing a live elapsed timer (`Checking... 1.2s`) and spinner (`group_print_check_loading`) so the viewport stays responsive. |
| **Auto-Orient** (`btn_auto_orient`) | Searches optimal print orientations to minimize overhang support volume and maximize build-plate contact. |

## Metrics Displayed

- **Watertight** (`Yes (Solid)` / `No (Open Edges)`), **Manifold** (`Yes` / `No`), **Floating Objects** count, **Bed Fit** (`Fits` / `Exceeds`), **Overhang Area** (`mm²` & `%`), **Support Vol** (`cm³`), and **Bed Contact** (`mm²`).
