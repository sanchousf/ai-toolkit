# 3D Text Primitive (`TextModel`)

`TextModel` (an alias of `TextObject` in `cad.core.primitives.text`) converts single-line or multi-line strings into watertight, 3D-printable meshes with an **exact continuous 3D Signed Distance Field (SDF)**.

Because `TextModel` is backed by a high-resolution 2D Euclidean Distance Transform (EDT) extruded along the Z axis, it supports:

- **Cross-platform system fonts** (TrueType `.ttf`, OpenType `.otf`, `.ttc`) discovered automatically via `matplotlib.font_manager` + OS font directories, or any custom font file path.
- **Exact physical millimeter scaling** (`font_size` = capital `'H'` cap-height in mm).
- **Smooth round beveling (`bevel_radius`)** via SDF isosurface offsetting.
- **Multi-line strings** (`\n`) centered automatically.
- **Exact CSG booleans** (`.union()`, `.difference()`) for embossing/engraving plaques, as well as seamless participation in `SDFGroup` smooth blends (`SmoothUnionOp`, `SmoothDifferenceOp`).

![3D TextModel examples: embossed beveled plaque (left), debossed engraved plaque (right), and standalone multi-line 3D text (back)](../../images/features/text_primitive.png)

---

## Constructor & Parameters

```python
from cad.scene import TextModel

label = TextModel(
    text="CAD 3D",
    font_size=14.0,
    depth=3.5,
    font_name="Arial",
    bevel_radius=0.35,
    origin_mode="ground",
    raster_font_px=72,
    resolution=32,
    name="Label",
    color=(240, 185, 65, 255),
)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `text` | `str` | `"CAD"` | Single-line or multi-line string (use `\n` for line breaks; lines are center-aligned). |
| `font_size` | `float` | `20.0` | Physical cap-height of capital `'H'` in millimeters (min `1.0`). |
| `depth` | `float` | `5.0` | Extrusion thickness along the Z axis in millimeters (min `0.5`). |
| `font_name` | `Optional[str]` | `"Arial"` | System font family name (e.g., `"Arial"`, `"Segoe UI"`, `"DejaVu Sans"`, `"Impact"`) **or** direct path to a `.ttf` / `.otf` file. Falls back automatically across standard system fonts if not found. |
| `bevel_radius` | `float` | `0.0` | Optional smooth 3D round bevel radius in mm (expands the SDF isosurface outward for rounded edges). |
| `origin_mode` | `str` | `"ground"` | Vertical Z origin alignment: `"ground"` places the bottom at `Z = 0` (`[0, depth]`); `"center"` centers vertically around `Z = 0` (`[-depth/2, +depth/2]`). XY is always centered on `(0, 0)`. |
| `raster_font_px` | `int` | `72` | 2D bitmap rasterization height in pixels used to compute the 2D Euclidean Distance Transform (increase to `96–128` for very intricate serif or script fonts). |
| `resolution` | `int \| Tuple[int, int, int]` | `24` | 3D meshing grid density (cells per line height, or explicit `(Nx, Ny, Nz)` tuple). Higher values (`32–48`) yield crisper letter corners. |
| `name` | `str` | `"TextObject"` | Display name in the Scene Explorer tree. |
| `color` | `Tuple[int, int, int, int]` | `(240, 180, 50, 255)` | RGBA display color (`0–255`). |

### Live Mutable Properties

Every core parameter (`text`, `font_name`, `font_size`, `depth`, `bevel_radius`, `origin_mode`, `resolution_per_line`) can be mutated after construction — or updated together via `update_parameters(...)` — and can also be edited interactively in the viewer's **Selected Object Properties** panel.

Read-only inspection properties:

- `label.width` / `label.height` — Computed physical bounding box width and height in mm.
- `label.effective_resolution` — Actual `(Nx, Ny, Nz)` 3D grid resolution evaluated for the current string dimensions.

---

## Discovering & Using Fonts

Use the built-in font helpers in `cad.core.primitives.text` to list installed fonts or resolve a font file path:

```python
from cad.core.primitives.text import get_available_fonts, resolve_font_path
from cad.scene import TextModel

# Inspect installed system font families
fonts = get_available_fonts()
print(f"Found {len(fonts)} fonts:", fonts[:10])

# Resolve a specific font family or pass a custom .ttf/.otf file path directly
print("Resolved Arial:", resolve_font_path("Arial"))
custom_text = TextModel("CUSTOM", font_name="assets/fonts/Orbitron-Bold.ttf", font_size=15.0, depth=4.0)
```

---

## Practical Examples

### 1. Embossed Nameplate (Raised Text on a Plaque)

```python
from cad.scene import RoundedBoxModel, TextModel, ObjectGroup

plaque = RoundedBoxModel(60.0, 26.0, 5.0, radius=3.5, color=(70, 130, 205, 255), name="Plaque")
letters = TextModel(
    text="CAD 3D",
    font_size=11.0,
    depth=3.0,
    bevel_radius=0.35,
    resolution=32,
    color=(240, 185, 65, 255),
    name="RaisedText",
).translate(0.0, 0.0, 5.0)

# Keep separate for multi-color printing, or call plaque.union(letters) for a single solid
embossed = ObjectGroup([plaque, letters], name="EmbossedPlaque")
```

### 2. Debossed / Engraved Text (Boolean Subtraction)

```python
from cad.scene import RoundedBoxModel, TextModel

plaque = RoundedBoxModel(60.0, 26.0, 6.0, radius=3.5)
cutter = TextModel(
    text="CUT",
    font_size=13.0,
    depth=4.0,
    resolution=32,
).translate(0.0, 0.0, 3.5)  # Cuts 2.5 mm deep into the top face (Z = 6.0)

engraved = plaque.difference(cutter)
engraved.name = "EngravedPlaque"
engraved.color = (90, 185, 140, 255)
```

### 3. Multi-Line Beveled 3D Sign

```python
from cad.scene import TextModel

sign = TextModel(
    text="AI\nTOOLKIT",
    font_size=12.0,
    depth=4.5,
    bevel_radius=0.45,
    resolution=32,
    origin_mode="ground",
    color=(215, 125, 225, 255),
    name="MultilineSign",
)
```

### 4. Smoothly Blended Text With `SDFGroup`

Because `TextModel` implements `signed_distance_local()`, you can fuse text organically into another solid using `SmoothUnionOp`:

```python
from cad.scene import BoxModel, TextModel
from cad.core.sdf import SDFGroup, SmoothUnionOp

base = BoxModel(60.0, 26.0, 6.0)
label = TextModel("PRO", font_size=12.0, depth=3.5).translate(0.0, 0.0, 5.5)

molded = SDFGroup(
    [base, label],
    operation=SmoothUnionOp(k=1.2),
    voxel_size=0.3,
    name="MoldedLogo",
)
```

!!! tip "3D Printing Quality & Performance Tips"
    - **Start at `resolution=24`** while iterating on layout, then bump to **`resolution=36–48`** (and `raster_font_px=96` for thin/serif fonts) for final STL/3MF export.
    - **Cache high-resolution text** with [`@memoize_geometry`](../projects-and-scenes/caching.md) if your scene rebuilds other parts frequently.
    - **Avoid ultra-thin strokes** for FDM printing: bold sans-serif fonts (`Arial Bold`, `Impact`, `DejaVu Sans Bold`) or a small `bevel_radius` (`0.2–0.4 mm`) print much more reliably than hairline serifs.
