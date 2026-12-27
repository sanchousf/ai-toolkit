# Headless CAD Workbench for AI Agents

AI agents can launch a **persistent, windowless CAD bridge daemon** (`cad --headless` or `cad_open_viewer(headless=True)`) on an auto-picked free port and drive it over the full **CollabBridge** HTTP/CLI/MCP API — without opening a desktop window or interfering with your interactive GUI viewer.

This unlocks two major workflows that are impractical with raw file parsing or one-shot scripts:

1. **Visual & geometric inspection of existing 3D files** (`.fbx`, `.stl`, `.glb`, `.3mf`, `.obj`, `.step`, `.blend`, `.cadpkg`, `.py`) using multi-view screenshots, rulers, X-ray bone overlays, cross-section slices, measurements, and topology checks.
2. **Iterative 3D asset construction without dealing with raw triangles** — building models (e.g., a sword, bracket, enclosure, or game prop) from high-level CAD primitives, sketches, extrusions, sweeps, lofts, B-rep, or SDF CSG, visually inspecting screenshots in the same warm session, refining proportions, and exporting to `.stl`, `.glb`, `.obj`, `.fbx`, or `.step`.

---

## Auto-Port & Multi-Instance Discovery

| Mode | Default Port | Behavior |
| :--- | :--- | :--- |
| **GUI viewer** (`cad`) | `8765` | Tries `8765..8774`, then automatically falls back to an OS-assigned free port if busy. |
| **Headless daemon** (`cad --headless`) | `0` (auto) | Always asks the OS for a free loopback port unless `--bridge-port <N>` is specified. |
| **MCP `cad_open_viewer(headless=True)`** | `0` (auto) | Auto-picks a free port, waits until CollabBridge is ready, and returns `{"port": ..., "pid": ...}`. |

Every running viewer (GUI or headless) writes an **atomic, owner-only descriptor** (`~/.cad/bridge_token_<port>.json`) recording its `port`, `pid`, `mode`, `workspace`, and `active_scene`.

```bash
# Discover all running GUI & headless viewers (auto-prunes dead PIDs & corrupt descriptors)
cad-bridge instances
```

```json
{
  "count": 2,
  "instances": [
    {
      "port": 8765,
      "pid": 14820,
      "mode": "gui",
      "workspace": "C:/Projects/Pokemon/Charmander",
      "active_scene": "Charmander Stand (charmander_stand.py)",
      "selected_object": "Base_Plate"
    },
    {
      "port": 64804,
      "pid": 29112,
      "mode": "headless",
      "workspace": "C:/Assets",
      "active_scene": "Procedural Longsword (procedural_longsword)",
      "selected_object": null
    }
  ]
}
```

When you have multiple GUI viewers open and ask an agent to inspect or edit *"the Charmander scene I have open"*, the agent calls `cad_bridge_instances` (`cad-bridge instances`), identifies the matching workspace/scene, and targets its port automatically — no manual port lookup needed.

---

## Workflow 1: Inspecting Existing 3D Models & Assemblies

Instead of trying to interpret raw binary mesh files (`.fbx`, `.3mf`, `.stl`, `.glb`, `.step`), an agent can open the file in a headless CAD session, query its hierarchy and dimensions, take multi-view screenshots with millimeter rulers, and visually read the rendered PNGs.

=== "CLI"

    ```bash
    # 1. Start a windowless headless session on an auto-picked free port (15-min idle auto-exit by default)
    cad --headless -f scenes/assembly_demo.py --idle-timeout 300

    # 2. Discover the assigned port
    cad-bridge instances

    # 3. Inspect hierarchy, bounding boxes, topology, and printability
    cad-bridge --port <PORT> tree --json
    cad-bridge --port <PORT> topology --json
    cad-bridge --port <PORT> print-check --details --json

    # 4. Render a 4-view contact sheet with millimeter grid & rulers
    cad-bridge --port <PORT> screenshot inspect_assembly.png front,side,top,iso --width 440 --height 420 --rulers

    # 5. Slice a cross-section or measure specific features
    cad-bridge --port <PORT> section Z 10.0
    cad-bridge --port <PORT> scan-sections Z 12 --json

    # 6. Cleanly shut down the headless session when done
    cad-bridge --port <PORT> shutdown
    ```

=== "MCP Tools"

    1. `cad_open_viewer(headless=True, scene_file="scenes/assembly_demo.py")` → returns `port`
    2. `cad_bridge_tree(port=<PORT>, json=True)` and `cad_bridge_topology(port=<PORT>, json=True)`
    3. `cad_bridge_screenshot(port=<PORT>, output="inspect_assembly.png", views="front,side,top,iso", rulers=True)`
    4. `cad_bridge_shutdown(port=<PORT>)`

![Headless multi-view inspection of an electronics enclosure assembly with millimeter rulers](../images/headless_inspect_assembly.png)

---

## Workflow 2: Inspecting Rigged Models & Skeletons

For rigged `.fbx` characters or articulated scenes, the headless bridge can audit bone hierarchies, check skinning weights, and render translucent X-ray views with bone labels — all without a display server:

```bash
# Launch headless session on a rigged FBX or scene
cad --headless -f scenes/skinning_demo.py

# Audit skeleton hierarchy, orientation, and skinning health
cad-bridge --port <PORT> rig-check --json
cad-bridge --port <PORT> skeleton-graph --json

# Render translucent X-ray views with bone labels
cad-bridge --port <PORT> screenshot rig_xray.png front,side,iso --xray-bones --bone-labels --width 480 --height 480

# Zoom tightly onto a specific bone or limb
cad-bridge --port <PORT> screenshot wrist_zoom.png front,side --xray-bones --focus Wrist_Bone

# Shut down when done
cad-bridge --port <PORT> shutdown
```

![Headless X-ray bone and skinning inspection with labeled skeletal hierarchy](../images/headless_inspect_rig_xray.png)

---

## Workflow 3: Constructing, Verifying & Exporting a 3D Model

When asked to create a 3D asset (such as a sword, mechanical bracket, or game prop), an agent does **not** need to hand-craft raw vertex/triangle buffers. It can start a headless session, push high-level CAD code via `push-code`, visually inspect multi-view screenshots in the same warm session, iterate until the geometry looks right, and export to any supported format (`.stl`, `.glb`, `.obj`, `.fbx`, `.step`, `.3mf`).

### Example: Procedural Longsword Constructed via Headless Bridge

```python
from cad.scene import (
    BaseScene,
    BoxModel,
    CylinderModel,
    ConeModel,
    RegularPrismModel,
    SphereModel,
    TorusModel,
    ObjectGroup,
)


class LongswordScene(BaseScene):
    name = "Procedural Longsword"

    def __init__(self):
        super().__init__()
        self.model = self.construct_model()

    def construct_model(self):
        parts = []
        steel = (195, 206, 222, 255)
        fuller_col = (140, 154, 175, 255)
        brass = (218, 176, 78, 255)
        leather = (96, 58, 36, 255)

        # 1. Double-edged diamond-section blade + fuller + spear-point tip
        blade_body = RegularPrismModel(sides=4, radius=16.0, height=195.0)
        blade_body.name = "Blade_Body"
        blade_body.scale = (1.0, 0.26, 1.0)
        blade_body.translate(0.0, 0.0, 12.0)
        blade_body.color = steel
        parts.append(blade_body)

        fuller = BoxModel(5.0, 9.0, 130.0)
        fuller.name = "Blade_Fuller"
        fuller.translate(0.0, 0.0, 22.0)
        fuller.color = fuller_col
        parts.append(fuller)

        tip = ConeModel(base_radius=16.0, top_radius=0.0, height=48.0, segments=4)
        tip.name = "Blade_Tip"
        tip.scale = (1.0, 0.26, 1.0)
        tip.translate(0.0, 0.0, 12.0 + 195.0)
        tip.color = steel
        parts.append(tip)

        # 2. Brass crossguard with collar & finial orbs
        guard_core = BoxModel(104.0, 14.0, 12.0)
        guard_core.name = "Crossguard_Core"
        guard_core.color = brass
        parts.append(guard_core)

        guard_collar = BoxModel(42.0, 18.0, 16.0)
        guard_collar.name = "Crossguard_Collar"
        guard_collar.translate(0.0, 0.0, -2.0)
        guard_collar.color = brass
        parts.append(guard_collar)

        for side in (-1.0, 1.0):
            finial = SphereModel(radius=8.5)
            finial.name = f"Guard_Finial_{'L' if side < 0 else 'R'}"
            finial.translate(side * 54.0, 0.0, 0.0)
            finial.color = brass
            parts.append(finial)

        # 3. Leather-wrapped grip with brass spacer rings
        grip = CylinderModel(radius=8.5, height=74.0, segments=20)
        grip.name = "Leather_Grip"
        grip.scale = (1.15, 0.85, 1.0)
        grip.translate(0.0, 0.0, -74.0)
        grip.color = leather
        parts.append(grip)

        for idx, z_ring in enumerate((-12.0, -28.0, -44.0, -60.0)):
            ring = TorusModel(major_radius=9.5, minor_radius=1.6)
            ring.name = f"Grip_Ring_{idx + 1}"
            ring.scale = (1.12, 0.88, 1.0)
            ring.translate(0.0, 0.0, z_ring)
            ring.color = brass
            parts.append(ring)

        # 4. Wheel pommel
        pommel_neck = CylinderModel(radius=11.0, height=8.0, segments=16)
        pommel_neck.name = "Pommel_Neck"
        pommel_neck.translate(0.0, 0.0, -82.0)
        pommel_neck.color = brass
        parts.append(pommel_neck)

        pommel = SphereModel(radius=17.0)
        pommel.name = "Pommel_Wheel"
        pommel.scale = (1.0, 0.65, 1.05)
        pommel.translate(0.0, 0.0, -108.0)
        pommel.color = brass
        parts.append(pommel)

        return ObjectGroup("Procedural_Longsword", parts)
```

Push the code into the headless session, visually inspect the rendered views, verify geometry health, and export:

```bash
# 1. Launch an empty headless workbench
cad --headless --idle-timeout 300

# 2. Push the scene code in memory (runs inside the OS sandbox)
cat longsword.py | cad-bridge --port <PORT> push-code - procedural_longsword

# 3. Visually verify proportions from multiple angles with millimeter rulers
cad-bridge --port <PORT> screenshot sword_check.png front,side,iso --width 480 --height 540 --rulers

# 4. Check manifold / printability health and export
cad-bridge --port <PORT> topology --json
cad-bridge --port <PORT> export output/longsword.glb
cad-bridge --port <PORT> export output/longsword.stl

# 5. Shut down cleanly
cad-bridge --port <PORT> shutdown
```

![Procedural longsword constructed in memory and rendered via the headless CAD bridge](../images/headless_constructed_sword.png)

---

## Best Practices for AI Agents

- **Reuse one warm headless session per task:** Start `cad --headless` once, iterate with `push-code` and `screenshot`, and call `shutdown` at the end instead of spawning a new process per view.
- **Always pass `--port <PORT>`** (or `port=<PORT>` in MCP tools) when talking to a headless session so you never accidentally send commands to the user's interactive GUI viewer.
- **Check `cad-bridge instances` first** whenever the user mentions an already-open viewer or scene so you automatically target the right window.
- **Always call `cad-bridge --port <PORT> shutdown`** when finished. If an agent exits unexpectedly, `--idle-timeout` (default `900s` / 15 min) automatically shuts down the headless daemon and removes its descriptor file.
- **Never bypass the OS sandbox:** Headless sessions run every `.py` scene and 3D file import inside the same OS sandbox (`AppContainer` / `bubblewrap` / `Seatbelt`) as the GUI viewer.
