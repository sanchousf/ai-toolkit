# Guide-Pin Auto-Rigger

The **Guide-Pin Auto-Rig Pipeline** (`auto_detect_humanoid_guides`, `build_rig_from_guides`, `auto_rig_humanoid`) lets humans and AI agents collaborate on character rigging through transparent, editable 3D Guide Pins.

## How It Works

```mermaid
flowchart LR
    Mesh["Character Mesh (STL/OBJ/FBX/GLB)"] --> Detect["1. Auto-Detect 28 Body/Face + 40 Finger Guide Pins"]
    Detect --> Edit["2. Refine Pins (Drag W, Shift+Click Aim Pin, Mirror L↔R)"]
    Edit --> Build["3. Build Skeleton + Compute Skinning Weights (Voxel / Heat)"]
    Build --> Verify["4. Verify Rig (verify_rig / cad-bridge rig-check)"]
```

1. **Auto-Detection**: Analyzes the mesh anatomy (or seeds from an existing skeleton when present) to place **28 body/face pins** (`pelvis`, `spine`, `chest`, `neck`, `chin`, `head_top`, `jaw`, `jaw_tip`, `mouth_l/r`, eyes, arms, legs) plus **40 editable 5-finger joint pins**.
2. **Entry/Exit Surface Volume Midpoint (`Shift+Click` / Aim Pin)**: Clicking a joint on the outer mesh surface casts a ray through the volume and places the pin at the exact interior midpoint — no manual depth guessing.
3. **Same Controls via GUI or `cad-bridge`**: Use the **🦴 Rigging & Skeleton** section in the viewer or `cad-bridge rig-guides` / `cad-bridge auto-rig` / `cad-bridge rig-check --json`.

## Python Example

```python
from cad.scene import FileModel
from cad.core.rigging import auto_detect_humanoid_guides, build_rig_from_guides

character = FileModel("assets/character.glb")

# 1. Detect body, face & 5-finger guide pins
guides = auto_detect_humanoid_guides(character)

# 2. Optionally tweak any pin position before building
guides["pelvis"] = [0.0, 0.0, 92.0]

# 3. Build skeleton and compute Geodesic Voxel skinning weights
rig_result = build_rig_from_guides(character, guides, weight_method="voxel")
```
