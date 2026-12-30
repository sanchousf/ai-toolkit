---
name: cad-rigging
description: >-
  Expert guide for hierarchical skeletal rigging, bones, Dual Quaternion Skinning (DQS), Linear Blend Skinning (LBS), rigid accessory transform skinning, weight painting visualization, humanoid/hand/facial rig templates, and FBX skeletal import/export in the AI-Toolkit CAD engine. Activate when the user asks to rig 3D models, create bone chains, skin meshes or accessories, animate articulated limbs, visualize bone weights, or export/import rigged FBX assets.
license: MIT
metadata:
  version: v2
---

# CAD Skeletal Rigging & Skinning Skill (`ai-toolkit`)

This skill teaches agents how to build hierarchical bone rigs (`Bone`), bind deformable meshes and rigid accessories (`SkinBinding`, `SkinnedMesh`, `SkinMethod`), construct full humanoid/hand/facial skeletons with consistent anatomical axes, animate articulated assemblies at 60+ FPS with lazy reactive evaluation, visualize bone weight heatmaps, and round-trip rigged models via **FBX** (`.fbx`).

---

## Prerequisites & Installation

Before running `cad`, `cad-save`, `cad-check`, or `cad-bridge`, verify the CLI is installed on `PATH`:

```bash
cad --version
```

If `cad` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install the package first:

```bash
pip install sanchousf-ai-toolkit-cad
# Or with optional PyVista remeshing & Blender (.blend) support:
pip install "sanchousf-ai-toolkit-cad[all]"

# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-cad
# (or if managed via ai-toolkit: ai-toolkit update)
```

---

## ⚠️ In-Memory Changes First

> [!IMPORTANT]
> Follow the same workspace safety protocol as `cad-tool`: unless the user explicitly asks to write/modify a scene file on disk, prototype and verify rigging code **in memory** (`cad check --code "..." --json`, `cad-bridge push-code "..."`, or `cad save --code "..." --memory`), then ask before saving to disk.

---

## 🚀 Quick Reference

| Component | Purpose | Module |
| :--- | :--- | :--- |
| **`Bone`** | Hierarchical joint/bone node (`Bone.from_points`, `add_child_bone_world`, `set_pose_offset`, `reset_pose`, `world_head`/`world_tail`) | `cad.scene` / `cad.core.geometry.bone` |
| **`compute_bone_weights`** | Vectorized **`voxel`** (Geodesic Voxel Binding), **`heat`** (Bone Heat Diffusion PDE), **`geodesic`**, & **`distance`** skinning weights with `_L`/`_R` side isolation, `region_masks`, `bone_radii`, and smoothing | `cad.scene` / `cad.core.geometry.skinning` |
| **`RigGuideSet` / `auto_rig_humanoid`** | **Collaborative Auto-Rig Pipeline**: auto-detects editable 3D Guide Pins (`auto_detect_humanoid_guides`), lets artists drag pins in the viewer or agents tweak via `cad-bridge rig-guides`, builds oriented humanoid skeleton + weights (`build_rig_from_guides`) | `cad.core.rigging` / `cad-bridge` |
| **`solve_two_bone_ik` / `solve_fabrik_ik`** | Lightweight cross-platform 2-bone analytical IK (with pole vector) and multi-bone FABRIK IK | `cad.core.rigging` |
| **`SkinBinding`** | Binds a `MeshObject` to a list of `Bone`s (vertex weights and/or transform weights) | `cad.scene` / `cad.core.geometry.skinning` |
| **`SkinMethod`** | `SkinMethod.DUAL_QUATERNION` (`"dual_quaternion"`, default) or `SkinMethod.CLASSIC_LINEAR` (`"classic_linear"`) | `cad.core.geometry.skinning` |
| **`slice_center` / `scan_sections` / `extract_skeleton_graph` / `verify_rig`** | Arbitrary-axis cross-section centering & oblique limb slicing, pose-agnostic geodesic curve-skeleton/extremity/bend-joint extraction, and numeric rig containment/symmetry/leak validation | `cad.core.analysis` / `cad-bridge` |
| **`FileModel` / FBX I/O** | Pure-Python Binary/ASCII FBX import/export preserving `Bone`, `SkinBinding`, per-material `material_groups`, `split_by_material=True`, and `mesh.split_islands()` | `cad.scene` / `cad.core.io.fbx` |
| **Visual Verification** | Headless X-ray bone, millimeter ruler/grid overlay (`--rulers`), & multi-view contact sheet snapshots (`cad save -i ... --xray-bones --rulers --views front,side,iso --param ...`, `cad-bridge screenshot`) | `cad.save` / `cad-bridge` |

---

## 0. Collaborative Auto-Rigging Pipeline (Fast Initial Rig Setup)

Instead of manually placing 50+ bones from scratch, start with the **Guide-Pin Auto-Rig Pipeline** so both artists (in the 3D viewer) and AI agents (via Python or `cad-bridge`) share the exact same editable workflow:

1. **Auto-Detect or Seed Guide Pins**: `guides = auto_detect_humanoid_guides(model)` (or click **`1. Auto Guides`** in `🦴 Rigging & Skeleton`, or run `cad-bridge rig-guides auto`).
   - Places **28 body/face Guide Pins** (`pelvis`, `spine`, `chest`, `neck`, `chin` [= Neck→Head pivot], `head_top`, `jaw`, `jaw_tip`, `mouth_l/r`, `shoulder_l/r`, `elbow_l/r`, `wrist_l/r`, `hand_l/r`, `hip_l/r`, `knee_l/r`, `ankle_l/r`, `toe_l/r`, optional `eye_l/r`) **plus all 40 editable 5-finger joint pins** (`finger_<Thumb|Index|Middle|Ring|Pinky>_<0..3>_<l|r>` = MCP/PIP/DIP/Tip).
   - **Existing Skeleton Seeding (`prefer_existing_skeleton=True`)**: If the model already has a skeleton (AI-Toolkit, Mixamo, Rigify/Blender, or Unity/Unreal naming), Guide Pins and all 5 fingers are seeded directly from the existing bone joints so you can rapidly refine and re-skin an existing rig!
2. **Collaboratively Refine Pins**:
   - **Drag with `W` Move gizmo** (with `Live Mirror L<>R`, or **`Mirror Bone L<>R`** / **`Mirror Branch L<>R`** which mirror single pins or entire limb+5-finger branches).
   - **Entry/Exit Surface Volume Midpoint Placement**: **`Shift + Left-Click`** (or toggle **`Aim Pin`**) on any joint of the mesh — casts a 9-ray cluster through the cursor, detects the front entry & back exit surfaces, and drops the selected pin dead-center inside the volume (`raycast_surface_midpoint`).
   - **Agent / Bridge control**:
     - Inspect live parts (with world `bounds_min` / `bounds_max` / `center`) and active pins: `cad-bridge tree --json` and `cad-bridge rig-guides --json`.
     - Auto-detect with a creature template: `cad-bridge rig-guides auto --template quadruped` (or `humanoid`, `humanoid_fingers`, `arachnid`, `wyvern`, `chimera`, `centaur`).
     - Move a single pin (use `--pos="-x,y,z"` for negative coordinates, and `--no-mirror` for asymmetric limbs): `cad-bridge rig-guides frontupper_r --pos="-9.5,-19.0,36.0" --no-mirror`.
     - **Batch-update many pins in one request** (no mirroring): `cad-bridge rig-guides set-pins '{"pelvis":[0,22,36.5],"spine":[0,4,38.3]}'` or `--pins-file pins.json` / `-` (stdin).
     - **Validate & visually inspect pins before building**: `cad-bridge rig-guides check --json` (SDF containment, containing part, L/R symmetry) and `cad-bridge screenshot guides.png front,side,iso --xray-guides --guide-labels --rulers`.
     - *(Windows PowerShell tip: always quote coordinate strings like `"0,22,36.5"` or `--pos="-6.5,-36.0,63.0"` so PowerShell doesn't split on commas or treat `-` as a CLI flag.)*
3. **Build & Skin**: `result = build_rig_from_guides(model, guides, weight_method="voxel")` (or click **`2. Build & Skin`**, or run `cad-bridge auto-rig voxel`). Builds the full 52–54 bone hinge-oriented humanoid skeleton (including 3-phalanx fingers, `Jaw`, `Mouth_L/R`, and `Eye_L/R`), binds weights using **Geodesic Voxel Binding (`"voxel"`)** (handles non-manifold/multi-island/layered clothing meshes!) or **Bone Heat Diffusion (`"heat"`)**, and runs `verify_rig(model)`.
4. **One-Shot Headless Auto-Rig**: `result = auto_rig_humanoid(model, weight_method="voxel")`.

```python
from cad.core.rigging import (
    auto_detect_humanoid_guides,
    build_rig_from_guides,
    solve_two_bone_ik,
    solve_fabrik_ik,
)

guides = auto_detect_humanoid_guides(model)
guides.set_pin("shoulder_l", [20.5, 5.5, 145.0], mirror=True)
res = build_rig_from_guides(model, guides, weight_method="voxel", include_fingers=True)
print(res.verification.summary_text())

# Pose limbs effortlessly with 2-bone analytical IK or FABRIK:
solve_two_bone_ik(res.bones["UpperArm_L"], res.bones["Forearm_L"], target_pos=[35, -30, 120], pole_vector=[40, 20, 110])
```

---

## 1. Coordinate Frame, Local Bone Axes & Euler Rotation Contract

Adhere strictly to these engine conventions so bones deform predictably and round-trip cleanly with FBX/Blender:

| Property | Contract | Notes |
| :--- | :--- | :--- |
| **World Coordinate Frame** | Right-handed, **`+Z` Up**, **`-Y` Front** (typical humanoid facing `-Y` or `+Y`; always verify mesh facing from bounds/nose!) | 1.0 unit = 1.0 mm. |
| **Bone Local Axis** | **`+Z` along bone length** | Bone head pivot is at local `(0, 0, 0)`; tail is at `(0, 0, bone.length)`. |
| **Euler Rotation Order** | **`EulerOrder.XYZ`**, in **degrees** | `bone.rotation_euler = [rx, ry, rz]` composes as **`R = Rz(rz) @ Ry(ry) @ Rx(rx)`** (intrinsic X → Y → Z). |
| **Twist Axis** | **Local `Z` (`rz`)** | Rotating around local `Z` twists along the bone shaft (DQS preserves volume without candy-wrapper collapse). |
| **Primary Bend / Curl Axes** | **Local `X` (`rx`)** and **Local `Y` (`ry`)** | Choose a consistent pole/roll when aligning `+Z` to `(tail - head)` so flexion/curl maps cleanly to a single local axis (`rx` or `ry`). |
| **Bind Pose Capture** | Snapshot at `Bone.skin(...)` call | `SkinBinding` captures `bone.world_transform` for every bone when `.skin(...)` is called. **Always finish placing all bones in rest/bind pose BEFORE calling `.skin(...)`!** |

### Standard Anatomical Curl-Axis Conventions (Facing `-Y`, `+Z` Up, `+X` Character Left)

When each bone's local `+Z` points from parent joint → child joint and local `+Y` points anteriorly/dorsally (consistent roll):

| Body Region | Bone Axis (`+Z`) | Primary Flexion / Curl | Abduction / Adduction | Axial Twist (`+Z`) |
| :--- | :--- | :--- | :--- | :--- |
| **Spine / Neck / Head** | Pelvis → Crown (`+Z`) | `rx` (+ bends forward toward `-Y`, - arches back) | `ry` (lateral tilt left/right) | `rz` (turn left/right) |
| **Clavicle / Shoulder / Arm** | Shoulder → Elbow → Wrist | `rx` / `ry` depending on A-pose vs T-pose roll; keep elbows flexing toward anterior (`-Y`) | Raise/lower arm in coronal plane (`XZ`) | `rz` (forearm pronation/supination) |
| **3-Phalanx Fingers** | Knuckle → Tip (along finger) | Curl palm-ward around the axis perpendicular to both finger `+Z` and palm normal (same sign for Proximal, Intermediate, Distal) | Splay/spread in palm plane | `rz` (minimal; thumb metacarpal uses `rz` for opposition) |
| **Thigh / Shin / Foot** | Hip → Knee → Ankle (`-Z`), Ankle → Toe (`-Y`) | Knee bends posteriorly (`+Y`); hip flexes anteriorly (`-Y`); ankle plantar/dorsiflexes around `X` | Hip abduction around `Y` | `rz` (internal/external leg rotation) |
| **Jaw** | Temporomandibular hinge → Chin tip | Open/close jaw around local `X` | Lateral shift (small) | — |
| **Eyes (`Eye_L`, `Eye_R`)** | Eyeball center → Pupil (`-Y`) | Pitch up/down around local `X` | Yaw left/right around local `Y` | `rz` (torsion, usually 0) |

---

## 2. Building a Skeletal Hierarchy (`Bone`)

`Bone` subclasses `ObjectGroup` and acts as a spatial transform node. Its visual diamond gizmo is strictly isolated from `get_vertices()`, `get_faces()`, `signed_distance()`, and CSG booleans.

- **Hierarchy helpers**:
  - `bone.add_child_bone(child_bone, position=[0, 0, bone.length])` — parents `child_bone` at the tip (or any offset) of `bone`.
  - `bone.attach_mesh(mesh)` — rigidly parents a `MeshObject` under `bone` (no deformation, follows bone transform directly).
  - Properties: `bone.child_bones`, `bone.child_meshes`, `bone.parent_bone`, `bone.root_bone`, `bone.skeleton_bones`, `bone.leaf_bones`, `bone.is_leaf`.
  - Barycentric helpers: `bone.get_barycentric_coordinate(point, world_space=True)` (local `t` along this bone) and `bone.get_skeleton_barycentric_coordinate(point, world_space=True)` (normalized `u` in `[0, 1]` along the whole chain).
  - Gizmo toggle: `bone.show_gizmo = True` (or `bone.gizmo_visible`).

### Placing Bones & Aligning Limb/Digit Hinges (MANDATORY — Prevent Diagonal Fingers!)

Use `Bone.from_points(...)` and `parent.add_child_bone_world(...)` to place bones from world-space `(head, tail)` coordinates. **Never rely on the default `hint_up=(0, 1, 0)` for tilted A-pose arms, elbows, knees, or angled hands/fingers** — projecting global `+Y` onto a diagonal finger shaft rolls the bone diagonally so local `X` flexion curls sideways into neighboring fingers instead of into the palm!

Always orient hinges explicitly using one of these built-in methods:
1. **`bend_axis` / `bend_direction` at creation time**:
   - `bend_axis=[...]` aligns local **`+X`** (primary hinge axis) directly with the anatomical hinge vector (projected perpendicular to bone `+Z`).
   - `bend_direction=[...]` aligns local **`-Y`** toward the curl/flex direction so **positive `set_pose_offset(+rx, 0, 0)` always curls the bone tip directly toward `bend_direction`**!
2. **Post-placement chain & hand orientation (recommended for all limbs & hands — preserves exact world joint positions)**:
   - `Bone.orient_chain_hinges([upper_arm, forearm, hand], bend_direction=[0, -1, 0])` — aligns an entire limb or 3-phalanx finger chain with zero twist jumps (or auto-infers the natural 3-joint bend plane if no vector is passed).
   - `Bone.orient_hand_digits(hand_l, bend_direction=palm_curl_vec)` — automatically derives the palm knuckle plane across `Index -> Pinky`, aligns all 4 fingers cleanly to curl palm-ward around local `+X`, and aligns `Thumb` to curl across the palm!
   - `bone.align_roll_to_axis(axis, local_axis="X", preserve_children=True)` — re-rolls a single bone without moving any child bones.
   - `bone.mirror_to_opposite(axis=0, center=0.0, recursive=True)` — mirrors an edited `_L` limb/hand branch onto `_R` with proper right-handed frames (`det(R') == +1`).

```python
from cad.scene import Bone

pelvis = Bone.from_points("Pelvis", [0.0, 0.0, 95.0], [0.0, 0.0, 115.0], radius=4.0)
upper_arm = Bone.from_points("UpperArm_L", [18.0, 2.0, 140.0], [42.0, -3.0, 116.0], radius=3.0, parent=pelvis, bend_direction=[0.0, -1.0, 0.0])
forearm = upper_arm.add_child_bone_world("Forearm_L", [42.0, -3.0, 116.0], [62.0, -10.0, 96.0], radius=2.5, bend_direction=[0.0, -1.0, 0.0])
hand = forearm.add_child_bone_world("Hand_L", [62.0, -10.0, 96.0], [70.0, -12.0, 88.0], radius=2.0, bend_direction=[0.0, -1.0, 0.0])

# After creating Thumb/Index/Middle/Ring/Pinky chains under Hand_L:
Bone.orient_hand_digits(hand, bend_direction=[-0.7, 0.0, -0.7])  # curls all digits palm-ward cleanly!
# Mirror the entire left arm+hand branch to the right side with matching right-handed hinges:
upper_arm.mirror_to_opposite(axis=0, center=0.0, recursive=True)

# Inspect exact world joint positions anytime:
print(hand.world_head, hand.world_tail)
```

---

## 3. Ready-to-Use Humanoid Rig Template (Spine, Clavicles, 3-Phalanx Fingers, Legs, Eyes & Jaw)

Use this standard 52-bone naming hierarchy for humanoid characters (mirrors cleanly between `_L` and `_R`, and exports cleanly to FBX/Blender/Unity):

```text
Pelvis (root)
├── Spine_Lower
│   └── Spine_Upper
│       └── Chest
│           ├── Neck
│           │   └── Head
│           │       ├── Jaw
│           │       ├── Eye_L
│           │       └── Eye_R
│           ├── Clavicle_L -> UpperArm_L -> Forearm_L -> Hand_L
│           │   ├── Thumb_01_L  -> Thumb_02_L  -> Thumb_03_L
│           │   ├── Index_01_L  -> Index_02_L  -> Index_03_L
│           │   ├── Middle_01_L -> Middle_02_L -> Middle_03_L
│           │   ├── Ring_01_L   -> Ring_02_L   -> Ring_03_L
│           │   └── Pinky_01_L  -> Pinky_02_L  -> Pinky_03_L
│           └── Clavicle_R -> UpperArm_R -> Forearm_R -> Hand_R
│               └── (mirrored 5 x 3-phalanx finger chains *_R)
├── Thigh_L -> Shin_L -> Foot_L -> Toe_L
└── Thigh_R -> Shin_R -> Foot_R -> Toe_R
```

```python
def build_humanoid_skeleton(joints: dict[str, tuple[list[float], list[float], float]]) -> tuple[Bone, dict[str, Bone]]:
    """
    Build a complete humanoid hierarchy from a dict mapping:
      bone_name -> (head_world_xyz, tail_world_xyz, gizmo_radius)
    """
    hierarchy = [
        ("Pelvis", None),
        ("Spine_Lower", "Pelvis"),
        ("Spine_Upper", "Spine_Lower"),
        ("Chest", "Spine_Upper"),
        ("Neck", "Chest"),
        ("Head", "Neck"),
        ("Jaw", "Head"),
        ("Eye_L", "Head"),
        ("Eye_R", "Head"),
    ]
    for side in ("L", "R"):
        hierarchy.extend([
            (f"Clavicle_{side}", "Chest"),
            (f"UpperArm_{side}", f"Clavicle_{side}"),
            (f"Forearm_{side}", f"UpperArm_{side}"),
            (f"Hand_{side}", f"Forearm_{side}"),
            (f"Thigh_{side}", "Pelvis"),
            (f"Shin_{side}", f"Thigh_{side}"),
            (f"Foot_{side}", f"Shin_{side}"),
            (f"Toe_{side}", f"Foot_{side}"),
        ])
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            hierarchy.extend([
                (f"{finger}_01_{side}", f"Hand_{side}"),
                (f"{finger}_02_{side}", f"{finger}_01_{side}"),
                (f"{finger}_03_{side}", f"{finger}_02_{side}"),
            ])

    bones: dict[str, Bone] = {}
    for name, parent_name in hierarchy:
        if name not in joints:
            continue
        head_w, tail_w, rad = joints[name]
        parent = bones.get(parent_name) if parent_name else None
        bones[name] = Bone.from_points(name, head_w, tail_w, radius=rad, parent=parent)
    return bones["Pelvis"], bones
```

---

## 4. Skinning Meshes & Accessories (`bone.skin(...)`)

Any `MeshObject` (primitives, procedural meshes, `CADPart`, `SkinnedMesh`, `FileModel`) can be bound to a skeleton using `root_bone.skin(target, ...)` or `target.skin(root_bone, ...)`.

### A. Skinning Methods (`SkinMethod`)
- **`"dual_quaternion"` (`SkinMethod.DUAL_QUATERNION`, default)**: Closed-form Dual Quaternion Blending (DQS). Preserves volume and eliminates "candy-wrapper" pinching under twist and large bends.
- **`"classic_linear"` (`SkinMethod.CLASSIC_LINEAR`)**: Standard Linear Blend Skinning (LBS).

### B. Per-Vertex Skinning (Deformable Meshes)
Supply weights in any of four ways:
1. **Built-in `compute_bone_weights(...)` *(Recommended for character meshes — vectorized & mesh-surface geodesic)***:
   ```python
   from cad.scene import compute_bone_weights

   W = compute_bone_weights(
       character_mesh,
       bone_list,
       method="geodesic",        # surface shortest-path Dijkstra (prevents finger/torso bleed!)
       power=4.0,
       max_influences=4,
       isolate_sides=True,       # isolates _L/_R bones across symmetry plane
       region_masks={
           "Eye_L": character_mesh.get_material_vertex_mask("eyeball") & (character_mesh.get_vertices()[:, 0] > 0),
       },
       smooth_iters=2,
   )
   binding = root.skin(character_mesh, bones=bone_list, weights=W, skin_method="dual_quaternion")
   ```
2. **Automatic distance weights** (default when neither `weights` nor `weight_fn` is passed): uses `auto_compute_distance_weights()`.
3. **Axis-aligned weights**: `binding.auto_compute_axis_weights(joint_positions, axis=2, blend_width=...)`.
4. **Custom lambda (`weight_fn`)**: Inspected once via `compile_weight_lambda()` for fast evaluation. Supported parameter names:
   - `index` / `idx`: vertex index
   - `pos` / `local_pos`: vertex in mesh local space
   - `world_pos`: vertex in world bind space
   - `bone_pos` / `relative_pos`: vertex in the bone's local bind space
   - `bone`, `bone_index`: current `Bone` and index
   - `barycentric` / `t`: 1D coordinate along this bone
   - `skeleton_barycentric` / `u`: normalized 1D coordinate `[0, 1]` along the entire skeleton
   - `distance`: distance from vertex to bone segment
   - `mesh`: target `MeshObject`

```python
from cad.scene import CylinderModel, Bone, ObjectGroup, OriginMode

arm = CylinderModel(radius=6.0, height=65.0, segments=24, origin_mode=OriginMode.GROUND)
binding = root.skin(
    arm,
    weight_fn=lambda u, bone_index: max(0.0, 1.0 - abs(u * 2.0 - bone_index)),
    skin_method="dual_quaternion",
)
```

> **Tip for Multi-Limb & Finger Weighting**: When using Euclidean distance to bone segments on an A-pose character, isolate sides (`X > 0` vs `X < 0`) and keep arm/torso and adjacent finger zones masked (or limit top-`k=4` influences per vertex with steep falloff `power >= 4.0`) so fingers and hanging arms do not pull neighboring geometry.

### C. Rigid Accessory Transform Skinning (`transform_weights` / `transform_fn`)
To make rigid accessories (watches, cuffs, armor plates, hairpieces, glasses) ride smoothly on a deforming surface without distorting their own shape, pass `transform_weights` or `transform_fn` (or call `head_bone.attach_mesh(hair_mesh)` for 100% rigid parenting):

```python
from cad.scene import BoxModel

watch = BoxModel(4.0, 6.0, 2.0)
watch.position = [6.5, 0.0, 48.0]

# Rigidly tracks blended Dual Quaternion bone transforms at the attachment point
root.skin(watch, transform_weights=[0.0, 0.4, 0.6], skin_method="dual_quaternion")
```

---

## 5. Posing, Rest-Pose Preservation & Lazy Reactive Updates

- **Native Rest-Pose & Relative Offsets**: `Bone.from_points()`, `add_child_bone_world()`, and `Bone.skin()` automatically capture each bone's `rest_transform`. Apply non-cumulative pose presets with `bone.set_pose_offset(rx, ry, rz)` and reset the entire skeleton with `root.reset_pose()`:
  ```python
  def apply_pose(offsets: dict[str, tuple[float, float, float]]) -> None:
      root.reset_pose()
      for name, (rx, ry, rz) in offsets.items():
          if name in bones:
              bones[name].set_pose_offset(rx, ry, rz)
  ```
- **Automatic Lazy Updates**: Rotating or moving any bone (`elbow.rotation_euler = ...`, `bone.quaternion = ...`, `bone.position = ...`) automatically marks dependent `SkinBinding`s dirty without eagerly re-deforming on every setter.
- When geometry or transforms are read (`mesh.get_vertices()`, `mesh.position`, `mesh.transform`, `mesh.transform_matrix`), `ensure_updated()` evaluates skinning **once** for the current pose.
- **`ObjectGroup` Propagation**: Calling `group.update_skin()` or `group.reset_pose()` propagates recursively to all child objects.

---

## 6. Weight Heatmap Visualization & 60 FPS Animation

- **Weight Visualization**:
  - `arm.show_weights = True` — colors mesh faces by bone influence using `DEFAULT_BONE_PALETTE` (multi-bone blend) or a scientific heatmap (`0.0` Blue -> `0.5` Green -> `1.0` Red) when `arm.weight_bone_index = 1` is set.
- **Interactive Viewport Rigging Controls (`🦴 Rigging & Skeleton` sidebar section)**:
  - **Nearby Bones Distance Culling & RGB Axes**: Use **Nearby Bones** (`renderer.set_bone_max_distance(mm)`, `0 = All`) to hide distant bones while working up close on fingers/face, and toggle **Show Bone Axes (RGB)** (`+X` Red hinge, `+Y` Green dorsal, `+Z` Blue shaft; always shown on the selected bone).
  - **Rig Edit Mode (Freeze Mesh) & Mirroring**: Check **Rig Edit Mode (Freeze Mesh)** to reposition/rotate/resize bones without deforming skinned meshes (unchecking rebinds the edited skeleton to the current mesh pose without snap-back, with optional **Recompute Weights on Exit**). Use **Live Mirror L<>R** for real-time bilateral editing, or **Mirror Bone L<>R** / **Mirror Branch L<>R** / **Align Branch Hinges** anytime with atomic `Ctrl+Z` / `Ctrl+Y` Undo/Redo.
  - **Direct Mouse Picking, Camera-Plane Drag & Posing**: Click any bone joint or segment to select it, then drag the `W` (Move — includes center origin handle for parallel camera-plane movement) / `E` (Rotate) / `R` (Scale) gizmo in `LOCAL` or `WORLD` space.
  - **Pin Orbit Pivot on a Joint**: `Alt + Left Click`, stationary **Middle Click**, or `P` on any bone joint pins the camera's orbit & zoom pivot directly onto that joint.
- **Live Animation**:
  - Set `self.is_animated = True` on your `BaseScene` subclass and update bone `rotation_euler` inside `construct_model()`.

---

## 7. FBX Skeletal Export & Import (`.fbx`)

The toolkit's pure-Python FBX engine (`cad.core.io.fbx`) natively exports and imports rigged skeletons and skinned meshes:
- `Bone` -> FBX `LimbNode` hierarchy (automatically converting CAD `+Z` bone orientation to FBX/Blender `+Y` `LimbNode` orientation).
- `SkinBinding` -> FBX `Skin` + `Cluster` deformers (`DualQuaternion` or `Linear` `SkinningType`, per-vertex weights, bind transforms).
- Supported via `CADExporter.export(rig_group, "character.fbx")`, `cad save -s my_rig -e character.fbx`, and `FileModel("character.fbx")`.
- Supports Binary FBX 7.1–7.7 (default 7.4, zlib-compressed) and ASCII FBX (`ascii=True` / `format="fbx_ascii"`).

---

## 8. Built-In Anatomy Discovery, Rig Verification & Visual X-Ray Workflow

Use the built-in analysis and screenshot tools to inspect an unknown character mesh, center joints inside limbs, and verify bone placement and posed deformations before handing off to the user:

```bash
# 1. Inspect FBX sub-meshes, material groups (eyeballs/teeth/skin), islands, and any embedded bones
cad info --mesh character.fbx --json

# 2. Extract pose-agnostic geodesic extremities (head/hands/feet), branch junctions (pelvis/chest), bend joints (elbows/knees) & limb centerlines
cad-bridge skeleton-graph 28 --json

# 3. Sweep cross-sections globally (Z) or along an oblique limb vector (e.g. A-pose arm with origin & radius isolation)
cad-bridge scan-sections Z 24 --json
cad-bridge scan-sections 0.7,0,-0.7 12 --origin 18,2,140 --radius 18 --json

# 4. Read user scratchpad strokes with exact start_point, end_point, and full points
cad-bridge drawings --json

# 5. Project any surface point onto the true interior cross-section centroid (supports cardinal or oblique normal)
cad-bridge slice-center 15.2,-3.4,110.0 Z --json

# 6. Quantitatively verify guide pins (before build) or built bones (after build)
cad-bridge rig-guides check --json
cad-bridge rig-check --json

# 7. Visually inspect with millimeter coordinate rulers (--rulers), X-ray guide pins (--xray-guides), local RGB hinge axes (--bone-axes), & X-ray bone contact sheets
cad-bridge screenshot ortho_rulers.png front,side --rulers
cad-bridge screenshot guides_xray.png front,side,iso --xray-guides --guide-labels --rulers
cad-bridge screenshot rig_xray.png front,side,iso --xray-bones --bone-labels --bone-axes --rulers
cad-bridge screenshot hand_check.png front,side --xray-bones --bone-axes --rulers --focus Hand_L
cad save -s my_rig.py -i pose_wave.png --views front,side,iso --xray-bones --bone-axes --rulers --param pose="Wave Hello"
```

In Python scenes, prefer the built-in helpers over manual math:
- **World-space bone construction**: `Bone.from_points(name, head, tail, radius=..., parent=...)` and `parent.add_child_bone_world(name_or_bone, head, tail)`
- **Relative posing**: `bone.set_pose_offset(rx, ry, rz)` and `root.reset_pose()` (rest transforms are auto-captured on `from_points()` and `Bone.skin()`)
- **Mesh-aware weights**: `W = compute_bone_weights(mesh, bones, method="geodesic", power=4.0, max_influences=4, isolate_sides=True, region_masks={"Eye_L": mesh.get_material_vertex_mask("eyeball")})`
- **Programmatic auto-discovery & QA**: `extract_skeleton_graph(mesh)`, `slice_center(mesh, pt, normal)`, `scan_sections(mesh, axis, origin=..., radius_mm=...)`, and `verify_rig(rig_group)`
