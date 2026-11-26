---
name: cad-rigging
description: >-
  Expert guide for hierarchical skeletal rigging, bones, Dual Quaternion Skinning (DQS), Linear Blend Skinning (LBS), rigid accessory transform skinning, weight painting visualization, and FBX skeletal import/export in the AI-Toolkit CAD engine. Activate when the user asks to rig 3D models, create bone chains, skin meshes or accessories, animate articulated limbs, visualize bone weights, or export/import rigged FBX assets.
license: MIT
metadata:
  version: v1
---

# CAD Skeletal Rigging & Skinning Skill (`ai-toolkit`)

This skill teaches agents how to build hierarchical bone rigs (`Bone`), bind deformable meshes and rigid accessories (`SkinBinding`, `SkinnedMesh`, `SkinMethod`), animate articulated assemblies at 60+ FPS with lazy reactive evaluation, visualize bone weight heatmaps, and round-trip rigged models via **FBX** (`.fbx`).

---

## ⚠️ In-Memory Changes First

> [!IMPORTANT]
> Follow the same workspace safety protocol as `cad-tool`: unless the user explicitly asks to write/modify a scene file on disk, prototype and verify rigging code **in memory** (`cad check --code "..." --json`, `cad-bridge push-code "..."`, or `cad save --code "..." --memory`), then ask before saving to disk.

---

## 🚀 Quick Reference

| Component | Purpose | Module |
| :--- | :--- | :--- |
| **`Bone`** | Hierarchical joint/bone node (`ObjectGroup` subclass); gizmo isolated from mesh/SDF/CSG | `cad.scene` / `cad.core.geometry.bone` |
| **`SkinBinding`** | Binds a `MeshObject` to a list of `Bone`s (vertex weights and/or transform weights) | `cad.scene` / `cad.core.geometry.skinning` |
| **`SkinnedMesh`** | Convenience `MeshObject` subclass with `.bind(bones, ...)` | `cad.scene` / `cad.core.geometry.skinning` |
| **`SkinMethod`** | `SkinMethod.DUAL_QUATERNION` (`"dual_quaternion"`, default) or `SkinMethod.CLASSIC_LINEAR` (`"classic_linear"`) | `cad.core.geometry.skinning` |
| **FBX Rig I/O** | Pure-Python Binary (7.1–7.7) & ASCII FBX export/import preserving `Bone` (`LimbNode`) & `SkinBinding` (`Skin`/`Cluster`) | `cad.core.io.fbx` / `CADExporter` / `FileModel` |

---

## 1. Building a Skeletal Hierarchy (`Bone`)

`Bone` subclasses `ObjectGroup` and acts as a spatial transform node. Its visual diamond gizmo is strictly isolated from `get_vertices()`, `get_faces()`, `signed_distance()`, and CSG booleans.

- **Local bone axis**: CAD bones point along **`+Z`** from `(0, 0, 0)` to `(0, 0, length)` in local space.
- **Hierarchy helpers**:
  - `bone.add_child_bone(child_bone, position=[0, 0, bone.length])` — parents `child_bone` at the tip (or any offset) of `bone`.
  - `bone.attach_mesh(mesh)` — rigidly parents a `MeshObject` under `bone` (no deformation, follows bone transform directly).
  - Properties: `bone.child_bones`, `bone.child_meshes`, `bone.parent_bone`, `bone.root_bone`, `bone.skeleton_bones`, `bone.leaf_bones`, `bone.is_leaf`.
  - Barycentric helpers: `bone.get_barycentric_coordinate(point, world_space=True)` (local `t` along this bone) and `bone.get_skeleton_barycentric_coordinate(point, world_space=True)` (normalized `u` in `[0, 1]` along the whole chain).
  - Gizmo toggle: `bone.show_gizmo = True` (or `bone.gizmo_visible`).

```python
from cad.scene import Bone

root = Bone("Shoulder", length=25.0, radius=2.5)
elbow = Bone("Elbow", length=25.0, radius=2.0)
wrist = Bone("Wrist", length=15.0, radius=1.5)

root.add_child_bone(elbow, position=[0.0, 0.0, 25.0])
elbow.add_child_bone(wrist, position=[0.0, 0.0, 25.0])
```

---

## 2. Skinning Meshes & Accessories (`bone.skin(...)`)

Any `MeshObject` (primitives, procedural meshes, `CADPart`, `SkinnedMesh`) can be bound to a skeleton using `root_bone.skin(target, ...)` or `target.skin(root_bone, ...)`.

### A. Skinning Methods (`SkinMethod`)
- **`"dual_quaternion"` (`SkinMethod.DUAL_QUATERNION`, default)**: Closed-form Dual Quaternion Blending (DQB/DQS). Preserves volume and eliminates "candy-wrapper" pinching under twist and large bends.
- **`"classic_linear"` (`SkinMethod.CLASSIC_LINEAR`)**: Standard Linear Blend Skinning (LBS).

### B. Per-Vertex Skinning (Deformable Meshes)
Supply weights in any of three ways:
1. **Automatic distance weights** (default when neither `weights` nor `weight_fn` is passed): uses `auto_compute_distance_weights()`.
2. **Axis-aligned weights**: `binding.auto_compute_axis_weights(joint_positions, axis=2, blend_width=...)`.
3. **Custom lambda (`weight_fn`)**: Inspected once via `compile_weight_lambda()` for fast evaluation. Supported parameter names:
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
# Or subdivide height for smooth bending; e.g. a multi-ring mesh

# Bind with custom smooth falloff along the skeleton
binding = root.skin(
    arm,
    weight_fn=lambda u, bone_index: max(0.0, 1.0 - abs(u * 2.0 - bone_index)),
    skin_method="dual_quaternion",
)
```

### C. Rigid Accessory Transform Skinning (`transform_weights` / `transform_fn`)
To make rigid accessories (watches, cuffs, armor plates, sensors) ride smoothly on a deforming surface without distorting their own shape, pass `transform_weights` or `transform_fn`:

```python
from cad.scene import BoxModel

watch = BoxModel(4.0, 6.0, 2.0)
watch.position = [6.5, 0.0, 48.0]

# Rigidly tracks blended Dual Quaternion bone transforms at the attachment point
root.skin(watch, transform_weights=[0.0, 0.4, 0.6], skin_method="dual_quaternion")
# Or dynamically via lambda:
# root.skin(watch, transform_fn=lambda bone, object_pos, barycentric: ...)
```

---

## 3. Posing, Lazy Reactive Updates & `ObjectGroup` Propagation

- **Automatic Lazy Updates**: Rotating or moving any bone (`elbow.rotation_euler = [45.0, 0.0, 0.0]`, `bone.quaternion = ...`, `bone.position = ...`) automatically marks dependent `SkinBinding`s dirty without eagerly re-deforming the mesh on every setter.
- When geometry or transforms are read (`mesh.get_vertices()`, `mesh.position`, `mesh.transform`, `mesh.transform_matrix`), `ensure_updated()` evaluates skinning **once** for the current pose.
- **`ObjectGroup` Propagation**: Calling `group.update_skin()` or `group.reset_pose()` propagates recursively to all child objects.

```python
# Pose multiple joints; deformation runs once when vertices are queried
root.rotation_euler = [15.0, 0.0, 0.0]
elbow.rotation_euler = [60.0, 0.0, 10.0]
wrist.rotation_euler = [20.0, 0.0, 0.0]

deformed_verts = arm.get_vertices()
# Reset all rigged objects in a group back to canonical bind pose
rig_group.reset_pose()
```

---

## 4. Weight Heatmap Visualization & 60 FPS Animation

- **Weight Visualization**:
  - `arm.show_weights = True` — colors mesh faces by bone influence using `DEFAULT_BONE_PALETTE` (multi-bone blend) or a scientific heatmap (`0.0` Blue -> `0.5` Green -> `1.0` Red) when `arm.weight_bone_index = 1` is set.
- **Live Animation**:
  - Set `self.is_animated = True` on your `BaseScene` subclass and update bone `rotation_euler` inside `construct_model()`.

---

## 5. FBX Skeletal Export & Import (`.fbx`)

The toolkit's pure-Python FBX engine (`cad.core.io.fbx`) natively exports and imports rigged skeletons and skinned meshes:
- `Bone` -> FBX `LimbNode` hierarchy (automatically converting CAD `+Z` bone orientation to FBX/Blender `+Y` `LimbNode` orientation).
- `SkinBinding` -> FBX `Skin` + `Cluster` deformers (`DualQuaternion` or `Linear` `SkinningType`, per-vertex weights, bind transforms).
- Supported via `CADExporter.export(rig_group, "character.fbx")`, `cad save -s my_rig -e character.fbx`, and `FileModel("character.fbx")`.
- Supports Binary FBX 7.1–7.7 (default 7.4, zlib-compressed) and ASCII FBX (`ascii=True` / `format="fbx_ascii"`).
