# Rigging & Skeleton

Interactive skeletal rigging, posing, and Guide-Pin Auto-Rig controls (`header_rigging_skeleton`).

![Skeletal Rigging & Skinning in the CAD viewer](../../../../images/cad_viewer_rigging.png)

## Skeleton Editing & Display Controls

| Control | Description |
| :--- | :--- |
| **Rig Edit Mode (Freeze Mesh)** | Reposition bone joints to fit the mesh without deforming it; optionally recomputes skinning weights on exit (**Recompute Weights on Exit**). |
| **Live Mirror L<>R** (`chk_rig_mirror_x`) | Mirrors bone edits across the X=0 symmetry plane in real time. |
| **Mirror Bone / Branch L<>R** | One-click mirror of the selected bone (or entire limb/hand branch) to the opposite side. |
| **Reset Pose / Align Hinges** | Resets joint rotations to rest pose or aligns finger/limb hinge roll axes cleanly. |
| **Show Skeleton Gizmos / Show Bone Axes (RGB)** | Toggle bone diamond overlays and local RGB orientation axes. |
| **Nearby Bones Slider** (`sld_bone_max_distance`) | Hides skeleton bones farther than the chosen camera distance (`0 = All`) to reduce clutter when inspecting dense hand/face rigs. |

## Guide-Pin Auto-Rigger Controls

| Control | Description |
| :--- | :--- |
| **Detect Guide Pins** | Auto-detects 28 body/face + 40 finger 3D Guide Pins (or seeds from an existing skeleton). |
| **Aim Pin (Shift+Click)** | Toggles surface entry/exit volume-midpoint pin placement for fast joint centering. |
| **Weight Method** | Choose skinning weight solver (`voxel`, `heat`, `geodesic`, `distance`). |
| **Build Rig / Clear Guides** | Generates the rigged skeleton & skinning weights from the current pins, or clears guide pins from the viewport. |
