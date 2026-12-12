# Skeletal Rigging & Skinning

`cad.core.rigging` and `cad.core.geometry.bone` provide a 100% pure-Python (`numpy`/`scipy`/`trimesh`) hierarchical skeletal rigging, skinning, IK, and Binary/ASCII **FBX** round-trip pipeline shared between the interactive viewer and `cad-bridge`.

![Skeletal Rigging & Skinning](../../images/cad_viewer_rigging.png)

## Interactive Rigging Workflow

- **Mouse Bone Selection & Posing**: Click any bone joint or segment in the viewport (`W`/`E`/`R` in `WORLD` or `LOCAL` space) with live skinning deformation.
- **Rig Edit Mode (Freeze Mesh)**: Reposition bone joints to match mesh proportions without deforming the mesh, then rebind cleanly on exit.
- **Hinge Alignment & Mirroring**: One-click **Mirror Bone / Branch L↔R**, **Live Mirror L↔R**, **Nearby Bones** distance culling, and hinge-axis alignment (`Bone.align_roll_to_axis`, `Bone.orient_chain_hinges`, `Bone.orient_hand_digits`).

## Minimal Bone Hierarchy Example

```python
from cad.core.geometry import Bone
from cad.scene import CylinderModel, ObjectGroup

arm_mesh = CylinderModel(6.0, 50.0, position=(0, 0, 25), name="ArmMesh")
shoulder = Bone(name="Shoulder", position=(0, 0, 0), length=25.0)
elbow = Bone(name="Elbow", position=(0, 0, 25), length=25.0)
shoulder.add_child(elbow)

# Bend the elbow joint 35°
elbow.rotation = (35.0, 0.0, 0.0)
rig = ObjectGroup([arm_mesh, shoulder], name="SimpleArmRig")
```

## In This Section

- **[Guide-Pin Auto-Rigger](auto-rig.md)** — Automatic body, 5-finger, and facial pin detection, `Aim Pin` volume-midpoint placement, and bridge automation.
- **[Skinning Solvers & Inverse Kinematics](skinning-ik.md)** — Dual Quaternion Skinning (DQS) vs. LBS, Voxel/Heat/Geodesic weight solvers, and 2-bone / FABRIK IK.
