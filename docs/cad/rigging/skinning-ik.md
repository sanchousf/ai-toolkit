# Skinning Solvers & Inverse Kinematics

## Skinning Deformation: DQS vs. LBS

- **Dual Quaternion Skinning (DQS)** *(default)*: Preserves joint volume during large rotations (elbows, knees, wrists, fingers) without the "candy-wrapper" collapse artifact.
- **Linear Blend Skinning (LBS)**: Classic matrix-blending skinning for maximum compatibility with legacy pipelines.

## Automatic Bone Weight Solvers (`compute_bone_weights`)

| Method | Best For | Notes |
| :--- | :--- | :--- |
| **`voxel`** *(default)* | Multi-island meshes, layered clothing, accessories, non-manifold characters | Vectorized **Geodesic Voxel Binding** — robust even when armor/clothes are separate disconnected shells |
| **`heat`** | Clean single-shell watertight characters | **Bone Heat Diffusion PDE** — very smooth organic falloff along surface topology |
| **`geodesic`** | Surface-connected meshes | Shortest-path surface distance weighting |
| **`distance`** | Rigid/mechanical drafts & fast previews | Direct Euclidean distance falloff |

## Inverse Kinematics (IK)

- **`solve_two_bone_ik`**: Closed-form analytical 2-bone IK solver with pole vector control (arms, legs).
- **`solve_fabrik_ik`**: Iterative **FABRIK** solver for arbitrary multi-bone chains (tails, spines, tentacles, robotic arms).

```python
from cad.core.geometry.skinning import compute_bone_weights
from cad.core.rigging import solve_two_bone_ik

# Compute automatic skinning weights for a mesh and skeleton
compute_bone_weights(arm_mesh, [shoulder, elbow], method="voxel")

# Solve 2-bone analytical IK to reach a target 3D point
solve_two_bone_ik(shoulder, elbow, target=(15.0, 10.0, 38.0), pole_target=(0.0, -25.0, 25.0))
```
