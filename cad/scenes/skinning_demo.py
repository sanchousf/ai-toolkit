"""
Bones & Character Rigging / Skinning Demo Scene.
Demonstrates:
1. Multi-joint skeletal hierarchy with Maya-style diamond gizmos.
2. Smooth Linear Blend Skinning (LBS) on an organic subdivision limb.
3. Rigid attachment of accessories (armor cuffs) parented to bones.
4. Interactive joint posing (Shoulder, Elbow, Wrist) with flex and twist.
5. Real-time bone weight painting visualization (multi-bone blend & heatmaps).
6. 60 FPS live sinusoidal animation mode.
"""

from __future__ import annotations
import math
import time
from typing import Callable, Optional, Tuple, Dict, Any, List, Union
import numpy as np

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

from cad.scene import (
    BaseScene,
    MeshObject,
    ObjectGroup,
    Bone,
    SkinBinding,
    SkinnedMesh,
    create_skinned_cylinder,
    CylinderModel,
    TorusModel,
    OriginMode,
)


class BoneSkinningDemoScene(BaseScene):
    """
    Interactive 3D Rigging and Linear Blend Skinning Demonstration Scene.
    """

    name: str = "Skeletal Rigging & Skinning"

    def __init__(self):
        super().__init__()

        # Joint angle parameters (degrees)
        self.shoulder_pitch: float = 0.0
        self.shoulder_yaw: float = 0.0
        self.elbow_bend: float = 35.0
        self.elbow_twist: float = 0.0
        self.wrist_pitch: float = 20.0
        self.wrist_yaw: float = 0.0

        # Rig & Display Options
        self.show_skeleton: bool = True
        self.show_accessories: bool = True
        self.shading_mode: str = "Multi-Bone Weight Blend"
        self.animate_rig: bool = False
        self.is_animated: bool = False
        self.shoulder_ring: Optional[TorusModel] = None
        self.wrist_band: Optional[TorusModel] = None

        # Internal Rig Structure
        self._arm_length: float = 75.0
        self._arm_radius: float = 6.0
        self._num_bones: int = 3
        self._bone_length: float = self._arm_length / float(self._num_bones)

        # Build skeleton & skinned mesh
        self._build_rig()
        self.construct_model()

    def _build_rig(self) -> None:
        """Create the skeletal bone hierarchy, skinned arm mesh, and attached accessories."""
        bl = self._bone_length
        r = self._arm_radius

        # 1. Bones: Shoulder -> Elbow -> Wrist -> Hand
        self.root_bone = Bone("Shoulder_Bone", length=bl, radius=r * 0.45)
        self.elbow_bone = Bone("Elbow_Bone", length=bl, radius=r * 0.40)
        self.wrist_bone = Bone("Wrist_Bone", length=bl, radius=r * 0.35)
        self.hand_bone = Bone("Hand_Bone", length=bl * 0.5, radius=r * 0.25)

        self.root_bone.add_child_bone(self.elbow_bone, position=[0.0, 0.0, bl])
        self.elbow_bone.add_child_bone(self.wrist_bone, position=[0.0, 0.0, bl])
        self.wrist_bone.add_child_bone(self.hand_bone, position=[0.0, 0.0, bl])

        self.bones_list = [self.root_bone, self.elbow_bone, self.wrist_bone, self.hand_bone]

        # 2. Skinned Arm Mesh (high-resolution cylinder with organic taper)
        rad_segs = 24
        h_segs = 40
        zs = np.linspace(0.0, self._arm_length, h_segs + 1, dtype=np.float32)
        thetas = np.linspace(0.0, 2.0 * math.pi, rad_segs, endpoint=False, dtype=np.float32)

        verts = []
        for z in zs:
            rel_z = z / self._arm_length
            profile = 1.0 + 0.18 * math.sin(rel_z * math.pi * 1.5) - 0.15 * rel_z
            curr_r = r * profile
            for th in thetas:
                x = float(curr_r * math.cos(th))
                y = float(curr_r * math.sin(th))
                verts.append([x, y, float(z)])

        # Add bottom and top center vertices for watertight end caps
        bottom_center_idx = len(verts)
        verts.append([0.0, 0.0, 0.0])
        top_center_idx = len(verts)
        verts.append([0.0, 0.0, float(self._arm_length)])

        faces = []
        for h in range(h_segs):
            r0 = h * rad_segs
            r1 = (h + 1) * rad_segs
            for ri in range(rad_segs):
                next_ri = (ri + 1) % rad_segs
                v0 = r0 + ri
                v1 = r0 + next_ri
                v2 = r1 + next_ri
                v3 = r1 + ri
                faces.append([v0, v1, v2])
                faces.append([v0, v2, v3])

        # Bottom cap fan (outward -Z)
        for ri in range(rad_segs):
            next_ri = (ri + 1) % rad_segs
            faces.append([bottom_center_idx, next_ri, ri])

        # Top cap fan (outward +Z)
        last_ring = h_segs * rad_segs
        for ri in range(rad_segs):
            next_ri = (ri + 1) % rad_segs
            faces.append([top_center_idx, last_ring + ri, last_ring + next_ri])

        verts_arr = np.array(verts, dtype=np.float32)
        faces_arr = np.array(faces, dtype=np.int32)

        self.skinned_arm = MeshObject(
            name="DeformableArm",
            vertices=verts_arr,
            faces=faces_arr,
            color=(225, 195, 165, 255),  # Warm skin/silicone tone
        )

        # Skin standard MeshObject to bone hierarchy using lambda weighting
        joint_zs = [0.0, bl, bl * 2.0, self._arm_length]
        self.root_bone.skin(
            self.skinned_arm,
            bones=self.bones_list,
            weight_fn=lambda idx, pos, bone, barycentric, skeleton_barycentric: (
                max(0.0, 1.0 - abs(pos[2] - joint_zs[self.bones_list.index(bone)]) / (bl * 0.75))
            ),
        )

        # 3. Rigid Attachments: Gold Shoulder Pauldron & Metallic Wrist Ring
        try:
            self.shoulder_ring = TorusModel(
                major_radius=r * 1.25,
                minor_radius=1.2,
                origin_mode=OriginMode.CENTER,
                color=(230, 180, 50, 255),
                name="Shoulder_Armor_Pauldron",
            )
            self.shoulder_ring.position = np.array([0.0, 0.0, 3.0], dtype=np.float32)
            self.root_bone.attach_mesh(self.shoulder_ring)

            self.wrist_band = TorusModel(
                major_radius=r * 0.95,
                minor_radius=1.0,
                origin_mode=OriginMode.CENTER,
                color=(70, 170, 240, 255),
                name="Wrist_Energy_Band",
            )
            self.wrist_band.position = np.array([0.0, 0.0, bl * 0.2], dtype=np.float32)
            self.wrist_bone.attach_mesh(self.wrist_band)
        except Exception as e:
            print(f"[WARN] Failed to attach accessories: {e}")
            self.shoulder_ring = None
            self.wrist_band = None

        # 4. Decorative Mounting Pedestal
        try:
            self.pedestal = CylinderModel(
                radius=r * 2.2,
                height=4.0,
                color=(60, 65, 75, 255),
                origin_mode=OriginMode.CENTER,
                name="Rig_Mounting_Base",
            )
            self.pedestal.position = np.array([0.0, 0.0, -2.0], dtype=np.float32)
        except Exception:
            self.pedestal = None

    def construct_model(self) -> MeshObject:
        """
        Evaluate current joint poses, execute linear blend skinning,
        and assemble the root scene graph node.
        """
        # If live animation is on, compute smooth sinusoidal flexing
        if self.animate_rig:
            t = time.time() * 2.0
            self.elbow_bend = 45.0 + 35.0 * math.sin(t)
            self.wrist_pitch = 25.0 * math.cos(t * 1.3)
            self.shoulder_pitch = 15.0 * math.sin(t * 0.7)
            self.shoulder_yaw = 20.0 * math.cos(t * 0.5)

        # 1. Apply joint rotations
        self.root_bone.rotation_euler = [self.shoulder_pitch, self.shoulder_yaw, 0.0]
        self.elbow_bone.rotation_euler = [self.elbow_bend, 0.0, self.elbow_twist]
        self.wrist_bone.rotation_euler = [self.wrist_pitch, self.wrist_yaw, 0.0]

        # 2. Toggle skeleton gizmo & accessories visibility
        for b in self.bones_list:
            b.show_gizmo = self.show_skeleton
        if self.shoulder_ring is not None:
            self.shoulder_ring.visible = self.show_accessories
        if self.wrist_band is not None:
            self.wrist_band.visible = self.show_accessories

        # 3. Update Shading & Weight Visualization
        if self.shading_mode == "Standard Lit Material":
            self.skinned_arm.show_weights = False
        elif self.shading_mode == "Multi-Bone Weight Blend":
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = None
        elif "Shoulder" in self.shading_mode:
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = 0
        elif "Elbow" in self.shading_mode:
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = 1
        elif "Wrist" in self.shading_mode:
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = 2
        elif "Hand" in self.shading_mode:
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = 3

        # 4. Execute Linear Blend Skinning Deformation
        self.skinned_arm.update_skin(world_space=True)

        # 5. Root composite container
        root_group = ObjectGroup("RiggingScene")
        root_group.add(self.root_bone)
        root_group.add(self.skinned_arm)
        if self.pedestal is not None:
            root_group.add(self.pedestal)

        self.model = root_group
        return self.model

    def get_model(self) -> MeshObject:
        if self.animate_rig:
            return self.construct_model()
        if hasattr(self, "model") and self.model is not None:
            return self.model
        return self.construct_model()

    def on_object_selected(self, obj: Optional[MeshObject], name: str, info: Dict[str, Any]) -> None:
        """Dynamically update weight visualization when a bone or the skinned arm is selected."""
        if obj is not None and isinstance(obj, Bone) and obj in self.bones_list:
            bone_idx = self.bones_list.index(obj)
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = bone_idx
            mode_label = f"Heatmap: {obj.name.replace('_', ' ')}"
            self.shading_mode = mode_label
            if dpg and dpg.does_item_exist("combo_shading_mode"):
                dpg.set_value("combo_shading_mode", mode_label)
            if hasattr(self, "model") and self.model is not None:
                self.model.invalidate_cache()
            self.construct_model()
        elif obj is self.skinned_arm:
            self.skinned_arm.show_weights = True
            self.skinned_arm.weight_bone_index = None
            self.shading_mode = "Multi-Bone Weight Blend"
            if dpg and dpg.does_item_exist("combo_shading_mode"):
                dpg.set_value("combo_shading_mode", "Multi-Bone Weight Blend")
            if hasattr(self, "model") and self.model is not None:
                self.model.invalidate_cache()
            self.construct_model()

    def set_pose_preset(self, preset_name: str) -> None:
        """Apply predefined standard pose angles."""
        if preset_name == "Rest Pose":
            self.shoulder_pitch = 0.0
            self.shoulder_yaw = 0.0
            self.elbow_bend = 0.0
            self.elbow_twist = 0.0
            self.wrist_pitch = 0.0
            self.wrist_yaw = 0.0
        elif preset_name == "Flex 90° (L-Bend)":
            self.shoulder_pitch = 0.0
            self.shoulder_yaw = 0.0
            self.elbow_bend = 90.0
            self.elbow_twist = 0.0
            self.wrist_pitch = 15.0
            self.wrist_yaw = 0.0
        elif preset_name == "Curled Arm (120°)":
            self.shoulder_pitch = -20.0
            self.shoulder_yaw = 10.0
            self.elbow_bend = 120.0
            self.elbow_twist = 15.0
            self.wrist_pitch = 45.0
            self.wrist_yaw = 10.0
        elif preset_name == "S-Curve Wave":
            self.shoulder_pitch = 30.0
            self.shoulder_yaw = 20.0
            self.elbow_bend = -45.0
            self.elbow_twist = 20.0
            self.wrist_pitch = 40.0
            self.wrist_yaw = -25.0
        elif preset_name == "Reach Forward":
            self.shoulder_pitch = 85.0
            self.shoulder_yaw = 0.0
            self.elbow_bend = 15.0
            self.elbow_twist = 0.0
            self.wrist_pitch = -10.0
            self.wrist_yaw = 0.0

        self.construct_model()

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """Construct interactive DearPyGui controls."""
        if dpg is None:
            return

        for tag in (
            "header_rigging_ui",
            "slider_shoulder_pitch",
            "slider_shoulder_yaw",
            "slider_elbow_bend",
            "slider_elbow_twist",
            "slider_wrist_pitch",
            "slider_wrist_yaw",
            "chk_show_skeleton",
            "chk_show_accessories",
            "chk_animate_rig",
            "combo_shading_mode",
            "combo_pose_preset",
        ):
            if dpg.does_item_exist(tag):
                try:
                    dpg.delete_item(tag)
                except Exception:
                    pass

        def on_angle_change(sender, val):
            self.shoulder_pitch = float(dpg.get_value("slider_shoulder_pitch"))
            self.shoulder_yaw = float(dpg.get_value("slider_shoulder_yaw"))
            self.elbow_bend = float(dpg.get_value("slider_elbow_bend"))
            self.elbow_twist = float(dpg.get_value("slider_elbow_twist"))
            self.wrist_pitch = float(dpg.get_value("slider_wrist_pitch"))
            self.wrist_yaw = float(dpg.get_value("slider_wrist_yaw"))
            self.construct_model()
            if on_change_callback:
                on_change_callback()

        def on_display_change(sender, val):
            self.show_skeleton = bool(dpg.get_value("chk_show_skeleton"))
            if dpg.does_item_exist("chk_show_accessories"):
                self.show_accessories = bool(dpg.get_value("chk_show_accessories"))
            self.shading_mode = str(dpg.get_value("combo_shading_mode"))
            self.construct_model()
            if on_change_callback:
                on_change_callback()

        def on_anim_toggle(sender, val):
            self.animate_rig = bool(val)
            self.is_animated = bool(val)
            if on_change_callback:
                on_change_callback()

        def on_preset_select(sender, val):
            self.set_pose_preset(val)
            dpg.set_value("slider_shoulder_pitch", self.shoulder_pitch)
            dpg.set_value("slider_shoulder_yaw", self.shoulder_yaw)
            dpg.set_value("slider_elbow_bend", self.elbow_bend)
            dpg.set_value("slider_elbow_twist", self.elbow_twist)
            dpg.set_value("slider_wrist_pitch", self.wrist_pitch)
            dpg.set_value("slider_wrist_yaw", self.wrist_yaw)
            self.construct_model()
            if on_change_callback:
                on_change_callback()

        with dpg.collapsing_header(
            label="🦴  Skeletal Rigging & Skinning Controls",
            tag="header_rigging_ui",
            default_open=True,
            parent=parent_tag,
        ):
            dpg.add_text("Pose Presets:", color=(180, 210, 255, 255))
            dpg.add_combo(
                items=[
                    "Rest Pose",
                    "Flex 90° (L-Bend)",
                    "Curled Arm (120°)",
                    "S-Curve Wave",
                    "Reach Forward",
                ],
                default_value="Flex 90° (L-Bend)",
                tag="combo_pose_preset",
                width=355,
                callback=on_preset_select,
            )
            dpg.add_separator()

            dpg.add_text("Joint Posing Sliders (Degrees):", color=(220, 220, 220, 255))
            dpg.add_slider_float(
                label="Shoulder Pitch",
                tag="slider_shoulder_pitch",
                default_value=self.shoulder_pitch,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Shoulder Yaw",
                tag="slider_shoulder_yaw",
                default_value=self.shoulder_yaw,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Elbow Bend",
                tag="slider_elbow_bend",
                default_value=self.elbow_bend,
                min_value=-120.0,
                max_value=120.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Elbow Twist",
                tag="slider_elbow_twist",
                default_value=self.elbow_twist,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Wrist Pitch",
                tag="slider_wrist_pitch",
                default_value=self.wrist_pitch,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Wrist Yaw",
                tag="slider_wrist_yaw",
                default_value=self.wrist_yaw,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )

            dpg.add_separator()
            dpg.add_text("Skinning & Weight Visualization:", color=(120, 220, 160, 255))
            dpg.add_combo(
                items=[
                    "Standard Lit Material",
                    "Multi-Bone Weight Blend",
                    "Heatmap: Shoulder Bone",
                    "Heatmap: Elbow Bone",
                    "Heatmap: Wrist Bone",
                    "Heatmap: Hand Bone",
                ],
                default_value=self.shading_mode,
                tag="combo_shading_mode",
                width=355,
                callback=on_display_change,
            )
            dpg.add_checkbox(
                label="Show Maya Skeleton Gizmo",
                tag="chk_show_skeleton",
                default_value=self.show_skeleton,
                callback=on_display_change,
            )
            dpg.add_checkbox(
                label="Show Accessories (Pauldron & Wrist Band)",
                tag="chk_show_accessories",
                default_value=self.show_accessories,
                callback=on_display_change,
            )
            dpg.add_checkbox(
                label="Animate Rig (60 FPS Sine Wave)",
                tag="chk_animate_rig",
                default_value=self.animate_rig,
                callback=on_anim_toggle,
            )

    def construct_ui(self, parent_tag: Union[int, str], request_render: Optional[Callable[[], None]] = None) -> None:
        """Alias for setup_ui."""
        self.setup_ui(parent_tag, request_render)


# Scene factory exports
Scene = BoneSkinningDemoScene

def create_scene() -> BaseScene:
    return BoneSkinningDemoScene()

__all__ = [
    "BoneSkinningDemoScene",
    "Scene",
    "create_scene",
]
