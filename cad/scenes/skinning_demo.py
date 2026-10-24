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
    BoxModel,
    CylinderModel,
    TorusModel,
    OriginMode,
)



def create_skinned_cylinder(
    length: float = 60.0,
    radius: float = 6.0,
    num_bones: int = 3,
    radial_segments: int = 24,
    height_segments: int = 36,
    name: str = "SkinnedArm",
) -> Tuple[MeshObject, Bone, List[Bone]]:
    """
    Generate an articulated multi-segment cylinder MeshObject rigged with an organic Bone chain.
    Demo utility for procedurally authoring rigged cylindrical test meshes.
    
    Returns:
        (skinned_mesh_object, root_bone, bone_list)
    """
    # 1. Create subdivision cylinder vertices and faces along Z axis from 0 to length
    zs = np.linspace(0.0, length, height_segments + 1, dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False, dtype=np.float32)

    verts = []
    for z in zs:
        rel_z = z / length
        bulge = 1.0 + 0.15 * math.sin(rel_z * math.pi * num_bones)
        r = radius * bulge
        for th in thetas:
            x = float(r * math.cos(th))
            y = float(r * math.sin(th))
            verts.append([x, y, float(z)])

    verts_arr = np.array(verts, dtype=np.float32)

    faces = []
    for h in range(height_segments):
        ring0 = h * radial_segments
        ring1 = (h + 1) * radial_segments
        for r_idx in range(radial_segments):
            next_r = (r_idx + 1) % radial_segments
            v0 = ring0 + r_idx
            v1 = ring0 + next_r
            v2 = ring1 + next_r
            v3 = ring1 + r_idx
            faces.append([v0, v1, v2])
            faces.append([v0, v2, v3])

    faces_arr = np.array(faces, dtype=np.int32)

    # 2. Build hierarchical bone chain
    bone_len = length / float(num_bones)
    root_bone = Bone(f"{name}_RootBone", length=bone_len, radius=radius * 0.45)
    bone_list = [root_bone]

    curr_parent = root_bone
    for b_idx in range(1, num_bones):
        child_bone = Bone(f"{name}_Bone{b_idx}", length=bone_len, radius=radius * 0.4)
        curr_parent.add_child_bone(child_bone, position=[0.0, 0.0, bone_len])
        bone_list.append(child_bone)
        curr_parent = child_bone

    # 3. Create standard MeshObject and skin it to root_bone
    mesh = MeshObject(
        name=name,
        vertices=verts_arr,
        faces=faces_arr,
        color=(210, 180, 150, 255),
    )

    # Use lambda skinning based on skeleton barycentric coordinate u along the arm
    binding = root_bone.skin(
        mesh,
        bones=bone_list,
        weight_fn=lambda idx, pos, bone, barycentric, skeleton_barycentric: (
            max(0.0, 1.0 - abs(skeleton_barycentric - (bone_list.index(bone) / float(num_bones))) * num_bones)
        ),
    )

    return mesh, root_bone, bone_list


class BoneSkinningDemoScene(BaseScene):
    """
    Interactive 3D Rigging and Linear Blend Skinning Demonstration Scene.
    """

    name: str = "Skeletal Rigging & Skinning"
    default_render_mode: str = "Skinning Heatmap"

    def __init__(self):
        super().__init__()

        # Joint angle parameters (degrees)
        self.shoulder_pitch: float = 0.0
        self.shoulder_yaw: float = 0.0
        self.elbow_bend: float = 35.0
        self.elbow_twist: float = 0.0
        self.wrist_pitch: float = 20.0
        self.wrist_yaw: float = 0.0
        self.hand_pitch: float = 0.0
        self.hand_yaw: float = 0.0
        self.hand_roll: float = 0.0

        # Rig & Display Options
        self.show_accessories: bool = True
        self.animate_rig: bool = False
        self.is_animated: bool = False
        self.shoulder_ring: Optional[TorusModel] = None
        self.wrist_band: Optional[TorusModel] = None
        self.elbow_flex_guard: Optional[TorusModel] = None
        self.tentacle_watch: Optional[BoxModel] = None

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
        self.hand_bone = Bone("Hand_Bone", length=bl * 0.6, radius=r * 0.25)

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

        # Joint-centered & tentacle skinning weighting across skeletal articulations:
        # Joint 1 (Elbow): z = bl (25.0 mm) between Shoulder_Bone [0] and Elbow_Bone [1]
        # Forearm / Wrist: z = 45..50 mm between Elbow_Bone [1] and Wrist_Bone [2]
        # Tentacle Section: continuous smooth blend between Wrist_Bone [2] (z=50) and Hand_Bone [3] (z=75)
        def compute_rig_weight(world_pos, bone):
            z = world_pos[2]
            blend_elbow = 5.0
            t_elbow = float(np.clip((z - (bl - blend_elbow)) / (2.0 * blend_elbow), 0.0, 1.0))
            if z < 45.0:
                w0 = 1.0 - t_elbow
                w1 = t_elbow
                w2 = 0.0
                w3 = 0.0
            elif z < 50.0:
                t_ew = (z - 45.0) / 5.0
                w0 = 0.0
                w1 = 1.0 - t_ew
                w2 = t_ew
                w3 = 0.0
            elif z <= 75.0:
                t_tent = (z - 50.0) / 25.0
                w0 = 0.0
                w1 = 0.0
                w2 = 1.0 - t_tent
                w3 = t_tent
            else:
                w0 = 0.0
                w1 = 0.0
                w2 = 0.0
                w3 = 1.0

            if bone == self.bones_list[0]:
                return w0
            elif bone == self.bones_list[1]:
                return w1
            elif bone == self.bones_list[2]:
                return w2
            elif bone == self.bones_list[3]:
                return w3
            return 0.0

        # Skin standard MeshObject to bone hierarchy using joint-centered lambda weighting
        self.root_bone.skin(
            self.skinned_arm,
            bones=self.bones_list,
            weight_fn=compute_rig_weight,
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

        except Exception as e:
            print(f"[WARN] Failed to attach shoulder accessory: {e}")
            self.shoulder_ring = None

        # 3b. Skinned Accessory: Metallic Wrist Energy Band
        # Skinned across the tentacle base (z = 55 mm) so it smoothly accounts for Hand & Wrist motion
        try:
            self.wrist_band = TorusModel(
                major_radius=r * 0.95,
                minor_radius=1.0,
                origin_mode=OriginMode.CENTER,
                color=(70, 170, 240, 255),
                name="Wrist_Energy_Band",
            )
            self.wrist_band.position = np.array([0.0, 0.0, 2.0 * bl + bl * 0.2], dtype=np.float32)
            self.root_bone.skin(
                self.wrist_band,
                bones=self.bones_list,
                weight_fn=compute_rig_weight,
            )
        except Exception as e:
            print(f"[WARN] Failed to create wrist energy band: {e}")
            self.wrist_band = None

        # 4. Skinned Accessory: Elbow Joint Flex Guard
        # Skinned directly to the skeleton across the flexing joint (Shoulder & Elbow bones)
        # to demonstrate smooth linear blend skinning and joint deformation tracking.
        try:
            self.elbow_flex_guard = TorusModel(
                major_radius=r * 1.18,
                minor_radius=1.2,
                origin_mode=OriginMode.CENTER,
                color=(240, 60, 60, 255),  # Vibrant crimson flex guard
                name="Elbow_Flex_Guard",
            )
            self.elbow_flex_guard.position = np.array([0.0, 0.0, bl], dtype=np.float32)
            self.root_bone.skin(
                self.elbow_flex_guard,
                bones=self.bones_list,
                weight_fn=compute_rig_weight,
            )
        except Exception as e:
            print(f"[WARN] Failed to create elbow flex guard: {e}")
            self.elbow_flex_guard = None

        # 5. Rigid Transform-Skinned Accessory: Smartwatch Box on Tentacle
        # Positioned at z = 62.5 mm (midpoint of the tentacle between Wrist and Hand) on the +X outer surface.
        # Uses purely rigid transform skinning (no vertex deformation) so only its position & rotation follow the tentacle.
        try:
            self.tentacle_watch = BoxModel(
                length=3.0,
                width=6.0,
                height=7.0,
                origin_mode=OriginMode.CENTER,
                color=(40, 180, 240, 255),  # Sleek cyan / electric smartwatch casing
                name="Tentacle_Watch_Module",
            )
            self.tentacle_watch.position = np.array([5.8, 0.0, bl * 2.5], dtype=np.float32)
            self.root_bone.skin(
                self.tentacle_watch,
                bones=self.bones_list,
                transform_fn=lambda bone, object_pos: compute_rig_weight(object_pos, bone),
            )
        except Exception as e:
            print(f"[WARN] Failed to create tentacle watch module: {e}")
            self.tentacle_watch = None

        # 6. Decorative Mounting Pedestal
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

        # 5. Root composite container (stable instance preserved across frames)
        self.root_group = ObjectGroup("RiggingScene")
        self.root_group.add(self.root_bone)
        self.root_group.add(self.skinned_arm)
        if self.elbow_flex_guard is not None:
            self.root_group.add(self.elbow_flex_guard)
        if self.wrist_band is not None:
            self.root_group.add(self.wrist_band)
        if self.tentacle_watch is not None:
            self.root_group.add(self.tentacle_watch)
        if self.pedestal is not None:
            self.root_group.add(self.pedestal)
        self.model = self.root_group

    def construct_model(self) -> MeshObject:
        """
        Evaluate current joint poses, execute linear blend skinning,
        and assemble the root scene graph node.
        """
        # If live animation is on, compute smooth sinusoidal flexing and tentacle wave
        if self.animate_rig:
            t = time.time() * 2.0
            self.elbow_bend = 40.0 + 30.0 * math.sin(t)
            self.shoulder_pitch = 15.0 * math.sin(t * 0.7)
            self.shoulder_yaw = 20.0 * math.cos(t * 0.5)

            # Multi-axis undulating traveling wave along the tentacle section (Wrist -> Hand)
            t_tent = t * 2.5
            self.wrist_pitch = 30.0 * math.sin(t_tent)
            self.wrist_yaw = 25.0 * math.cos(t_tent * 0.8)
            self.hand_pitch = 50.0 * math.sin(t_tent - 1.2)  # Traveling wave phase delay
            self.hand_yaw = 40.0 * math.cos(t_tent * 0.8 - 1.2)
            self.hand_roll = 25.0 * math.sin(t_tent * 1.5)

        # 1. Apply joint rotations
        self.root_bone.rotation_euler = [self.shoulder_pitch, self.shoulder_yaw, 0.0]
        self.elbow_bone.rotation_euler = [self.elbow_bend, 0.0, self.elbow_twist]
        self.wrist_bone.rotation_euler = [self.wrist_pitch, self.wrist_yaw, 0.0]
        self.hand_bone.rotation_euler = [self.hand_pitch, self.hand_yaw, self.hand_roll]

        # 2. Toggle accessories visibility
        if self.shoulder_ring is not None:
            self.shoulder_ring.visible = self.show_accessories
        if self.wrist_band is not None:
            self.wrist_band.visible = self.show_accessories
        if self.elbow_flex_guard is not None:
            self.elbow_flex_guard.visible = self.show_accessories
        if self.tentacle_watch is not None:
            self.tentacle_watch.visible = self.show_accessories

        # 3. Execute Linear Blend Skinning Deformation
        self.skinned_arm.update_skin()
        if self.elbow_flex_guard is not None:
            self.elbow_flex_guard.update_skin()
        if self.wrist_band is not None:
            self.wrist_band.update_skin()

        # 4. Surface-Frame Rigid Transform Tracking for Watch Module:
        # Keeps the rigid box strictly parallel to the curved tentacle mesh surface at all times.
        if self.tentacle_watch is not None:
            v_arm = self.skinned_arm.get_vertices()
            h = 33
            ri = 0
            rad_segs = 24
            idx_c = h * rad_segs + ri
            idx_next_z = (h + 1) * rad_segs + ri
            idx_prev_z = (h - 1) * rad_segs + ri
            idx_next_th = h * rad_segs + (ri + 1) % rad_segs
            idx_prev_th = h * rad_segs + (ri - 1) % rad_segs

            p_c = v_arm[idx_c]
            t_spine = v_arm[idx_next_z] - v_arm[idx_prev_z]
            t_spine /= max(1e-6, float(np.linalg.norm(t_spine)))
            b_circ = v_arm[idx_next_th] - v_arm[idx_prev_th]
            b_circ /= max(1e-6, float(np.linalg.norm(b_circ)))
            n_surf = np.cross(b_circ, t_spine)
            n_surf /= max(1e-6, float(np.linalg.norm(n_surf)))
            b_circ = np.cross(t_spine, n_surf)
            b_circ /= max(1e-6, float(np.linalg.norm(b_circ)))

            Lx = 3.0
            box_center = p_c + (Lx * 0.5) * n_surf
            R = np.column_stack([n_surf, b_circ, t_spine])
            M = np.eye(4, dtype=np.float32)
            M[:3, :3] = R
            M[:3, 3] = box_center
            self.tentacle_watch.transform_matrix = M

        # Invalidate composite group transform/bounds cache so scene bounding box refreshes dynamically
        if hasattr(self, "root_group") and self.root_group is not None:
            self.root_group.invalidate_transform_cache()
            self.model = self.root_group
            return self.root_group

        return self.model

    def get_model(self) -> MeshObject:
        if self.animate_rig:
            return self.construct_model()
        if hasattr(self, "model") and self.model is not None:
            return self.model
        return self.construct_model()



    def set_pose_preset(self, preset_name: str) -> None:
        """Apply predefined standard pose angles."""
        if preset_name == "Rest Pose":
            self.shoulder_pitch = 0.0
            self.shoulder_yaw = 0.0
            self.elbow_bend = 0.0
            self.elbow_twist = 0.0
            self.wrist_pitch = 0.0
            self.wrist_yaw = 0.0
            self.hand_pitch = 0.0
            self.hand_yaw = 0.0
            self.hand_roll = 0.0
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
            self.hand_pitch = 0.0
            self.hand_yaw = 0.0
            self.hand_roll = 0.0
        elif preset_name == "Tentacle Wave (S-Curve)":
            self.shoulder_pitch = 10.0
            self.shoulder_yaw = 0.0
            self.elbow_bend = 20.0
            self.elbow_twist = 0.0
            self.wrist_pitch = 35.0
            self.wrist_yaw = -25.0
            self.hand_pitch = -50.0
            self.hand_yaw = 35.0
            self.hand_roll = 20.0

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
            "slider_hand_pitch",
            "slider_hand_yaw",
            "slider_hand_roll",
            "chk_show_accessories",
            "chk_animate_rig",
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
            if dpg.does_item_exist("slider_hand_pitch"):
                self.hand_pitch = float(dpg.get_value("slider_hand_pitch"))
            if dpg.does_item_exist("slider_hand_yaw"):
                self.hand_yaw = float(dpg.get_value("slider_hand_yaw"))
            if dpg.does_item_exist("slider_hand_roll"):
                self.hand_roll = float(dpg.get_value("slider_hand_roll"))
            self.construct_model()
            if on_change_callback:
                on_change_callback()

        def on_display_change(sender=None, val=None):
            if dpg.does_item_exist("chk_show_accessories"):
                self.show_accessories = bool(dpg.get_value("chk_show_accessories"))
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
            if dpg.does_item_exist("slider_hand_pitch"):
                dpg.set_value("slider_hand_pitch", self.hand_pitch)
            if dpg.does_item_exist("slider_hand_yaw"):
                dpg.set_value("slider_hand_yaw", self.hand_yaw)
            if dpg.does_item_exist("slider_hand_roll"):
                dpg.set_value("slider_hand_roll", self.hand_roll)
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
                    "Tentacle Wave (S-Curve)",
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
            dpg.add_slider_float(
                label="Hand / Tentacle Pitch",
                tag="slider_hand_pitch",
                default_value=self.hand_pitch,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Hand / Tentacle Yaw",
                tag="slider_hand_yaw",
                default_value=self.hand_yaw,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )
            dpg.add_slider_float(
                label="Hand / Tentacle Roll",
                tag="slider_hand_roll",
                default_value=self.hand_roll,
                min_value=-90.0,
                max_value=90.0,
                format="%.1f°",
                callback=on_angle_change,
            )

            dpg.add_separator()
            dpg.add_checkbox(
                label="Show Accessories (Pauldron, Guard, Wrist Band & Watch)",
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
