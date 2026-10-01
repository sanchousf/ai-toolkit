"""
3D Primitives & SDF Test Scene Module.
Manages parametric primitives (Box, Sphere, Cylinder, Capsule, Cone, Torus, Text 3D),
procedural SDF Gyroid, and composite SDFGroup (Boolean CSG & Blending) with interactive DearPyGui controls
including 3D Position, 3D Rotation (Euler / Quaternion), and 3D Scale.
"""

from __future__ import annotations
import os
import sys
import math
from pathlib import Path
from typing import Optional, Dict, Any, Callable, List, Tuple
import numpy as np
import dearpygui.dearpygui as dpg

try:
    from cad.scene import BaseScene
    from cad.core.geometry import MeshObject, OriginMode, SimplifierBackend, DecimateMethod
    from cad.core.modeling import MeshSimplifier
    from cad.core.sdf import SDFModel, SDFGroup, SDFOps
    from cad.core.primitives import (
        BoxModel,
        SphereModel,
        CylinderModel,
        CapsuleModel,
        ConeModel,
        TorusModel,
        PolylineModel,
        TextObject,
        get_available_fonts,
    )
    from cad.core.common import is_remesh_installed
except ImportError:
    from scene import BaseScene
    from core.geometry import MeshObject, OriginMode, SimplifierBackend, DecimateMethod
    from core.modeling import MeshSimplifier
    from core.sdf import SDFModel, SDFGroup, SDFOps
    from core.primitives import (
        BoxModel,
        SphereModel,
        CylinderModel,
        CapsuleModel,
        ConeModel,
        TorusModel,
        PolylineModel,
        TextObject,
        get_available_fonts,
    )
    from core.common import is_remesh_installed


def make_gyroid_sdf(scale: float = 0.18, thickness: float = 0.25, radius: float = 24.0) -> Callable[[np.ndarray], np.ndarray]:
    """Return a Signed Distance Function for a sphere-bounded TPMS Gyroid surface."""
    def sdf(p: np.ndarray) -> np.ndarray:
        pts = np.asarray(p, dtype=np.float32)
        x = pts[..., 0] * scale
        y = pts[..., 1] * scale
        z = pts[..., 2] * scale
        val = np.cos(x) * np.sin(y) + np.cos(y) * np.sin(z) + np.cos(z) * np.sin(x)
        g_dist = (np.abs(val) - thickness) / max(1e-4, scale)
        s_dist = np.linalg.norm(pts, axis=-1) - radius
        return np.maximum(g_dist, s_dist)
    return sdf


class TestScene(BaseScene):
    """
    Parametric 3D Primitives & Procedural SDF Test Scene with Full Spatial Transformations.
    """

    __test__: bool = False
    name: str = "3D Primitives & SDF"

    PRIMITIVE_TYPES = [
        "Box",
        "Sphere",
        "Cylinder",
        "Capsule",
        "Cone",
        "Torus",
        "Polyline",
        "Text 3D",
        "SDF Gyroid",
        "SDF CSG Group",
    ]

    CSG_OPERATIONS = [
        "Smooth Union (Blend)",
        "Boolean Union",
        "Boolean Difference (Cut)",
        "Boolean Intersection",
        "Chamfer Union",
    ]

    @classmethod
    def get_simplify_backends(cls) -> List[str]:
        backends = []
        if is_remesh_installed():
            backends.append("PyVista (VTK C++)")
        backends.append("Custom (Pure Python)")
        return backends

    @property
    def SIMPLIFY_BACKENDS(self) -> List[str]:
        return self.get_simplify_backends()

    SIMPLIFY_METHODS = [
        "Decimate Pro (Topology Preserving)",
        "Decimate (Quadric Error)",
        "Clean Only",
    ]

    def __init__(self):
        super().__init__()
        self.available_fonts: List[str] = get_available_fonts()
        self.origin_mode: OriginMode = OriginMode.GROUND

        # CSG Group child primitives
        self._csg_box = BoxModel(length=30.0, width=30.0, height=30.0, origin_mode=OriginMode.CENTER)
        self._csg_sphere = SphereModel(radius=18.0, origin_mode=OriginMode.CENTER)

        # Available primitive instances
        self.primitives: Dict[str, MeshObject] = {
            "Box": BoxModel(length=50.0, width=35.0, height=25.0, origin_mode=OriginMode.GROUND),
            "Sphere": SphereModel(radius=20.0, rings=18, sectors=24, origin_mode=OriginMode.GROUND),
            "Cylinder": CylinderModel(radius=18.0, height=40.0, segments=28, origin_mode=OriginMode.GROUND),
            "Capsule": CapsuleModel(radius=14.0, height=28.0, cap_rings=10, radial_segments=24, origin_mode=OriginMode.GROUND),
            "Cone": ConeModel(base_radius=22.0, top_radius=0.0, height=40.0, segments=28, origin_mode=OriginMode.GROUND),
            "Torus": TorusModel(major_radius=25.0, tube_radius=8.0, radial_segments=24, tubular_segments=16, origin_mode=OriginMode.GROUND),
            "Polyline": PolylineModel(
                points=[[-25.0, -15.0, 0.0], [0.0, 15.0, 8.0], [20.0, -15.0, 18.0], [30.0, 15.0, 26.0]],
                radius=3.5,
                closed=False,
                capped="round",
                mesh_mode="sdf",
                resolution=28,
                origin_mode=OriginMode.GROUND,
                color=(52, 168, 235, 255),
            ),
            "Text 3D": TextObject(
                text="CAD",
                font_size=24.0,
                depth=6.0,
                bevel_radius=0.0,
                origin_mode=OriginMode.GROUND,
                resolution=32,
                color=(245, 180, 50, 255)
            ),
            "SDF Gyroid": None,
            "SDF CSG Group": None,
        }
        primitive_choice = os.environ.get("TEST_PRIMITIVE", "Box")
        matched_type = "Box"
        for p in self.primitives:
            if primitive_choice.lower() == p.lower() or primitive_choice.lower() in p.lower():
                matched_type = p
                break
        self.current_type: str = matched_type
        self._on_change: Optional[Callable[[], None]] = None
        if self.primitives[self.current_type] is not None:
            self.model: MeshObject = self.primitives[self.current_type]
        else:
            self.construct_primitive_callback()

    def get_model(self) -> MeshObject:
        """Return the active 3D model."""
        return self.model

    def on_primitive_type_changed(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch active primitive type and toggle corresponding parameter UI controls."""
        if app_data is not None:
            self.current_type = app_data

        # Show active control group, hide others
        for ptype in self.PRIMITIVE_TYPES:
            tag_name = ptype.lower().replace(" ", "_")
            group_tag = f"group_params_{tag_name}"
            if dpg.does_item_exist(group_tag):
                dpg.configure_item(group_tag, show=(ptype == self.current_type))

        if dpg.does_item_exist("btn_construct"):
            dpg.configure_item("btn_construct", label=f"Construct {self.current_type}")

        self.construct_primitive_callback()

    def origin_mode_callback(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch between ground alignment (Z=0) and center origin (0,0,0)."""
        if app_data:
            self.origin_mode = OriginMode.from_value(app_data)
        self.construct_primitive_callback()

    def apply_current_transforms(self, model: MeshObject) -> None:
        """Apply slider values of position, rotation, and scale to the active model."""
        if dpg.does_item_exist("trans_pos_x"):
            px = float(dpg.get_value("trans_pos_x") or 0.0)
            py = float(dpg.get_value("trans_pos_y") or 0.0)
            pz = float(dpg.get_value("trans_pos_z") or 0.0)
            model.position = np.array([px, py, pz], dtype=np.float32)

        if dpg.does_item_exist("trans_rot_x"):
            rx = float(dpg.get_value("trans_rot_x") or 0.0)
            ry = float(dpg.get_value("trans_rot_y") or 0.0)
            rz = float(dpg.get_value("trans_rot_z") or 0.0)
            model.set_euler(rx, ry, rz, degrees=True)

        if dpg.does_item_exist("trans_scale_x"):
            sx = float(dpg.get_value("trans_scale_x") or 1.0)
            sy = float(dpg.get_value("trans_scale_y") or 1.0)
            sz = float(dpg.get_value("trans_scale_z") or 1.0)
            model.scale = np.array([sx, sy, sz], dtype=np.float32)

    def on_transform_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Handle real-time Position, Rotation, or Scale slider modifications."""
        if not hasattr(self, "model") or self.model is None:
            return

        # Uniform scale synchronization
        if sender == "trans_scale_x" and dpg.does_item_exist("chk_uniform_scale") and dpg.get_value("chk_uniform_scale"):
            val = float(dpg.get_value("trans_scale_x") or 1.0)
            if dpg.does_item_exist("trans_scale_y"):
                dpg.set_value("trans_scale_y", val)
            if dpg.does_item_exist("trans_scale_z"):
                dpg.set_value("trans_scale_z", val)

        self.apply_current_transforms(self.model)

        if self._on_change is not None:
            self._on_change()

    def reset_transform_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Reset transformation sliders and active model to identity."""
        for tag in ["trans_pos_x", "trans_pos_y", "trans_pos_z", "trans_rot_x", "trans_rot_y", "trans_rot_z"]:
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, 0.0)
        for tag in ["trans_scale_x", "trans_scale_y", "trans_scale_z"]:
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, 1.0)

        if hasattr(self, "model") and self.model is not None:
            self.model.reset_transform()

        if self._on_change is not None:
            self._on_change()

    def on_uniform_scale_toggle(self, sender: Optional[str] = None, app_data: Optional[bool] = None, user_data: Optional[Any] = None) -> None:
        """Sync Y and Z scale when uniform scale checkbox is checked."""
        if app_data and dpg.does_item_exist("trans_scale_x"):
            val = float(dpg.get_value("trans_scale_x") or 1.0)
            if dpg.does_item_exist("trans_scale_y"):
                dpg.set_value("trans_scale_y", val)
            if dpg.does_item_exist("trans_scale_z"):
                dpg.set_value("trans_scale_z", val)
            self.on_transform_changed()

    def construct_primitive_callback(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Construct/rebuild active primitive with current slider values."""
        if self.current_type in self.primitives and self.primitives[self.current_type] is not None:
            self.model = self.primitives[self.current_type]

        if self.current_type == "Box":
            lx = dpg.get_value("box_len") if dpg.does_item_exist("box_len") else 50.0
            wy = dpg.get_value("box_wid") if dpg.does_item_exist("box_wid") else 35.0
            hz = dpg.get_value("box_hgt") if dpg.does_item_exist("box_hgt") else 25.0
            self.model.update_parameters(length=lx, width=wy, height=hz, origin_mode=self.origin_mode)
        elif self.current_type == "Sphere":
            rad = dpg.get_value("sphere_rad") if dpg.does_item_exist("sphere_rad") else 20.0
            rings = int(dpg.get_value("sphere_rings") or 18) if dpg.does_item_exist("sphere_rings") else 18
            sectors = int(dpg.get_value("sphere_sectors") or 24) if dpg.does_item_exist("sphere_sectors") else 24
            self.model.update_parameters(radius=rad, rings=rings, sectors=sectors, origin_mode=self.origin_mode)
        elif self.current_type == "Cylinder":
            rad = dpg.get_value("cyl_rad") if dpg.does_item_exist("cyl_rad") else 18.0
            hgt = dpg.get_value("cyl_hgt") if dpg.does_item_exist("cyl_hgt") else 40.0
            segs = int(dpg.get_value("cyl_segs") or 28) if dpg.does_item_exist("cyl_segs") else 28
            self.model.update_parameters(radius=rad, height=hgt, segments=segs, origin_mode=self.origin_mode)
        elif self.current_type == "Capsule":
            rad = dpg.get_value("cap_rad") if dpg.does_item_exist("cap_rad") else 14.0
            hgt = dpg.get_value("cap_hgt") if dpg.does_item_exist("cap_hgt") else 28.0
            c_rings = int(dpg.get_value("cap_rings") or 10) if dpg.does_item_exist("cap_rings") else 10
            r_segs = int(dpg.get_value("cap_segs") or 24) if dpg.does_item_exist("cap_segs") else 24
            self.model.update_parameters(radius=rad, height=hgt, cap_rings=c_rings, radial_segments=r_segs, origin_mode=self.origin_mode)
        elif self.current_type == "Cone":
            r0 = dpg.get_value("cone_r0") if dpg.does_item_exist("cone_r0") else 22.0
            r1 = dpg.get_value("cone_r1") if dpg.does_item_exist("cone_r1") else 0.0
            hgt = dpg.get_value("cone_hgt") if dpg.does_item_exist("cone_hgt") else 40.0
            segs = int(dpg.get_value("cone_segs") or 28) if dpg.does_item_exist("cone_segs") else 28
            self.model.update_parameters(base_radius=r0, top_radius=r1, height=hgt, segments=segs, origin_mode=self.origin_mode)
        elif self.current_type == "Torus":
            R = dpg.get_value("torus_R") if dpg.does_item_exist("torus_R") else 25.0
            r = dpg.get_value("torus_r") if dpg.does_item_exist("torus_r") else 8.0
            nrad = int(dpg.get_value("torus_nrad") or 24) if dpg.does_item_exist("torus_nrad") else 24
            ntub = int(dpg.get_value("torus_ntub") or 16) if dpg.does_item_exist("torus_ntub") else 16
            self.model.update_parameters(major_radius=R, tube_radius=r, radial_segments=nrad, tubular_segments=ntub, origin_mode=self.origin_mode)
        elif self.current_type == "Polyline":
            rad = float(dpg.get_value("poly_rad") or 3.5) if dpg.does_item_exist("poly_rad") else 3.5
            closed = bool(dpg.get_value("poly_closed")) if dpg.does_item_exist("poly_closed") else False
            mode_str = dpg.get_value("poly_mode") if dpg.does_item_exist("poly_mode") else "SDF (Smooth Elbows)"
            mesh_mode = "sdf" if "sdf" in mode_str.lower() else "sweep"
            res = int(dpg.get_value("poly_res") or 28) if dpg.does_item_exist("poly_res") else 28
            self.model.update_parameters(radius=rad, closed=closed, mesh_mode=mesh_mode, resolution=res, origin_mode=self.origin_mode)
        elif self.current_type == "Text 3D":
            txt = dpg.get_value("text_str") if dpg.does_item_exist("text_str") else "CAD"
            txt = txt.replace("\\n", "\n")
            font_nm = dpg.get_value("text_font") if dpg.does_item_exist("text_font") else "Arial"
            fs = float(dpg.get_value("text_size") or 24.0) if dpg.does_item_exist("text_size") else 24.0
            depth = float(dpg.get_value("text_depth") or 6.0) if dpg.does_item_exist("text_depth") else 6.0
            bevel = float(dpg.get_value("text_bevel") or 0.0) if dpg.does_item_exist("text_bevel") else 0.0
            res = int(dpg.get_value("text_res") or 32) if dpg.does_item_exist("text_res") else 32
            self.model.update_parameters(text=txt, font_name=font_nm, font_size=fs, depth=depth, bevel_radius=bevel, origin_mode=self.origin_mode, resolution=res)
            if dpg.does_item_exist("text_grid_info") and hasattr(self.model, "effective_resolution"):
                nx, ny, nz = self.model.effective_resolution
                w = getattr(self.model, "width", 0.0)
                h = getattr(self.model, "height", 0.0)
                dpg.set_value("text_grid_info", f"Grid cells: {nx}x{ny}x{nz} ({w:.1f}x{h:.1f} mm)")
        elif self.current_type == "SDF Gyroid":
            scale = float(dpg.get_value("gyroid_scale") or 0.18) if dpg.does_item_exist("gyroid_scale") else 0.18
            thick = float(dpg.get_value("gyroid_thick") or 0.25) if dpg.does_item_exist("gyroid_thick") else 0.25
            rad = float(dpg.get_value("gyroid_rad") or 24.0) if dpg.does_item_exist("gyroid_rad") else 24.0
            res = int(dpg.get_value("gyroid_res") or 32) if dpg.does_item_exist("gyroid_res") else 32
            simplify = bool(dpg.get_value("gyroid_simplify")) if dpg.does_item_exist("gyroid_simplify") else True
            default_backend = "PyVista" if is_remesh_installed() else "Custom"
            backend_str = dpg.get_value("gyroid_simplify_backend") if dpg.does_item_exist("gyroid_simplify_backend") else default_backend
            method_str = dpg.get_value("gyroid_simplify_method") if dpg.does_item_exist("gyroid_simplify_method") else "Decimate Pro"

            simplifier = MeshSimplifier(
                backend=SimplifierBackend.from_value(backend_str),
                method=DecimateMethod.from_value(method_str)
            ) if simplify else None

            bbox = ((-rad, -rad, -rad), (rad, rad, rad))
            self.model = SDFModel(
                sdf_func=make_gyroid_sdf(scale=scale, thickness=thick, radius=rad),
                bounding_box=bbox,
                resolution=res,
                name="SDF_Gyroid",
                color=(120, 220, 180, 255),
                simplify=simplify,
                simplifier=simplifier,
                origin_mode=self.origin_mode
            )
            self.primitives["SDF Gyroid"] = self.model
        elif self.current_type == "SDF CSG Group":
            op_name = dpg.get_value("csg_op_combo") if dpg.does_item_exist("csg_op_combo") else "Smooth Union (Blend)"
            box_sz = float(dpg.get_value("csg_box_size") or 30.0) if dpg.does_item_exist("csg_box_size") else 30.0
            sph_rad = float(dpg.get_value("csg_sph_rad") or 18.0) if dpg.does_item_exist("csg_sph_rad") else 18.0
            k_val = float(dpg.get_value("csg_k_val") or 6.0) if dpg.does_item_exist("csg_k_val") else 6.0
            res = int(dpg.get_value("csg_res") or 32) if dpg.does_item_exist("csg_res") else 32
            simplify = bool(dpg.get_value("csg_simplify")) if dpg.does_item_exist("csg_simplify") else True
            default_backend = "PyVista" if is_remesh_installed() else "Custom"
            backend_str = dpg.get_value("csg_simplify_backend") if dpg.does_item_exist("csg_simplify_backend") else default_backend
            method_str = dpg.get_value("csg_simplify_method") if dpg.does_item_exist("csg_simplify_method") else "Decimate Pro"

            simplifier = MeshSimplifier(
                backend=SimplifierBackend.from_value(backend_str),
                method=DecimateMethod.from_value(method_str)
            ) if simplify else None

            # Update child primitives
            self._csg_box.update_parameters(length=box_sz, width=box_sz, height=box_sz, origin_mode=OriginMode.CENTER)
            self._csg_sphere.update_parameters(radius=sph_rad, origin_mode=OriginMode.CENTER)

            # Map operation name to functor
            if "Smooth Union" in op_name:
                functor = SDFOps.smooth_union(k=k_val)
            elif "Difference" in op_name:
                functor = SDFOps.DIFFERENCE
            elif "Intersection" in op_name:
                functor = SDFOps.INTERSECTION
            elif "Chamfer" in op_name:
                functor = SDFOps.chamfer_union(r=k_val)
            else:
                functor = SDFOps.UNION

            csg_group = SDFGroup(
                name="SDF_CSG_Group",
                objects=[self._csg_box, self._csg_sphere],
                op=functor,
                resolution=res,
                simplify=simplify,
                simplifier=simplifier,
                color=(230, 140, 200, 255),
                origin_mode=self.origin_mode
            )
            csg_group.construct_mesh(resolution=res, simplify=simplify, simplifier=simplifier)
            self.model = csg_group
            self.primitives["SDF CSG Group"] = self.model

        # Re-apply active spatial transformations (Position, Rotation, Scale)
        self.apply_current_transforms(self.model)

        self.status_message = f"Constructed {self.current_type} ({self.model.face_count} faces)"

        # Notify viewer of model update
        if self._on_change is not None:
            self._on_change()

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """Construct DearPyGui widgets inside parent_tag."""
        if dpg is None:
            return
        self._on_change = on_change_callback

        with dpg.group(parent=parent_tag):
            dpg.add_text("Shape Type:", color=(220, 220, 220, 255))
            dpg.add_combo(
                items=self.PRIMITIVE_TYPES,
                default_value=self.current_type,
                callback=self.on_primitive_type_changed,
                width=-1
            )
            dpg.add_spacer(height=3)

            dpg.add_button(
                tag="btn_construct",
                label=f"Construct {self.current_type}",
                width=-1,
                height=30,
                callback=self.construct_primitive_callback
            )
            dpg.add_spacer(height=5)

            # 2. Parametric Sliders Container
            dpg.add_text("Shape Dimensions & SDF Controls:", color=(220, 220, 220, 255))

            # --- Box Parameters ---
            with dpg.group(tag="group_params_box", show=(self.current_type == "Box")):
                dpg.add_slider_float(
                    label="Length X", tag="box_len", default_value=50.0,
                    min_value=1.0, max_value=200.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Width Y", tag="box_wid", default_value=35.0,
                    min_value=1.0, max_value=200.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Height Z", tag="box_hgt", default_value=25.0,
                    min_value=1.0, max_value=200.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )

            # --- Sphere Parameters ---
            with dpg.group(tag="group_params_sphere", show=(self.current_type == "Sphere")):
                dpg.add_slider_float(
                    label="Radius", tag="sphere_rad", default_value=20.0,
                    min_value=1.0, max_value=100.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Rings (Lat)", tag="sphere_rings", default_value=18,
                    min_value=6, max_value=48,
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Sectors (Lon)", tag="sphere_sectors", default_value=24,
                    min_value=6, max_value=64,
                    callback=self.construct_primitive_callback
                )

            # --- Cylinder Parameters ---
            with dpg.group(tag="group_params_cylinder", show=(self.current_type == "Cylinder")):
                dpg.add_slider_float(
                    label="Radius", tag="cyl_rad", default_value=18.0,
                    min_value=1.0, max_value=100.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Height", tag="cyl_hgt", default_value=40.0,
                    min_value=1.0, max_value=200.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Segments", tag="cyl_segs", default_value=28,
                    min_value=3, max_value=64,
                    callback=self.construct_primitive_callback
                )

            # --- Capsule Parameters ---
            with dpg.group(tag="group_params_capsule", show=(self.current_type == "Capsule")):
                dpg.add_slider_float(
                    label="Radius", tag="cap_rad", default_value=14.0,
                    min_value=1.0, max_value=80.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Body Height", tag="cap_hgt", default_value=28.0,
                    min_value=0.0, max_value=150.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Cap Rings", tag="cap_rings", default_value=10,
                    min_value=4, max_value=24,
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Radial Segs", tag="cap_segs", default_value=24,
                    min_value=6, max_value=48,
                    callback=self.construct_primitive_callback
                )

            # --- Cone Parameters ---
            with dpg.group(tag="group_params_cone", show=(self.current_type == "Cone")):
                dpg.add_slider_float(
                    label="Base Radius", tag="cone_r0", default_value=22.0,
                    min_value=1.0, max_value=100.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Top Radius", tag="cone_r1", default_value=0.0,
                    min_value=0.0, max_value=100.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Height", tag="cone_hgt", default_value=40.0,
                    min_value=1.0, max_value=200.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Segments", tag="cone_segs", default_value=28,
                    min_value=3, max_value=64,
                    callback=self.construct_primitive_callback
                )

            # --- Torus Parameters ---
            with dpg.group(tag="group_params_torus", show=(self.current_type == "Torus")):
                dpg.add_slider_float(
                    label="Major Ring R", tag="torus_R", default_value=25.0,
                    min_value=5.0, max_value=100.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Tube Radius r", tag="torus_r", default_value=8.0,
                    min_value=0.5, max_value=40.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Radial Segs", tag="torus_nrad", default_value=24,
                    min_value=6, max_value=48,
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Tube Segs", tag="torus_ntub", default_value=16,
                    min_value=4, max_value=32,
                    callback=self.construct_primitive_callback
                )

            # --- Polyline Parameters ---
            with dpg.group(tag="group_params_polyline", show=(self.current_type == "Polyline")):
                dpg.add_slider_float(
                    label="Tube Radius", tag="poly_rad", default_value=3.5,
                    min_value=0.5, max_value=20.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_checkbox(
                    label="Closed Loop", tag="poly_closed", default_value=False,
                    callback=self.construct_primitive_callback
                )
                dpg.add_combo(
                    label="Meshing Mode",
                    items=["SDF (Smooth Elbows)", "Sweep (Tubular)"],
                    default_value="SDF (Smooth Elbows)",
                    tag="poly_mode",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="SDF Grid Res", tag="poly_res", default_value=28,
                    min_value=16, max_value=64,
                    callback=self.construct_primitive_callback
                )

            # --- Text 3D Parameters ---
            with dpg.group(tag="group_params_text_3d", show=(self.current_type == "Text 3D")):
                dpg.add_input_text(
                    label="Text String", tag="text_str", default_value="CAD",
                    callback=self.construct_primitive_callback
                )
                dpg.add_text("Tip: Use \\n for multi-line text", color=(150, 150, 150))
                dpg.add_combo(
                    items=self.available_fonts,
                    default_value=self.available_fonts[0] if self.available_fonts else "Arial",
                    tag="text_font",
                    label="Font Family",
                    callback=self.construct_primitive_callback,
                    width=-1
                )
                dpg.add_slider_float(
                    label="Font Size", tag="text_size", default_value=24.0,
                    min_value=5.0, max_value=80.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Extrude Depth", tag="text_depth", default_value=6.0,
                    min_value=1.0, max_value=40.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Bevel Radius", tag="text_bevel", default_value=0.0,
                    min_value=0.0, max_value=3.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="Res / Line Height", tag="text_res", default_value=32,
                    min_value=16, max_value=64, format="%d cells/line",
                    callback=self.construct_primitive_callback
                )
                init_info = ""
                if isinstance(self.model, TextObject) and hasattr(self.model, "effective_resolution"):
                    nx, ny, nz = self.model.effective_resolution
                    w, h = getattr(self.model, "width", 0.0), getattr(self.model, "height", 0.0)
                    init_info = f"Grid cells: {nx}x{ny}x{nz} ({w:.1f}x{h:.1f} mm)"
                dpg.add_text(init_info, tag="text_grid_info", color=(52, 168, 235))

            # --- SDF Gyroid Parameters ---
            with dpg.group(tag="group_params_sdf_gyroid", show=(self.current_type == "SDF Gyroid")):
                dpg.add_slider_float(
                    label="Scale (Period)", tag="gyroid_scale", default_value=0.18,
                    min_value=0.05, max_value=0.40, format="%.3f",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Shell Thickness", tag="gyroid_thick", default_value=0.25,
                    min_value=0.05, max_value=0.80, format="%.2f",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Boundary Radius", tag="gyroid_rad", default_value=24.0,
                    min_value=10.0, max_value=60.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="SDF Grid Res", tag="gyroid_res", default_value=32,
                    min_value=16, max_value=48,
                    callback=self.construct_primitive_callback
                )
                dpg.add_checkbox(
                    label="Simplify Mesh", tag="gyroid_simplify", default_value=True,
                    callback=self.construct_primitive_callback
                )
                dpg.add_combo(
                    items=self.SIMPLIFY_BACKENDS,
                    default_value=self.SIMPLIFY_BACKENDS[0],
                    tag="gyroid_simplify_backend",
                    label="Simplify Backend",
                    callback=self.construct_primitive_callback,
                    width=-1
                )
                dpg.add_combo(
                    items=self.SIMPLIFY_METHODS,
                    default_value=self.SIMPLIFY_METHODS[0],
                    tag="gyroid_simplify_method",
                    label="Simplify Algorithm",
                    callback=self.construct_primitive_callback,
                    width=-1
                )

            # --- SDF CSG Group Parameters ---
            with dpg.group(tag="group_params_sdf_csg_group", show=(self.current_type == "SDF CSG Group")):
                dpg.add_text("CSG Boolean / Blend Operator:", color=(200, 220, 255, 255))
                dpg.add_combo(
                    items=self.CSG_OPERATIONS,
                    default_value="Smooth Union (Blend)",
                    tag="csg_op_combo",
                    callback=self.construct_primitive_callback,
                    width=-1
                )
                dpg.add_slider_float(
                    label="Box Size", tag="csg_box_size", default_value=30.0,
                    min_value=10.0, max_value=60.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Sphere Radius", tag="csg_sph_rad", default_value=18.0,
                    min_value=10.0, max_value=50.0, format="%.1f mm",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_float(
                    label="Smoothness / Chamfer (k/r)", tag="csg_k_val", default_value=6.0,
                    min_value=0.5, max_value=20.0, format="%.1f",
                    callback=self.construct_primitive_callback
                )
                dpg.add_slider_int(
                    label="SDF Grid Res", tag="csg_res", default_value=32,
                    min_value=16, max_value=48,
                    callback=self.construct_primitive_callback
                )
                dpg.add_checkbox(
                    label="Simplify Mesh", tag="csg_simplify", default_value=True,
                    callback=self.construct_primitive_callback
                )
                dpg.add_combo(
                    items=self.SIMPLIFY_BACKENDS,
                    default_value=self.SIMPLIFY_BACKENDS[0],
                    tag="csg_simplify_backend",
                    label="Simplify Backend",
                    callback=self.construct_primitive_callback,
                    width=-1
                )
                dpg.add_combo(
                    items=self.SIMPLIFY_METHODS,
                    default_value=self.SIMPLIFY_METHODS[0],
                    tag="csg_simplify_method",
                    label="Simplify Algorithm",
                    callback=self.construct_primitive_callback,
                    width=-1
                )

            dpg.add_radio_button(
                items=["Ground Base (Z=0)", "Center Origin (0,0,0)"],
                default_value="Ground Base (Z=0)",
                callback=self.origin_mode_callback,
                horizontal=True
            )

            # 3. Object Transform Controls (Position, Rotation, Scale)
            dpg.add_separator()
            dpg.add_text("Spatial Transformations (3D Controls):", color=(100, 220, 255, 255))

            with dpg.collapsing_header(label="Position / Translation", default_open=True):
                dpg.add_slider_float(
                    label="Pos X", tag="trans_pos_x", default_value=0.0,
                    min_value=-100.0, max_value=100.0, format="%.1f mm",
                    callback=self.on_transform_changed
                )
                dpg.add_slider_float(
                    label="Pos Y", tag="trans_pos_y", default_value=0.0,
                    min_value=-100.0, max_value=100.0, format="%.1f mm",
                    callback=self.on_transform_changed
                )
                dpg.add_slider_float(
                    label="Pos Z", tag="trans_pos_z", default_value=0.0,
                    min_value=-100.0, max_value=100.0, format="%.1f mm",
                    callback=self.on_transform_changed
                )

            with dpg.collapsing_header(label="Rotation (Euler / Quaternion)", default_open=True):
                dpg.add_slider_float(
                    label="Rot X (Roll)", tag="trans_rot_x", default_value=0.0,
                    min_value=-180.0, max_value=180.0, format="%.1f deg",
                    callback=self.on_transform_changed
                )
                dpg.add_slider_float(
                    label="Rot Y (Pitch)", tag="trans_rot_y", default_value=0.0,
                    min_value=-180.0, max_value=180.0, format="%.1f deg",
                    callback=self.on_transform_changed
                )
                dpg.add_slider_float(
                    label="Rot Z (Yaw)", tag="trans_rot_z", default_value=0.0,
                    min_value=-180.0, max_value=180.0, format="%.1f deg",
                    callback=self.on_transform_changed
                )

            with dpg.collapsing_header(label="Scale (Dimensions)", default_open=True):
                dpg.add_checkbox(
                    label="Uniform Scale", tag="chk_uniform_scale", default_value=True,
                    callback=self.on_uniform_scale_toggle
                )
                dpg.add_slider_float(
                    label="Scale X", tag="trans_scale_x", default_value=1.0,
                    min_value=0.1, max_value=5.0, format="%.2fx",
                    callback=self.on_transform_changed
                )
                dpg.add_slider_float(
                    label="Scale Y", tag="trans_scale_y", default_value=1.0,
                    min_value=0.1, max_value=5.0, format="%.2fx",
                    callback=self.on_transform_changed
                )
                dpg.add_slider_float(
                    label="Scale Z", tag="trans_scale_z", default_value=1.0,
                    min_value=0.1, max_value=5.0, format="%.2fx",
                    callback=self.on_transform_changed
                )

            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Reset Transform (Pos/Rot/Scale)",
                    width=-1,
                    height=28,
                    callback=self.reset_transform_callback
                )

        # Initial construct
        self.construct_primitive_callback()


# Export standard Scene class and factory
Scene = TestScene

def create_scene() -> BaseScene:
    return TestScene()

__all__ = ["TestScene", "Scene", "create_scene", "make_gyroid_sdf"]
