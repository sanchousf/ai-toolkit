"""
3D Primitives & SDF Test Scene Module.
Manages parametric primitives (Box, Sphere, Cylinder, Capsule, Cone, Torus, Text 3D),
procedural SDF Gyroid, and composite SDFGroup (Boolean CSG & Blending) with interactive SceneUI controls
including 3D Position, 3D Rotation (Euler / Quaternion), and 3D Scale.
"""

from __future__ import annotations
import os
import sys
import math
from pathlib import Path
from typing import Optional, Dict, Any, Callable, List, Tuple
import numpy as np

from cad.scene import BaseScene, SceneUI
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
        self.origin_label: str = "Ground Base (Z=0)"

        # Primitive parameter state
        self.box_len: float = 50.0
        self.box_wid: float = 35.0
        self.box_hgt: float = 25.0

        self.sphere_rad: float = 20.0
        self.sphere_rings: int = 18
        self.sphere_sectors: int = 24

        self.cyl_rad: float = 18.0
        self.cyl_hgt: float = 40.0
        self.cyl_segs: int = 28

        self.cap_rad: float = 14.0
        self.cap_hgt: float = 28.0
        self.cap_rings: int = 10
        self.cap_segs: int = 24

        self.cone_r0: float = 22.0
        self.cone_r1: float = 0.0
        self.cone_hgt: float = 40.0
        self.cone_segs: int = 28

        self.torus_R: float = 25.0
        self.torus_r: float = 8.0
        self.torus_nrad: int = 24
        self.torus_ntub: int = 16

        self.poly_rad: float = 3.5
        self.poly_closed: bool = False
        self.poly_mode: str = "SDF (Smooth Elbows)"
        self.poly_res: int = 28

        self.text_str: str = "CAD"
        self.text_font: str = self.available_fonts[0] if self.available_fonts else "Arial"
        self.text_size: float = 24.0
        self.text_depth: float = 6.0
        self.text_bevel: float = 0.0
        self.text_res: int = 32

        self.gyroid_scale: float = 0.18
        self.gyroid_thick: float = 0.25
        self.gyroid_rad: float = 24.0
        self.gyroid_res: int = 32
        self.gyroid_simplify: bool = True
        self.gyroid_simplify_backend: str = self.SIMPLIFY_BACKENDS[0]
        self.gyroid_simplify_method: str = self.SIMPLIFY_METHODS[0]

        self.csg_op_combo: str = "Smooth Union (Blend)"
        self.csg_box_size: float = 30.0
        self.csg_sph_rad: float = 18.0
        self.csg_k_val: float = 6.0
        self.csg_res: int = 32
        self.csg_simplify: bool = True
        self.csg_simplify_backend: str = self.SIMPLIFY_BACKENDS[0]
        self.csg_simplify_method: str = self.SIMPLIFY_METHODS[0]

        # Transform state
        self.trans_pos_x: float = 0.0
        self.trans_pos_y: float = 0.0
        self.trans_pos_z: float = 0.0
        self.trans_rot_x: float = 0.0
        self.trans_rot_y: float = 0.0
        self.trans_rot_z: float = 0.0
        self.uniform_scale: bool = True
        self.trans_scale_x: float = 1.0
        self.trans_scale_y: float = 1.0
        self.trans_scale_z: float = 1.0

        if self.primitives[self.current_type] is not None:
            self.model: MeshObject = self.primitives[self.current_type]
        else:
            self.construct_model()

    def get_model(self) -> MeshObject:
        """Return the active 3D model."""
        return self.model

    def apply_current_transforms(self, model: MeshObject) -> None:
        """Apply position, rotation, and scale attributes to the active model."""
        model.position = np.array([self.trans_pos_x, self.trans_pos_y, self.trans_pos_z], dtype=np.float32)
        model.set_euler(self.trans_rot_x, self.trans_rot_y, self.trans_rot_z, degrees=True)
        if self.uniform_scale:
            s = float(self.trans_scale_x)
            self.trans_scale_y = s
            self.trans_scale_z = s
        model.scale = np.array([self.trans_scale_x, self.trans_scale_y, self.trans_scale_z], dtype=np.float32)

    def reset_transforms(self) -> MeshObject:
        """Reset transformation attributes and active model to identity."""
        self.trans_pos_x = self.trans_pos_y = self.trans_pos_z = 0.0
        self.trans_rot_x = self.trans_rot_y = self.trans_rot_z = 0.0
        self.trans_scale_x = self.trans_scale_y = self.trans_scale_z = 1.0
        if hasattr(self, "model") and self.model is not None:
            self.model.reset_transform()
        return self.model

    def construct_model(self) -> MeshObject:
        """Construct/rebuild active primitive with current parameter attributes."""
        self.origin_mode = OriginMode.from_value(self.origin_label)

        if self.current_type in self.primitives and self.primitives[self.current_type] is not None:
            self.model = self.primitives[self.current_type]

        if self.current_type == "Box":
            self.model.update_parameters(length=self.box_len, width=self.box_wid, height=self.box_hgt, origin_mode=self.origin_mode)
        elif self.current_type == "Sphere":
            self.model.update_parameters(radius=self.sphere_rad, rings=int(self.sphere_rings), sectors=int(self.sphere_sectors), origin_mode=self.origin_mode)
        elif self.current_type == "Cylinder":
            self.model.update_parameters(radius=self.cyl_rad, height=self.cyl_hgt, segments=int(self.cyl_segs), origin_mode=self.origin_mode)
        elif self.current_type == "Capsule":
            self.model.update_parameters(radius=self.cap_rad, height=self.cap_hgt, cap_rings=int(self.cap_rings), radial_segments=int(self.cap_segs), origin_mode=self.origin_mode)
        elif self.current_type == "Cone":
            self.model.update_parameters(base_radius=self.cone_r0, top_radius=self.cone_r1, height=self.cone_hgt, segments=int(self.cone_segs), origin_mode=self.origin_mode)
        elif self.current_type == "Torus":
            self.model.update_parameters(major_radius=self.torus_R, tube_radius=self.torus_r, radial_segments=int(self.torus_nrad), tubular_segments=int(self.torus_ntub), origin_mode=self.origin_mode)
        elif self.current_type == "Polyline":
            mesh_mode = "sdf" if "sdf" in str(self.poly_mode).lower() else "sweep"
            self.model.update_parameters(radius=float(self.poly_rad), closed=bool(self.poly_closed), mesh_mode=mesh_mode, resolution=int(self.poly_res), origin_mode=self.origin_mode)
        elif self.current_type == "Text 3D":
            txt = str(self.text_str).replace("\\n", "\n")
            self.model.update_parameters(
                text=txt,
                font_name=str(self.text_font),
                font_size=float(self.text_size),
                depth=float(self.text_depth),
                bevel_radius=float(self.text_bevel),
                origin_mode=self.origin_mode,
                resolution=int(self.text_res),
            )
        elif self.current_type == "SDF Gyroid":
            simplifier = MeshSimplifier(
                backend=SimplifierBackend.from_value(self.gyroid_simplify_backend),
                method=DecimateMethod.from_value(self.gyroid_simplify_method),
            ) if self.gyroid_simplify else None
            rad = float(self.gyroid_rad)
            bbox = ((-rad, -rad, -rad), (rad, rad, rad))
            self.model = SDFModel(
                sdf_func=make_gyroid_sdf(scale=float(self.gyroid_scale), thickness=float(self.gyroid_thick), radius=rad),
                bounding_box=bbox,
                resolution=int(self.gyroid_res),
                name="SDF_Gyroid",
                color=(120, 220, 180, 255),
                simplify=bool(self.gyroid_simplify),
                simplifier=simplifier,
                origin_mode=self.origin_mode,
            )
            self.primitives["SDF Gyroid"] = self.model
        elif self.current_type == "SDF CSG Group":
            simplifier = MeshSimplifier(
                backend=SimplifierBackend.from_value(self.csg_simplify_backend),
                method=DecimateMethod.from_value(self.csg_simplify_method),
            ) if self.csg_simplify else None

            box_sz = float(self.csg_box_size)
            self._csg_box.update_parameters(length=box_sz, width=box_sz, height=box_sz, origin_mode=OriginMode.CENTER)
            self._csg_sphere.update_parameters(radius=float(self.csg_sph_rad), origin_mode=OriginMode.CENTER)

            op_name = str(self.csg_op_combo)
            k_val = float(self.csg_k_val)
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

            res = int(self.csg_res)
            csg_group = SDFGroup(
                name="SDF_CSG_Group",
                objects=[self._csg_box, self._csg_sphere],
                op=functor,
                resolution=res,
                simplify=bool(self.csg_simplify),
                simplifier=simplifier,
                color=(230, 140, 200, 255),
                origin_mode=self.origin_mode,
            )
            csg_group.construct_mesh(resolution=res, simplify=bool(self.csg_simplify), simplifier=simplifier)
            self.model = csg_group
            self.primitives["SDF CSG Group"] = self.model

        self.apply_current_transforms(self.model)
        self.status_message = f"Constructed {self.current_type} ({self.model.face_count} faces)"
        return self.model

    def setup_ui(self, ui: SceneUI) -> None:
        """Declare SceneUI widgets for all primitives, SDFs, and transforms."""
        ui.combo("current_type", items=self.PRIMITIVE_TYPES, label="Shape Type")
        ui.combo("origin_label", items=["Ground Base (Z=0)", "Center Origin (0,0,0)"], label="Origin")
        ui.button("construct", label="Construct Shape", action=self.construct_model)
        ui.separator()

        with ui.section("Box", default_open=(self.current_type == "Box")):
            ui.slider_float("box_len", label="Length X", min=1.0, max=200.0, format="%.1f mm")
            ui.slider_float("box_wid", label="Width Y", min=1.0, max=200.0, format="%.1f mm")
            ui.slider_float("box_hgt", label="Height Z", min=1.0, max=200.0, format="%.1f mm")

        with ui.section("Sphere", default_open=(self.current_type == "Sphere")):
            ui.slider_float("sphere_rad", label="Radius", min=1.0, max=100.0, format="%.1f mm")
            ui.slider_int("sphere_rings", label="Rings (Lat)", min=6, max=48)
            ui.slider_int("sphere_sectors", label="Sectors (Lon)", min=6, max=64)

        with ui.section("Cylinder", default_open=(self.current_type == "Cylinder")):
            ui.slider_float("cyl_rad", label="Radius", min=1.0, max=100.0, format="%.1f mm")
            ui.slider_float("cyl_hgt", label="Height", min=1.0, max=200.0, format="%.1f mm")
            ui.slider_int("cyl_segs", label="Segments", min=3, max=64)

        with ui.section("Capsule", default_open=(self.current_type == "Capsule")):
            ui.slider_float("cap_rad", label="Radius", min=1.0, max=80.0, format="%.1f mm")
            ui.slider_float("cap_hgt", label="Body Height", min=0.0, max=150.0, format="%.1f mm")
            ui.slider_int("cap_rings", label="Cap Rings", min=4, max=24)
            ui.slider_int("cap_segs", label="Radial Segs", min=6, max=48)

        with ui.section("Cone", default_open=(self.current_type == "Cone")):
            ui.slider_float("cone_r0", label="Base Radius", min=1.0, max=100.0, format="%.1f mm")
            ui.slider_float("cone_r1", label="Top Radius", min=0.0, max=100.0, format="%.1f mm")
            ui.slider_float("cone_hgt", label="Height", min=1.0, max=200.0, format="%.1f mm")
            ui.slider_int("cone_segs", label="Segments", min=3, max=64)

        with ui.section("Torus", default_open=(self.current_type == "Torus")):
            ui.slider_float("torus_R", label="Major Ring R", min=5.0, max=100.0, format="%.1f mm")
            ui.slider_float("torus_r", label="Tube Radius r", min=0.5, max=40.0, format="%.1f mm")
            ui.slider_int("torus_nrad", label="Radial Segs", min=6, max=48)
            ui.slider_int("torus_ntub", label="Tube Segs", min=4, max=32)

        with ui.section("Polyline", default_open=(self.current_type == "Polyline")):
            ui.slider_float("poly_rad", label="Tube Radius", min=0.5, max=20.0, format="%.1f mm")
            ui.checkbox("poly_closed", label="Closed Loop")
            ui.combo("poly_mode", items=["SDF (Smooth Elbows)", "Sweep (Tubular)"], label="Meshing Mode")
            ui.slider_int("poly_res", label="SDF Grid Res", min=16, max=64)

        with ui.section("Text 3D", default_open=(self.current_type == "Text 3D")):
            ui.input_text("text_str", label="Text String", rebuild=True)
            ui.combo("text_font", items=self.available_fonts or ["Arial"], label="Font Family")
            ui.slider_float("text_size", label="Font Size", min=5.0, max=80.0, format="%.1f mm")
            ui.slider_float("text_depth", label="Extrude Depth", min=1.0, max=40.0, format="%.1f mm")
            ui.slider_float("text_bevel", label="Bevel Radius", min=0.0, max=3.0, format="%.1f mm")
            ui.slider_int("text_res", label="Res / Line Height", min=16, max=64)

        with ui.section("SDF Gyroid", default_open=(self.current_type == "SDF Gyroid")):
            ui.slider_float("gyroid_scale", label="Scale (Period)", min=0.05, max=0.40, format="%.3f")
            ui.slider_float("gyroid_thick", label="Shell Thickness", min=0.05, max=0.80, format="%.2f")
            ui.slider_float("gyroid_rad", label="Boundary Radius", min=10.0, max=60.0, format="%.1f mm")
            ui.slider_int("gyroid_res", label="SDF Grid Res", min=16, max=48)
            ui.checkbox("gyroid_simplify", label="Simplify Mesh")
            ui.combo("gyroid_simplify_backend", items=self.SIMPLIFY_BACKENDS, label="Simplify Backend")
            ui.combo("gyroid_simplify_method", items=self.SIMPLIFY_METHODS, label="Simplify Algorithm")

        with ui.section("SDF CSG Group", default_open=(self.current_type == "SDF CSG Group")):
            ui.combo("csg_op_combo", items=self.CSG_OPERATIONS, label="CSG Operator")
            ui.slider_float("csg_box_size", label="Box Size", min=10.0, max=60.0, format="%.1f mm")
            ui.slider_float("csg_sph_rad", label="Sphere Radius", min=10.0, max=50.0, format="%.1f mm")
            ui.slider_float("csg_k_val", label="Smoothness / Chamfer", min=0.5, max=20.0, format="%.1f")
            ui.slider_int("csg_res", label="SDF Grid Res", min=16, max=48)
            ui.checkbox("csg_simplify", label="Simplify Mesh")
            ui.combo("csg_simplify_backend", items=self.SIMPLIFY_BACKENDS, label="Simplify Backend")
            ui.combo("csg_simplify_method", items=self.SIMPLIFY_METHODS, label="Simplify Algorithm")

        ui.separator()
        with ui.section("Spatial Transformations (TRS)", default_open=False):
            ui.slider_float("trans_pos_x", label="Pos X", min=-100.0, max=100.0, format="%.1f mm")
            ui.slider_float("trans_pos_y", label="Pos Y", min=-100.0, max=100.0, format="%.1f mm")
            ui.slider_float("trans_pos_z", label="Pos Z", min=-100.0, max=100.0, format="%.1f mm")
            ui.slider_float("trans_rot_x", label="Rot X (Roll)", min=-180.0, max=180.0, format="%.1f deg")
            ui.slider_float("trans_rot_y", label="Rot Y (Pitch)", min=-180.0, max=180.0, format="%.1f deg")
            ui.slider_float("trans_rot_z", label="Rot Z (Yaw)", min=-180.0, max=180.0, format="%.1f deg")
            ui.checkbox("uniform_scale", label="Uniform Scale")
            ui.slider_float("trans_scale_x", label="Scale X", min=0.1, max=5.0, format="%.2fx")
            ui.slider_float("trans_scale_y", label="Scale Y", min=0.1, max=5.0, format="%.2fx")
            ui.slider_float("trans_scale_z", label="Scale Z", min=0.1, max=5.0, format="%.2fx")
            ui.button("reset_transform", label="Reset Transform", action=self.reset_transforms)


# Export standard Scene class and factory
Scene = TestScene

def create_scene() -> BaseScene:
    return TestScene()

__all__ = ["TestScene", "Scene", "create_scene", "make_gyroid_sdf"]
