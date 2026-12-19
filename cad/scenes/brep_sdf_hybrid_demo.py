"""
B-rep <-> SDF Hybrid Interoperability Demonstration Scene.
Showcases:
1. Converting an exact BRepObject into an SDFModel (brep.to_sdf) and smoothly blending
   it with an organic SDF sphere via SmoothUnionOp.
2. Converting an organic SDFModel back into a faceted BRepObject via sdf_model.to_brep().
"""

from __future__ import annotations
from typing import Optional
import numpy as np

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

from cad.scene import (
    BaseScene,
    ObjectGroup,
    OriginMode,
    BoxModel,
    CylinderModel,
    MeshObject,
)
from cad.core.geometry.enums import EvaluationPath
from cad.core.brep import HAS_OCP
from cad.core.sdf import SDFModel, SDFGroup, SmoothUnionOp, DifferenceOp


class BRepSDFHybridDemoScene(BaseScene):
    """
    Interactive demonstration of B-rep to SDF smooth blending and SDF to B-rep conversion.
    """

    __test__: bool = False
    name: str = "B-rep <-> SDF Hybrid"

    def __init__(self):
        super().__init__()
        self.smooth_k: float = 4.0
        self.sdf_resolution: int = 28
        self.construct_model()

    def get_model(self) -> Optional[MeshObject]:
        if self.model is None:
            self.construct_model()
        return self.model

    def construct_model(self) -> None:
        res = max(12, int(self.sdf_resolution))

        # 1. Left: Pure B-rep machined cross-block (kept as SDFGroup so children appear in scene tree)
        self.report_progress(0.05, "Building B-rep source solid...")
        if HAS_OCP:
            box_b = BoxModel(22.0, 22.0, 14.0, origin_mode=OriginMode.CENTER, name="Base_Box_BRep", color=(70, 150, 235, 255)).to_brep()
            cyl_b = CylinderModel(6.0, 20.0, origin_mode=OriginMode.CENTER).to_brep()
            cyl_b.name = "Bore_Cylinder_BRep"
            brep_group = SDFGroup(
                name="Source_BRep_Part",
                objects=[box_b, cyl_b],
                op=DifferenceOp(),
                path=EvaluationPath.BREP,
                resolution=res,
                color=(70, 150, 235, 255),
            )
            brep_part = brep_group.to_brep()
        else:
            brep_group = BoxModel(22.0, 22.0, 14.0, origin_mode=OriginMode.CENTER, name="Fallback_Box")
            brep_part = brep_group

        brep_group.translate(-42.0, 0.0, 7.0)

        # 2. Center: B-rep converted to SDF + SmoothUnionOp with an organic sphere SDF
        self.report_progress(0.25, "Converting B-rep to SDF...")
        if HAS_OCP:
            brep_sdf = brep_part.to_sdf(resolution=res, precise=False, name="BRep_As_SDF")
        else:
            brep_sdf = brep_part

        self.report_progress(0.45, "Evaluating organic sphere SDF...")
        orb_sdf = SDFModel(
            sdf_func=lambda p: np.linalg.norm(p - np.array([0.0, 0.0, 8.0], dtype=np.float32), axis=-1) - 8.5,
            bounding_box=((-12.0, -12.0, -4.0), (12.0, 12.0, 20.0)),
            resolution=res,
            name="Organic_Orb_SDF",
        )
        self.report_progress(0.65, "Meshing B-rep + SDF smooth blend...")
        hybrid_blend = SDFGroup(
            name="BRep_SDF_SmoothUnion",
            objects=[brep_sdf, orb_sdf],
            op=SmoothUnionOp(k=float(self.smooth_k)),
            resolution=res,
            color=(175, 110, 235, 255),
        )
        hybrid_blend.construct_mesh(resolution=res)
        hybrid_blend.translate(0.0, 0.0, 7.0)

        # 3. Right: Organic SDF converted back to faceted BRepObject
        if HAS_OCP:
            self.report_progress(0.85, "Converting blended SDF back to B-rep...")
            sdf_to_brep_obj = hybrid_blend.to_brep()
            sdf_to_brep_obj.name = "SDF_Converted_To_BRep"
            sdf_to_brep_obj._color = (90, 200, 140, 255)
            sdf_to_brep_obj.translate(42.0, 0.0, 7.0)
            objs = [brep_group, hybrid_blend, sdf_to_brep_obj]
        else:
            objs = [brep_group, hybrid_blend]

        self.model = ObjectGroup(name="BRep_SDF_Hybrid_Showcase", objects=objs)
        self.report_progress(1.0, "Done")
        return self.model

    def setup_ui(self, parent_tag: str, on_change_callback=None) -> None:
        if dpg is None:
            return

        with dpg.group(parent=parent_tag) as grp_id:
            dpg.add_text("B-rep <-> SDF Hybrid Interop", color=(100, 200, 255, 255))
            dpg.add_slider_float(
                label="Smooth Blend Radius (k)",
                default_value=self.smooth_k,
                min_value=0.5,
                max_value=10.0,
                callback=lambda s, v: setattr(self, "smooth_k", float(v)),
            )
            dpg.add_slider_int(
                label="SDF Grid Resolution",
                default_value=self.sdf_resolution,
                min_value=12,
                max_value=48,
                callback=lambda s, v: setattr(self, "sdf_resolution", int(v)),
            )
            dpg.add_separator()
            self.add_async_button(
                parent_tag=grp_id,
                on_change_callback=on_change_callback,
                label="Apply Changes",
                busy_label="Applying... {percent}% ({elapsed:.1f}s)",
                action=self.construct_model,
            )
