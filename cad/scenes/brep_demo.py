"""
B-rep Modeling & Exact Boolean Operations Demonstration Scene.
Showcases:
1. Analytic primitives converted to exact OpenCascade BRepObject solids.
2. Exact B-rep booleans (Union, Difference, Intersection) via EvaluationPath.BREP.
3. Curvature-adaptive triangulation (planar faces stay coarse while curved faces refine).
4. Live B-rep topology inspection (faces, edges, vertices, exact volume & surface area).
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
    SphereModel,
    CylinderModel,
    ConeModel,
    TorusModel,
    CapsuleModel,
    MeshObject,
)
from cad.core.geometry.enums import EvaluationPath
from cad.core.brep import HAS_OCP, BRepObject
from cad.core.sdf import SDFGroup, UnionOp, DifferenceOp, IntersectionOp


class BRepDemoScene(BaseScene):
    """
    Interactive demonstration of OpenCascade B-rep solids, exact booleans,
    and curvature-adaptive tessellation.
    """

    __test__: bool = False
    name: str = "B-rep Solids & Booleans"

    def __init__(self):
        super().__init__()
        self.mesh_resolution: int = 32
        self.bore_radius: float = 10.0
        self.block_size: float = 36.0
        self.fillet_pocket_radius: float = 14.0
        self._hero_brep: Optional[BRepObject] = None
        self.construct_model()

    def get_model(self) -> Optional[MeshObject]:
        if self.model is None:
            self.construct_model()
        return self.model

    def construct_model(self) -> None:
        if not HAS_OCP:
            self.model = BoxModel(
                self.block_size,
                self.block_size,
                self.block_size,
                name="BRep_Unavailable_Fallback",
            )
            return

        res = max(8, int(self.mesh_resolution))
        s = float(self.block_size)
        r_bore = min(s * 0.42, float(self.bore_radius))
        r_pocket = float(self.fillet_pocket_radius)

        # 1. Center hero: Machined B-rep block with cylindrical bore + spherical pocket
        base_box = BoxModel(s, s, s * 0.75, origin_mode=OriginMode.CENTER, name="Base_Box").to_brep()
        main_bore = CylinderModel(r_bore, s * 1.2, origin_mode=OriginMode.CENTER).to_brep()
        main_bore.name = "Center_Bore"
        top_pocket = SphereModel(r_pocket, origin_mode=OriginMode.CENTER).to_brep()
        top_pocket.name = "Spherical_Pocket"
        top_pocket.translate(0.0, 0.0, s * 0.42)

        cut_group = SDFGroup(
            name="Machined_BRep_Block",
            objects=[base_box, main_bore, top_pocket],
            op=DifferenceOp(),
            path=EvaluationPath.BREP,
            resolution=res,
            color=(70, 150, 235, 255),
        )
        cut_group.construct_mesh(resolution=res)
        cut_group.translate(0.0, 0.0, s * 0.375)
        self._hero_brep = getattr(cut_group, "_brep_object", None)

        # 2. Left: Analytic B-rep Torus + Cone union
        torus = TorusModel(14.0, 4.5, origin_mode=OriginMode.CENTER, color=(230, 130, 60, 255)).to_brep()
        torus.name = "Torus_BRep"
        cone = ConeModel(16.0, 6.0, 22.0, origin_mode=OriginMode.CENTER, color=(230, 130, 60, 255)).to_brep()
        cone.name = "Cone_BRep"
        ring_union = SDFGroup(
            name="BRep_Torus_Cone_Union",
            objects=[torus, cone],
            op=UnionOp(),
            path=EvaluationPath.BREP,
            resolution=res,
            color=(230, 130, 60, 255),
        )
        ring_union.translate(-48.0, 0.0, 11.0)

        # 3. Right: Analytic B-rep Capsule + Sphere intersection
        cap = CapsuleModel(8.0, 16.0, origin_mode=OriginMode.CENTER, color=(90, 200, 130, 255)).to_brep()
        cap.name = "Capsule_BRep"
        clip_sph = SphereModel(15.0, origin_mode=OriginMode.CENTER).to_brep()
        clip_sph.name = "Clip_Sphere_BRep"
        cap_inter = SDFGroup(
            name="BRep_Capsule_Intersection",
            objects=[cap, clip_sph],
            op=IntersectionOp(),
            path=EvaluationPath.BREP,
            resolution=res,
            color=(90, 200, 130, 255),
        )
        cap_inter.translate(48.0, 0.0, 15.0)

        self.model = ObjectGroup(
            name="BRep_Showcase",
            objects=[ring_union, cut_group, cap_inter],
        )

    def setup_ui(self, parent_tag: str, on_change_callback=None) -> None:
        if dpg is None:
            return

        def _update(_sender=None, _app_data=None):
            self.construct_model()
            if on_change_callback:
                on_change_callback()

        with dpg.group(parent=parent_tag):
            dpg.add_text("OpenCascade B-rep Showcase", color=(100, 200, 255, 255))
            dpg.add_slider_int(
                label="Triangulation Resolution",
                default_value=self.mesh_resolution,
                min_value=8,
                max_value=96,
                callback=lambda s, v: (setattr(self, "mesh_resolution", int(v)), _update()),
            )
            dpg.add_slider_float(
                label="Center Bore Radius",
                default_value=self.bore_radius,
                min_value=4.0,
                max_value=15.0,
                callback=lambda s, v: (setattr(self, "bore_radius", float(v)), _update()),
            )
            dpg.add_slider_float(
                label="Spherical Pocket Radius",
                default_value=self.fillet_pocket_radius,
                min_value=6.0,
                max_value=20.0,
                callback=lambda s, v: (setattr(self, "fillet_pocket_radius", float(v)), _update()),
            )

            if self._hero_brep is not None:
                dpg.add_separator()
                dpg.add_text(
                    f"Hero Faces: {self._hero_brep.num_faces} | Edges: {self._hero_brep.num_edges} | Verts: {self._hero_brep.num_vertices}",
                )
                dpg.add_text(
                    f"Exact Volume: {self._hero_brep.volume():.1f} mm^3 | Mesh Tris: {len(self._hero_brep.faces)}",
                )
