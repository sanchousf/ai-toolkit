"""
Parametric Feature Tree & Exact 3D Boolean Operations.
Powered by Manifold3D for robust 2-manifold exact mesh booleans (cuts, unions, intersections),
with automatic fallback to core.sdf for smooth organic fillets.
"""

from __future__ import annotations
import uuid
import copy
from typing import List, Dict, Any, Optional, Union, Sequence, Callable
import numpy as np
import manifold3d

try:
    from ..geometry.object import MeshObject, CADPart, ObjectGroup
    from ..geometry.enums import OriginMode, CSGOperation
    from ..common.constants import BLEND_EPSILON
    from .sketch import Sketch2D
    from .operations import ExtrusionModel, RevolveModel, SweepModel
except ImportError:
    from core.geometry.object import MeshObject, CADPart, ObjectGroup
    from core.geometry.enums import OriginMode, CSGOperation
    from core.common.constants import BLEND_EPSILON
    from core.modeling.sketch import Sketch2D
    from core.modeling.operations import ExtrusionModel, RevolveModel, SweepModel



def to_manifold(obj: MeshObject, parent_transform: Optional[np.ndarray] = None) -> manifold3d.Manifold:
    """
    Convert a MeshObject (or ObjectGroup) into a Manifold3D geometry representation
    taking into account compound world transformations.
    """
    if isinstance(obj, ObjectGroup):
        # If obj has a synthesized mesh (e.g. SDFGroup), use its own mesh directly
        if hasattr(obj, "_op") or (hasattr(obj, "_mesh_cached") and getattr(obj, "_vertices", None) is not None and len(obj._vertices) > 0):
            verts = np.asarray(obj.get_vertices(parent_transform), dtype=np.float32)
            faces = np.asarray(obj.faces, dtype=np.int32)
            if len(verts) == 0 or len(faces) == 0:
                return manifold3d.Manifold()
            try:
                mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
                return manifold3d.Manifold(mesh)
            except Exception:
                return manifold3d.Manifold()

        # Cumulative transform for children of this group
        child_M = obj.get_child_transform(parent_transform)
        manis: List[manifold3d.Manifold] = []
        for child in obj.children:
            if child is None or getattr(child, "face_count", 0) == 0:
                continue
            m = to_manifold(child, parent_transform=child_M)
            if not m.is_empty():
                manis.append(m)

        if not manis:
            # Empty dummy manifold
            return manifold3d.Manifold()
        if len(manis) == 1:
            return manis[0]
        # Batch union of children via C++ Manifold3D engine
        try:
            return manifold3d.Manifold.batch_boolean(manis, manifold3d.OpType.Add)
        except Exception:
            res = manis[0]
            for m in manis[1:]:
                res = res + m
            return res

    verts = np.asarray(obj.get_vertices(parent_transform), dtype=np.float32)
    faces = np.asarray(obj.faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        return manifold3d.Manifold()

    try:
        mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
        return manifold3d.Manifold(mesh)
    except Exception:
        return manifold3d.Manifold()


def exact_mesh_merge(
    model: MeshObject,
    op: Union[CSGOperation, str] = CSGOperation.UNION,
    name: Optional[str] = None,
) -> CADPart:
    """
    Perform exact 2-manifold CSG boolean merge across all objects in a model or ObjectGroup
    using Manifold3D (no voxelization, no resolution loss, preserving crisp edges and planar faces).

    Args:
        model: MeshObject or ObjectGroup to merge.
        op: CSG operation (defaults to CSGOperation.UNION).
        name: Optional name for the resulting CADPart.

    Returns:
        Watertight CADPart containing the exact merged geometry.
    """
    csg_op = CSGOperation.from_value(op, default=CSGOperation.UNION)
    mani = to_manifold(model)
    status = mani.status()
    if status != manifold3d.Error.NoError:
        import warnings
        warnings.warn(f"Manifold3D exact boolean merge reported status: {status.name}", RuntimeWarning)

    mesh = mani.to_mesh()
    res_verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    res_faces = np.asarray(mesh.tri_verts, dtype=np.int32)

    part_name = name or f"{getattr(model, 'name', 'Model')}_Exact_Merged"
    part = CADPart(
        name=part_name,
        vertices=res_verts,
        faces=res_faces,
        color=getattr(model, "color", (200, 200, 210, 255)),
        material=getattr(model, "material", "Generic"),
    )
    return part


def mesh_boolean(
    op: str,
    a: MeshObject,
    b: MeshObject,
    blend_radius: float = 0.0,
    name: Optional[str] = None,
) -> CADPart:
    """
    Perform exact 3D boolean operation between two mesh objects.

    Args:
        op: Operation type: 'cut' / 'difference', 'union' / 'add', 'intersect' / 'intersection'.
        a: Primary operand object.
        b: Tool operand object (e.g. cutting body or added body).
        blend_radius: If > 0, performs smooth volumetric polynomial fillet via core.sdf.
        name: Name of resulting CADPart.

    Returns:
        Resulting watertight CADPart.
    """
    op_clean = str(op).lower().strip()
    part_name = name or f"{a.name}_{op_clean}_{b.name}"

    try:
        from ..sdf.sdf import SDFGroup, SDFOps, UnionOp, DifferenceOp, IntersectionOp
    except ImportError:
        from core.sdf.sdf import SDFGroup, SDFOps, UnionOp, DifferenceOp, IntersectionOp

    # Determine SDF combination functor
    if op_clean in ("cut", "difference", "subtract", "sub", "-"):
        if blend_radius > BLEND_EPSILON:
            sdf_op = SDFOps.smooth_difference(blend_radius)
        else:
            sdf_op = DifferenceOp()
    elif op_clean in ("union", "add", "merge", "+"):
        if blend_radius > BLEND_EPSILON:
            sdf_op = SDFOps.smooth_union(blend_radius)
        else:
            sdf_op = UnionOp()
    elif op_clean in ("intersect", "intersection", "common", "&"):
        if blend_radius > BLEND_EPSILON:
            sdf_op = SDFOps.smooth_intersection(blend_radius)
        else:
            sdf_op = IntersectionOp()
    else:
        sdf_op = UnionOp()

    sdf_group = SDFGroup(
        name=f"SDF_{part_name}",
        objects=[a, b],
        op=sdf_op,
    )

    # If smooth blend requested, use core.sdf for mesh generation
    if blend_radius > BLEND_EPSILON:
        try:
            from ..sdf.sdf import merge_to_sdf_group
        except ImportError:
            from core.sdf.sdf import merge_to_sdf_group

        csg_op = CSGOperation.from_value(op_clean, default=CSGOperation.UNION)
        if csg_op == CSGOperation.DIFFERENCE:
            sdf_op_enum = CSGOperation.SMOOTH_DIFFERENCE
        elif csg_op == CSGOperation.INTERSECTION:
            sdf_op_enum = CSGOperation.SMOOTH_INTERSECTION
        else:
            sdf_op_enum = CSGOperation.SMOOTH_UNION

        merged = merge_to_sdf_group(
            model=ObjectGroup("CSG_Group", [a, b]),
            op=sdf_op_enum,
            k=blend_radius,
            name=part_name,
        )
        return CADPart(
            name=merged.name,
            vertices=merged.vertices,
            faces=merged.faces,
            sdf_group=merged,
            color=a.color,
            material=getattr(a, "material", "Generic"),
        )

    # Exact Manifold3D Boolean
    mani_a = to_manifold(a)
    mani_b = to_manifold(b)

    if op_clean in ("cut", "difference", "subtract", "sub", "-"):
        res_mani = mani_a - mani_b
    elif op_clean in ("union", "add", "merge", "+"):
        res_mani = mani_a + mani_b
    elif op_clean in ("intersect", "intersection", "common", "&"):
        res_mani = mani_a ^ mani_b
    else:
        raise ValueError(f"Unknown boolean operation: '{op}'")

    res_mesh = res_mani.to_mesh()
    res_verts = np.asarray(res_mesh.vert_properties[:, :3], dtype=np.float32)
    res_faces = np.asarray(res_mesh.tri_verts, dtype=np.int32)

    part = CADPart(
        name=part_name,
        vertices=res_verts,
        faces=res_faces,
        sdf_group=sdf_group,
        color=a.color,
        material=getattr(a, "material", "Generic"),
    )
    return part


class Feature:
    """Base class for a parametric feature in a CADPart's feature tree."""

    def __init__(self, name: str, feature_type: str, parameters: Optional[Dict[str, Any]] = None):
        self.id: str = f"{feature_type.lower()}_{uuid.uuid4().hex[:6]}"
        self.name: str = name
        self.feature_type: str = feature_type
        self.parameters: Dict[str, Any] = parameters or {}
        self.suppressed: bool = False

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        """Execute this feature, returning the updated MeshObject geometry."""
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """Serialize feature metadata for UI inspector and AI bridge."""
        params_clean = {}
        for k, v in self.parameters.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                params_clean[k] = v
            elif hasattr(v, "tolist"):
                params_clean[k] = v.tolist()
            else:
                params_clean[k] = str(v)
        return {
            "id": self.id,
            "name": self.name,
            "type": self.feature_type,
            "suppressed": self.suppressed,
            "parameters": params_clean,
        }


class BaseBodyFeature(Feature):
    """Feature providing the initial base solid body."""

    def __init__(self, name: str = "BaseBody", body: Optional[MeshObject] = None):
        super().__init__(name=name, feature_type="BaseBody", parameters={})
        self.body: Optional[MeshObject] = body

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if self.body is not None:
            return copy.deepcopy(self.body)
        return current_body or CADPart(name=self.name)


class ExtrudeFeature(Feature):
    """Parametric Extrusion Feature."""

    def __init__(
        self,
        name: str = "Extrude",
        sketch: Optional[Sketch2D] = None,
        height: float = 10.0,
        taper_angle: float = 0.0,
        both_directions: bool = False,
        origin_mode: str = "ground",
    ):
        params = {
            "height": float(height),
            "taper_angle": float(taper_angle),
            "both_directions": bool(both_directions),
            "origin_mode": str(origin_mode),
        }
        super().__init__(name=name, feature_type="Extrude", parameters=params)
        self.sketch: Optional[Sketch2D] = sketch

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if self.sketch is None:
            return current_body or CADPart(name=self.name)
        ext = ExtrusionModel(
            sketch=self.sketch,
            height=self.parameters["height"],
            taper_angle=self.parameters["taper_angle"],
            both_directions=self.parameters["both_directions"],
            origin_mode=self.parameters["origin_mode"],
            name=self.name,
        )
        if current_body is not None and len(current_body.faces) > 0:
            return mesh_boolean("union", current_body, ext, name=self.name)
        return ext


class RevolveFeature(Feature):
    """Parametric Revolve Feature."""

    def __init__(
        self,
        name: str = "Revolve",
        sketch: Optional[Sketch2D] = None,
        axis: str = "Z",
        angle_deg: float = 360.0,
        sections: int = 64,
        origin_mode: str = "ground",
    ):
        params = {
            "axis": str(axis),
            "angle_deg": float(angle_deg),
            "sections": int(sections),
            "origin_mode": str(origin_mode),
        }
        super().__init__(name=name, feature_type="Revolve", parameters=params)
        self.sketch: Optional[Sketch2D] = sketch

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if self.sketch is None:
            return current_body or CADPart(name=self.name)
        rev = RevolveModel(
            sketch=self.sketch,
            axis=self.parameters["axis"],
            angle_deg=self.parameters["angle_deg"],
            sections=self.parameters["sections"],
            origin_mode=self.parameters["origin_mode"],
            name=self.name,
        )
        if current_body is not None and len(current_body.faces) > 0:
            return mesh_boolean("union", current_body, rev, name=self.name)
        return rev


class CutFeature(Feature):
    """Parametric Boolean Cut / Hole Feature."""

    def __init__(
        self,
        name: str = "Cut",
        tool: Optional[MeshObject] = None,
        tool_mesh: Optional[MeshObject] = None,
        tool_factory: Optional[Callable[[], MeshObject]] = None,
        blend_radius: float = 0.0,
        **kwargs: Any,
    ):
        params = {"blend_radius": float(blend_radius)}
        params.update(kwargs)
        super().__init__(name=name, feature_type="Cut", parameters=params)
        self.tool: Optional[MeshObject] = tool or tool_mesh
        self.tool_factory: Optional[Callable[[], MeshObject]] = tool_factory

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if current_body is None:
            return CADPart(name=self.name)
        cutting_tool = self.tool_factory() if self.tool_factory else self.tool
        if cutting_tool is None:
            return current_body

        for k, v in self.parameters.items():
            if k != "blend_radius":
                if hasattr(cutting_tool, "update_parameters"):
                    try:
                        cutting_tool.update_parameters(**{k: v})
                    except Exception:
                        pass
                if hasattr(cutting_tool, k):
                    try:
                        setattr(cutting_tool, k, v)
                    except Exception:
                        pass

        return mesh_boolean(
            op="cut",
            a=current_body,
            b=cutting_tool,
            blend_radius=self.parameters.get("blend_radius", 0.0),
            name=current_body.name,
        )


class AddFeature(Feature):
    """Parametric Boolean Union / Join Feature."""

    def __init__(
        self,
        name: str = "Add",
        tool: Optional[MeshObject] = None,
        tool_mesh: Optional[MeshObject] = None,
        tool_factory: Optional[Callable[[], MeshObject]] = None,
        blend_radius: float = 0.0,
        **kwargs: Any,
    ):
        params = {"blend_radius": float(blend_radius)}
        params.update(kwargs)
        super().__init__(name=name, feature_type="Add", parameters=params)
        self.tool: Optional[MeshObject] = tool or tool_mesh
        self.tool_factory: Optional[Callable[[], MeshObject]] = tool_factory

    def apply(self, current_body: Optional[MeshObject]) -> MeshObject:
        if current_body is None:
            tool = self.tool_factory() if self.tool_factory else self.tool
            return tool or CADPart(name=self.name)
        adding_tool = self.tool_factory() if self.tool_factory else self.tool
        if adding_tool is None:
            return current_body

        for k, v in self.parameters.items():
            if k != "blend_radius":
                if hasattr(adding_tool, "update_parameters"):
                    try:
                        adding_tool.update_parameters(**{k: v})
                    except Exception:
                        pass
                if hasattr(adding_tool, k):
                    try:
                        setattr(adding_tool, k, v)
                    except Exception:
                        pass
        return mesh_boolean(
            op="union",
            a=current_body,
            b=adding_tool,
            blend_radius=self.parameters.get("blend_radius", 0.0),
            name=current_body.name,
        )


class FeatureTree:
    """
    Sequential parametric feature history stack for a CADPart.
    Allows dynamic parameter modifications and automatic geometric re-evaluation.
    """

    def __init__(self, owner: Optional[CADPart] = None):
        self.owner: Optional[CADPart] = owner
        self.features: List[Feature] = []

    def add(self, feature: Feature) -> FeatureTree:
        """Append a feature to the parametric history."""
        self.features.append(feature)
        return self

    def get(self, name_or_id: str) -> Optional[Feature]:
        """Look up a feature by name or unique ID."""
        s = str(name_or_id).lower()
        for f in self.features:
            if f.name.lower() == s or f.id.lower() == s:
                return f
        return None

    def set_param(self, feature_name: str, param_name: str, value: Any, rebuild: bool = True) -> bool:
        """Set a parameter on a feature and optionally trigger re-evaluation."""
        feat = self.get(feature_name)
        if feat is None:
            return False
        feat.parameters[param_name] = value
        if rebuild and self.owner is not None:
            self.owner.rebuild()
        return True

    def evaluate(self) -> Optional[MeshObject]:
        """Evaluate the entire feature tree from root to leaf in sequential order."""
        body: Optional[MeshObject] = None
        for feat in self.features:
            if not feat.suppressed:
                body = feat.apply(body)
        return body

    def to_dict(self) -> List[Dict[str, Any]]:
        """Serialize feature stack for UI inspector and CollabBridge."""
        return [f.to_dict() for f in self.features]

    def __len__(self) -> int:
        return len(self.features)

    def __iter__(self):
        return iter(self.features)


__all__ = [
    "to_manifold",
    "exact_mesh_merge",
    "mesh_boolean",
    "Feature",
    "BaseBodyFeature",
    "ExtrudeFeature",
    "RevolveFeature",
    "CutFeature",
    "AddFeature",
    "FeatureTree",
]
