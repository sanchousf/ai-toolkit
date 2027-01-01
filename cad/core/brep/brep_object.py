"""
BRepObject Module.
Provides BRepObject(MeshObject), a pure OpenCascade Boundary Representation solid/shell
with curvature-adaptive triangulation, precise & approximate SDF evaluation, and exact booleans.
"""

from __future__ import annotations
import math
from typing import Optional, Tuple, Union, List, Sequence, Any, TYPE_CHECKING
import numpy as np

from ..geometry.object import MeshObject
from ..common.constants import DEFAULT_CAD_COLOR, DEFAULT_GRADIENT_EPS
from .entities import HAS_OCP, require_ocp, BRepPoint, BRepEdge, BRepPlane

if HAS_OCP:
    from OCP.gp import gp_Pnt, gp_Trsf, gp_GTrsf, gp_Mat, gp_XYZ
    from OCP.TopoDS import TopoDS, TopoDS_Shape, TopoDS_Solid, TopoDS_Face, TopoDS_Edge, TopoDS_Vertex, TopoDS_Compound
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX, TopAbs_SOLID, TopAbs_REVERSED, TopAbs_IN, TopAbs_ON
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRep import BRep_Tool, BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeVertex,
        BRepBuilderAPI_Transform,
        BRepBuilderAPI_GTransform,
    )
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut, BRepAlgoAPI_Common
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

if TYPE_CHECKING:
    from ..sdf import SDFModel


def _resolution_to_deflections(
    resolution: Union[int, Tuple[int, int, int], Sequence[int], float],
    diag: float,
) -> Tuple[float, float]:
    """
    Convert a user-friendly resolution parameter into curvature-adaptive
    (linear_deflection, angular_deflection_rad) for OCCT BRepMesh_IncrementalMesh.

    Low-curvature (planar) faces remain coarse regardless of angular_deflection,
    while high-curvature regions automatically receive finer tessellation.
    """
    if isinstance(resolution, (tuple, list, np.ndarray)):
        res_val = float(max(4, max(int(x) for x in resolution)))
    else:
        res_val = float(max(4, resolution))

    safe_diag = max(1e-3, float(diag))
    # Linear deflection scales inversely with resolution relative to bounding box diagonal
    linear_deflection = max(1e-4, min(safe_diag * 0.05, safe_diag / (res_val * 4.0)))
    # Angular deflection (radians): 32 -> ~0.35 rad (~20 deg), 64 -> ~0.18 rad, 128 -> ~0.09 rad
    angular_deflection = max(0.03, min(0.8, 11.2 / res_val))
    return linear_deflection, angular_deflection


def _shape_bbox_diag(shape: "TopoDS_Shape") -> float:
    """Compute bounding box diagonal of an OCP TopoDS_Shape."""
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return 1.0
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    return math.sqrt(
        (pmax.X() - pmin.X()) ** 2
        + (pmax.Y() - pmin.Y()) ** 2
        + (pmax.Z() - pmin.Z()) ** 2
    )


def _apply_matrix_to_shape(shape: "TopoDS_Shape", matrix: np.ndarray) -> "TopoDS_Shape":
    """Apply a 4x4 homogeneous transform matrix to a TopoDS_Shape."""
    if np.allclose(matrix, np.eye(4), atol=1e-7):
        return shape

    # Check if upper-left 3x3 is a rigid / uniform-scale transform (orthogonal columns with equal norm)
    rot = matrix[:3, :3]
    col_norms = np.linalg.norm(rot, axis=0)
    is_uniform_scale = np.allclose(col_norms, col_norms[0], atol=1e-5) and col_norms[0] > 1e-7
    if is_uniform_scale:
        ortho = rot / col_norms[0]
        if np.allclose(ortho.T @ ortho, np.eye(3), atol=1e-5) and np.linalg.det(ortho) > 0:
            trsf = gp_Trsf()
            trsf.SetValues(
                float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2]), float(matrix[0, 3]),
                float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2]), float(matrix[1, 3]),
                float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2]), float(matrix[2, 3]),
            )
            return BRepBuilderAPI_Transform(shape, trsf, True).Shape()

    # General affine transform (non-uniform scale / shear)
    gtrsf = gp_GTrsf()
    gtrsf.SetVectorialPart(
        gp_Mat(
            float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2]),
            float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2]),
            float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2]),
        )
    )
    gtrsf.SetTranslationPart(gp_XYZ(float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])))
    return BRepBuilderAPI_GTransform(shape, gtrsf, True).Shape()


class BRepObject(MeshObject):
    """
    Pure Boundary Representation (B-rep) 3D CAD Object backed by OpenCascade (OCP).
    Inherits from MeshObject so it seamlessly renders, transforms, and participates in
    mesh/SDF pipelines via curvature-adaptive triangulation.
    """

    def __init__(
        self,
        shape: "TopoDS_Shape",
        name: str = "BRepObject",
        color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
        mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
        linear_deflection: Optional[float] = None,
        angular_deflection: Optional[float] = None,
        relative_deflection: bool = False,
        user_data: Any = None,
        visible: bool = True,
    ):
        require_ocp()
        if not isinstance(shape, TopoDS_Shape):
            raise TypeError(f"Expected OCP TopoDS_Shape, got {type(shape).__name__}")

        self._shape: TopoDS_Shape = shape
        self._linear_deflection: Optional[float] = linear_deflection
        self._angular_deflection: Optional[float] = angular_deflection
        self._relative_deflection: bool = bool(relative_deflection)
        self._has_solid: Optional[bool] = None
        self._boundary_shape: Optional[TopoDS_Shape] = None

        super().__init__(
            name=name,
            color=color,
            mesh_resolution=mesh_resolution,
            user_data=user_data,
            visible=visible,
        )
        self.triangulate(
            resolution=mesh_resolution,
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
            relative=self._relative_deflection,
        )

    @property
    def shape(self) -> "TopoDS_Shape":
        """Underlying local-space OCP TopoDS_Shape."""
        return self._shape

    @shape.setter
    def shape(self, val: "TopoDS_Shape") -> None:
        if not isinstance(val, TopoDS_Shape):
            raise TypeError(f"Expected OCP TopoDS_Shape, got {type(val).__name__}")
        self._shape = val
        self._has_solid = None
        self._boundary_shape = None
        self._mesh_sdf = None
        self.triangulate()

    def transformed_shape(self, parent_transform: Optional[np.ndarray] = None) -> "TopoDS_Shape":
        """Return a copy of the OCP shape with this object's world/local transform applied."""
        mat = self.transform_matrix
        if parent_transform is not None:
            mat = parent_transform @ mat
        return _apply_matrix_to_shape(self._shape, mat)

    # ---------------- Curvature-Adaptive Triangulation ----------------

    def triangulate(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        linear_deflection: Optional[float] = None,
        angular_deflection: Optional[float] = None,
        relative: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Triangulate the B-rep shape using OCCT's curvature-adaptive BRepMesh_IncrementalMesh.
        Low-curvature (planar) regions use minimal triangles, while high-curvature surfaces
        subdivide according to angular_deflection and linear_deflection.
        """
        res = resolution if resolution is not None else self.mesh_resolution
        self.mesh_resolution = res

        diag = _shape_bbox_diag(self._shape)
        auto_lin, auto_ang = _resolution_to_deflections(res, diag)
        lin = float(linear_deflection) if linear_deflection is not None else (
            float(self._linear_deflection) if self._linear_deflection is not None else auto_lin
        )
        ang = float(angular_deflection) if angular_deflection is not None else (
            float(self._angular_deflection) if self._angular_deflection is not None else auto_ang
        )
        rel = bool(relative) if relative is not None else self._relative_deflection

        BRepTools.Clean_s(self._shape)
        mesher = BRepMesh_IncrementalMesh(self._shape, lin, rel, ang, True)
        mesher.Perform()

        all_verts: List[np.ndarray] = []
        all_faces: List[np.ndarray] = []
        vert_offset = 0

        explorer = TopExp_Explorer(self._shape, TopAbs_FACE)
        while explorer.More():
            face = TopoDS.Face(explorer.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None and tri.NbNodes() > 0 and tri.NbTriangles() > 0:
                trsf = loc.Transformation()
                n_nodes = tri.NbNodes()
                face_verts = np.empty((n_nodes, 3), dtype=np.float32)
                for i in range(1, n_nodes + 1):
                    p = tri.Node(i)
                    if not loc.IsIdentity():
                        p = p.Transformed(trsf)
                    face_verts[i - 1] = (p.X(), p.Y(), p.Z())

                n_tris = tri.NbTriangles()
                face_tris = np.empty((n_tris, 3), dtype=np.int32)
                is_reversed = face.Orientation() == TopAbs_REVERSED
                for i in range(1, n_tris + 1):
                    t = tri.Triangle(i)
                    i1, i2, i3 = t.Get()
                    if is_reversed:
                        face_tris[i - 1] = (vert_offset + i1 - 1, vert_offset + i3 - 1, vert_offset + i2 - 1)
                    else:
                        face_tris[i - 1] = (vert_offset + i1 - 1, vert_offset + i2 - 1, vert_offset + i3 - 1)

                all_verts.append(face_verts)
                all_faces.append(face_tris)
                vert_offset += n_nodes
            explorer.Next()

        if all_verts:
            verts = np.vstack(all_verts).astype(np.float32)
            faces = np.vstack(all_faces).astype(np.int32)
            # Deduplicate shared edge vertices so normals & TriangleMeshSDF treat it as a connected manifold
            verts, faces = self._deduplicate_vertices(verts, faces)
        else:
            verts = np.empty((0, 3), dtype=np.float32)
            faces = np.empty((0, 3), dtype=np.int32)

        self._vertices = verts
        self._faces = faces
        self._mesh_cached = True
        self._mesh_sdf = None
        if len(self._faces) > 0 and len(self._vertices) > 0:
            self.recompute_normals()
        else:
            self._normals = np.empty((0, 3), dtype=np.float32)
            self._vertex_normals = np.empty((0, 3), dtype=np.float32)
        self.invalidate_transform_cache()
        return self._vertices, self._faces

    @staticmethod
    def _deduplicate_vertices(
        verts: np.ndarray,
        faces: np.ndarray,
        tol: float = 1e-5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Merge coincident vertices along B-rep face seam edges."""
        if len(verts) == 0:
            return verts, faces
        quant = np.round(verts.astype(np.float64) / tol).astype(np.int64)
        _, unique_idx, inverse = np.unique(quant, axis=0, return_index=True, return_inverse=True)
        new_verts = verts[unique_idx]
        new_faces = inverse[faces].astype(np.int32)
        # Drop any degenerate triangles collapsed by deduplication
        valid = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 2] != new_faces[:, 0])
        )
        return new_verts, new_faces[valid]

    # ---------------- Topology & Properties ----------------

    def _has_closed_solid(self) -> bool:
        if self._has_solid is None:
            exp = TopExp_Explorer(self._shape, TopAbs_SOLID)
            self._has_solid = bool(exp.More())
        return self._has_solid

    @staticmethod
    def _unique_subshapes(shape: "TopoDS_Shape", shape_type: Any) -> List["TopoDS_Shape"]:
        """Collect unique topological subshapes using TopExp_Explorer + IsSame."""
        unique: List[TopoDS_Shape] = []
        exp = TopExp_Explorer(shape, shape_type)
        while exp.More():
            cur = exp.Current()
            if not any(cur.IsSame(u) for u in unique):
                unique.append(cur)
            exp.Next()
        return unique

    @property
    def num_faces(self) -> int:
        return len(self._unique_subshapes(self._shape, TopAbs_FACE))

    @property
    def num_edges(self) -> int:
        return len(self._unique_subshapes(self._shape, TopAbs_EDGE))

    @property
    def num_vertices(self) -> int:
        return len(self._unique_subshapes(self._shape, TopAbs_VERTEX))

    def points(self) -> List[BRepPoint]:
        """Return unique BRepPoint vertices of this shape."""
        return [BRepPoint(TopoDS.Vertex(s)) for s in self._unique_subshapes(self._shape, TopAbs_VERTEX)]

    def edges(self) -> List[BRepEdge]:
        """Return unique BRepEdge entities of this shape."""
        return [BRepEdge(TopoDS.Edge(s)) for s in self._unique_subshapes(self._shape, TopAbs_EDGE)]

    def planes(self) -> List[BRepPlane]:
        """Return BRepPlane wrappers for all planar faces in this shape."""
        result: List[BRepPlane] = []
        for s in self._unique_subshapes(self._shape, TopAbs_FACE):
            face = TopoDS.Face(s)
            if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane:
                result.append(BRepPlane.from_face(face))
        return result

    def volume(self) -> float:
        """Exact analytical volume of the B-rep solid."""
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(self._shape, props)
        return float(props.Mass())

    def surface_area(self) -> float:
        """Exact analytical surface area of the B-rep faces."""
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(self._shape, props)
        return float(props.Mass())

    def is_valid(self) -> bool:
        """Check topological/geometric validity using BRepCheck_Analyzer."""
        return bool(BRepCheck_Analyzer(self._shape).IsValid())

    # ---------------- Signed Distance Function (Precise & Approximate) ----------------

    def _get_boundary_shape(self) -> "TopoDS_Shape":
        """Build/cache a compound of all boundary faces so DistShapeShape measures to the surface, not solid interior."""
        if self._boundary_shape is None:
            comp = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(comp)
            exp = TopExp_Explorer(self._shape, TopAbs_FACE)
            has_face = False
            while exp.More():
                builder.Add(comp, exp.Current())
                has_face = True
                exp.Next()
            self._boundary_shape = comp if has_face else self._shape
        return self._boundary_shape

    def signed_distance_precise(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Exact B-rep signed distance using OCCT BRepExtrema_DistShapeShape and BRepClass3d_SolidClassifier.
        Ideal for single-point queries or high-precision surface inspection.
        """
        pts = np.asarray(point, dtype=np.float64)
        is_single = pts.ndim == 1
        pts_2d = pts.reshape(-1, 3)

        boundary = self._get_boundary_shape()
        has_solid = self._has_closed_solid()
        classifier = BRepClass3d_SolidClassifier(self._shape) if has_solid else None
        out = np.empty(len(pts_2d), dtype=np.float32)

        for idx, (px, py, pz) in enumerate(pts_2d):
            gp_p = gp_Pnt(float(px), float(py), float(pz))
            vtx = BRepBuilderAPI_MakeVertex(gp_p).Vertex()
            ext = BRepExtrema_DistShapeShape(vtx, boundary)
            dist = float(ext.Value()) if ext.IsDone() else 0.0
            if classifier is not None:
                classifier.Perform(gp_p, 1e-6)
                state = classifier.State()
                if state == TopAbs_IN:
                    dist = -dist
                elif state == TopAbs_ON:
                    dist = 0.0
            out[idx] = dist

        return float(out[0]) if is_single else out

    def signed_distance(
        self,
        point: np.ndarray,
        precise: Optional[bool] = None,
    ) -> Union[float, np.ndarray]:
        """Evaluate world-space SDF (falls back to numerical mesh SDF if vertex-skinned)."""
        sb = getattr(self, "_skin_binding", None)
        if sb is not None:
            sb.ensure_updated(self)
            if getattr(sb, "weights", None) is not None:
                return super().signed_distance(point)
        p_loc = self.world_to_local(point)
        min_scale = float(np.min(np.abs(self._transform.scale)))
        d = self.signed_distance_local(p_loc, precise=precise)
        if isinstance(d, np.ndarray):
            return d * min_scale
        return float(d) * min_scale

    def signed_distance_local(
        self,
        point: np.ndarray,
        precise: Optional[bool] = None,
    ) -> Union[float, np.ndarray]:
        """
        Evaluate local signed distance field.
        - Single point (1D) with precise=None or precise=True: uses exact OCCT B-rep distance/classifier.
        - Batch/grid (2D+) with precise=None or precise=False: uses fast vectorized TriangleMeshSDF
          on the cached tessellation.
        """
        pts = np.asarray(point, dtype=np.float32)
        use_precise = (pts.ndim == 1) if precise is None else bool(precise)
        if use_precise:
            return self.signed_distance_precise(pts)
        return super().signed_distance_local(pts)

    def to_sdf(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        precise: bool = False,
        name: Optional[str] = None,
    ) -> "SDFModel":
        """
        Convert this BRepObject into an SDFModel.
        - If resolution is provided and differs from current mesh_resolution, re-triangulates
          at that resolution before building the fast approximate SDF (unless precise=True).
        - If precise=True, uses exact OCCT BRepExtrema distance evaluation.
        """
        from ..sdf import SDFModel
        from ..sdf.mesh_sdf import TriangleMeshSDF

        if not precise and resolution is not None and resolution != self.mesh_resolution:
            self.triangulate(resolution=resolution)

        min_p, max_p, _ = self.bounding_box
        if precise:
            def sdf_fn(p: np.ndarray) -> Union[float, np.ndarray]:
                return self.signed_distance_precise(p)
        else:
            if self._mesh_sdf is None and len(self._faces) > 0 and len(self._vertices) > 0:
                self._mesh_sdf = TriangleMeshSDF(self._vertices, self._faces)
            mesh_sdf = self._mesh_sdf
            if mesh_sdf is not None:
                def sdf_fn(p: np.ndarray) -> Union[float, np.ndarray]:
                    return mesh_sdf.evaluate(p)
            else:
                def sdf_fn(p: np.ndarray) -> Union[float, np.ndarray]:
                    return self.signed_distance_precise(p)

        res = resolution if resolution is not None else self.mesh_resolution
        model = SDFModel(
            sdf_func=sdf_fn,
            bounding_box=(tuple(min_p.tolist()), tuple(max_p.tolist())),
            resolution=res,
            name=name or f"{self.name}_SDF",
            color=self._color,
        )
        model._transform = self._transform.copy()
        return model

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> "BRepObject":
        """Return this BRepObject directly."""
        return self

    # ---------------- B-rep Boolean Operations ----------------

    def boolean_union(self, other: "MeshObject", name: Optional[str] = None) -> "BRepObject":
        """Exact B-rep boolean union (Fuse)."""
        other_brep = other.to_brep()
        algo = BRepAlgoAPI_Fuse(self.transformed_shape(), other_brep.transformed_shape())
        algo.Build()
        if not algo.IsDone():
            raise RuntimeError("B-rep boolean union failed")
        return BRepObject(algo.Shape(), name=name or f"{self.name}_Union", color=self._color, mesh_resolution=self.mesh_resolution)

    def boolean_difference(self, other: "MeshObject", name: Optional[str] = None) -> "BRepObject":
        """Exact B-rep boolean difference (Cut)."""
        other_brep = other.to_brep()
        algo = BRepAlgoAPI_Cut(self.transformed_shape(), other_brep.transformed_shape())
        algo.Build()
        if not algo.IsDone():
            raise RuntimeError("B-rep boolean difference failed")
        return BRepObject(algo.Shape(), name=name or f"{self.name}_Diff", color=self._color, mesh_resolution=self.mesh_resolution)

    def boolean_intersection(self, other: "MeshObject", name: Optional[str] = None) -> "BRepObject":
        """Exact B-rep boolean intersection (Common)."""
        other_brep = other.to_brep()
        algo = BRepAlgoAPI_Common(self.transformed_shape(), other_brep.transformed_shape())
        algo.Build()
        if not algo.IsDone():
            raise RuntimeError("B-rep boolean intersection failed")
        return BRepObject(algo.Shape(), name=name or f"{self.name}_Intersect", color=self._color, mesh_resolution=self.mesh_resolution)

    # ---------------- B-rep Edge Dress-Up (Fillet & Chamfer) ----------------

    def _resolve_edges(self, edges: Optional[Sequence[Union[BRepEdge, "TopoDS_Edge"]]]) -> List["TopoDS_Edge"]:
        if edges is None:
            return [TopoDS.Edge(s) for s in self._unique_subshapes(self._shape, TopAbs_EDGE)]
        resolved: List[TopoDS_Edge] = []
        for e in edges:
            if isinstance(e, BRepEdge):
                resolved.append(e.edge)
            elif isinstance(e, TopoDS_Edge):
                resolved.append(e)
            else:
                raise TypeError(f"Expected BRepEdge or TopoDS_Edge, got {type(e).__name__}")
        return resolved

    def fillet(
        self,
        radius: float,
        edges: Optional[Sequence[Union[BRepEdge, "TopoDS_Edge"]]] = None,
        name: Optional[str] = None,
    ) -> "BRepObject":
        """Apply an exact B-rep rolling-ball fillet of the given radius to all or selected edges."""
        r = float(radius)
        if r <= 0.0:
            raise ValueError("Fillet radius must be positive")
        mk = BRepFilletAPI_MakeFillet(self._shape)
        for edge in self._resolve_edges(edges):
            mk.Add(r, edge)
        mk.Build()
        if not mk.IsDone():
            raise RuntimeError(f"B-rep fillet (radius={r}) failed")
        res = BRepObject(
            mk.Shape(),
            name=name or f"{self.name}_Fillet",
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        res._transform = self._transform.copy()
        return res

    def chamfer(
        self,
        distance: float,
        edges: Optional[Sequence[Union[BRepEdge, "TopoDS_Edge"]]] = None,
        name: Optional[str] = None,
    ) -> "BRepObject":
        """Apply an exact symmetric B-rep chamfer of the given distance to all or selected edges."""
        d = float(distance)
        if d <= 0.0:
            raise ValueError("Chamfer distance must be positive")
        mk = BRepFilletAPI_MakeChamfer(self._shape)
        for edge in self._resolve_edges(edges):
            mk.Add(d, edge)
        mk.Build()
        if not mk.IsDone():
            raise RuntimeError(f"B-rep chamfer (distance={d}) failed")
        res = BRepObject(
            mk.Shape(),
            name=name or f"{self.name}_Chamfer",
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        res._transform = self._transform.copy()
        return res
