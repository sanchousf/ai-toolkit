"""
Parametric CADPart Entity Module.
Provides the CADPart class representing parametric and discrete mechanical 3D parts,
with feature tree history, material tagging, and boundary representation features.
"""

from __future__ import annotations
from typing import Optional, Tuple, Union, Sequence, Any, List, TypeVar, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ..modeling.features import FeatureTree

T = TypeVar("T")

from .object import MeshObject
from .object_group import ObjectGroup
from ..common.constants import DEFAULT_GRADIENT_EPS, DEFAULT_CAD_COLOR


class CADPart(MeshObject):
    """
    Parametric or discrete mechanical 3D CAD part entity.
    Provides part metadata, material tagging, and boundary representation features.
    """

    def __init__(
        self,
        name: str = "CADPart",
        material: str = "Generic",
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        base_object: Optional[MeshObject] = None,
        color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
        mesh_resolution: Union[int, Tuple[int, int, int]] = (32, 32, 32),
        user_data: Any = None,
        fixed: bool = False,
        visible: bool = True,
    ):
        self.material: str = material
        self.fixed: bool = fixed
        self._feature_tree = None
        self._base_object: Optional[MeshObject] = base_object

        if vertices is None and self._base_object is not None:
            if getattr(self._base_object, "vertices", None) is not None and len(self._base_object.vertices) > 0:
                vertices = self._base_object.vertices.copy()
                faces = (
                    self._base_object.faces.copy()
                    if faces is None and getattr(self._base_object, "faces", None) is not None
                    else faces
                )

        super().__init__(
            name=name,
            vertices=vertices,
            faces=faces,
            color=color,
            mesh_resolution=mesh_resolution,
            user_data=user_data,
            visible=visible,
        )

        if self._base_object is not None:
            from ..modeling.features import BaseBodyFeature
            self.feature_tree.add(BaseBodyFeature(name="BaseBody", body=self._base_object))
        elif vertices is not None and len(vertices) > 0 and faces is not None and len(faces) > 0:
            from ..modeling.features import BaseBodyFeature
            base = MeshObject(name=f"{name}_Base", vertices=vertices, faces=faces, color=color)
            self._base_object = base
            self.feature_tree.add(BaseBodyFeature(name="BaseBody", body=base))

    @classmethod
    def from_mesh(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        name: str = "CADPart",
        material: str = "Generic",
        color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
        mesh_resolution: Union[int, Tuple[int, int, int]] = (32, 32, 32),
        user_data: Any = None,
        fixed: bool = False,
        visible: bool = True,
    ) -> "CADPart":
        """Construct a CADPart directly from vertices and faces with keyword-friendly ordering."""
        return cls(
            name=name,
            material=material,
            vertices=vertices,
            faces=faces,
            color=color,
            mesh_resolution=mesh_resolution,
            user_data=user_data,
            fixed=fixed,
            visible=visible,
        )

    @property
    def base_object(self) -> Optional[MeshObject]:
        """Base solid body, procedural SDF, or composite group underlying this CADPart."""
        return self._base_object

    @base_object.setter
    def base_object(self, val: Optional[MeshObject]) -> None:
        self._base_object = val

    def cast_as(self, target_type: type[T]) -> Optional[T]:
        """Return base_object if compatible with target_type, else self if compatible, else None."""
        if isinstance(self._base_object, target_type):
            return self._base_object
        return self if isinstance(self, target_type) else None

    # ---------------- Signed Distance Function (SDF) ----------------

    def _has_analytical_sdf_internal(self) -> bool:
        """
        Return True only when this CADPart has no modifying features beyond its
        BaseBodyFeature and its underlying base_object has an analytical SDF.
        """
        if self._feature_tree is not None and len(getattr(self._feature_tree, "features", ())) > 1:
            return False
        return self._base_object is not None and bool(getattr(self._base_object, "has_analytical_sdf", False))

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate local signed distance by querying the attached base_object.
        """
        if self._base_object is not None:
            return self._base_object.signed_distance(point)
        pts = np.asarray(point, dtype=np.float32)
        if pts.ndim > 1:
            return np.zeros(pts.shape[0], dtype=np.float32)
        return 0.0

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = DEFAULT_GRADIENT_EPS) -> np.ndarray:
        """
        Evaluate local signed distance gradient by querying the attached base_object.
        """
        if self._base_object is not None and hasattr(self._base_object, "signed_distance_gradient_local"):
            return self._base_object.signed_distance_gradient_local(point, eps=eps)
        return super().signed_distance_gradient_local(point, eps=eps)

    @property
    def feature_tree(self) -> FeatureTree:
        """Sequential parametric feature tree for this part."""
        if self._feature_tree is None:
            from ..modeling.features import FeatureTree
            self._feature_tree = FeatureTree(owner=self)
        return self._feature_tree

    def add_feature(self, feature: Any) -> CADPart:
        """Add a modeling feature to this part's history and re-evaluate."""
        self.feature_tree.add(feature)
        self.rebuild()
        return self

    def add_hole(
        self,
        size: str = "M3",
        hole_type: str = "clearance",
        depth: float = 10.0,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        direction: Sequence[float] = (0.0, 0.0, -1.0),
        fit: str = "normal",
        **kwargs: Any,
    ) -> CADPart:
        """Carve a parametric fastener hole into this CADPart."""
        from ..modeling.engineering import HoleFeature
        feat = HoleFeature(
            name=f"{size}_{hole_type}_Hole",
            size=size,
            hole_type=hole_type,
            depth=depth,
            position=position,
            direction=direction,
            fit=fit,
            **kwargs,
        )
        return self.add_feature(feat)

    def shell(
        self,
        thickness: float = 2.0,
        open_face_dir: Optional[Sequence[float]] = None,
    ) -> CADPart:
        """Hollow out this CADPart inward by thickness mm."""
        from ..modeling.engineering import ShellFeature
        feat = ShellFeature(
            name="InwardShell",
            thickness=thickness,
            open_face_dir=open_face_dir,
        )
        return self.add_feature(feat)

    def set_feature_param(self, feature_name: str, param_name: str, value: Any, rebuild: bool = True) -> bool:
        """Set a parameter on a feature in this part's history."""
        return self.feature_tree.set_param(feature_name, param_name, value, rebuild=rebuild)

    def rebuild(self) -> None:
        """Re-evaluate feature tree to update part geometry and attached base_object."""
        if self._feature_tree and len(self._feature_tree) > 0:
            result_body = self._feature_tree.evaluate()
            if result_body is not None:
                self._vertices = np.asarray(result_body.vertices, dtype=np.float32)
                self._faces = np.asarray(result_body.faces, dtype=np.int32)
                if hasattr(result_body, "base_object") and result_body.base_object is not None:
                    self._base_object = result_body.base_object
                else:
                    self._base_object = result_body
                self._mesh_cached = True
                self._mesh_sdf = None
                self.recompute_normals()
                self.invalidate_transform_cache()

    def get_result_type(self) -> type:
        """
        Return the geometric representation class of this CADPart.
        Delegates to base_object (kept up to date by rebuild()), or returns type(self) if empty.
        """
        if self._base_object is not None and self._base_object is not self:
            return self._base_object.get_result_type()
        return type(self)

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """
        Convert this CADPart into a BRepObject by delegating to base_object when present,
        otherwise converting the part's mesh.
        """
        if self._base_object is not None and self._base_object is not self:
            brep = self._base_object.to_brep(sew=sew, tolerance=tolerance)
            brep._transform = self._transform.copy()
            return brep
        return super().to_brep(sew=sew, tolerance=tolerance)


class CADAssembly(ObjectGroup):
    """
    Hierarchical assembly of CAD parts or subassemblies with relative spatial relationships.
    """

    def __init__(
        self,
        name: str = "CADAssembly",
        objects: Optional[List[MeshObject]] = None,
        color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
        user_data: Any = None,
    ):
        super().__init__(name=name, objects=objects, color=color, user_data=user_data)
        self.mates: List[Any] = []

    @property
    def parts(self) -> List[MeshObject]:
        return self.children

    def add_part(
        self,
        part: MeshObject,
        grounded: bool = False,
        explode_dir: Optional[Sequence[float]] = None,
        explode_distance: float = 50.0,
    ) -> CADAssembly:
        self.add(part)
        return self

    def solve(self) -> bool:
        return True


__all__ = [
    "CADPart",
    "CADAssembly",
]

