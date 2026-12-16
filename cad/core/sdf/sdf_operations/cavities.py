"""
CavitiesOp SDF Operation Module.
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np

from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.vector import Vector3, Axis
from ...geometry.part import CADPart
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE

from .base import SDFOperation

class CavitiesOp(SDFOperation):
    """
    Extracts enclosed hollow cavity plug(s) from a hollow model or sealed group.

    Given a hollow model and optional closing/sealing objects (e.g. [hornet_base, bottom_seal]),
    detects enclosed interior negative voids and constructs the 3D solid cavity plug.
    """
    name: str = "Cavities / Plug"
    is_sharp: bool = True

    def __init__(
        self,
        axis: Union[Vector3, Sequence[float], np.ndarray, str] = Axis.Z,
        min_volume: float = 50.0,
        step: float = 0.5,
        max_coord: Optional[float] = None,
        min_coord: Optional[float] = None,
        max_z: Optional[float] = None,
        min_z: Optional[float] = None,
        plug_index: Optional[int] = None,
        algorithm: Union[CavityAlgorithm, str] = CavityAlgorithm.LINEAR_SLICE,
        interpolation: Optional[str] = None,
        smooth: Optional[bool] = None,
        auto_cap: bool = False,
    ):
        self.axis: Vector3 = Axis.to_vector(axis)
        self.min_volume = float(min_volume)
        self.step = float(step)
        self.max_coord = float(max_z if max_z is not None else (max_coord if max_coord is not None else float("inf")))
        self.min_coord = float(min_z if min_z is not None else (min_coord if min_coord is not None else float("-inf")))
        self.plug_index = plug_index
        if interpolation is not None:
            self.algorithm = CavityAlgorithm.from_value(interpolation)
        else:
            self.algorithm = CavityAlgorithm.from_value(algorithm)
        if smooth is False and self.algorithm == CavityAlgorithm.LINEAR_SLICE:
            self.algorithm = CavityAlgorithm.STEP_SLICE
        self.interpolation = str(self.algorithm.value)
        self.smooth = (self.algorithm == CavityAlgorithm.LINEAR_SLICE)
        self.auto_cap = bool(auto_cap)
        self._cached_mesh_sdf = None

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        """SDF functor stub for CavitiesOp."""
        if not dists:
            return float("inf")
        if isinstance(dists[0], np.ndarray):
            return np.full_like(dists[0], float("inf"))
        return float("inf")

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ...analysis.topology import detect_hollow_spaces
        from ...modeling.features import to_manifold

        child_M = parent_transform
        manis = [to_manifold(c, parent_transform=child_M) for c in group.children if _is_valid_csg_child(c)]
        manis = [m for m in manis if not m.is_empty()]
        if not manis:
            return manifold3d.Manifold()

        if len(manis) == 1:
            sealed_m = manis[0]
        else:
            try:
                sealed_m = manifold3d.Manifold.batch_boolean(manis, manifold3d.OpType.Add)
            except Exception:
                sealed_m = manis[0]
                for m in manis[1:]:
                    sealed_m = sealed_m + m

        mesh = sealed_m.to_mesh()
        sealed_part = CADPart(
            name=f"{group.name}_Sealed",
            vertices=np.asarray(mesh.vert_properties[:, :3], dtype=np.float32),
            faces=np.asarray(mesh.tri_verts, dtype=np.int32),
        )

        cav_infos = detect_hollow_spaces(
            sealed_part,
            axis=self.axis,
            step=self.step,
            min_volume=self.min_volume,
            min_coord=self.min_coord if math.isfinite(self.min_coord) else None,
            max_coord=self.max_coord if math.isfinite(self.max_coord) else None,
            algorithm=self.algorithm,
            auto_cap=self.auto_cap,
        )

        if not cav_infos:
            return manifold3d.Manifold()

        if self.plug_index is not None and 0 <= self.plug_index < len(cav_infos):
            selected = [cav_infos[self.plug_index]]
        else:
            selected = cav_infos

        plug_manis = []
        for c in selected:
            m = to_manifold(c.mesh)
            if not m.is_empty():
                plug_manis.append(m)

        if not plug_manis:
            return manifold3d.Manifold()
        if len(plug_manis) == 1:
            res_m = plug_manis[0]
        else:
            try:
                res_m = manifold3d.Manifold.batch_boolean(plug_manis, manifold3d.OpType.Add)
            except Exception:
                res_m = plug_manis[0]
                for m in plug_manis[1:]:
                    res_m = res_m + m

        # Initialize mesh SDF cache for exact distance queries
        try:
            from .mesh_sdf import TriangleMeshSDF
            dm = res_m.to_mesh()
            pv = np.asarray(dm.vert_properties[:, :3], dtype=np.float32)
            pf = np.asarray(dm.tri_verts, dtype=np.int32)
            self._cached_mesh_sdf = TriangleMeshSDF(pv, pf)
        except Exception:
            pass

        return res_m

    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]:
        if self._cached_mesh_sdf is not None:
            return self._cached_mesh_sdf.signed_distance(point)
        p = np.asarray(point, dtype=np.float32)
        return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)


PlugOp = CavitiesOp
CavityOperation = CavitiesOp
PlugOperation = CavitiesOp

__all__ = ['CavitiesOp', 'CavityOperation', 'PlugOp', 'PlugOperation']
