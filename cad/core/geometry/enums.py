"""
Core Geometric and Architectural Enums for OfficePlan.

Provides strongly typed enums inheriting from (str, Enum) for seamless string
interoperability, type safety, autocomplete, and serialization.
"""

from __future__ import annotations
from enum import Enum
from typing import Union, Optional


class OriginMode(str, Enum):
    """
    Origin coordinate frame alignment mode.

    GROUND: Model base sits flush on the Z=0 ground plane (min(Z) = 0).
    CENTER: Model geometry is centered at the local (0, 0, 0) origin.
    """
    GROUND = "ground"
    CENTER = "center"
    RAW = "raw"

    @classmethod
    def from_value(cls, val: Union[str, OriginMode], default: Optional[OriginMode] = None) -> OriginMode:
        """Coerce string, display text, or enum instance to OriginMode."""
        if isinstance(val, cls):
            return val
        s = str(val).lower().strip()
        if "raw" in s or "none" in s or "identity" in s:
            return cls.RAW
        if "ground" in s:
            return cls.GROUND
        if "center" in s:
            return cls.CENTER
        try:
            return cls(s)
        except ValueError:
            return default if default is not None else cls.GROUND

    def __str__(self) -> str:
        return self.value


class SimplifierBackend(str, Enum):
    """
    Mesh simplification engine backend.

    PYVISTA: Uses PyVista / VTK compiled C++ algorithms (fast, 2-manifold).
    CUSTOM:  Uses pure-Python / NumPy CustomMeshSimplifier algorithms.
    AUTO:     Attempts PyVista first, falls back to Custom if unavailable.
    """
    PYVISTA = "pyvista"
    CUSTOM = "custom"
    AUTO = "auto"

    @classmethod
    def from_value(cls, val: Union[str, SimplifierBackend], default: Optional[SimplifierBackend] = None) -> SimplifierBackend:
        """Coerce string or enum instance to SimplifierBackend."""
        if isinstance(val, cls):
            return val
        s = str(val).lower().strip()
        if "pyvista" in s:
            return cls.PYVISTA
        if "custom" in s:
            return cls.CUSTOM
        if "auto" in s:
            return cls.AUTO
        try:
            return cls(s)
        except ValueError:
            return default if default is not None else cls.PYVISTA

    def __str__(self) -> str:
        return self.value


class DecimateMethod(str, Enum):
    """
    Decimation algorithm for PyVista / VTK backend.

    DECIMATE_PRO: Progressive topology-preserving decimation (vtkDecimatePro).
    DECIMATE:     Quadric Error Metric decimation with volume preservation (vtkQuadricDecimation).
    CLEAN:        Point deduplication and degenerate face removal without decimation.
    """
    DECIMATE_PRO = "decimate_pro"
    DECIMATE = "decimate"
    CLEAN = "clean"

    @classmethod
    def from_value(cls, val: Union[str, DecimateMethod], default: Optional[DecimateMethod] = None) -> DecimateMethod:
        """Coerce string, display text, or enum instance to DecimateMethod."""
        if isinstance(val, cls):
            return val
        s = str(val).lower().strip().replace(" ", "_")
        if "pro" in s:
            return cls.DECIMATE_PRO
        if "quadric" in s or s == "decimate":
            return cls.DECIMATE
        if "clean" in s:
            return cls.CLEAN
        try:
            return cls(s)
        except ValueError:
            return default if default is not None else cls.DECIMATE_PRO

    def __str__(self) -> str:
        return self.value


class CSGOperation(str, Enum):
    """
    Constructive Solid Geometry (CSG) & Signed Distance Field Combination Operations.

    UNION:                 Boolean Union / minimum distance (d = min(d0, d1, ...)).
    INTERSECTION:          Boolean Intersection / maximum distance (d = max(d0, d1, ...)).
    DIFFERENCE:            Boolean Difference / Cut (d = max(d0, -d1, -d2, ...)).
    SMOOTH_UNION:          Smooth polynomial blend union with blend radius k (smin).
    SMOOTH_INTERSECTION:   Smooth polynomial blend intersection with blend radius k (smax).
    SMOOTH_DIFFERENCE:     Smooth polynomial blend cut with blend radius k.
    CHAMFER_UNION:         45-degree bevel chamfered union with chamfer radius r.
    CHAMFER_DIFFERENCE:    Chamfered cut / difference with chamfer radius r.
    CHAMFER_INTERSECTION:  Chamfered intersection with chamfer radius r.
    BLEND:                 Linear morphological blend between shapes.
    ADD:                   Arithmetic sum of signed distances.
    SUBTRACT:              Arithmetic subtraction of signed distances.
    XOR:                   Symmetric difference.
    """
    UNION = "union"
    INTERSECTION = "intersection"
    DIFFERENCE = "difference"
    SMOOTH_UNION = "smooth_union"
    SMOOTH_INTERSECTION = "smooth_intersection"
    SMOOTH_DIFFERENCE = "smooth_difference"
    CHAMFER_UNION = "chamfer_union"
    CHAMFER_DIFFERENCE = "chamfer_difference"
    CHAMFER_INTERSECTION = "chamfer_intersection"
    BLEND = "blend"
    ADD = "add"
    SUBTRACT = "subtract"
    XOR = "xor"

    @classmethod
    def from_value(cls, val: Union[str, CSGOperation], default: Optional[CSGOperation] = None) -> CSGOperation:
        """Coerce string, UI label, or enum instance to CSGOperation."""
        if isinstance(val, cls):
            return val
        s = str(val).lower().strip().replace("-", "_").replace(" ", "_")
        if "smooth_union" in s or "smin" in s or "blend_union" in s:
            return cls.SMOOTH_UNION
        if "smooth_inter" in s or "smax" in s:
            return cls.SMOOTH_INTERSECTION
        if "smooth_diff" in s or "ssub" in s:
            return cls.SMOOTH_DIFFERENCE
        if "chamfer_union" in s:
            return cls.CHAMFER_UNION
        if "chamfer_diff" in s:
            return cls.CHAMFER_DIFFERENCE
        if "chamfer_inter" in s:
            return cls.CHAMFER_INTERSECTION
        if "diff" in s or "cut" in s or "sub" in s:
            return cls.DIFFERENCE
        if "inter" in s:
            return cls.INTERSECTION
        if "union" in s or "min" in s or "bool" in s:
            return cls.UNION
        if "blend" in s or "morph" in s:
            return cls.BLEND
        if "xor" in s:
            return cls.XOR
        if "add" in s:
            return cls.ADD
        try:
            return cls(s)
        except ValueError:
            return default if default is not None else cls.UNION

    def __str__(self) -> str:
        return self.value


class CavityAlgorithm(str, Enum):
    """
    Algorithm for extracting hollow spaces and internal cavity plugs.

    MANIFOLD:     Analytical B-Rep topological decomposition via Manifold3D (exact).
    LINEAR_SLICE: 1st-order linear/trapezoidal ruled-surface slicing integration (smooth).
    STEP_SLICE:   0th-order staircase slab slicing integration with micro-overlap.
    """
    MANIFOLD = "manifold"
    LINEAR_SLICE = "linear_slice"
    STEP_SLICE = "step_slice"

    # Common aliases
    EXACT = "manifold"
    LINEAR = "linear_slice"
    STEP = "step_slice"

    @classmethod
    def from_value(cls, val: Union[str, CavityAlgorithm], default: CavityAlgorithm = LINEAR_SLICE) -> CavityAlgorithm:
        """Coerce string, UI label, or enum instance to CavityAlgorithm."""
        if isinstance(val, cls):
            return val
        s = str(val).lower().strip().replace("-", "_").replace(" ", "_").replace("/", "_")
        if "manifold" in s or "exact" in s or "csg" in s or "brep" in s:
            return cls.MANIFOLD
        if "linear" in s or "smooth" in s or "loft" in s:
            return cls.LINEAR_SLICE
        if "step" in s or "staircase" in s or "slab" in s:
            return cls.STEP_SLICE
        try:
            return cls(s)
        except ValueError:
            return default

    def __str__(self) -> str:
        return self.value


class EulerOrder(str, Enum):
    """
    Euler angle rotation sequence/order.

    Supports all 12 standard Tait-Bryan and Proper Euler sequences:
      - Tait-Bryan (Cardan): XYZ, XZY, YXZ, YZX, ZXY, ZYX
      - Proper Euler: XYX, XZX, YXY, YZY, ZXZ, ZYZ

    DEFAULT is XYZ (intrinsic roll X, pitch Y, yaw Z; matrix R = Rz * Ry * Rx).
    """
    XYZ = "XYZ"
    XZY = "XZY"
    YXZ = "YXZ"
    YZX = "YZX"
    ZXY = "ZXY"
    ZYX = "ZYX"
    XYX = "XYX"
    XZX = "XZX"
    YXY = "YXY"
    YZY = "YZY"
    ZXZ = "ZXZ"
    ZYZ = "ZYZ"

    @classmethod
    def from_value(cls, val: Union[str, EulerOrder], default: Optional[EulerOrder] = None) -> EulerOrder:
        """Coerce string, UI label, or enum instance to EulerOrder."""
        if isinstance(val, cls):
            return val
        s = str(val).upper().strip()
        try:
            return cls(s)
        except ValueError:
            return default if default is not None else cls.XYZ

    def __str__(self) -> str:
        return self.value


DEFAULT_EULER_ORDER = EulerOrder.XYZ

class EvaluationPath(str, Enum):
    """
    Evaluation / execution path for geometric operations and SDFGroups.

    AUTO: Automatically selects CSG for manifold meshes, BREP for BRepObjects, or SDF if an operand is an SDF object or the op requires SDF.
    CSG:  Forces exact Manifold3D constructive solid geometry boolean evaluation.
    SDF:  Forces signed distance field voxelization and marching cubes meshing.
    BREP: Forces exact OpenCascade (OCP) Boundary Representation boolean evaluation.
    """
    AUTO = "auto"
    CSG = "csg"
    SDF = "sdf"
    BREP = "brep"

    @classmethod
    def from_value(cls, val: Union[str, EvaluationPath], default: Optional[EvaluationPath] = None) -> EvaluationPath:
        """Coerce string, UI label, or enum instance to EvaluationPath."""
        if isinstance(val, cls):
            return val
        s = str(val).lower().strip()
        if "auto" in s:
            return cls.AUTO
        if "brep" in s or "b-rep" in s or "ocp" in s or "opencascade" in s:
            return cls.BREP
        if "csg" in s or "manifold" in s or "exact" in s:
            return cls.CSG
        if "sdf" in s or "voxel" in s or "marching" in s:
            return cls.SDF
        try:
            return cls(s)
        except ValueError:
            return default if default is not None else cls.AUTO

    def __str__(self) -> str:
        return self.value


BooleanPath = EvaluationPath



__all__ = [
    "OriginMode",
    "SimplifierBackend",
    "DecimateMethod",
    "CSGOperation",
    "CavityAlgorithm",
    "EulerOrder",
    "DEFAULT_EULER_ORDER",
    "EvaluationPath",
    "BooleanPath",
]

