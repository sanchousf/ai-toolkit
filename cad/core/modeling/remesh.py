"""
3D Mesh Simplification, Decimation, and Remeshing Module.

Primary Engine:
    PyVista / VTK C++ Mesh Decimation (vtkDecimatePro & vtkQuadricDecimation)
    for high-speed, topology-preserving 2-manifold polygon reduction.

Fallback Engine:
    CustomMeshSimplifier in `remesh_custom.py` for standalone pure-Python / NumPy
    geometric operations (coplanar face clustering, Delaunay boundary re-triangulation,
    independent-set edge collapses).
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Dict, Any, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ..geometry.object import MeshObject, ObjectGroup

# 1. Detection of PyVista (VTK C++ decimation backend)
try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

from .remesh_custom import (
    CustomMeshSimplifier,
    PlanarPolygon,
    point_in_polygon_2d,
)
try:
    from ..geometry.enums import SimplifierBackend, DecimateMethod
    from ..common.progress import ProgressManager
except ImportError:
    from core.geometry.enums import SimplifierBackend, DecimateMethod
    from core.common.progress import ProgressManager

if HAS_PYVISTA:
    try:
        from vtkmodules.vtkCommonCore import vtkCommand
        import pyvista.core.filters as _pcf
        import pyvista.core.utilities.observers as _pco

        class _VTKProgressMonitor:
            """VTK algorithm observer connecting to ProgressManager."""
            active_pm: Optional[Any] = None

            def __init__(self, algorithm, message: str = "Decimating Mesh"):
                self.algorithm = algorithm
                self.message = message
                self.pm = (
                    _VTKProgressMonitor.active_pm
                    if _VTKProgressMonitor.active_pm is not None
                    else (ProgressManager.get_current() if ProgressManager is not None else None)
                )
                self._tag = None
                self._last_pct = -1

            def __enter__(self):
                if self.pm is not None and getattr(self.pm, "enabled", True):
                    self.pm.set_stage(f"PyVista: {self.message}", total=100, unit="%")

                def _on_progress(caller, event):
                    try:
                        prog = caller.GetProgress()
                        pct = int(prog * 100)
                        if pct != self._last_pct:
                            self._last_pct = pct
                            if self.pm is not None and getattr(self.pm, "enabled", True):
                                self.pm.update(completed=pct, message=f"{pct}%")
                    except Exception:
                        pass

                try:
                    self._tag = self.algorithm.AddObserver(vtkCommand.ProgressEvent, _on_progress)
                except Exception:
                    self._tag = None
                return self

            def __exit__(self, *args):
                if self._tag is not None:
                    try:
                        self.algorithm.RemoveObserver(self._tag)
                    except Exception:
                        pass
                if self.pm is not None and getattr(self.pm, "enabled", True):
                    self.pm.update(completed=100, message="100%")

        # Patch pyvista ProgressMonitor so progress_bar=True routes smoothly to ProgressManager
        _pcf.ProgressMonitor = _VTKProgressMonitor
        _pco.ProgressMonitor = _VTKProgressMonitor
    except Exception:
        pass


class MeshSimplifier:
    """
    High-performance 3D Mesh Simplifier and Remeshing Engine.

    Architecture:
    - Primary Engine: PyVista (VTK C++ DecimatePro / Quadric Decimation) provides
      ultra-fast (~15 ms) decimation while strictly preserving 2-manifold topology (0 holes).
    - Fallback Engine: CustomMeshSimplifier (`remesh_custom.py`) provides pure-Python
      coplanar clustering, hole-aware Delaunay boundary re-triangulation, and sliver cleanup.

    Supported methods:
    - DecimateMethod.DECIMATE_PRO: Progressive topology-preserving decimation (vtkDecimatePro).
    - DecimateMethod.DECIMATE: Quadric error metric decimation with volume preservation (vtkQuadricDecimation).
    - DecimateMethod.CLEAN: Point deduplication and degenerate face removal without decimation.
    """

    def __init__(
        self,
        min_edge_length: float = 0.05,
        min_triangle_area: float = 0.001,
        min_triangle_height: float = 0.01,
        coplanar_angle_deg: float = 1.0,
        coplanar_dist_tol: float = 0.02,
        collinear_angle_deg: float = 2.0,
        planar_edge_length: Optional[float] = None,
        backend: Union[SimplifierBackend, str] = SimplifierBackend.PYVISTA,
        target_reduction: float = 0.5,
        preserve_topology: bool = True,
        method: Union[DecimateMethod, str] = DecimateMethod.DECIMATE_PRO,
        feature_angle: float = 45.0,
        split_angle: float = 75.0,
    ):
        """
        Initialize the MeshSimplifier with decimation parameters and tolerances.

        Args:
            min_edge_length: Minimum edge length in mm for custom fallback or sliver threshold.
            min_triangle_area: Minimum triangle area in mm² for custom fallback.
            min_triangle_height: Minimum triangle altitude/height in mm for sliver triangle detection.
            coplanar_angle_deg: Angle tolerance in degrees to consider adjacent faces coplanar.
            coplanar_dist_tol: Distance tolerance in mm to plane for coplanar face merging.
            collinear_angle_deg: Angle tolerance in degrees to merge consecutive collinear boundary edges.
            planar_edge_length: Optional maximum edge length along flat regions.
            backend: Decimation backend engine: SimplifierBackend.PYVISTA or SimplifierBackend.CUSTOM.
            target_reduction: Target decimation reduction ratio [0.0, 1.0) (default 0.5 = 50% fewer faces).
            preserve_topology: If True, strictly preserve 2-manifold topology (no holes or splits).
            method: Decimation algorithm: DecimateMethod.DECIMATE_PRO or DecimateMethod.DECIMATE.
            feature_angle: Feature edge preservation angle in degrees for decimate_pro.
            split_angle: Splitting angle in degrees for decimate_pro.
        """
        self.min_edge_length = float(min_edge_length)
        self.min_triangle_area = float(min_triangle_area)
        self.min_triangle_height = float(min_triangle_height)
        self.coplanar_angle_deg = float(coplanar_angle_deg)
        self.coplanar_dist_tol = float(coplanar_dist_tol)
        self.collinear_angle_deg = float(collinear_angle_deg)
        self.planar_edge_length = float(planar_edge_length) if planar_edge_length is not None else None

        self.backend: SimplifierBackend = SimplifierBackend.from_value(backend)
        self.target_reduction = float(target_reduction)
        self.preserve_topology = bool(preserve_topology)
        self.method: DecimateMethod = DecimateMethod.from_value(method)
        self.feature_angle = float(feature_angle)
        self.split_angle = float(split_angle)

        # Standalone custom fallback instance
        self._custom = CustomMeshSimplifier(
            min_edge_length=self.min_edge_length,
            min_triangle_area=self.min_triangle_area,
            min_triangle_height=self.min_triangle_height,
            coplanar_angle_deg=self.coplanar_angle_deg,
            coplanar_dist_tol=self.coplanar_dist_tol,
            collinear_angle_deg=self.collinear_angle_deg,
            planar_edge_length=self.planar_edge_length,
        )

    # =========================================================================
    # 1. Main Simplification Pipeline
    # =========================================================================

    def simplify(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        target_reduction: Optional[float] = None,
        min_edge_length: Optional[float] = None,
        min_triangle_area: Optional[float] = None,
        preserve_topology: Optional[bool] = None,
        method: Optional[Union[DecimateMethod, str]] = None,
        feature_angle: Optional[float] = None,
        split_angle: Optional[float] = None,
        verbose: bool = False,
        progress: Optional[Any] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simplify 3D triangular mesh (vertices, faces) using the primary PyVista
        engine, with automatic fallback to CustomMeshSimplifier if PyVista is
        unavailable or if backend=SimplifierBackend.CUSTOM.

        Args:
            vertices: (V, 3) float array of vertex coordinates.
            faces: (F, 3) int array of triangular face indices.
            target_reduction: Optional override for fraction of faces to reduce (0.0 to 1.0).
            min_edge_length: Optional override for edge collapse threshold.
            min_triangle_area: Optional override for triangle area collapse threshold.
            preserve_topology: If True, strictly preserve 2-manifold topology (no holes).
            method: DecimateMethod.DECIMATE_PRO or DecimateMethod.DECIMATE.
            feature_angle: Feature preservation angle in degrees.
            split_angle: Split angle in degrees.
            verbose: If True, prints diagnostic progress.
            progress: Optional ProgressManager instance for real-time progress visualization.

        Returns:
            Tuple of (simplified_vertices, simplified_faces).
        """
        if len(vertices) == 0 or len(faces) == 0:
            return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)

        # Fast path: Minimal primitive meshes (e.g. 12-face cube) are already minimal
        if len(faces) <= 12 and target_reduction is None:
            return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)

        pm = progress if progress is not None else (ProgressManager.get_current() if ProgressManager is not None else None)
        show_prog = pm is not None and getattr(pm, "enabled", True)

        # 1. Try PyVista backend if available and selected
        use_pyvista = (self.backend == SimplifierBackend.PYVISTA or self.backend == SimplifierBackend.AUTO) and HAS_PYVISTA

        if use_pyvista:
            if HAS_PYVISTA and "_VTKProgressMonitor" in globals():
                _VTKProgressMonitor.active_pm = pm
            try:
                verts_in = np.asarray(vertices, dtype=np.float32)
                faces_in = np.asarray(faces, dtype=np.int32)

                # PyVista PolyData expects faces formatted as [3, v0, v1, v2, 3, v3, v4, v5, ...]
                pv_faces = np.column_stack([np.full(len(faces_in), 3, dtype=np.int32), faces_in]).ravel()
                mesh = pv.PolyData(verts_in, pv_faces)

                if not mesh.is_all_triangles:
                    mesh = mesh.triangulate()

                red = target_reduction if target_reduction is not None else self.target_reduction
                red = max(0.0, min(0.98, float(red)))

                act_method = DecimateMethod.from_value(method) if method is not None else self.method
                act_pres_topo = preserve_topology if preserve_topology is not None else self.preserve_topology
                act_feat_ang = feature_angle if feature_angle is not None else self.feature_angle
                act_split_ang = split_angle if split_angle is not None else self.split_angle

                if red > 0.0 and mesh.n_faces > 12:
                    if show_prog:
                        pm.set_stage(f"PyVista: Decimating mesh ({mesh.n_faces:,} faces)", total=100, unit="%")
                    if act_method == DecimateMethod.DECIMATE_PRO:
                        dec = mesh.decimate_pro(
                            reduction=red,
                            preserve_topology=act_pres_topo,
                            feature_angle=act_feat_ang,
                            split_angle=act_split_ang,
                            progress_bar=show_prog,
                        )
                    elif act_method == DecimateMethod.DECIMATE:
                        dec = mesh.decimate(
                            target_reduction=red,
                            volume_preservation=True,
                            progress_bar=show_prog,
                        )
                    else:
                        dec = mesh
                else:
                    dec = mesh

                # Clean isolated/duplicate vertices and enforce triangular faces
                dec = dec.clean(tolerance=1e-5, inplace=False)
                if not dec.is_all_triangles:
                    dec = dec.triangulate()

                out_v = np.asarray(dec.points, dtype=np.float32)
                if hasattr(dec, "regular_faces") and dec.regular_faces is not None:
                    out_f = dec.regular_faces.astype(np.int32)
                elif len(dec.faces) % 4 == 0:
                    out_f = dec.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
                else:
                    raw = dec.faces
                    idx = 0
                    f_list = []
                    while idx < len(raw):
                        n = raw[idx]
                        if n == 3:
                            f_list.append([raw[idx + 1], raw[idx + 2], raw[idx + 3]])
                        idx += n + 1
                    out_f = np.array(f_list, dtype=np.int32)

                if len(out_f) > 0 and len(out_v) > 0:
                    if show_prog:
                        pm.update(completed=100, message=f"Decimated: {len(faces):,} -> {len(out_f):,} faces")
                    if verbose:
                        print(f"[MeshSimplifier] PyVista ({act_method.value}): {len(faces)} -> {len(out_f)} faces")
                    return out_v, out_f

            except Exception as e:
                if verbose:
                    print(f"[MeshSimplifier] PyVista warning: {e}. Falling back to custom engine.")
            finally:
                if HAS_PYVISTA and "_VTKProgressMonitor" in globals():
                    _VTKProgressMonitor.active_pm = None

        # 2. Fallback to CustomMeshSimplifier
        return self._custom.simplify(
            vertices,
            faces,
            min_edge_length=min_edge_length if min_edge_length is not None else self.min_edge_length,
            min_triangle_area=min_triangle_area if min_triangle_area is not None else self.min_triangle_area,
            verbose=verbose,
            progress=pm,
            **kwargs,
        )

    @classmethod
    def simplify_mesh(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        target_reduction: float = 0.5,
        backend: Union[SimplifierBackend, str] = SimplifierBackend.PYVISTA,
        preserve_topology: bool = True,
        progress: Optional[Any] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience class method to simplify a mesh."""
        simplifier = cls(
            target_reduction=target_reduction,
            backend=backend,
            preserve_topology=preserve_topology,
            **kwargs,
        )
        return simplifier.simplify(vertices, faces, progress=progress, **kwargs)

    # =========================================================================
    # 2. MeshObject & Scene Graph Integration
    # =========================================================================

    def simplify_object(
        self,
        mesh_obj: Optional[MeshObject],
        inplace: bool = True,
        **kwargs,
    ) -> Optional[MeshObject]:
        """Simplify a MeshObject instance."""
        if mesh_obj is None:
            return None

        verts = mesh_obj.vertices
        faces = mesh_obj.faces

        if len(verts) == 0 or len(faces) == 0:
            return mesh_obj

        new_v, new_f = self.simplify(verts, faces, **kwargs)

        target = mesh_obj if inplace else copy.deepcopy(mesh_obj)
        target._vertices = new_v
        target._faces = new_f
        target._mesh_cached = True
        if hasattr(target, "recompute_normals"):
            target.recompute_normals()

        return target

    def simplify_group(
        self,
        group: Optional[ObjectGroup],
        inplace: bool = True,
        **kwargs,
    ) -> Optional[ObjectGroup]:
        """Recursively simplify all mesh objects within an ObjectGroup container."""
        if group is None or not hasattr(group, "children"):
            return group

        for child in group.children:
            if hasattr(child, "children") and len(child.children) > 0:
                self.simplify_group(child, inplace=inplace, **kwargs)
            elif hasattr(child, "_vertices") and hasattr(child, "_faces"):
                self.simplify_object(child, inplace=inplace, **kwargs)

        return group

    # =========================================================================
    # 3. Dedicated Planar & Edge Operations (Delegated to Custom/PyVista)
    # =========================================================================

    def merge_flat_surfaces(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        angle_tol_deg: Optional[float] = None,
        dist_tol: Optional[float] = None,
        collinear_tol_deg: Optional[float] = None,
        triangulate: bool = True,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merge flat surfaces with multiple polygons into bigger polygons.
        Delegates to CustomMeshSimplifier for conforming Delaunay planar re-triangulation.
        """
        return self._custom.merge_flat_surfaces(
            vertices,
            faces,
            angle_tol_deg=angle_tol_deg,
            dist_tol=dist_tol,
            collinear_tol_deg=collinear_tol_deg,
            triangulate=triangulate,
            verbose=verbose,
        )

    def merge_small_edges(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_edge_length: Optional[float] = None,
        planar_edge_length: Optional[float] = None,
        max_iterations: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merge small edges shorter than threshold into a single vertex.
        Delegates to CustomMeshSimplifier.
        """
        return self._custom.merge_small_edges(
            vertices,
            faces,
            min_edge_length=min_edge_length,
            planar_edge_length=planar_edge_length,
            max_iterations=max_iterations,
        )

    def merge_small_triangles(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_area: Optional[float] = None,
        min_height: Optional[float] = None,
        max_iterations: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merge small and sliver/needle triangles into an edge.
        Delegates to CustomMeshSimplifier.
        """
        return self._custom.merge_small_triangles(
            vertices,
            faces,
            min_area=min_area,
            min_height=min_height,
            max_iterations=max_iterations,
        )

    def extract_planar_polygons(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        angle_tol_deg: Optional[float] = None,
        dist_tol: Optional[float] = None,
        collinear_tol_deg: Optional[float] = None,
    ) -> List[PlanarPolygon]:
        """
        Extract planar regions as high-level PlanarPolygon instances with outer and hole loops.
        Delegates to CustomMeshSimplifier.
        """
        return self._custom.extract_planar_polygons(
            vertices,
            faces,
            angle_tol_deg=angle_tol_deg,
            dist_tol=dist_tol,
            collinear_tol_deg=collinear_tol_deg,
        )

    @staticmethod
    def clean_mesh(vertices: np.ndarray, faces: np.ndarray, tolerance: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
        """Remove unreferenced vertices, duplicate faces, and degenerate faces."""
        if len(vertices) == 0 or len(faces) == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

        if HAS_PYVISTA:
            try:
                v_in = np.asarray(vertices, dtype=np.float32)
                f_in = np.asarray(faces, dtype=np.int32)
                pv_f = np.column_stack([np.full(len(f_in), 3, dtype=np.int32), f_in]).ravel()
                m = pv.PolyData(v_in, pv_f).clean(tolerance=tolerance, inplace=False)
                if not m.is_all_triangles:
                    m = m.triangulate()
                out_v = np.asarray(m.points, dtype=np.float32)
                if hasattr(m, "regular_faces") and m.regular_faces is not None:
                    out_f = m.regular_faces.astype(np.int32)
                else:
                    out_f = m.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
                return out_v, out_f
            except Exception:
                pass

        return CustomMeshSimplifier.clean_mesh(vertices, faces)

    def __getattr__(self, name: str) -> Any:
        """Delegate any unhandled attributes or internal geometric helpers to CustomMeshSimplifier."""
        if "_custom" in self.__dict__:
            return getattr(self.__dict__["_custom"], name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @staticmethod
    def _remove_duplicate_faces(faces: np.ndarray) -> np.ndarray:
        return CustomMeshSimplifier._remove_duplicate_faces(faces)

    @staticmethod
    def _compute_face_planes(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return CustomMeshSimplifier._compute_face_planes(vertices, faces)

    @staticmethod
    def _cluster_coplanar_faces(*args, **kwargs) -> Any:
        return CustomMeshSimplifier._cluster_coplanar_faces(*args, **kwargs)


# Convenience Aliases
MeshRemesher = MeshSimplifier
RemeshHelper = MeshSimplifier

simplify_mesh = MeshSimplifier.simplify_mesh


__all__ = [
    "MeshSimplifier",
    "CustomMeshSimplifier",
    "SimplifierBackend",
    "DecimateMethod",
    "MeshRemesher",
    "RemeshHelper",
    "PlanarPolygon",
    "simplify_mesh",
    "point_in_polygon_2d",
    "HAS_PYVISTA",
]
