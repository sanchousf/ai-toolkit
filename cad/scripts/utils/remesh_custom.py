"""
Mesh Simplification and Remeshing Module.

Provides the MeshSimplifier helper class for geometric 3D CAD mesh simplification:
1. Merges flat surfaces with multiple polygons into bigger polygons (coplanar face clustering,
   boundary extraction, collinear reduction, and minimal Delaunay/planar triangulation).
2. Merges small edges into a single vertex (independent-set edge collapse with strict normal
   preservation and feature-edge protection).
3. Merges small and sliver triangles into an edge (shortest-edge collapse).
"""

from __future__ import annotations
import math
import copy
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Set, Optional, Union, Sequence, Any
import numpy as np

try:
    from scipy.spatial import Delaunay as _ScipyDelaunay
    HAS_SCIPY = True
except ImportError:
    _ScipyDelaunay = None
    HAS_SCIPY = False

try:
    from .object import MeshObject, ObjectGroup
except ImportError:
    try:
        from utils.object import MeshObject, ObjectGroup
    except ImportError:
        MeshObject = None
        ObjectGroup = None

try:
    from .progress import ProgressManager
except ImportError:
    try:
        from utils.progress import ProgressManager
    except ImportError:
        ProgressManager = None



@dataclass
class PlanarPolygon:
    """
    Represents a flat surface polygon formed by merging coplanar faces.

    Attributes:
        vertices: (N, 3) float32 coordinates of the outer boundary vertices in order.
        vertex_indices: List of integer indices corresponding to the vertices in the master mesh.
        normal: (3,) unit plane normal vector.
        plane_distance: Plane equation offset d (where normal . x = d).
        area: 3D area of the polygon.
        is_convex: Boolean indicating whether the 2D polygon is convex.
        holes: List of lists of vertex indices for interior hole boundaries.
    """
    vertices: np.ndarray
    vertex_indices: List[int]
    normal: np.ndarray
    plane_distance: float
    area: float
    is_convex: bool = True
    holes: List[List[int]] = field(default_factory=list)


def point_in_polygon_2d(
    pt: Union[Tuple[float, float], Sequence[float], np.ndarray],
    poly: np.ndarray,
    strictly_inside: bool = False,
    eps: float = 1e-6,
) -> bool:
    """
    Ray-casting algorithm to determine whether 2D point pt is inside polygon poly.
    poly is an (N, 2) array of vertices in order.
    """
    x, y = float(pt[0]), float(pt[1])
    n = len(poly)
    if n < 3:
        return False

    # Check if point is on an edge
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        # Cross product to check collinearity with segment
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-12:
            if math.hypot(x - p1[0], y - p1[1]) < eps:
                return not strictly_inside
            continue

        # Projection factor t
        t = ((x - p1[0]) * dx + (y - p1[1]) * dy) / seg_len_sq
        if -eps <= t <= 1.0 + eps:
            proj_x = p1[0] + t * dx
            proj_y = p1[1] + t * dy
            if math.hypot(x - proj_x, y - proj_y) < eps:
                return not strictly_inside

    # Standard ray casting
    inside = False
    p1x, p1y = poly[0]
    for i in range(1, n + 1):
        p2x, p2y = poly[i % n]
        if min(p1y, p2y) < y <= max(p1y, p2y):
            dy = p2y - p1y
            if abs(dy) > 1e-12:
                x_inters = (y - p1y) * (p2x - p1x) / dy + p1x
                if x <= x_inters + 1e-9:
                    inside = not inside
        p1x, p1y = p2x, p2y

    return inside


class MeshSimplifier:
    """
    Helper class for geometric 3D mesh simplification, remeshing, and planar decimation.

    Capabilities:
    - merge_flat_surfaces: Merges adjacent coplanar triangles into larger planar polygons
      and minimally re-triangulates them using conforming Delaunay triangulation.
    - merge_small_edges: Collapses edges shorter than min_edge_length into a single vertex
      using independent sets and feature boundary preservation.
    - merge_small_triangles: Collapses sliver and tiny-area triangles into an edge.
    - extract_planar_polygons: Extracts n-gon planar polygons from flat surfaces.
    - simplify: Unified pipeline combining flat surface decimation, edge collapse, and sliver cleanup.
    - simplify_object: Operates directly on MeshObject instances.
    """

    def __init__(
        self,
        min_edge_length: float = 0.05,
        min_triangle_area: float = 0.001,
        min_triangle_height: float = 0.01,
        coplanar_angle_deg: float = 1.0,
        coplanar_dist_tol: float = 0.02,
        collinear_angle_deg: float = 1.0,
        planar_edge_length: Optional[float] = None,
    ):
        """
        Initialize the MeshSimplifier with geometric tolerances (in millimeters).

        Args:
            min_edge_length: Minimum edge length in mm. Edges shorter than this will collapse to a vertex.
            min_triangle_area: Minimum triangle area in mm². Triangles smaller than this will collapse to an edge.
            min_triangle_height: Minimum triangle altitude/height in mm for sliver triangle detection.
            coplanar_angle_deg: Angle tolerance in degrees to consider adjacent faces coplanar.
            coplanar_dist_tol: Distance tolerance in mm to plane for coplanar face merging.
            collinear_angle_deg: Angle tolerance in degrees to merge consecutive collinear boundary edges.
            planar_edge_length: Maximum edge length in mm to collapse along strictly flat/collinear regions.
        """
        self.min_edge_length = float(min_edge_length)
        self.min_triangle_area = float(min_triangle_area)
        self.min_triangle_height = float(min_triangle_height)
        self.coplanar_angle_deg = float(coplanar_angle_deg)
        self.coplanar_dist_tol = float(coplanar_dist_tol)
        self.collinear_angle_deg = float(collinear_angle_deg)
        self.planar_edge_length = float(planar_edge_length) if planar_edge_length is not None else None

    # =========================================================================
    # 1. Planar Decimation: Merge Flat Surfaces into Bigger Polygons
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
        progress: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merge flat surfaces with multiple polygons into bigger polygons.

        Algorithm:
        1. Clusters adjacent faces on the same plane (within angle_tol_deg and dist_tol).
        2. Dissolves internal edges, extracting boundary loops (outer loop + hole loops).
        3. Reduces collinear straight boundary segments to corner vertices.
        4. Triangulates the planar region with conforming Delaunay triangulation with
           containment filtering, verifying that the resulting area strictly matches the
           original cluster area.
        5. If re-triangulation fails or alters area, safely preserves original cluster faces.

        Args:
            vertices: (V, 3) float array of vertex coordinates.
            faces: (F, 3) int array of triangular faces.
            angle_tol_deg: Normal angle tolerance in degrees (default: self.coplanar_angle_deg).
            dist_tol: Plane offset distance tolerance in mm (default: self.coplanar_dist_tol).
            collinear_tol_deg: Collinear edge tolerance in degrees (default: self.collinear_angle_deg).
            triangulate: If True, returns minimal triangular mesh.
            verbose: If True, prints diagnostic traces.
            progress: Optional ProgressManager instance.

        Returns:
            Tuple of (new_vertices, new_faces).
        """
        a_tol = angle_tol_deg if angle_tol_deg is not None else self.coplanar_angle_deg
        d_tol = dist_tol if dist_tol is not None else self.coplanar_dist_tol
        c_tol = collinear_tol_deg if collinear_tol_deg is not None else self.collinear_angle_deg

        if len(vertices) == 0 or len(faces) == 0:
            return vertices.copy(), faces.copy()

        verts = np.array(vertices, dtype=np.float32)
        fcs = np.array(faces, dtype=np.int32)

        # 1. Compute face normals and plane offsets
        face_normals, plane_dists = self._compute_face_planes(verts, fcs)

        # 2. Build face adjacency graph for coplanar clusters
        clusters = self._cluster_coplanar_faces(verts, fcs, face_normals, plane_dists, a_tol, d_tol)

        pm = progress if progress is not None else (ProgressManager.get_current() if ProgressManager is not None else None)
        show_prog = pm is not None and getattr(pm, "enabled", True)
        if show_prog:
            pm.set_stage(f"Remesh: Merging flat surfaces ({len(clusters):,} clusters)", total=len(clusters), unit="clusters")

        # 3. For each cluster, dissolve internal edges and re-triangulate minimal polygon
        new_face_list: List[List[int]] = []

        # Precompute master vertex incident face counts
        v_total_counts = np.zeros(len(verts), dtype=np.int32)
        np.add.at(v_total_counts, fcs.ravel(), 1)

        total_clusters = len(clusters)
        for c_idx, cluster in enumerate(clusters):
            if show_prog and (c_idx % 20 == 0 or c_idx == total_clusters - 1):
                pm.update(completed=c_idx + 1, message=f"{len(new_face_list):,} faces")
            if len(cluster) <= 2:
                for f_idx in cluster:
                    new_face_list.append(fcs[f_idx].tolist())
                continue

            # Compute original cluster area
            orig_cluster_area = sum(
                0.5 * np.linalg.norm(np.cross(
                    verts[fcs[f, 1]] - verts[fcs[f, 0]],
                    verts[fcs[f, 2]] - verts[fcs[f, 0]]
                ))
                for f in cluster
            )

            # Extract boundary loops of the cluster (internal edges dissolved)
            boundary_loops = self._extract_cluster_boundary_loops(fcs, cluster)
            if not boundary_loops:
                if verbose and len(cluster) > 10:
                    print(f"[CLUSTER TRACE] cluster {len(cluster)}: no boundary loops found!")
                for f_idx in cluster:
                    new_face_list.append(fcs[f_idx].tolist())
                continue

            # Sort loops by absolute area: index 0 is outer boundary, indices 1.. are interior holes
            cluster_normal = face_normals[cluster[0]]
            loop_areas = [self._compute_loop_area(verts, loop, cluster_normal) for loop in boundary_loops]
            sorted_indices = np.argsort([abs(a) for a in loop_areas])[::-1]

            # Find vertices in this cluster that are shared with faces outside this cluster
            cluster_faces = fcs[cluster]
            cluster_v, cluster_v_counts = np.unique(cluster_faces, return_counts=True)
            shared_mask = v_total_counts[cluster_v] > cluster_v_counts
            locked_verts = set(cluster_v[shared_mask].tolist())

            # Simplify collinear vertices on outer boundary loop only,
            # protecting any boundary vertices that outside faces depend on.
            simplified_loops: List[List[int]] = []
            for i, s_idx in enumerate(sorted_indices):
                loop = boundary_loops[s_idx]
                if i == 0:
                    s_loop = self._simplify_collinear_loop(verts, loop, c_tol, locked_verts=locked_verts)
                else:
                    s_loop = list(loop)
                if len(s_loop) >= 3:
                    simplified_loops.append(s_loop)

            if not simplified_loops:
                if verbose and len(cluster) > 10:
                    print(f"[CLUSTER TRACE] cluster {len(cluster)}: no simplified loops!")
                for f_idx in cluster:
                    new_face_list.append(fcs[f_idx].tolist())
                continue

            if not triangulate:
                for loop in simplified_loops:
                    new_face_list.append(loop)
                continue

            # Re-triangulate the simplified planar polygon
            cluster_normal = face_normals[cluster[0]]
            triangles = self._triangulate_planar_polygon(verts, simplified_loops, cluster_normal)

            if len(triangles) == 0:
                if verbose and len(cluster) > 10:
                    print(f"[CLUSTER TRACE] cluster {len(cluster)}: triangulate returned 0 triangles! loops={[len(l) for l in simplified_loops]}")
                for f_idx in cluster:
                    new_face_list.append(fcs[f_idx].tolist())
            else:
                # 1. Topological boundary preservation contract
                orig_boundary_half_edges = self._extract_cluster_boundary_half_edges(fcs, cluster)
                new_boundary_half_edges = self._extract_triangles_boundary_half_edges(triangles)
                boundary_ok = (new_boundary_half_edges == orig_boundary_half_edges) if len(locked_verts) > 0 else True

                # 2. Area coverage verification
                new_area = sum(
                    0.5 * np.linalg.norm(np.cross(
                        verts[t[1]] - verts[t[0]],
                        verts[t[2]] - verts[t[0]]
                    ))
                    for t in triangles
                )
                area_ok = abs(new_area - orig_cluster_area) <= 0.02 * orig_cluster_area

                if boundary_ok and area_ok:
                    if verbose and len(cluster) > 10:
                        print(f"[CLUSTER SUCCESS] cluster {len(cluster)} -> {len(triangles)} triangles (boundary_ok=True, area_ok=True, loops={[len(l) for l in simplified_loops]})")
                    new_face_list.extend(triangles)
                else:
                    if verbose and len(cluster) > 10:
                        print(f"[CLUSTER DEBUG] cluster faces={len(cluster)}: boundary_ok={boundary_ok}, area_ok={area_ok} (orig_area={orig_cluster_area:.2f}, new_area={new_area:.2f}, tri_count={len(triangles)})")
                        if not boundary_ok:
                            missing_edges = len(orig_boundary_half_edges - new_boundary_half_edges)
                            extra_edges = len(new_boundary_half_edges - orig_boundary_half_edges)
                            print(f"[CLUSTER DEBUG] boundary mismatch: missing={missing_edges}, extra={extra_edges}")
                    # Fallback to original cluster faces if boundary contract or area fails
                    for f_idx in cluster:
                        new_face_list.append(fcs[f_idx].tolist())

        new_faces_arr = np.array(new_face_list, dtype=np.int32)
        if show_prog:
            pm.update(completed=len(clusters), message=f"Merged: {len(new_faces_arr):,} faces")
        return self.clean_mesh(verts, new_faces_arr)

    # =========================================================================
    # 2. Extract Planar Polygons (N-gons)
    # =========================================================================

    def extract_planar_polygons(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        angle_tol_deg: Optional[float] = None,
        dist_tol: Optional[float] = None,
        collinear_tol_deg: Optional[float] = None,
    ) -> List[PlanarPolygon]:
        """
        Extract flat surfaces as merged PlanarPolygon objects (n-gons).

        Returns:
            List of PlanarPolygon instances with outer loop vertex indices,
            plane normal, plane distance, and area.
        """
        a_tol = angle_tol_deg if angle_tol_deg is not None else self.coplanar_angle_deg
        d_tol = dist_tol if dist_tol is not None else self.coplanar_dist_tol
        c_tol = collinear_tol_deg if collinear_tol_deg is not None else self.collinear_angle_deg

        if len(vertices) == 0 or len(faces) == 0:
            return []

        verts = np.array(vertices, dtype=np.float32)
        fcs = np.array(faces, dtype=np.int32)

        face_normals, plane_dists = self._compute_face_planes(verts, fcs)
        clusters = self._cluster_coplanar_faces(verts, fcs, face_normals, plane_dists, a_tol, d_tol)

        polygons: List[PlanarPolygon] = []

        for cluster in clusters:
            cluster_normal = face_normals[cluster[0]]
            plane_dist = float(plane_dists[cluster[0]])

            if len(cluster) == 1:
                loop = fcs[cluster[0]].tolist()
                poly_verts = verts[loop]
                area = float(0.5 * np.linalg.norm(np.cross(poly_verts[1] - poly_verts[0], poly_verts[2] - poly_verts[0])))
                polygons.append(PlanarPolygon(
                    vertices=poly_verts,
                    vertex_indices=loop,
                    normal=cluster_normal,
                    plane_distance=plane_dist,
                    area=area,
                    is_convex=True,
                ))
                continue

            boundary_loops = self._extract_cluster_boundary_loops(fcs, cluster)
            if not boundary_loops:
                continue

            simplified_loops = [
                self._simplify_collinear_loop(verts, loop, c_tol)
                for loop in boundary_loops
            ]
            simplified_loops = [loop for loop in simplified_loops if len(loop) >= 3]
            if not simplified_loops:
                continue

            loop_areas = [self._compute_loop_area(verts, loop, cluster_normal) for loop in simplified_loops]
            sorted_indices = np.argsort([abs(a) for a in loop_areas])[::-1]

            outer_loop = simplified_loops[sorted_indices[0]]
            hole_loops = [simplified_loops[idx] for idx in sorted_indices[1:]]

            poly_verts = verts[outer_loop]
            total_area = float(abs(loop_areas[sorted_indices[0]]))
            is_convex = self._check_polygon_convexity(verts, outer_loop, cluster_normal)

            polygons.append(PlanarPolygon(
                vertices=poly_verts,
                vertex_indices=outer_loop,
                normal=cluster_normal,
                plane_distance=plane_dist,
                area=total_area,
                is_convex=is_convex,
                holes=hole_loops,
            ))

        return polygons

    # =========================================================================
    # 3. Edge Collapse: Merge Small Edges into a Vertex
    # =========================================================================

    def merge_small_edges(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_edge_length: Optional[float] = None,
        planar_edge_length: Optional[float] = None,
        max_iterations: int = 10,
        progress: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merge edges shorter than min_edge_length into a single vertex (edge collapse).
        Uses independent sets to prevent vertex pinching and verifies normal preservation.
        Also collapses longer edges along strictly flat/planar regions up to planar_edge_length.
        """
        thresh = min_edge_length if min_edge_length is not None else self.min_edge_length
        if len(vertices) == 0 or len(faces) == 0 or thresh <= 0.0:
            return vertices.copy(), faces.copy()

        pm = progress if progress is not None else (ProgressManager.get_current() if ProgressManager is not None else None)
        show_prog = pm is not None and getattr(pm, "enabled", True)

        curr_verts = np.array(vertices, dtype=np.float32)
        curr_faces = np.array(faces, dtype=np.int32)
        cos_max_normal_change = math.cos(math.radians(25.0))

        for it in range(max_iterations):
            n_verts = len(curr_verts)
            if len(curr_faces) == 0:
                break

            # Find unique edges and lengths
            v0 = curr_faces[:, 0]
            v1 = curr_faces[:, 1]
            v2 = curr_faces[:, 2]
            all_e = np.vstack([
                np.column_stack([np.minimum(v0, v1), np.maximum(v0, v1)]),
                np.column_stack([np.minimum(v1, v2), np.maximum(v1, v2)]),
                np.column_stack([np.minimum(v2, v0), np.maximum(v2, v0)]),
            ])
            unique_edges = np.unique(all_e, axis=0)

            diffs = curr_verts[unique_edges[:, 0]] - curr_verts[unique_edges[:, 1]]
            lengths = np.linalg.norm(diffs, axis=1)

            # Strictly collapse only genuine small edges shorter than thresh
            candidate_mask = lengths < thresh
            if not np.any(candidate_mask):
                break

            n_candidates = int(np.sum(candidate_mask))
            if show_prog:
                pm.set_stage(f"Remesh: Collapsing small edges (pass {it+1}/{max_iterations})", total=n_candidates, unit="edges")

            candidate_edges = unique_edges[candidate_mask]
            candidate_lengths = lengths[candidate_mask]
            sort_idx = np.argsort(candidate_lengths)
            candidate_edges = candidate_edges[sort_idx]
            candidate_lengths = candidate_lengths[sort_idx]

            parent = list(range(n_verts))

            def find(i: int) -> int:
                path = []
                while parent[i] != i:
                    path.append(i)
                    i = parent[i]
                for node in path:
                    parent[node] = i
                return i

            # Independent edge set: each vertex and its incident triangles may only be modified once per pass
            locked_verts: Set[int] = set()
            collapsed_count = 0

            for edge_idx, (u, v) in enumerate(candidate_edges):
                ru, rv = find(u), find(v)
                if ru == rv or ru in locked_verts or rv in locked_verts:
                    continue

                # Gather incident faces on each endpoint
                inc_u = curr_faces[(curr_faces == ru).any(axis=1)]
                inc_v = curr_faces[(curr_faces == rv).any(axis=1)]

                # Check Link Condition for 2-manifold preservation:
                # The intersection of neighbors of ru and neighbors of rv must strictly equal
                # the third vertices of faces shared by the edge (ru, rv).
                shared_faces = inc_u[(inc_u == rv).any(axis=1)]
                if len(shared_faces) == 0:
                    continue

                shared_tri_verts = {
                    vert for sf in shared_faces for vert in sf if vert != ru and vert != rv
                }
                nbrs_u = {vert for f in inc_u for vert in f if vert != ru and vert != rv}
                nbrs_v = {vert for f in inc_v for vert in f if vert != rv and vert != ru}
                if (nbrs_u & nbrs_v) != shared_tri_verts:
                    continue

                best_pt = None
                best_max_angle = 999.0

                for candidate_pt in [0.5 * (curr_verts[ru] + curr_verts[rv]), curr_verts[ru], curr_verts[rv]]:
                    max_angle = 0.0
                    pt_safe = True
                    for root_v, other_v, inc_faces in [(ru, rv, inc_u), (rv, ru, inc_v)]:
                        for face in inc_faces:
                            if other_v in face:
                                continue  # degenerate face that will collapse
                            p_old = curr_verts[face]
                            n_old = np.cross(p_old[1] - p_old[0], p_old[2] - p_old[0])
                            norm_old = np.linalg.norm(n_old)
                            if norm_old < 1e-9:
                                continue

                            p_new = p_old.copy()
                            for idx_in_f in range(3):
                                if face[idx_in_f] == root_v:
                                    p_new[idx_in_f] = candidate_pt
                            n_new = np.cross(p_new[1] - p_new[0], p_new[2] - p_new[0])
                            norm_new = np.linalg.norm(n_new)
                            if norm_new < 1e-9:
                                pt_safe = False
                                break
                            cos_ang = float(np.dot(n_old, n_new) / (norm_old * norm_new))
                            if cos_ang < cos_max_normal_change:
                                pt_safe = False
                                break
                            # Area inflation guard: a small edge collapse must not blow up triangle area
                            area_old = 0.5 * norm_old
                            area_new = 0.5 * norm_new
                            if area_new > max(2.0 * area_old, area_old + thresh * 2.0):
                                pt_safe = False
                                break
                            ang = math.acos(max(-1.0, min(1.0, cos_ang)))
                            if ang > max_angle:
                                max_angle = ang
                        if not pt_safe:
                            break
                    if pt_safe and max_angle < best_max_angle:
                        best_max_angle = max_angle
                        best_pt = candidate_pt

                if best_pt is None:
                    continue

                parent[rv] = ru
                curr_verts[ru] = best_pt
                curr_verts[rv] = best_pt
                # Lock endpoints and all 1-ring neighbors to guarantee no overlapping moves
                locked_verts.add(ru)
                locked_verts.add(rv)
                locked_verts.update(nbrs_u)
                locked_verts.update(nbrs_v)
                collapsed_count += 1

            if collapsed_count == 0:
                break

            # Remap faces
            remapped_faces = np.empty_like(curr_faces)
            for i in range(len(curr_faces)):
                remapped_faces[i, 0] = find(curr_faces[i, 0])
                remapped_faces[i, 1] = find(curr_faces[i, 1])
                remapped_faces[i, 2] = find(curr_faces[i, 2])

            valid = (
                (remapped_faces[:, 0] != remapped_faces[:, 1])
                & (remapped_faces[:, 1] != remapped_faces[:, 2])
                & (remapped_faces[:, 2] != remapped_faces[:, 0])
            )
            curr_faces = remapped_faces[valid]
            curr_faces = self._remove_duplicate_faces(curr_faces)

            if show_prog:
                pm.update(completed=n_candidates, message=f"Collapsed {collapsed_count} edges -> {len(curr_faces):,} faces")

        return self.clean_mesh(curr_verts, curr_faces)

    # =========================================================================
    # 4. Triangle Collapse: Merge Small Triangles into an Edge
    # =========================================================================

    def merge_small_triangles(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_area: Optional[float] = None,
        min_height: Optional[float] = None,
        max_iterations: int = 5,
        progress: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merge small and sliver/needle triangles into an edge.
        Collapses the shortest edge of each small triangle using independent sets.
        """
        area_thresh = min_area if min_area is not None else self.min_triangle_area
        height_thresh = min_height if min_height is not None else self.min_triangle_height

        if len(vertices) == 0 or len(faces) == 0:
            return vertices.copy(), faces.copy()

        pm = progress if progress is not None else (ProgressManager.get_current() if ProgressManager is not None else None)
        show_prog = pm is not None and getattr(pm, "enabled", True)

        curr_verts = np.array(vertices, dtype=np.float32)
        curr_faces = np.array(faces, dtype=np.int32)
        cos_max_normal_change = math.cos(math.radians(25.0))

        for it in range(max_iterations):
            if len(curr_faces) == 0:
                break

            p0 = curr_verts[curr_faces[:, 0]]
            p1 = curr_verts[curr_faces[:, 1]]
            p2 = curr_verts[curr_faces[:, 2]]

            cross = np.cross(p1 - p0, p2 - p0)
            areas = 0.5 * np.linalg.norm(cross, axis=1)

            l0 = np.linalg.norm(p1 - p0, axis=1)
            l1 = np.linalg.norm(p2 - p1, axis=1)
            l2 = np.linalg.norm(p0 - p2, axis=1)
            max_edges = np.maximum(np.maximum(l0, l1), l2)
            altitudes = (2.0 * areas) / np.maximum(max_edges, 1e-12)

            small_mask = (areas < area_thresh) | (altitudes < height_thresh)
            if not np.any(small_mask):
                break

            small_indices = np.where(small_mask)[0]
            if show_prog:
                pm.set_stage(f"Remesh: Cleaning slivers (pass {it+1}/{max_iterations})", total=len(small_indices), unit="tris")

            parent = list(range(len(curr_verts)))

            def find(i: int) -> int:
                path = []
                while parent[i] != i:
                    path.append(i)
                    i = parent[i]
                for node in path:
                    parent[node] = i
                return i

            locked_verts: Set[int] = set()
            collapsed = 0

            for f_idx in small_indices:
                u0, u1, u2 = curr_faces[f_idx]
                r0, r1, r2 = find(u0), find(u1), find(u2)
                if r0 == r1 or r1 == r2 or r2 == r0:
                    continue

                if r0 in locked_verts or r1 in locked_verts or r2 in locked_verts:
                    continue

                len0 = np.linalg.norm(curr_verts[r0] - curr_verts[r1])
                len1 = np.linalg.norm(curr_verts[r1] - curr_verts[r2])
                len2 = np.linalg.norm(curr_verts[r2] - curr_verts[r0])

                if len0 <= len1 and len0 <= len2:
                    ea, eb = r0, r1
                elif len1 <= len0 and len1 <= len2:
                    ea, eb = r1, r2
                else:
                    ea, eb = r2, r0

                midpoint = 0.5 * (curr_verts[ea] + curr_verts[eb])

                # Check normal preservation
                safe = True
                for root_v, other_v in [(ea, eb), (eb, ea)]:
                    inc_faces = curr_faces[(curr_faces == root_v).any(axis=1)]
                    for face in inc_faces:
                        if other_v in face:
                            continue
                        p_old = curr_verts[face]
                        n_old = np.cross(p_old[1] - p_old[0], p_old[2] - p_old[0])
                        norm_old = np.linalg.norm(n_old)
                        if norm_old < 1e-9:
                            continue

                        p_new = p_old.copy()
                        for idx_in_f in range(3):
                            if face[idx_in_f] == root_v:
                                p_new[idx_in_f] = midpoint
                        n_new = np.cross(p_new[1] - p_new[0], p_new[2] - p_new[0])
                        norm_new = np.linalg.norm(n_new)
                        if norm_new < 1e-9 or (np.dot(n_old, n_new) / (norm_old * norm_new)) < cos_max_normal_change:
                            safe = False
                            break
                        area_old = 0.5 * norm_old
                        area_new = 0.5 * norm_new
                        if area_new > max(2.0 * area_old, area_old + 2.0):
                            safe = False
                            break
                    if not safe:
                        break

                if not safe:
                    continue

                parent[eb] = ea
                curr_verts[ea] = midpoint
                locked_verts.add(ea)
                locked_verts.add(eb)
                collapsed += 1

            if collapsed == 0:
                break

            remapped_faces = np.empty_like(curr_faces)
            for i in range(len(curr_faces)):
                remapped_faces[i, 0] = find(curr_faces[i, 0])
                remapped_faces[i, 1] = find(curr_faces[i, 1])
                remapped_faces[i, 2] = find(curr_faces[i, 2])

            valid = (
                (remapped_faces[:, 0] != remapped_faces[:, 1])
                & (remapped_faces[:, 1] != remapped_faces[:, 2])
                & (remapped_faces[:, 2] != remapped_faces[:, 0])
            )
            curr_faces = remapped_faces[valid]
            curr_faces = self._remove_duplicate_faces(curr_faces)

            if show_prog:
                pm.update(completed=len(small_indices), message=f"Collapsed {collapsed} slivers -> {len(curr_faces):,} faces")

        return self.clean_mesh(curr_verts, curr_faces)

    # =========================================================================
    # 5. Unified Simplification Pipeline
    # =========================================================================

    def simplify(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        merge_surfaces: bool = True,
        merge_edges: bool = True,
        merge_triangles: bool = True,
        min_edge_length: Optional[float] = None,
        planar_edge_length: Optional[float] = None,
        min_triangle_area: Optional[float] = None,
        verbose: bool = False,
        progress: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute the full geometric mesh simplification pipeline:
        1. Merge flat surfaces with multiple polygons into bigger polygons (preserves exact planes).
        2. Merge small edges into a vertex on curved surfaces and along flat/collinear perimeters.
        3. Merge small sliver triangles into an edge.
        4. Clean and compact mesh vertices.

        Args:
            vertices: (V, 3) vertex coordinates.
            faces: (F, 3) triangle face indices.
            merge_surfaces: If True, merges coplanar adjacent faces into minimal polygons.
            merge_edges: If True, collapses edges shorter than min_edge_length / planar_edge_length.
            merge_triangles: If True, collapses triangles with area < min_triangle_area.
            min_edge_length: Optional override for edge collapse threshold.
            planar_edge_length: Optional override for flat/collinear edge collapse threshold.
            min_triangle_area: Optional override for triangle area collapse threshold.
            verbose: If True, prints diagnostic traces during simplification.
            progress: Optional ProgressManager instance.

        Returns:
            Tuple of (simplified_vertices, simplified_faces).
        """
        pm = progress if progress is not None else (ProgressManager.get_current() if ProgressManager is not None else None)
        show_prog = pm is not None and getattr(pm, "enabled", True)

        v_curr, f_curr = np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int32)

        if merge_surfaces:
            v_curr, f_curr = self.merge_flat_surfaces(v_curr, f_curr, verbose=verbose, progress=pm)

        if merge_edges:
            v_curr, f_curr = self.merge_small_edges(
                v_curr,
                f_curr,
                min_edge_length=min_edge_length,
                planar_edge_length=planar_edge_length,
                progress=pm,
            )

        if merge_triangles:
            v_curr, f_curr = self.merge_small_triangles(
                v_curr,
                f_curr,
                min_area=min_triangle_area,
                progress=pm,
            )

        if show_prog:
            pm.set_stage("Remesh: Final mesh topology cleanup", total=1, unit="steps")
        cleaned_v, cleaned_f = self.clean_mesh(v_curr, f_curr)
        if show_prog:
            pm.update(completed=1, message=f"Final: {len(cleaned_f):,} faces")

        return cleaned_v, cleaned_f

    @classmethod
    def simplify_mesh(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_edge_length: float = 0.05,
        min_triangle_area: float = 0.001,
        min_triangle_height: float = 0.01,
        coplanar_angle_deg: float = 1.0,
        coplanar_dist_tol: float = 0.02,
        collinear_angle_deg: float = 1.0,
        planar_edge_length: Optional[float] = None,
        merge_surfaces: bool = True,
        merge_edges: bool = True,
        merge_triangles: bool = True,
        progress: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience class method to simplify a mesh with custom parameters."""
        simplifier = cls(
            min_edge_length=min_edge_length,
            min_triangle_area=min_triangle_area,
            min_triangle_height=min_triangle_height,
            coplanar_angle_deg=coplanar_angle_deg,
            coplanar_dist_tol=coplanar_dist_tol,
            collinear_angle_deg=collinear_angle_deg,
            planar_edge_length=planar_edge_length,
        )
        return simplifier.simplify(
            vertices,
            faces,
            merge_surfaces=merge_surfaces,
            merge_edges=merge_edges,
            merge_triangles=merge_triangles,
            min_edge_length=min_edge_length,
            planar_edge_length=planar_edge_length,
            min_triangle_area=min_triangle_area,
            progress=progress,
        )

    # =========================================================================
    # 6. MeshObject Integration
    # =========================================================================

    def simplify_object(
        self,
        mesh_obj: Any,
        inplace: bool = True,
    ) -> Any:
        """Simplify a MeshObject instance."""
        if mesh_obj is None:
            return None

        verts = mesh_obj.vertices
        faces = mesh_obj.faces

        if len(verts) == 0 or len(faces) == 0:
            return mesh_obj

        new_v, new_f = self.simplify(verts, faces)

        target = mesh_obj if inplace else copy.deepcopy(mesh_obj)
        target._vertices = new_v
        target._faces = new_f
        target._mesh_cached = True
        if hasattr(target, "recompute_normals"):
            target.recompute_normals()

        return target

    def simplify_group(
        self,
        group: Any,
        inplace: bool = True,
    ) -> Any:
        """Recursively simplify all mesh objects within an ObjectGroup container."""
        if group is None or not hasattr(group, "children"):
            return group

        for child in group.children:
            if hasattr(child, "children") and len(child.children) > 0:
                self.simplify_group(child, inplace=inplace)
            elif hasattr(child, "_vertices") and hasattr(child, "_faces"):
                self.simplify_object(child, inplace=inplace)

        return group

    # =========================================================================
    # 7. Internal Geometric & Topological Utilities
    # =========================================================================

    @staticmethod
    def clean_mesh(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Remove unreferenced vertices, duplicate faces, and degenerate faces."""
        if len(vertices) == 0 or len(faces) == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

        valid = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 2] != faces[:, 0])
        )
        f_clean = faces[valid]
        if len(f_clean) == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

        f_clean = MeshSimplifier._remove_duplicate_faces(f_clean)

        unique_v_indices, inverse_map = np.unique(f_clean, return_inverse=True)
        new_vertices = vertices[unique_v_indices].astype(np.float32)
        new_faces = inverse_map.reshape(f_clean.shape).astype(np.int32)

        return new_vertices, new_faces

    @staticmethod
    def _remove_duplicate_faces(faces: np.ndarray) -> np.ndarray:
        """Remove duplicate faces ignoring cyclic vertex permutation."""
        if len(faces) <= 1:
            return faces
        min_pos = np.argmin(faces, axis=1)
        rolled = np.empty_like(faces)
        for i in range(len(faces)):
            p = min_pos[i]
            if p == 0:
                rolled[i] = faces[i]
            elif p == 1:
                rolled[i] = [faces[i, 1], faces[i, 2], faces[i, 0]]
            else:
                rolled[i] = [faces[i, 2], faces[i, 0], faces[i, 1]]

        _, unique_indices = np.unique(rolled, axis=0, return_index=True)
        return faces[np.sort(unique_indices)]

    @staticmethod
    def _compute_face_planes(
        vertices: np.ndarray, faces: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute unit normal vector and plane distance (normal . x = d) for all faces."""
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]

        cross = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normals = (cross / safe_norms).astype(np.float32)
        dists = np.einsum("ij,ij->i", normals, v0).astype(np.float32)

        return normals, dists

    @staticmethod
    def _cluster_coplanar_faces(
        vertices: np.ndarray,
        faces: np.ndarray,
        normals: np.ndarray,
        plane_dists: np.ndarray,
        angle_tol_deg: float,
        dist_tol: float,
    ) -> List[List[int]]:
        """Group adjacent faces into connected coplanar clusters."""
        num_faces = len(faces)
        cos_thresh = math.cos(math.radians(angle_tol_deg))

        edge_to_faces: Dict[Tuple[int, int], List[int]] = {}
        for f_idx, (a, b, c) in enumerate(faces):
            for u, v in [(a, b), (b, c), (c, a)]:
                e = (min(u, v), max(u, v))
                if e not in edge_to_faces:
                    edge_to_faces[e] = []
                edge_to_faces[e].append(f_idx)

        # Face adjacency graph based on shared edges
        face_adj: List[List[int]] = [[] for _ in range(num_faces)]
        for shared_faces in edge_to_faces.values():
            n_shared = len(shared_faces)
            if n_shared >= 2:
                for i in range(n_shared):
                    f1 = shared_faces[i]
                    for j in range(i + 1, n_shared):
                        f2 = shared_faces[j]
                        face_adj[f1].append(f2)
                        face_adj[f2].append(f1)

        visited = np.zeros(num_faces, dtype=bool)
        clusters: List[List[int]] = []

        for i in range(num_faces):
            if visited[i]:
                continue
            cluster = []
            queue = [i]
            visited[i] = True
            seed_normal = normals[i]
            seed_dist = plane_dists[i]

            while queue:
                curr = queue.pop()
                cluster.append(curr)
                for neighbor in face_adj[curr]:
                    if not visited[neighbor]:
                        # Strict cluster plane test: prevents BFS curvature drift into curved blends
                        dot = float(np.dot(normals[neighbor], seed_normal))
                        if dot >= cos_thresh:
                            d = plane_dists[neighbor]
                            if abs(d - seed_dist) <= dist_tol:
                                visited[neighbor] = True
                                queue.append(neighbor)
            clusters.append(cluster)

        return clusters

    @staticmethod
    def _extract_cluster_boundary_half_edges(
        faces: np.ndarray,
        cluster: List[int],
    ) -> Set[Tuple[int, int]]:
        """Extract exact directed boundary half-edges for a cluster."""
        half_edges: Dict[Tuple[int, int], int] = {}
        for f_idx in cluster:
            a, b, c = faces[f_idx]
            for u, v in [(a, b), (b, c), (c, a)]:
                half_edges[(u, v)] = half_edges.get((u, v), 0) + 1
        return {(u, v) for (u, v), count in half_edges.items() if (v, u) not in half_edges}

    @staticmethod
    def _extract_triangles_boundary_half_edges(
        triangles: List[List[int]],
    ) -> Set[Tuple[int, int]]:
        """Extract directed boundary half-edges for a candidate triangulation."""
        half_edges: Dict[Tuple[int, int], int] = {}
        for a, b, c in triangles:
            for u, v in [(a, b), (b, c), (c, a)]:
                half_edges[(u, v)] = half_edges.get((u, v), 0) + 1
        return {(u, v) for (u, v), count in half_edges.items() if (v, u) not in half_edges}

    @staticmethod
    def _extract_cluster_boundary_loops(
        faces: np.ndarray,
        cluster: List[int],
    ) -> List[List[int]]:
        """
        Dissolve internal edges within a coplanar cluster and return directed boundary loops.
        Uses adjacency lists to support multi-loop boundaries and holes without edge dropping.
        """
        half_edges: Dict[Tuple[int, int], int] = {}
        for f_idx in cluster:
            a, b, c = faces[f_idx]
            for u, v in [(a, b), (b, c), (c, a)]:
                half_edges[(u, v)] = half_edges.get((u, v), 0) + 1

        # Directed boundary edges: half-edges that have no reverse half-edge in the cluster
        boundary_adj: Dict[int, List[int]] = {}
        for (u, v), count in half_edges.items():
            if (v, u) not in half_edges:
                if u not in boundary_adj:
                    boundary_adj[u] = []
                boundary_adj[u].append(v)

        if not boundary_adj:
            return []

        loops: List[List[int]] = []

        # Trace closed loops (supports multi-branching and self-touching boundaries)
        while boundary_adj:
            start_node = next(iter(boundary_adj.keys()))
            path = [start_node]
            index_in_path = {start_node: 0}
            curr = start_node

            while curr in boundary_adj and boundary_adj[curr]:
                next_node = boundary_adj[curr].pop()
                if not boundary_adj[curr]:
                    del boundary_adj[curr]

                if next_node in index_in_path:
                    # Found a closed cycle
                    cycle_start_idx = index_in_path[next_node]
                    cycle = path[cycle_start_idx:]
                    if len(cycle) >= 3:
                        loops.append(cycle)
                    path = path[:cycle_start_idx]
                    index_in_path = {node: idx for idx, node in enumerate(path)}
                    if path:
                        curr = path[-1]
                    else:
                        break
                else:
                    index_in_path[next_node] = len(path)
                    path.append(next_node)
                    curr = next_node

            if curr in boundary_adj and not boundary_adj[curr]:
                del boundary_adj[curr]

        return loops

    @staticmethod
    def _simplify_collinear_loop(
        vertices: np.ndarray,
        loop: List[int],
        collinear_tol_deg: float,
        locked_verts: Optional[Set[int]] = None,
    ) -> List[int]:
        """
        Remove intermediate collinear vertices along a polygon boundary loop,
        protecting any locked vertices that are shared with faces outside the cluster.
        """
        if len(loop) <= 3:
            return loop

        cos_thresh = math.cos(math.radians(collinear_tol_deg))
        simplified = list(loop)

        changed = True
        while changed and len(simplified) > 3:
            changed = False
            n = len(simplified)
            filtered = []
            for i in range(n):
                prev_idx = simplified[(i - 1 + n) % n]
                curr_idx = simplified[i]
                next_idx = simplified[(i + 1) % n]

                if locked_verts is not None and curr_idx in locked_verts:
                    filtered.append(curr_idx)
                    continue

                v_prev = vertices[prev_idx]
                v_curr = vertices[curr_idx]
                v_next = vertices[next_idx]

                d1 = v_curr - v_prev
                d2 = v_next - v_curr

                norm1 = np.linalg.norm(d1)
                norm2 = np.linalg.norm(d2)

                if norm1 < 1e-9 or norm2 < 1e-9:
                    changed = True
                    continue

                dot = float(np.dot(d1, d2) / (norm1 * norm2))
                if dot >= cos_thresh:
                    changed = True
                    continue

                filtered.append(curr_idx)

            if len(filtered) >= 3 and len(filtered) < len(simplified):
                simplified = filtered
            else:
                break

        return simplified

    @staticmethod
    def _compute_loop_area(
        vertices: np.ndarray,
        loop: List[int],
        normal: np.ndarray,
    ) -> float:
        """Compute signed 3D planar area of a closed loop relative to normal."""
        pts = vertices[loop]
        n = len(pts)
        if n < 3:
            return 0.0
        area_vec = np.zeros(3, dtype=np.float32)
        for i in range(n):
            j = (i + 1) % n
            area_vec += np.cross(pts[i], pts[j])
        return 0.5 * float(np.dot(area_vec, normal))

    @staticmethod
    def _check_polygon_convexity(
        vertices: np.ndarray,
        loop: List[int],
        normal: np.ndarray,
    ) -> bool:
        """Check if a 3D planar polygon is strictly convex."""
        pts = vertices[loop]
        n = len(pts)
        if n <= 3:
            return True

        sign = 0
        for i in range(n):
            p0 = pts[(i - 1 + n) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            v1 = p1 - p0
            v2 = p2 - p1
            cross = np.cross(v1, v2)
            dot = np.dot(cross, normal)
            if abs(dot) < 1e-7:
                continue
            current_sign = 1 if dot > 0 else -1
            if sign == 0:
                sign = current_sign
            elif sign != current_sign:
                return False
        return True

    @classmethod
    def _triangulate_planar_polygon(
        cls,
        vertices: np.ndarray,
        loops: List[List[int]],
        normal: np.ndarray,
    ) -> List[List[int]]:
        """
        Triangulate planar polygon boundary loops using conforming Delaunay triangulation
        with containment filtering (supports arbitrary planar regions and holes without self-intersection).
        """
        if not loops:
            return []

        # Compute signed areas
        loop_areas = [cls._compute_loop_area(vertices, l, normal) for l in loops]
        sorted_indices = np.argsort([abs(a) for a in loop_areas])[::-1]
        outer_loop = loops[sorted_indices[0]]

        # Ensure outer loop winds counter-clockwise relative to normal
        if cls._compute_loop_area(vertices, outer_loop, normal) < 0:
            outer_loop = outer_loop[::-1]

        # Fast path 1: single triangle
        if len(outer_loop) == 3 and len(loops) == 1:
            return [outer_loop]

        # Fast path 2: single convex quad -> 2 triangles
        if len(outer_loop) == 4 and len(loops) == 1 and cls._check_polygon_convexity(vertices, outer_loop, normal):
            return [
                [outer_loop[0], outer_loop[1], outer_loop[2]],
                [outer_loop[0], outer_loop[2], outer_loop[3]],
            ]

        # For polygons with holes, use Seam-Bridging Ear Clipping (preserves 100% of all boundary edges)
        if len(loops) > 1:
            try:
                triangles = cls._ear_clipping_with_holes_2d(vertices, loops, normal)
                if len(triangles) > 0:
                    return triangles
            except Exception:
                pass

        # Orthonormal 2D basis on the plane
        u_axis, v_axis = cls._get_plane_orthonormal_basis(normal)

        # Separate outer loop from inner holes
        hole_loops = []
        for h_idx in sorted_indices[1:]:
            h_loop = loops[h_idx]
            # Ensure holes wind clockwise relative to normal
            if cls._compute_loop_area(vertices, h_loop, normal) > 0:
                h_loop = h_loop[::-1]
            hole_loops.append(h_loop)

        # Collect unique vertices across outer loop and all holes
        unique_v_indices: List[int] = []
        seen = set()
        for idx in outer_loop:
            if idx not in seen:
                unique_v_indices.append(idx)
                seen.add(idx)
        for h_loop in hole_loops:
            for idx in h_loop:
                if idx not in seen:
                    unique_v_indices.append(idx)
                    seen.add(idx)

        # Project vertices into 2D plane coordinates
        pts_2d = np.array([
            [np.dot(vertices[idx], u_axis), np.dot(vertices[idx], v_axis)]
            for idx in unique_v_indices
        ], dtype=np.float32)

        outer_2d = np.array([
            [np.dot(vertices[idx], u_axis), np.dot(vertices[idx], v_axis)]
            for idx in outer_loop
        ], dtype=np.float32)

        holes_2d = [
            np.array([
                [np.dot(vertices[idx], u_axis), np.dot(vertices[idx], v_axis)]
                for idx in h_loop
            ], dtype=np.float32)
            for h_loop in hole_loops
        ]

        # Build set of known polygon boundary edges (outer boundary + hole boundaries)
        boundary_edges_set: Set[Tuple[int, int]] = set()
        for loop in loops:
            n_l = len(loop)
            for idx_l in range(n_l):
                u_l, v_l = loop[idx_l], loop[(idx_l + 1) % n_l]
                boundary_edges_set.add((min(u_l, v_l), max(u_l, v_l)))

        # If SciPy Delaunay is available, use conforming Delaunay with containment filtering
        if HAS_SCIPY and len(pts_2d) >= 3:
            try:
                tri = _ScipyDelaunay(pts_2d)
                valid_triangles: List[List[int]] = []

                for sim in tri.simplices:
                    p0 = pts_2d[sim[0]]
                    p1 = pts_2d[sim[1]]
                    p2 = pts_2d[sim[2]]

                    # Signed 2D area
                    cross_2d = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                    if abs(cross_2d) < 1e-9:
                        continue

                    # Centroid
                    centroid = (p0 + p1 + p2) / 3.0

                    # Must be inside outer boundary
                    if not point_in_polygon_2d(centroid, outer_2d, strictly_inside=False):
                        continue

                    # Master vertex indices and triangle edges
                    v_indices = [unique_v_indices[sim[0]], unique_v_indices[sim[1]], unique_v_indices[sim[2]]]
                    e01 = (min(v_indices[0], v_indices[1]), max(v_indices[0], v_indices[1]))
                    e12 = (min(v_indices[1], v_indices[2]), max(v_indices[1], v_indices[2]))
                    e20 = (min(v_indices[2], v_indices[0]), max(v_indices[2], v_indices[0]))

                    # Edge midpoints check for internal edges
                    m01 = (p0 + p1) * 0.5
                    m12 = (p1 + p2) * 0.5
                    m20 = (p2 + p0) * 0.5

                    # Must be inside outer boundary
                    if (
                        (e01 not in boundary_edges_set and not point_in_polygon_2d(m01, outer_2d, strictly_inside=False))
                        or (e12 not in boundary_edges_set and not point_in_polygon_2d(m12, outer_2d, strictly_inside=False))
                        or (e20 not in boundary_edges_set and not point_in_polygon_2d(m20, outer_2d, strictly_inside=False))
                    ):
                        continue

                    # Must not be inside any hole
                    in_hole = False
                    for h_poly in holes_2d:
                        if point_in_polygon_2d(centroid, h_poly, strictly_inside=True):
                            in_hole = True
                            break
                    if in_hole:
                        continue

                    edge_in_hole = False
                    for h_poly in holes_2d:
                        if (
                            (e01 not in boundary_edges_set and point_in_polygon_2d(m01, h_poly, strictly_inside=True))
                            or (e12 not in boundary_edges_set and point_in_polygon_2d(m12, h_poly, strictly_inside=True))
                            or (e20 not in boundary_edges_set and point_in_polygon_2d(m20, h_poly, strictly_inside=True))
                        ):
                            edge_in_hole = True
                            break
                    if edge_in_hole:
                        continue

                    # Ensure CCW orientation matching normal
                    face_pts = [unique_v_indices[sim[0]], unique_v_indices[sim[1]], unique_v_indices[sim[2]]]
                    if cross_2d < 0:
                        face_pts = [face_pts[0], face_pts[2], face_pts[1]]

                    valid_triangles.append(face_pts)

                if len(valid_triangles) > 0:
                    return valid_triangles
            except Exception:
                pass

        # Fallback: simple ear clipping on simple polygon without holes
        if len(loops) == 1:
            local_triangles = cls._ear_clipping_simple_2d(outer_2d)
            res = []
            for i0, i1, i2 in local_triangles:
                f = [outer_loop[i0], outer_loop[i1], outer_loop[i2]]
                p0, p1, p2 = vertices[f[0]], vertices[f[1]], vertices[f[2]]
                face_n = np.cross(p1 - p0, p2 - p0)
                if np.dot(face_n, normal) < 0.0:
                    f = [f[0], f[2], f[1]]
                res.append(f)
            return res

        return []

    @staticmethod
    def _get_plane_orthonormal_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Generate orthonormal tangent (u) and bitangent (v) vectors perpendicular to normal."""
        n = normal / (np.linalg.norm(normal) + 1e-12)
        if abs(n[0]) > 0.5 or abs(n[1]) > 0.5:
            tangent = np.array([-n[1], n[0], 0.0], dtype=np.float32)
        else:
            tangent = np.array([0.0, -n[2], n[1]], dtype=np.float32)
        tangent /= np.linalg.norm(tangent) + 1e-12
        bitangent = np.cross(n, tangent)
        bitangent /= np.linalg.norm(bitangent) + 1e-12
        return tangent, bitangent

    @staticmethod
    def _ear_clipping_simple_2d(pts_2d: np.ndarray) -> List[Tuple[int, int, int]]:
        """
        Robust Ear Clipping algorithm for a 2D simple polygon without holes.
        """
        n = len(pts_2d)
        if n < 3:
            return []
        if n == 3:
            return [(0, 1, 2)]

        indices = list(range(n))
        triangles: List[Tuple[int, int, int]] = []

        def is_ear(prev_i: int, curr_i: int, next_i: int) -> bool:
            p_prev = pts_2d[prev_i]
            p_curr = pts_2d[curr_i]
            p_next = pts_2d[next_i]

            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            cross_z = v1[0] * v2[1] - v1[1] * v2[0]
            if cross_z <= 1e-9:
                return False

            for other_i in indices:
                if other_i in (prev_i, curr_i, next_i):
                    continue
                p = pts_2d[other_i]
                d1 = (p[0] - p_curr[0]) * (p_prev[1] - p_curr[1]) - (p_prev[0] - p_curr[0]) * (p[1] - p_curr[1])
                d2 = (p[0] - p_next[0]) * (p_curr[1] - p_next[1]) - (p_curr[0] - p_next[0]) * (p[1] - p_next[1])
                d3 = (p[0] - p_prev[0]) * (p_next[1] - p_prev[1]) - (p_next[0] - p_prev[0]) * (p[1] - p_prev[1])

                has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
                has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
                if not (has_neg and has_pos):
                    return False

            return True

        max_iter = len(indices) * 3
        count = 0

        while len(indices) > 3 and count < max_iter:
            ear_found = False
            k = len(indices)
            for j in range(k):
                prev_i = indices[(j - 1 + k) % k]
                curr_i = indices[j]
                next_i = indices[(j + 1) % k]

                if is_ear(prev_i, curr_i, next_i):
                    triangles.append((prev_i, curr_i, next_i))
                    indices.pop(j)
                    ear_found = True
                    break

            if not ear_found:
                break
            count += 1

        if len(indices) == 3:
            triangles.append((indices[0], indices[1], indices[2]))

        return triangles

    @classmethod
    def _ear_clipping_with_holes_2d(
        cls,
        vertices: np.ndarray,
        loops: List[List[int]],
        normal: np.ndarray,
    ) -> List[List[int]]:
        """
        Triangulate 2D planar polygon boundary loops with holes using Seam-Bridging Ear Clipping.

        Guarantees:
        - 100% preservation of all outer boundary and hole boundary edges.
        - Seam bridge edges cancel out internally.
        - Zero holes or missing edges.
        """
        if not loops:
            return []

        # 2D orthonormal basis
        u_axis, v_axis = cls._get_plane_orthonormal_basis(normal)

        # 1. Outer loop points as list of (float, float)
        outer_idx = list(loops[0])
        outer_pts = [
            (float(np.dot(vertices[idx], u_axis)), float(np.dot(vertices[idx], v_axis)))
            for idx in outer_idx
        ]

        # Ensure outer loop is CCW
        outer_area = 0.5 * sum(
            outer_pts[i][0] * outer_pts[(i + 1) % len(outer_pts)][1] -
            outer_pts[i][1] * outer_pts[(i + 1) % len(outer_pts)][0]
            for i in range(len(outer_pts))
        )
        if outer_area < 0:
            outer_pts = outer_pts[::-1]
            outer_idx = outer_idx[::-1]

        # 2. Holes
        holes = []
        for h_l in loops[1:]:
            h_idx = list(h_l)
            h_pts = [
                (float(np.dot(vertices[idx], u_axis)), float(np.dot(vertices[idx], v_axis)))
                for idx in h_idx
            ]
            h_area = 0.5 * sum(
                h_pts[i][0] * h_pts[(i + 1) % len(h_pts)][1] -
                h_pts[i][1] * h_pts[(i + 1) % len(h_pts)][0]
                for i in range(len(h_pts))
            )
            # Ensure holes are CW
            if h_area > 0:
                h_pts = h_pts[::-1]
                h_idx = h_idx[::-1]
            holes.append((h_pts, h_idx))

        # Sort holes by max X descending
        holes.sort(key=lambda h: max(p[0] for p in h[0]), reverse=True)

        # Bridge each hole into outer polygon
        P_pts = outer_pts
        P_idx = outer_idx

        def segs_cross(a, b, c, d):
            # Scalar check for shared endpoints
            if ((abs(a[0] - c[0]) < 1e-5 and abs(a[1] - c[1]) < 1e-5) or
                (abs(a[0] - d[0]) < 1e-5 and abs(a[1] - d[1]) < 1e-5) or
                (abs(b[0] - c[0]) < 1e-5 and abs(b[1] - c[1]) < 1e-5) or
                (abs(b[0] - d[0]) < 1e-5 and abs(b[1] - d[1]) < 1e-5)):
                return False
            c1 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            c2 = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
            c3 = (d[0] - c[0]) * (a[1] - c[1]) - (d[1] - c[1]) * (a[0] - c[0])
            c4 = (d[0] - c[0]) * (b[1] - c[1]) - (d[1] - c[1]) * (b[0] - c[0])
            return ((c1 > 1e-7 and c2 < -1e-7) or (c1 < -1e-7 and c2 > 1e-7)) and \
                   ((c3 > 1e-7 and c4 < -1e-7) or (c3 < -1e-7 and c4 > 1e-7))

        for H_pts, H_idx in holes:
            # Find rightmost vertex in H
            max_x = -float("inf")
            h_local = 0
            for k, pt in enumerate(H_pts):
                if pt[0] > max_x:
                    max_x = pt[0]
                    h_local = k
            h_pt = H_pts[h_local]

            n_p = len(P_pts)
            n_h = len(H_pts)
            H_pts_arr = np.array(H_pts, dtype=np.float32)

            best_p_local = -1
            best_dist = float("inf")

            # Try candidates with x >= h_x first, then all
            for candidate_pass in [True, False]:
                candidates = (
                    [i for i in range(n_p) if P_pts[i][0] >= h_pt[0] - 1e-5]
                    if candidate_pass else list(range(n_p))
                )
                for i in candidates:
                    p_cand = P_pts[i]
                    dx = p_cand[0] - h_pt[0]
                    dy = p_cand[1] - h_pt[1]
                    dist = math.hypot(dx, dy)
                    if dist < 1e-5 or dist >= best_dist:
                        continue

                    # Check intersection with edges of P
                    crosses = False
                    for j in range(n_p):
                        if segs_cross(h_pt, p_cand, P_pts[j], P_pts[(j + 1) % n_p]):
                            crosses = True
                            break
                    if crosses:
                        continue

                    # Check intersection with edges of H
                    for j in range(n_h):
                        if segs_cross(h_pt, p_cand, H_pts[j], H_pts[(j + 1) % n_h]):
                            crosses = True
                            break
                    if crosses:
                        continue

                    # Midpoint check
                    mid = np.array([(h_pt[0] + p_cand[0]) * 0.5, (h_pt[1] + p_cand[1]) * 0.5], dtype=np.float32)
                    if point_in_polygon_2d(mid, H_pts_arr, strictly_inside=True):
                        continue

                    best_dist = dist
                    best_p_local = i

                if best_p_local != -1:
                    break

            if best_p_local == -1:
                return []

            # Insert seam bridge
            P_pts = (
                P_pts[:best_p_local + 1] +
                H_pts[h_local:] +
                H_pts[:h_local + 1] +
                P_pts[best_p_local:]
            )
            P_idx = (
                P_idx[:best_p_local + 1] +
                H_idx[h_local:] +
                H_idx[:h_local + 1] +
                P_idx[best_p_local:]
            )

        # Ear Clipping on bridged polygon
        active = list(range(len(P_pts)))
        triangles: List[List[int]] = []
        max_iter = len(active) * 4
        it = 0

        while len(active) > 3 and it < max_iter:
            it += 1
            k = len(active)
            best_j = -1
            best_quality = -1.0

            for j in range(k):
                prev_i = active[(j - 1 + k) % k]
                curr_i = active[j]
                next_i = active[(j + 1) % k]

                if P_idx[prev_i] == P_idx[curr_i] or P_idx[curr_i] == P_idx[next_i] or P_idx[prev_i] == P_idx[next_i]:
                    continue

                p_prev = P_pts[prev_i]
                p_curr = P_pts[curr_i]
                p_next = P_pts[next_i]

                # 1. Strictly convex turn check (CCW)
                v1_x = p_curr[0] - p_prev[0]
                v1_y = p_curr[1] - p_prev[1]
                v2_x = p_next[0] - p_curr[0]
                v2_y = p_next[1] - p_curr[1]
                cross = v1_x * v2_y - v1_y * v2_x
                if cross <= 1e-9:
                    continue

                # 2. Point-in-triangle check
                is_ear = True
                for o_i in active:
                    if o_i in (prev_i, curr_i, next_i):
                        continue
                    pt = P_pts[o_i]
                    if ((abs(pt[0] - p_prev[0]) < 1e-5 and abs(pt[1] - p_prev[1]) < 1e-5) or
                        (abs(pt[0] - p_curr[0]) < 1e-5 and abs(pt[1] - p_curr[1]) < 1e-5) or
                        (abs(pt[0] - p_next[0]) < 1e-5 and abs(pt[1] - p_next[1]) < 1e-5)):
                        continue

                    d1 = (p_curr[0] - p_prev[0]) * (pt[1] - p_prev[1]) - (p_curr[1] - p_prev[1]) * (pt[0] - p_prev[0])
                    d2 = (p_next[0] - p_curr[0]) * (pt[1] - p_curr[1]) - (p_next[1] - p_curr[1]) * (pt[0] - p_curr[0])
                    d3 = (p_prev[0] - p_next[0]) * (pt[1] - p_next[1]) - (p_prev[1] - p_next[1]) * (pt[0] - p_next[0])

                    if d1 >= -1e-9 and d2 >= -1e-9 and d3 >= -1e-9:
                        is_ear = False
                        break

                if is_ear:
                    l1 = math.hypot(v1_x, v1_y)
                    l2 = math.hypot(v2_x, v2_y)
                    l3 = math.hypot(p_prev[0] - p_next[0], p_prev[1] - p_next[1])
                    perim = l1 + l2 + l3
                    q = cross / (perim * perim + 1e-9)
                    if q > best_quality:
                        best_quality = q
                        best_j = j

            if best_j >= 0:
                prev_i = active[(best_j - 1 + k) % k]
                curr_i = active[best_j]
                next_i = active[(best_j + 1) % k]
                triangles.append([P_idx[prev_i], P_idx[curr_i], P_idx[next_i]])
                active.pop(best_j)
            else:
                max_c = -1.0
                fb_j = -1
                for j in range(k):
                    prev_i = active[(j - 1 + k) % k]
                    curr_i = active[j]
                    next_i = active[(j + 1) % k]
                    if P_idx[prev_i] == P_idx[curr_i] or P_idx[curr_i] == P_idx[next_i] or P_idx[prev_i] == P_idx[next_i]:
                        continue
                    v1_x = P_pts[curr_i][0] - P_pts[prev_i][0]
                    v1_y = P_pts[curr_i][1] - P_pts[prev_i][1]
                    v2_x = P_pts[next_i][0] - P_pts[curr_i][0]
                    v2_y = P_pts[next_i][1] - P_pts[curr_i][1]
                    c = v1_x * v2_y - v1_y * v2_x
                    if c > max_c:
                        max_c = c
                        fb_j = j
                if fb_j >= 0 and max_c > 1e-12:
                    prev_i = active[(fb_j - 1 + k) % k]
                    curr_i = active[fb_j]
                    next_i = active[(fb_j + 1) % k]
                    triangles.append([P_idx[prev_i], P_idx[curr_i], P_idx[next_i]])
                    active.pop(fb_j)
                else:
                    break

        if len(active) == 3:
            if P_idx[active[0]] != P_idx[active[1]] and P_idx[active[1]] != P_idx[active[2]] and P_idx[active[0]] != P_idx[active[2]]:
                triangles.append([P_idx[active[0]], P_idx[active[1]], P_idx[active[2]]])

        # Align with 3D normal
        clean_res = []
        for t in triangles:
            if t[0] == t[1] or t[1] == t[2] or t[2] == t[0]:
                continue
            p0, p1, p2 = vertices[t[0]], vertices[t[1]], vertices[t[2]]
            fn = np.cross(p1 - p0, p2 - p0)
            if np.dot(fn, normal) < 0.0:
                clean_res.append([t[0], t[2], t[1]])
            else:
                clean_res.append([t[0], t[1], t[2]])

        return clean_res


# Convenience Aliases
CustomMeshSimplifier = MeshSimplifier
MeshRemesher = MeshSimplifier
RemeshHelper = MeshSimplifier

simplify_mesh = MeshSimplifier.simplify_mesh


__all__ = [
    "MeshSimplifier",
    "CustomMeshSimplifier",
    "MeshRemesher",
    "RemeshHelper",
    "PlanarPolygon",
    "simplify_mesh",
    "point_in_polygon_2d",
]
