"""
Multi-Part Assembly & Kinematic Mates Module.
Provides constraint mates (Coincident, Concentric, Parallel, Distance),
kinematic solver for multi-part positioning, and an interactive exploded-view slider.
"""

from __future__ import annotations
import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple, Union, Any
import numpy as np
from scipy.spatial.transform import Rotation

try:
    from ..geometry.object import MeshObject, ObjectGroup
    from ..geometry.part import CADPart
    from ..geometry.transform import euler_to_matrix, matrix_to_euler
    from ..common.constants import GEOMETRIC_TOLERANCE
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup
    from core.geometry.part import CADPart
    from core.geometry.transform import euler_to_matrix, matrix_to_euler
    from core.common.constants import GEOMETRIC_TOLERANCE


class AssemblyMate(ABC):
    """Abstract base class for assembly kinematic mates between two CAD entities."""

    def __init__(
        self,
        name: str,
        part_a: MeshObject,
        part_b: MeshObject,
        offset: float = 0.0,
    ):
        self.name: str = name
        self.part_a: MeshObject = part_a
        self.part_b: MeshObject = part_b
        self.offset: float = float(offset)
        self.enabled: bool = True

    @property
    def mate_type(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute required (delta_rotation_matrix, delta_translation) for part_b
        relative to current part_a pose to satisfy the mate.
        """
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.mate_type,
            "part_a": self.part_a.name,
            "part_b": self.part_b.name,
            "offset": self.offset,
            "enabled": self.enabled,
        }


class CoincidentMate(AssemblyMate):
    """
    Planar coincident mate: brings a planar face/point on part_b into contact with part_a.
    Can align facing normals (flipped=True, e.g. face-to-face contact) or matching normals (flipped=False).
    """

    def __init__(
        self,
        name: str = "CoincidentMate",
        part_a: Optional[MeshObject] = None,
        part_b: Optional[MeshObject] = None,
        point_a: Sequence[float] = (0.0, 0.0, 0.0),
        normal_a: Sequence[float] = (0.0, 0.0, 1.0),
        point_b: Sequence[float] = (0.0, 0.0, 0.0),
        normal_b: Sequence[float] = (0.0, 0.0, 1.0),
        offset: float = 0.0,
        flipped: bool = True,
    ):
        super().__init__(name=name, part_a=part_a, part_b=part_b, offset=offset)
        self.point_a: np.ndarray = np.array(point_a, dtype=np.float64)
        self.normal_a: np.ndarray = np.array(normal_a, dtype=np.float64)
        self.point_b: np.ndarray = np.array(point_b, dtype=np.float64)
        self.normal_b: np.ndarray = np.array(normal_b, dtype=np.float64)
        self.flipped: bool = flipped

        norm_a = np.linalg.norm(self.normal_a)
        if norm_a > 1e-8:
            self.normal_a /= norm_a
        norm_b = np.linalg.norm(self.normal_b)
        if norm_b > 1e-8:
            self.normal_b /= norm_b

    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]:
        target_norm = -self.normal_a if self.flipped else self.normal_a
        dot = float(np.clip(np.dot(self.normal_b, target_norm), -1.0, 1.0))
        
        if dot < -0.999999:
            ortho = np.array([1.0, 0.0, 0.0]) if abs(self.normal_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(self.normal_b, ortho)
            axis /= np.linalg.norm(axis)
            rot_mat = Rotation.from_rotvec(axis * np.pi).as_matrix()
        elif dot > 0.999999:
            rot_mat = np.eye(3)
        else:
            axis = np.cross(self.normal_b, target_norm)
            axis /= np.linalg.norm(axis)
            angle = math.acos(dot)
            rot_mat = Rotation.from_rotvec(axis * angle).as_matrix()

        # Target contact point on part_a with offset along normal_a
        target_pt = self.point_a + self.normal_a * self.offset
        # Rotated point on part_b
        rotated_b = rot_mat @ self.point_b
        delta_trans = target_pt - rotated_b
        return rot_mat, delta_trans

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "point_a": self.point_a.tolist(),
            "normal_a": self.normal_a.tolist(),
            "point_b": self.point_b.tolist(),
            "normal_b": self.normal_b.tolist(),
            "flipped": self.flipped,
        })
        return d


class ConcentricMate(AssemblyMate):
    """
    Cylindrical concentric mate: aligns the central axis of part_b with part_a.
    Leaves 1 degree of freedom (translation along axis) or pairs with CoincidentMate.
    """

    def __init__(
        self,
        name: str = "ConcentricMate",
        part_a: Optional[MeshObject] = None,
        part_b: Optional[MeshObject] = None,
        axis_point_a: Sequence[float] = (0.0, 0.0, 0.0),
        axis_dir_a: Sequence[float] = (0.0, 0.0, 1.0),
        axis_point_b: Sequence[float] = (0.0, 0.0, 0.0),
        axis_dir_b: Sequence[float] = (0.0, 0.0, 1.0),
    ):
        super().__init__(name=name, part_a=part_a, part_b=part_b, offset=0.0)
        self.axis_point_a: np.ndarray = np.array(axis_point_a, dtype=np.float64)
        self.axis_dir_a: np.ndarray = np.array(axis_dir_a, dtype=np.float64)
        self.axis_point_b: np.ndarray = np.array(axis_point_b, dtype=np.float64)
        self.axis_dir_b: np.ndarray = np.array(axis_dir_b, dtype=np.float64)

        norm_a = np.linalg.norm(self.axis_dir_a)
        if norm_a > 1e-8:
            self.axis_dir_a /= norm_a
        norm_b = np.linalg.norm(self.axis_dir_b)
        if norm_b > 1e-8:
            self.axis_dir_b /= norm_b

    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]:
        target_dir = self.axis_dir_a
        dot = float(np.clip(np.dot(self.axis_dir_b, target_dir), -1.0, 1.0))
        
        if dot < -0.999999:
            ortho = np.array([1.0, 0.0, 0.0]) if abs(self.axis_dir_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(self.axis_dir_b, ortho)
            axis /= np.linalg.norm(axis)
            rot_mat = Rotation.from_rotvec(axis * np.pi).as_matrix()
        elif dot > 0.999999:
            rot_mat = np.eye(3)
        else:
            axis = np.cross(self.axis_dir_b, target_dir)
            axis /= np.linalg.norm(axis)
            angle = math.acos(dot)
            rot_mat = Rotation.from_rotvec(axis * angle).as_matrix()

        # Translate part_b perpendicularly so that axis_b lies on line through axis_a
        rotated_b = rot_mat @ self.axis_point_b
        diff = self.axis_point_a - rotated_b
        # Project diff onto the perpendicular plane
        proj_along_axis = np.dot(diff, self.axis_dir_a) * self.axis_dir_a
        delta_trans = diff - proj_along_axis
        return rot_mat, delta_trans

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "axis_point_a": self.axis_point_a.tolist(),
            "axis_dir_a": self.axis_dir_a.tolist(),
            "axis_point_b": self.axis_point_b.tolist(),
            "axis_dir_b": self.axis_dir_b.tolist(),
        })
        return d


class ParallelMate(AssemblyMate):
    """Directional parallel mate: aligns a directional vector on part_b to be parallel with part_a."""

    def __init__(
        self,
        name: str = "ParallelMate",
        part_a: Optional[MeshObject] = None,
        part_b: Optional[MeshObject] = None,
        dir_a: Sequence[float] = (0.0, 0.0, 1.0),
        dir_b: Sequence[float] = (0.0, 0.0, 1.0),
    ):
        super().__init__(name=name, part_a=part_a, part_b=part_b, offset=0.0)
        self.dir_a: np.ndarray = np.array(dir_a, dtype=np.float64)
        self.dir_b: np.ndarray = np.array(dir_b, dtype=np.float64)
        norm_a = np.linalg.norm(self.dir_a)
        if norm_a > 1e-8:
            self.dir_a /= norm_a
        norm_b = np.linalg.norm(self.dir_b)
        if norm_b > 1e-8:
            self.dir_b /= norm_b

    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]:
        target_dir = self.dir_a
        dot = float(np.clip(np.dot(self.dir_b, target_dir), -1.0, 1.0))
        if dot < -0.999999:
            ortho = np.array([1.0, 0.0, 0.0]) if abs(self.dir_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(self.dir_b, ortho)
            axis /= np.linalg.norm(axis)
            rot_mat = Rotation.from_rotvec(axis * np.pi).as_matrix()
        elif dot > 0.999999:
            rot_mat = np.eye(3)
        else:
            axis = np.cross(self.dir_b, target_dir)
            axis /= np.linalg.norm(axis)
            angle = math.acos(dot)
            rot_mat = Rotation.from_rotvec(axis * angle).as_matrix()
        return rot_mat, np.zeros(3, dtype=np.float64)


class DistanceMate(AssemblyMate):
    """Distance mate: enforces a fixed scalar separation distance between two points."""

    def __init__(
        self,
        name: str = "DistanceMate",
        part_a: Optional[MeshObject] = None,
        part_b: Optional[MeshObject] = None,
        point_a: Sequence[float] = (0.0, 0.0, 0.0),
        point_b: Sequence[float] = (0.0, 0.0, 0.0),
        distance: float = 10.0,
        axis: Optional[Sequence[float]] = None,
    ):
        super().__init__(name=name, part_a=part_a, part_b=part_b, offset=float(distance))
        self.point_a: np.ndarray = np.array(point_a, dtype=np.float64)
        self.point_b: np.ndarray = np.array(point_b, dtype=np.float64)
        self.axis: Optional[np.ndarray] = np.array(axis, dtype=np.float64) if axis is not None else None
        if self.axis is not None:
            norm_ax = np.linalg.norm(self.axis)
            if norm_ax > 1e-8:
                self.axis /= norm_ax

    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]:
        rot_mat = np.eye(3)
        diff = self.point_a - self.point_b
        if self.axis is not None:
            cur_dist = np.dot(diff, self.axis)
            delta = (self.offset - cur_dist) * self.axis
            delta_trans = delta
        else:
            cur_norm = np.linalg.norm(diff)
            if cur_norm > 1e-8:
                dir_v = diff / cur_norm
                target_b = self.point_a - dir_v * self.offset
                delta_trans = target_b - self.point_b
            else:
                delta_trans = np.array([0.0, 0.0, self.offset])
        return rot_mat, delta_trans


class Assembly(ObjectGroup):
    """
    Parametric Multi-Part CAD Assembly with Kinematic Constraint Mates
    and Interactive Exploded-View capabilities.
    """

    def __init__(
        self,
        name: str = "Assembly",
        parts: Optional[List[MeshObject]] = None,
        color: Tuple[int, int, int, int] = (70, 130, 180, 255),
        user_data: Any = None,
    ):
        super().__init__(name=name, objects=parts, color=color, user_data=user_data)
        self.mates: List[AssemblyMate] = []
        self.grounded_part: Optional[MeshObject] = None
        self._exploded_ratio: float = 0.0
        self._solved_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # part_name -> (position, rotation)
        self._explode_vectors: Dict[str, np.ndarray] = {}  # part_name -> 3D displacement vector

        if parts:
            for p in parts:
                self._solved_poses[p.name] = (p.position.copy(), p.rotation.copy())
            self.grounded_part = parts[0]

    @property
    def parts(self) -> List[MeshObject]:
        """List of constituent parts in this assembly."""
        return self.children

    def add_part(
        self,
        part: MeshObject,
        grounded: bool = False,
        explode_dir: Optional[Sequence[float]] = None,
        explode_distance: float = 50.0,
    ) -> Assembly:
        """
        Add a CAD part to the assembly.
        
        Args:
            part: MeshObject or CADPart entity.
            grounded: If True, locks this part in place as the assembly anchor.
            explode_dir: Direction vector for exploded view displacement.
            explode_distance: Magnitude of exploded displacement at ratio=1.0.
        """
        self.add(part)
        self._solved_poses[part.name] = (part.position.copy(), part.rotation.copy())
        
        if grounded or self.grounded_part is None:
            self.grounded_part = part

        if explode_dir is not None:
            d = np.array(explode_dir, dtype=np.float32)
            norm_d = np.linalg.norm(d)
            if norm_d > 1e-6:
                d = (d / norm_d) * float(explode_distance)
            self._explode_vectors[part.name] = d

        return self

    def ground(self, part_name: str) -> None:
        """Designate a part as grounded (fixed anchor)."""
        for p in self.parts:
            if p.name == part_name:
                self.grounded_part = p
                return

    def add_mate(self, mate: AssemblyMate) -> Assembly:
        """Add a kinematic constraint mate to the assembly."""
        self.mates.append(mate)
        return self

    def solve_constraints(self) -> bool:
        """
        Solve all kinematic mates and update base positions/orientations for all parts.
        Returns True if solver converged without errors.
        """
        if not self.parts:
            return True

        if self.grounded_part is None:
            self.grounded_part = self.parts[0]

        # Record grounded pose
        solved_parts = {self.grounded_part.name: True}

        # Iteratively solve mates attached to already solved parts
        max_passes = len(self.parts) * 2 + 1
        for _ in range(max_passes):
            progress_made = False
            for mate in self.mates:
                if not mate.enabled:
                    continue
                a_name = mate.part_a.name
                b_name = mate.part_b.name

                if a_name in solved_parts and b_name not in solved_parts:
                    # Solve part_b relative to part_a
                    rot_mat, trans = mate.solve_relative_transform()
                    
                    # Update part_b's transform relative to part_a's solved pose
                    mate.part_b.rotation = mate.part_a.rotation @ rot_mat
                    mate.part_b.position = mate.part_a.position + mate.part_a.rotation @ trans
                    
                    solved_parts[b_name] = True
                    progress_made = True

                elif b_name in solved_parts and a_name not in solved_parts:
                    # Reverse solve if needed (b is fixed, a moves)
                    rot_mat, trans = mate.solve_relative_transform()
                    inv_rot = rot_mat.T
                    mate.part_a.rotation = mate.part_b.rotation @ inv_rot
                    mate.part_a.position = mate.part_b.position - mate.part_a.rotation @ trans
                    
                    solved_parts[a_name] = True
                    progress_made = True

            if len(solved_parts) == len(self.parts) or not progress_made:
                break

        # Save solved reference poses
        for p in self.parts:
            self._solved_poses[p.name] = (p.position.copy(), p.rotation.copy())

        # Auto-compute explode vectors for any parts without custom ones
        self._compute_default_explode_vectors()
        return True

    solve = solve_constraints

    def _compute_default_explode_vectors(self) -> None:
        """Compute automatic radial/axial explosion vectors radiating from assembly centroid."""
        if not self.parts:
            return

        centers = []
        for p in self.parts:
            bbox = p.bounding_box
            if bbox is not None:
                centers.append((bbox[0] + bbox[1]) / 2.0)
            else:
                centers.append(p.position)
        
        assembly_center = np.mean(centers, axis=0)

        for i, p in enumerate(self.parts):
            if p.name in self._explode_vectors:
                continue
            if p == self.grounded_part:
                self._explode_vectors[p.name] = np.zeros(3, dtype=np.float32)
                continue

            center_i = centers[i]
            disp = center_i - assembly_center
            norm = np.linalg.norm(disp)
            if norm < 1e-4:
                # Displace upward along Z by default if at exact center
                self._explode_vectors[p.name] = np.array([0.0, 0.0, 40.0], dtype=np.float32)
            else:
                dir_v = disp / norm
                # Scale explosion distance proportional to part offset
                self._explode_vectors[p.name] = (dir_v * max(norm * 1.5, 30.0)).astype(np.float32)

    def set_exploded_ratio(self, ratio: float) -> None:
        """
        Set exploded view slider state between 0.0 (assembled) and 1.0 (fully exploded).
        Smoothly interpolates each part's position along its explosion vector.
        """
        self._exploded_ratio = float(np.clip(ratio, 0.0, 1.0))

        for p in self.parts:
            if p.name not in self._solved_poses:
                self._solved_poses[p.name] = (p.position.copy(), p.rotation.copy())
            base_pos, base_rot = self._solved_poses[p.name]
            explode_v = self._explode_vectors.get(p.name, np.zeros(3, dtype=np.float32))

            p.position = base_pos + explode_v * self._exploded_ratio
            p.rotation = base_rot.copy()
            p.invalidate_transform_cache()

        self.invalidate_transform_cache()

    @property
    def exploded_ratio(self) -> float:
        """Current exploded view ratio in [0.0, 1.0]."""
        return self._exploded_ratio

    @exploded_ratio.setter
    def exploded_ratio(self, val: float) -> None:
        self.set_exploded_ratio(val)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize assembly metadata for UI inspectors and CollabBridge."""
        return {
            "name": self.name,
            "part_count": len(self.parts),
            "parts": [p.name for p in self.parts],
            "grounded_part": self.grounded_part.name if self.grounded_part else None,
            "mates_count": len(self.mates),
            "mates": [m.to_dict() for m in self.mates],
            "exploded_ratio": self._exploded_ratio,
        }


CADAssembly = Assembly

__all__ = [
    "AssemblyMate",
    "CoincidentMate",
    "ConcentricMate",
    "ParallelMate",
    "DistanceMate",
    "Assembly",
    "CADAssembly",
]
