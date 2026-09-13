"""
STL Helper Module for reading, writing, and inspecting 3D STL files.
Fully compatible with Creality Slicer 7.2, Cura, PrusaSlicer, and Bambu Studio.
"""

from __future__ import annotations
import os
import struct
from pathlib import Path
from typing import Tuple, Optional, Union, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .object import MeshObject


class STLHelper:
    """
    Object-Oriented Helper for STL operations (binary & ASCII).
    Supports loading, saving, and verifying 3D meshes for 3D printing slicing.
    """

    @staticmethod
    def compute_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """
        Compute normalized facet normal vectors for each triangular face.
        
        Args:
            vertices: (N, 3) array of vertex coordinates (float32).
            faces: (M, 3) array of triangle vertex indices (int).
            
        Returns:
            (M, 3) array of face normals.
        """
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        
        cross_prod = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross_prod, axis=1, keepdims=True)
        # Avoid division by zero for degenerate triangles
        norms[norms == 0] = 1.0
        return (cross_prod / norms).astype(np.float32)

    @classmethod
    def save_stl(
        cls,
        filepath: Union[str, Path],
        vertices: np.ndarray,
        faces: np.ndarray,
        solid_name: str = "SolidMesh",
        binary: bool = True
    ) -> bool:
        """
        Save 3D mesh vertices and faces to an STL file.
        
        Args:
            filepath: Target file path (e.g. 'model.stl').
            vertices: (N, 3) array of float coordinates (in mm).
            faces: (M, 3) array of integer vertex indices.
            solid_name: Name of the solid written in header.
            binary: If True, writes compact standard binary STL; otherwise ASCII STL.
            
        Returns:
            True if saved successfully.
        """
        filepath = Path(filepath).resolve()
        filepath.parent.mkdir(parents=True, exist_ok=True)

        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        num_triangles = len(faces)
        
        if num_triangles == 0:
            raise ValueError("Cannot save an empty mesh with 0 triangles.")

        normals = cls.compute_normals(vertices, faces)

        if binary:
            header = f"Creality-Ready Binary STL - {solid_name}".encode("ascii", errors="replace")[:80].ljust(80, b"\0")
            
            # Struct format: 80s header + uint32 count + for each tri: 12 floats (normal + 3 verts) + uint16 attr
            tri_data = np.zeros(num_triangles, dtype=[
                ('normal', '<f4', (3,)),
                ('v0', '<f4', (3,)),
                ('v1', '<f4', (3,)),
                ('v2', '<f4', (3,)),
                ('attr', '<u2')
            ])
            
            tri_data['normal'] = normals
            tri_data['v0'] = vertices[faces[:, 0]]
            tri_data['v1'] = vertices[faces[:, 1]]
            tri_data['v2'] = vertices[faces[:, 2]]
            tri_data['attr'] = 0

            with open(filepath, 'wb') as f:
                f.write(header)
                f.write(struct.pack('<I', num_triangles))
                tri_data.tofile(f)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
        else:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"solid {solid_name}\n")
                for i in range(num_triangles):
                    n = normals[i]
                    v0 = vertices[faces[i, 0]]
                    v1 = vertices[faces[i, 1]]
                    v2 = vertices[faces[i, 2]]
                    f.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n")
                    f.write("    outer loop\n")
                    f.write(f"      vertex {v0[0]:.6e} {v0[1]:.6e} {v0[2]:.6e}\n")
                    f.write(f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}\n")
                    f.write(f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}\n")
                    f.write("    endloop\n")
                    f.write("  endfacet\n")
                f.write(f"endsolid {solid_name}\n")
                f.flush()

        return True

    @classmethod
    def save_model(cls, filepath: Union[str, Path], model: MeshObject, binary: bool = True) -> bool:
        """
        Convenience method to save a MeshObject model instance directly.
        """
        return cls.save_stl(
            filepath=filepath,
            vertices=model.vertices,
            faces=model.faces,
            solid_name=getattr(model, "name", "Model"),
            binary=binary
        )

    @classmethod
    def load_stl(cls, filepath: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load an STL file (binary or ASCII) and return unique vertices and face indices.
        
        Args:
            filepath: Path to the STL file.
            
        Returns:
            Tuple of (vertices: (N, 3) float32, faces: (M, 3) int32).
        """
        filepath = Path(filepath).resolve()
        if not filepath.exists():
            raise FileNotFoundError(f"STL file not found: {filepath}")

        file_size = os.path.getsize(filepath)
        if file_size < 84:
            raise ValueError(f"File {filepath} is too small to be a valid STL.")

        # Check if binary or ASCII
        is_binary = False
        with open(filepath, 'rb') as f:
            header = f.read(80)
            if len(header) == 80:
                count_bytes = f.read(4)
                if len(count_bytes) == 4:
                    num_triangles = struct.unpack('<I', count_bytes)[0]
                    expected_size = 84 + num_triangles * 50
                    if expected_size == file_size:
                        is_binary = True

        if is_binary:
            with open(filepath, 'rb') as f:
                f.seek(84)
                # Read 50 bytes per triangle
                dt = np.dtype([
                    ('normal', '<f4', (3,)),
                    ('v0', '<f4', (3,)),
                    ('v1', '<f4', (3,)),
                    ('v2', '<f4', (3,)),
                    ('attr', '<u2')
                ])
                data = np.fromfile(f, dtype=dt)
                
                # Combine vertices (M, 3, 3) -> (M*3, 3)
                v_all = np.stack([data['v0'], data['v1'], data['v2']], axis=1).reshape(-1, 3)
                
                # Deduplicate vertices
                unique_verts, inverse_indices = np.unique(
                    v_all.round(decimals=5), axis=0, return_inverse=True
                )
                faces = inverse_indices.reshape(-1, 3).astype(np.int32)
                return unique_verts.astype(np.float32), faces
        else:
            # Parse ASCII STL
            raw_verts = []
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('vertex'):
                        parts = line.split()
                        if len(parts) >= 4:
                            raw_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            
            if len(raw_verts) % 3 != 0 or len(raw_verts) == 0:
                raise ValueError("Invalid or corrupted ASCII STL file.")

            v_all = np.array(raw_verts, dtype=np.float32)
            unique_verts, inverse_indices = np.unique(
                v_all.round(decimals=5), axis=0, return_inverse=True
            )
            faces = inverse_indices.reshape(-1, 3).astype(np.int32)
            return unique_verts.astype(np.float32), faces

